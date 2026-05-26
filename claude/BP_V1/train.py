"""
train.py -- Full training loop for LoopedReasoningLLM.
======================================================
Features:
  * Cosine LR schedule with linear warmup
  * Gradient accumulation & clipping
  * Mixed-precision training (FP16 AMP, auto-disabled on CPU)
  * Periodic validation & best-model checkpointing
  * CSV logging (step, loss, lr, throughput, grad norms, memory, loop iters)
  * Live training graphs (loss, perplexity, LR, throughput, grad norms, memory)
  * Full training dashboard generated at end of training
  * Gradient norm tracking (total + per-layer-group)
  * GPU memory usage monitoring
  * Resume from checkpoint
  * CLI with preset support (--preset tiny | default | medium)

Usage examples
──────────────
  python train.py                              # default preset, auto GPU
  python train.py --preset tiny --device cpu   # CPU smoke test
  python train.py --preset medium --epochs 5   # bigger run
  python train.py --resume checkpoints/best.pt # resume training
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from config import (
    ModelConfig,
    TrainingConfig,
    DataConfig,
    CHECKPOINTS_ROOT,
    make_tiny_config,
)
from data import create_dataloaders, get_tokenizer
from LoopedReasoningLLM import LoopedReasoningLLM
from visualize import TrainingPlotter

# ── logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Learning-rate schedule
# ──────────────────────────────────────────────────────────────────────────────

class CosineWarmupScheduler:
    """
    Linear warmup for ``warmup_steps`` then cosine decay to ``lr * lr_min_ratio``.
    Implements a step-level (not epoch-level) schedule.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        max_steps: int,
        lr: float,
        lr_min_ratio: float = 0.1,
    ):
        self.optimizer    = optimizer
        self.warmup_steps = warmup_steps
        self.max_steps    = max_steps
        self.lr           = lr
        self.lr_min       = lr * lr_min_ratio
        self._step        = 0

    def step(self):
        self._step += 1
        lr = self._get_lr()
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def _get_lr(self) -> float:
        s = self._step
        if s < self.warmup_steps:
            # Linear warmup
            return self.lr * s / max(1, self.warmup_steps)
        elif s >= self.max_steps:
            return self.lr_min
        else:
            # Cosine decay
            progress = (s - self.warmup_steps) / max(
                1, self.max_steps - self.warmup_steps
            )
            return self.lr_min + 0.5 * (self.lr - self.lr_min) * (
                1 + math.cos(math.pi * progress)
            )

    def get_last_lr(self) -> float:
        return self._get_lr()

    def state_dict(self):
        return {"step": self._step}

    def load_state_dict(self, state):
        self._step = state["step"]


# ──────────────────────────────────────────────────────────────────────────────
# Optimizer builder
# ──────────────────────────────────────────────────────────────────────────────

def build_optimizer(
    model: LoopedReasoningLLM,
    cfg: TrainingConfig,
) -> torch.optim.AdamW:
    """AdamW with weight-decay only on 2-D+ params (not norms / biases)."""
    decay    = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": decay,    "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=cfg.betas,
        eps=cfg.eps,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint save / load
# ──────────────────────────────────────────────────────────────────────────────

def save_checkpoint(
    path: Path,
    model: LoopedReasoningLLM,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineWarmupScheduler,
    step: int,
    best_val_loss: float,
    model_cfg: ModelConfig,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step":          step,
            "best_val_loss": best_val_loss,
            "model_cfg":     model_cfg.__dict__,
            "model":         model.state_dict(),
            "optimizer":     optimizer.state_dict(),
            "scheduler":     scheduler.state_dict(),
        },
        path,
    )
    logger.info("💾  Checkpoint saved → %s", path)


def load_checkpoint(
    path: Path,
    model: LoopedReasoningLLM,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineWarmupScheduler,
    device: torch.device,
):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    step          = ckpt["step"]
    best_val_loss = ckpt["best_val_loss"]
    logger.info("✅  Resumed from %s  (step %d, best_val=%.4f)", path, step, best_val_loss)
    return step, best_val_loss


# ──────────────────────────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model: LoopedReasoningLLM,
    val_loader,
    device: torch.device,
    max_batches: int = 50,
) -> float:
    model.eval()
    total_loss = 0.0
    n = 0
    for i, (inp, lbl) in enumerate(val_loader):
        if i >= max_batches:
            break
        inp, lbl = inp.to(device), lbl.to(device)
        _, loss, _ = model(inp, lbl)
        total_loss += loss.item()
        n += 1
    model.train()
    return total_loss / max(1, n)


# ──────────────────────────────────────────────────────────────────────────────
# Gradient norm helpers
# ──────────────────────────────────────────────────────────────────────────────

def compute_grad_norms(
    model: LoopedReasoningLLM,
) -> dict:
    """
    Compute total gradient L2 norm and per-group norms.
    Groups: reasoning_layers, standard_layers, embeddings, output.
    """
    groups = {
        "reasoning_layers": [],
        "standard_layers":  [],
        "embeddings":       [],
        "output":           [],
    }

    total_norm_sq = 0.0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        norm_sq = p.grad.data.float().norm().item() ** 2
        total_norm_sq += norm_sq

        if "layers.0." in name or "layers.1." in name or "layers.10." in name or "layers.11." in name:
            groups["reasoning_layers"].append(norm_sq)
        elif "layers." in name:
            groups["standard_layers"].append(norm_sq)
        elif "emb" in name:
            groups["embeddings"].append(norm_sq)
        else:
            groups["output"].append(norm_sq)

    result = {"total": total_norm_sq ** 0.5}
    for group, norms in groups.items():
        if norms:
            result[group] = sum(norms) ** 0.5
    return result


def get_gpu_memory_mb() -> Optional[float]:
    """Return current GPU memory used in MB, or None if not on CUDA."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return None


# ──────────────────────────────────────────────────────────────────────────────
# CSV Logger
# ──────────────────────────────────────────────────────────────────────────────

class CSVLogger:
    FIELDS = [
        "step", "train_loss", "val_loss", "lr",
        "tokens_per_sec", "avg_loop_iters", "elapsed_sec",
        "grad_norm", "memory_mb", "perplexity",
    ]

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self._file.flush()

    def log(self, **kwargs):
        row = {k: kwargs.get(k, "") for k in self.FIELDS}
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        self._file.close()


# ──────────────────────────────────────────────────────────────────────────────
# Main training loop
# ──────────────────────────────────────────────────────────────────────────────

def train(
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
    data_cfg:  DataConfig,
    device:    torch.device,
):
    # ── Data ──────────────────────────────────────────────────────────────
    train_loader, val_loader = create_dataloaders(
        data_cfg, train_batch_size=train_cfg.batch_size,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model = LoopedReasoningLLM(model_cfg).to(device)
    logger.info("Model created")
    logger.info("  Layers:\n%s", model.layer_info())
    logger.info("  Parameters: %s", model.num_params())

    # ── Optimizer & scheduler ─────────────────────────────────────────────
    optimizer = build_optimizer(model, train_cfg)
    scheduler = CosineWarmupScheduler(
        optimizer,
        warmup_steps=train_cfg.warmup_steps,
        max_steps=train_cfg.max_steps,
        lr=train_cfg.lr,
        lr_min_ratio=train_cfg.lr_min_ratio,
    )

    # ── AMP scaler (disabled on CPU) ──────────────────────────────────────
    use_amp = train_cfg.mixed_precision and device.type == "cuda"
    scaler  = torch.amp.GradScaler("cuda") if use_amp else None
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if use_amp
        else _nullcontext()
    )
    logger.info("Mixed precision: %s", "ON (fp16)" if use_amp else "OFF")

    # ── Logging & Plotting ─────────────────────────────────────────────────
    log_dir = train_cfg.checkpoint_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_log = CSVLogger(log_dir / "training_log.csv")
    plotter = TrainingPlotter(log_dir, plot_every=train_cfg.log_every * 5)

    # ── Resume ────────────────────────────────────────────────────────────
    global_step   = 0
    best_val_loss = float("inf")

    if train_cfg.resume_from:
        resume_path = Path(train_cfg.resume_from)
        if resume_path.exists():
            global_step, best_val_loss = load_checkpoint(
                resume_path, model, optimizer, scheduler, device,
            )
        else:
            logger.warning("Resume path %s not found — starting fresh", resume_path)

    # ── Training ──────────────────────────────────────────────────────────
    model.train()
    optimizer.zero_grad(set_to_none=True)

    accum_loss     = 0.0
    accum_iters    = 0
    accum_loop_sum = 0
    tokens_seen    = 0
    t_start        = time.time()
    t_log          = time.time()

    logger.info("=" * 68)
    logger.info("  TRAINING START")
    logger.info("  Device: %s | Effective batch: %d × %d = %d",
                device, train_cfg.batch_size, train_cfg.grad_accum_steps,
                train_cfg.batch_size * train_cfg.grad_accum_steps)
    logger.info("  Max steps: %d | Warmup: %d | LR: %.2e",
                train_cfg.max_steps, train_cfg.warmup_steps, train_cfg.lr)
    logger.info("=" * 68)

    data_iter = iter(train_loader)
    micro_batch_count = 0   # total micro-batches processed (for heartbeat)

    while global_step < train_cfg.max_steps:
        # ── get batch (cycle through data) ────────────────────────────
        try:
            inp, lbl = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            inp, lbl = next(data_iter)

        inp, lbl = inp.to(device), lbl.to(device)
        batch_tokens = inp.numel()

        # ── micro-batch heartbeat (so terminal never goes silent) ─────
        micro_batch_count += 1
        if micro_batch_count <= train_cfg.grad_accum_steps * 2:
            # Show heartbeat for first 2 steps so user sees progress
            mb_in_step = ((micro_batch_count - 1) % train_cfg.grad_accum_steps) + 1
            logger.info(
                "  micro-batch %d/%d (step %d) ...",
                mb_in_step, train_cfg.grad_accum_steps, global_step + 1,
            )

        # ── forward + backward (with optional AMP) ────────────────────
        with amp_ctx:
            _, loss, n_iters = model(inp, lbl)
            loss = loss / train_cfg.grad_accum_steps  # scale for accumulation

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        accum_loss     += loss.item() * train_cfg.grad_accum_steps
        accum_loop_sum += n_iters
        accum_iters    += 1
        tokens_seen    += batch_tokens

        # ── optimizer step (after grad_accum_steps micro-batches) ──────
        if accum_iters % train_cfg.grad_accum_steps == 0:
            # Compute gradient norms BEFORE clipping
            if scaler is not None:
                scaler.unscale_(optimizer)

            grad_info = compute_grad_norms(model)
            nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)

            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            avg_loss  = accum_loss / train_cfg.grad_accum_steps
            avg_loops = accum_loop_sum / train_cfg.grad_accum_steps

            # ── Console & CSV logging ─────────────────────────────────
            # Always log step 1, then every log_every steps
            should_log = (global_step == 1) or (global_step % train_cfg.log_every == 0)
            if should_log:
                elapsed = time.time() - t_start
                dt_log  = time.time() - t_log
                tps     = tokens_seen / max(1e-6, dt_log)
                lr_now  = scheduler.get_last_lr()
                mem_mb  = get_gpu_memory_mb()
                perp    = min(math.exp(avg_loss), 1e6)

                remaining = (train_cfg.max_steps - global_step) * (
                    elapsed / max(1, global_step)
                )
                eta_min = remaining / 60

                # Extra info on first step
                if global_step == 1:
                    step_time = elapsed
                    logger.info(
                        "  First step took %.1fs (%.1fs/micro-batch). "
                        "Next log at step %d.",
                        step_time,
                        step_time / train_cfg.grad_accum_steps,
                        train_cfg.log_every,
                    )

                # Console output
                mem_str = f" | {mem_mb:.0f}MB" if mem_mb else ""
                logger.info(
                    "step %5d/%d | loss %.4f | ppl %.1f | lr %.2e | "
                    "%.0f tok/s | grad %.2f | loops %.1f%s | ETA %.0fm",
                    global_step, train_cfg.max_steps, avg_loss,
                    perp, lr_now, tps,
                    grad_info["total"], avg_loops,
                    mem_str, eta_min,
                )

                # CSV log
                csv_log.log(
                    step=global_step,
                    train_loss=f"{avg_loss:.4f}",
                    lr=f"{lr_now:.6e}",
                    tokens_per_sec=f"{tps:.0f}",
                    avg_loop_iters=f"{avg_loops:.2f}",
                    elapsed_sec=f"{elapsed:.1f}",
                    grad_norm=f"{grad_info['total']:.4f}",
                    memory_mb=f"{mem_mb:.0f}" if mem_mb else "",
                    perplexity=f"{perp:.2f}",
                )

                # Update plotter
                group_norms = {
                    k: v for k, v in grad_info.items() if k != "total"
                }
                plotter.update(
                    step=global_step,
                    train_loss=avg_loss,
                    lr=lr_now,
                    tokens_per_sec=tps,
                    avg_loop_iters=avg_loops,
                    grad_norm=grad_info["total"],
                    memory_used_mb=mem_mb,
                    grad_norms_by_group=group_norms,
                )

                tokens_seen = 0
                t_log = time.time()


            # ── Live plot snapshot ────────────────────────────────────
            if global_step % (train_cfg.log_every * 5) == 0:
                plotter.save_live_snapshot()

            # ── Validation ────────────────────────────────────────────
            if global_step % train_cfg.eval_every == 0:
                val_loss = evaluate(
                    model, val_loader, device, train_cfg.eval_max_batches,
                )
                logger.info(
                    "  -- EVAL step %d | val_loss %.4f | best %.4f",
                    global_step, val_loss, best_val_loss,
                )
                csv_log.log(step=global_step, val_loss=f"{val_loss:.4f}")

                # Update plotter with val loss
                plotter.update(step=global_step, val_loss=val_loss)

                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        train_cfg.checkpoint_dir / "best.pt",
                        model, optimizer, scheduler,
                        global_step, best_val_loss, model_cfg,
                    )

            # ── Periodic checkpoint ───────────────────────────────────
            if global_step % train_cfg.save_every == 0:
                save_checkpoint(
                    train_cfg.checkpoint_dir / f"step_{global_step}.pt",
                    model, optimizer, scheduler,
                    global_step, best_val_loss, model_cfg,
                )

            # Reset accumulators
            accum_loss     = 0.0
            accum_loop_sum = 0
            accum_iters    = 0

    # ── Final save ────────────────────────────────────────────────────────
    save_checkpoint(
        train_cfg.checkpoint_dir / "final.pt",
        model, optimizer, scheduler,
        global_step, best_val_loss, model_cfg,
    )
    csv_log.close()

    # ── Generate final plots ──────────────────────────────────────────────
    logger.info("Generating training plots ...")
    plotter.save_all()

    elapsed_total = time.time() - t_start
    logger.info("=" * 68)
    logger.info("  TRAINING COMPLETE")
    logger.info("  Steps: %d  |  Best val loss: %.4f  |  Time: %.1f min",
                global_step, best_val_loss, elapsed_total / 60)
    logger.info("  Plots saved to: %s", plotter.plot_dir)
    logger.info("=" * 68)


# ──────────────────────────────────────────────────────────────────────────────
# Null context manager (Python 3.6 compat)
# ──────────────────────────────────────────────────────────────────────────────

class _nullcontext:
    def __enter__(self):
        return self
    def __exit__(self, *_):
        pass


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train LoopedReasoningLLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train.py                                # default config, auto GPU
  python train.py --preset tiny --device cpu     # quick CPU smoke test
  python train.py --preset medium --epochs 5     # bigger research run
  python train.py --resume checkpoints/best.pt   # resume from checkpoint
        """,
    )

    p.add_argument(
        "--preset", choices=["tiny", "default", "medium"], default="default",
        help="Configuration preset (default: %(default)s)",
    )
    p.add_argument(
        "--device", type=str, default=None,
        help="Device: 'cuda', 'cpu', or 'cuda:N' (default: auto)",
    )
    p.add_argument("--lr",         type=float, default=None, help="Override learning rate")
    p.add_argument("--batch-size", type=int,   default=None, help="Override batch size")
    p.add_argument("--max-steps",  type=int,   default=None, help="Override max training steps")
    p.add_argument("--epochs",     type=int,   default=None,
                   help="Set max_steps from epoch count (overrides --max-steps)")
    p.add_argument("--resume",     type=str,   default=None, help="Resume from checkpoint path")
    p.add_argument("--seq-len",    type=int,   default=None, help="Override sequence length")
    p.add_argument("--loop-iters", type=int,   default=None, help="Override max loop iterations")

    return p.parse_args()


def main():
    args = parse_args()

    # ── Build configs from preset ─────────────────────────────────────────
    if args.preset == "tiny":
        model_cfg, train_cfg, data_cfg = make_tiny_config()
    elif args.preset == "medium":
        model_cfg = ModelConfig(
            vocab_size=50_257, max_seq_len=1024,
            d_model=768, n_heads=12, d_ff=3072,
            max_loop_iters=3,
        )
        train_cfg = TrainingConfig(
            max_steps=100_000, warmup_steps=1000,
            batch_size=4, grad_accum_steps=8,
        )
        data_cfg = DataConfig(max_seq_len=1024)
    else:  # default
        model_cfg  = ModelConfig()
        train_cfg  = TrainingConfig()
        data_cfg   = DataConfig()

    # ── CLI overrides ─────────────────────────────────────────────────────
    if args.lr         is not None: train_cfg.lr         = args.lr
    if args.batch_size is not None: train_cfg.batch_size = args.batch_size
    if args.max_steps  is not None: train_cfg.max_steps  = args.max_steps
    if args.resume     is not None: train_cfg.resume_from = args.resume
    if args.loop_iters is not None: model_cfg.max_loop_iters = args.loop_iters

    if args.seq_len is not None:
        model_cfg.max_seq_len = args.seq_len
        data_cfg.max_seq_len  = args.seq_len

    # ── Device ────────────────────────────────────────────────────────────
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        train_cfg.mixed_precision = False

    if device.type == "cpu":
        train_cfg.mixed_precision = False
        if data_cfg.pin_memory:
            data_cfg.pin_memory = False

    # ── Epochs → steps conversion ─────────────────────────────────────────
    # (This is approximate; we refine after knowing dataset size)
    if args.epochs is not None:
        # We'll estimate steps after creating dataloaders, but set a
        # placeholder here. The actual conversion happens in train().
        logger.info("Epochs mode requested — will compute max_steps from data size")
        # Temporarily create dataloaders just to count
        temp_train, _ = create_dataloaders(data_cfg, train_cfg.batch_size)
        steps_per_epoch = len(temp_train) // train_cfg.grad_accum_steps
        train_cfg.max_steps = steps_per_epoch * args.epochs
        logger.info("  %d steps/epoch × %d epochs = %d max_steps",
                     steps_per_epoch, args.epochs, train_cfg.max_steps)
        del temp_train

    # ── Go! ───────────────────────────────────────────────────────────────
    logger.info("Preset: %s | Device: %s", args.preset, device)
    train(model_cfg, train_cfg, data_cfg, device)


if __name__ == "__main__":
    main()
