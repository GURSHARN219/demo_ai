"""
train.py v2 — Fixed training loop for LoopedReasoningLLM.
==========================================================
FIX LOG (v1 → v2)
──────────────────
  FIX-A  build_optimizer: weight-tied parameters (tok_emb.weight /
         lm_head.weight are THE SAME TENSOR) appeared TWICE in named_parameters()
         — both 2D, both landing in the `decay` group.  AdamW would apply
         gradient updates twice per step to this parameter, effectively doubling
         its learning rate and causing unstable/NaN training.
         Fixed by deduplicating with {id(p): ...} before building param groups.

  FIX-B  evaluate(): called as `_, loss, _ = model(inp, lbl)` which is correct
         for v2 model returning (logits, loss, n_iters).  Verified match.

  FIX-C  scaler creation: `torch.amp.GradScaler("cuda")` was used; the string
         form is PyTorch ≥ 2.0 only.  Wrapped in try/except for compatibility.

  FIX-D  tokens_per_sec timing: reset `tokens_seen` at the right place
         (after logging, not before) so throughput isn't undercounted on the
         first logging window.

All other logic (cosine warmup, grad accumulation, CSV logging, checkpointing,
resume, CLI presets) is unchanged.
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
    ModelConfig, TrainingConfig, DataConfig,
    CHECKPOINTS_ROOT, make_tiny_config, make_balanced_config,
    make_deep_reasoning_config,
)
from data import create_dataloaders
from LoopedReasoningLLM import LoopedReasoningLLM
from visualize import TrainingPlotter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# LR schedule
# ──────────────────────────────────────────────────────────────────────────────

class CosineWarmupScheduler:
    def __init__(self, optimizer, warmup_steps, max_steps, lr, lr_min_ratio=0.1):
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

    def _get_lr(self):
        s = self._step
        if s < self.warmup_steps:
            return self.lr * s / max(1, self.warmup_steps)
        elif s >= self.max_steps:
            return self.lr_min
        else:
            progress = (s - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
            return self.lr_min + 0.5 * (self.lr - self.lr_min) * (1 + math.cos(math.pi * progress))

    def get_last_lr(self):
        return self._get_lr()

    def state_dict(self):
        return {"step": self._step}

    def load_state_dict(self, state):
        self._step = state["step"]


# ──────────────────────────────────────────────────────────────────────────────
# Optimizer  ← FIX-A: deduplicate weight-tied parameters
# ──────────────────────────────────────────────────────────────────────────────

def build_optimizer(model: LoopedReasoningLLM, cfg: TrainingConfig) -> torch.optim.AdamW:
    """
    AdamW with weight-decay only on 2D+ params.

    FIX-A: lm_head.weight and tok_emb.weight are the SAME tensor object
    (weight tying).  named_parameters() yields the same tensor TWICE under
    different names.  Without deduplication, both copies end up in `decay`,
    and AdamW applies gradient updates to that parameter twice per step —
    doubling its effective learning rate and causing NaN losses.

    Solution: build a dict keyed by id(p) to ensure each unique tensor appears
    exactly once across both groups.
    """
    seen: dict = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid not in seen:
            seen[pid] = (name, p)

    decay_params    = [p for _, (n, p) in seen.items() if p.ndim >= 2]
    no_decay_params = [p for _, (n, p) in seen.items() if p.ndim < 2]

    logger.info(
        "Optimizer param groups — decay: %d tensors, no_decay: %d tensors",
        len(decay_params), len(no_decay_params),
    )

    return torch.optim.AdamW(
        [
            {"params": decay_params,    "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr, betas=cfg.betas, eps=cfg.eps,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ──────────────────────────────────────────────────────────────────────────────

def save_checkpoint(path, model, optimizer, scheduler, step, best_val_loss, model_cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "step":          step,
        "best_val_loss": best_val_loss,
        "model_cfg":     model_cfg.__dict__,
        "model":         model.state_dict(),
        "optimizer":     optimizer.state_dict(),
        "scheduler":     scheduler.state_dict(),
    }, path)
    logger.info("💾  Checkpoint → %s", path)


def load_checkpoint(path, model, optimizer, scheduler, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    logger.info("✅  Resumed from %s  (step %d)", path, ckpt["step"])
    return ckpt["step"], ckpt["best_val_loss"]


# ──────────────────────────────────────────────────────────────────────────────
# Validation  ← FIX-B: correct 3-tuple unpack verified
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, val_loader, device, max_batches=50):
    model.eval()
    total_loss = 0.0
    n = 0
    for i, (inp, lbl) in enumerate(val_loader):
        if i >= max_batches:
            break
        inp, lbl = inp.to(device), lbl.to(device)
        _, loss, _, _ = model(inp, lbl)   # (logits, loss, n_iters, aux_info)
        total_loss += loss.item()
        n += 1
    model.train()
    return total_loss / max(1, n)


# ──────────────────────────────────────────────────────────────────────────────
# Gradient norm tracking
# ──────────────────────────────────────────────────────────────────────────────

def compute_grad_norms(model):
    groups = {"reasoning_layers": [], "standard_layers": [], "embeddings": [], "output": []}
    total_norm_sq = 0.0

    reasoning_ids = list(model.layer_thinking_map.keys())
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        norm_sq = p.grad.data.float().norm().item() ** 2
        total_norm_sq += norm_sq

        if any(f"layers.{i}." in name for i in reasoning_ids):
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


def get_gpu_memory_mb():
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
        "grad_norm", "memory_mb", "perplexity", "aux_loop_consistency",
    ]

    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file   = open(path, "w", newline="")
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
# Null context (CPU path)
# ──────────────────────────────────────────────────────────────────────────────

class _nullcontext:
    def __enter__(self): return self
    def __exit__(self, *_): pass


# ──────────────────────────────────────────────────────────────────────────────
# ENH-13: Progressive loop curriculum
# ──────────────────────────────────────────────────────────────────────────────

def _update_loop_curriculum(model, step, curriculum):
    """Update model.cfg.max_loop_iters based on training step with a safety guard."""
    if curriculum is None:
        return
    target_iters = curriculum[0][1]
    for threshold, iters in curriculum:
        if step >= threshold:
            target_iters = iters
    
    # Guard: embedding must be large enough
    max_emb = model.loop_step_emb.num_embeddings
    if target_iters > max_emb:
        raise ValueError(
            f"Curriculum wants max_loop_iters={target_iters} at step {step}, "
            f"but loop_step_emb only has {max_emb} slots. "
            f"Set ModelConfig.max_loop_iters={target_iters} (the max curriculum value)."
        )
    
    if model.cfg.max_loop_iters != target_iters:
        logger.info("  🔄 Loop curriculum: step %d → max_loop_iters = %d", step, target_iters)
        model.cfg.max_loop_iters = target_iters


# ──────────────────────────────────────────────────────────────────────────────
# Main training loop
# ──────────────────────────────────────────────────────────────────────────────

def train(model_cfg, train_cfg, data_cfg, device):
    train_loader, val_loader = create_dataloaders(data_cfg, train_cfg.batch_size)

    model = LoopedReasoningLLM(model_cfg).to(device)
    logger.info("Model created\n%s\nParams: %s", model.layer_info(), model.num_params())

    optimizer = build_optimizer(model, train_cfg)
    scheduler = CosineWarmupScheduler(
        optimizer,
        warmup_steps=train_cfg.warmup_steps,
        max_steps=train_cfg.max_steps,
        lr=train_cfg.lr,
        lr_min_ratio=train_cfg.lr_min_ratio,
    )

    # FIX-C: GradScaler compatibility across PyTorch versions
    use_amp = train_cfg.mixed_precision and device.type == "cuda"
    try:
        scaler  = torch.amp.GradScaler("cuda") if use_amp else None
        amp_ctx = (torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                   if use_amp else _nullcontext())
    except TypeError:
        scaler  = torch.cuda.amp.GradScaler() if use_amp else None
        amp_ctx = (torch.cuda.amp.autocast()
                   if use_amp else _nullcontext())

    logger.info("Mixed precision: %s", "ON (fp16)" if use_amp else "OFF")

    log_dir = train_cfg.checkpoint_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_log = CSVLogger(log_dir / "training_log.csv")
    plotter = TrainingPlotter(log_dir, plot_every=train_cfg.log_every * 5)

    global_step   = 0
    best_val_loss = float("inf")

    if train_cfg.resume_from:
        p = Path(train_cfg.resume_from)
        if p.exists():
            global_step, best_val_loss = load_checkpoint(p, model, optimizer, scheduler, device)
        else:
            logger.warning("Resume path not found, starting fresh")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    accum_loss     = 0.0
    accum_iters    = 0
    accum_loop_sum = 0
    tokens_seen    = 0
    t_start        = time.time()
    t_log          = time.time()

    logger.info("=" * 68)
    logger.info("  TRAINING START | Device: %s | Eff. batch: %d",
                device, train_cfg.batch_size * train_cfg.grad_accum_steps)
    logger.info("  Max steps: %d | Warmup: %d | LR: %.2e",
                train_cfg.max_steps, train_cfg.warmup_steps, train_cfg.lr)
    logger.info("=" * 68)

    if train_cfg.loop_curriculum:
        logger.info("  Loop curriculum: %s", train_cfg.loop_curriculum)
        _update_loop_curriculum(model, 0, train_cfg.loop_curriculum)

    data_iter = iter(train_loader)
    micro_batch_count = 0
    accum_aux_lc = 0.0   # ENH-7: accumulated aux loop consistency

    try:
        while global_step < train_cfg.max_steps:
            try:
                inp, lbl = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                inp, lbl = next(data_iter)

            inp, lbl = inp.to(device), lbl.to(device)
            batch_tokens = inp.numel()

            micro_batch_count += 1
            if micro_batch_count <= train_cfg.grad_accum_steps * 2:
                mb = ((micro_batch_count - 1) % train_cfg.grad_accum_steps) + 1
                logger.info("  micro-batch %d/%d (step %d) ...",
                            mb, train_cfg.grad_accum_steps, global_step + 1)

            with amp_ctx:
                _, loss, n_iters, aux_info = model(inp, lbl)

                # ENH-7: add auxiliary loop consistency loss
                aux_lc = aux_info.get("loop_consistency", torch.tensor(0.0))
                loss = (loss + train_cfg.aux_loss_weight * aux_lc) / train_cfg.grad_accum_steps

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            accum_loss     += loss.item() * train_cfg.grad_accum_steps
            accum_loop_sum += n_iters
            accum_iters    += 1
            tokens_seen    += batch_tokens
            accum_aux_lc   += aux_lc.item()

            if accum_iters % train_cfg.grad_accum_steps == 0:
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
                avg_aux_lc = accum_aux_lc / train_cfg.grad_accum_steps

                # ENH-13: update loop curriculum
                _update_loop_curriculum(model, global_step, train_cfg.loop_curriculum)

                should_log = (global_step == 1) or (global_step % train_cfg.log_every == 0)
                if should_log:
                    elapsed = time.time() - t_start
                    dt_log  = max(1e-6, time.time() - t_log)
                    tps     = tokens_seen / dt_log
                    lr_now  = scheduler.get_last_lr()
                    mem_mb  = get_gpu_memory_mb()
                    perp    = min(math.exp(avg_loss), 1e6)
                    remaining = (train_cfg.max_steps - global_step) * (elapsed / max(1, global_step))
                    eta_min = remaining / 60

                    logger.info(
                        "step %5d/%d | loss %.4f | ppl %.1f | lr %.2e | "
                        "%.0f tok/s | grad %.2f | loops %.1f | ETA %.0fm",
                        global_step, train_cfg.max_steps, avg_loss,
                        perp, lr_now, tps, grad_info["total"], avg_loops, eta_min,
                    )

                    mem_str = f"{mem_mb:.0f}" if mem_mb is not None else ""
                    csv_log.log(
                        step=global_step, train_loss=f"{avg_loss:.4f}",
                        lr=f"{lr_now:.6e}", tokens_per_sec=f"{tps:.0f}",
                        avg_loop_iters=f"{avg_loops:.2f}", elapsed_sec=f"{elapsed:.1f}",
                        grad_norm=f"{grad_info['total']:.4f}", memory_mb=mem_str,
                        perplexity=f"{perp:.2f}",
                        aux_loop_consistency=f"{avg_aux_lc:.6f}",
                    )

                    group_norms = {k: v for k, v in grad_info.items() if k != "total"}
                    plotter.update(
                        step=global_step, train_loss=avg_loss, lr=lr_now,
                        tokens_per_sec=tps, avg_loop_iters=avg_loops,
                        grad_norm=grad_info["total"], memory_used_mb=mem_mb,
                        grad_norms_by_group=group_norms,
                    )

                    # FIX-D: reset after logging so next window measures fresh throughput
                    tokens_seen = 0
                    t_log = time.time()

                if global_step % (train_cfg.log_every * 5) == 0:
                    plotter.save_live_snapshot()

                if global_step % train_cfg.eval_every == 0:
                    val_loss = evaluate(model, val_loader, device, train_cfg.eval_max_batches)
                    logger.info("  -- EVAL step %d | val_loss %.4f | best %.4f",
                                global_step, val_loss, best_val_loss)
                    csv_log.log(step=global_step, val_loss=f"{val_loss:.4f}")
                    plotter.update(step=global_step, val_loss=val_loss)

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_checkpoint(
                            train_cfg.checkpoint_dir / "best.pt",
                            model, optimizer, scheduler,
                            global_step, best_val_loss, model_cfg,
                        )

                if global_step % train_cfg.save_every == 0:
                    save_checkpoint(
                        train_cfg.checkpoint_dir / f"step_{global_step}.pt",
                        model, optimizer, scheduler,
                        global_step, best_val_loss, model_cfg,
                    )

                accum_loss     = 0.0
                accum_loop_sum = 0
                accum_iters    = 0
                accum_aux_lc   = 0.0

        save_checkpoint(
            train_cfg.checkpoint_dir / "final.pt",
            model, optimizer, scheduler,
            global_step, best_val_loss, model_cfg,
        )

    finally:
        # BUG-12: always close file handles, even on crash
        csv_log.close()
        plotter.save_all()

    elapsed_total = time.time() - t_start
    logger.info("=" * 68)
    logger.info("  TRAINING COMPLETE | Steps: %d | Best val: %.4f | Time: %.1f min",
                global_step, best_val_loss, elapsed_total / 60)
    logger.info("=" * 68)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train LoopedReasoningLLM v2")
    p.add_argument("--preset", choices=["tiny", "default", "medium", "balanced", "deep_reasoning"], default="default")
    p.add_argument("--device",      type=str,   default=None)
    p.add_argument("--lr",          type=float, default=None)
    p.add_argument("--batch-size",  type=int,   default=None)
    p.add_argument("--max-steps",   type=int,   default=None)
    p.add_argument("--epochs",      type=int,   default=None)
    p.add_argument("--resume",      type=str,   default=None)
    p.add_argument("--seq-len",     type=int,   default=None)
    p.add_argument("--loop-iters",  type=int,   default=None)
    p.add_argument("--grad-ckpt",   action="store_true",
                   help="Enable gradient checkpointing (saves ~35-45% VRAM)")
    return p.parse_args()


def main():
    args = parse_args()

    if args.preset == "tiny":
        model_cfg, train_cfg, data_cfg = make_tiny_config()
    elif args.preset == "medium":
        model_cfg = ModelConfig(vocab_size=50_257, max_seq_len=1024,
                                d_model=768, n_heads=12, d_ff=3072, max_loop_iters=3)
        train_cfg = TrainingConfig(max_steps=100_000, warmup_steps=1000,
                                   batch_size=4, grad_accum_steps=8)
        data_cfg  = DataConfig(max_seq_len=1024)
    elif args.preset == "balanced":
        model_cfg, train_cfg, data_cfg = make_balanced_config()
    elif args.preset == "deep_reasoning":
        model_cfg, train_cfg, data_cfg = make_deep_reasoning_config()
    else:
        model_cfg = ModelConfig()
        train_cfg = TrainingConfig()
        data_cfg  = DataConfig()

    if args.lr         is not None: train_cfg.lr            = args.lr
    if args.batch_size is not None: train_cfg.batch_size    = args.batch_size
    if args.max_steps  is not None: train_cfg.max_steps     = args.max_steps
    if args.resume     is not None: train_cfg.resume_from   = args.resume
    if args.loop_iters is not None: model_cfg.max_loop_iters = args.loop_iters
    if args.grad_ckpt:               model_cfg.use_gradient_checkpointing = True

    if args.seq_len is not None:
        model_cfg.max_seq_len = args.seq_len
        data_cfg.max_seq_len  = args.seq_len

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        train_cfg.mixed_precision = False

    if device.type == "cpu":
        train_cfg.mixed_precision = False
        data_cfg.pin_memory = False

    if args.epochs is not None:
        from data import create_dataloaders as cdl
        tmp, _ = cdl(data_cfg, train_cfg.batch_size)
        steps_per_epoch = len(tmp) // train_cfg.grad_accum_steps
        train_cfg.max_steps = steps_per_epoch * args.epochs
        logger.info("Epochs → %d steps (%d/epoch × %d)",
                    train_cfg.max_steps, steps_per_epoch, args.epochs)
        del tmp

    logger.info("Preset: %s | Device: %s | grad_ckpt: %s",
                args.preset, device, model_cfg.use_gradient_checkpointing)
    train(model_cfg, train_cfg, data_cfg, device)


if __name__ == "__main__":
    main()
