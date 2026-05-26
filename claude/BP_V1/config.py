"""
config.py — All configuration dataclasses for LoopedReasoningLLM.

Dataset root is always  <project_root>/datasets/
Checkpoints are stored  <project_root>/checkpoints/
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

# ── Project paths (all relative to this file) ─────────────────────────────────
PROJECT_ROOT   = Path(__file__).parent
DATASETS_ROOT  = PROJECT_ROOT / "datasets"
CHECKPOINTS_ROOT = PROJECT_ROOT / "checkpoints"


# ──────────────────────────────────────────────────────────────────────────────
# Model configuration
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    # ── vocabulary & sequence ──────────────────────────────────────────────
    # 50_257 matches GPT-2 tokenizer (used by default in DataConfig).
    # Change if you swap the tokenizer.
    vocab_size:   int   = 50_257
    max_seq_len:  int   = 512

    # ── model dimensions ───────────────────────────────────────────────────
    d_model:      int   = 512     # hidden size
    n_heads:      int   = 8       # attention heads  (d_model must be divisible)
    d_ff:         int   = 2_048   # SwiGLU inner dim
    n_layers:     int   = 12

    # ── reasoning loop ─────────────────────────────────────────────────────
    # The 4 reasoning layers (0, 1, 10, 11) participate in this loop.
    # Layers 0,1 receive loop_state from the previous iteration;
    # layers 10,11 evaluate and ground the representation.
    max_loop_iters:        int   = 3       # K full passes
    convergence_threshold: float = 5e-3   # early-exit Δ

    # ── regularisation ─────────────────────────────────────────────────────
    dropout: float = 0.1

    # ── thinking types (keep at 7 unless you edit THINKING_TYPES in model.py)
    n_thinking_types: int = 7

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        )
        return self.d_model // self.n_heads


# ──────────────────────────────────────────────────────────────────────────────
# Training configuration
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    # ── optimiser ──────────────────────────────────────────────────────────
    lr:           float = 3e-4
    weight_decay: float = 0.1
    betas:        Tuple[float, float] = (0.9, 0.95)
    eps:          float = 1e-8
    grad_clip:    float = 1.0

    # ── LR schedule (cosine with linear warmup) ────────────────────────────
    warmup_steps:   int   = 500
    max_steps:      int   = 50_000
    lr_min_ratio:   float = 0.1   # final LR = lr * lr_min_ratio

    # ── batch / gradient accumulation ──────────────────────────────────────
    batch_size:       int = 8
    grad_accum_steps: int = 4     # effective batch = batch_size × grad_accum_steps

    # ── mixed precision ────────────────────────────────────────────────────
    mixed_precision: bool = True  # fp16 AMP (automatically disabled on CPU)

    # ── checkpointing & logging ────────────────────────────────────────────
    checkpoint_dir:  Path = field(default_factory=lambda: CHECKPOINTS_ROOT)
    save_every:      int  = 500
    eval_every:      int  = 100
    log_every:       int  = 10
    eval_max_batches: int = 50    # how many val batches to use per eval

    # ── resume ─────────────────────────────────────────────────────────────
    resume_from: Optional[str] = None


# ──────────────────────────────────────────────────────────────────────────────
# Data configuration
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class DataConfig:
    # ── cache location (NOT HuggingFace default ~/.cache) ──────────────────
    datasets_root: Path = field(default_factory=lambda: DATASETS_ROOT)

    # ── which datasets to download and use ────────────────────────────────
    # General language modelling corpus
    use_wikitext:      bool = True    # WikiText-103 (~500K docs)

    # Reasoning-specific datasets
    use_gsm8k:         bool = True    # Grade-school math  (8.5K)
    use_arc:           bool = True    # ARC-Easy + ARC-Challenge (8K)
    use_commonsense_qa: bool = True   # CommonsenseQA (12K)
    use_openbookqa:    bool = True    # OpenBookQA (5K)

    # ── upsampling ─────────────────────────────────────────────────────────
    # Reasoning data is much smaller than wikitext; repeat to balance.
    reasoning_repeat: int = 4

    # ── sequence length ────────────────────────────────────────────────────
    max_seq_len: int = 512

    # ── tokenizer ──────────────────────────────────────────────────────────
    # "gpt2" is a sensible default (50,257 BPE tokens, widely compatible).
    tokenizer_name: str = "gpt2"

    # ── DataLoader ─────────────────────────────────────────────────────────
    num_workers: int = 2
    pin_memory:  bool = True


# ──────────────────────────────────────────────────────────────────────────────
# Convenience factory — small config for quick smoke-tests / CPU runs
# ──────────────────────────────────────────────────────────────────────────────

def make_tiny_config() -> Tuple[ModelConfig, TrainingConfig, DataConfig]:
    """Returns a minimal (CPU-friendly) config for quick iteration."""
    mc = ModelConfig(
        vocab_size   = 50_257,
        max_seq_len  = 128,
        d_model      = 256,
        n_heads      = 8,
        d_ff         = 512,
        max_loop_iters = 2,
    )
    tc = TrainingConfig(
        max_steps        = 200,
        warmup_steps     = 20,
        batch_size       = 4,
        grad_accum_steps = 2,
        mixed_precision  = False,
        save_every       = 100,
        eval_every       = 50,
        log_every        = 10,
    )
    dc = DataConfig(
        max_seq_len      = 128,
        use_wikitext     = True,
        use_gsm8k        = True,
        use_arc          = False,
        use_commonsense_qa = False,
        use_openbookqa   = False,
        reasoning_repeat = 2,
        num_workers      = 0,
        pin_memory       = False,
    )
    return mc, tc, dc
