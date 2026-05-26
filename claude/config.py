"""
config.py v2 — All configuration dataclasses for LoopedReasoningLLM.

Dataset root:    <project_root>/datasets/
Checkpoints:     <project_root>/checkpoints/
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT     = Path(__file__).parent
DATASETS_ROOT    = PROJECT_ROOT / "datasets"
CHECKPOINTS_ROOT = PROJECT_ROOT / "checkpoints"


@dataclass
class ModelConfig:
    vocab_size:   int   = 50_257
    max_seq_len:  int   = 256
    d_model:      int   = 384
    n_heads:      int   = 6
    d_ff:         int   = 1536
    n_layers:     int   = 12
    n_reasoning_layers:    int   = 4
    max_loop_iters:        int   = 3
    convergence_threshold: float = 5e-3
    dropout: float = 0.1
    n_thinking_types: int = 7
    # NEW: toggle gradient checkpointing from CLI or config
    use_gradient_checkpointing: bool = False

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


@dataclass
class TrainingConfig:
    lr:           float = 3e-4
    weight_decay: float = 0.1
    betas:        Tuple[float, float] = (0.9, 0.95)
    eps:          float = 1e-8
    grad_clip:    float = 1.0
    warmup_steps:   int   = 500
    max_steps:      int   = 50_000
    lr_min_ratio:   float = 0.1
    batch_size:       int = 8
    grad_accum_steps: int = 4
    mixed_precision: bool = True
    checkpoint_dir:  Path = field(default_factory=lambda: CHECKPOINTS_ROOT)
    save_every:      int  = 500
    eval_every:      int  = 100
    log_every:       int  = 10
    eval_max_batches: int = 50
    resume_from: Optional[str] = None

    # ENH-13: Progressive loop unrolling curriculum
    # List of (step_threshold, max_loop_iters) pairs, sorted by step.
    # At each step, the highest threshold <= current step determines loop iters.
    # None = disabled (use model's max_loop_iters throughout).
    loop_curriculum: Optional[List[Tuple[int, int]]] = None

    # ENH-7: Auxiliary loop consistency loss weight
    aux_loss_weight: float = 0.1


@dataclass
class DataConfig:
    datasets_root: Path = field(default_factory=lambda: DATASETS_ROOT)

    # ── original datasets ─────────────────────────────────────────────────
    use_wikitext:       bool = False
    use_gsm8k:          bool = True
    use_arc:            bool = True
    use_commonsense_qa: bool = True
    use_openbookqa:     bool = True

    # ── new reasoning-trace datasets ─────────────────────────────────────
    # Recommended to enable all for best reasoning loop training.
    # NOTE: openhermes ~1M examples — do NOT repeat; set reasoning_repeat=1
    #       for that run or it will be very slow to download + tokenise.
    use_metamath:    bool = True  # ~395K math CoT examples
    use_openhermes:  bool = False  # ~1M instruction conversations
    use_hotpotqa:    bool = True  # ~113K multi-hop questions
    use_reclor:      bool = False  # ~6K logical deduction
    use_numina_math: bool = False  # ~860K competition math CoT

    reasoning_repeat: int  = 1
    max_seq_len:      int  = 256
    tokenizer_name:   str  = "gpt2"
    num_workers:      int  = 2
    pin_memory:       bool = True


def make_tiny_config() -> Tuple[ModelConfig, TrainingConfig, DataConfig]:
    """CPU-friendly config for smoke-tests."""
    mc = ModelConfig(
        vocab_size=50_257, max_seq_len=128,
        d_model=256, n_heads=8, d_ff=512, max_loop_iters=2,
    )
    tc = TrainingConfig(
        max_steps=200, warmup_steps=20,
        batch_size=4, grad_accum_steps=2,
        mixed_precision=False, save_every=100, eval_every=50, log_every=10,
    )
    dc = DataConfig(
        max_seq_len=128, use_wikitext=True, use_gsm8k=True,
        use_arc=False, use_commonsense_qa=False, use_openbookqa=False,
        use_metamath=False, use_openhermes=False, use_hotpotqa=False,
        use_reclor=False, use_numina_math=False,
        reasoning_repeat=2, num_workers=0, pin_memory=False,
    )
    return mc, tc, dc


def make_reasoning_config() -> Tuple[ModelConfig, TrainingConfig, DataConfig]:
    """
    Full reasoning-focused config.
    Enables all reasoning-trace datasets for best loop training.
    Designed for RTX 4060 8GB — uses gradient checkpointing.
    """
    mc = ModelConfig(
        vocab_size=50_257, max_seq_len=512,
        d_model=512, n_heads=8, d_ff=2048, max_loop_iters=3,
        use_gradient_checkpointing=True,
    )
    tc = TrainingConfig(
        max_steps=50_000, warmup_steps=500,
        batch_size=4, grad_accum_steps=8,
        mixed_precision=True, save_every=500, eval_every=100, log_every=10,
        loop_curriculum=[(0, 1), (5000, 2), (15000, 3)],
    )
    dc = DataConfig(
        max_seq_len=512, use_wikitext=True, use_gsm8k=True,
        use_arc=True, use_commonsense_qa=True, use_openbookqa=True,
        use_metamath=True, use_openhermes=True, use_hotpotqa=True,
        use_reclor=True, use_numina_math=True,
        reasoning_repeat=4,
    )
    return mc, tc, dc


def make_balanced_config() -> Tuple[ModelConfig, TrainingConfig, DataConfig]:
    mc = ModelConfig(
        vocab_size=50_257, max_seq_len=256,
        d_model=384, n_heads=6, d_ff=1536,
        max_loop_iters=3,
    )
    tc = TrainingConfig(
        max_steps=30_000, warmup_steps=300,
        batch_size=8, grad_accum_steps=4,
        mixed_precision=True,
        save_every=500, eval_every=100, log_every=10,
        loop_curriculum=[(0, 1), (3000, 2), (10000, 3)],
    )
    dc = DataConfig(
        # General language — small amount, just for fluency
        use_wikitext       = True,

        # Reasoning datasets
        use_gsm8k          = True,
        use_arc            = True,
        use_commonsense_qa = True,
        use_openbookqa     = True,

        # New reasoning traces — most important
        use_metamath       = True,
        use_hotpotqa       = True,

        reasoning_repeat   = 15,
        max_seq_len        = 256,
        num_workers        = 2,
    )
    return mc, tc, dc


def make_deep_reasoning_config() -> Tuple[ModelConfig, TrainingConfig, DataConfig]:
    """
    32-layer reasoning-heavy config suggested by the user.
    Contains 12 reasoning layers and 20 standard layers.
    Ideal for complex multi-step reasoning.
    """
    mc = ModelConfig(
        vocab_size=50_257, max_seq_len=256,
        d_model=384, n_heads=6, d_ff=1536,
        n_layers=32, n_reasoning_layers=12,
        max_loop_iters=3,
        use_gradient_checkpointing=True,
    )
    tc = TrainingConfig(
        max_steps=50_000, warmup_steps=500,
        batch_size=4, grad_accum_steps=8,
        mixed_precision=True,
        save_every=500, eval_every=100, log_every=10,
        loop_curriculum=[(0, 1), (3000, 2), (10000, 3)],
    )
    dc = DataConfig(
        # General language
        use_wikitext       = True,

        # Reasoning datasets
        use_gsm8k          = True,
        use_arc            = True,
        use_commonsense_qa = True,
        use_openbookqa     = True,

        # High-quality reasoning traces
        use_metamath       = True,
        use_hotpotqa       = True,
        use_openhermes     = True,  # dialogue & multi-turn reasoning
        use_reclor         = True,  # formal logical deduction

        reasoning_repeat   = 10,
        max_seq_len        = 256,
        num_workers        = 2,
    )
    return mc, tc, dc
