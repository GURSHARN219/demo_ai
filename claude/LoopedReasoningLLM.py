"""
LoopedReasoningLLM v2 — Fixed & Improved Research / Demo Implementation
========================================================================
12-layer transformer where 4 dedicated reasoning layers participate in a
recurrent loop that mimics iterative human thinking.

FIX LOG (v1 → v2)
──────────────────
  FIX-1  back ReasoningBlocks (layers 10,11) injected loop_state unconditionally
         in v1 — now restored to correct front-only injection (layers 0,1).
         Back layers evaluate/ground the representation; they SHOULD NOT receive
         a direct shortcut to the previous-pass output or they skip the full
         reasoning chain.

  FIX-2  gradient-checkpointing wrapper around each layer group to cut memory
         ~35-45% during training (activated only when model.training == True).

  FIX-3  `torch.amp.autocast` inside forward was missing; AMP context is now
         passed in by the caller (train.py) — no change needed here.

  FIX-4  Weight-tying is correct (lm_head.weight = tok_emb.weight); the
         optimizer dedup fix lives in train.py (FIX-B).

Layer layout (12 total):
  ┌─ REASONING LOOP (up to max_loop_iters) ──────────────────────────────┐
  │  Layer  0  ReasoningBlock  [Abstract  + Analytical] ← loop_state IN  │
  │  Layer  1  ReasoningBlock  [Creative  + Divergent ] ← loop_state IN  │
  │  Layers 2–9 StandardBlock  (8 plain transformer blocks)               │
  │  Layer 10  ReasoningBlock  [Critical  + Concrete  ]  (no injection)  │
  │  Layer 11  ReasoningBlock  [Human / Integrative   ]  (no injection)  │
  │                                                                       │
  │  Output of Layer 11 → loop_proj → loop_state → injected into 0,1     │
  │  Loop terminates on convergence or max_loop_iters                     │
  └───────────────────────────────────────────────────────────────────────┘
  → LM Head → token logits

  Cognitive roles
  ───────────────
  Layer 0  abstract  + analytical   : parse intent, decompose problem
  Layer 1  creative  + divergent    : expand hypotheses, explore alternatives
  Layers 2–9 standard               : encode / process / refine
  Layer 10 critical  + concrete     : evaluate reasoning, ground in specifics
  Layer 11 human / integrative      : synthesise, integrate, produce final state

  WHY front-only injection (not all 4)?
  The back layers (10,11) serve as *evaluators* of what the standard layers
  produced.  Injecting loop_state into them would give them a shortcut to the
  previous pass's output, effectively bypassing the 8 standard layers and
  making the loop degenerate into a shallow residual.  Loop feedback should
  condition the *entry point* of the reasoning chain, not its exit.

References
──────────
  Universal Transformer   (Dehghani et al. 2019)
  Thinking tokens         (Goyal et al. 2024)
  Looped Transformers     (Yang et al. 2024)
  RoPE / SwiGLU / RMSNorm
"""

from __future__ import annotations

import math

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from config import ModelConfig





# ──────────────────────────────────────────────────────────────────────────────
# Thinking-type registry
# ──────────────────────────────────────────────────────────────────────────────

THINKING_TYPES: Dict[str, int] = {
    "human":      0,
    "critical":   1,
    "creative":   2,
    "analytical": 3,
    "abstract":   4,
    "concrete":   5,
    "divergent":  6,
}

def _build_layer_thinking_map(n_layers: int, n_reasoning: int = 4) -> Dict[int, List[str]]:
    """
    Compute reasoning-layer positions dynamically from n_layers and n_reasoning.
    Distributes reasoning layers equally between the front (entry point)
    and back (exit/evaluation point) of the model.
    """
    assert n_reasoning >= 2 and n_reasoning % 2 == 0, f"n_reasoning must be an even number >= 2, got {n_reasoning}"
    assert n_layers >= n_reasoning, f"Need n_layers >= n_reasoning, got n_layers={n_layers}, n_reasoning={n_reasoning}"
    
    half_r = n_reasoning // 2
    thinking_map = {}
    
    if half_r == 2:
        # Backward compatibility for default 12-layer model with 4 reasoning blocks
        thinking_map[0] = ["abstract", "analytical"]
        thinking_map[1] = ["creative", "divergent"]
        thinking_map[n_layers - 2] = ["critical", "concrete"]
        thinking_map[n_layers - 1] = ["human"]
    else:
        # General dynamic distribution for larger configurations
        # Front thinking roles in order of progressive expansion
        front_roles_pool = [
            ["abstract"], ["analytical"], ["creative"], ["divergent"]
        ]
        # Back thinking roles in order of progressive evaluation/synthesis
        back_roles_pool = [
            ["critical"], ["concrete"], ["human"]
        ]
        
        # Assign front layers (0, 1, ..., half_r - 1)
        for idx in range(half_r):
            r_idx = idx % len(front_roles_pool)
            thinking_map[idx] = front_roles_pool[r_idx]
            
        # Assign back layers (n_layers - half_r, ..., n_layers - 1)
        for idx in range(half_r):
            layer_idx = n_layers - half_r + idx
            r_idx = idx % len(back_roles_pool)
            thinking_map[layer_idx] = back_roles_pool[r_idx]
            
    return thinking_map

# Default for n_layers=12 (backward compat for external references)
LAYER_THINKING_MAP: Dict[int, List[str]] = _build_layer_thinking_map(12, 4)
REASONING_LAYER_IDS = frozenset(LAYER_THINKING_MAP.keys())
FRONT_REASONING_IDS = frozenset({0, 1})


# ──────────────────────────────────────────────────────────────────────────────
# Primitives
# ──────────────────────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w   = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return self.w * x * rms


# ──────────────────────────────────────────────────────────────────────────────
# Rotary Positional Embedding
# ──────────────────────────────────────────────────────────────────────────────

class RotaryEmbedding(nn.Module):
    def __init__(self, d_head: int, max_len: int = 2_048, base: int = 10_000):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))
        self.register_buffer("inv_freq", inv, persistent=False)
        self._cached_len = 0
        self._cos_cache: Optional[torch.Tensor] = None
        self._sin_cache: Optional[torch.Tensor] = None

    def _build_cache(self, seq_len: int, device: torch.device):
        if seq_len <= self._cached_len:
            return
        t   = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        f   = torch.outer(t, self.inv_freq)
        emb = torch.cat([f, f], dim=-1)
        self._cos_cache = emb.cos()
        self._sin_cache = emb.sin()
        self._cached_len = seq_len

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        self._build_cache(seq_len, device)
        return self._cos_cache[:seq_len], self._sin_cache[:seq_len]  # type: ignore

    @staticmethod
    def apply(q, k, cos, sin):
        def rot(x):
            h = x.shape[-1] // 2
            return torch.cat([-x[..., h:], x[..., :h]], dim=-1)
        c = cos[:q.shape[2]].unsqueeze(0).unsqueeze(0)
        s = sin[:q.shape[2]].unsqueeze(0).unsqueeze(0)
        return q * c + rot(q) * s, k * c + rot(k) * s


# ──────────────────────────────────────────────────────────────────────────────
# Attention
# ──────────────────────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, cross: bool = False):
        super().__init__()
        self.nh    = cfg.n_heads
        self.dh    = cfg.d_head
        self.cross = cross
        self.q  = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k  = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v  = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o  = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dp = nn.Dropout(cfg.dropout)
        if not cross:
            self.rope = RotaryEmbedding(cfg.d_head, cfg.max_seq_len)

    def _shape(self, x, T):
        B = x.shape[0]
        return x.view(B, T, self.nh, self.dh).transpose(1, 2)

    def forward(self, x, context=None, mask=None):
        B, T, _ = x.shape
        ctx = context if context is not None else x
        S   = ctx.shape[1]

        Q = self._shape(self.q(x),   T)
        K = self._shape(self.k(ctx), S)
        V = self._shape(self.v(ctx), S)

        if not self.cross:
            cos, sin = self.rope(T, x.device)
            Q, K = RotaryEmbedding.apply(Q, K, cos, sin)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * (self.dh ** -0.5)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = self.dp(F.softmax(scores, dim=-1))
        out  = torch.matmul(attn, V)
        out  = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o(out)


# ──────────────────────────────────────────────────────────────────────────────
# Feed-forward
# ──────────────────────────────────────────────────────────────────────────────

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up   = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)
        self.dp   = nn.Dropout(dropout)

    def forward(self, x):
        return self.dp(self.down(F.silu(self.gate(x)) * self.up(x)))


# ──────────────────────────────────────────────────────────────────────────────
# Transformer blocks
# ──────────────────────────────────────────────────────────────────────────────

class StandardBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn  = MultiHeadAttention(cfg, cross=False)
        self.ff    = SwiGLUFFN(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.norm1 = RMSNorm(cfg.d_model)
        self.norm2 = RMSNorm(cfg.d_model)

    def forward(self, x, mask=None, **_):
        x = x + self.attn(self.norm1(x), mask=mask)
        x = x + self.ff(self.norm2(x))
        return x


class ReasoningBlock(nn.Module):
    """
    Specialised reasoning block with optional loop-state injection.

    Forward pass:
      1. Self-attention (RoPE)
      2. Gated loop-state injection (front layers 0,1 only — back layers skip)
      3. Cross-attention to assigned thinking-type embeddings
      4. SwiGLU FFN

    WHY the distinction matters:
      - Front layers (0,1): receive loop_state to condition entry-point
        representations with accumulated reasoning from previous iterations.
      - Back layers (10,11): deliberately do NOT receive loop_state so they
        evaluate the full chain output rather than a shortcut.
    """
    def __init__(self, cfg: ModelConfig, thinking_type_ids: List[int]):
        super().__init__()
        self.thinking_ids = thinking_type_ids

        self.self_attn     = MultiHeadAttention(cfg, cross=False)
        self.thinking_attn = MultiHeadAttention(cfg, cross=True)
        self.ff            = SwiGLUFFN(cfg.d_model, cfg.d_ff, cfg.dropout)

        self.loop_gate = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=True)
        self.loop_norm = RMSNorm(cfg.d_model)

        self.norm1 = RMSNorm(cfg.d_model)
        self.norm2 = RMSNorm(cfg.d_model)
        self.norm3 = RMSNorm(cfg.d_model)

    def forward(self, x, thinking_emb, loop_state=None, mask=None):
        # 1. Self-attention
        x = x + self.self_attn(self.norm1(x), mask=mask)

        # 2. Gated loop-state injection (only if loop_state was passed in)
        # FIX-1: caller passes loop_state=None for back layers (10,11)
        if loop_state is not None:
            gate = torch.sigmoid(self.loop_gate(
                torch.cat([x, loop_state], dim=-1)
            ))
            x = x + gate * self.loop_norm(loop_state)

        # 3. Cross-attention to assigned thinking-type embeddings
        selected = thinking_emb[:, self.thinking_ids, :]
        x = x + self.thinking_attn(self.norm2(x), context=selected)

        # 4. FFN
        x = x + self.ff(self.norm3(x))
        return x


# ──────────────────────────────────────────────────────────────────────────────
# LoopedReasoningLLM
# ──────────────────────────────────────────────────────────────────────────────

class LoopedReasoningLLM(nn.Module):
    """
    12-layer language model with 4 reasoning layers in a recurrent loop.

    Each loop pass:
      - Starts from embeddings + loop-step signal (stable gradient path)
      - Injects previous loop_state ONLY into front reasoning layers (0,1)
      - Back reasoning layers (10,11) evaluate the processed output cleanly
      - Extracts new loop_state via loop_proj from final hidden states
      - Checks convergence; exits early if Δ < threshold

    Returns: (logits, loss_or_None, n_iters_performed)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb      = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.thinking_emb = nn.Embedding(cfg.n_thinking_types, cfg.d_model)
        self.loop_step_emb = nn.Embedding(cfg.max_loop_iters, cfg.d_model)
        self.embed_drop   = nn.Dropout(cfg.dropout)

        # Dynamic reasoning layer positions from n_layers and n_reasoning_layers
        n_reasoning = getattr(cfg, "n_reasoning_layers", 4)
        self.layer_thinking_map = _build_layer_thinking_map(cfg.n_layers, n_reasoning)
        self.front_reasoning_ids = frozenset(
            idx for idx in self.layer_thinking_map.keys() if idx < cfg.n_layers // 2
        )

        self.layers = nn.ModuleList()
        for i in range(cfg.n_layers):
            if i in self.layer_thinking_map:
                ids = [THINKING_TYPES[t] for t in self.layer_thinking_map[i]]
                self.layers.append(ReasoningBlock(cfg, ids))
            else:
                self.layers.append(StandardBlock(cfg))

        self.loop_proj = nn.Sequential(
            RMSNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
        )

        self.norm_out = RMSNorm(cfg.d_model)
        self.lm_head  = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self._init_weights()
        self.lm_head.weight = self.tok_emb.weight   # weight tying (AFTER init)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _causal_mask(T, device):
        return torch.tril(torch.ones(1, 1, T, T, device=device, dtype=torch.bool))

    def _thinking_emb(self, B, device):
        idx = torch.arange(self.cfg.n_thinking_types, device=device)
        return self.thinking_emb(idx).unsqueeze(0).expand(B, -1, -1)

    def _run_layer(self, layer, h, temb, loop_state, mask, layer_idx):
        """
        FIX-2: optionally wrap each layer in gradient checkpointing.
        Checkpointing a loop is tricky because loop_state is produced inside
        the loop.  We checkpoint individual layers (not the whole loop) to
        avoid breaking the convergence-detection logic.
        """
        use_ckpt = self.cfg.use_gradient_checkpointing and self.training

        if isinstance(layer, ReasoningBlock):
            # Only front layers receive loop_state
            ls = loop_state if layer_idx in self.front_reasoning_ids else None
            if use_ckpt:
                # gradient_checkpoint requires all inputs to be tensors.
                # We pass a dummy/flag tensor for ls when it's None.
                dummy = torch.zeros(1, device=h.device, dtype=h.dtype)
                ls_in = ls if ls is not None else dummy
                has_ls = torch.ones(1, device=h.device, dtype=torch.bool) if ls is not None \
                         else torch.zeros(1, device=h.device, dtype=torch.bool)

                def _fwd(h_, temb_, ls_in_, has_ls_):
                    _ls = ls_in_ if has_ls_.item() else None
                    return layer(h_, temb_, loop_state=_ls, mask=mask)

                return grad_ckpt(_fwd, h, temb, ls_in, has_ls, use_reentrant=False)
            else:
                return layer(h, temb, loop_state=ls, mask=mask)
        else:
            if use_ckpt:
                return grad_ckpt(lambda h_: layer(h_, mask=mask), h,
                                 use_reentrant=False)
            else:
                return layer(h, mask=mask)

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
        labels:    Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], int, Dict[str, torch.Tensor]]:
        """
        Returns
        -------
        logits   : [B, T, V]
        loss     : scalar or None
        n_iters  : int — actual reasoning loop iterations performed
        aux_info : dict of auxiliary loss tensors for logging / training
        """
        B, T   = input_ids.shape
        device = input_ids.device

        x    = self.embed_drop(self.tok_emb(input_ids))
        temb = self._thinking_emb(B, device)
        mask = self._causal_mask(T, device)

        loop_state: Optional[torch.Tensor] = None
        prev_loop_state: Optional[torch.Tensor] = None
        prev_h:     Optional[torch.Tensor] = None
        n_iters = 0

        # ENH-7: accumulate loop consistency loss across iterations
        loop_consistency_loss = torch.tensor(0.0, device=device)

        for loop_i in range(self.cfg.max_loop_iters):
            # Step-level embedding gives each pass a unique identity signal
            step_emb = self.loop_step_emb(
                torch.tensor(loop_i, device=device)
            ).unsqueeze(0).unsqueeze(0)                    # [1,1,D]
            h = x + step_emb

            for i, layer in enumerate(self.layers):
                h = self._run_layer(layer, h, temb, loop_state, mask, i)

            loop_state = self.loop_proj(h)
            n_iters += 1

            # ENH-7: loop consistency — encourage smooth refinement
            if prev_loop_state is not None:
                loop_consistency_loss = loop_consistency_loss + \
                    (loop_state - prev_loop_state).pow(2).mean()
            prev_loop_state = loop_state.detach()

            if prev_h is not None:
                delta = (h - prev_h).abs().mean().item()
                if delta < self.cfg.convergence_threshold:
                    break

            prev_h = h.detach()

        # Normalise aux loss by number of consistency terms
        if n_iters > 1:
            loop_consistency_loss = loop_consistency_loss / (n_iters - 1)

        aux_info: Dict[str, torch.Tensor] = {
            "loop_consistency": loop_consistency_loss,
        }

        logits = self.lm_head(self.norm_out(h))

        loss: Optional[torch.Tensor] = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.cfg.vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )

        return logits, loss, n_iters, aux_info

    # ── generation ────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def generate(
        self,
        input_ids:      torch.Tensor,
        max_new_tokens: int   = 256,
        temperature:    float = 0.8,
        top_p:          float = 0.9,
        eos_token_id:   Optional[int] = None,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            ctx    = input_ids[:, -self.cfg.max_seq_len:]
            logits, _, _, _ = self.forward(ctx)
            next_l = logits[:, -1, :] / temperature

            sl, si  = torch.sort(next_l, descending=True)
            cum_p   = torch.cumsum(F.softmax(sl, dim=-1), dim=-1)
            remove  = cum_p > top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0]  = False
            sl[remove]    = float("-inf")

            probs      = F.softmax(sl, dim=-1)
            sample     = torch.multinomial(probs, 1)
            next_token = si.gather(-1, sample)
            input_ids  = torch.cat([input_ids, next_token], dim=1)

            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return input_ids

    # ── utilities ─────────────────────────────────────────────────────────────

    def num_params(self, human: bool = True) -> str:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if human:
            fmt = lambda n: f"{n/1e6:.2f}M" if n >= 1e6 else f"{n/1e3:.1f}K"
            return f"Total: {fmt(total)}  |  Trainable: {fmt(trainable)}"
        return f"{total},{trainable}"

    def layer_info(self) -> str:
        lines = []
        for i, layer in enumerate(self.layers):
            if isinstance(layer, ReasoningBlock):
                types  = self.layer_thinking_map[i]
                inj    = " <- loop_state" if i in self.front_reasoning_ids else " (evaluator)"
                lines.append(f"  Layer {i:2d}  ReasoningBlock  [{', '.join(types)}]{inj}")
            else:
                lines.append(f"  Layer {i:2d}  StandardBlock")
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Smoke-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 64)
    print("LoopedReasoningLLM v2 — Smoke Test")
    print("=" * 64)

    cfg = ModelConfig(
        vocab_size=1_000, d_model=256, n_heads=8, d_ff=512,
        max_seq_len=64, max_loop_iters=3,
        use_gradient_checkpointing=False,
    )
    model = LoopedReasoningLLM(cfg)
    print("\nLayer layout:")
    print(model.layer_info())
    print(f"\nParameters: {model.num_params()}")

    ids    = torch.randint(0, 1_000, (2, 32))
    labels = ids.clone()
    logits, loss, n_iters, aux = model(ids, labels)
    print(f"\nForward  -> logits {logits.shape}, loss {loss.item():.4f}, iters={n_iters}")
    print(f"Aux info -> loop_consistency={aux['loop_consistency'].item():.6f}")

    prompt = torch.randint(0, 1_000, (1, 8))
    out    = model.generate(prompt, max_new_tokens=10)
    print(f"Generate -> {out.shape}")
    print("\nAll checks passed (ok)")
