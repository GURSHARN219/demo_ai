"""
LoopedReasoningLLM — Research / Demo Implementation
====================================================
A 12-layer transformer where 4 dedicated *reasoning layers* participate in a
recurrent loop that mimics iterative human thinking before producing output.

Layer layout (12 total):
  ┌─ REASONING LOOP (up to max_loop_iters) ──────────────────────────┐
  │  Layer  0  ReasoningBlock  [Abstract  + Analytical thinking]      │
  │  Layer  1  ReasoningBlock  [Creative  + Divergent  thinking]      │
  │  Layers 2-9 StandardBlock  (8 plain transformer blocks)           │
  │  Layer 10  ReasoningBlock  [Critical  + Concrete   thinking]      │
  │  Layer 11  ReasoningBlock  [Human / Integrative    thinking]      │
  │                                                                   │
  │  Output of Layer 11 → loop_state → injected into Layer 0,1       │
  │  Loop terminates on convergence or max_loop_iters                 │
  └───────────────────────────────────────────────────────────────────┘
  → LM Head → token logits

Thinking-type cross-attention
  Each reasoning block cross-attends to a *subset* of 7 learned
  thinking-type embeddings, conditioning the block's representations
  on a particular cognitive "mode":
    0 human      — integrative / metacognitive
    1 critical   — evaluation, fact-checking, verification
    2 creative   — novel generation, analogies
    3 analytical — decomposition, logical structure
    4 abstract   — generalisation, pattern recognition
    5 concrete   — grounding, specifics, examples
    6 divergent  — exploration, alternatives, brainstorming

References / inspirations
  Universal Transformer          (Dehghani et al. 2019)
  Thinking tokens / implicit CoT (Goyal et al. 2024)
  Looped Transformers            (Yang et al. 2024)
  RoPE / SwiGLU / RMSNorm       (Su et al. / LLaMA / Zhang et al.)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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

# Which cognitive modes each reasoning layer activates
LAYER_THINKING_MAP: Dict[int, List[str]] = {
    0:  ["abstract",  "analytical"],   # front-1: parse intent & decompose
    1:  ["creative",  "divergent"],    # front-2: expand hypotheses
    10: ["critical",  "concrete"],     # back-1:  evaluate & ground
    11: ["human"],                     # back-2:  integrate & finalise
}

REASONING_LAYER_IDS = frozenset(LAYER_THINKING_MAP.keys())
FRONT_REASONING_IDS = frozenset({0, 1})


# ──────────────────────────────────────────────────────────────────────────────
# Primitives
# ──────────────────────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    """Root-Mean-Square Layer Norm (no centering, stable and fast)."""
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w   = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return self.w * x * rms


# ──────────────────────────────────────────────────────────────────────────────
# Rotary Positional Embedding (RoPE)
# ──────────────────────────────────────────────────────────────────────────────

class RotaryEmbedding(nn.Module):
    def __init__(self, d_head: int, max_len: int = 2_048, base: int = 10_000):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))
        self.register_buffer("inv_freq", inv, persistent=False)
        self._cached_len = 0
        self._cos_cache: Optional[torch.Tensor] = None
        self._sin_cache: Optional[torch.Tensor] = None
        self.max_len = max_len

    def _build_cache(self, seq_len: int, device: torch.device):
        if seq_len <= self._cached_len:
            return
        t    = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        f    = torch.outer(t, self.inv_freq)
        emb  = torch.cat([f, f], dim=-1)
        self._cos_cache = emb.cos()
        self._sin_cache = emb.sin()
        self._cached_len = seq_len

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        self._build_cache(seq_len, device)
        return self._cos_cache[:seq_len], self._sin_cache[:seq_len]   # type: ignore

    @staticmethod
    def apply(q: torch.Tensor, k: torch.Tensor,
              cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        def rot(x: torch.Tensor) -> torch.Tensor:
            h = x.shape[-1] // 2
            return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

        c = cos[:q.shape[2]].unsqueeze(0).unsqueeze(0)   # [1,1,T,D]
        s = sin[:q.shape[2]].unsqueeze(0).unsqueeze(0)
        return q * c + rot(q) * s, k * c + rot(k) * s


# ──────────────────────────────────────────────────────────────────────────────
# Attention
# ──────────────────────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Multi-head attention supporting both self-attention (with RoPE) and
    cross-attention (no RoPE, context sequence can differ in length).
    """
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

    def _shape(self, x: torch.Tensor, T: int) -> torch.Tensor:
        B = x.shape[0]
        return x.view(B, T, self.nh, self.dh).transpose(1, 2)   # [B,H,T,D]

    def forward(
        self,
        x:       torch.Tensor,
        context: Optional[torch.Tensor] = None,
        mask:    Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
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
    """SwiGLU: FFN(x) = down(SiLU(gate(x)) ⊙ up(x))."""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up   = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)
        self.dp   = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dp(self.down(F.silu(self.gate(x)) * self.up(x)))


# ──────────────────────────────────────────────────────────────────────────────
# Transformer blocks
# ──────────────────────────────────────────────────────────────────────────────

class StandardBlock(nn.Module):
    """Pre-norm transformer block (RMSNorm + MHA + SwiGLU)."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn  = MultiHeadAttention(cfg, cross=False)
        self.ff    = SwiGLUFFN(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.norm1 = RMSNorm(cfg.d_model)
        self.norm2 = RMSNorm(cfg.d_model)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None, **_) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask=mask)
        x = x + self.ff(self.norm2(x))
        return x


class ReasoningBlock(nn.Module):
    """
    Specialised reasoning block.

    Forward pass:
      1. Self-attention      — standard masked attention + RoPE
      2. Loop-gate injection — sigmoid gate blends in loop_state from
                               previous iteration (front layers only)
      3. Thinking cross-attn — cross-attend to the subset of
                               thinking-type embeddings assigned to
                               this layer
      4. SwiGLU FFN          — non-linear mixing

    The loop gate is a learned linear layer that outputs element-wise
    weights in [0,1] controlling how much of the previous-iteration
    context is fused into the current representation.
    """
    def __init__(self, cfg: ModelConfig, thinking_type_ids: List[int]):
        super().__init__()
        self.thinking_ids = thinking_type_ids

        self.self_attn     = MultiHeadAttention(cfg, cross=False)
        self.thinking_attn = MultiHeadAttention(cfg, cross=True)
        self.ff            = SwiGLUFFN(cfg.d_model, cfg.d_ff, cfg.dropout)

        # Loop-state gate: [x ‖ loop_state] → sigmoid weights over d_model
        self.loop_gate = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=True)
        self.loop_norm = RMSNorm(cfg.d_model)

        self.norm1 = RMSNorm(cfg.d_model)
        self.norm2 = RMSNorm(cfg.d_model)
        self.norm3 = RMSNorm(cfg.d_model)

    def forward(
        self,
        x:            torch.Tensor,
        thinking_emb: torch.Tensor,
        loop_state:   Optional[torch.Tensor] = None,
        mask:         Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        # 1. Self-attention
        x = x + self.self_attn(self.norm1(x), mask=mask)

        # 2. Gated loop-state injection
        if loop_state is not None:
            gate = torch.sigmoid(self.loop_gate(
                torch.cat([x, loop_state], dim=-1)          # [B, T, 2D]
            ))                                               # [B, T, D]
            x = x + gate * self.loop_norm(loop_state)

        # 3. Cross-attention to assigned thinking-type embeddings
        selected = thinking_emb[:, self.thinking_ids, :]    # [B, k, D]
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

    The model performs up to `max_loop_iters` full passes through all 12
    layers.  Each pass:
      - Starts from the original token embeddings (stable gradient path)
      - Injects the previous pass's loop_state into front reasoning layers
      - Extracts a new loop_state from the final hidden states
      - Checks for convergence; exits early if Δ < threshold

    After the loop finishes, the last hidden states are projected to logits
    via a tied embedding LM head.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # Embeddings
        self.tok_emb      = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.thinking_emb = nn.Embedding(cfg.n_thinking_types, cfg.d_model)
        self.embed_drop   = nn.Dropout(cfg.dropout)
        self.loop_step_emb = nn.Embedding(cfg.max_loop_iters, cfg.d_model)

        # Build 12 layers
        self.layers = nn.ModuleList()
        for i in range(cfg.n_layers):
            if i in LAYER_THINKING_MAP:
                ids = [THINKING_TYPES[t] for t in LAYER_THINKING_MAP[i]]
                self.layers.append(ReasoningBlock(cfg, ids))
            else:
                self.layers.append(StandardBlock(cfg))

        # Loop-state projector: transform final hidden states for next iteration
        self.loop_proj = nn.Sequential(
            RMSNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
        )

        # Output
        self.norm_out = RMSNorm(cfg.d_model)
        self.lm_head  = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight               # weight tying

        self._init_weights()

    # ── initialisation ────────────────────────────────────────────────────────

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
    def _causal_mask(T: int, device: torch.device) -> torch.Tensor:
        return torch.tril(torch.ones(1, 1, T, T, device=device, dtype=torch.bool))

    def _thinking_emb(self, B: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(self.cfg.n_thinking_types, device=device)
        return self.thinking_emb(idx).unsqueeze(0).expand(B, -1, -1)

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,                # [B, T]
        labels:    Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], int]:

        B, T   = input_ids.shape
        device = input_ids.device

        x    = self.embed_drop(self.tok_emb(input_ids))   # [B, T, D]
        temb = self._thinking_emb(B, device)               # [B, 7, D]
        mask = self._causal_mask(T, device)

        loop_state: Optional[torch.Tensor] = None
        prev_h:     Optional[torch.Tensor] = None
        n_iters = 0

        for loop_i in range(self.cfg.max_loop_iters):
            # Restart from embeddings + inject iteration-step signal
            step_emb = self.loop_step_emb(
                torch.tensor(loop_i, device=device)
            ).unsqueeze(0).unsqueeze(0)                       # [1, 1, D]
            h = x + step_emb  # loop_state carries inter-iteration memory

            for i, layer in enumerate(self.layers):
                if isinstance(layer, ReasoningBlock):
                    h = layer(h, temb, loop_state=loop_state, mask=mask)
                else:
                    h = layer(h, mask=mask)

            # Project hidden states to loop state for next iteration
            loop_state = self.loop_proj(h)
            n_iters += 1

            # Early exit on convergence
            if prev_h is not None:
                delta = (h - prev_h).abs().mean().item()
                if delta < self.cfg.convergence_threshold:
                    break

            prev_h = h.detach()

        # ── output ────────────────────────────────────────────────────────────
        logits = self.lm_head(self.norm_out(h))             # [B, T, V]

        loss: Optional[torch.Tensor] = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.cfg.vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss, n_iters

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
            ctx     = input_ids[:, -self.cfg.max_seq_len:]
            logits, _, _ = self.forward(ctx)
            next_l  = logits[:, -1, :] / temperature

            # Top-p nucleus sampling
            sl, si  = torch.sort(next_l, descending=True)
            cum_p   = torch.cumsum(F.softmax(sl, dim=-1), dim=-1)
            remove  = cum_p > top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0]  = False
            sl[remove]    = float("-inf")

            probs      = F.softmax(sl, dim=-1)
            sample     = torch.multinomial(probs, 1)
            next_token = si.gather(-1, sample)             # [B, 1]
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
                types = LAYER_THINKING_MAP[i]
                lines.append(f"  Layer {i:2d}  ReasoningBlock  [{', '.join(types)}]")
            else:
                lines.append(f"  Layer {i:2d}  StandardBlock")
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Training utilities
# ──────────────────────────────────────────────────────────────────────────────

def build_optimizer(
    model: LoopedReasoningLLM,
    lr:         float = 3e-4,
    weight_decay: float = 0.1,
) -> torch.optim.AdamW:
    """AdamW with weight-decay applied only to matrix params (not norms/biases)."""
    decay_params     = [p for n, p in model.named_parameters()
                        if p.requires_grad and p.ndim >= 2]
    no_decay_params  = [p for n, p in model.named_parameters()
                        if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": weight_decay},
         {"params": no_decay_params, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), eps=1e-8,
    )


def train_step(
    model:     LoopedReasoningLLM,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    labels:    torch.Tensor,
    grad_clip: float = 1.0,
    scaler:    Optional[torch.cuda.amp.GradScaler] = None,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    if scaler is not None:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            _, loss, _ = model(input_ids, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        _, loss, _ = model(input_ids, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    return loss.item()


# ──────────────────────────────────────────────────────────────────────────────
# Quick smoke-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("LoopedReasoningLLM — Smoke Test")
    print("=" * 60)

    # Small config for CPU demo
    cfg = ModelConfig(
        vocab_size   = 1_000,
        d_model      = 256,
        n_heads      = 8,
        d_ff         = 512,
        max_seq_len  = 128,
        max_loop_iters = 3,
    )

    model = LoopedReasoningLLM(cfg)
    print("\nLayer layout:")
    print(model.layer_info())
    print(f"\nParameters: {model.num_params()}")

    # Forward pass
    ids    = torch.randint(0, 1_000, (2, 64))
    labels = ids.clone()
    logits, loss, iters = model(ids, labels)
    print(f"\nForward  -> logits {logits.shape}, loss {loss.item():.4f}, loops {iters}")

    # Generation
    prompt = torch.randint(0, 1_000, (1, 10))
    out    = model.generate(prompt, max_new_tokens=20, temperature=1.0)
    print(f"Generate -> {out.shape}  (10 prompt + 20 new)")

    # Training step
    opt    = build_optimizer(model, lr=3e-4)
    loss_v = train_step(model, opt, ids, labels)
    print(f"Train    -> loss after 1 step: {loss_v:.4f}")

    print("\nAll checks passed!")
