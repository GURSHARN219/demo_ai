"""
generate.py — Interactive text generation from a trained LoopedReasoningLLM.
============================================================================
Loads a checkpoint and runs an interactive prompt loop.

Usage
─────
  python generate.py --checkpoint claude/checkpoints/best.pt
  python generate.py --checkpoint claude/checkpoints/best.pt --temperature 0.7
  python generate.py --checkpoint claude/checkpoints/best.pt --prompt "Once upon a time"
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

from config import ModelConfig, CHECKPOINTS_ROOT
from LoopedReasoningLLM import LoopedReasoningLLM
from data import get_tokenizer
from config import DataConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Load model from checkpoint
# ──────────────────────────────────────────────────────────────────────────────

def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> LoopedReasoningLLM:
    """Load a trained model from a checkpoint file."""
    logger.info("Loading checkpoint: %s", checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Reconstruct model config from saved dict
    cfg_dict = ckpt["model_cfg"]
    model_cfg = ModelConfig(**cfg_dict)

    # Override max_loop_iters and vocab_size from actual weight tensor shapes
    # if dynamic curriculum mutated model.cfg.max_loop_iters at runtime.
    if "model" in ckpt:
        state_dict = ckpt["model"]
        if "loop_step_emb.weight" in state_dict:
            emb_iters = state_dict["loop_step_emb.weight"].shape[0]
            if model_cfg.max_loop_iters != emb_iters:
                logger.info("Updating max_loop_iters from %d to %d to match checkpoint state_dict weight shape",
                            model_cfg.max_loop_iters, emb_iters)
                model_cfg.max_loop_iters = emb_iters
        if "tok_emb.weight" in state_dict:
            vocab_size = state_dict["tok_emb.weight"].shape[0]
            if model_cfg.vocab_size != vocab_size:
                logger.info("Updating vocab_size from %d to %d to match checkpoint state_dict weight shape",
                            model_cfg.vocab_size, vocab_size)
                model_cfg.vocab_size = vocab_size

    logger.info("Model config:")
    logger.info("  d_model=%d, n_heads=%d, n_layers=%d",
                model_cfg.d_model, model_cfg.n_heads, model_cfg.n_layers)
    logger.info("  max_loop_iters=%d, vocab_size=%d",
                model_cfg.max_loop_iters, model_cfg.vocab_size)

    # Create and load model
    model = LoopedReasoningLLM(model_cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    step = ckpt.get("step", "?")
    val_loss = ckpt.get("best_val_loss", "?")
    logger.info("Loaded from step %s (best_val_loss: %s)", step, val_loss)
    logger.info("Parameters: %s", model.num_params())

    return model


# ──────────────────────────────────────────────────────────────────────────────
# Generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_text(
    model: LoopedReasoningLLM,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.9,
    device: torch.device = torch.device("cpu"),
) -> str:
    """Generate text from a prompt string."""
    # Tokenize prompt
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    # Generate
    output_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        eos_token_id=tokenizer.eos_token_id,
    )

    # Decode (skip the prompt tokens for cleaner output)
    generated = output_ids[0, input_ids.shape[1]:].tolist()
    return tokenizer.decode(generated, skip_special_tokens=True)


# ──────────────────────────────────────────────────────────────────────────────
# Interactive loop
# ──────────────────────────────────────────────────────────────────────────────

def interactive_loop(
    model: LoopedReasoningLLM,
    tokenizer,
    device: torch.device,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.9,
):
    """Run an interactive prompt-response loop."""
    print("\n" + "=" * 68)
    print("  LoopedReasoningLLM — Interactive Generator")
    print("=" * 68)
    print(f"  Temperature: {temperature}")
    print(f"  Top-p:       {top_p}")
    print(f"  Max tokens:  {max_new_tokens}")
    print(f"  Device:      {device}")
    print()
    print("  Type your prompt and press Enter.")
    print("  Commands:  /quit  /temp <float>  /topp <float>  /tokens <int>")
    print("=" * 68)
    print()

    while True:
        try:
            prompt = input("📝 Prompt › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not prompt:
            continue

        # ── Commands ──────────────────────────────────────────────────
        if prompt == "/quit":
            print("Goodbye!")
            break
        if prompt.startswith("/temp "):
            try:
                temperature = float(prompt.split()[1])
                print(f"  Temperature set to {temperature}")
            except (IndexError, ValueError):
                print("  Usage: /temp <float>")
            continue
        if prompt.startswith("/topp "):
            try:
                top_p = float(prompt.split()[1])
                print(f"  Top-p set to {top_p}")
            except (IndexError, ValueError):
                print("  Usage: /topp <float>")
            continue
        if prompt.startswith("/tokens "):
            try:
                max_new_tokens = int(prompt.split()[1])
                print(f"  Max tokens set to {max_new_tokens}")
            except (IndexError, ValueError):
                print("  Usage: /tokens <int>")
            continue

        # ── Generate ──────────────────────────────────────────────────
        print()
        import time
        t0 = time.time()

        text = generate_text(
            model, tokenizer, prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            device=device,
        )

        dt = time.time() - t0
        n_tokens = len(tokenizer.encode(text))

        print(f"🤖 Response ({n_tokens} tokens, {dt:.1f}s):")
        print("─" * 60)
        print(text)
        print("─" * 60)
        print()


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate text with a trained LoopedReasoningLLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate.py --checkpoint checkpoints/best.pt
  python generate.py --checkpoint checkpoints/best.pt --temperature 0.7
  python generate.py --checkpoint checkpoints/best.pt --prompt "Once upon a time"
        """,
    )

    p.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint (.pt file)",
    )
    p.add_argument(
        "--device", type=str, default=None,
        help="Device: 'cuda', 'cpu', or 'cuda:N' (default: auto)",
    )
    p.add_argument("--temperature", type=float, default=0.8,    help="Sampling temperature")
    p.add_argument("--top-p",       type=float, default=0.9,    help="Nucleus sampling top-p")
    p.add_argument("--max-tokens",  type=int,   default=256,    help="Max new tokens to generate")
    p.add_argument(
        "--prompt", type=str, default=None,
        help="Single prompt (non-interactive mode). If not set, runs interactive loop.",
    )

    return p.parse_args()


def main():
    if sys.platform.startswith("win"):
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    args = parse_args()

    # ── Device ────────────────────────────────────────────────────────────
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # ── Load model ────────────────────────────────────────────────────────
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        logger.error("Checkpoint not found: %s", ckpt_path)
        sys.exit(1)

    model = load_model(ckpt_path, device)

    # ── Load tokenizer ────────────────────────────────────────────────────
    data_cfg = DataConfig()
    tokenizer = get_tokenizer(data_cfg)

    # ── Generate ──────────────────────────────────────────────────────────
    if args.prompt:
        # Single-shot mode
        text = generate_text(
            model, tokenizer, args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            device=device,
        )
        print(text)
    else:
        # Interactive mode
        interactive_loop(
            model, tokenizer, device,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )


if __name__ == "__main__":
    main()
