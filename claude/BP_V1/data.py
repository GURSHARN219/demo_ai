"""
data.py — Dataset downloading, tokenisation, and DataLoader creation.
======================================================================
All datasets are downloaded to  <project_root>/datasets/  via the
``cache_dir`` parameter — the default HuggingFace cache is NEVER used.

Supported corpora
─────────────────
 WikiText-103       general language modelling
 GSM8K              grade-school math (reasoning)
 ARC                AI2 Reasoning Challenge (reasoning)
 CommonsenseQA      commonsense reasoning
 OpenBookQA         open-book science questions (reasoning)
"""

from __future__ import annotations

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader

from config import DataConfig, DATASETS_ROOT

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Tokeniser helper
# ──────────────────────────────────────────────────────────────────────────────

_TOKENIZER_CACHE = None  # module-level singleton


def get_tokenizer(cfg: DataConfig):
    """
    Return a fast BPE tokenizer.  Downloaded once into <datasets_root>/tokenizer/.
    """
    global _TOKENIZER_CACHE
    if _TOKENIZER_CACHE is not None:
        return _TOKENIZER_CACHE

    from transformers import AutoTokenizer

    tok_dir = cfg.datasets_root / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)

    # Point the HF hub cache into our project tree
    os.environ["HF_HOME"] = str(cfg.datasets_root / "_hf_home")

    tok = AutoTokenizer.from_pretrained(
        cfg.tokenizer_name,
        cache_dir=str(tok_dir),
    )

    # GPT-2 tokenizer has no pad token by default — set it to eos
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    _TOKENIZER_CACHE = tok
    logger.info("Tokenizer loaded: %s  (vocab=%d)", cfg.tokenizer_name, tok.vocab_size)
    return tok


# ──────────────────────────────────────────────────────────────────────────────
# Dataset downloading  (all go into  datasets/  )
# ──────────────────────────────────────────────────────────────────────────────

def _cache_dir(cfg: DataConfig) -> str:
    """Return the project-local cache directory as a string."""
    d = cfg.datasets_root / "raw"
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def _load_wikitext(cfg: DataConfig):
    """WikiText-103 raw — general language modelling."""
    from datasets import load_dataset
    logger.info("Loading WikiText-103 …")
    ds = load_dataset(
        "wikitext",
        "wikitext-103-raw-v1",
        cache_dir=_cache_dir(cfg),
    )
    return ds


def _load_gsm8k(cfg: DataConfig):
    """GSM8K — grade-school math reasoning."""
    from datasets import load_dataset
    logger.info("Loading GSM8K …")
    ds = load_dataset(
        "openai/gsm8k",
        "main",
        cache_dir=_cache_dir(cfg),
    )
    return ds


def _load_arc(cfg: DataConfig):
    """ARC-Easy + ARC-Challenge — science reasoning."""
    from datasets import load_dataset
    logger.info("Loading ARC …")
    easy = load_dataset(
        "allenai/ai2_arc",
        "ARC-Easy",
        cache_dir=_cache_dir(cfg),
    )
    challenge = load_dataset(
        "allenai/ai2_arc",
        "ARC-Challenge",
        cache_dir=_cache_dir(cfg),
    )
    return easy, challenge


def _load_commonsense_qa(cfg: DataConfig):
    """CommonsenseQA — commonsense reasoning."""
    from datasets import load_dataset
    logger.info("Loading CommonsenseQA …")
    ds = load_dataset(
        "tau/commonsense_qa",
        cache_dir=_cache_dir(cfg),
    )
    return ds


def _load_openbookqa(cfg: DataConfig):
    """OpenBookQA — open-book science questions."""
    from datasets import load_dataset
    logger.info("Loading OpenBookQA …")
    ds = load_dataset(
        "allenai/openbookqa",
        "main",
        cache_dir=_cache_dir(cfg),
    )
    return ds


# ──────────────────────────────────────────────────────────────────────────────
# Text extraction from different dataset schemas
# ──────────────────────────────────────────────────────────────────────────────

def _extract_wikitext_text(ds) -> List[str]:
    """Extract text from WikiText split."""
    texts = []
    for example in ds:
        t = example.get("text", "")
        if t and t.strip():
            texts.append(t.strip())
    return texts


def _extract_gsm8k_text(ds) -> List[str]:
    """Format GSM8K as 'Question: ... Answer: ...' for reasoning training."""
    texts = []
    for example in ds:
        q = example.get("question", "")
        a = example.get("answer", "")
        if q and a:
            texts.append(f"Question: {q}\nAnswer: {a}")
    return texts


def _extract_arc_text(ds) -> List[str]:
    """Format ARC as multi-choice reasoning."""
    texts = []
    for example in ds:
        q = example.get("question", "")
        choices = example.get("choices", {})
        answer_key = example.get("answerKey", "")

        if not q:
            continue

        # Build choice text
        labels = choices.get("label", [])
        choice_texts = choices.get("text", [])
        choice_str = " ".join(
            f"({l}) {t}" for l, t in zip(labels, choice_texts)
        )

        # Find correct answer text
        answer_text = ""
        for l, t in zip(labels, choice_texts):
            if l == answer_key:
                answer_text = t
                break

        texts.append(
            f"Question: {q}\nChoices: {choice_str}\n"
            f"Answer: ({answer_key}) {answer_text}"
        )
    return texts


def _extract_commonsense_qa_text(ds) -> List[str]:
    """Format CommonsenseQA as reasoning text."""
    texts = []
    for example in ds:
        q = example.get("question", "")
        choices = example.get("choices", {})
        answer_key = example.get("answerKey", "")

        if not q:
            continue

        labels = choices.get("label", [])
        choice_texts = choices.get("text", [])
        choice_str = " ".join(
            f"({l}) {t}" for l, t in zip(labels, choice_texts)
        )

        answer_text = ""
        for l, t in zip(labels, choice_texts):
            if l == answer_key:
                answer_text = t
                break

        texts.append(
            f"Question: {q}\nChoices: {choice_str}\n"
            f"Answer: ({answer_key}) {answer_text}"
        )
    return texts


def _extract_openbookqa_text(ds) -> List[str]:
    """Format OpenBookQA as reasoning text."""
    texts = []
    for example in ds:
        q = example.get("question_stem", "")
        choices = example.get("choices", {})
        answer_key = example.get("answerKey", "")

        if not q:
            continue

        labels = choices.get("label", [])
        choice_texts = choices.get("text", [])
        choice_str = " ".join(
            f"({l}) {t}" for l, t in zip(labels, choice_texts)
        )

        answer_text = ""
        for l, t in zip(labels, choice_texts):
            if l == answer_key:
                answer_text = t
                break

        texts.append(
            f"Question: {q}\nChoices: {choice_str}\n"
            f"Answer: ({answer_key}) {answer_text}"
        )
    return texts


# ──────────────────────────────────────────────────────────────────────────────
# Token-chunked Dataset
# ──────────────────────────────────────────────────────────────────────────────

class TokenChunkedDataset(Dataset):
    """
    Stores a flat 1-D tensor of token IDs and yields fixed-length chunks.

    Each __getitem__ returns:
        input_ids : [seq_len]       (the chunk)
        labels    : [seq_len]       (shifted by 1 for next-token prediction)
    """

    def __init__(self, token_ids: torch.Tensor, seq_len: int):
        self.seq_len = seq_len
        # Trim to exact multiple of (seq_len + 1) so every chunk has a label
        chunk_size = seq_len + 1
        n_chunks = len(token_ids) // chunk_size
        self.data = token_ids[: n_chunks * chunk_size].view(n_chunks, chunk_size)
        logger.info(
            "TokenChunkedDataset: %d tokens → %d chunks of %d",
            len(token_ids), n_chunks, seq_len,
        )

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx]
        return chunk[:-1], chunk[1:]  # input_ids, labels


# ──────────────────────────────────────────────────────────────────────────────
# Main data pipeline
# ──────────────────────────────────────────────────────────────────────────────

def _collect_all_texts(cfg: DataConfig) -> Tuple[List[str], List[str]]:
    """
    Download all enabled datasets and return (train_texts, val_texts).
    Reasoning datasets are upsampled by ``cfg.reasoning_repeat``.
    """
    train_texts: List[str] = []
    val_texts:   List[str] = []

    # ── WikiText (general LM) ──────────────────────────────────────────
    if cfg.use_wikitext:
        wt = _load_wikitext(cfg)
        train_texts.extend(_extract_wikitext_text(wt["train"]))
        val_texts.extend(_extract_wikitext_text(wt["validation"]))
        logger.info("  WikiText: %d train, %d val passages",
                     len(train_texts), len(val_texts))

    # ── GSM8K (math reasoning) ─────────────────────────────────────────
    if cfg.use_gsm8k:
        gs = _load_gsm8k(cfg)
        r_texts = _extract_gsm8k_text(gs["train"])
        train_texts.extend(r_texts * cfg.reasoning_repeat)
        if "test" in gs:
            val_texts.extend(_extract_gsm8k_text(gs["test"]))
        logger.info("  GSM8K: %d train examples (×%d)",
                     len(r_texts), cfg.reasoning_repeat)

    # ── ARC (science reasoning) ────────────────────────────────────────
    if cfg.use_arc:
        easy, challenge = _load_arc(cfg)
        for split_ds in [easy, challenge]:
            r_texts = _extract_arc_text(split_ds["train"])
            train_texts.extend(r_texts * cfg.reasoning_repeat)
            if "test" in split_ds:
                val_texts.extend(_extract_arc_text(split_ds["test"]))
        logger.info("  ARC: loaded (Easy + Challenge)")

    # ── CommonsenseQA ──────────────────────────────────────────────────
    if cfg.use_commonsense_qa:
        cq = _load_commonsense_qa(cfg)
        r_texts = _extract_commonsense_qa_text(cq["train"])
        train_texts.extend(r_texts * cfg.reasoning_repeat)
        if "validation" in cq:
            val_texts.extend(_extract_commonsense_qa_text(cq["validation"]))
        logger.info("  CommonsenseQA: %d train examples (×%d)",
                     len(r_texts), cfg.reasoning_repeat)

    # ── OpenBookQA ─────────────────────────────────────────────────────
    if cfg.use_openbookqa:
        ob = _load_openbookqa(cfg)
        r_texts = _extract_openbookqa_text(ob["train"])
        train_texts.extend(r_texts * cfg.reasoning_repeat)
        if "test" in ob:
            val_texts.extend(_extract_openbookqa_text(ob["test"]))
        logger.info("  OpenBookQA: %d train examples (×%d)",
                     len(r_texts), cfg.reasoning_repeat)

    return train_texts, val_texts


def _tokenize_texts(
    texts: List[str],
    cfg: DataConfig,
) -> torch.Tensor:
    """
    Tokenise a list of text strings and concatenate into a single 1-D tensor.
    Uses batch encoding for speed.
    """
    tok = get_tokenizer(cfg)
    eos = tok.eos_token_id

    all_ids: List[int] = []
    batch_size = 1000  # encode in batches for speed

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encoded = tok(
            batch,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )
        for ids in encoded["input_ids"]:
            all_ids.extend(ids)
            all_ids.append(eos)  # document separator

    return torch.tensor(all_ids, dtype=torch.long)


def create_dataloaders(
    cfg: DataConfig,
    train_batch_size: int = 8,
) -> Tuple[DataLoader, DataLoader]:
    """
    Full pipeline:  download → extract → tokenise → chunk → DataLoader.

    Returns (train_loader, val_loader).
    """
    # Ensure dataset directory exists
    cfg.datasets_root.mkdir(parents=True, exist_ok=True)
    logger.info("Dataset root: %s", cfg.datasets_root.resolve())

    # Check for cached token files
    cache_dir = cfg.datasets_root / "tokenized"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Create a simple hash of the config for caching
    config_key = (
        f"{cfg.use_wikitext}_{cfg.use_gsm8k}_{cfg.use_arc}_"
        f"{cfg.use_commonsense_qa}_{cfg.use_openbookqa}_"
        f"{cfg.reasoning_repeat}_{cfg.tokenizer_name}"
    )
    train_cache = cache_dir / f"train_{config_key}.pt"
    val_cache   = cache_dir / f"val_{config_key}.pt"

    if train_cache.exists() and val_cache.exists():
        logger.info("Loading cached tokenized data …")
        train_ids = torch.load(train_cache, weights_only=True)
        val_ids   = torch.load(val_cache, weights_only=True)
    else:
        logger.info("Downloading and tokenizing datasets …")
        train_texts, val_texts = _collect_all_texts(cfg)

        if not train_texts:
            raise ValueError(
                "No training data! Enable at least one dataset in DataConfig."
            )
        if not val_texts:
            # Fall back: use last 5% of train as val
            split = max(1, int(len(train_texts) * 0.95))
            val_texts = train_texts[split:]
            train_texts = train_texts[:split]
            logger.warning(
                "No validation data found — split 5%% from train "
                "(%d train, %d val)", len(train_texts), len(val_texts),
            )

        logger.info(
            "Corpus: %d train passages, %d val passages",
            len(train_texts), len(val_texts),
        )

        train_ids = _tokenize_texts(train_texts, cfg)
        val_ids   = _tokenize_texts(val_texts,   cfg)

        logger.info(
            "Tokens: %d train, %d val",
            len(train_ids), len(val_ids),
        )

        # Cache for next run
        torch.save(train_ids, train_cache)
        torch.save(val_ids,   val_cache)
        logger.info("Saved tokenized cache to %s", cache_dir)

    # Build PyTorch datasets
    train_ds = TokenChunkedDataset(train_ids, cfg.max_seq_len)
    val_ds   = TokenChunkedDataset(val_ids,   cfg.max_seq_len)

    # Build DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
    )

    logger.info(
        "DataLoaders ready — %d train batches, %d val batches (batch_size=%d)",
        len(train_loader), len(val_loader), train_batch_size,
    )
    return train_loader, val_loader


# ──────────────────────────────────────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(message)s")

    from config import DataConfig
    cfg = DataConfig(
        use_wikitext=True,
        use_gsm8k=True,
        use_arc=False,
        use_commonsense_qa=False,
        use_openbookqa=False,
        reasoning_repeat=2,
        max_seq_len=128,
        num_workers=0,
    )

    train_loader, val_loader = create_dataloaders(cfg, train_batch_size=4)

    # Peek at a batch
    batch = next(iter(train_loader))
    inp, lbl = batch
    print(f"\nSample batch shapes:  input={inp.shape}  labels={lbl.shape}")

    tok = get_tokenizer(cfg)
    print(f"First sequence decoded:\n{tok.decode(inp[0].tolist()[:80])}…")
    print("\n✓ data.py self-test passed")
