"""
data.py v2 — Dataset pipeline for LoopedReasoningLLM.
======================================================
All datasets downloaded to  <project_root>/datasets/  — HuggingFace default
cache is NEVER used.

FIX LOG (v1 → v2)
──────────────────
  FIX-1  Memory explosion: _tokenize_texts() accumulated all token IDs in a
         Python list (List[int]).  For WikiText-103 (~103M tokens), each Python
         int takes ~28 bytes → ~2.8 GB just for the list, BEFORE tensor
         conversion.  Fixed: use array.array('l', ...) which stores raw C longs
         (8 bytes each) → ~830 MB, then convert once to tensor at the end.

  FIX-2  _TOKENIZER_CACHE was a module-level singleton that ignored the
         `tokenizer_name` field — calling get_tokenizer() with a different
         tokenizer_name returned the stale cached tokenizer.  Fixed: cache
         keyed by tokenizer_name.

  FIX-3  os.environ["HF_HOME"] was set inside get_tokenizer() which runs
         AFTER the `datasets` library import.  The env var only affects library
         initialisation, not runtime downloads.  All dataset loaders already
         pass explicit cache_dir= — this env var was dead code.  Removed.

NEW DATASETS (important for this architecture)
──────────────────────────────────────────────
  MetaMathQA        structured mathematical CoT reasoning   ~395K examples
  OpenHermes-2.5    instruction + multi-domain reasoning    ~1M examples
  HotpotQA          multi-hop reasoning chains              ~113K examples
  ReClor            logical reading comprehension           ~6K examples
  NuminaMath-CoT    competition math CoT traces             ~860K examples

  WHY these matter for LoopedReasoningLLM:
  • MetaMathQA / NuminaMath: provide multi-step "think before you answer"
    examples that directly train the reasoning loop to perform iterative
    refinement rather than shallow pattern matching.
  • HotpotQA: multi-hop reasoning requires combining facts from multiple
    sources — trains the analytical/critical thinking layers.
  • ReClor: logical deduction under formal constraints — trains the
    critical + concrete thinking layers (10,11).
  • OpenHermes: diverse instruction-following with explanations — trains
    the human/integrative layer (11) to synthesise well.
"""

from __future__ import annotations

import array
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader

from config import DataConfig, DATASETS_ROOT

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Tokeniser helper  — FIX-2: cache keyed by name
# ──────────────────────────────────────────────────────────────────────────────

_TOKENIZER_CACHE: Dict[str, object] = {}


def get_tokenizer(cfg: DataConfig):
    """
    Return a fast BPE tokenizer, downloaded once into <datasets_root>/tokenizer/.

    FIX-2: Cache is keyed by tokenizer_name so swapping tokenizers works.
    """
    if cfg.tokenizer_name in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[cfg.tokenizer_name]

    from transformers import AutoTokenizer

    tok_dir = cfg.datasets_root / "tokenizer" / cfg.tokenizer_name
    tok_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(
        cfg.tokenizer_name,
        cache_dir=str(tok_dir),
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    _TOKENIZER_CACHE[cfg.tokenizer_name] = tok
    logger.info("Tokenizer loaded: %s  (vocab=%d)", cfg.tokenizer_name, tok.vocab_size)
    return tok


# ──────────────────────────────────────────────────────────────────────────────
# Dataset download helpers — all use explicit cache_dir
# ──────────────────────────────────────────────────────────────────────────────

def _cache_dir(cfg: DataConfig) -> str:
    d = cfg.datasets_root / "raw"
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def _load_wikitext(cfg):
    from datasets import load_dataset
    logger.info("Loading WikiText-103 ...")
    return load_dataset("wikitext", "wikitext-103-raw-v1", cache_dir=_cache_dir(cfg))


def _load_gsm8k(cfg):
    from datasets import load_dataset
    logger.info("Loading GSM8K ...")
    return load_dataset("openai/gsm8k", "main", cache_dir=_cache_dir(cfg))


def _load_arc(cfg):
    from datasets import load_dataset
    logger.info("Loading ARC ...")
    easy      = load_dataset("allenai/ai2_arc", "ARC-Easy",      cache_dir=_cache_dir(cfg))
    challenge = load_dataset("allenai/ai2_arc", "ARC-Challenge", cache_dir=_cache_dir(cfg))
    return easy, challenge


def _load_commonsense_qa(cfg):
    from datasets import load_dataset
    logger.info("Loading CommonsenseQA ...")
    return load_dataset("tau/commonsense_qa", cache_dir=_cache_dir(cfg))


def _load_openbookqa(cfg):
    from datasets import load_dataset
    logger.info("Loading OpenBookQA ...")
    return load_dataset("allenai/openbookqa", "main", cache_dir=_cache_dir(cfg))


# ── NEW REASONING-TRACE DATASETS ─────────────────────────────────────────────

def _load_metamath(cfg):
    """
    MetaMathQA: ~395K math reasoning examples with full step-by-step solutions.
    Fields: query, response
    Best for: analytical + abstract thinking layers (0, standard 2-9)
    """
    from datasets import load_dataset
    logger.info("Loading MetaMathQA ...")
    return load_dataset("meta-math/MetaMathQA", cache_dir=_cache_dir(cfg))


def _load_openhermes(cfg):
    """
    OpenHermes-2.5: ~1M instruction-following + reasoning conversations.
    Fields: conversations (list of {from, value})
    Best for: human/integrative layer (11), general coherence
    """
    from datasets import load_dataset
    logger.info("Loading OpenHermes-2.5 ...")
    return load_dataset("teknium/OpenHermes-2.5", cache_dir=_cache_dir(cfg))


def _load_hotpotqa(cfg):
    """
    HotpotQA: ~113K multi-hop questions requiring combining multiple facts.
    Fields: question, answer, context (list of [title, [sentences]])
    Best for: analytical + critical thinking layers (0, 10)
    """
    from datasets import load_dataset
    logger.info("Loading HotpotQA ...")
    return load_dataset("hotpot_qa", "distractor", cache_dir=_cache_dir(cfg))


def _load_reclor(cfg):
    """
    ReClor: ~6K logical reading comprehension (formal deduction).
    Fields: context, question, answers, label
    Best for: critical + concrete thinking layers (10)
    NOTE: requires HF login for some splits; we use train+val only.
    """
    from datasets import load_dataset
    logger.info("Loading ReClor ...")
    try:
        return load_dataset("metaeval/reclor", cache_dir=_cache_dir(cfg))
    except Exception as e:
        logger.warning("ReClor load failed (%s) — skipping", e)
        return None


def _load_numina_math(cfg):
    """
    NuminaMath-CoT: ~860K competition math problems with chain-of-thought traces.
    Fields: problem, solution
    Best for: reasoning loops — explicit multi-step thought traces
    """
    from datasets import load_dataset
    logger.info("Loading NuminaMath-CoT ...")
    return load_dataset("AI-MO/NuminaMath-CoT", cache_dir=_cache_dir(cfg))


# ──────────────────────────────────────────────────────────────────────────────
# Text extractors
# ──────────────────────────────────────────────────────────────────────────────

def _extract_wikitext_text(ds) -> List[str]:
    return [ex["text"].strip() for ex in ds if ex.get("text", "").strip()]


def _extract_gsm8k_text(ds) -> List[str]:
    out = []
    for ex in ds:
        q, a = ex.get("question", ""), ex.get("answer", "")
        if q and a:
            out.append(f"### Question\n{q}\n### Answer\n{a}")
    return out


def _mc_choices(choices, answer_key):
    labels = choices.get("label", [])
    texts  = choices.get("text", [])
    choice_str = " ".join(f"({l}) {t}" for l, t in zip(labels, texts))
    answer_text = next((t for l, t in zip(labels, texts) if l == answer_key), "")
    return choice_str, answer_text


def _extract_arc_text(ds) -> List[str]:
    out = []
    for ex in ds:
        q = ex.get("question", "")
        if not q: continue
        cs, at = _mc_choices(ex.get("choices", {}), ex.get("answerKey", ""))
        out.append(f"### Question\n{q}\n### Choices\n{cs}\n### Answer\n{at}")
    return out


def _extract_commonsense_qa_text(ds) -> List[str]:
    out = []
    for ex in ds:
        q = ex.get("question", "")
        if not q: continue
        cs, at = _mc_choices(ex.get("choices", {}), ex.get("answerKey", ""))
        out.append(f"### Question\n{q}\n### Choices\n{cs}\n### Answer\n{at}")
    return out


def _extract_openbookqa_text(ds) -> List[str]:
    out = []
    for ex in ds:
        q = ex.get("question_stem", "")
        if not q: continue
        cs, at = _mc_choices(ex.get("choices", {}), ex.get("answerKey", ""))
        out.append(f"### Question\n{q}\n### Choices\n{cs}\n### Answer\n{at}")
    return out


# ── NEW EXTRACTORS ────────────────────────────────────────────────────────────

def _extract_metamath_text(ds) -> List[str]:
    """
    Format: ### Question\n...\n### Answer\n...
    The full step-by-step solution is in 'response' — keep it intact so the
    model learns the multi-step reasoning chain, not just the final number.
    """
    out = []
    for ex in ds:
        q = ex.get("query", "")
        r = ex.get("response", "")
        if q and r:
            out.append(f"### Question\n{q}\n### Answer\n{r}")
    return out


def _extract_openhermes_text(ds) -> List[str]:
    """
    OpenHermes conversations: list of {from: 'system'|'human'|'gpt', value: ...}
    Format them as a dialogue block.
    """
    out = []
    for ex in ds:
        convs = ex.get("conversations", [])
        if not convs:
            continue
        lines = []
        for turn in convs:
            role  = turn.get("from", "")
            value = turn.get("value", "").strip()
            if not value:
                continue
            if role == "system":
                lines.append(f"[System]: {value}")
            elif role == "human":
                lines.append(f"Human: {value}")
            elif role == "gpt":
                lines.append(f"Assistant: {value}")
        if lines:
            out.append("\n".join(lines))
    return out


def _extract_hotpotqa_text(ds) -> List[str]:
    """
    HotpotQA: multi-hop questions.  Include supporting facts to train the model
    to explicitly chain evidence — this is what trains the reasoning loop to
    actually LOOP rather than shortcut.
    """
    out = []
    for ex in ds:
        q   = ex.get("question", "")
        ans = ex.get("answer",   "")
        if not q or not ans:
            continue
        # Build a short context from supporting sentences
        context   = ex.get("context", {})
        titles    = context.get("title",     [])
        sent_lists= context.get("sentences", [])
        ctx_parts = []
        for title, sents in zip(titles, sent_lists):
            if sents:
                ctx_parts.append(f"[{title}] {''.join(sents[:3])}")
        ctx_str = " ".join(ctx_parts[:4])  # truncate to avoid very long inputs
        if ctx_str:
            out.append(f"### Context\n{ctx_str}\n### Question\n{q}\n### Answer\n{ans}")
        else:
            out.append(f"### Question\n{q}\n### Answer\n{ans}")
    return out


def _extract_reclor_text(ds) -> List[str]:
    """
    ReClor: logical deduction over a passage.
    """
    out = []
    for ex in ds:
        ctx = ex.get("context",  "")
        q   = ex.get("question", "")
        answers = ex.get("answers", [])
        label   = ex.get("label",   -1)
        if not ctx or not q or label < 0 or label >= len(answers):
            continue
        choices_str = " ".join(f"({i}) {a}" for i, a in enumerate(answers))
        correct     = answers[label]
        out.append(
            f"Passage: {ctx}\nQuestion: {q}\nChoices: {choices_str}\n"
            f"Answer: ({label}) {correct}"
        )
    return out


def _extract_numina_math_text(ds) -> List[str]:
    """
    NuminaMath-CoT: keep the full chain-of-thought in 'solution'.
    These are the highest-quality reasoning traces for training the loop.
    """
    out = []
    for ex in ds:
        prob = ex.get("problem",  "")
        sol  = ex.get("solution", "")
        if prob and sol:
            out.append(f"Problem: {prob}\nSolution: {sol}")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Token-chunked Dataset
# ──────────────────────────────────────────────────────────────────────────────

class TokenChunkedDataset(Dataset):
    """
    Stores a flat 1-D tensor of token IDs and yields (input_ids, labels) chunks.
    """

    def __init__(self, token_ids: torch.Tensor, seq_len: int):
        self.seq_len = seq_len
        chunk_size = seq_len + 1
        n_chunks   = len(token_ids) // chunk_size
        self.data  = token_ids[: n_chunks * chunk_size].view(n_chunks, chunk_size)
        logger.info(
            "TokenChunkedDataset: %d tokens → %d chunks of %d",
            len(token_ids), n_chunks, seq_len,
        )

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx]
        return chunk[:-1], chunk[1:]


# ──────────────────────────────────────────────────────────────────────────────
# Tokenisation  — FIX-1: memory-efficient using array.array
# ──────────────────────────────────────────────────────────────────────────────

def _tokenize_texts(texts: List[str], cfg: DataConfig) -> torch.Tensor:
    """
    Tokenise texts and concatenate into a single 1-D tensor.

    FIX-1: Use array.array('l') instead of List[int] to store token IDs.
    Python list of ints: each int object = 28 bytes (CPython overhead).
    array.array('l'): each long = 8 bytes (C array, no object overhead).
    For WikiText-103 (~103M tokens): 2.8 GB → 824 MB.  ~70% memory savings.
    Final torch.tensor() call converts the raw array buffer in one pass.
    """
    tok = get_tokenizer(cfg)
    eos = tok.eos_token_id

    all_ids: array.array = array.array('l')   # 'l' = signed long (8 bytes)
    batch_size = 1_000

    for i in range(0, len(texts), batch_size):
        batch   = texts[i: i + batch_size]
        encoded = tok(
            batch,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )
        for ids in encoded["input_ids"]:
            all_ids.extend(ids)
            all_ids.append(eos)

    logger.info("Tokenised %d texts → %d tokens (%.1f MB raw)",
                len(texts), len(all_ids), len(all_ids) * 8 / 1e6)

    return torch.tensor(all_ids, dtype=torch.long)


# ──────────────────────────────────────────────────────────────────────────────
# Main data pipeline
# ──────────────────────────────────────────────────────────────────────────────

def _collect_all_texts(cfg: DataConfig) -> Tuple[List[str], List[str]]:
    """Download all enabled datasets; return (train_texts, val_texts)."""
    train_texts: List[str] = []
    val_texts:   List[str] = []

    # ── WikiText (general LM) ─────────────────────────────────────────────
    if cfg.use_wikitext:
        wt = _load_wikitext(cfg)
        train_texts.extend(_extract_wikitext_text(wt["train"]))
        val_texts.extend(_extract_wikitext_text(wt["validation"]))
        logger.info("  WikiText: %d train, %d val", len(train_texts), len(val_texts))

    # ── GSM8K ─────────────────────────────────────────────────────────────
    if cfg.use_gsm8k:
        gs = _load_gsm8k(cfg)
        r  = _extract_gsm8k_text(gs["train"])
        train_texts.extend(r * cfg.reasoning_repeat)
        if "test" in gs:
            val_texts.extend(_extract_gsm8k_text(gs["test"]))
        logger.info("  GSM8K: %d examples (×%d)", len(r), cfg.reasoning_repeat)

    # ── ARC ───────────────────────────────────────────────────────────────
    if cfg.use_arc:
        easy, challenge = _load_arc(cfg)
        for ds in [easy, challenge]:
            r = _extract_arc_text(ds["train"])
            train_texts.extend(r * cfg.reasoning_repeat)
            if "test" in ds:
                val_texts.extend(_extract_arc_text(ds["test"]))
        logger.info("  ARC: Easy + Challenge loaded")

    # ── CommonsenseQA ─────────────────────────────────────────────────────
    if cfg.use_commonsense_qa:
        cq = _load_commonsense_qa(cfg)
        r  = _extract_commonsense_qa_text(cq["train"])
        train_texts.extend(r * cfg.reasoning_repeat)
        if "validation" in cq:
            val_texts.extend(_extract_commonsense_qa_text(cq["validation"]))
        logger.info("  CommonsenseQA: %d examples (×%d)", len(r), cfg.reasoning_repeat)

    # ── OpenBookQA ────────────────────────────────────────────────────────
    if cfg.use_openbookqa:
        ob = _load_openbookqa(cfg)
        r  = _extract_openbookqa_text(ob["train"])
        train_texts.extend(r * cfg.reasoning_repeat)
        if "test" in ob:
            val_texts.extend(_extract_openbookqa_text(ob["test"]))
        logger.info("  OpenBookQA: %d examples (×%d)", len(r), cfg.reasoning_repeat)

    # ── MetaMathQA (NEW) ──────────────────────────────────────────────────
    if cfg.use_metamath:
        mm = _load_metamath(cfg)
        r  = _extract_metamath_text(mm["train"])
        train_texts.extend(r)   # NO repeat
        logger.info("  MetaMathQA: %d examples (no repeat — large dataset)", len(r))

    # ── OpenHermes (NEW) ──────────────────────────────────────────────────
    if cfg.use_openhermes:
        oh = _load_openhermes(cfg)
        r  = _extract_openhermes_text(oh["train"])
        # OpenHermes is large — use as-is without repeat
        train_texts.extend(r)
        logger.info("  OpenHermes-2.5: %d conversations", len(r))

    # ── HotpotQA (NEW) ────────────────────────────────────────────────────
    if cfg.use_hotpotqa:
        hp = _load_hotpotqa(cfg)
        r  = _extract_hotpotqa_text(hp["train"])
        medium_repeat = max(1, cfg.reasoning_repeat // 5)
        train_texts.extend(r * medium_repeat)
        if "validation" in hp:
            val_texts.extend(_extract_hotpotqa_text(hp["validation"]))
        logger.info("  HotpotQA: %d examples (×%d)", len(r), medium_repeat)

    # ── ReClor (NEW) ──────────────────────────────────────────────────────
    if cfg.use_reclor:
        rc = _load_reclor(cfg)
        if rc is not None:
            r = _extract_reclor_text(rc["train"])
            train_texts.extend(r * cfg.reasoning_repeat)
            if "validation" in rc:
                val_texts.extend(_extract_reclor_text(rc["validation"]))
            logger.info("  ReClor: %d examples (×%d)", len(r), cfg.reasoning_repeat)

    # ── NuminaMath-CoT (NEW) ──────────────────────────────────────────────
    if cfg.use_numina_math:
        nm = _load_numina_math(cfg)
        r  = _extract_numina_math_text(nm["train"])
        train_texts.extend(r * cfg.reasoning_repeat)
        logger.info("  NuminaMath-CoT: %d examples (×%d)", len(r), cfg.reasoning_repeat)

    return train_texts, val_texts


def create_dataloaders(
    cfg: DataConfig,
    train_batch_size: int = 8,
) -> Tuple[DataLoader, DataLoader]:
    """
    Full pipeline: download → extract → tokenise → chunk → DataLoader.
    Returns (train_loader, val_loader).
    """
    cfg.datasets_root.mkdir(parents=True, exist_ok=True)
    logger.info("Dataset root: %s", cfg.datasets_root.resolve())

    cache_dir = cfg.datasets_root / "tokenized"
    cache_dir.mkdir(parents=True, exist_ok=True)

    config_key = (
        f"wt{int(cfg.use_wikitext)}_gsm{int(cfg.use_gsm8k)}"
        f"_arc{int(cfg.use_arc)}_cqa{int(cfg.use_commonsense_qa)}"
        f"_obqa{int(cfg.use_openbookqa)}_mm{int(cfg.use_metamath)}"
        f"_oh{int(cfg.use_openhermes)}_hp{int(cfg.use_hotpotqa)}"
        f"_rc{int(cfg.use_reclor)}_nm{int(cfg.use_numina_math)}"
        f"_rep{cfg.reasoning_repeat}_{cfg.tokenizer_name}"
    )
    train_cache = cache_dir / f"train_{config_key}.pt"
    val_cache   = cache_dir / f"val_{config_key}.pt"

    if train_cache.exists() and val_cache.exists():
        logger.info("Loading cached tokenized data ...")
        train_ids = torch.load(train_cache, weights_only=True)
        val_ids   = torch.load(val_cache,   weights_only=True)
    else:
        logger.info("Downloading and tokenizing datasets ...")
        train_texts, val_texts = _collect_all_texts(cfg)

        if not train_texts:
            raise ValueError("No training data! Enable at least one dataset in DataConfig.")

        if not val_texts:
            split       = max(1, int(len(train_texts) * 0.95))
            val_texts   = train_texts[split:]
            train_texts = train_texts[:split]
            logger.warning("No val split found — using last 5%% of train (%d val)",
                           len(val_texts))

        logger.info("Corpus: %d train passages, %d val passages",
                    len(train_texts), len(val_texts))

        train_ids = _tokenize_texts(train_texts, cfg)
        val_ids   = _tokenize_texts(val_texts,   cfg)

        torch.save(train_ids, train_cache)
        torch.save(val_ids,   val_cache)
        logger.info("Saved tokenized cache → %s", cache_dir)

    train_ds = TokenChunkedDataset(train_ids, cfg.max_seq_len)
    val_ds   = TokenChunkedDataset(val_ids,   cfg.max_seq_len)

    train_loader = DataLoader(train_ds, batch_size=train_batch_size,
                              shuffle=True,  num_workers=cfg.num_workers,
                              pin_memory=cfg.pin_memory, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=train_batch_size,
                              shuffle=False, num_workers=cfg.num_workers,
                              pin_memory=cfg.pin_memory, drop_last=True)

    logger.info("DataLoaders ready — %d train, %d val batches (bs=%d)",
                len(train_loader), len(val_loader), train_batch_size)
    return train_loader, val_loader


# ──────────────────────────────────────────────────────────────────────────────
# Self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(message)s")
    from config import DataConfig

    cfg = DataConfig(
        use_wikitext=True, use_gsm8k=True,
        use_arc=False, use_commonsense_qa=False, use_openbookqa=False,
        use_metamath=False, use_openhermes=False, use_hotpotqa=False,
        use_reclor=False, use_numina_math=False,
        reasoning_repeat=2, max_seq_len=128, num_workers=0,
    )

    train_loader, val_loader = create_dataloaders(cfg, train_batch_size=4)
    inp, lbl = next(iter(train_loader))
    print(f"\nSample batch:  input={inp.shape}  labels={lbl.shape}")
    tok = get_tokenizer(cfg)
    print(f"Decoded:  {tok.decode(inp[0].tolist()[:60])}...")
    print("\n✓ data.py v2 self-test passed")
