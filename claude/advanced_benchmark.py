from __future__ import annotations

import gc
import json
import math
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import torch

from generate import load_model, generate_text
from data import get_tokenizer
from config import DataConfig


# ============================================================
# SETTINGS
# ============================================================

CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"
OUTPUT_TEXT = Path("benchmark_results.txt")
OUTPUT_JSON = Path("benchmark_results.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEMPERATURE = 0.35
TOP_P = 0.6
MAX_NEW_TOKENS = 128

COMPARE_LOOP_COUNTS = True
LOOP_TEST_VALUES = [1, 2]

CLEAR_CUDA_CACHE = True


# ============================================================
# TEST PROMPTS
# ============================================================

TEST_PROMPTS = [
    "Hello, how are you?",
    "What is artificial intelligence?",
    "Explain why the sky is blue.",
    "What is 15 multiplied by 12?",
    "Write a short story about a robot.",
    "India is a",
    "What is your name?",
    "Explain gravity simply.",
    "Who invented computers?",
    "Why do humans dream?",
]


# ============================================================
# OPTIONAL GSM8K STYLE TESTS
# ============================================================

REASONING_TESTS = [
    {
        "question": "What is 12 + 15?",
        "answer": "27",
    },
    {
        "question": "What is 9 multiplied by 7?",
        "answer": "63",
    },
    {
        "question": "If John has 3 apples and gets 2 more, how many apples does he have?",
        "answer": "5",
    },
    {
        "question": "What is 100 divided by 4?",
        "answer": "25",
    },
]


# ============================================================
# TEXT METRICS
# ============================================================


def repetition_score(text: str) -> float:
    words = re.findall(r"\w+", text.lower())

    if not words:
        return 0.0

    counts = Counter(words)
    repeated = sum(v for v in counts.values() if v > 1)

    return repeated / len(words)



def coherence_score(text: str) -> float:
    score = 0.0

    if len(text.split()) > 8:
        score += 1

    if text.count(".") >= 1:
        score += 1

    if re.search(r"[A-Z]", text):
        score += 1

    if len(set(text.split())) > 5:
        score += 1

    if "@@" not in text and "@-@" not in text:
        score += 1

    return score / 5.0



def average_sentence_length(text: str) -> float:
    sentences = re.split(r"[.!?]", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return 0.0

    lengths = [len(s.split()) for s in sentences]

    return statistics.mean(lengths)



def contains_answer(output: str, expected: str) -> bool:
    return expected.lower() in output.lower()


# ============================================================
# BENCHMARK
# ============================================================


def benchmark_model(
    model,
    tokenizer,
    checkpoint_name: str,
    loop_override: int | None = None,
):

    results = {
        "checkpoint": checkpoint_name,
        "loop_override": loop_override,
        "prompts": [],
        "summary": {},
    }

    coherence_scores = []
    repetition_scores = []
    sentence_lengths = []
    generation_times = []

    print(f"\nBenchmarking: {checkpoint_name}")

    if loop_override is not None:
        print(f"Loop override: {loop_override}")

    # ========================================================
    # NORMAL PROMPTS
    # ========================================================

    for i, prompt in enumerate(TEST_PROMPTS, 1):

        print(f"  Prompt {i}/{len(TEST_PROMPTS)}")

        try:
            t0 = time.time()

            output = generate_text(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                device=DEVICE,
            )

            dt = time.time() - t0

        except Exception as e:
            output = f"[GENERATION ERROR: {e}]"
            dt = 0.0

        coh = coherence_score(output)
        rep = repetition_score(output)
        sent_len = average_sentence_length(output)

        coherence_scores.append(coh)
        repetition_scores.append(rep)
        sentence_lengths.append(sent_len)
        generation_times.append(dt)

        results["prompts"].append({
            "prompt": prompt,
            "output": output,
            "time": dt,
            "coherence": coh,
            "repetition": rep,
            "avg_sentence_len": sent_len,
        })

    # ========================================================
    # REASONING TESTS
    # ========================================================

    reasoning_correct = 0

    for item in REASONING_TESTS:

        prompt = f"Question: {item['question']}\nAnswer:"

        try:
            output = generate_text(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=64,
                temperature=0.2,
                top_p=0.5,
                device=DEVICE,
            )

        except Exception as e:
            output = f"[GENERATION ERROR: {e}]"

        correct = contains_answer(output, item["answer"])

        if correct:
            reasoning_correct += 1

        results.setdefault("reasoning_tests", []).append({
            "question": item["question"],
            "expected": item["answer"],
            "output": output,
            "correct": correct,
        })

    # ========================================================
    # SUMMARY
    # ========================================================

    results["summary"] = {
        "avg_coherence": statistics.mean(coherence_scores),
        "avg_repetition": statistics.mean(repetition_scores),
        "avg_sentence_length": statistics.mean(sentence_lengths),
        "avg_generation_time": statistics.mean(generation_times),
        "reasoning_accuracy": reasoning_correct / len(REASONING_TESTS),
    }

    return results


# ============================================================
# SAVE RESULTS
# ============================================================


def save_text_report(all_results):

    with open(OUTPUT_TEXT, "w", encoding="utf-8") as f:

        f.write("=" * 90 + "\n")
        f.write("ADVANCED LOOPED REASONING LLM BENCHMARK\n")
        f.write("=" * 90 + "\n\n")

        for model_result in all_results:

            f.write("=" * 90 + "\n")
            f.write(f"MODEL: {model_result['checkpoint']}\n")
            f.write(f"LOOPS: {model_result['loop_override']}\n")
            f.write("=" * 90 + "\n\n")

            summary = model_result["summary"]

            f.write("SUMMARY\n")
            f.write("-" * 50 + "\n")
            f.write(f"Average coherence:       {summary['avg_coherence']:.3f}\n")
            f.write(f"Average repetition:     {summary['avg_repetition']:.3f}\n")
            f.write(f"Average sentence len:   {summary['avg_sentence_length']:.3f}\n")
            f.write(f"Average generation sec: {summary['avg_generation_time']:.3f}\n")
            f.write(f"Reasoning accuracy:     {summary['reasoning_accuracy']:.3f}\n")
            f.write("\n")

            f.write("PROMPT TESTS\n")
            f.write("-" * 50 + "\n\n")

            for i, item in enumerate(model_result["prompts"], 1):

                f.write(f"PROMPT {i}\n")
                f.write("~" * 50 + "\n")
                f.write(f"INPUT:\n{item['prompt']}\n\n")
                f.write(f"OUTPUT:\n{item['output']}\n\n")
                f.write(f"TIME:               {item['time']:.2f}s\n")
                f.write(f"COHERENCE:          {item['coherence']:.3f}\n")
                f.write(f"REPETITION:         {item['repetition']:.3f}\n")
                f.write(f"AVG SENTENCE LEN:   {item['avg_sentence_len']:.3f}\n")
                f.write("\n")

            f.write("REASONING TESTS\n")
            f.write("-" * 50 + "\n\n")

            for item in model_result.get("reasoning_tests", []):

                f.write(f"QUESTION: {item['question']}\n")
                f.write(f"EXPECTED: {item['expected']}\n")
                f.write(f"OUTPUT:   {item['output']}\n")
                f.write(f"CORRECT:  {item['correct']}\n")
                f.write("\n")

            f.write("\n\n")


# ============================================================
# MAIN
# ============================================================


def main():

    print("=" * 80)
    print("ADVANCED MODEL BENCHMARK")
    print("=" * 80)

    data_cfg = DataConfig()
    tokenizer = get_tokenizer(data_cfg)

    TARGET_STEPS = [
        500,
        1000,
        1500,
        2000,
        2500,
        3000,
        3500,
        4000,
        4500,
        5000,
        5500,
        6000,
        6500,
        7000,
        7500,
        8000,
        8500,
        9000,        
        9500,
    ]

    checkpoint_files = []

    for step in TARGET_STEPS:

        ckpt = CHECKPOINT_DIR / f"step_{step}.pt"

        if ckpt.exists():
            checkpoint_files.append(ckpt)
        else:
            print(f"Missing checkpoint: {ckpt.name}")

    best_ckpt = CHECKPOINT_DIR / "best.pt"

    if best_ckpt.exists():
        checkpoint_files.append(best_ckpt)

    if not checkpoint_files:
        print("No checkpoints found.")
        return

    print(f"Found {len(checkpoint_files)} checkpoints")

    all_results = []

    for ckpt_path in checkpoint_files:

        print("\n" + "=" * 80)
        print(f"Loading checkpoint: {ckpt_path.name}")
        print("=" * 80)

        try:
            model = load_model(ckpt_path, DEVICE)

        except Exception as e:
            print(f"FAILED TO LOAD {ckpt_path.name}: {e}")
            continue

        # ========================================================
        # NORMAL BENCHMARK
        # ========================================================

        result = benchmark_model(
            model,
            tokenizer,
            ckpt_path.name,
            loop_override=model.cfg.max_loop_iters,
        )

        all_results.append(result)

        # ========================================================
        # LOOP COMPARISON
        # ========================================================

        if COMPARE_LOOP_COUNTS:

            original_loops = model.cfg.max_loop_iters

            for loop_count in LOOP_TEST_VALUES:

                if loop_count == original_loops:
                    continue

                print(f"\nTesting loop override = {loop_count}")

                model.cfg.max_loop_iters = loop_count

                loop_result = benchmark_model(
                    model,
                    tokenizer,
                    ckpt_path.name,
                    loop_override=loop_count,
                )

                all_results.append(loop_result)

            model.cfg.max_loop_iters = original_loops

        # ========================================================
        # CLEANUP
        # ========================================================

        del model

        gc.collect()

        if CLEAR_CUDA_CACHE and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ============================================================
    # SAVE RESULTS
    # ============================================================

    save_text_report(all_results)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("BENCHMARK COMPLETE")
    print("=" * 80)
    print(f"Text report: {OUTPUT_TEXT}")
    print(f"JSON report: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
