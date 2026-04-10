from __future__ import annotations

"""
Evaluation Script: Compare Base vs Fine-Tuned Model
Shows clear before/after improvement for interview answers.
Metrics: BLEU, ROUGE-L, Word Overlap, Keyword Coverage, Structure Score
"""

import json
import os
import sys
import textwrap
import math
import torch
from collections import Counter
from transformers import T5ForConditionalGeneration

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from interview_inference import (
    BASE_MODEL_NAME,
    FINETUNED_PATH,
    MAX_NEW_TOKENS_BASE,
    MAX_NEW_TOKENS_FINETUNED,
    NUM_BEAMS,
    build_base_comparison_prompt,
    build_interview_prompt,
    generate_improved_answer,
    load_tokenizer,
    load_tokenizer_for_t5_checkpoint,
    model_load_dtype,
)


def _default_eval_cpu_threads() -> int:
    raw = os.environ.get("EVAL_TORCH_THREADS", "").strip()
    if raw.isdigit():
        return max(1, min(16, int(raw)))
    return max(1, min(8, (os.cpu_count() or 4)))


def _configure_eval_cpu_threads(n: int) -> None:
    n = max(1, min(16, int(n)))
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = str(n)
    try:
        torch.set_num_threads(n)
        torch.set_num_interop_threads(max(1, min(4, n // 2)))
    except Exception:
        pass


def eval_subprocess_torch_dtype():
    """
    Minimize RAM / page-file usage in the evaluation subprocess (Windows os error 1455).
    float32 T5-base often needs >2GB commit; float16 roughly halves weight memory on CPU.
    """
    if torch.cuda.is_available():
        return torch.bfloat16
    return torch.float16


def _load_t5_eval(path_or_id: str, dtype: torch.dtype):
    """Load with chosen dtype; fall back to float32 if half-precision fails on this machine."""
    try:
        return T5ForConditionalGeneration.from_pretrained(
            path_or_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
    except Exception:
        if dtype is not torch.float32:
            return T5ForConditionalGeneration.from_pretrained(
                path_or_id,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            )
        raise


def skipped_base_placeholder_metrics():
    return {
        "bleu": 0.0,
        "rouge_l": 0.0,
        "word_overlap": 0.0,
        "keyword_cov": 0.0,
        "word_count": 0,
        "has_structure": False,
    }

# ──────────────────────────────────────────────
# NLP METRICS (no external dependency needed)
# ──────────────────────────────────────────────
def compute_bleu(reference: str, hypothesis: str, max_n: int = 4) -> float:
    """Compute corpus-level BLEU score (single pair)."""
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    if len(hyp_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0

    # Brevity penalty
    bp = min(1.0, math.exp(1 - len(ref_tokens) / max(len(hyp_tokens), 1)))

    # N-gram precisions
    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = Counter()
        hyp_ngrams = Counter()
        for i in range(len(ref_tokens) - n + 1):
            ref_ngrams[tuple(ref_tokens[i:i+n])] += 1
        for i in range(len(hyp_tokens) - n + 1):
            hyp_ngrams[tuple(hyp_tokens[i:i+n])] += 1

        clipped = sum(min(hyp_ngrams[ng], ref_ngrams[ng]) for ng in hyp_ngrams)
        total = sum(hyp_ngrams.values())
        if total == 0:
            precisions.append(0.0)
        else:
            precisions.append(clipped / total)

    # Smoothed geometric mean (avoids BLEU=0 whenever any n-gram precision is 0)
    smooth = 1e-7
    log_avg = sum(math.log(p + smooth) for p in precisions) / max_n
    return bp * math.exp(log_avg)


def compute_rouge_l(reference: str, hypothesis: str) -> float:
    """Compute ROUGE-L F1 score based on longest common subsequence."""
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    if len(ref_tokens) == 0 or len(hyp_tokens) == 0:
        return 0.0

    # LCS length via DP
    m, n = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i-1] == hyp_tokens[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])

    lcs_len = dp[m][n]
    precision = lcs_len / n if n > 0 else 0
    recall = lcs_len / m if m > 0 else 0

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_word_overlap(pred: str, label: str) -> float:
    """Word-level overlap (Jaccard-like recall)."""
    pred_words = set(pred.lower().split())
    label_words = set(label.lower().split())
    if not label_words:
        return 0.0
    return len(pred_words & label_words) / len(label_words)


def compute_keyword_coverage(text: str, keywords: list) -> float:
    """Fraction of expected keywords found in text."""
    if not keywords:
        return 0.0
    text_lower = text.lower()
    found = sum(1 for kw in keywords if kw.lower() in text_lower)
    return found / len(keywords)


# ──────────────────────────────────────────────
# DISPLAY HELPER (ASCII-only for Windows consoles)
# ──────────────────────────────────────────────
def print_comparison(idx, prompt_ft, prompt_base, base_out, ft_out, tc, base_metrics, ft_metrics):
    w = 70
    print("\n" + "=" * w)
    print(f"  EXAMPLE {idx + 1} -- {tc['domain']}")
    print("=" * w)
    print("\nBASE MODEL INPUT (zero-shot coach prompt):")
    print(textwrap.fill(prompt_base, width=w - 4, initial_indent="  ", subsequent_indent="  "))
    print("\nFINE-TUNED INPUT (training format):")
    print(textwrap.fill(prompt_ft, width=w - 4, initial_indent="  ", subsequent_indent="  "))

    print(f"\nBASE MODEL (flan-t5-base, no fine-tuning):")
    print("-" * w)
    for line in base_out.split("\n"):
        print("  " + line)

    print(f"\nFINE-TUNED MODEL:")
    print("-" * w)
    for line in ft_out.split("\n"):
        print("  " + line)

    print(f"\nMETRICS COMPARISON:")
    print(f"  {'Metric':<20} {'Base':>10} {'Fine-Tuned':>12} {'Delta':>8}")
    print(f"  {'-'*20} {'-'*10} {'-'*12} {'-'*8}")
    for key in ["bleu", "rouge_l", "word_overlap", "keyword_cov", "word_count"]:
        bv = base_metrics.get(key, 0)
        fv = ft_metrics.get(key, 0)
        delta = fv - bv
        if isinstance(bv, float):
            print(f"  {key:<20} {bv:>10.3f} {fv:>12.3f} {delta:>+8.3f}")
        else:
            print(f"  {key:<20} {bv:>10} {fv:>12} {delta:>+8}")


# ──────────────────────────────────────────────
# TEST PROMPTS (covering 5 domains)
# ──────────────────────────────────────────────
TEST_CASES = [
    {
        "domain": "DSA",
        "question": "What is a binary search algorithm?",
        "weak_answer": "It searches a sorted array by checking the middle element repeatedly.",
        "expected_output": "Binary search finds a target in a sorted array in O(log n) by repeatedly comparing the middle element and discarding the irrelevant half. Invariant: the answer is always within [lo, hi]. It generalises to rotated sorted arrays, search-on-answer, and lower/upper bound queries.",
        "expected_keywords": ["O(log n)", "sorted", "divide", "midpoint", "half"],
    },
    {
        "domain": "DBMS",
        "question": "What is database indexing?",
        "weak_answer": "An index makes database queries faster.",
        "expected_output": "An index (typically B-tree or hash) lets the engine find rows without scanning the entire table. B-tree supports range queries and ORDER BY in O(log n); hash handles equality in O(1) but not ranges. A clustered index determines physical row storage order. Non-clustered are separate structures pointing to heap rows.",
        "expected_keywords": ["B-tree", "clustered", "O(log n)", "range", "write"],
    },
    {
        "domain": "OS",
        "question": "What is a mutex?",
        "weak_answer": "A mutex is a lock used to protect shared data.",
        "expected_output": "A mutex (mutual exclusion lock) has ownership — only the thread that locked it can unlock it — and is used to protect a single critical section. A semaphore has no ownership and can be signalled by any thread or process, making it suitable for producer-consumer synchronisation and resource counting.",
        "expected_keywords": ["mutual exclusion", "lock", "thread", "ownership", "critical section"],
    },
    {
        "domain": "CN",
        "question": "What is the purpose of a subnet mask?",
        "weak_answer": "A subnet mask divides an IP address into network and host parts.",
        "expected_output": "Subnetting partitions an IP network using a subnet mask to split the host bits into a network prefix and host portion. /24 = 8 host bits = 256 addresses (254 usable). Benefits: reduced broadcast domains, security through isolation, and efficient IP utilisation.",
        "expected_keywords": ["network", "host", "broadcast", "IP", "subnet"],
    },
    {
        "domain": "ML",
        "question": "What is regularization in machine learning?",
        "weak_answer": "Regularization prevents overfitting by adding a penalty to the loss.",
        "expected_output": "Regularisation adds a penalty term to the loss to discourage model complexity. L1 (Lasso) promotes sparsity — some weights become exactly zero, useful for feature selection. L2 (Ridge) shrinks all weights proportionally — reduces variance without zeroing. Elastic Net combines both. Dropout probabilistically zeros activations.",
        "expected_keywords": ["L1", "L2", "overfitting", "penalty", "weights"],
    },
]


def _score_output(text, tc):
    """Compute all metrics for a single output against a test case."""
    expected = tc.get("expected_output", "")
    keywords = tc.get("expected_keywords", [])

    bleu = compute_bleu(expected, text) if expected else 0.0
    rouge = compute_rouge_l(expected, text) if expected else 0.0
    overlap = compute_word_overlap(text, expected) if expected else 0.0
    kw_cov = compute_keyword_coverage(text, keywords)
    word_count = len(text.split())

    # Structure checks
    has_structure = any(marker in text for marker in
                        ["Improved Answer:", "Key Points:", "- ", ": "])

    return {
        "bleu": round(bleu, 4),
        "rouge_l": round(rouge, 4),
        "word_overlap": round(overlap, 4),
        "keyword_cov": round(kw_cov, 4),
        "word_count": word_count,
        "has_structure": has_structure,
    }


def get_evaluation_results_sequential(
    verbose=False,
    *,
    include_base: bool = True,
    torch_dtype: torch.dtype | None = None,
    ft_num_beams: int | None = None,
    ft_max_new_tokens: int | None = None,
    base_max_new_tokens: int | None = None,
    cpu_threads: int | None = None,
):
    """
    Run evaluation sequentially: optional base model, then fine-tuned.
    cpu_threads: use 1 for lowest peak RAM with large beam search; None = several cores (faster).
    """
    import gc

    if cpu_threads is not None:
        _configure_eval_cpu_threads(cpu_threads)
    else:
        _configure_eval_cpu_threads(_default_eval_cpu_threads())

    if torch_dtype is None:
        torch_dtype = model_load_dtype()

    results = []

    for i, tc in enumerate(TEST_CASES):
        q, w = tc["question"].strip(), tc["weak_answer"].strip()
        results.append({
            "domain": tc["domain"],
            "question": tc["question"],
            "prompt": build_interview_prompt(q, w),
            "prompt_base": build_base_comparison_prompt(q, w),
            "base_output": "",
            "finetuned_output": "",
            "base_metrics": {},
            "ft_metrics": {},
        })

    # --- Phase 1: Base Model ---
    if include_base:
        print("Loading base model (flan-t5-base, no fine-tuning)...")
        base_tokenizer = load_tokenizer(BASE_MODEL_NAME)
        base_model = _load_t5_eval(BASE_MODEL_NAME, torch_dtype)
        base_model.eval()

        print("Generating base model answers...")
        for i, tc in enumerate(TEST_CASES):
            base_out = generate_improved_answer(
                base_model,
                base_tokenizer,
                tc["question"],
                tc["weak_answer"],
                model_role="base",
                max_new_tokens=base_max_new_tokens,
            )
            results[i]["base_output"] = base_out
            results[i]["base_metrics"] = _score_output(base_out, tc)

        del base_model
        del base_tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print("Skipping pretrained base model (--skip-base / low-memory mode).")
        msg = (
            "[Base model skipped — low-memory mode. "
            "Uncheck 'Skip base model' in the Streamlit UI if you have enough RAM, "
            "or run: python evaluation/evaluate.py]"
        )
        for i in range(len(results)):
            results[i]["base_output"] = msg
            results[i]["base_metrics"] = skipped_base_placeholder_metrics()

    # --- Phase 2: Fine-Tuned Model ---
    print("\nLoading fine-tuned model...")
    if not os.path.exists(FINETUNED_PATH):
        raise FileNotFoundError(
            f"Fine-tuned model not found at '{FINETUNED_PATH}'. Run training/train.py first."
        )

    ft_tokenizer = load_tokenizer_for_t5_checkpoint(FINETUNED_PATH, BASE_MODEL_NAME)
    ft_model = _load_t5_eval(FINETUNED_PATH, torch_dtype)
    ft_model.eval()

    print("Generating fine-tuned model answers...")
    for i, tc in enumerate(TEST_CASES):
        ft_out = generate_improved_answer(
            ft_model,
            ft_tokenizer,
            tc["question"],
            tc["weak_answer"],
            model_role="finetuned",
            max_new_tokens=ft_max_new_tokens,
            num_beams=ft_num_beams,
        )
        results[i]["finetuned_output"] = ft_out
        results[i]["ft_metrics"] = _score_output(ft_out, tc)

        if verbose:
            print_comparison(
                i,
                results[i]["prompt"],
                results[i]["prompt_base"],
                results[i]["base_output"],
                ft_out,
                tc,
                results[i]["base_metrics"],
                results[i]["ft_metrics"],
            )

    del ft_model
    del ft_tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    agg_base = {}
    agg_ft = {}
    metric_keys = ["bleu", "rouge_l", "word_overlap", "keyword_cov", "word_count"]
    for key in metric_keys:
        agg_base[key] = round(sum(r["base_metrics"][key] for r in results) / len(results), 4)
        agg_ft[key] = round(sum(r["ft_metrics"][key] for r in results) / len(results), 4)

    return results, agg_base, agg_ft


def write_eval_results_json(results, agg_base, agg_ft, meta=None) -> str:
    """Persist evaluation payload for the Streamlit UI (loaded after subprocess run)."""
    out_dir = os.path.join(BASE_DIR, "evaluation")
    os.makedirs(out_dir, exist_ok=True)
    results_path = os.path.join(out_dir, "eval_results.json")
    payload = {
        "results": results,
        "aggregated_base": agg_base,
        "aggregated_ft": agg_ft,
    }
    if meta:
        payload["meta"] = meta
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return results_path


def run_eval_quiet_and_save(*, skip_base: bool, eval_preset: str = "balanced") -> str:
    """
    For `evaluate.py --save-json` (Streamlit subprocess).
    Presets: fast (2 beams), balanced (4 beams, default), match (same beams/tokens as Improver, slow).
    """
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    preset = (eval_preset or "balanced").strip().lower()
    if preset == "fast":
        ft_b, ft_tok, base_tok, threads = 2, 200, 128, _default_eval_cpu_threads()
    elif preset == "match":
        ft_b, ft_tok, base_tok = NUM_BEAMS, min(MAX_NEW_TOKENS_FINETUNED, 384), min(
            MAX_NEW_TOKENS_BASE, 256
        )
        threads = 1
    else:
        preset = "balanced"
        ft_b, ft_tok, base_tok, threads = 4, 256, 192, _default_eval_cpu_threads()

    results, agg_base, agg_ft = get_evaluation_results_sequential(
        verbose=False,
        include_base=not skip_base,
        torch_dtype=eval_subprocess_torch_dtype(),
        ft_num_beams=ft_b,
        ft_max_new_tokens=ft_tok,
        base_max_new_tokens=base_tok,
        cpu_threads=threads,
    )
    meta = {
        "skip_base": skip_base,
        "eval_preset": preset,
        "dtype": str(eval_subprocess_torch_dtype()),
        "ft_num_beams": ft_b,
        "ft_max_new_tokens": ft_tok,
        "base_max_new_tokens": base_tok,
        "cpu_threads": threads,
        "note": (
            f"Preset '{preset}': see eval_preset. "
            "Use 'match' for same decode as Improver (slow). 'fast' is quickest; 'balanced' is default."
        ),
    }
    return write_eval_results_json(results, agg_base, agg_ft, meta=meta)


def run_evaluation():
    print("\n" + "=" * 70)
    print("  COMPARISON: BASE MODEL vs FINE-TUNED MODEL")
    print("=" * 70)

    results, agg_base, agg_ft = get_evaluation_results_sequential(verbose=True)

    # --- Summary ---
    print("\n" + "=" * 70)
    print("  EVALUATION SUMMARY")
    print("=" * 70)
    print(f"\n  Examples tested: {len(TEST_CASES)}")
    print(f"\n  {'Metric':<20} {'Base':>10} {'Fine-Tuned':>12} {'Improvement':>12}")
    print(f"  {'-'*20} {'-'*10} {'-'*12} {'-'*12}")
    for key in ["bleu", "rouge_l", "word_overlap", "keyword_cov"]:
        bv = agg_base[key]
        fv = agg_ft[key]
        delta = fv - bv
        pct = (delta / max(bv, 0.001)) * 100
        print(f"  {key:<20} {bv:>10.4f} {fv:>12.4f} {pct:>+11.1f}%")

    print(f"\n  Avg word count:  Base={agg_base['word_count']:.0f}  Fine-Tuned={agg_ft['word_count']:.0f}")

    if agg_ft["rouge_l"] > agg_base["rouge_l"]:
        print("\n  Fine-tuning SUCCESSFUL -- model produces better answers (ROUGE-L)")
    else:
        print("\n  Fine-tuning may need more epochs -- check outputs above")

    results_path = write_eval_results_json(results, agg_base, agg_ft)
    print(f"\n  Results saved to: {results_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare base vs fine-tuned T5 models")
    parser.add_argument(
        "--save-json",
        action="store_true",
        help="Run evaluation quietly and only write eval_results.json (for Streamlit subprocess).",
    )
    parser.add_argument(
        "--skip-base",
        action="store_true",
        help="Do not load the pretrained base model (avoids os error 1455 on low-RAM Windows).",
    )
    parser.add_argument(
        "--eval-preset",
        choices=("fast", "balanced", "match"),
        default="balanced",
        help="fast=2 beams (quickest); balanced=4 beams (default); match=6 beams + long caps like Improver (slow).",
    )
    args = parser.parse_args()
    if args.save_json:
        path = run_eval_quiet_and_save(
            skip_base=args.skip_base,
            eval_preset=args.eval_preset,
        )
        print(path, flush=True)
    else:
        run_evaluation()
