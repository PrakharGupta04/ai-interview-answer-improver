"""Shared prompt + generation for training-aligned inference.

Fine-tuned: exact dataset template + beam search.
Base (comparison/eval only): zero-shot coach prompt without the phrase 'Weak Answer:'.
"""
from __future__ import annotations

import os
import re
from difflib import SequenceMatcher

import torch
from transformers import AutoTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FINETUNED_PATH = os.path.join(BASE_DIR, "training", "fine_tuned_model")
BASE_MODEL_NAME = "google/flan-t5-base"

# Match train.py MAX_INPUT_LEN / target headroom
MAX_INPUT_LEN = 192
MAX_NEW_TOKENS_FINETUNED = 384
MAX_NEW_TOKENS_BASE = 256
NUM_BEAMS = 6
LENGTH_PENALTY = 1.5
NO_REPEAT_NGRAM_SIZE = 3
FINETUNED_REPETITION_PENALTY = 1.22
BASE_REPETITION_PENALTY = 1.12


def build_interview_prompt(question: str, weak_answer: str) -> str:
    """Exact string format used in dataset/generate_dataset.py (TEMPLATE)."""
    q = (question or "").strip()
    w = (weak_answer or "").strip()
    return (
        "Improve this interview answer.\n"
        f"Question: {q}\n"
        f"Weak Answer: {w}"
    )


def build_base_comparison_prompt(question: str, weak_answer: str) -> str:
    """
    Zero-shot prompt for the *pretrained* model only. Avoids the substring
    "Weak Answer:" which often causes the base model to emit "Weak" or echo labels.
    """
    q = (question or "").strip()
    w = (weak_answer or "").strip()
    return (
        "You are a senior engineer helping a candidate practice technical interviews.\n"
        "Write a clear, accurate, multi-sentence improved answer. Include definitions "
        "and time/space complexity when relevant. Do not repeat the question alone, "
        "do not output only a title, and do not reply with a single word.\n\n"
        f"Interview question: {q}\n"
        f"Candidate's draft (may be incomplete): {w}\n\n"
        "Improved answer:"
    )


def build_prompt_for_role(question: str, weak_answer: str, model_role: str) -> str:
    if model_role == "finetuned":
        return build_interview_prompt(question, weak_answer)
    if model_role == "base":
        return build_base_comparison_prompt(question, weak_answer)
    raise ValueError(f"model_role must be 'finetuned' or 'base', got {model_role!r}")


def model_load_dtype():
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def load_tokenizer(path_or_hub_id: str, *, fallback_hub_id: str = None):
    try:
        return AutoTokenizer.from_pretrained(path_or_hub_id, legacy=False, use_fast=True)
    except Exception:
        if fallback_hub_id:
            return AutoTokenizer.from_pretrained(fallback_hub_id, legacy=False, use_fast=True)
        raise


def load_tokenizer_for_t5_checkpoint(local_dir: str, hub_fallback: str):
    cfg = os.path.join(local_dir, "tokenizer_config.json")
    if not os.path.isfile(cfg):
        return load_tokenizer(hub_fallback)
    return load_tokenizer(local_dir, fallback_hub_id=hub_fallback)


def configure_tokenizer(tokenizer):
    """T5 generation with padded batches expects left padding on the encoder."""
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"


def generate_from_prompt(
    model,
    tokenizer,
    prompt: str,
    *,
    mode: str = "finetuned",
    max_input_len: int = MAX_INPUT_LEN,
    max_new_tokens: int | None = None,
    num_beams: int | None = None,
) -> str:
    """
    mode='finetuned': beam search + repetition penalty (training task).
    mode='base': sampling for a more useful pretrained baseline in comparisons.
    """
    configure_tokenizer(tokenizer)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=max_input_len,
        truncation=True,
        padding=True,
    ).to(model.device)

    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    if mode == "finetuned":
        mlen = max_new_tokens if max_new_tokens is not None else MAX_NEW_TOKENS_FINETUNED
        beams = num_beams if num_beams is not None else NUM_BEAMS
        gen_kwargs = dict(
            max_new_tokens=mlen,
            num_beams=beams,
            early_stopping=True,
            no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
            length_penalty=LENGTH_PENALTY,
            repetition_penalty=FINETUNED_REPETITION_PENALTY,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
    elif mode == "base":
        mlen = max_new_tokens if max_new_tokens is not None else MAX_NEW_TOKENS_BASE
        gen_kwargs = dict(
            max_new_tokens=mlen,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            num_beams=1,
            repetition_penalty=BASE_REPETITION_PENALTY,
            min_new_tokens=28,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            **gen_kwargs,
        )
    text = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    ).strip()
    text = post_clean_output(text, prompt)
    return text


def strip_near_duplicate_opening(text: str, weak_answer: str) -> str:
    """Drop openings that mostly repeat the weak answer (full line or clause before ':')."""
    w = (weak_answer or "").strip()
    if len(w) < 16:
        return text.strip()
    t = text.strip()
    if not t:
        return t

    def _ratio(a: str, b: str) -> float:
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()

    # Clause before first ':' (common pattern: "<repeat of weak>: hallucination")
    if ":" in t:
        before, after = t.split(":", 1)
        b, a2 = before.strip(), after.strip()
        if _ratio(b, w) > 0.82 and len(a2) >= 20:
            return a2

    parts = re.split(r"(?<=[.!?])\s+", t, maxsplit=1)
    first = parts[0].strip()
    rest = parts[1].strip() if len(parts) > 1 else ""
    if _ratio(first, w) > 0.82 and rest:
        return rest
    return t


def post_clean_output(text: str, prompt: str) -> str:
    """Drop accidental echo of instruction lines at the start of the hypothesis."""
    if not text:
        return text
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return text.strip()
    # If the model pasted "Improved answer:" as first line only, keep the rest
    joined = "\n".join(lines)
    prefix = "improved answer:"
    low_first = lines[0].lower()
    if low_first.startswith(prefix):
        rest = lines[0][len(prefix) :].strip()
        if rest:
            lines[0] = rest
        else:
            lines = lines[1:]
        joined = "\n".join(lines) if lines else text.strip()
    return joined.strip()


def generate_improved_answer(
    model,
    tokenizer,
    question: str,
    weak_answer: str,
    *,
    model_role: str = "finetuned",
    max_new_tokens: int | None = None,
    num_beams: int | None = None,
) -> str:
    prompt = build_prompt_for_role(question, weak_answer, model_role)
    mode = "finetuned" if model_role == "finetuned" else "base"
    text = generate_from_prompt(
        model,
        tokenizer,
        prompt,
        mode=mode,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
    )
    if model_role == "finetuned":
        text = strip_near_duplicate_opening(text, weak_answer)
        text = polish_common_improver_glitches(text, question)
    return text


def polish_common_improver_glitches(text: str, question: str) -> str:
    """Tiny deterministic cleanups for frequent Flan-T5 phrasing bugs (does not change facts)."""
    t = text.strip()
    if not t:
        return t
    qlow = (question or "").lower()
    # "What is Machine Learning?" -> model often says "A Machine Learning (ML) is..."
    if "machine learning" in qlow and re.match(r"^A\s+Machine\s+Learning\b", t, re.I):
        t = re.sub(r"^A\s+Machine\s+Learning\b", "Machine learning", t, count=1, flags=re.I)
    return t
