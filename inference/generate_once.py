"""
Load exactly one T5 (base or fine-tuned), generate one answer, print JSON, exit.
Used by Streamlit side-by-side comparison so only one model is in memory at a time.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import torch
from transformers import T5ForConditionalGeneration

from interview_inference import (
    BASE_MODEL_NAME,
    FINETUNED_PATH,
    generate_improved_answer,
    load_tokenizer,
    load_tokenizer_for_t5_checkpoint,
)


def _eval_dtype():
    if torch.cuda.is_available():
        return torch.bfloat16
    return torch.float16


def _load_t5(path_or_id: str, dtype: torch.dtype):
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stdin",
        action="store_true",
        help='Read one JSON object from stdin: {"role":"base"|"finetuned","question":"...","weak":"..."}',
    )
    args = parser.parse_args()
    if not args.stdin:
        print(
            json.dumps({"ok": False, "text": "", "error": "Use --stdin with JSON payload"}),
            flush=True,
        )
        sys.exit(2)

    try:
        payload = json.load(sys.stdin)
    except Exception as e:
        print(json.dumps({"ok": False, "text": "", "error": f"stdin JSON: {e}"}), flush=True)
        sys.exit(2)

    role = payload.get("role")
    question = (payload.get("question") or "").strip()
    weak = (payload.get("weak") or "").strip()
    if role not in ("base", "finetuned"):
        print(
            json.dumps({"ok": False, "text": "", "error": "role must be base or finetuned"}),
            flush=True,
        )
        sys.exit(2)
    if not question or not weak:
        print(
            json.dumps({"ok": False, "text": "", "error": "question and weak must be non-empty"}),
            flush=True,
        )
        sys.exit(2)

    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    dtype = _eval_dtype()
    try:
        if role == "base":
            tok = load_tokenizer(BASE_MODEL_NAME)
            model = _load_t5(BASE_MODEL_NAME, dtype)
        else:
            if not os.path.isdir(FINETUNED_PATH):
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "text": "",
                            "error": f"Fine-tuned model not found at {FINETUNED_PATH}",
                        }
                    ),
                    flush=True,
                )
                sys.exit(2)
            tok = load_tokenizer_for_t5_checkpoint(FINETUNED_PATH, BASE_MODEL_NAME)
            model = _load_t5(FINETUNED_PATH, dtype)
        model.eval()
        text = generate_improved_answer(
            model,
            tok,
            question,
            weak,
            model_role=role,
        )
        del model
        del tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(json.dumps({"ok": True, "text": text, "error": None}, ensure_ascii=True), flush=True)
    except Exception as e:
        print(
            json.dumps({"ok": False, "text": "", "error": str(e)}, ensure_ascii=True),
            flush=True,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
