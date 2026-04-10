"""
Inference Script: AI Interview Answer Improver
Usage:
  python inference/improve_answer.py
  python inference/improve_answer.py --question "..." --answer "..." --domain "DSA"
  python inference/improve_answer.py --interactive
"""

import argparse
import os
import sys
import textwrap

from transformers import T5ForConditionalGeneration

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from interview_inference import (
    BASE_MODEL_NAME,
    FINETUNED_PATH,
    generate_improved_answer,
    load_tokenizer,
    load_tokenizer_for_t5_checkpoint,
    model_load_dtype,
)

MODEL_PATH = FINETUNED_PATH
DOMAINS = ["DSA", "DBMS", "OS", "CN", "ML"]

_model_cache = {}


def load_model(model_path: str = MODEL_PATH):
    """Load and cache (model, tokenizer) per checkpoint path."""
    if model_path not in _model_cache:
        print(f"Loading model from: {model_path}")
        dtype = model_load_dtype()
        if os.path.isdir(model_path) and os.path.isfile(
            os.path.join(model_path, "tokenizer_config.json")
        ):
            tokenizer = load_tokenizer_for_t5_checkpoint(model_path, BASE_MODEL_NAME)
        else:
            tokenizer = load_tokenizer(BASE_MODEL_NAME)
        model = T5ForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        model.eval()
        _model_cache[model_path] = (model, tokenizer)
        print("Model loaded.\n")
    return _model_cache[model_path]


def improve_answer(
    question: str,
    weak_answer: str,
    domain: str = "DSA",
    model_path: str = MODEL_PATH,
    num_beams: int = None,
    max_new_tokens: int = None,
) -> str:
    model, tokenizer = load_model(model_path)
    domain = domain.upper()
    if domain not in DOMAINS:
        domain = "DSA"

    return generate_improved_answer(
        model,
        tokenizer,
        question,
        weak_answer,
        model_role="finetuned",
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
    )


def print_result(question, weak_answer, domain, improved):
    w = 68
    print("\n" + "-" * w)
    print("  AI Interview Answer Improver")
    print("-" * w)
    print(f"\n  Domain: {domain}")
    print(f"\n  Question:")
    print(textwrap.fill(question, width=w - 4,
                        initial_indent="    ", subsequent_indent="    "))
    print(f"\n  Weak answer:")
    print(textwrap.fill(weak_answer, width=w - 4,
                        initial_indent="    ", subsequent_indent="    "))
    print(f"\n  Improved answer:")
    print("  " + "-" * (w - 2))
    for line in improved.split("\n"):
        print("  " + line)
    print("-" * w)


DEMO_EXAMPLES = [
    {
        "domain": "DSA",
        "question": "What is a binary tree?",
        "weak_answer": "A binary tree is a tree where each node has at most two children.",
    },
    {
        "domain": "DBMS",
        "question": "What is a deadlock in DBMS?",
        "weak_answer": "Deadlock is when two transactions wait for each other's locks.",
    },
]


def interactive_mode():
    print("\n" + "=" * 68)
    print("  AI Interview Answer Improver — Interactive Mode")
    print("  Type 'quit' to exit, 'demo' to run demo examples")
    print("=" * 68)

    load_model()

    while True:
        print(f"\n  Available domains: {', '.join(DOMAINS)}")
        domain = input("  Enter domain: ").strip().upper()
        if domain.lower() == "quit":
            break
        if domain.lower() == "demo":
            run_demos()
            continue
        if domain not in DOMAINS:
            print(f"  Invalid domain. Choose from: {', '.join(DOMAINS)}")
            continue

        question = input("  Enter interview question: ").strip()
        if question.lower() == "quit":
            break

        weak = input("  Enter weak/incomplete answer: ").strip()
        if weak.lower() == "quit":
            break

        print("\n  Generating improved answer...")
        improved = improve_answer(question, weak, domain)
        print_result(question, weak, domain, improved)


def run_demos():
    print("\n" + "=" * 68)
    print("  Running Demo Examples")
    print("=" * 68)
    load_model()

    for i, ex in enumerate(DEMO_EXAMPLES, 1):
        print(f"\n  [Demo {i}/{len(DEMO_EXAMPLES)}] Generating...")
        improved = improve_answer(ex["question"], ex["weak_answer"], ex["domain"])
        print_result(ex["question"], ex["weak_answer"], ex["domain"], improved)
        input("\n  Press Enter for next example...")


def main():
    global MODEL_PATH
    parser = argparse.ArgumentParser(
        description="AI Interview Answer Improver — Inference Script"
    )
    parser.add_argument("--question", "-q", type=str, default=None)
    parser.add_argument("--answer", "-a", type=str, default=None)
    parser.add_argument("--domain", "-d", type=str, default="DSA",
                        choices=DOMAINS)
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Interactive mode")
    parser.add_argument("--demo", action="store_true",
                        help="Run demo examples")
    parser.add_argument("--model_path", "-m", type=str, default=FINETUNED_PATH)
    parser.add_argument("--beams", type=int, default=None)

    args = parser.parse_args()
    MODEL_PATH = args.model_path

    if args.interactive:
        interactive_mode()
    elif args.demo:
        run_demos()
    elif args.question and args.answer:
        load_model(args.model_path)
        improved = improve_answer(
            args.question, args.answer, args.domain,
            model_path=args.model_path,
            num_beams=args.beams,
        )
        print_result(args.question, args.answer, args.domain, improved)
    else:
        print("No arguments provided — running a quick demo.")
        load_model(args.model_path)
        ex = DEMO_EXAMPLES[0]
        improved = improve_answer(ex["question"], ex["weak_answer"], ex["domain"],
                                  model_path=args.model_path)
        print_result(ex["question"], ex["weak_answer"], ex["domain"], improved)


if __name__ == "__main__":
    main()
