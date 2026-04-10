"""
Training Script: AI Interview Answer Improver
Model: google/flan-t5-base
Trainer: HuggingFace Trainer (simple, stable)

Run in Google Colab:
  !python training/train.py
"""

import os
import json
import math
import numpy as np
import torch
from torch.utils.data import Dataset

from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)
from datasets import load_dataset, DatasetDict

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
MODEL_NAME      = "google/flan-t5-base"
DATASET_PATH    = "dataset/interview_dataset.json"
OUTPUT_DIR      = "training/model_output"
LOG_DIR         = "training/logs"

MAX_INPUT_LEN   = 192   # tokens — fits new clean input format without truncation
MAX_TARGET_LEN  = 256   # tokens — fits full prose answer paragraphs

TRAIN_BATCH     = 4
EVAL_BATCH      = 4
GRAD_ACCUM      = 4     # effective batch = 16
LEARNING_RATE   = 3e-4
NUM_EPOCHS      = 3
WARMUP_RATIO    = 0.1
WEIGHT_DECAY    = 0.01
MAX_GRAD_NORM   = 1.0   # gradient clipping

SEED            = 42
EVAL_SPLIT      = 0.1   # 10% for validation

torch.manual_seed(SEED)
np.random.seed(SEED)

# ──────────────────────────────────────────────
# 1. LOAD & SPLIT DATASET
# ──────────────────────────────────────────────
print("=" * 60)
print("Step 1: Loading dataset...")
print("=" * 60)

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    raw_data = json.load(f)

print(f"  Total examples: {len(raw_data)}")

# Shuffle and split
import random
random.seed(SEED)
random.shuffle(raw_data)

split_idx = int(len(raw_data) * (1 - EVAL_SPLIT))
train_data = raw_data[:split_idx]
eval_data  = raw_data[split_idx:]

print(f"  Train: {len(train_data)}, Eval: {len(eval_data)}")

# Save splits as jsonl for HuggingFace datasets
os.makedirs("dataset", exist_ok=True)
def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

save_jsonl(train_data, "dataset/train.jsonl")
save_jsonl(eval_data,  "dataset/eval.jsonl")

raw_datasets = load_dataset(
    "json",
    data_files={"train": "dataset/train.jsonl", "validation": "dataset/eval.jsonl"}
)
print("  Dataset loaded via HuggingFace datasets ✓")
print(f"  {raw_datasets}")

# ──────────────────────────────────────────────
# 2. LOAD TOKENIZER & MODEL
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 2: Loading tokenizer and model...")
print("=" * 60)

tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)

# Count params
total_params = sum(p.numel() for p in model.parameters())
print(f"  Model: {MODEL_NAME}")
print(f"  Parameters: {total_params:,}")
print(f"  Tokenizer vocab size: {tokenizer.vocab_size}")

# ──────────────────────────────────────────────
# 3. TOKENIZATION
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 3: Tokenizing dataset...")
print("=" * 60)

def preprocess_function(examples):
    """
    Tokenize inputs and targets.
    - Pad to fixed lengths for stability.
    - Labels: replace padding token id with -100 so loss ignores padding.
    """
    model_inputs = tokenizer(
        examples["input"],
        max_length=MAX_INPUT_LEN,
        truncation=True,
        padding="max_length",
    )

    # Tokenize targets
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            examples["output"],
            max_length=MAX_TARGET_LEN,
            truncation=True,
            padding="max_length",
        )

    # Replace padding token id in labels with -100
    label_ids = []
    for label_seq in labels["input_ids"]:
        label_seq = [
            tok if tok != tokenizer.pad_token_id else -100
            for tok in label_seq
        ]
        label_ids.append(label_seq)

    model_inputs["labels"] = label_ids
    return model_inputs

# Determine which columns to remove (keep nothing except tokenised tensors)
_cols_to_remove = [c for c in raw_datasets["train"].column_names if c not in ("input_ids", "attention_mask", "labels")]
tokenized_datasets = raw_datasets.map(
    preprocess_function,
    batched=True,
    remove_columns=_cols_to_remove,
    desc="Tokenizing",
)

print(f"  Train tokenized: {len(tokenized_datasets['train'])} examples")
print(f"  Eval tokenized:  {len(tokenized_datasets['validation'])} examples")

# Sanity check: no empty labels, no all-negative labels
sample = tokenized_datasets["train"][0]
non_neg = [l for l in sample["labels"] if l != -100]
print(f"  Sanity check — non-padding label tokens in sample[0]: {len(non_neg)}")
assert len(non_neg) > 0, "ERROR: All labels are -100! Check tokenization."
print("  Tokenization sanity check passed ✓")

# ──────────────────────────────────────────────
# 4. DATA COLLATOR
# ──────────────────────────────────────────────
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,
    pad_to_multiple_of=8,
)

# ──────────────────────────────────────────────
# 5. METRICS
# ──────────────────────────────────────────────
def compute_metrics(eval_preds):
    """Compute token-level accuracy as a simple metric."""
    predictions, labels = eval_preds

    # Clip predictions to valid token range
    predictions = np.clip(predictions, 0, tokenizer.vocab_size - 1)

    # Decode predictions
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

    # Replace -100 in labels
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # Simple exact match metric
    exact_matches = sum(
        1 for p, l in zip(decoded_preds, decoded_labels) if p.strip() == l.strip()
    )
    exact_match_ratio = exact_matches / max(len(decoded_preds), 1)

    # Word overlap (rough BLEU-like)
    def word_overlap(pred, label):
        pred_words = set(pred.lower().split())
        label_words = set(label.lower().split())
        if not label_words:
            return 0.0
        return len(pred_words & label_words) / len(label_words)

    avg_overlap = np.mean([
        word_overlap(p, l) for p, l in zip(decoded_preds, decoded_labels)
    ])

    return {
        "exact_match": round(exact_match_ratio, 4),
        "word_overlap": round(float(avg_overlap), 4),
    }

# ──────────────────────────────────────────────
# 6. TRAINING ARGUMENTS
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 4: Configuring training...")
print("=" * 60)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Calculate steps
steps_per_epoch = math.ceil(len(tokenized_datasets["train"]) / (TRAIN_BATCH * GRAD_ACCUM))
total_steps = steps_per_epoch * NUM_EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)

print(f"  Steps per epoch (effective): {steps_per_epoch}")
print(f"  Total steps: {total_steps}")
print(f"  Warmup steps: {warmup_steps}")

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,

    # Batch sizes
    per_device_train_batch_size=TRAIN_BATCH,
    per_device_eval_batch_size=EVAL_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,

    # Optimizer
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    max_grad_norm=MAX_GRAD_NORM,       # gradient clipping
    warmup_steps=warmup_steps,
    lr_scheduler_type="cosine",

    # Evaluation
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="word_overlap",
    greater_is_better=True,

    # Generation (needed for Seq2Seq eval) — align with inference/interview_inference.py
    predict_with_generate=True,
    generation_max_length=MAX_TARGET_LEN,
    generation_num_beams=6,

    # Logging
    logging_dir=LOG_DIR,
    logging_steps=25,
    report_to="none",                  # no wandb

    # CPU / stability
    no_cuda=True,                      # force CPU
    seed=SEED,
    fp16=False,                        # no fp16 on CPU
    dataloader_num_workers=0,          # no multiprocessing in Colab
    dataloader_pin_memory=False,
)

print("  Training arguments configured ✓")

# ──────────────────────────────────────────────
# 7. TRAINER
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 5: Initializing Trainer...")
print("=" * 60)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

print("  Trainer initialized ✓")

# ──────────────────────────────────────────────
# 8. TRAIN
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 6: Starting training...")
print("  This will take ~15-40 min on Colab free CPU")
print("=" * 60)

train_result = trainer.train()

print("\n" + "=" * 60)
print("Training Complete!")
print("=" * 60)
print(f"  Total steps:     {train_result.global_step}")
print(f"  Training loss:   {train_result.training_loss:.4f}")
print(f"  Runtime:         {train_result.metrics.get('train_runtime', 0):.1f}s")

# ──────────────────────────────────────────────
# 9. EVALUATE
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 7: Evaluating on validation set...")
print("=" * 60)

eval_results = trainer.evaluate()
print("\nEvaluation Results:")
for k, v in eval_results.items():
    print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

# ──────────────────────────────────────────────
# 10. SAVE MODEL
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 8: Saving model...")
print("=" * 60)

SAVE_PATH = "training/fine_tuned_model"
trainer.save_model(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

print(f"  Model saved to: {SAVE_PATH}")
print("  Training complete! ✓")

# ──────────────────────────────────────────────
# 11. SAVE TRAINING METRICS
# ──────────────────────────────────────────────
metrics_path = "training/training_metrics.json"
all_metrics = {
    "train": train_result.metrics,
    "eval": eval_results,
    "config": {
        "model": MODEL_NAME,
        "epochs": NUM_EPOCHS,
        "train_examples": len(train_data),
        "eval_examples": len(eval_data),
        "max_input_len": MAX_INPUT_LEN,
        "max_target_len": MAX_TARGET_LEN,
        "learning_rate": LEARNING_RATE,
        "batch_size": TRAIN_BATCH,
        "grad_accum": GRAD_ACCUM,
    }
}

with open(metrics_path, "w") as f:
    json.dump(all_metrics, f, indent=2, default=str)

print(f"  Metrics saved to: {metrics_path}")
print("\nAll done! Run evaluation/evaluate.py next.")
