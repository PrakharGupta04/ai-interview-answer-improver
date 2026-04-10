# 🎯 AI Interview Answer Improver

**Fine-tuned `google/flan-t5-base` for Computer Science interview coaching**  
248M parameters · Trained on Kaggle T4 GPU · Structured answer generation

## 🧠 Model Details

- Base Model: google/flan-t5-base
- Parameters: 248M
- Fine-tuned on custom interview dataset
- Task: Improve weak interview answers into structured responses

## 📊 Evaluation Metrics

- BLEU Score
- ROUGE-L
- Word Overlap
- Keyword Coverage
- Structure Score

## 🔍 Example

**Input:**
Weak Answer: "Binary search finds element fast"

**Output:**
Binary search is an efficient algorithm that finds an element in a sorted array in O(log n) time...
---

## 📁 Project Structure

```
interview_improver/
├── dataset/
│   ├── generate_dataset.py       ← Generates 1000+ training examples
│   ├── interview_dataset.json    ← Generated (after running generator)
│   ├── train.jsonl               ← Training split
│   └── eval.jsonl                ← Validation split
├── training/
│   ├── train.py                  ← Full training script
│   ├── fine_tuned_model/         ← Saved model (after training)
│   └── training_metrics.json     ← Training metrics
├── evaluation/
│   ├── evaluate.py               ← Base vs fine-tuned comparison (BLEU, ROUGE-L)
│   └── eval_results.json         ← Saved evaluation results
├── inference/
│   └── improve_answer.py         ← Inference script (CLI + Python API)
├── frontend/
│   └── app.py                    ← Streamlit web UI with comparison & charts
├── AI_Interview_Answer_Improver.ipynb  ← Complete Colab/Kaggle notebook
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Option 1: Use the Notebook (Easiest)
1. Upload `AI_Interview_Answer_Improver.ipynb` to Google Colab or Kaggle
2. Run cells in order
3. Done!

### Option 2: Run Locally

---

## 📋 Step-by-Step Execution Guide

### STEP 1: Install Dependencies
```bash
pip install -r requirements.txt
```

---

### STEP 2: Generate Dataset
```bash
python dataset/generate_dataset.py
```

✅ Expected output:
```
Generating dataset...
  Total examples generated: 1000+
  Saved to dataset/interview_dataset.json
```

---

### STEP 3: Train the Model
```bash
python training/train.py
```

✅ Expected output:
```
Step 2: Loading tokenizer and model...
  Model: google/flan-t5-base
  Parameters: 247,577,856

Training Complete!
  Training loss: X.XXXX
Model saved to: training/fine_tuned_model
```

⏱️ **Expected runtime:** ~20-40 min on GPU, several hours on CPU

---

### STEP 4: Evaluate (Compare Base vs Fine-Tuned)
```bash
python evaluation/evaluate.py
```

✅ Expected output: Detailed comparison with BLEU, ROUGE-L, word overlap, and keyword coverage metrics for 5 domains.

---

### STEP 5: Run Inference
```bash
# Quick test (all 5 demos)
python inference/improve_answer.py --demo

# Single question
python inference/improve_answer.py \
  --domain DSA \
  --question "What is a binary search tree?" \
  --answer "It's a tree where left is smaller and right is bigger."
```

---

### STEP 6: Launch Streamlit UI
```bash
streamlit run frontend/app.py
```

The UI includes:
- **🚀 Improver Tab**: Enter a question and get an improved answer
- **⚖️ Comparison Tab**: Side-by-side base vs fine-tuned output
- **📊 Evaluation Tab**: Full metrics dashboard with BLEU, ROUGE-L charts

---

## 🔧 Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Re-run `pip install -r requirements.txt` |
| Out of RAM | Reduce `TRAIN_BATCH` to 2 in train.py |
| NaN loss | Already prevented — fixed padding ensures valid labels |
| Model not found | Run `train.py` before `evaluate.py` or `improve_answer.py` |
| Streamlit port busy | `pkill -f streamlit` then restart |

---

## 📊 Training Configuration

| Parameter | Value | Reason |
|-----------|-------|--------|
| Model | google/flan-t5-base | 248M params — good quality, fits in GPU RAM |
| Batch size | 4 | Safe for GPU memory |
| Gradient accumulation | 4 | Effective batch = 16 |
| Max input length | 192 tokens | Covers full prompts without truncation |
| Max target length | 256 tokens | Covers full structured answers |
| Epochs | 3 | Enough for convergence with early stopping |
| Learning rate | 3e-4 | Standard for T5 fine-tuning |
| Gradient clipping | 1.0 | Prevents exploding gradients |
| Loss | Cross-entropy with -100 padding mask | Prevents zero/NaN loss |

---

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| BLEU | N-gram precision with brevity penalty |
| ROUGE-L | Longest common subsequence F1 |
| Word Overlap | Fraction of expected words present |
| Keyword Coverage | Fraction of domain-specific keywords found |
| Word Count | Output verbosity comparison |

---

## 🏗️ Dataset Structure

Each training example follows:

```json
{
  "input": "Improve this interview answer.\nQuestion: What is a BST?\nWeak Answer: It's a tree with ordered nodes.",
  "output": "A Binary Search Tree (BST) is..."
}
```

**Domains:** DSA · DBMS · OS · CN · ML · OOP · SD · PYTHON · JAVA · WEB + more  
**Augmented** with varied phrasings per question.

---

## 📄 License
MIT — Free for educational and personal use.
