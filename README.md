# AI Contract Intelligence System
### NLP + Attention + Positional Encoding

> Automatically identify and classify critical legal clauses using Transformer-based multi-head self-attention.

---

## 🎯 Project Goal
Build an AI system that understands legal contracts and automatically identifies five critical clause types:
- 🔴 **Termination Clause**
- 💰 **Payment Clause**
- 🔒 **Confidentiality Clause**
- ⚖️ **Liability Clause**
- 🚫 **Non-Compete Clause**

---

## 📁 Project Structure

```
AI-Contract-Intelligence-System/
├── data/
│   ├── generate_dataset.py     # Synthetic dataset generator (1,500 clauses)
│   └── contracts.json          # Generated dataset (auto-created)
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Task 1 — EDA & visualizations
│   ├── preprocessing.py        # Task 2 — Text engineering pipeline
│   ├── models.py               # Tasks 3 & 4 — Baseline + Attention models
│   ├── positional_encoding.py  # Tasks 5 & 6 — PE from scratch + clause analysis
│   └── attention_analysis.py   # Task 7 — Attention weight extraction
├── artefacts/                  # Generated models, metrics & plots (auto-created)
│   ├── plots/
│   ├── vocab.pkl
│   ├── baseline_model.keras
│   ├── attention_model_weights.weights.h5
│   ├── baseline_metrics.json
│   └── attention_metrics.json
├── train.py                    # Master training script (Tasks 1–7)
├── app.py                      # Task 8 — Streamlit dashboard
└── requirements.txt
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train all models (Tasks 1–7)
```bash
python train.py
```
This will:
- Generate the synthetic dataset
- Run EDA and save all plots
- Build the text engineering pipeline
- Train the Baseline model
- Train the Self-Attention Transformer model
- Generate positional encoding visualizations
- Run attention analysis on sample clauses

### 3. Launch the Dashboard (Task 8)
```bash
streamlit run app.py
```

---

## 📋 Tasks Summary

| Task | Description | Key Output |
|------|-------------|------------|
| 1 | Dataset Investigation (EDA) | Statistics + 5 visualizations |
| 2 | Text Engineering Pipeline | Vocab + encoded sequences |
| 3 | Baseline Model | Accuracy / Precision / Recall / F1 |
| 4 | Self-Attention Model | Transformer + attention weights |
| 5 | Positional Encoding | Sine/cosine heatmaps from scratch |
| 6 | Clause Understanding | "Payment 30 days" vs "30 days payment" |
| 7 | Attention Analysis | Top-k important tokens highlighted |
| 8 | Streamlit Dashboard | Full interactive intelligence system |

---

## 🛠️ Tech Stack
- **TensorFlow 2.x** — Embedding, MultiHeadAttention, Dense layers
- **NumPy** — Positional encoding from scratch
- **Scikit-learn** — Train/val/test split, metrics
- **Streamlit** — Interactive dashboard
- **Plotly + Seaborn** — Interactive charts and heatmaps
- **WordCloud** — Corpus word frequency cloud

---

## 📊 Dataset
Dataset is synthetically generated to mirror the [ContractNLI](https://stanfordnlp.github.io/contract-nli/) structure with 1,500 realistic contract clause examples across all 5 clause types. Each clause is generated from legally-realistic templates with natural language variation.

---

## ⚖️ Text Engineering Justifications

**Why padding is required?**
Neural networks require fixed-size inputs. Padding standardises all sequences to `MAX_LEN=64` tokens by appending `<PAD>` (index 0) so they can be batched into rectangular tensors for GPU-parallel training.

**Why vocabulary size matters?**
Too small → excessive `<UNK>` tokens destroy discriminative signal. Too large → embedding matrix bloat + overfitting risk. Our choice of `VOCAB_SIZE=8,000` covers ~97% of corpus tokens with a compact 512K-parameter embedding matrix.