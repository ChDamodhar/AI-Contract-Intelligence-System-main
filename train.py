"""
Training Script — Tasks 3, 4, 5, 6, 7
Generates dataset, trains both models, evaluates them, and saves
all artefacts (weights, vocabulary, visualisations, metrics).
"""

import os
import sys
import json
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ── Ensure src is importable ──────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from data.generate_dataset import generate_dataset
from src.data_loader import (load_data, eda_summary,
                              plot_clause_distribution, plot_word_frequency,
                              plot_wordcloud, plot_length_histogram,
                              plot_length_by_clause)
from src.preprocessing import build_pipeline, oov_rate, VOCAB_SIZE, MAX_LEN
from src.models import (build_baseline_model, AttentionModel,
                        compile_and_train, evaluate_model)
from src.positional_encoding import (plot_pe_heatmap, plot_individual_positions,
                                     plot_clause_comparison, explain_clause_difference)
from src.attention_analysis import (extract_token_attention, top_attention_tokens,
                                    plot_attention_heatmap, plot_token_importance,
                                    plot_highlighted_text)

# ── Directories ───────────────────────────────────────────────────────────────
os.makedirs("data",          exist_ok=True)
os.makedirs("artefacts",     exist_ok=True)
os.makedirs("artefacts/plots", exist_ok=True)

LABEL_NAMES = ["Termination", "Payment", "Confidentiality", "Liability", "Non-Compete"]

# ══════════════════════════════════════════════════════════════════════════════
# 0. Generate dataset
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 0 — Generating Synthetic Dataset")
print("="*60)
if not os.path.exists("data/contracts.json"):
    dataset = generate_dataset(1500)
    with open("data/contracts.json", "w") as f:
        json.dump(dataset, f, indent=2)
    print(f"  ✓ Generated {len(dataset)} records → data/contracts.json")
else:
    print("  ✓ Dataset already exists — skipping generation")

# ══════════════════════════════════════════════════════════════════════════════
# 1. EDA
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  TASK 1 — Exploratory Data Analysis")
print("="*60)
df = load_data("data/contracts.json")
stats = eda_summary(df)
print(f"  Total contracts        : {stats['total_contracts']}")
print(f"  Clause types           : {stats['clause_types']} → {stats['clause_type_names']}")
print(f"  Avg length (words)     : {stats['avg_length_words']}")
print(f"  Longest (words)        : {stats['longest_contract']['word_count']}")
print(f"  Shortest (words)       : {stats['shortest_contract']['word_count']}")
print(f"  Label distribution     : {stats['label_distribution']}")

# Save EDA stats
with open("artefacts/eda_stats.json", "w") as f:
    clean = {k: v for k, v in stats.items()
             if k not in ("longest_contract", "shortest_contract")}
    clean["longest_text"]  = stats["longest_contract"]["text"]
    clean["shortest_text"] = stats["shortest_contract"]["text"]
    json.dump(clean, f, indent=2)

# Generate plots
print("  → Generating EDA plots …")
plot_clause_distribution(df).savefig("artefacts/plots/01_clause_distribution.png", bbox_inches="tight")
plot_word_frequency(df).savefig("artefacts/plots/02_word_frequency.png",        bbox_inches="tight")
plot_wordcloud(df).savefig("artefacts/plots/03_wordcloud.png",                  bbox_inches="tight")
plot_length_histogram(df).savefig("artefacts/plots/04_length_histogram.png",    bbox_inches="tight")
plot_length_by_clause(df).savefig("artefacts/plots/05_length_by_clause.png",   bbox_inches="tight")
plt.close("all")
print("  ✓ EDA plots saved to artefacts/plots/")

# ══════════════════════════════════════════════════════════════════════════════
# 2. Text Engineering
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  TASK 2 — Text Engineering Pipeline")
print("="*60)
texts  = df["text"].tolist()
labels = df["label_id"].tolist()

X, y, vocab = build_pipeline(texts, labels, vocab_size=VOCAB_SIZE, max_len=MAX_LEN)
oov = oov_rate(texts, vocab)
print(f"  Vocabulary size : {len(vocab):,}")
print(f"  Sequence shape  : {X.shape}")
print(f"  OOV rate        : {oov:.2%}")
print(f"  Padding token   : index 0  →  sequences padded to length {MAX_LEN}")

# Save vocabulary
with open("artefacts/vocab.pkl", "wb") as f:
    pickle.dump(vocab, f)
print("  ✓ Vocabulary saved → artefacts/vocab.pkl")

# Train / Val / Test split  (70 / 15 / 15)
X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.176, stratify=y_tv, random_state=42)
print(f"  Train:{len(X_train)}  Val:{len(X_val)}  Test:{len(X_test)}")

# ══════════════════════════════════════════════════════════════════════════════
# 3. Baseline Model
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  TASK 3 — Baseline Model")
print("="*60)
baseline = build_baseline_model(vocab_size=len(vocab), embed_dim=64,
                                max_len=MAX_LEN, num_classes=5)
baseline.summary()
hist_b = compile_and_train(baseline, X_train, y_train, X_val, y_val,
                           epochs=30, batch_size=32, label_names=LABEL_NAMES)
metrics_b, _ = evaluate_model(baseline, X_test, y_test, label_names=LABEL_NAMES)
print("\n  BASELINE METRICS")
print(f"  Accuracy  : {metrics_b['accuracy']}")
print(f"  Precision : {metrics_b['precision']}")
print(f"  Recall    : {metrics_b['recall']}")
print(f"  F1 Score  : {metrics_b['f1']}")
print("\n  Classification Report:")
print(metrics_b["report"])

baseline.save("artefacts/baseline_model.keras")
with open("artefacts/baseline_metrics.json", "w") as f:
    json.dump({k: v for k, v in metrics_b.items() if k != "report"}, f, indent=2)

# Training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(hist_b.history["accuracy"], label="Train", color="#1B4F72")
axes[0].plot(hist_b.history["val_accuracy"], label="Val", color="#E67E22")
axes[0].set_title("Baseline — Accuracy"); axes[0].legend()
axes[1].plot(hist_b.history["loss"], label="Train", color="#1B4F72")
axes[1].plot(hist_b.history["val_loss"], label="Val", color="#E67E22")
axes[1].set_title("Baseline — Loss"); axes[1].legend()
plt.tight_layout()
plt.savefig("artefacts/plots/06_baseline_training.png", bbox_inches="tight")
plt.close("all")

# ══════════════════════════════════════════════════════════════════════════════
# 4. Attention Model
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  TASK 4 — Self-Attention Model")
print("="*60)
attn_model = AttentionModel(vocab_size=len(vocab), max_len=MAX_LEN,
                            embed_dim=64, num_heads=4, ff_dim=128, num_classes=5)
hist_a = compile_and_train(attn_model, X_train, y_train, X_val, y_val,
                           epochs=30, batch_size=32, label_names=LABEL_NAMES)
metrics_a, _ = evaluate_model(attn_model, X_test, y_test, label_names=LABEL_NAMES)
print("\n  ATTENTION MODEL METRICS")
print(f"  Accuracy  : {metrics_a['accuracy']}")
print(f"  Precision : {metrics_a['precision']}")
print(f"  Recall    : {metrics_a['recall']}")
print(f"  F1 Score  : {metrics_a['f1']}")
print("\n  Classification Report:")
print(metrics_a["report"])

attn_model.save_weights("artefacts/attention_model_weights.weights.h5")
with open("artefacts/attention_metrics.json", "w") as f:
    json.dump({k: v for k, v in metrics_a.items() if k != "report"}, f, indent=2)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(hist_a.history["accuracy"], label="Train", color="#27AE60")
axes[0].plot(hist_a.history["val_accuracy"], label="Val", color="#E67E22")
axes[0].set_title("Attention — Accuracy"); axes[0].legend()
axes[1].plot(hist_a.history["loss"], label="Train", color="#27AE60")
axes[1].plot(hist_a.history["val_loss"], label="Val", color="#E67E22")
axes[1].set_title("Attention — Loss"); axes[1].legend()
plt.tight_layout()
plt.savefig("artefacts/plots/07_attention_training.png", bbox_inches="tight")
plt.close("all")

# ══════════════════════════════════════════════════════════════════════════════
# 5. Positional Encoding Visualisations
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  TASK 5 — Positional Encoding Visualisations")
print("="*60)
plot_pe_heatmap(max_len=50, d_model=64).savefig(
    "artefacts/plots/08_pe_heatmap.png", bbox_inches="tight")
plot_individual_positions(positions_to_plot=[0,1,2,3,4,9,19,49], d_model=64).savefig(
    "artefacts/plots/09_pe_individual_positions.png", bbox_inches="tight")
plt.close("all")
print("  ✓ PE heatmap and per-position plots saved")

# ══════════════════════════════════════════════════════════════════════════════
# 6. Clause Understanding Analysis
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  TASK 6 — Clause Understanding Analysis")
print("="*60)
plot_clause_comparison(d_model=32).savefig(
    "artefacts/plots/10_clause_comparison.png", bbox_inches="tight")
plt.close("all")
print(explain_clause_difference())
with open("artefacts/clause_explanation.txt", "w") as f:
    f.write(explain_clause_difference())

# ══════════════════════════════════════════════════════════════════════════════
# 7. Attention Analysis
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  TASK 7 — Attention Analysis")
print("="*60)

# Pick a sample from each class
from src.preprocessing import clean_text, tokenize, encode_sequence
sample_texts = [
    "Payment shall be made within 30 days of receipt of invoice.",
    "Either party may terminate this agreement upon 30 days written notice.",
    "Each party agrees to keep confidential all proprietary information.",
    "Neither party shall be liable for indirect or consequential damages.",
    "The employee agrees not to engage in any competing business for 2 years.",
]
sample_labels = ["Payment", "Termination", "Confidentiality", "Liability", "Non-Compete"]

for idx, (text, lbl) in enumerate(zip(sample_texts, sample_labels)):
    tokens = tokenize(clean_text(text))
    ids    = encode_sequence(tokens, vocab, MAX_LEN)
    scores = extract_token_attention(attn_model, np.array(ids), tokens)

    top = top_attention_tokens(tokens, scores, top_k=5)
    print(f"\n  [{lbl}]  Top-5 attended tokens:")
    for tok, sc in top:
        print(f"    {tok:20s}  {sc:.4f}")

    # Full attention matrix for first sample
    raw = attn_model.get_attention_weights(np.array([ids]))   # [1,heads,seq,seq]
    attn_mat = raw[0]   # [heads, seq, seq]
    plot_attention_heatmap(attn_mat, tokens, head=0).savefig(
        f"artefacts/plots/11_{idx}_attn_heatmap_{lbl.lower()}.png", bbox_inches="tight")
    plot_token_importance(tokens, scores).savefig(
        f"artefacts/plots/12_{idx}_token_importance_{lbl.lower()}.png", bbox_inches="tight")
    plot_highlighted_text(tokens, scores).savefig(
        f"artefacts/plots/13_{idx}_highlighted_{lbl.lower()}.png", bbox_inches="tight")
    plt.close("all")

print("\n  ✓ Attention analysis plots saved")

# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  ALL TASKS COMPLETE")
print("="*60)
print(f"\n  Baseline  → Acc:{metrics_b['accuracy']}  F1:{metrics_b['f1']}")
print(f"  Attention → Acc:{metrics_a['accuracy']}  F1:{metrics_a['f1']}")
print("\n  Artefacts saved to  ./artefacts/")
print("  Launch dashboard :  streamlit run app.py\n")
