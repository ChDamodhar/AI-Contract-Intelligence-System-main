"""
Task 1 — Dataset Investigation & EDA
Loads contract data and produces exploratory statistics and visualizations.
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud

# ─── Colour Palette (classic professional) ────────────────────────────────────
PALETTE = ["#1B4F72", "#2E86C1", "#27AE60", "#E67E22", "#8E44AD"]
LABEL_COLORS = {
    "Termination": "#1B4F72",
    "Payment": "#2E86C1",
    "Confidentiality": "#27AE60",
    "Liability": "#E67E22",
    "Non-Compete": "#8E44AD",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
})


def load_data(path: str = "data/contracts.json") -> pd.DataFrame:
    """Load the contract dataset from JSON and return a DataFrame."""
    with open(path, "r") as f:
        records = json.load(f)
    df = pd.DataFrame(records)
    df["word_count"] = df["text"].apply(lambda t: len(t.split()))
    df["char_count"] = df["text"].apply(len)
    return df


def eda_summary(df: pd.DataFrame) -> dict:
    """Return key statistics for EDA."""
    stats = {
        "total_contracts": len(df),
        "clause_types": df["label"].nunique(),
        "clause_type_names": sorted(df["label"].unique().tolist()),
        "avg_length_words": round(df["word_count"].mean(), 1),
        "avg_length_chars": round(df["char_count"].mean(), 1),
        "longest_contract": df.loc[df["word_count"].idxmax()].to_dict(),
        "shortest_contract": df.loc[df["word_count"].idxmin()].to_dict(),
        "label_distribution": df["label"].value_counts().to_dict(),
    }
    return stats


# ── Visualization helpers ──────────────────────────────────────────────────────

def plot_clause_distribution(df: pd.DataFrame, save_path: str = None):
    """Bar chart + pie chart of clause type distribution."""
    counts = df["label"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Clause Type Distribution", fontsize=16, fontweight="bold", y=1.02)

    # Bar
    bars = axes[0].bar(counts.index, counts.values,
                       color=[LABEL_COLORS[l] for l in counts.index],
                       edgecolor="white", linewidth=0.8)
    axes[0].set_title("Count per Clause Type", fontsize=13)
    axes[0].set_xlabel("Clause Type", fontsize=11)
    axes[0].set_ylabel("Count", fontsize=11)
    axes[0].tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                     str(val), ha="center", fontsize=10, fontweight="bold")

    # Pie
    axes[1].pie(counts.values, labels=counts.index,
                colors=[LABEL_COLORS[l] for l in counts.index],
                autopct="%1.1f%%", startangle=140,
                wedgeprops=dict(edgecolor="white", linewidth=1.5))
    axes[1].set_title("Proportion per Clause Type", fontsize=13)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return fig


def plot_word_frequency(df: pd.DataFrame, top_n: int = 20, save_path: str = None):
    """Top-N word frequency bar chart."""
    STOPWORDS = {
        "the", "a", "an", "of", "to", "in", "and", "or", "is", "are",
        "be", "shall", "this", "that", "by", "for", "with", "any", "all",
        "not", "as", "at", "on", "it", "its", "may", "been", "have",
        "has", "will", "from", "such", "no", "than", "if", "each",
        "either", "both", "other", "written", "party", "parties",
        "agreement", "per", "upon", "which", "their", "under",
    }
    words = []
    for text in df["text"]:
        words.extend([w.lower().strip(".,();:'\"") for w in text.split()
                      if w.lower().strip(".,();:'\"") not in STOPWORDS and len(w) > 2])
    freq = Counter(words).most_common(top_n)
    words_list, counts_list = zip(*freq)

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, top_n))[::-1]
    bars = ax.barh(list(words_list)[::-1], list(counts_list)[::-1],
                   color=colors, edgecolor="white")
    ax.set_title(f"Top {top_n} Most Frequent Words", fontsize=14, fontweight="bold")
    ax.set_xlabel("Frequency", fontsize=11)
    for bar, val in zip(bars, list(counts_list)[::-1]):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return fig


def plot_wordcloud(df: pd.DataFrame, save_path: str = None):
    """Word cloud of all contract text."""
    text = " ".join(df["text"].tolist())
    wc = WordCloud(width=900, height=400, background_color="white",
                   colormap="Blues", max_words=150,
                   collocations=False).generate(text)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Contract Corpus — Word Cloud", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return fig


def plot_length_histogram(df: pd.DataFrame, save_path: str = None):
    """Histogram of contract word lengths."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df["word_count"], bins=30, color="#2E86C1",
            edgecolor="white", linewidth=0.8)
    ax.axvline(df["word_count"].mean(), color="#E67E22",
               linestyle="--", linewidth=2, label=f"Mean: {df['word_count'].mean():.1f}")
    ax.set_title("Contract Length Distribution (Word Count)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Words", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend(fontsize=11)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return fig


def plot_length_by_clause(df: pd.DataFrame, save_path: str = None):
    """Box plot of word count by clause type."""
    fig, ax = plt.subplots(figsize=(11, 5))
    labels_ordered = sorted(df["label"].unique())
    data_by_label = [df[df["label"] == l]["word_count"].values for l in labels_ordered]
    bp = ax.boxplot(data_by_label, patch_artist=True, notch=False,
                    labels=labels_ordered, widths=0.5)
    for patch, color in zip(bp["boxes"], [LABEL_COLORS[l] for l in labels_ordered]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(2)
    ax.set_title("Word Count per Clause Type", fontsize=14, fontweight="bold")
    ax.set_xlabel("Clause Type", fontsize=11)
    ax.set_ylabel("Word Count", fontsize=11)
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return fig
