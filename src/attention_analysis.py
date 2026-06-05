"""
Task 7 — Attention Analysis
Extracts attention weights from the trained AttentionModel and
surfaces the most influential tokens for a given contract clause.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Optional

# Legal keywords to highlight
LEGAL_KEYWORDS = {
    "payment", "payments", "pay", "paid", "invoice",
    "termination", "terminate", "terminates", "terminated",
    "confidential", "confidentiality", "non-disclosure", "nda",
    "liability", "liable", "indemnify", "indemnification",
    "compete", "non-compete", "competitor", "solicitation",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ── Core Extraction ───────────────────────────────────────────────────────────
def extract_token_attention(model, input_ids: np.ndarray,
                            tokens: List[str]) -> np.ndarray:
    """
    Run one forward pass through the AttentionModel and extract
    mean attention weights per token.

    Returns
    -------
    token_scores : np.ndarray of shape (seq_len,)
        Averaged over heads and query positions.
    """
    ids_tensor = np.array([input_ids])            # [1, seq_len]
    raw = model.get_attention_weights(ids_tensor) # [1, num_heads, seq_len, seq_len]

    # Average over batch and heads → [seq_len, seq_len]
    attn_matrix = raw[0].mean(axis=0)

    # Average over query positions → score per key token
    token_scores = attn_matrix.mean(axis=0)      # [seq_len]

    # Trim to actual token length (exclude padding)
    n = min(len(tokens), len(token_scores))
    return token_scores[:n]


def top_attention_tokens(tokens: List[str], scores: np.ndarray,
                         top_k: int = 10) -> List[Tuple[str, float]]:
    """Return top_k (token, score) pairs sorted by descending attention."""
    pairs = list(zip(tokens, scores))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:top_k]


# ── Visualisations ────────────────────────────────────────────────────────────
def plot_attention_heatmap(attn_matrix: np.ndarray, tokens: List[str],
                           head: int = 0, save_path: str = None):
    """
    Heatmap of [seq_len × seq_len] attention weights for one head.
    """
    n = min(len(tokens), attn_matrix.shape[-1])
    mat = attn_matrix[head, :n, :n] if attn_matrix.ndim == 3 else attn_matrix[:n, :n]

    fig, ax = plt.subplots(figsize=(max(8, n // 2), max(6, n // 2)))
    sns.heatmap(mat, xticklabels=tokens[:n], yticklabels=tokens[:n],
                cmap="YlOrRd", ax=ax, linewidths=0.4, linecolor="white",
                annot=(n <= 15), fmt=".2f", annot_kws={"size": 8})
    ax.set_title(f"Self-Attention Weights — Head {head + 1}",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Key Token", fontsize=10)
    ax.set_ylabel("Query Token", fontsize=10)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return fig


def plot_token_importance(tokens: List[str], scores: np.ndarray,
                          save_path: str = None):
    """
    Horizontal bar chart of per-token attention scores.
    Legal keywords are highlighted in amber.
    """
    n = len(tokens)
    colors = ["#E67E22" if t.lower() in LEGAL_KEYWORDS else "#2E86C1"
              for t in tokens]

    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.4)))
    bars = ax.barh(range(n), scores[:n], color=colors, edgecolor="white")
    ax.set_yticks(range(n))
    ax.set_yticklabels(tokens, fontsize=9)
    ax.set_xlabel("Attention Score", fontsize=11)
    ax.set_title("Token Importance (Attention Weights)",
                 fontsize=13, fontweight="bold")

    # Legend
    import matplotlib.patches as mpatches
    legal = mpatches.Patch(color="#E67E22", label="Legal keyword")
    other = mpatches.Patch(color="#2E86C1", label="Other token")
    ax.legend(handles=[legal, other], fontsize=9, loc="lower right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return fig


def plot_highlighted_text(tokens: List[str], scores: np.ndarray,
                          save_path: str = None):
    """
    Renders contract text with each token coloured by attention intensity.
    """
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    norm = mcolors.Normalize(vmin=min(scores), vmax=max(scores))
    cmap = cm.YlOrRd

    n_tokens = len(tokens)
    n_cols = 8
    n_rows = (n_tokens + n_cols - 1) // n_cols

    fig, ax = plt.subplots(figsize=(14, max(2, n_rows * 1.2)))
    ax.axis("off")

    x_step = 1.0 / n_cols
    y_step = 1.0 / max(n_rows, 1)

    for i, (tok, sc) in enumerate(zip(tokens, scores)):
        row = i // n_cols
        col = i % n_cols
        x = col * x_step + 0.01
        y = 1.0 - (row + 1) * y_step + 0.02
        rgba = cmap(norm(sc))
        ax.text(x, y, tok, fontsize=12, fontweight="bold",
                color="white" if norm(sc) > 0.55 else "#1B2631",
                bbox=dict(facecolor=rgba, edgecolor="none",
                          boxstyle="round,pad=0.3", alpha=0.9),
                transform=ax.transAxes)

    ax.set_title("Token Attention Highlighting",
                 fontsize=13, fontweight="bold", pad=10)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, orientation="horizontal",
                 fraction=0.04, pad=0.01, label="Attention Score")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return fig


# ── Fallback: rule-based scores (when model not trained yet) ──────────────────
def rule_based_scores(tokens: List[str]) -> np.ndarray:
    """
    Assign importance scores using keyword matching —
    used in the dashboard before a model is trained.
    """
    base = np.ones(len(tokens)) * 0.1
    for i, tok in enumerate(tokens):
        if tok.lower() in LEGAL_KEYWORDS:
            base[i] = 0.7 + np.random.uniform(0, 0.3)
        elif tok.isdigit():
            base[i] = 0.5
        elif len(tok) > 6:
            base[i] += 0.2
    # Normalise
    base = base / base.sum()
    return base
