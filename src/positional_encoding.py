"""
Task 5 — Positional Encoding (implemented from scratch using NumPy)

Theory:
    Transformer models are permutation-invariant — without positional
    information, "Payment shall be made" and "made shall Payment be"
    produce identical embeddings.

    The sine/cosine positional encoding injects position information:
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    where pos = position index, i = dimension index, d_model = embedding size.

Task 6 — Clause Understanding Analysis:
    Demonstrates that reordering the same words changes their positional
    encodings, thus changing the full token representation fed to the model.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ══════════════════════════════════════════════════════════════════════════════
# Core PE computation (from scratch, no TF/Torch)
# ══════════════════════════════════════════════════════════════════════════════
def positional_encoding(max_len: int, d_model: int) -> np.ndarray:
    """
    Compute the full [max_len, d_model] positional encoding matrix.

    Parameters
    ----------
    max_len : int   — maximum sequence length
    d_model : int   — embedding / model dimension

    Returns
    -------
    pe : np.ndarray of shape (max_len, d_model)
    """
    pe = np.zeros((max_len, d_model), dtype=np.float32)
    positions = np.arange(max_len)[:, np.newaxis]          # [max_len, 1]
    dims      = np.arange(d_model)[np.newaxis, :]          # [1, d_model]

    # Division term  10000^(2i / d_model)
    div_term = np.power(10_000.0, (2 * (dims // 2)) / d_model)

    # Even indices  → sine
    pe[:, 0::2] = np.sin(positions / div_term[:, 0::2])
    # Odd  indices → cosine
    pe[:, 1::2] = np.cos(positions / div_term[:, 1::2])

    return pe


def get_token_encoding(token_idx: int, d_model: int) -> np.ndarray:
    """Return the positional encoding vector for a single position."""
    pe = positional_encoding(max_len=token_idx + 1, d_model=d_model)
    return pe[token_idx]


# ══════════════════════════════════════════════════════════════════════════════
# Task 5 — Visualisations
# ══════════════════════════════════════════════════════════════════════════════
def plot_pe_heatmap(max_len: int = 50, d_model: int = 64,
                   save_path: str = None):
    """
    Full positional encoding heatmap.
    Rows = positions 0..max_len-1, Columns = dimensions 0..d_model-1.
    """
    pe = positional_encoding(max_len, d_model)
    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(pe, cmap="RdYlBu_r", aspect="auto",
                   vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xlabel("Embedding Dimension", fontsize=12)
    ax.set_ylabel("Position", fontsize=12)
    ax.set_title(f"Positional Encoding Heatmap  (max_len={max_len}, d_model={d_model})",
                 fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Encoding Value", shrink=0.8)
    # Mark first few positions
    for pos in [0, 1, 2, 3, 4]:
        ax.axhline(pos, color="white", linewidth=0.5, alpha=0.5)
    ax.set_yticks(range(0, max_len, 5))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return fig


def plot_individual_positions(positions_to_plot=None,
                              d_model: int = 64, save_path: str = None):
    """
    Line plot showing encoding values across dimensions for
    selected individual positions (1, 2, 3, ...).
    """
    if positions_to_plot is None:
        positions_to_plot = [0, 1, 2, 3, 4, 9, 19, 49]
    pe = positional_encoding(max(positions_to_plot) + 1, d_model)

    fig, ax = plt.subplots(figsize=(13, 5))
    cmap = plt.cm.tab10
    for i, pos in enumerate(positions_to_plot):
        ax.plot(pe[pos], color=cmap(i / len(positions_to_plot)),
                label=f"Position {pos + 1}", linewidth=1.8)
    ax.set_title("Positional Encoding — Individual Positions",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Embedding Dimension", fontsize=11)
    ax.set_ylabel("Encoding Value", fontsize=11)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.legend(ncol=4, fontsize=9, loc="upper right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Task 6 — Clause Understanding: Same Words, Different Order
# ══════════════════════════════════════════════════════════════════════════════
CONTRACT_A = "Payment shall be made within 30 days"
CONTRACT_B = "Within 30 days payment shall be made"

VOCAB_DEMO = {
    "payment": 0, "shall": 1, "be": 2, "made": 3,
    "within": 4, "30": 5, "days": 6,
}


def tokenise_demo(text: str):
    return [w.lower().rstrip(".") for w in text.split()]


def get_clause_pe_matrix(text: str, d_model: int = 32):
    """Return PE matrix for the tokens in the given text."""
    tokens = tokenise_demo(text)
    pe     = positional_encoding(len(tokens), d_model)
    return tokens, pe


def plot_clause_comparison(d_model: int = 32, save_path: str = None):
    """
    Side-by-side heatmaps showing how the same words at different positions
    receive different positional encodings.
    """
    tokA, peA = get_clause_pe_matrix(CONTRACT_A, d_model)
    tokB, peB = get_clause_pe_matrix(CONTRACT_B, d_model)

    fig, axes = plt.subplots(1, 2, figsize=(16, 4), sharey=False)
    fig.suptitle(
        "Task 6 — Same Words, Different Positional Representations",
        fontsize=14, fontweight="bold", y=1.02
    )

    for ax, tokens, pe, title in [
        (axes[0], tokA, peA, f"Contract A:\n\"{CONTRACT_A}\""),
        (axes[1], tokB, peB, f"Contract B:\n\"{CONTRACT_B}\""),
    ]:
        sns.heatmap(pe, ax=ax, cmap="coolwarm", center=0,
                    xticklabels=False, yticklabels=tokens,
                    cbar=True, linewidths=0.3, linecolor="white",
                    vmin=-1, vmax=1)
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xlabel("Embedding Dimensions", fontsize=9)
        ax.set_ylabel("Token (Position)", fontsize=9)
        ax.tick_params(axis="y", rotation=0, labelsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return fig


def explain_clause_difference() -> str:
    """
    Returns a textual explanation for Task 6.
    """
    return """
TASK 6 — CLAUSE UNDERSTANDING ANALYSIS
========================================

Contract A: "Payment shall be made within 30 days."
Contract B: "Within 30 days payment shall be made."

OBSERVATION:
  Both sentences contain exactly the same 7 words.
  A bag-of-words or simple embedding model would produce IDENTICAL
  representations for both — losing semantic order information.

WHY POSITIONAL ENCODING HELPS:
  ┌──────────┬──────────┬────────────────────────────────────────┐
  │ Word     │ Pos in A │ Pos in B                               │
  ├──────────┼──────────┼────────────────────────────────────────┤
  │ payment  │    0     │ 3   ← different position → different PE│
  │ within   │    4     │ 0   ← different position → different PE│
  │ 30       │    5     │ 1   ← different position → different PE│
  │ days     │    6     │ 2   ← different position → different PE│
  └──────────┴──────────┴────────────────────────────────────────┘

RESULT:
  Even though the words are identical, their combined
  (embedding + positional encoding) vectors differ.
  The model can therefore learn that:
    • "Payment … 30 days" puts the subject first (direct statement)
    • "Within 30 days … payment" begins with a time-condition (subordinate)
  These carry subtly different legal implications.
"""
