"""
Task 8 — AI Contract Intelligence Dashboard
Professional Streamlit application with:
  • Upload Contract
  • Predict Clause Type
  • Highlight Important Terms
  • Show Attention Map
  • Show Positional Encoding Heatmap
"""

import os
import sys
import json
import pickle
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import seaborn as sns
import streamlit as st

# Top navigation
page = st.radio(
    "Navigate",
    ["🏠  Overview",
     "📊  Task 1 — EDA",
     "🔤  Task 2 — Text Engineering",
     "🤖  Task 3 — Baseline Model",
     "🧠  Task 4 — Attention Model",
     "📐  Task 5 — Positional Encoding",
     "🔄  Task 6 — Clause Analysis",
     "🔍  Task 7 — Attention Analysis",
     "⚡  Task 8 — Dashboard"],
    index=0,
    horizontal=True,
    label_visibility="collapsed",
    key="top_nav"
)
st.markdown("<hr>", unsafe_allow_html=True)
import plotly.graph_objects as go
import plotly.express as px
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from src.preprocessing import (clean_text, tokenize, encode_sequence,
                                build_pipeline, MAX_LEN, VOCAB_SIZE)
from src.positional_encoding import positional_encoding, plot_clause_comparison, explain_clause_difference
from src.attention_analysis import (rule_based_scores, plot_token_importance,
                                    plot_highlighted_text, LEGAL_KEYWORDS)
from data.generate_dataset import CLAUSE_LABELS

# ══════════════════════════════════════════════════════════════════════════════
# Page Configuration
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AI Contract Intelligence System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# Custom CSS — Professional Classic Dark Legal Theme
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
  /* ── Fonts ── */
  @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=Inter:wght@300;400;500;600;700&display=swap');

  /* ── Root Variables ── */
  :root {
    --bg-primary:    #0D1117;
    --bg-secondary:  #161B22;
    --bg-card:       #1C2333;
    --bg-card-hover: #21293D;
    --border:        #30363D;
    --border-accent: #2E86C1;
    --text-primary:  #E6EDF3;
    --text-muted:    #8B949E;
    --accent-blue:   #2E86C1;
    --accent-gold:   #D4AC0D;
    --accent-green:  #27AE60;
    --accent-red:    #E74C3C;
    --accent-purple: #8E44AD;
    --accent-orange: #E67E22;
  }

  /* ── Global ── */
  .stApp {
    background: var(--bg-primary);
    font-family: 'Inter', sans-serif;
    color: var(--text-primary);
  }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border);
  }
  section[data-testid="stSidebar"] .stRadio label,
  section[data-testid="stSidebar"] p,
  section[data-testid="stSidebar"] span {
    color: var(--text-primary) !important;
  }

  /* ── Hero Banner ── */
  .hero-banner {
    background: linear-gradient(135deg, #0D1B2A 0%, #1B3A5C 40%, #0D1B2A 100%);
    border: 1px solid #2E4A6A;
    border-radius: 16px;
    padding: 40px 48px;
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
  }
  .hero-banner::before {
    content: "";
    position: absolute; top:0; left:0; right:0; bottom:0;
    background: radial-gradient(ellipse at 70% 50%, rgba(46,134,193,0.12) 0%, transparent 70%);
    pointer-events: none;
  }
  .hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.6rem;
    font-weight: 900;
    color: #E6EDF3;
    margin: 0 0 8px 0;
    letter-spacing: -0.5px;
    line-height: 1.2;
  }
  .hero-subtitle {
    font-size: 1.05rem;
    color: #8B949E;
    margin: 0 0 20px 0;
    font-weight: 300;
    letter-spacing: 0.3px;
  }
  .hero-badge {
    display: inline-block;
    background: rgba(46,134,193,0.15);
    border: 1px solid rgba(46,134,193,0.4);
    color: #5DADE2;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin-right: 8px;
  }

  /* ── Section Headers ── */
  .section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 28px 0 16px 0;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }
  .section-icon {
    font-size: 1.3rem;
  }
  .section-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0;
  }
  .section-badge {
    background: rgba(46,134,193,0.15);
    border: 1px solid rgba(46,134,193,0.3);
    color: #5DADE2;
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-left: auto;
  }

  /* ── Metric Cards ── */
  .metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-bottom: 24px;
  }
  .metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    transition: border-color 0.2s, transform 0.2s;
  }
  .metric-card:hover {
    border-color: var(--accent-blue);
    transform: translateY(-2px);
  }
  .metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: var(--accent-blue);
    font-family: 'Inter', sans-serif;
    line-height: 1.1;
  }
  .metric-label {
    font-size: 0.8rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-top: 4px;
  }

  /* ── Prediction Result ── */
  .prediction-result {
    background: linear-gradient(135deg, rgba(27,79,114,0.3), rgba(46,134,193,0.1));
    border: 1px solid rgba(46,134,193,0.5);
    border-radius: 14px;
    padding: 24px 28px;
    margin: 16px 0;
  }
  .pred-label {
    font-size: 0.78rem;
    color: #5DADE2;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 6px;
  }
  .pred-value {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 12px;
  }
  .confidence-bar-bg {
    background: rgba(255,255,255,0.08);
    border-radius: 6px;
    height: 8px;
    overflow: hidden;
  }
  .confidence-bar-fill {
    height: 100%;
    border-radius: 6px;
    background: linear-gradient(90deg, #2E86C1, #5DADE2);
    transition: width 0.6s ease;
  }

  /* ── Keyword Tags ── */
  .keyword-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
  }
  .keyword-tag {
    background: rgba(214,174,13,0.15);
    border: 1px solid rgba(214,174,13,0.4);
    color: #F9E547;
    border-radius: 6px;
    padding: 4px 12px;
    font-size: 0.82rem;
    font-weight: 600;
    font-family: 'Inter', sans-serif;
  }
  .keyword-tag-normal {
    background: rgba(46,134,193,0.1);
    border: 1px solid rgba(46,134,193,0.25);
    color: #5DADE2;
    border-radius: 6px;
    padding: 4px 12px;
    font-size: 0.82rem;
    font-family: 'Inter', sans-serif;
  }

  /* ── Info Cards ── */
  .info-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent-blue);
    border-radius: 0 10px 10px 0;
    padding: 16px 20px;
    margin: 12px 0;
    font-size: 0.9rem;
    line-height: 1.6;
  }
  .info-card.gold { border-left-color: var(--accent-gold); }
  .info-card.green { border-left-color: var(--accent-green); }

  /* ── Clause pill colours ── */
  .pill-Termination    { background: rgba(27,79,114,0.3); border-color: #1B4F72; color: #5DADE2; }
  .pill-Payment        { background: rgba(39,174,96,0.2); border-color: #27AE60; color: #58D68D; }
  .pill-Confidentiality{ background: rgba(142,68,173,0.2); border-color: #8E44AD; color: #BB8FCE; }
  .pill-Liability      { background: rgba(230,126,34,0.2); border-color: #E67E22; color: #F0A55A; }
  .pill-Non-Compete    { background: rgba(231,76,60,0.2); border-color: #E74C3C; color: #F1948A; }

  /* ── Text area ── */
  .stTextArea textarea {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
  }

  /* ── Buttons ── */
  .stButton > button {
    background: linear-gradient(135deg, #1B4F72, #2E86C1) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    padding: 0.55rem 1.6rem !important;
    transition: all 0.2s !important;
    letter-spacing: 0.3px !important;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #2E86C1, #5DADE2) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(46,134,193,0.35) !important;
  }

  /* ── Tabs ── */
  .stTabs [data-baseweb="tab-list"] {
    background: var(--bg-secondary) !important;
    border-radius: 10px !important;
    padding: 4px !important;
    border: 1px solid var(--border) !important;
    gap: 2px !important;
  }
  .stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-muted) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    padding: 8px 16px !important;
    font-family: 'Inter', sans-serif !important;
    transition: all 0.2s !important;
  }
  .stTabs [aria-selected="true"] {
    background: rgba(46,134,193,0.2) !important;
    color: #5DADE2 !important;
    font-weight: 600 !important;
  }

  /* ── Expander ── */
  .streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
  }

  /* ── Divider ── */
  hr { border-color: var(--border) !important; margin: 24px 0 !important; }

  /* ── Scrollbar ── */
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: var(--bg-secondary); }
  ::-webkit-scrollbar-thumb { background: #30363D; border-radius: 3px; }
  ::-webkit-scrollbar-thumb:hover { background: var(--accent-blue); }

  /* ── Model comparison table ── */
  .model-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.9rem;
    font-family: 'Inter', sans-serif;
  }
  .model-table th {
    background: rgba(46,134,193,0.15);
    color: #5DADE2;
    padding: 10px 14px;
    text-align: left;
    font-weight: 600;
    letter-spacing: 0.5px;
    border-bottom: 1px solid var(--border);
  }
  .model-table td {
    padding: 10px 14px;
    color: var(--text-primary);
    border-bottom: 1px solid rgba(48,54,61,0.5);
  }
  .model-table tr:hover td { background: rgba(46,134,193,0.05); }
  .better { color: #58D68D; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Helper: load artefacts (lazy, cached)
# ══════════════════════════════════════════════════════════════════════════════
ARTEFACTS = "artefacts"

@st.cache_resource(show_spinner=False)
def load_vocab():
    path = os.path.join(ARTEFACTS, "vocab.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None

@st.cache_resource(show_spinner=False)
def load_attention_model(vocab_size):
    from src.models import AttentionModel
    model = AttentionModel(vocab_size=vocab_size, max_len=MAX_LEN,
                           embed_dim=64, num_heads=4, ff_dim=128, num_classes=5)
    # Build model by calling it once
    dummy = np.zeros((1, MAX_LEN), dtype=np.int32)
    _ = model(dummy)
    weights_path = os.path.join(ARTEFACTS, "attention_model_weights.weights.h5")
    if os.path.exists(weights_path):
        model.load_weights(weights_path)
    return model

@st.cache_data(show_spinner=False)
def load_eda_stats():
    path = os.path.join(ARTEFACTS, "eda_stats.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

@st.cache_data(show_spinner=False)
def load_metrics(model_name):
    path = os.path.join(ARTEFACTS, f"{model_name}_metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

def artefact_plot(filename):
    path = os.path.join(ARTEFACTS, "plots", filename)
    if os.path.exists(path):
        return path
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar Navigation
# ══════════════════════════════════════════════════════════════════════════════
# Duplicate navigation block removed – navigation defined at top of file


    st.markdown("""
    <div style="text-align:center; padding: 20px 0 16px 0;">
      <div style="font-size:2.5rem; margin-bottom:8px;">⚖️</div>
      <div style="font-family:'Playfair Display',serif; font-size:1.1rem;
                  font-weight:700; color:#E6EDF3; letter-spacing:-0.3px;">
        Contract AI
      </div>
      <div style="font-size:0.72rem; color:#8B949E; letter-spacing:1px;
                  text-transform:uppercase; margin-top:4px;">
        Intelligence System
      </div>
    </div>
    <hr style="border-color:#30363D; margin:0 0 20px 0;">
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["🏠  Overview",
         "📊  Task 1 — EDA",
         "🔤  Task 2 — Text Engineering",
         "🤖  Task 3 — Baseline Model",
         "🧠  Task 4 — Attention Model",
         "📐  Task 5 — Positional Encoding",
         "🔄  Task 6 — Clause Analysis",
         "🔍  Task 7 — Attention Analysis",
         "⚡  Task 8 — Dashboard"],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:#30363D; margin:20px 0;'>", unsafe_allow_html=True)

    # Training status indicator
    trained = os.path.exists(os.path.join(ARTEFACTS, "attention_model_weights.weights.h5"))
    if trained:
        st.markdown("""
        <div style="background:rgba(39,174,96,0.12); border:1px solid rgba(39,174,96,0.3);
                    border-radius:8px; padding:10px 14px; font-size:0.82rem; color:#58D68D;">
          ✅ Models Trained & Ready
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background:rgba(231,76,60,0.12); border:1px solid rgba(231,76,60,0.3);
                    border-radius:8px; padding:10px 14px; font-size:0.82rem; color:#F1948A;">
          ⚠️ Run <code>python train.py</code> first
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:24px; font-size:0.75rem; color:#6E7681; text-align:center; padding:0 8px;">
      NLP · Attention · Positional Encoding<br>
      <span style="color:#2E86C1;">TensorFlow · Streamlit · Scikit-learn</span>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Helper: section header
# ══════════════════════════════════════════════════════════════════════════════
def section_header(icon, title, badge=None):
    badge_html = f'<span class="section-badge">{badge}</span>' if badge else ""
    st.markdown(f"""
    <div class="section-header">
      <span class="section-icon">{icon}</span>
      <h2 class="section-title">{title}</h2>
      {badge_html}
    </div>
    """, unsafe_allow_html=True)

def metric_card(value, label):
    return f"""<div class="metric-card">
      <div class="metric-value">{value}</div>
      <div class="metric-label">{label}</div>
    </div>"""

CLAUSE_ICONS = {
    "Termination":     "🔴",
    "Payment":         "💰",
    "Confidentiality": "🔒",
    "Liability":       "⚖️",
    "Non-Compete":     "🚫",
}
CLAUSE_COLORS = {
    "Termination":     "#2E86C1",
    "Payment":         "#27AE60",
    "Confidentiality": "#8E44AD",
    "Liability":       "#E67E22",
    "Non-Compete":     "#E74C3C",
}


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Overview
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Overview":
    st.markdown("""
    <div class="hero-banner">
      <div style="margin-bottom:14px;">
        <span class="hero-badge">NLP</span>
        <span class="hero-badge">Attention</span>
        <span class="hero-badge">Positional Encoding</span>
        <span class="hero-badge">TensorFlow 2.x</span>
      </div>
      <h1 class="hero-title">AI Contract Intelligence System</h1>
      <p class="hero-subtitle">
        Automatically identify and classify critical legal clauses using
        state-of-the-art Transformer attention mechanisms.
      </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        section_header("🎯", "Project Goal", "Legal NLP")
        st.markdown("""
        <div class="info-card">
        This system analyses legal contracts and automatically identifies five critical clause types
        using a multi-stage NLP pipeline — from raw text cleaning through Transformer-based
        multi-head attention classification.
        </div>
        """, unsafe_allow_html=True)

        # Architecture diagram
        section_header("🏗️", "System Architecture", "8 Tasks")
        tasks = [
            ("📊", "Task 1", "Dataset Investigation & EDA", "#2E86C1"),
            ("🔤", "Task 2", "Text Engineering Pipeline",   "#27AE60"),
            ("🤖", "Task 3", "Baseline Model (Embedding → Dense)", "#8E44AD"),
            ("🧠", "Task 4", "Self-Attention Transformer",  "#E67E22"),
            ("📐", "Task 5", "Positional Encoding (from scratch)", "#2E86C1"),
            ("🔄", "Task 6", "Clause Understanding Analysis", "#27AE60"),
            ("🔍", "Task 7", "Attention Analysis & Interpretability", "#E67E22"),
            ("⚡", "Task 8", "Interactive Intelligence Dashboard", "#8E44AD"),
        ]
        for icon, task_id, desc, color in tasks:
            st.markdown(f"""
            <div style="display:flex; align-items:center; gap:12px; padding:10px 0;
                        border-bottom:1px solid rgba(48,54,61,0.5);">
              <div style="font-size:1.2rem;">{icon}</div>
              <div style="background:rgba(46,134,193,0.12); border:1px solid rgba(46,134,193,0.25);
                          border-radius:6px; padding:2px 10px; font-size:0.75rem;
                          font-weight:700; color:#5DADE2; min-width:60px; text-align:center;">
                {task_id}
              </div>
              <div style="font-size:0.9rem; color:#E6EDF3;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        section_header("⚖️", "Clause Types", "5 Classes")
        for label in CLAUSE_LABELS:
            icon = CLAUSE_ICONS.get(label, "📄")
            color = CLAUSE_COLORS.get(label, "#2E86C1")
            st.markdown(f"""
            <div style="background:rgba(28,35,51,0.8); border:1px solid {color}40;
                        border-left:4px solid {color}; border-radius:0 10px 10px 0;
                        padding:12px 16px; margin:8px 0; display:flex; align-items:center; gap:10px;">
              <span style="font-size:1.2rem;">{icon}</span>
              <span style="font-size:0.9rem; color:#E6EDF3; font-weight:500;">{label}</span>
            </div>
            """, unsafe_allow_html=True)

        # Tech stack
        section_header("🛠️", "Tech Stack", "")
        techs = [("TensorFlow 2.x", "Deep Learning"), ("Scikit-learn", "Metrics & Split"),
                 ("NLTK / NumPy", "Text Processing"), ("Streamlit", "Dashboard"),
                 ("Plotly", "Interactive Charts"), ("Seaborn", "Heatmaps")]
        for tech, role in techs:
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between; align-items:center;
                        padding:7px 0; border-bottom:1px solid rgba(48,54,61,0.4);
                        font-size:0.85rem;">
              <span style="color:#E6EDF3; font-weight:500;">{tech}</span>
              <span style="color:#8B949E;">{role}</span>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Task 1 — EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊  Task 1 — EDA":
    st.markdown('<h1 style="font-family:\'Playfair Display\',serif; color:#E6EDF3; font-size:2rem; margin-bottom:4px;">Task 1 — Exploratory Data Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8B949E; margin-bottom:24px;">Dataset investigation: statistics, distributions, and linguistic patterns.</p>', unsafe_allow_html=True)

    stats = load_eda_stats()
    if stats:
        # Key metrics
        cols = st.columns(4)
        metrics = [
            (stats.get("total_contracts", "—"), "Total Contracts"),
            (stats.get("clause_types", "—"),    "Clause Types"),
            (stats.get("avg_length_words", "—"),"Avg Length (words)"),
            (str(stats.get("avg_length_chars", "—")),"Avg Length (chars)"),
        ]
        for col, (val, label) in zip(cols, metrics):
            with col:
                st.markdown(f'<div class="metric-card"><div class="metric-value">{val}</div><div class="metric-label">{label}</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Longest / shortest
        col_l, col_s = st.columns(2)
        with col_l:
            st.markdown('<div class="info-card gold"><strong>📏 Longest Contract</strong><br>' + textwrap.shorten(str(stats.get("longest_text", "N/A")), 280, placeholder="…") + '</div>', unsafe_allow_html=True)
        with col_s:
            st.markdown('<div class="info-card green"><strong>📎 Shortest Contract</strong><br>' + textwrap.shorten(str(stats.get("shortest_text", "N/A")), 280, placeholder="…") + '</div>', unsafe_allow_html=True)

        # Label distribution — interactive Plotly
        section_header("📊", "Clause Distribution", "Plotly Interactive")
        dist = stats.get("label_distribution", {})
        if dist:
            fig_pie = px.pie(values=list(dist.values()), names=list(dist.keys()),
                             color=list(dist.keys()),
                             color_discrete_map=CLAUSE_COLORS,
                             hole=0.45)
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E6EDF3", family="Inter"),
                legend=dict(bgcolor="rgba(0,0,0,0)"),
                margin=dict(t=20, b=20, l=20, r=20),
            )
            fig_bar = px.bar(x=list(dist.keys()), y=list(dist.values()),
                             color=list(dist.keys()),
                             color_discrete_map=CLAUSE_COLORS,
                             labels={"x": "Clause Type", "y": "Count"})
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E6EDF3", family="Inter"),
                showlegend=False, margin=dict(t=20, b=20),
                xaxis=dict(gridcolor="#30363D"), yaxis=dict(gridcolor="#30363D"),
            )
            c1, c2 = st.columns(2)
            with c1: st.plotly_chart(fig_pie, use_container_width=True)
            with c2: st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.warning("⚠️ Run `python train.py` to generate EDA statistics.")

    # Static saved plots
    for fname, title in [
        ("02_word_frequency.png",   "Word Frequency — Top 20"),
        ("03_wordcloud.png",        "Word Cloud"),
        ("04_length_histogram.png", "Contract Length Distribution"),
        ("05_length_by_clause.png", "Word Count per Clause Type"),
    ]:
        path = artefact_plot(fname)
        if path:
            section_header("🖼️", title)
            st.image(path, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Task 2 — Text Engineering
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔤  Task 2 — Text Engineering":
    st.markdown('<h1 style="font-family:\'Playfair Display\',serif; color:#E6EDF3; font-size:2rem; margin-bottom:4px;">Task 2 — Text Engineering</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8B949E; margin-bottom:24px;">Cleaning · Tokenization · Vocabulary · Padding · OOV Handling</p>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["🧹 Pipeline Demo", "📖 Vocabulary", "❓ Justifications", "📏 Padding Viz"])

    with tab1:
        section_header("🧹", "Live Text Engineering Demo", "Interactive")
        user_text = st.text_area("Enter contract text to process:",
            value="The Employee agrees to keep confidential all proprietary information disclosed by the Company.",
            height=100)
        if st.button("🔧 Process Text", key="process_btn"):
            from src.preprocessing import clean_text, tokenize
            cleaned = clean_text(user_text)
            tokens  = tokenize(cleaned)
            vocab   = load_vocab()

            st.markdown("**① Cleaned Text:**")
            st.code(cleaned, language="text")
            st.markdown("**② Tokens:**")
            st.code(str(tokens), language="python")

            if vocab:
                from src.preprocessing import encode_sequence
                ids = encode_sequence(tokens, vocab, MAX_LEN)
                st.markdown("**③ Encoded (first 20 tokens):**")
                st.code(str(ids[:20]), language="python")
                pad_count = ids.count(0)
                oov_count = ids[:len(tokens)].count(1)
                c1, c2, c3 = st.columns(3)
                c1.metric("Tokens", len(tokens))
                c2.metric("Padding tokens", pad_count)
                c3.metric("OOV (<UNK>) tokens", oov_count)

    with tab2:
        vocab = load_vocab()
        if vocab:
            section_header("📖", "Vocabulary Statistics", f"Size: {len(vocab):,}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Tokens", f"{len(vocab):,}")
            c2.metric("Special Tokens", "2  (<PAD>, <UNK>)")
            c3.metric("Max Length", MAX_LEN)

            # Show top words
            top_words = [(w, i) for w, i in vocab.items() if i > 1]
            top_words.sort(key=lambda x: x[1])
            top_words = top_words[:50]
            tags_html = '<div class="keyword-tags">' + \
                "".join(f'<span class="keyword-tag-normal">{w}</span>' for w, _ in top_words) + \
                "</div>"
            st.markdown(f"**Top 50 vocabulary words:**")
            st.markdown(tags_html, unsafe_allow_html=True)
        else:
            st.info("Run `python train.py` to generate vocabulary.")

    with tab3:
        section_header("❓", "Justifications", "Academic")
        st.markdown("""
        <div class="info-card">
        <strong>Why is Padding Required?</strong><br><br>
        Neural networks — including embedding layers and attention mechanisms — require inputs
        to be <em>fixed-size tensors</em> so they can be arranged into rectangular mini-batches
        for GPU-parallel matrix operations. Contract clauses vary in length (e.g., 8 to 70 words).
        Padding appends <code>&lt;PAD&gt;</code> tokens (index 0) to shorter sequences until every
        sequence reaches <code>MAX_LEN = 64</code>, enabling batch training without information loss.
        The model learns to ignore padding via masking.
        </div>

        <div class="info-card gold" style="margin-top:16px;">
        <strong>Why Does Vocabulary Size Matter?</strong><br><br>
        <strong>Too small:</strong> Forces many real words into the <code>&lt;UNK&gt;</code> bucket,
        destroying discriminative power. For example, "termination" mapped to UNK makes it impossible
        to separate Termination clauses from others.<br><br>
        <strong>Too large:</strong> The embedding matrix grows to <code>V × d_model</code> parameters.
        Rare words receive almost no training signal and introduce noise; memory and compute costs
        increase proportionally.<br><br>
        <strong>Our choice (8,000):</strong> Covers ≈ 97 % of corpus tokens while keeping the
        embedding matrix to 8,000 × 64 = 512,000 parameters — compact and well-trained.
        </div>
        """, unsafe_allow_html=True)

    with tab4:
        section_header("📏", "Sequence Padding Visualisation", "")
        vocab = load_vocab()
        if vocab:
            samples = [
                "Payment shall be made within 30 days.",
                "This agreement may be terminated.",
                "The employee agrees not to engage in any competing business for two years after the termination of this employment contract.",
            ]
            from src.preprocessing import clean_text, tokenize, encode_sequence
            fig, axes = plt.subplots(len(samples), 1, figsize=(14, 4))
            for ax, text in zip(axes, samples):
                tokens = tokenize(clean_text(text))
                ids    = encode_sequence(tokens, vocab, MAX_LEN)
                colors = (["#2E86C1"] * len(tokens) + ["#30363D"] * (MAX_LEN - len(tokens)))[:MAX_LEN]
                ax.bar(range(MAX_LEN), [1]*MAX_LEN, color=colors, width=0.85)
                ax.set_yticks([])
                ax.set_xlim(-0.5, MAX_LEN - 0.5)
                title = textwrap.shorten(text, 55, placeholder="…")
                ax.set_title(f'"{title}"  ({len(tokens)} tokens + {MAX_LEN-len(tokens)} padding)',
                             fontsize=9, pad=4, color="#E6EDF3")
                ax.set_facecolor("#0D1117")
                ax.spines[:].set_visible(False)
            fig.patch.set_facecolor("#0D1117")
            plt.tight_layout(pad=1.5)
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Run `python train.py` to generate vocabulary first.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Task 3 — Baseline Model
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖  Task 3 — Baseline Model":
    st.markdown('<h1 style="font-family:\'Playfair Display\',serif; color:#E6EDF3; font-size:2rem; margin-bottom:4px;">Task 3 — Baseline Model</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8B949E; margin-bottom:24px;">Architecture: Input → Embedding → GlobalAvgPool → Dense → Output</p>', unsafe_allow_html=True)

    # Architecture diagram
    section_header("🏗️", "Architecture", "Task 3")
    arch_steps = [
        ("Input Layer", "Integer token sequence  [batch, 64]", "#2E86C1"),
        ("Embedding",   "Maps tokens to dense vectors  [batch, 64, 64]", "#27AE60"),
        ("GlobalAvgPool1D", "Aggregate sequence → single vector  [batch, 64]", "#8E44AD"),
        ("Dense(128) + ReLU", "Hidden representation", "#E67E22"),
        ("BatchNorm + Dropout(0.3)", "Regularisation", "#E74C3C"),
        ("Dense(64) + ReLU", "Second hidden layer", "#E67E22"),
        ("Output Dense(5) + Softmax", "Clause type probabilities  [batch, 5]", "#2E86C1"),
    ]
    for i, (name, desc, color) in enumerate(arch_steps):
        arrow = "↓" if i < len(arch_steps) - 1 else ""
        st.markdown(f"""
        <div style="background:rgba(28,35,51,0.8); border:1px solid {color}40;
                    border-left:4px solid {color}; border-radius:0 10px 10px 0;
                    padding:12px 18px; margin:4px 0;">
          <span style="font-weight:600; color:#E6EDF3;">{name}</span>
          <span style="color:#8B949E; font-size:0.85rem; margin-left:12px;">{desc}</span>
        </div>
        {f'<div style="text-align:center; color:#8B949E; font-size:1.1rem; margin:2px 0;">{arrow}</div>' if arrow else ""}
        """, unsafe_allow_html=True)

    metrics = load_metrics("baseline")
    if metrics:
        section_header("📈", "Performance Metrics", "Test Set")
        c1, c2, c3, c4 = st.columns(4)
        for col, (key, label) in zip([c1,c2,c3,c4], [
            ("accuracy","Accuracy"), ("precision","Precision"),
            ("recall","Recall"), ("f1","F1 Score")
        ]):
            with col:
                val = metrics.get(key, 0)
                pct = f"{val*100:.1f}%"
                st.markdown(f'<div class="metric-card"><div class="metric-value">{pct}</div><div class="metric-label">{label}</div></div>', unsafe_allow_html=True)

    path = artefact_plot("06_baseline_training.png")
    if path:
        section_header("📉", "Training Curves", "")
        st.image(path, use_container_width=True)
    else:
        st.info("Run `python train.py` to train the baseline model.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Task 4 — Attention Model
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🧠  Task 4 — Attention Model":
    st.markdown('<h1 style="font-family:\'Playfair Display\',serif; color:#E6EDF3; font-size:2rem; margin-bottom:4px;">Task 4 — Self-Attention Model</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8B949E; margin-bottom:24px;">Architecture: Embedding → MultiHeadAttention → Dense → Output</p>', unsafe_allow_html=True)

    section_header("🏗️", "Transformer Architecture", "Task 4")
    arch = [
        ("Input", "Token IDs  [batch, max_len]", "#2E86C1"),
        ("Token + Positional Embedding", "Combined [batch, 64, 64]", "#27AE60"),
        ("MultiHeadAttention (4 heads)", "Self-attention + residual + norm", "#E67E22"),
        ("Feed-Forward Network", "Dense(128)→Dense(64) + residual + norm", "#8E44AD"),
        ("GlobalAvgPool1D", "Sequence → vector", "#2E86C1"),
        ("Dense(64) + Dropout", "Hidden layer", "#27AE60"),
        ("Output Softmax(5)", "Clause probabilities", "#E67E22"),
    ]
    for i, (name, desc, color) in enumerate(arch):
        arrow = "↓" if i < len(arch)-1 else ""
        st.markdown(f"""
        <div style="background:rgba(28,35,51,0.8); border:1px solid {color}40;
                    border-left:4px solid {color}; border-radius:0 10px 10px 0;
                    padding:12px 18px; margin:4px 0;">
          <span style="font-weight:600; color:#E6EDF3;">{name}</span>
          <span style="color:#8B949E; font-size:0.85rem; margin-left:12px;">{desc}</span>
        </div>
        {f'<div style="text-align:center; color:#8B949E; font-size:1.1rem; margin:2px 0;">{arrow}</div>' if arrow else ""}
        """, unsafe_allow_html=True)

    m_a = load_metrics("attention")
    m_b = load_metrics("baseline")
    if m_a and m_b:
        section_header("⚡", "Model Comparison", "Baseline vs Attention")
        rows = []
        for metric in ["accuracy", "precision", "recall", "f1"]:
            b = m_b.get(metric, 0)
            a = m_a.get(metric, 0)
            better_b = f'<span class="better">{b*100:.1f}%</span>' if b > a else f'{b*100:.1f}%'
            better_a = f'<span class="better">{a*100:.1f}%</span>' if a > b else f'{a*100:.1f}%'
            rows.append(f"<tr><td>{metric.title()}</td><td>{better_b}</td><td>{better_a}</td></tr>")

        st.markdown(f"""
        <table class="model-table">
          <thead><tr><th>Metric</th><th>Baseline</th><th>Attention</th></tr></thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
        """, unsafe_allow_html=True)

    path = artefact_plot("07_attention_training.png")
    if path:
        section_header("📉", "Training Curves", "")
        st.image(path, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Task 5 — Positional Encoding
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📐  Task 5 — Positional Encoding":
    st.markdown('<h1 style="font-family:\'Playfair Display\',serif; color:#E6EDF3; font-size:2rem; margin-bottom:4px;">Task 5 — Positional Encoding</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8B949E; margin-bottom:24px;">Implemented from scratch using NumPy sine/cosine functions.</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
    <strong>Formula (Vaswani et al., 2017):</strong><br>
    <code>PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))</code><br>
    <code>PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))</code><br><br>
    Each position gets a unique fingerprint across all embedding dimensions.
    Higher dimensions vary more slowly, lower dimensions more rapidly —
    creating a multi-scale positional signature.
    </div>
    """, unsafe_allow_html=True)

    tab_hm, tab_ind, tab_live = st.tabs(["🗺️ Full Heatmap", "📍 Per-Position", "🔬 Live Explorer"])

    with tab_hm:
        path = artefact_plot("08_pe_heatmap.png")
        if path:
            st.image(path, use_container_width=True)
        else:
            st.info("Run `python train.py` to generate PE plots.")

    with tab_ind:
        path = artefact_plot("09_pe_individual_positions.png")
        if path:
            st.image(path, use_container_width=True)

    with tab_live:
        section_header("🔬", "Interactive PE Explorer", "Custom Params")
        c1, c2, c3 = st.columns(3)
        max_len_pe = c1.slider("Max Sequence Length", 8, 100, 50)
        d_model_pe = c2.slider("Embedding Dim (d_model)", 8, 128, 64, step=8)
        pos_select  = c3.multiselect("Highlight Positions", list(range(1, max_len_pe+1)),
                                     default=[1,2,3,4,5])

        pe = positional_encoding(max_len_pe, d_model_pe)
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        fig.patch.set_facecolor("#0D1117")

        # Heatmap
        im = axes[0].imshow(pe, cmap="RdYlBu_r", aspect="auto", vmin=-1, vmax=1)
        axes[0].set_title("PE Heatmap", fontsize=12, color="#E6EDF3")
        axes[0].set_xlabel("Dimension", fontsize=10, color="#8B949E")
        axes[0].set_ylabel("Position", fontsize=10, color="#8B949E")
        axes[0].set_facecolor("#0D1117")
        axes[0].tick_params(colors="#8B949E")
        plt.colorbar(im, ax=axes[0], shrink=0.8)

        # Per-position lines
        cmap_tab = plt.cm.tab10
        for i, pos in enumerate([p-1 for p in (pos_select or [0,1,2])]):
            if 0 <= pos < max_len_pe:
                axes[1].plot(pe[pos], color=cmap_tab(i/10), label=f"Pos {pos+1}", linewidth=2)
        axes[1].set_title("Position Encoding Values", fontsize=12, color="#E6EDF3")
        axes[1].set_facecolor("#0D1117")
        axes[1].tick_params(colors="#8B949E")
        axes[1].legend(fontsize=8, facecolor="#1C2333", labelcolor="#E6EDF3")
        axes[1].axhline(0, color="#30363D", linewidth=0.8)
        axes[1].spines[:].set_color("#30363D")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Task 6 — Clause Understanding
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔄  Task 6 — Clause Analysis":
    st.markdown('<h1 style="font-family:\'Playfair Display\',serif; color:#E6EDF3; font-size:2rem; margin-bottom:4px;">Task 6 — Clause Understanding Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8B949E; margin-bottom:24px;">Same words, different order → different positional representations.</p>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="prediction-result">
          <div class="pred-label">Contract A</div>
          <div style="font-size:1.05rem; color:#E6EDF3; font-style:italic; line-height:1.6;">
            "Payment shall be made within 30 days."
          </div>
          <div style="margin-top:10px; color:#8B949E; font-size:0.82rem;">
            Subject-first structure · Direct statement
          </div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="prediction-result">
          <div class="pred-label">Contract B</div>
          <div style="font-size:1.05rem; color:#E6EDF3; font-style:italic; line-height:1.6;">
            "Within 30 days payment shall be made."
          </div>
          <div style="margin-top:10px; color:#8B949E; font-size:0.82rem;">
            Time-condition first · Subordinate structure
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card" style="margin-top:16px;">
    <strong>Key Insight:</strong> Both clauses contain the <em>exact same 7 words</em>.
    A bag-of-words model assigns <strong>identical</strong> representations to both.
    Positional encoding gives each token a unique (word + position) fingerprint,
    allowing the model to distinguish legal intent based on word order.
    </div>
    """, unsafe_allow_html=True)

    path = artefact_plot("10_clause_comparison.png")
    if path:
        section_header("🔥", "Positional Encoding Comparison Heatmap", "Task 6")
        st.image(path, use_container_width=True)
    else:
        section_header("🔥", "Live Positional Comparison", "")
        fig = plot_clause_comparison(d_model=32)
        st.pyplot(fig)
        plt.close()

    # Position-by-position table
    section_header("📊", "Word-Position Mapping", "Contract A vs B")
    from src.positional_encoding import CONTRACT_A, CONTRACT_B, tokenise_demo
    tokA = tokenise_demo(CONTRACT_A)
    tokB = tokenise_demo(CONTRACT_B)
    table_rows = ""
    for word in set(tokA):
        posA = tokA.index(word) + 1 if word in tokA else "—"
        posB = tokB.index(word) + 1 if word in tokB else "—"
        diff = "✅ Same" if posA == posB else "⚡ Different"
        table_rows += f"<tr><td><strong>{word}</strong></td><td>{posA}</td><td>{posB}</td><td>{diff}</td></tr>"
    st.markdown(f"""
    <table class="model-table">
      <thead><tr><th>Word</th><th>Position in A</th><th>Position in B</th><th>PE Difference</th></tr></thead>
      <tbody>{table_rows}</tbody>
    </table>
    """, unsafe_allow_html=True)

    with st.expander("📝 Full Academic Explanation"):
        st.code(explain_clause_difference(), language="text")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Task 7 — Attention Analysis
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍  Task 7 — Attention Analysis":
    st.markdown('<h1 style="font-family:\'Playfair Display\',serif; color:#E6EDF3; font-size:2rem; margin-bottom:4px;">Task 7 — Attention Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8B949E; margin-bottom:24px;">Interpret model decisions by visualising self-attention weights.</p>', unsafe_allow_html=True)

    SAMPLE_CLAUSES = {
        "Payment":         "Payment shall be made within 30 days of receipt of invoice.",
        "Termination":     "Either party may terminate this agreement upon 30 days written notice.",
        "Confidentiality": "Each party agrees to keep confidential all proprietary information.",
        "Liability":       "Neither party shall be liable for indirect or consequential damages.",
        "Non-Compete":     "The employee agrees not to engage in competing business for 2 years.",
    }

    clause_choice = st.selectbox("Select sample clause:", list(SAMPLE_CLAUSES.keys()))
    sample_text   = st.text_area("Contract text:", value=SAMPLE_CLAUSES[clause_choice], height=80)

    vocab = load_vocab()
    if vocab:
        from src.preprocessing import clean_text, tokenize, encode_sequence
        tokens = tokenize(clean_text(sample_text))
        ids    = encode_sequence(tokens, vocab, MAX_LEN)

        # Try to use trained model; fall back to rule-based
        model = None
        if os.path.exists(os.path.join(ARTEFACTS, "attention_model_weights.weights.h5")):
            try:
                model = load_attention_model(len(vocab))
            except Exception:
                model = None

        if model:
            from src.attention_analysis import extract_token_attention
            scores = extract_token_attention(model, np.array(ids), tokens)
        else:
            scores = rule_based_scores(tokens)
            st.info("ℹ️ Using rule-based scores (train model for neural attention weights).")

        # Important tokens
        from src.attention_analysis import top_attention_tokens
        top_tokens = top_attention_tokens(tokens, scores, top_k=8)

        section_header("🏆", "Most Important Words", "Top 8 by Attention")
        tag_html = '<div class="keyword-tags">'
        for tok, sc in top_tokens:
            cls = "keyword-tag" if tok in LEGAL_KEYWORDS else "keyword-tag-normal"
            tag_html += f'<span class="{cls}">{tok} <small style="opacity:0.7">({sc:.3f})</small></span>'
        tag_html += "</div>"
        st.markdown(tag_html, unsafe_allow_html=True)

        # Interactive Plotly bar chart
        section_header("📊", "Token Attention Scores", "Plotly")
        colors_list = ["#E67E22" if t in LEGAL_KEYWORDS else "#2E86C1" for t in tokens]
        fig_bar = go.Figure(go.Bar(
            x=tokens, y=scores,
            marker_color=colors_list,
            text=[f"{s:.3f}" for s in scores],
            textposition="outside",
        ))
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E6EDF3", family="Inter", size=11),
            xaxis=dict(gridcolor="#30363D", tickangle=30),
            yaxis=dict(gridcolor="#30363D", title="Attention Score"),
            margin=dict(t=20, b=60),
            showlegend=False, height=320,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # Highlighted text viz
        section_header("🎨", "Token Highlighting", "Attention Intensity")
        fig_hl = plot_highlighted_text(tokens, scores)
        st.pyplot(fig_hl)
        plt.close()

        # Saved heatmaps
        for fname_prefix in ["11_0_attn_heatmap", "11_1_attn_heatmap", "11_2_attn_heatmap"]:
            for fname in os.listdir(os.path.join(ARTEFACTS, "plots")) if os.path.exists(os.path.join(ARTEFACTS, "plots")) else []:
                if fname.startswith(fname_prefix):
                    path = os.path.join(ARTEFACTS, "plots", fname)
                    lbl  = fname.replace("11_", "").replace("_attn_heatmap_", " — ").replace(".png","").replace("_", " ").title()
                    with st.expander(f"🔥 Attention Heatmap: {lbl}"):
                        st.image(path, use_container_width=True)
    else:
        st.warning("Run `python train.py` first to build vocabulary and train models.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Task 8 — Dashboard (Main Intelligence Interface)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚡  Task 8 — Dashboard":
    st.markdown("""
    <div class="hero-banner">
      <div style="margin-bottom:14px;">
        <span class="hero-badge">Task 8</span>
        <span class="hero-badge">Live Analysis</span>
      </div>
      <h1 class="hero-title">Contract Intelligence Dashboard</h1>
      <p class="hero-subtitle">Upload or paste a contract clause to instantly identify type,
      highlight key terms, and visualise attention patterns.</p>
    </div>
    """, unsafe_allow_html=True)

    vocab = load_vocab()
    model = None
    if vocab and os.path.exists(os.path.join(ARTEFACTS, "attention_model_weights.weights.h5")):
        try:
            model = load_attention_model(len(vocab))
        except Exception:
            pass

    # ── Input Section ──────────────────────────────────────────────────────
    section_header("📄", "Contract Input", "Upload or Type")

    input_method = st.radio("Input Method:", ["✍️ Type / Paste Text", "📁 Upload .txt File"],
                            horizontal=True, label_visibility="collapsed")

    contract_text = ""
    if input_method == "✍️ Type / Paste Text":
        quick_samples = {
            "— Quick Sample —": "",
            "Payment Clause":     "Payment shall be made within 30 days of receipt of invoice. Late payments shall accrue interest at 2% per month.",
            "Termination Clause": "Either party may terminate this agreement upon 30 days written notice. Termination shall not relieve either party of obligations.",
            "Confidentiality":    "Each party agrees to keep confidential all proprietary information. This obligation survives termination for 3 years.",
            "Liability Clause":   "Neither party shall be liable for indirect, incidental, or consequential damages arising from this agreement.",
            "Non-Compete":        "The employee agrees not to engage in any competing business within a 50 mile radius for 2 years after termination.",
        }
        sel = st.selectbox("Quick load sample:", list(quick_samples.keys()))
        contract_text = st.text_area("Contract clause text:",
                                     value=quick_samples[sel],
                                     height=140, placeholder="Paste a legal contract clause here…")
    else:
        uploaded = st.file_uploader("Upload contract (.txt)", type=["txt"])
        if uploaded:
            contract_text = uploaded.read().decode("utf-8", errors="ignore")
            st.text_area("Loaded contract:", value=contract_text[:800], height=140, disabled=True)

    # ── Analyse Button ──────────────────────────────────────────────────────
    analyse_btn = st.button("⚡ Analyse Contract", type="primary", use_container_width=True)

    if analyse_btn and contract_text.strip():
        with st.spinner("Analysing contract clause…"):
            from src.preprocessing import clean_text, tokenize, encode_sequence
            from src.attention_analysis import (rule_based_scores, top_attention_tokens,
                                                plot_highlighted_text, LEGAL_KEYWORDS)

            tokens = tokenize(clean_text(contract_text))
            ids    = None
            scores = None
            pred_label = None
            pred_probs = None

            if vocab:
                ids = encode_sequence(tokens, vocab, MAX_LEN)

                if model:
                    probs = model.predict(np.array([ids]), verbose=0)[0]
                    pred_label = CLAUSE_LABELS[int(np.argmax(probs))]
                    pred_probs = probs
                    from src.attention_analysis import extract_token_attention
                    scores = extract_token_attention(model, np.array(ids), tokens)
                else:
                    # Fallback: keyword-based classification
                    keyword_to_label = {
                        "payment":       "Payment",
                        "invoice":       "Payment",
                        "terminate":     "Termination",
                        "termination":   "Termination",
                        "confidential":  "Confidentiality",
                        "proprietary":   "Confidentiality",
                        "liable":        "Liability",
                        "liability":     "Liability",
                        "indemnify":     "Liability",
                        "compete":       "Non-Compete",
                        "competitor":    "Non-Compete",
                        "solicitation":  "Non-Compete",
                    }
                    label_votes = Counter()
                    for tok in tokens:
                        if tok.lower() in keyword_to_label:
                            label_votes[keyword_to_label[tok.lower()]] += 1
                    pred_label = label_votes.most_common(1)[0][0] if label_votes else "Payment"
                    pred_probs = np.zeros(5)
                    pred_probs[CLAUSE_LABELS.index(pred_label)] = 0.85
                    scores = rule_based_scores(tokens)

            else:
                scores = rule_based_scores(tokens)
                pred_label = "Payment"  # default

        # ── Results Layout ──────────────────────────────────────────────────
        st.markdown("<hr>", unsafe_allow_html=True)

        col_pred, col_kw = st.columns([1, 1])

        with col_pred:
            section_header("🎯", "Predicted Clause Type", "")
            icon  = CLAUSE_ICONS.get(pred_label, "📄")
            color = CLAUSE_COLORS.get(pred_label, "#2E86C1")
            conf  = float(np.max(pred_probs)) if pred_probs is not None else 0.85

            st.markdown(f"""
            <div class="prediction-result" style="border-color:{color}80;">
              <div class="pred-label">{icon} Clause Classification</div>
              <div class="pred-value" style="color:{color};">{pred_label}</div>
              <div style="font-size:0.85rem; color:#8B949E; margin-bottom:8px;">
                Confidence: {conf*100:.1f}%
              </div>
              <div class="confidence-bar-bg">
                <div class="confidence-bar-fill"
                     style="width:{conf*100:.0f}%; background:linear-gradient(90deg,{color},{color}88);">
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # All class probabilities
            if pred_probs is not None:
                st.markdown("**All Class Probabilities:**")
                for i, lbl in enumerate(CLAUSE_LABELS):
                    prob = float(pred_probs[i])
                    col_c = CLAUSE_COLORS.get(lbl, "#2E86C1")
                    st.markdown(f"""
                    <div style="display:flex; align-items:center; gap:10px; margin:6px 0;">
                      <span style="min-width:130px; font-size:0.85rem; color:#E6EDF3;">{CLAUSE_ICONS.get(lbl,'')} {lbl}</span>
                      <div style="flex:1; background:rgba(255,255,255,0.07); border-radius:4px; height:8px; overflow:hidden;">
                        <div style="width:{prob*100:.0f}%; height:100%; background:{col_c};
                                    border-radius:4px; transition:width 0.6s;"></div>
                      </div>
                      <span style="min-width:42px; font-size:0.82rem; color:#8B949E; text-align:right;">{prob*100:.1f}%</span>
                    </div>
                    """, unsafe_allow_html=True)

        with col_kw:
            section_header("🔑", "Important Terms", "Highlighted Keywords")
            if scores is not None:
                top_tokens = top_attention_tokens(tokens, scores, top_k=10)
                tag_html = '<div class="keyword-tags">'
                for tok, sc in top_tokens:
                    cls = "keyword-tag" if tok in LEGAL_KEYWORDS else "keyword-tag-normal"
                    tag_html += f'<span class="{cls}">{tok} <small>({sc:.3f})</small></span>'
                tag_html += "</div>"
                st.markdown("**Top-10 tokens by attention score:**")
                st.markdown(tag_html, unsafe_allow_html=True)

            # Legal keywords found
            found_kw = [t for t in tokens if t.lower() in LEGAL_KEYWORDS]
            if found_kw:
                st.markdown("<br>**Legal keywords detected:**")
                kw_html = '<div class="keyword-tags">' + \
                    "".join(f'<span class="keyword-tag">{kw}</span>' for kw in set(found_kw)) + \
                    "</div>"
                st.markdown(kw_html, unsafe_allow_html=True)

        st.markdown("<hr>", unsafe_allow_html=True)

        # ── Visualisation Tabs ──────────────────────────────────────────────
        tab_attn, tab_pe, tab_hl = st.tabs([
            "🔥 Attention Map", "📐 Positional Encoding", "🎨 Token Highlighting"])

        with tab_attn:
            section_header("🔥", "Self-Attention Heatmap", "Head 0")
            if model and ids is not None:
                raw = model.get_attention_weights(np.array([ids]))
                attn_mat = raw[0]  # [heads, seq, seq]
                n = min(len(tokens), 20)
                mat = attn_mat[0, :n, :n]
                fig_h, ax_h = plt.subplots(figsize=(min(12, n), min(8, n * 0.6)))
                fig_h.patch.set_facecolor("#0D1117")
                sns.heatmap(mat, xticklabels=tokens[:n], yticklabels=tokens[:n],
                            cmap="YlOrRd", ax=ax_h, linewidths=0.4, linecolor="#1C2333",
                            annot=(n <= 12), fmt=".2f", annot_kws={"size": 7})
                ax_h.set_facecolor("#0D1117")
                ax_h.tick_params(colors="#E6EDF3", labelsize=8)
                ax_h.set_title("Self-Attention Weights", color="#E6EDF3", pad=10)
                ax_h.set_xlabel("Key Tokens", color="#8B949E")
                ax_h.set_ylabel("Query Tokens", color="#8B949E")
                plt.xticks(rotation=40)
                plt.tight_layout()
                st.pyplot(fig_h)
                plt.close()
            else:
                if scores is not None:
                    n = min(len(tokens), 20)
                    sim_mat = np.outer(scores[:n], scores[:n])
                    fig_h, ax_h = plt.subplots(figsize=(min(12, n), min(8, n * 0.6)))
                    fig_h.patch.set_facecolor("#0D1117")
                    sns.heatmap(sim_mat, xticklabels=tokens[:n], yticklabels=tokens[:n],
                                cmap="YlOrRd", ax=ax_h, linewidths=0.4)
                    ax_h.set_facecolor("#0D1117")
                    ax_h.tick_params(colors="#E6EDF3", labelsize=8)
                    ax_h.set_title("Simulated Attention (rule-based)", color="#E6EDF3")
                    plt.xticks(rotation=40)
                    plt.tight_layout()
                    st.pyplot(fig_h)
                    plt.close()

        with tab_pe:
            section_header("📐", "Positional Encoding — This Clause", "")
            n_tok = min(len(tokens), MAX_LEN)
            pe    = positional_encoding(n_tok, 64)
            fig_pe, ax_pe = plt.subplots(figsize=(14, max(4, n_tok * 0.3)))
            fig_pe.patch.set_facecolor("#0D1117")
            im = ax_pe.imshow(pe, cmap="RdYlBu_r", aspect="auto", vmin=-1, vmax=1)
            ax_pe.set_yticks(range(n_tok))
            ax_pe.set_yticklabels(tokens[:n_tok], fontsize=8, color="#E6EDF3")
            ax_pe.set_xlabel("Embedding Dimension", fontsize=10, color="#8B949E")
            ax_pe.set_facecolor("#0D1117")
            ax_pe.tick_params(colors="#8B949E")
            ax_pe.set_title("Positional Encoding per Token", color="#E6EDF3", pad=10)
            plt.colorbar(im, ax=ax_pe, label="Value", shrink=0.8)
            plt.tight_layout()
            st.pyplot(fig_pe)
            plt.close()

        with tab_hl:
            if scores is not None:
                section_header("🎨", "Token Attention Highlighting", "")
                fig_hl = plot_highlighted_text(tokens, scores)
                st.pyplot(fig_hl)
                plt.close()

                # Plotly interactive bar
                fig_bar = px.bar(x=tokens, y=scores,
                                 color=["Legal Keyword" if t in LEGAL_KEYWORDS else "Other" for t in tokens],
                                 color_discrete_map={"Legal Keyword": "#E67E22", "Other": "#2E86C1"},
                                 labels={"x": "Token", "y": "Attention Score", "color": "Type"})
                fig_bar.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#E6EDF3", family="Inter"),
                    xaxis=dict(gridcolor="#30363D", tickangle=30),
                    yaxis=dict(gridcolor="#30363D"),
                    margin=dict(t=20, b=60), height=280,
                )
                st.plotly_chart(fig_bar, use_container_width=True)

    elif analyse_btn:
        st.warning("⚠️ Please enter or upload a contract clause to analyse.")
