"""Modern medical-AI UI components, CSV loaders, and Matplotlib visualizations."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app.gradcam import GradCAMResult
from app.model_loader import LoadedModelBundle
from app.predict import CLASSIFICATION_THRESHOLD, PredictionResult

APP_NAME = "Bone Fracture Prediction"
APP_SUBTITLE = "AI-Powered Bone Fracture Classification and Explainability"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "Results"

# Balanced Medical-AI Palette: Deep Blue, Royal Blue, Teal, Cyan, Purple accents
PALETTE = {
    "deep_blue": "#0A2540",
    "royal_blue": "#1D4ED8",
    "teal": "#0D9488",
    "cyan": "#0891B2",
    "purple": "#6D28D9",
    "slate": "#334155",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "plot_bg": "#F8FAFC",
}

MODEL_COLORS: dict[str, str] = {
    "DenseNet121": PALETTE["royal_blue"],
    "ResNet50": PALETTE["teal"],
    "EfficientNetB0": PALETTE["purple"],
}

CONDITION_LABELS: dict[str, str] = {
    "brightness": "Brightness",
    "contrast": "Contrast",
    "noise": "Gaussian Noise",
    "blur": "Blur",
    "resolution": "Resolution Reduction",
    "compression": "Compression",
    "combined": "Combined Shift",
}


def inject_custom_css() -> None:
    """Apply consistent modern healthcare SaaS design system across all pages."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F3F7FC;
            color: #0F172A;
            font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.8rem;
            max-width: 1220px;
        }

        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #EAF1FA 0%, #F4F8FD 100%);
            border-right: 1px solid #D6E2F0;
        }
        .sidebar-brand {
            background: linear-gradient(135deg, #0A2540 0%, #1D4ED8 60%, #0D9488 100%);
            color: #FFFFFF;
            padding: 1.05rem 1rem;
            border-radius: 14px;
            margin-bottom: 1rem;
            box-shadow: 0 6px 18px rgba(10, 37, 64, 0.16);
        }
        .sidebar-brand-badge {
            display: inline-block;
            font-size: 0.70rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            background: rgba(255, 255, 255, 0.16);
            color: #E0F2FE;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .sidebar-brand-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.25;
        }
        .sidebar-brand-sub {
            font-size: 0.78rem;
            color: #DBEAFE;
            margin-top: 0.25rem;
            line-height: 1.35;
        }
        .sidebar-section-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #475569;
            margin: 0.8rem 0 0.35rem 0.15rem;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.32rem;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label {
            background-color: #FFFFFF;
            border: 1px solid #DCE7F5;
            border-radius: 10px;
            padding: 0.52rem 0.75rem;
            margin: 0;
            transition: all 0.15s ease;
            box-shadow: 0 1px 3px rgba(10, 37, 64, 0.04);
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            border-color: #2563EB;
            background-color: #F8FBFF;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(90deg, #EFF6FF 0%, #ECFEFF 100%);
            border: 1.5px solid #1D4ED8;
            border-left: 5px solid #1D4ED8;
            box-shadow: 0 3px 10px rgba(29, 78, 216, 0.12);
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #0A2540;
            font-weight: 700;
        }
        .sidebar-status-card {
            background-color: #FFFFFF;
            border: 1px solid #DCE7F5;
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            box-shadow: 0 2px 8px rgba(10, 37, 64, 0.05);
        }
        .status-pill-ready {
            display: inline-block;
            background-color: #ECFDF5;
            color: #047857;
            border: 1px solid #A7F3D0;
            font-size: 0.75rem;
            font-weight: 700;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            margin-bottom: 0.5rem;
        }
        .status-row {
            font-size: 0.82rem;
            color: #334155;
            margin: 0.22rem 0;
        }
        .sidebar-footer {
            font-size: 0.76rem;
            color: #64748B;
            line-height: 1.45;
            margin-top: 1rem;
            padding-top: 0.75rem;
            border-top: 1px solid #D6E2F0;
        }

        /* Hero & Page Header Banners */
        .hero-banner {
            background: linear-gradient(135deg, #0A2540 0%, #1D4ED8 56%, #0D9488 100%);
            color: #FFFFFF;
            padding: 2rem 2.1rem;
            border-radius: 16px;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 28px rgba(10, 37, 64, 0.18);
        }
        .hero-eyebrow {
            display: inline-block;
            background: rgba(255, 255, 255, 0.15);
            border: 1px solid rgba(255, 255, 255, 0.24);
            color: #E0F2FE;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.75rem;
        }
        .hero-banner h1 {
            color: #FFFFFF;
            font-size: 2.05rem;
            font-weight: 800;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
            letter-spacing: -0.01em;
        }
        .hero-subtitle {
            color: #A5F3FC;
            font-size: 1.08rem;
            font-weight: 600;
            margin: 0 0 0.7rem 0;
        }
        .hero-desc {
            color: #E2E8F0;
            font-size: 0.96rem;
            line-height: 1.55;
            margin: 0;
            max-width: 860px;
        }
        .page-header-bar {
            background: #FFFFFF;
            border: 1px solid #DCE7F5;
            border-left: 6px solid #1D4ED8;
            border-radius: 14px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(10, 37, 64, 0.05);
        }
        .page-header-eyebrow {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #0891B2;
            margin-bottom: 0.2rem;
        }
        .page-header-title {
            font-size: 1.45rem;
            font-weight: 800;
            color: #0A2540;
            margin: 0 0 0.2rem 0;
        }
        .page-header-sub {
            font-size: 0.92rem;
            color: #475569;
            margin: 0;
        }

        /* Section Titles & Cards */
        .section-heading {
            font-size: 1.18rem;
            font-weight: 700;
            color: #0A2540;
            margin: 1.2rem 0 0.75rem 0;
        }
        .ui-card {
            background-color: #FFFFFF;
            border: 1px solid #DCE7F5;
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            height: 100%;
            box-shadow: 0 4px 14px rgba(10, 37, 64, 0.05);
            margin-bottom: 0.8rem;
        }
        .accent-blue { border-top: 4px solid #1D4ED8; }
        .accent-teal { border-top: 4px solid #0D9488; }
        .accent-cyan { border-top: 4px solid #0891B2; }
        .accent-purple { border-top: 4px solid #6D28D9; }
        .card-icon {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 38px;
            height: 38px;
            border-radius: 10px;
            font-size: 1.2rem;
            margin-bottom: 0.65rem;
            background-color: #EFF6FF;
        }
        .icon-teal { background-color: #F0FDFA; }
        .icon-cyan { background-color: #ECFEFF; }
        .icon-purple { background-color: #F5F3FF; }
        .ui-card h4 {
            margin: 0 0 0.45rem 0;
            color: #0A2540;
            font-size: 1.03rem;
            font-weight: 700;
            word-break: normal;
            overflow-wrap: normal;
        }
        .ui-card p {
            margin: 0;
            color: #334155;
            font-size: 0.90rem;
            line-height: 1.52;
        }
        .arch-badge {
            display: inline-block;
            font-size: 0.73rem;
            font-weight: 700;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            margin-bottom: 0.5rem;
        }
        .badge-blue { background-color: #DBEAFE; color: #1E40AF; }
        .badge-teal { background-color: #CCFBF1; color: #0F766E; }
        .badge-purple { background-color: #EDE9FE; color: #5B21B6; }

        .selected-model-callout {
            background: linear-gradient(90deg, #FFFFFF 0%, #F0F7FF 100%);
            border: 1px solid #BFDBFE;
            border-left: 6px solid #1D4ED8;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin-top: 0.6rem;
            box-shadow: 0 4px 14px rgba(29, 78, 216, 0.08);
        }
        .selected-model-callout h4 {
            color: #0A2540;
            margin: 0 0 0.4rem 0;
            font-size: 1.1rem;
            font-weight: 800;
        }
        .selected-model-callout p {
            color: #334155;
            margin: 0;
            font-size: 0.93rem;
            line-height: 1.55;
        }

        /* File Uploader & Buttons */
        [data-testid="stFileUploaderDropzone"] {
            background-color: #FFFFFF;
            border: 2px dashed #3B82F6;
            border-radius: 14px;
            padding: 1.35rem 1.2rem;
            box-shadow: 0 4px 14px rgba(29, 78, 216, 0.05);
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #0D9488;
            background-color: #F8FBFF;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #1D4ED8 0%, #0891B2 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            padding: 0.65rem 1.2rem;
            font-weight: 700;
            box-shadow: 0 4px 12px rgba(29, 78, 216, 0.24);
        }
        div.stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #1E40AF 0%, #0E7490 100%);
        }

        /* Result Banners & Metric Cards */
        .result-banner-fractured {
            background: linear-gradient(90deg, #FEF2F2 0%, #FFF5F5 100%);
            border: 1px solid #FCA5A5;
            border-left: 6px solid #DC2626;
            border-radius: 12px;
            padding: 1.05rem 1.25rem;
            margin-bottom: 1rem;
            color: #7F1D1D;
            font-size: 1.02rem;
        }
        .result-banner-nonfractured {
            background: linear-gradient(90deg, #ECFDF5 0%, #F0FDFA 100%);
            border: 1px solid #6EE7B7;
            border-left: 6px solid #059669;
            border-radius: 12px;
            padding: 1.05rem 1.25rem;
            margin-bottom: 1rem;
            color: #064E3B;
            font-size: 1.02rem;
        }
        .metric-tile {
            background-color: #FFFFFF;
            border: 1px solid #DCE7F5;
            border-top: 3px solid #1D4ED8;
            border-radius: 12px;
            padding: 0.85rem 0.9rem;
            text-align: left;
            margin-bottom: 0.7rem;
            box-shadow: 0 3px 10px rgba(10, 37, 64, 0.04);
        }
        .metric-tile.tile-teal { border-top-color: #0D9488; }
        .metric-tile.tile-cyan { border-top-color: #0891B2; }
        .metric-tile.tile-purple { border-top-color: #6D28D9; }
        .metric-tile.tile-red { border-top-color: #DC2626; }
        .metric-tile.tile-green { border-top-color: #059669; }
        .metric-label {
            font-size: 0.79rem;
            font-weight: 600;
            color: #475569;
            margin-bottom: 0.22rem;
        }
        .metric-value {
            font-size: clamp(1.0rem, 1.35vw, 1.28rem);
            font-weight: 800;
            color: #0A2540;
            line-height: 1.28;
            font-variant-numeric: tabular-nums;
        }
        .metric-sub {
            font-size: 0.74rem;
            color: #64748B;
            margin-top: 0.2rem;
            font-variant-numeric: tabular-nums;
        }

        /* Technical Spec Rows inside Cards */
        .spec-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.35rem 0.75rem;
            padding: 0.48rem 0;
            border-bottom: 1px solid #EEF2F7;
            font-size: 0.86rem;
        }
        .spec-row:last-child { border-bottom: none; }
        .spec-key { color: #475569; font-weight: 600; flex-shrink: 0; }
        .spec-val { color: #0A2540; font-weight: 700; text-align: right; word-break: normal; overflow-wrap: break-word; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a consistent branded page header bar."""
    st.markdown(
        f"""
        <div class="page-header-bar">
            <div class="page-header-eyebrow">{APP_NAME} • {eyebrow}</div>
            <div class="page-header-title">{title}</div>
            <p class="page-header-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_tile(
    label: str,
    value: str,
    subtext: str | None = None,
    accent: str = "",
) -> None:
    """Render a styled metric card with optional subtext and top accent color."""
    accent_cls = f" {accent}" if accent else ""
    sub_html = f'<div class="metric-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f'<div class="metric-tile{accent_cls}">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_csv_result(relative_path: str) -> pd.DataFrame:
    """Load a saved research CSV file from the Results directory."""
    csv_path = RESULTS_DIR / relative_path
    if not csv_path.is_file():
        raise FileNotFoundError(f"Saved research file not found: {csv_path}")
    return pd.read_csv(csv_path)


def _style_axis(ax: plt.Axes) -> None:
    """Apply uniform clean chart styling across all Matplotlib axes."""
    ax.set_facecolor(PALETTE["plot_bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=PALETTE["slate"])


def plot_prediction_probabilities(prediction: PredictionResult) -> plt.Figure:
    """Create a horizontal bar chart showing class probabilities and the 0.5 threshold."""
    labels = ["Non-fractured (0)", "Fractured (1)"]
    probs = [
        prediction.non_fracture_probability * 100.0,
        prediction.fracture_probability * 100.0,
    ]
    colors = [PALETTE["teal"], "#DC2626"]

    fig, ax = plt.subplots(figsize=(6.8, 2.55), dpi=140)
    fig.patch.set_facecolor("white")
    _style_axis(ax)

    bars = ax.barh(labels, probs, color=colors, height=0.50, edgecolor="none")
    ax.axvline(
        CLASSIFICATION_THRESHOLD * 100.0,
        color=PALETTE["deep_blue"],
        linestyle="--",
        linewidth=1.5,
        label="Threshold (50%)",
    )
    ax.set_xlim(0, 112)
    ax.set_xlabel("Model Softmax Probability (%)", fontsize=9, color=PALETTE["slate"])
    ax.set_title(
        "Class Probability Distribution",
        fontsize=10.5,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        pad=8,
    )
    ax.grid(axis="x", linestyle=":", color="#CBD5E1", alpha=0.8)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")

    for bar, val in zip(bars, probs):
        ax.text(
            min(val + 1.8, 97.5),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color=PALETTE["deep_blue"],
        )

    fig.tight_layout()
    return fig


def render_gradcam_heatmap_png(heatmap: np.ndarray) -> bytes:
    """Render the normalized [0, 1] Grad-CAM heatmap with colorbar to PNG bytes."""
    fig, ax = plt.subplots(figsize=(4.0, 3.8), dpi=150)
    fig.patch.set_facecolor("white")
    im = ax.imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0)
    ax.set_axis_off()
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Relative Attribution", fontsize=8.5, color=PALETTE["slate"])
    cbar.ax.tick_params(labelsize=7.5, colors=PALETTE["slate"])

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_model_comparison_charts(df: pd.DataFrame, title_prefix: str) -> plt.Figure:
    """Plot side-by-side Accuracy, Fracture Recall, and Fracture F1-score bar charts."""
    ordered = df.copy()
    models_order = ["DenseNet121", "ResNet50", "EfficientNetB0"]
    ordered["sort_key"] = ordered["model"].map(
        {name: idx for idx, name in enumerate(models_order)}
    )
    ordered = ordered.sort_values("sort_key").drop(columns=["sort_key"])

    metrics = [
        ("accuracy", "Accuracy (%)"),
        ("recall_fractured", "Fracture Recall (%)"),
        ("f1_fractured", "Fracture F1-Score (%)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9), dpi=140)
    fig.patch.set_facecolor("white")
    colors = [MODEL_COLORS.get(m, PALETTE["royal_blue"]) for m in ordered["model"]]

    for ax, (col, ylabel) in zip(axes, metrics):
        _style_axis(ax)
        values = ordered[col].astype(float) * 100.0
        bars = ax.bar(ordered["model"], values, color=colors, width=0.52)
        ax.set_ylim(0, 108)
        ax.set_ylabel(ylabel, fontsize=9, color=PALETTE["slate"])
        ax.set_title(
            f"{title_prefix}\n{ylabel.replace(' (%)', '')}",
            fontsize=10.5,
            fontweight="bold",
            color=PALETTE["deep_blue"],
            pad=8,
        )
        ax.grid(axis="y", linestyle=":", color="#CBD5E1", alpha=0.8)
        ax.tick_params(axis="x", labelsize=8.8)

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.8,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=PALETTE["deep_blue"],
            )

    fig.tight_layout()
    return fig


def plot_calibration_comparison(cal_df: pd.DataFrame) -> plt.Figure:
    """Plot ECE and Brier Score comparison across baseline models (lower is better)."""
    ordered = cal_df.copy()
    models_order = ["DenseNet121", "ResNet50", "EfficientNetB0"]
    ordered["sort_key"] = ordered["model"].map(
        {name: idx for idx, name in enumerate(models_order)}
    )
    ordered = ordered.sort_values("sort_key").drop(columns=["sort_key"])
    colors = [MODEL_COLORS.get(m, PALETTE["royal_blue"]) for m in ordered["model"]]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), dpi=140)
    fig.patch.set_facecolor("white")
    specs = [
        ("ECE", "Expected Calibration Error (ECE)"),
        ("Brier_score", "Brier Score"),
    ]

    for ax, (col, title) in zip(axes, specs):
        _style_axis(ax)
        vals = ordered[col].astype(float)
        bars = ax.bar(ordered["model"], vals, color=colors, width=0.48)
        ax.set_ylim(0, float(vals.max()) * 1.25)
        ax.set_title(
            f"{title} (lower is better)",
            fontsize=10,
            fontweight="bold",
            color=PALETTE["deep_blue"],
            pad=8,
        )
        ax.grid(axis="y", linestyle=":", color="#CBD5E1", alpha=0.8)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + float(vals.max()) * 0.03,
                f"{val:.6f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=PALETTE["deep_blue"],
            )

    fig.tight_layout()
    return fig


def plot_domain_shift_comparison(
    baseline_df: pd.DataFrame,
    robust_df: pd.DataFrame,
    selected_model: str,
    metric_col: str,
    metric_label: str,
) -> plt.Figure:
    """Plot Baseline vs Robustness-Trained performance across all 7 domain shifts."""
    conditions = list(CONDITION_LABELS.keys())
    labels = [CONDITION_LABELS[c] for c in conditions]

    b_sub = baseline_df[baseline_df["model"] == selected_model].set_index("condition")
    r_sub = robust_df[robust_df["model"] == selected_model].set_index("condition")

    b_vals = [float(b_sub.loc[c, metric_col]) * 100.0 for c in conditions]
    r_vals = [float(r_sub.loc[c, metric_col]) * 100.0 for c in conditions]

    x = np.arange(len(conditions))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.6, 4.25), dpi=140)
    fig.patch.set_facecolor("white")
    _style_axis(ax)

    b_bars = ax.bar(
        x - width / 2,
        b_vals,
        width,
        label="Baseline Training",
        color=PALETTE["royal_blue"],
    )
    r_bars = ax.bar(
        x + width / 2,
        r_vals,
        width,
        label="Robustness Training",
        color=PALETTE["teal"],
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=14, ha="right", fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel(f"{metric_label} (%)", fontsize=9.5, color=PALETTE["slate"])
    ax.set_title(
        f"{selected_model}: {metric_label} Under Offline Domain Shifts",
        fontsize=11,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        pad=10,
    )
    ax.grid(axis="y", linestyle=":", color="#CBD5E1", alpha=0.8)
    ax.legend(frameon=True, facecolor="white", fontsize=9, loc="upper right")

    for bars in (b_bars, r_bars):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.4,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color=PALETTE["deep_blue"],
            )

    fig.tight_layout()
    return fig


def format_metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    """Format offline evaluation CSV metrics into readable percentages and counts."""
    formatted = pd.DataFrame()
    formatted["Model"] = df["model"]
    if "condition" in df.columns:
        formatted["Condition"] = df["condition"].map(
            lambda c: CONDITION_LABELS.get(str(c), str(c))
        )
    formatted["Accuracy"] = (df["accuracy"].astype(float) * 100.0).map(lambda x: f"{x:.2f}%")
    formatted["Precision (Frac.)"] = (df["precision_fractured"].astype(float) * 100.0).map(
        lambda x: f"{x:.2f}%"
    )
    formatted["Recall (Frac.)"] = (df["recall_fractured"].astype(float) * 100.0).map(
        lambda x: f"{x:.2f}%"
    )
    formatted["F1-Score (Frac.)"] = (df["f1_fractured"].astype(float) * 100.0).map(
        lambda x: f"{x:.2f}%"
    )
    formatted["ROC-AUC"] = (df["roc_auc"].astype(float) * 100.0).map(lambda x: f"{x:.2f}%")
    formatted["FNR"] = (df["FNR"].astype(float) * 100.0).map(lambda x: f"{x:.2f}%")
    formatted["TP / FP / FN / TN"] = df.apply(
        lambda row: f"{int(row['TP'])} / {int(row['FP'])} / {int(row['FN'])} / {int(row['TN'])}",
        axis=1,
    )
    return formatted


def render_home_section() -> None:
    """Render redesigned Home Page with branding, objectives, architectures, and selected model."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-eyebrow">Medical AI Research • FracAtlas (4,083 X-Rays) • PyTorch</div>
            <h1>{APP_NAME}</h1>
            <div class="hero-subtitle">{APP_SUBTITLE}</div>
            <p class="hero-desc">
                An interactive medical imaging research dashboard built to classify bone X-ray scans
                into Non-fractured and Fractured categories, display calibrated softmax probabilities,
                visualize Grad-CAM spatial attributions, and inspect offline benchmark and domain-shift results.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Project Objectives</div>', unsafe_allow_html=True)
    obj_r1 = st.columns(2, gap="medium")
    with obj_r1[0]:
        st.markdown(
            """
            <div class="ui-card accent-blue">
                <div class="card-icon">🦴</div>
                <h4>Bone Fracture Classification</h4>
                <p>Classify skeletal X-rays into Non-fractured (Class 0) and Fractured (Class 1) using a 0.5 threshold.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with obj_r1[1]:
        st.markdown(
            """
            <div class="ui-card accent-teal">
                <div class="card-icon icon-teal">⚖️</div>
                <h4>Model Comparison</h4>
                <p>Compare ResNet50, DenseNet121, and EfficientNet-B0 across accuracy, fracture F1-score, recall, and calibration.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    obj_r2 = st.columns(2, gap="medium")
    with obj_r2[0]:
        st.markdown(
            """
            <div class="ui-card accent-cyan">
                <div class="card-icon icon-cyan">🛡️</div>
                <h4>Domain-Shift Robustness</h4>
                <p>Evaluate model stability across seven simulated acquisition and post-processing image shifts.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with obj_r2[1]:
        st.markdown(
            """
            <div class="ui-card accent-purple">
                <div class="card-icon icon-purple">🔥</div>
                <h4>Grad-CAM Explainability</h4>
                <p>Generate visual heatmaps from DenseNet121 layer features.norm5 to inspect influential image regions.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Evaluated Deep Learning Architectures</div>', unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3, gap="medium")
    with a1:
        st.markdown(
            """
            <div class="ui-card accent-blue">
                <span class="arch-badge badge-blue">Primary Selected Model</span>
                <h4>🧬 DenseNet121</h4>
                <p>
                    Connects each layer to every subsequent layer inside dense blocks, promoting
                    multi-scale feature reuse and strong gradient flow across radiographic textures.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="ui-card accent-teal">
                <span class="arch-badge badge-teal">Residual Baseline</span>
                <h4>🏗️ ResNet50</h4>
                <p>
                    Uses identity skip connections across 50 layers to learn deep visual representations
                    reliably, evaluated under both standard baseline and robustness-augmented training.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a3:
        st.markdown(
            """
            <div class="ui-card accent-purple">
                <span class="arch-badge badge-purple">Compact Baseline</span>
                <h4>⚡ EfficientNet-B0</h4>
                <p>
                    Applies compound scaling across depth, width, and resolution for parameter-efficient
                    classification, benchmarked on clean and domain-shifted test splits.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="selected-model-callout">
            <h4>⭐ DenseNet121 Baseline — Selected Model</h4>
            <p>
                Selected as the primary prototype model based on the experimental comparison on the held-out
                FracAtlas test set: DenseNet121 Baseline achieved the highest baseline test accuracy
                (<strong>90.21%</strong>), highest fracture F1-score (<strong>69.39%</strong>), highest
                fracture precision (<strong>77.27%</strong>), lowest baseline false negative rate
                (<strong>37.04%</strong>), and best baseline calibration (ECE <strong>0.087518</strong>,
                Brier score <strong>0.094230</strong>). Research limitation: 40 of 108 fractured test scans
                were missed, so this prototype is strictly for academic research and not clinical diagnosis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_analysis_section(bundle: LoadedModelBundle) -> None:
    """Render redesigned X-Ray Upload, Prediction Results, and Grad-CAM Explainability page."""
    render_page_header(
        eyebrow="Interactive Inference",
        title="X-Ray Analysis & Grad-CAM Explainability",
        subtitle=(
            "Upload a bone X-ray image (JPG, JPEG, PNG), run DenseNet121 classification at the "
            "0.5 threshold, and inspect Grad-CAM visual attribution."
        ),
    )

    from app.gradcam import DenseNetGradCAM
    from app.predict import InvalidImageError, load_rgb_image, predict_from_tensor, preprocess_image

    st.markdown(
        """
        <div class="ui-card accent-blue">
            <h4>1. Upload Bone X-Ray Image</h4>
            <p>
                Select a <strong>JPG</strong>, <strong>JPEG</strong>, or <strong>PNG</strong> radiographic image.
                The image is validated and converted to RGB upon upload; prediction and Grad-CAM run only
                when you click the <strong>Run Prediction &amp; Grad-CAM</strong> button.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload a bone X-ray image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
        help="Supported formats: JPG, JPEG, PNG.",
    )

    if uploaded_file is None:
        st.session_state.pop("last_analysis", None)
        st.session_state.pop("last_file_signature", None)
        st.info("Upload a JPG, JPEG, or PNG bone X-ray image above to preview it and run prediction.")
        return

    file_bytes = uploaded_file.getvalue()
    file_signature = f"{uploaded_file.name}:{len(file_bytes)}"
    if st.session_state.get("last_file_signature") != file_signature:
        st.session_state["last_file_signature"] = file_signature
        st.session_state.pop("last_analysis", None)

    try:
        validated_rgb = load_rgb_image(file_bytes)
    except InvalidImageError as exc:
        st.session_state.pop("last_analysis", None)
        st.error(
            f"Unable to load the uploaded file as a valid X-ray image: {exc}. "
            "Please upload an uncorrupted JPG, JPEG, or PNG file."
        )
        return

    orig_width, orig_height = validated_rgb.size
    preview_col, meta_col = st.columns([1.0, 1.1], gap="large")
    with preview_col:
        st.image(
            validated_rgb,
            caption=f"Selected X-Ray Preview: {uploaded_file.name} ({orig_width} × {orig_height} px)",
            width="stretch",
        )
    with meta_col:
        st.markdown(
            f"""
            <div class="ui-card accent-teal">
                <div class="status-pill-ready">● Image Validated (RGB)</div>
                <h4>Uploaded Scan Summary</h4>
                <div class="spec-row"><span class="spec-key">Filename</span><span class="spec-val">{uploaded_file.name}</span></div>
                <div class="spec-row"><span class="spec-key">Original Dimensions</span><span class="spec-val">{orig_width} × {orig_height} px</span></div>
                <div class="spec-row"><span class="spec-key">Preprocessed Input</span><span class="spec-val">{bundle.image_size} × {bundle.image_size} RGB</span></div>
                <div class="spec-row"><span class="spec-key">Decision Threshold</span><span class="spec-val">{CLASSIFICATION_THRESHOLD}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        predict_clicked = st.button(
            "Run Prediction & Grad-CAM",
            type="primary",
            use_container_width=True,
        )

    if predict_clicked:
        with st.spinner("Running DenseNet121 inference and computing Grad-CAM heatmap..."):
            try:
                rgb_image, input_tensor = preprocess_image(
                    image_source=validated_rgb,
                    image_size=bundle.image_size,
                    mean=bundle.mean,
                    std=bundle.std,
                )
                prediction = predict_from_tensor(
                    bundle=bundle,
                    input_tensor=input_tensor,
                    threshold=CLASSIFICATION_THRESHOLD,
                )
                explainer = DenseNetGradCAM(bundle)
                gradcam_result: GradCAMResult = explainer.generate(
                    input_tensor=input_tensor,
                    rgb_image=rgb_image,
                    target_class=prediction.predicted_class,
                    threshold=CLASSIFICATION_THRESHOLD,
                )
                if gradcam_result.prediction.predicted_class != prediction.predicted_class:
                    raise RuntimeError(
                        "Grad-CAM prediction class did not match displayed prediction."
                    )

                st.session_state["last_analysis"] = {
                    "rgb_image": rgb_image,
                    "prediction": prediction,
                    "gradcam": gradcam_result,
                }
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return

    analysis: dict[str, Any] | None = st.session_state.get("last_analysis")
    if analysis is None:
        return

    prediction = analysis["prediction"]
    gradcam_result = analysis["gradcam"]
    rgb_image = analysis["rgb_image"]

    st.markdown('<div class="section-heading">2. Prediction Results</div>', unsafe_allow_html=True)

    is_fractured = prediction.predicted_class == 1
    banner_class = "result-banner-fractured" if is_fractured else "result-banner-nonfractured"
    badge_icon = "⚠️" if is_fractured else "✅"
    st.markdown(
        f'<div class="{banner_class}">'
        f'{badge_icon} <strong>Predicted Classification:</strong> {prediction.prediction_label} '
        f'(Class {prediction.predicted_class}, threshold = {prediction.threshold:.1f})'
        f"</div>",
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        render_metric_tile(
            "Predicted Class",
            prediction.prediction_label,
            subtext=f"Class {prediction.predicted_class} at threshold {prediction.threshold:.1f}",
            accent="tile-red" if is_fractured else "tile-green",
        )
    with m2:
        render_metric_tile(
            "Fracture Probability (Class 1)",
            f"{prediction.fracture_probability * 100.0:.2f}%",
            subtext=f"Raw softmax: {prediction.fracture_probability:.6f}",
            accent="tile-red",
        )
    with m3:
        render_metric_tile(
            "Non-Fracture Probability (Class 0)",
            f"{prediction.non_fracture_probability * 100.0:.2f}%",
            subtext=f"Raw softmax: {prediction.non_fracture_probability:.6f}",
            accent="tile-teal",
        )

    prob_fig = plot_prediction_probabilities(prediction)
    st.pyplot(prob_fig, use_container_width=False)
    plt.close(prob_fig)

    st.caption(
        "Displayed probabilities are DenseNet121 softmax outputs evaluated against the 0.5 threshold. "
        "They reflect model output scores on the uploaded image and are not guaranteed diagnostic certainty."
    )

    st.markdown('<div class="section-heading">3. Grad-CAM Visual Explainability</div>', unsafe_allow_html=True)
    st.write(
        f"Grad-CAM highlights regions from DenseNet121 layer `{gradcam_result.target_layer}` that "
        f"contributed most to the predicted class **{gradcam_result.target_class} ({gradcam_result.target_label})**. "
        "Compare the original X-ray (left), standalone attribution intensity map (center), and blended "
        "overlay (right)."
    )

    heatmap_png = render_gradcam_heatmap_png(gradcam_result.heatmap)
    g1, g2, g3 = st.columns(3, gap="medium")
    with g1:
        st.image(
            rgb_image,
            caption="1. Original X-Ray (RGB)",
            width="stretch",
        )
    with g2:
        st.image(
            heatmap_png,
            caption=(
                f"2. Grad-CAM Heatmap ({gradcam_result.heatmap.shape[0]} × "
                f"{gradcam_result.heatmap.shape[1]}, normalized [0, 1])"
            ),
            width="stretch",
        )
    with g3:
        st.image(
            gradcam_result.overlay_image,
            caption=f"3. Grad-CAM Overlay (Target: {gradcam_result.target_label})",
            width="stretch",
        )

    st.info(
        "**Explainability Note:** Highlighted regions indicate image areas influencing the DenseNet121 "
        "model prediction. They are qualitative visual explanations and are **not** verified fracture "
        "boundaries or clinical annotations."
    )


def render_model_info_section(bundle: LoadedModelBundle) -> None:
    """Render redesigned Model Information page with structured technical cards."""
    render_page_header(
        eyebrow="Technical Specification",
        title="Model Information & Preprocessing Pipeline",
        subtitle="Exact architecture, dataset, preprocessing, threshold, and explainability configuration.",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            f"""
            <div class="ui-card accent-blue">
                <div class="card-icon">🧬</div>
                <h4>Selected Architecture &amp; Task</h4>
                <div class="spec-row"><span class="spec-key">Selected Model</span><span class="spec-val">{bundle.model_name} ({bundle.tag})</span></div>
                <div class="spec-row"><span class="spec-key">Framework</span><span class="spec-val">PyTorch</span></div>
                <div class="spec-row"><span class="spec-key">Number of Classes</span><span class="spec-val">2 (0 = Non-fractured, 1 = Fractured)</span></div>
                <div class="spec-row"><span class="spec-key">Classifier Head</span><span class="spec-val">Linear(1024 → 2)</span></div>
                <div class="spec-row"><span class="spec-key">Classification Threshold</span><span class="spec-val">{CLASSIFICATION_THRESHOLD}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="ui-card accent-cyan">
                <div class="card-icon icon-cyan">📐</div>
                <h4>Image Preprocessing Pipeline</h4>
                <div class="spec-row"><span class="spec-key">Input Size</span><span class="spec-val">{bundle.image_size} × {bundle.image_size} (RGB)</span></div>
                <div class="spec-row"><span class="spec-key">Color Conversion</span><span class="spec-val">EXIF transpose → RGB</span></div>
                <div class="spec-row"><span class="spec-key">Tensor Scaling</span><span class="spec-val">ToTensor() [0.0, 1.0]</span></div>
                <div class="spec-row"><span class="spec-key">Normalization Mean</span><span class="spec-val">{list(bundle.mean)}</span></div>
                <div class="spec-row"><span class="spec-key">Normalization Std</span><span class="spec-val">{list(bundle.std)}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="ui-card accent-teal">
                <div class="card-icon icon-teal">🗂️</div>
                <h4>Dataset &amp; Model Selection</h4>
                <div class="spec-row"><span class="spec-key">Dataset</span><span class="spec-val">FracAtlas</span></div>
                <div class="spec-row"><span class="spec-key">Total Records</span><span class="spec-val">4,083 classification images</span></div>
                <div class="spec-row"><span class="spec-key">Data Split</span><span class="spec-val">70% Train / 15% Val / 15% Test</span></div>
                <div class="spec-row"><span class="spec-key">Best Validation F1</span><span class="spec-val">{bundle.best_val_f1:.6f}</span></div>
                <div class="spec-row"><span class="spec-key">Selection Criterion</span><span class="spec-val">Highest baseline accuracy, F1, precision &amp; calibration</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        rel_ckpt = str(bundle.checkpoint_path.relative_to(PROJECT_ROOT))
        st.markdown(
            f"""
            <div class="ui-card accent-purple">
                <div class="card-icon icon-purple">🔥</div>
                <h4>Explainability &amp; Runtime</h4>
                <div class="spec-row"><span class="spec-key">Explainability Method</span><span class="spec-val">Grad-CAM</span></div>
                <div class="spec-row"><span class="spec-key">Grad-CAM Target Layer</span><span class="spec-val">features.norm5</span></div>
                <div class="spec-row"><span class="spec-key">Autograd Handling</span><span class="spec-val">Non-inplace ReLU head</span></div>
                <div class="spec-row"><span class="spec-key">Execution Device</span><span class="spec-val">{bundle.device}</span></div>
                <div class="spec-row"><span class="spec-key">Checkpoint Path</span><span class="spec-val">{rel_ckpt}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_performance_dashboard() -> None:
    """Render redesigned Research Performance Dashboard directly from saved CSV files."""
    render_page_header(
        eyebrow="Offline Evaluation Results",
        title="Research Performance Dashboard",
        subtitle=(
            "Held-out FracAtlas test-set metrics, architecture comparisons, robustness training "
            "results, and probability calibration loaded directly from saved CSV files."
        ),
    )

    try:
        baseline_df = load_csv_result("Metrics/baseline_test_comparison.csv")
        robust_df = load_csv_result("Metrics/robust_training_test_comparison.csv")
        cal_df = load_csv_result("Calibration/calibration_comparison.csv")
    except Exception as exc:
        st.error(f"Could not load saved research CSV files: {exc}")
        return

    dn_base = baseline_df[baseline_df["model"] == "DenseNet121"].iloc[0]
    dn_cal = cal_df[cal_df["model"] == "DenseNet121"].iloc[0]

    st.markdown(
        '<div class="section-heading">DenseNet121 Baseline — Offline Test-Set Metrics</div>',
        unsafe_allow_html=True,
    )
    row1 = st.columns(4, gap="medium")
    with row1[0]:
        acc = float(dn_base["accuracy"])
        render_metric_tile("Accuracy", f"{acc * 100.0:.2f}%", subtext=f"CSV: {acc:.6f}", accent="")
    with row1[1]:
        prec = float(dn_base["precision_fractured"])
        render_metric_tile("Fracture Precision", f"{prec * 100.0:.2f}%", subtext=f"CSV: {prec:.6f}", accent="tile-teal")
    with row1[2]:
        rec = float(dn_base["recall_fractured"])
        render_metric_tile("Fracture Recall", f"{rec * 100.0:.2f}%", subtext=f"CSV: {rec:.6f}", accent="tile-cyan")
    with row1[3]:
        f1 = float(dn_base["f1_fractured"])
        render_metric_tile("Fracture F1-Score", f"{f1 * 100.0:.2f}%", subtext=f"CSV: {f1:.6f}", accent="tile-purple")

    row2 = st.columns(4, gap="medium")
    with row2[0]:
        auc = float(dn_base["roc_auc"])
        render_metric_tile("ROC-AUC", f"{auc * 100.0:.2f}%", subtext=f"CSV: {auc:.6f}", accent="")
    with row2[1]:
        fnr = float(dn_base["FNR"])
        render_metric_tile("False Negative Rate", f"{fnr * 100.0:.2f}%", subtext=f"CSV: {fnr:.6f}", accent="tile-red")
    with row2[2]:
        ece = float(dn_cal["ECE"])
        render_metric_tile("ECE", f"{ece:.6f}", subtext="Expected Calibration Error", accent="tile-teal")
    with row2[3]:
        brier = float(dn_cal["Brier_score"])
        render_metric_tile("Brier Score", f"{brier:.6f}", subtext="Probability Calibration", accent="tile-purple")

    st.caption(
        f"Offline test-set confusion counts for DenseNet121 Baseline: "
        f"TP = {int(dn_base['TP'])}, FP = {int(dn_base['FP'])}, "
        f"FN = {int(dn_base['FN'])}, TN = {int(dn_base['TN'])} "
        "(missed 40 out of 108 fractured test scans)."
    )

    st.markdown(
        '<div class="section-heading">Baseline Architecture Comparison (baseline_test_comparison.csv)</div>',
        unsafe_allow_html=True,
    )
    base_fig = plot_model_comparison_charts(baseline_df, "Baseline Test Set")
    st.pyplot(base_fig, use_container_width=True)
    plt.close(base_fig)
    st.dataframe(format_metrics_table(baseline_df), use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="section-heading">Robustness-Trained Comparison (robust_training_test_comparison.csv)</div>',
        unsafe_allow_html=True,
    )
    robust_fig = plot_model_comparison_charts(robust_df, "Robustness-Trained Test Set")
    st.pyplot(robust_fig, use_container_width=True)
    plt.close(robust_fig)
    st.dataframe(format_metrics_table(robust_df), use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="section-heading">Baseline Calibration Comparison (calibration_comparison.csv)</div>',
        unsafe_allow_html=True,
    )
    cal_fig = plot_calibration_comparison(cal_df)
    st.pyplot(cal_fig, use_container_width=True)
    plt.close(cal_fig)

    cal_display = pd.DataFrame(
        {
            "Model": cal_df["model"],
            "ECE (lower is better)": cal_df["ECE"].map(lambda v: f"{float(v):.6f}"),
            "Brier Score (lower is better)": cal_df["Brier_score"].map(lambda v: f"{float(v):.6f}"),
        }
    )
    st.dataframe(cal_display, use_container_width=True, hide_index=True)


def render_domain_shift_section() -> None:
    """Render redesigned Domain Shift Research page across all 7 conditions."""
    render_page_header(
        eyebrow="Robustness Evaluation",
        title="Domain Shift Robustness Research",
        subtitle=(
            "Offline evaluation of ResNet50, DenseNet121, and EfficientNet-B0 under seven "
            "controlled radiographic image shifts."
        ),
    )

    st.markdown(
        """
        <div class="ui-card accent-cyan">
            <h4>Why Domain Shift Matters in Medical Imaging</h4>
            <p>
                X-ray images acquired across different scanners, exposure settings, or hospital storage
                pipelines exhibit brightness, contrast, noise, blur, resolution, and compression variations.
                The experiments below measure offline test-set robustness across these seven conditions
                (uploaded X-rays in the analysis tab are <strong>not</strong> automatically tested under all shifts).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Seven Evaluated Domain-Shift Conditions</div>', unsafe_allow_html=True)
    shift_cards = [
        ("☀️", "1. Brightness", "Simulates darker or brighter exposures across X-ray equipment.", "accent-blue"),
        ("🎛️", "2. Contrast", "Simulates variations in bone-to-soft-tissue contrast.", "accent-teal"),
        ("📡", "3. Gaussian Noise", "Simulates detector and low-dose electronic sensor grain.", "accent-cyan"),
        ("🌫️", "4. Blur", "Simulates optical softness or slight patient motion blur.", "accent-purple"),
        ("🖼️", "5. Resolution Reduction", "Simulates lower-resolution exports or downscaled scans.", "accent-blue"),
        ("🗜️", "6. Compression", "Simulates JPEG compression artifacts from archival/transfer.", "accent-teal"),
        ("🔀", "7. Combined Shift", "Applies multiple distortions together to measure compound drop.", "accent-purple"),
    ]
    r1 = st.columns(4, gap="medium")
    for col, (icon, title, desc, accent) in zip(r1, shift_cards[:4]):
        with col:
            st.markdown(
                f'<div class="ui-card {accent}"><div class="card-icon">{icon}</div>'
                f"<h4>{title}</h4><p>{desc}</p></div>",
                unsafe_allow_html=True,
            )
    r2 = st.columns(3, gap="medium")
    for col, (icon, title, desc, accent) in zip(r2, shift_cards[4:]):
        with col:
            st.markdown(
                f'<div class="ui-card {accent}"><div class="card-icon">{icon}</div>'
                f"<h4>{title}</h4><p>{desc}</p></div>",
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="section-heading">Baseline vs. Robustness-Trained Comparison</div>',
        unsafe_allow_html=True,
    )

    try:
        baseline_ds = load_csv_result("Domain_Shift/baseline_domain_shift_results.csv")
        robust_ds = load_csv_result("Domain_Shift/robust_training_domain_shift_results.csv")
    except Exception as exc:
        st.error(f"Could not load domain-shift result CSVs: {exc}")
        return

    ctrl1, ctrl2 = st.columns(2, gap="medium")
    with ctrl1:
        selected_model = st.selectbox(
            "Select Architecture",
            options=["DenseNet121", "ResNet50", "EfficientNetB0"],
            index=0,
        )
    with ctrl2:
        metric_options = {
            "Fracture F1-Score": "f1_fractured",
            "Accuracy": "accuracy",
            "Fracture Recall": "recall_fractured",
            "ROC-AUC": "roc_auc",
        }
        selected_metric_label = st.selectbox(
            "Select Metric to Visualize",
            options=list(metric_options.keys()),
            index=0,
        )

    ds_fig = plot_domain_shift_comparison(
        baseline_df=baseline_ds,
        robust_df=robust_ds,
        selected_model=selected_model,
        metric_col=metric_options[selected_metric_label],
        metric_label=selected_metric_label,
    )
    st.pyplot(ds_fig, use_container_width=True)
    plt.close(ds_fig)

    tab1, tab2 = st.tabs(
        ["Baseline Domain-Shift Results", "Robustness-Trained Domain-Shift Results"]
    )
    with tab1:
        st.dataframe(
            format_metrics_table(baseline_ds[baseline_ds["model"] == selected_model]),
            use_container_width=True,
            hide_index=True,
        )
    with tab2:
        st.dataframe(
            format_metrics_table(robust_ds[robust_ds["model"] == selected_model]),
            use_container_width=True,
            hide_index=True,
        )
