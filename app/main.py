"""Streamlit entry point for the Bone Fracture Prediction web application."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components import (
    APP_NAME,
    APP_SUBTITLE,
    inject_custom_css,
    render_analysis_section,
    render_domain_shift_section,
    render_home_section,
    render_model_info_section,
    render_performance_dashboard,
)
from app.model_loader import (
    DEFAULT_CHECKPOINT_PATH,
    LoadedModelBundle,
    ModelLoadError,
    load_selected_model,
)

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_HOME = "🏠  Home"
NAV_ANALYSIS = "🩻  X-Ray Analysis"
NAV_DASHBOARD = "📊  Performance Dashboard"
NAV_DOMAIN_SHIFT = "🔬  Domain Shift Research"
NAV_MODEL_INFO = "🧠  Model Information"


@st.cache_resource(show_spinner="Loading DenseNet121 baseline checkpoint...")
def get_loaded_model() -> LoadedModelBundle:
    """Load and cache the selected DenseNet121 model checkpoint once per session."""
    return load_selected_model(DEFAULT_CHECKPOINT_PATH)


def main() -> None:
    """Render sidebar branding, navigation, and the active application page."""
    inject_custom_css()

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <div class="sidebar-brand-badge">Medical AI • FracAtlas</div>
                <div class="sidebar-brand-title">🦴 {APP_NAME}</div>
                <div class="sidebar-brand-sub">{APP_SUBTITLE}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigation",
            options=[
                NAV_HOME,
                NAV_ANALYSIS,
                NAV_DASHBOARD,
                NAV_DOMAIN_SHIFT,
                NAV_MODEL_INFO,
            ],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown('<div class="sidebar-section-label">Model Status</div>', unsafe_allow_html=True)
        try:
            bundle = get_loaded_model()
            model_load_error: str | None = None
            st.markdown(
                f"""
                <div class="sidebar-status-card">
                    <div class="status-pill-ready">● Model Ready</div>
                    <div class="status-row"><strong>Model:</strong> {bundle.model_name} ({bundle.tag})</div>
                    <div class="status-row"><strong>Device:</strong> <code>{bundle.device}</code></div>
                    <div class="status-row"><strong>Input:</strong> <code>{bundle.image_size} × {bundle.image_size}</code> RGB</div>
                    <div class="status-row"><strong>Threshold:</strong> <code>0.5</code></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except ModelLoadError as exc:
            bundle = None
            model_load_error = str(exc)
            st.error("Model failed to load")

        st.markdown(
            '<div class="sidebar-footer">'
            "Academic research prototype for bone fracture classification and Grad-CAM "
            "explainability. Not intended for clinical diagnosis."
            "</div>",
            unsafe_allow_html=True,
        )

    if page == NAV_HOME:
        render_home_section()
    elif page == NAV_ANALYSIS:
        if bundle is None:
            st.error(f"Cannot run X-ray analysis because the model failed to load: {model_load_error}")
        else:
            render_analysis_section(bundle)
    elif page == NAV_DASHBOARD:
        render_performance_dashboard()
    elif page == NAV_DOMAIN_SHIFT:
        render_domain_shift_section()
    elif page == NAV_MODEL_INFO:
        if bundle is None:
            st.error(f"Cannot display live checkpoint metadata: {model_load_error}")
        else:
            render_model_info_section(bundle)


if __name__ == "__main__":
    main()
