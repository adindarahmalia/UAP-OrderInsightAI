
import streamlit as st
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import pandas as pd

from app.views.model_comparison import render_model_comparison
from app.views.delivery_prediction import render_delivery_prediction


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="OrderInsight AI",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. LOAD GLOBAL CSS
# ============================================================

CSS_PATH = Path(__file__).parent / "static" / "style.css"

with open(CSS_PATH, "r", encoding="utf-8") as css_file:
    custom_css = css_file.read()

st.markdown(
    f"<style>{custom_css}</style>",
    unsafe_allow_html=True
)


# ============================================================
# 3. APPLICATION IDENTITY
# ============================================================

APP_NAME = "OrderInsight AI"
APP_DESCRIPTION = (
    "Intelligent E-Commerce Delivery Delay Prediction System"
)


# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================


with st.sidebar:

    # BRAND IDENTITY
    st.markdown(
        """
        <div class="oi-sidebar-brand">
            <div class="oi-sidebar-logo">📦</div>
            <div class="oi-sidebar-title">OrderInsight AI</div>
            <div class="oi-sidebar-description">
                Delivery Intelligence System
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="oi-sidebar-divider"></div>',
        unsafe_allow_html=True
    )

    # NAVIGATION
    st.markdown(
        '<div class="oi-sidebar-label">MAIN MENU</div>',
        unsafe_allow_html=True
    )

    selected_page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Delivery Prediction",
            "Model Comparison",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.markdown(
        '<div class="oi-sidebar-divider"></div>',
        unsafe_allow_html=True
    )

    # PROJECT INFORMATION
    st.markdown(
        """
        <div class="oi-sidebar-project">
            <div class="oi-sidebar-project-icon">▤</div>
            <div class="oi-sidebar-project-title">
                Machine Learning Final Project
            </div>
            <div class="oi-sidebar-project-description">
                Olist Brazilian E-Commerce Dataset
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 5. DASHBOARD
# ============================================================

if selected_page == "Dashboard":

    # --------------------------------------------------------
    # A. HERO SECTION
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="oi-hero">
            <div class="oi-hero-label">
                MACHINE LEARNING ANALYTICS
            </div>
            <h1>OrderInsight AI</h1>
            <p>
                Intelligent E-Commerce Delivery Delay Prediction System
            </p>
            <div class="oi-hero-description">
                Analisis dan prediksi potensi keterlambatan pengiriman
                pesanan menggunakan Machine Learning pada dataset Olist.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    # --------------------------------------------------------
    # B. DATASET OVERVIEW
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="oi-section-heading">
            <div>
                <div class="oi-eyebrow">DATASET SUMMARY</div>
                <h2>Dataset Overview</h2>
                <p>Ringkasan data pesanan yang digunakan dalam penelitian.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Total Valid Orders",
            value="96,450"
        )

    with col2:
        st.metric(
            label="On-time Orders",
            value="88,627"
        )

    with col3:
        st.metric(
            label="Late Orders",
            value="7,823"
        )

    with col4:
        st.metric(
            label="Late Rate",
            value="8.11%"
        )

    st.caption(
        "Sumber: Olist Brazilian E-Commerce Public Dataset. "
        "Jumlah pesanan berdasarkan hasil preprocessing."
    )

    st.write("")

    # --------------------------------------------------------
    # C. DELIVERY STATUS DISTRIBUTION
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="oi-section-heading">
            <div>
                <div class="oi-eyebrow">TARGET ANALYSIS</div>
                <h2>Delivery Status Distribution</h2>
                <p>Distribusi kelas berdasarkan status pengiriman pesanan.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col_chart, col_info = st.columns([1.5, 1])

    with col_chart:

        distribution_data = pd.DataFrame(
            {
                "Status": ["On-time", "Late"],
                "Jumlah Pesanan": [88627, 7823]
            }
        )

        st.bar_chart(
            distribution_data.set_index("Status"),
            color="#2563EB"
        )

    with col_info:

        st.markdown(
            '<div class="oi-panel-title">Distribusi Kelas</div>',
            unsafe_allow_html=True
        )

        st.write("**On-time**")
        st.progress(0.9189)
        st.caption("91.89% dari seluruh pesanan")

        st.write("**Late**")
        st.progress(0.0811)
        st.caption("8.11% dari seluruh pesanan")

        st.warning(
            "Dataset memiliki ketidakseimbangan kelas. "
            "Karena itu, evaluasi model tidak hanya "
            "mengandalkan Accuracy."
        )

    st.write("")

    # --------------------------------------------------------
    # D. MODEL PERFORMANCE
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="oi-section-heading">
            <div>
                <div class="oi-eyebrow">MODEL EVALUATION</div>
                <h2>Model Performance Overview</h2>
                <p>Perbandingan performa kedua model pada data pengujian.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col_mlp, col_tabnet = st.columns(2)

    with col_mlp:

        st.markdown(
            """
            <div class="oi-model-heading">
                <h3>Multilayer Perceptron</h3>
                <span>MODEL ALTERNATIF</span>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.metric(
            label="F1-score",
            value="0.2797"
        )

        st.metric(
            label="Recall",
            value="0.3214"
        )

        st.metric(
            label="ROC-AUC",
            value="0.7358"
        )

    with col_tabnet:

        st.markdown(
            """
            <div class="oi-model-heading oi-model-primary">
                <h3>TabNet</h3>
                <span>MODEL UTAMA</span>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.metric(
            label="F1-score",
            value="0.2868"
        )

        st.metric(
            label="Recall",
            value="0.4501"
        )

        st.metric(
            label="ROC-AUC",
            value="0.7069"
        )

    st.write("")

    # --------------------------------------------------------
    # E. PROJECT INFORMATION
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="oi-section-heading">
            <div>
                <div class="oi-eyebrow">PROJECT DETAILS</div>
                <h2>Project Information</h2>
                <p>Informasi umum mengenai penelitian dan sistem.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col_project, col_model = st.columns(2)

    with col_project:

        with st.container(border=True):

            st.markdown("**PROJECT OVERVIEW**")

            st.markdown(
                """
                **Project:** OrderInsight AI

                **Dataset:** Olist Brazilian E-Commerce

                **Total Records:** 96,450 valid orders

                **Task:** Binary Classification

                **Target:** Delivery Delay Prediction
                """
            )

    with col_model:

        with st.container(border=True):

            st.markdown("**MODEL INFORMATION**")

            st.markdown(
                """
                **Main Model:** TabNet

                **Alternative Model:** MLP

                **Main Evaluation Metric:** F1-score

                **Prediction Classes:**
                - 0 — On-time
                - 1 — Late
                """
            )

    # --------------------------------------------------------
    # F. FOOTER
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="oi-footer">
            <strong>OrderInsight AI</strong>
            <span>Machine Learning Final Project</span>
            <span>Olist Brazilian E-Commerce Dataset</span>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 6. DELIVERY PREDICTION
# ============================================================

elif selected_page == "Delivery Prediction":

    render_delivery_prediction()


# ============================================================
# 7. MODEL COMPARISON
# ============================================================

elif selected_page == "Model Comparison":

    render_model_comparison()


# ============================================================
# 8. ABOUT PROJECT
# ============================================================

elif selected_page == "About Project":

    st.title("ℹ️ About OrderInsight AI")

    st.subheader(APP_NAME)

    st.write(APP_DESCRIPTION)

    st.markdown(
        """
        **OrderInsight AI** merupakan aplikasi berbasis Machine Learning
        untuk memprediksi potensi keterlambatan pengiriman pesanan
        pada e-commerce.

        **Dataset:** Olist Brazilian E-Commerce Public Dataset

        **Model yang digunakan:**
        - TabNet sebagai model utama.
        - Multilayer Perceptron (MLP) sebagai model alternatif.

        **Target prediksi:**
        - On-time: Pesanan diperkirakan tiba tepat waktu.
        - Late: Pesanan berpotensi mengalami keterlambatan.
        """
    )
