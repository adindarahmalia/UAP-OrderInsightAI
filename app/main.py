
import streamlit as st
from app.views.model_comparison import render_model_comparison
from app.views.delivery_prediction import render_delivery_prediction


# ============================================================
# 1. KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="OrderInsight AI",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. IDENTITAS APLIKASI
# ============================================================

APP_NAME = "OrderInsight AI"
APP_DESCRIPTION = "Intelligent E-Commerce Delivery Delay Prediction System"


# ============================================================
# 3. NAVIGASI
# ============================================================

st.sidebar.title("📦 OrderInsight AI")
st.sidebar.caption("Delivery Delay Prediction System")
st.sidebar.divider()

selected_page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Delivery Prediction",
        "Model Comparison",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Machine Learning Final Project")
st.sidebar.caption("Olist Brazilian E-Commerce Dataset")



# ============================================================
# 4. DASHBOARD
# ============================================================

if selected_page == "Dashboard":

    st.title("📊 OrderInsight AI Dashboard")

    st.markdown(
        """
        Selamat datang di **OrderInsight AI**.

        Sistem prediksi potensi keterlambatan pengiriman pesanan
        menggunakan Machine Learning pada dataset e-commerce Olist.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # A. RINGKASAN DATASET
    # --------------------------------------------------------

    st.subheader("📦 Dataset Overview")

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

    st.divider()

    # --------------------------------------------------------
    # B. DISTRIBUSI TARGET
    # --------------------------------------------------------

    st.subheader("📈 Delivery Status Distribution")

    col_chart, col_info = st.columns([1.5, 1])

    with col_chart:

        import pandas as pd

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

        st.markdown("#### Distribusi Kelas")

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

    st.divider()

    # --------------------------------------------------------
    # C. MODEL PERFORMANCE
    # --------------------------------------------------------

    st.subheader("🤖 Model Performance Overview")

    col_mlp, col_tabnet = st.columns(2)

    with col_mlp:

        st.markdown("### Multilayer Perceptron")
        st.caption("Model alternatif")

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

        st.markdown("### TabNet")

        st.success("MODEL UTAMA")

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

    st.divider()

    # --------------------------------------------------------
    # D. PROJECT INFORMATION
    # --------------------------------------------------------

    st.subheader("ℹ️ Project Information")

    col_project, col_model = st.columns(2)

    with col_project:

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

    st.divider()

    st.caption(
        "OrderInsight AI | Machine Learning Final Project"
    )


# ============================================================
# 5. DELIVERY PREDICTION
# ============================================================

elif selected_page == "Delivery Prediction":

    render_delivery_prediction()

# ============================================================
# 6. MODEL COMPARISON
# ============================================================

elif selected_page == "Model Comparison":

    render_model_comparison()


# ============================================================
# 7. ABOUT PROJECT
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
