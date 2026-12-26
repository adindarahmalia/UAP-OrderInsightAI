
import json
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# 1. LOKASI FILE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


# ============================================================
# 2. MEMBACA FILE JSON
# ============================================================

def load_json(filename):
    file_path = METRICS_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# 3. HALAMAN MODEL COMPARISON
# ============================================================

def render_model_comparison():

    st.title("📈 Model Comparison")

    st.markdown(
        """
        Halaman ini menampilkan perbandingan performa
        **Multilayer Perceptron (MLP)** dan **TabNet**
        berdasarkan hasil evaluasi pada test set.
        """
    )

    st.info(
        "Threshold masing-masing model dipilih menggunakan "
        "validation set. Hasil yang ditampilkan merupakan "
        "evaluasi akhir pada test set."
    )

    try:
        tuned_data = load_json(
            "threshold_tuned_test_metrics.json"
        )

        confusion_data = load_json(
            "confusion_matrix_results.json"
        )

        curve_data = load_json(
            "curve_analysis_results.json"
        )

    except (FileNotFoundError, json.JSONDecodeError) as error:
        st.error(f"Gagal membaca hasil evaluasi: {error}")
        return

    # --------------------------------------------------------
    # A. PERSIAPAN DATA
    # --------------------------------------------------------

    model_results = {
        item["model"]: item
        for item in tuned_data["results"]
    }

    confusion_results = {
        item["model"]: item
        for item in confusion_data["results"]
    }

    mlp = model_results["MLP"]["test_metrics"]
    tabnet = model_results["TabNet"]["test_metrics"]

    mlp_cm = confusion_results["MLP"]
    tabnet_cm = confusion_results["TabNet"]

    mlp_curve = curve_data["MLP"]
    tabnet_curve = curve_data["TabNet"]

    # --------------------------------------------------------
    # B. RINGKASAN MODEL TERBAIK
    # --------------------------------------------------------

    st.divider()
    st.subheader("🏆 Model Performance Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "TabNet F1-score",
            f"{tabnet['f1']:.4f}"
        )
        st.caption("Model utama")

    with col2:
        st.metric(
            "MLP F1-score",
            f"{mlp['f1']:.4f}"
        )
        st.caption("Model alternatif")

    st.success(
        "TabNet dipilih sebagai model utama karena menghasilkan "
        "F1-score dan Recall lebih tinggi pada evaluasi test set "
        "setelah threshold tuning."
    )

    # --------------------------------------------------------
    # C. TABEL PERBANDINGAN METRIK
    # --------------------------------------------------------

    st.divider()
    st.subheader("📊 Evaluation Metrics Comparison")

    comparison_data = pd.DataFrame(
        {
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score",
                "ROC-AUC",
                "Average Precision"
            ],
            "MLP": [
                mlp["accuracy"],
                mlp["precision"],
                mlp["recall"],
                mlp["f1"],
                mlp["roc_auc"],
                mlp_curve["average_precision"]
            ],
            "TabNet": [
                tabnet["accuracy"],
                tabnet["precision"],
                tabnet["recall"],
                tabnet["f1"],
                tabnet["roc_auc"],
                tabnet_curve["average_precision"]
            ]
        }
    )

    st.dataframe(
        comparison_data.style.format(
            {
                "MLP": "{:.4f}",
                "TabNet": "{:.4f}"
            }
        ),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Semakin tinggi nilai metrik, semakin baik performa "
        "pada metrik tersebut."
    )

    # --------------------------------------------------------
    # D. THRESHOLD
    # --------------------------------------------------------

    st.subheader("⚙️ Classification Threshold")

    threshold_col1, threshold_col2 = st.columns(2)

    with threshold_col1:
        st.metric(
            "MLP Threshold",
            f"{mlp['threshold']:.2f}"
        )

    with threshold_col2:
        st.metric(
            "TabNet Threshold",
            f"{tabnet['threshold']:.2f}"
        )

    st.caption(
        "Threshold dipilih berdasarkan F1-score validation set, "
        "bukan berdasarkan test set."
    )

    # --------------------------------------------------------
    # E. CONFUSION MATRIX
    # --------------------------------------------------------

    st.divider()
    st.subheader("🔍 Confusion Matrix")

    st.markdown(
        """
        Confusion Matrix memperlihatkan jumlah prediksi
        yang benar dan salah untuk masing-masing kelas.
        """
    )

    cm_col1, cm_col2 = st.columns(2)

    mlp_cm_path = FIGURES_DIR / "mlp_confusion_matrix.png"
    tabnet_cm_path = FIGURES_DIR / "tabnet_confusion_matrix.png"

    with cm_col1:
        st.markdown("#### Multilayer Perceptron")

        if mlp_cm_path.exists():
            st.image(
                str(mlp_cm_path),
                use_container_width=True
            )
        else:
            st.warning("Gambar confusion matrix MLP tidak ditemukan.")

        st.write(f"True Negative: {mlp_cm['true_negative']:,}")
        st.write(f"False Positive: {mlp_cm['false_positive']:,}")
        st.write(f"False Negative: {mlp_cm['false_negative']:,}")
        st.write(f"True Positive: {mlp_cm['true_positive']:,}")

    with cm_col2:
        st.markdown("#### TabNet")

        if tabnet_cm_path.exists():
            st.image(
                str(tabnet_cm_path),
                use_container_width=True
            )
        else:
            st.warning("Gambar confusion matrix TabNet tidak ditemukan.")

        st.write(f"True Negative: {tabnet_cm['true_negative']:,}")
        st.write(f"False Positive: {tabnet_cm['false_positive']:,}")
        st.write(f"False Negative: {tabnet_cm['false_negative']:,}")
        st.write(f"True Positive: {tabnet_cm['true_positive']:,}")

    st.info(
        "TabNet berhasil mendeteksi 528 pesanan terlambat, "
        "sedangkan MLP mendeteksi 377 pesanan terlambat. "
        "Namun, TabNet juga menghasilkan lebih banyak "
        "False Positive."
    )

    # --------------------------------------------------------
    # F. ROC CURVE
    # --------------------------------------------------------

    st.divider()
    st.subheader("📈 ROC Curve")

    roc_path = FIGURES_DIR / "roc_curve_comparison.png"

    if roc_path.exists():
        st.image(
            str(roc_path),
            use_container_width=True
        )
    else:
        st.warning("ROC Curve tidak ditemukan.")

    st.write(
        f"MLP ROC-AUC: **{mlp_curve['roc_auc']:.4f}**"
    )

    st.write(
        f"TabNet ROC-AUC: **{tabnet_curve['roc_auc']:.4f}**"
    )

    st.caption(
        "ROC-AUC mengukur kemampuan model membedakan "
        "kelas On-time dan Late pada berbagai threshold."
    )

    # --------------------------------------------------------
    # G. PRECISION-RECALL CURVE
    # --------------------------------------------------------

    st.divider()
    st.subheader("📉 Precision-Recall Curve")

    pr_path = FIGURES_DIR / "precision_recall_curve.png"

    if pr_path.exists():
        st.image(
            str(pr_path),
            use_container_width=True
        )
    else:
        st.warning("Precision-Recall Curve tidak ditemukan.")

    st.write(
        f"MLP Average Precision: "
        f"**{mlp_curve['average_precision']:.4f}**"
    )

    st.write(
        f"TabNet Average Precision: "
        f"**{tabnet_curve['average_precision']:.4f}**"
    )

    st.caption(
        "Average Precision merangkum performa Precision-Recall "
        "dan berguna untuk mengevaluasi kelas yang jumlahnya tidak seimbang."
    )

    # --------------------------------------------------------
    # H. KESIMPULAN PERBANDINGAN
    # --------------------------------------------------------

    st.divider()
    st.subheader("📝 Model Analysis")

    st.markdown(
        f"""
        **1. TabNet**

        - F1-score lebih tinggi, yaitu {tabnet['f1']:.4f}.
        - Recall lebih tinggi, yaitu {tabnet['recall']:.4f}.
        - Mampu mendeteksi lebih banyak pesanan terlambat.
        - Memiliki False Positive lebih banyak dibandingkan MLP.

        **2. Multilayer Perceptron (MLP)**

        - Accuracy lebih tinggi, yaitu {mlp['accuracy']:.4f}.
        - Precision lebih tinggi, yaitu {mlp['precision']:.4f}.
        - ROC-AUC lebih tinggi, yaitu {mlp['roc_auc']:.4f}.
        - Menghasilkan lebih sedikit False Positive.

        **3. Kesimpulan**

        TabNet dipilih sebagai model utama karena fokus proyek
        adalah mendeteksi sebanyak mungkin pesanan yang berpotensi
        terlambat. MLP tetap disediakan sebagai model alternatif
        karena memiliki keunggulan pada beberapa metrik lainnya.
        """
    )

    st.caption(
        "OrderInsight AI | Model Evaluation and Comparison"
    )

# ============================================================
# 8. MENJALANKAN HALAMAN
# ============================================================

render_model_comparison()