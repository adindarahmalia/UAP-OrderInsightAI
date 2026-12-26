
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# ============================================================
# 1. KONFIGURASI
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MLP_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "mlp"
TABNET_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "tabnet"

MLP_MODEL_DIR = PROJECT_ROOT / "models" / "mlp"
TABNET_MODEL_DIR = PROJECT_ROOT / "models" / "tabnet"

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = {
    "MLP": 0.68,
    "TabNet": 0.62,
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. ARSITEKTUR MLP
# ============================================================

class MLPClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 3. MEMUAT DATA TEST
# ============================================================

def load_test_data(data_dir):
    X_test = np.load(data_dir / "X_test.npy")
    y_test = np.load(data_dir / "y_test.npy")

    return (
        X_test.astype(np.float32),
        y_test.astype(np.int64).reshape(-1),
    )


# ============================================================
# 4. PREDIKSI MLP
# ============================================================

def predict_mlp():
    X_test, y_test = load_test_data(MLP_DATA_DIR)

    model = MLPClassifier(
        input_dim=X_test.shape[1]
    ).to(DEVICE)

    checkpoint = torch.load(
        MLP_MODEL_DIR / "best_model.pth",
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint)
    model.eval()

    with torch.no_grad():
        X_tensor = torch.tensor(
            X_test,
            dtype=torch.float32,
            device=DEVICE,
        )

        logits = model(X_tensor)
        probabilities = torch.sigmoid(logits)

    probabilities = probabilities.cpu().numpy().ravel()

    predictions = (
        probabilities >= THRESHOLDS["MLP"]
    ).astype(int)

    return y_test, predictions


# ============================================================
# 5. PREDIKSI TABNET
# ============================================================

def predict_tabnet():
    X_test, y_test = load_test_data(TABNET_DATA_DIR)

    model = TabNetClassifier(
        device_name=(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    )

    model.load_model(
        str(TABNET_MODEL_DIR / "best_model.zip")
    )

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= THRESHOLDS["TabNet"]
    ).astype(int)

    return y_test, predictions


# ============================================================
# 6. ANALISIS CONFUSION MATRIX
# ============================================================

def analyze_model(model_name, y_true, y_pred):
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    result = {
        "model": model_name,
        "threshold": THRESHOLDS[model_name],
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }

    print("\n" + "=" * 60)
    print(f"CONFUSION MATRIX - {model_name}")
    print("=" * 60)

    print(f"Threshold      : {THRESHOLDS[model_name]:.2f}")
    print(f"True Negative  : {tn}")
    print(f"False Positive : {fp}")
    print(f"False Negative : {fn}")
    print(f"True Positive  : {tp}")

    print("\nInterpretasi:")
    print(f"- Pesanan tepat waktu terdeteksi tepat waktu: {tn}")
    print(f"- Pesanan tepat waktu salah diprediksi terlambat: {fp}")
    print(f"- Pesanan terlambat gagal terdeteksi: {fn}")
    print(f"- Pesanan terlambat berhasil terdeteksi: {tp}")

    return matrix, result


# ============================================================
# 7. VISUALISASI
# ============================================================

def save_confusion_matrix(model_name, matrix):
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["On-time", "Late"],
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    ax.set_title(
        f"Confusion Matrix - {model_name}\n"
        f"Threshold: {THRESHOLDS[model_name]:.2f}"
    )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR /
        f"{model_name.lower()}_confusion_matrix.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Visualisasi disimpan: {output_path}")


# ============================================================
# 8. MAIN
# ============================================================

def main():
    print("=" * 60)
    print("ORDERINSIGHT AI - CONFUSION MATRIX ANALYSIS")
    print("=" * 60)

    print(f"Device: {DEVICE}")

    # Prediksi MLP
    y_mlp, pred_mlp = predict_mlp()

    # Prediksi TabNet
    y_tabnet, pred_tabnet = predict_tabnet()

    # Pastikan label test kedua model sama
    assert np.array_equal(
        y_mlp,
        y_tabnet,
    ), "Label test MLP dan TabNet tidak sama!"

    # Analisis MLP
    mlp_matrix, mlp_result = analyze_model(
        "MLP",
        y_mlp,
        pred_mlp,
    )

    save_confusion_matrix(
        "MLP",
        mlp_matrix,
    )

    # Analisis TabNet
    tabnet_matrix, tabnet_result = analyze_model(
        "TabNet",
        y_tabnet,
        pred_tabnet,
    )

    save_confusion_matrix(
        "TabNet",
        tabnet_matrix,
    )

    # Simpan hasil angka
    results = {
        "evaluation_data": "Test set",
        "threshold_source": "Previously optimized on validation set",
        "results": [
            mlp_result,
            tabnet_result,
        ],
    }

    json_path = (
        METRICS_DIR /
        "confusion_matrix_results.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
        )

    # Simpan tabel CSV
    df = pd.DataFrame(
        [mlp_result, tabnet_result]
    )

    csv_path = (
        METRICS_DIR /
        "confusion_matrix_results.csv"
    )

    df.to_csv(
        csv_path,
        index=False,
    )

    print("\n" + "=" * 60)
    print("ANALISIS SELESAI")
    print("=" * 60)

    print(f"- {json_path}")
    print(f"- {csv_path}")
    print(f"- {FIGURES_DIR}")


if __name__ == "__main__":
    main()
