
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)


# ============================================================
# 1. KONFIGURASI
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MLP_MODEL_PATH = ROOT_DIR / "models/mlp/best_model.pth"
TABNET_MODEL_PATH = ROOT_DIR / "models/tabnet/best_model.zip"

MLP_TEST_DIR = ROOT_DIR / "data/processed/mlp"
TABNET_TEST_DIR = ROOT_DIR / "data/processed/tabnet"

FIGURES_DIR = ROOT_DIR / "results/figures"
METRICS_DIR = ROOT_DIR / "results/metrics"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. ARSITEKTUR MLP
# ============================================================

class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 3. MEMUAT PROBABILITAS MLP
# ============================================================

def load_mlp_probabilities():
    X_test = np.load(MLP_TEST_DIR / "X_test.npy")
    y_test = np.load(MLP_TEST_DIR / "y_test.npy")

    checkpoint = torch.load(
        MLP_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = MLP(input_dim=X_test.shape[1]).to(DEVICE)
    model.load_state_dict(checkpoint)
    model.eval()

    X_tensor = torch.tensor(
        X_test,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():
        logits = model(X_tensor)
        probabilities = torch.sigmoid(logits).cpu().numpy().ravel()

    return y_test, probabilities


# ============================================================
# 4. MEMUAT PROBABILITAS TABNET
# ============================================================

def load_tabnet_probabilities():
    X_test = np.load(TABNET_TEST_DIR / "X_test.npy")
    y_test = np.load(TABNET_TEST_DIR / "y_test.npy")

    model = TabNetClassifier(device_name=str(DEVICE))
    model.load_model(str(TABNET_MODEL_PATH))

    probabilities = model.predict_proba(X_test)[:, 1]

    return y_test, probabilities


# ============================================================
# 5. MENGHITUNG METRIK DAN MEMBUAT ROC CURVE
# ============================================================

def create_roc_curve(y_true, model_probabilities):
    plt.figure(figsize=(9, 7))

    results = {}

    for model_name, probabilities in model_probabilities.items():
        fpr, tpr, _ = roc_curve(y_true, probabilities)
        roc_auc = auc(fpr, tpr)

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{model_name} (AUC = {roc_auc:.4f})"
        )

        results[model_name] = {
            "roc_auc": float(roc_auc)
        }

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.5,
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - OrderInsight AI")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = FIGURES_DIR / "roc_curve_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"ROC Curve disimpan: {output_path}")

    return results


# ============================================================
# 6. MENGHITUNG METRIK DAN MEMBUAT PRECISION-RECALL CURVE
# ============================================================

def create_pr_curve(y_true, model_probabilities):
    plt.figure(figsize=(9, 7))

    results = {}

    for model_name, probabilities in model_probabilities.items():
        precision, recall, _ = precision_recall_curve(
            y_true,
            probabilities
        )

        average_precision = average_precision_score(
            y_true,
            probabilities
        )

        plt.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{model_name} (AP = {average_precision:.4f})"
        )

        results[model_name] = {
            "average_precision": float(average_precision)
        }

    baseline = float(np.mean(y_true))

    plt.axhline(
        y=baseline,
        linestyle="--",
        linewidth=1.5,
        label=f"Random Baseline = {baseline:.4f}"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve - OrderInsight AI")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = FIGURES_DIR / "precision_recall_curve.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Precision-Recall Curve disimpan: {output_path}")

    return results


# ============================================================
# 7. PROGRAM UTAMA
# ============================================================

def main():
    print("=" * 60)
    print("ORDERINSIGHT AI - ROC & PRECISION-RECALL CURVE")
    print("=" * 60)

    print(f"Device: {DEVICE}")

    print("\nMemuat probabilitas MLP...")
    y_mlp, mlp_probabilities = load_mlp_probabilities()

    print("Memuat probabilitas TabNet...")
    y_tabnet, tabnet_probabilities = load_tabnet_probabilities()

    assert np.array_equal(
        y_mlp,
        y_tabnet
    ), "Label test MLP dan TabNet tidak sama!"

    model_probabilities = {
        "MLP": mlp_probabilities,
        "TabNet": tabnet_probabilities
    }

    roc_results = create_roc_curve(
        y_mlp,
        model_probabilities
    )

    pr_results = create_pr_curve(
        y_mlp,
        model_probabilities
    )

    final_results = {}

    for model_name in model_probabilities:
        final_results[model_name] = {
            **roc_results[model_name],
            **pr_results[model_name]
        }

    output_json = METRICS_DIR / "curve_analysis_results.json"

    with open(output_json, "w", encoding="utf-8") as file:
        json.dump(
            final_results,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("HASIL ANALISIS CURVE")
    print("=" * 60)

    for model_name, metrics in final_results.items():
        print(f"\n{model_name}")
        print(f"ROC-AUC          : {metrics['roc_auc']:.4f}")
        print(
            f"Average Precision: "
            f"{metrics['average_precision']:.4f}"
        )

    print("\nAnalisis selesai.")
    print(f"Hasil JSON: {output_json}")
    print(f"Grafik: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
