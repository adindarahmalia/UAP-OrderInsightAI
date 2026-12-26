
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pytorch_tabnet.tab_model import TabNetClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


# ============================================================
# 1. KONFIGURASI
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MLP_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "mlp"
TABNET_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "tabnet"

MLP_MODEL_DIR = PROJECT_ROOT / "models" / "mlp"
TABNET_MODEL_DIR = PROJECT_ROOT / "models" / "tabnet"

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

THRESHOLDS = np.round(
    np.arange(0.05, 0.951, 0.01),
    2,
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
# 3. MEMUAT DATA
# ============================================================

def load_data(data_dir):
    X_val = np.load(data_dir / "X_validation.npy")
    X_test = np.load(data_dir / "X_test.npy")

    y_val = np.load(data_dir / "y_validation.npy")
    y_test = np.load(data_dir / "y_test.npy")

    return (
        X_val.astype(np.float32),
        X_test.astype(np.float32),
        y_val.astype(np.int64).reshape(-1),
        y_test.astype(np.int64).reshape(-1),
    )


# ============================================================
# 4. MEMUAT MODEL MLP
# ============================================================

def load_mlp():
    X_val, X_test, y_val, y_test = load_data(MLP_DATA_DIR)

    model = MLPClassifier(
        input_dim=X_val.shape[1]
    ).to(DEVICE)

    checkpoint = torch.load(
        MLP_MODEL_DIR / "best_model.pth",
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint)
    model.eval()

    def predict_probability(X):
        with torch.no_grad():
            tensor = torch.tensor(
                X,
                dtype=torch.float32,
                device=DEVICE,
            )

            logits = model(tensor)
            probabilities = torch.sigmoid(logits)

        return probabilities.cpu().numpy().ravel()

    val_prob = predict_probability(X_val)
    test_prob = predict_probability(X_test)

    return y_val, val_prob, y_test, test_prob


# ============================================================
# 5. MEMUAT MODEL TABNET
# ============================================================

def load_tabnet():
    X_val, X_test, y_val, y_test = load_data(TABNET_DATA_DIR)

    device_name = (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = TabNetClassifier(
        device_name=device_name
    )

    model.load_model(
        str(TABNET_MODEL_DIR / "best_model.zip")
    )

    val_prob = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    return y_val, val_prob, y_test, test_prob


# ============================================================
# 6. MENCARI THRESHOLD TERBAIK
# ============================================================

def find_best_threshold(y_true, probabilities, model_name):
    results = []

    for threshold in THRESHOLDS:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "model": model_name,
            "threshold": float(threshold),
            "precision": precision_score(
                y_true,
                predictions,
                zero_division=0,
            ),
            "recall": recall_score(
                y_true,
                predictions,
                zero_division=0,
            ),
            "f1": f1_score(
                y_true,
                predictions,
                zero_division=0,
            ),
        })

    results_df = pd.DataFrame(results)

    # Urutan pemilihan:
    # 1. F1 tertinggi
    # 2. Precision tertinggi
    # 3. Threshold paling dekat dengan 0.50

    results_df["distance_from_05"] = (
        results_df["threshold"] - 0.50
    ).abs()

    results_df = results_df.sort_values(
        by=[
            "f1",
            "precision",
            "distance_from_05",
        ],
        ascending=[
            False,
            False,
            True,
        ],
    )

    best_result = results_df.iloc[0].to_dict()

    return results_df, best_result


# ============================================================
# 7. EVALUASI TEST SET
# ============================================================

def evaluate_test(y_true, probabilities, threshold):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "threshold": float(threshold),
    }


# ============================================================
# 8. EKSPERIMEN SETIAP MODEL
# ============================================================

def run_experiment(model_name, loader):
    print("\n" + "=" * 60)
    print(f"OPTIMASI THRESHOLD - {model_name}")
    print("=" * 60)

    y_val, val_prob, y_test, test_prob = loader()

    print(f"Validation samples: {len(y_val)}")
    print(f"Test samples      : {len(y_test)}")

    results_df, best_result = find_best_threshold(
        y_val,
        val_prob,
        model_name,
    )

    best_threshold = best_result["threshold"]

    test_metrics = evaluate_test(
        y_test,
        test_prob,
        best_threshold,
    )

    print("\nThreshold terbaik dari validation:")
    print(f"Threshold : {best_threshold:.2f}")
    print(f"Precision : {best_result['precision']:.4f}")
    print(f"Recall    : {best_result['recall']:.4f}")
    print(f"F1-score  : {best_result['f1']:.4f}")

    print("\nEvaluasi test dengan threshold terpilih:")
    print(f"Accuracy  : {test_metrics['accuracy']:.4f}")
    print(f"Precision : {test_metrics['precision']:.4f}")
    print(f"Recall    : {test_metrics['recall']:.4f}")
    print(f"F1-score  : {test_metrics['f1']:.4f}")
    print(f"ROC-AUC   : {test_metrics['roc_auc']:.4f}")

    return results_df, {
        "model": model_name,
        "best_validation_threshold": float(best_threshold),
        "best_validation_precision": float(best_result["precision"]),
        "best_validation_recall": float(best_result["recall"]),
        "best_validation_f1": float(best_result["f1"]),
        "test_metrics": test_metrics,
    }


# ============================================================
# 9. MAIN
# ============================================================

def main():
    print("=" * 60)
    print("ORDERINSIGHT AI - THRESHOLD OPTIMIZATION")
    print("=" * 60)

    print(f"Device: {DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # MLP
    mlp_df, mlp_result = run_experiment(
        "MLP",
        load_mlp,
    )

    # TabNet
    tabnet_df, tabnet_result = run_experiment(
        "TabNet",
        load_tabnet,
    )

    # Gabungkan seluruh hasil pencarian threshold
    all_results = pd.concat(
        [mlp_df, tabnet_df],
        ignore_index=True,
    )

    csv_path = METRICS_DIR / "threshold_search_results.csv"

    all_results.drop(
        columns=["distance_from_05"]
    ).to_csv(
        csv_path,
        index=False,
    )

    # Simpan hasil threshold terbaik dan evaluasi test
    final_results = {
        "experiment": "Threshold Optimization",
        "selection_data": "Validation set only",
        "threshold_range": [
            float(THRESHOLDS.min()),
            float(THRESHOLDS.max()),
        ],
        "threshold_step": 0.01,
        "tie_breaking": [
            "Highest validation F1",
            "Highest validation precision",
            "Closest threshold to 0.50",
        ],
        "results": [
            mlp_result,
            tabnet_result,
        ],
    }

    json_path = (
        METRICS_DIR / "threshold_tuned_test_metrics.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            final_results,
            file,
            indent=4,
        )

    print("\n" + "=" * 60)
    print("EKSPERIMEN SELESAI")
    print("=" * 60)

    print(f"- {csv_path}")
    print(f"- {json_path}")


if __name__ == "__main__":
    main()
