
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pytorch_tabnet.tab_model import TabNetClassifier
from pytorch_tabnet.metrics import Metric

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

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "tabnet"
MODEL_DIR = PROJECT_ROOT / "models" / "tabnet"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
MAX_EPOCHS = 50
PATIENCE = 10
BATCH_SIZE = 256
VIRTUAL_BATCH_SIZE = 128
LEARNING_RATE = 0.001
THRESHOLD = 0.5


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)


# ============================================================
# 3. CUSTOM METRIC: F1-SCORE
# ============================================================

class F1Score(Metric):
    def __init__(self):
        self._name = "f1"
        self._maximize = True

    def __call__(self, y_true, y_score):
        y_true = np.asarray(y_true).reshape(-1).astype(int)
        y_score = np.asarray(y_score)

        # TabNetClassifier menghasilkan probabilitas
        # untuk setiap kelas. Kolom kedua adalah kelas Late (1).
        if y_score.ndim == 2:
            probabilities = y_score[:, 1]
        else:
            probabilities = y_score.reshape(-1)

        predictions = (probabilities >= THRESHOLD).astype(int)

        return f1_score(
            y_true,
            predictions,
            zero_division=0,
        )


# ============================================================
# 4. MEMUAT DATA
# ============================================================

def load_data():
    X_train = np.load(DATA_DIR / "X_train.npy")
    X_val = np.load(DATA_DIR / "X_validation.npy")
    X_test = np.load(DATA_DIR / "X_test.npy")

    y_train = np.load(DATA_DIR / "y_train.npy")
    y_val = np.load(DATA_DIR / "y_validation.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")

    return (
        X_train.astype(np.float32),
        X_val.astype(np.float32),
        X_test.astype(np.float32),
        y_train.astype(np.int64).reshape(-1),
        y_val.astype(np.int64).reshape(-1),
        y_test.astype(np.int64).reshape(-1),
    )


# ============================================================
# 5. EVALUASI MODEL
# ============================================================

def evaluate_model(model, X, y):
    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, probabilities),
    }


# ============================================================
# 6. PROSES PELATIHAN
# ============================================================

def train():
    print("=" * 60)
    print("ORDERINSIGHT AI - TABNET TRAINING")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Memuat data
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = load_data()

    print("\nDataset:")
    print(f"Training   : {X_train.shape}")
    print(f"Validation : {X_val.shape}")
    print(f"Testing    : {X_test.shape}")

    # Konfigurasi kategori dari preprocessing
    preprocessor = __import__("joblib").load(
        MODEL_DIR / "preprocessor.joblib"
    )

    cat_idxs = preprocessor["cat_idxs"]
    cat_dims = preprocessor["cat_dims"]

    print(f"\nCategorical indexes: {cat_idxs}")
    print(f"Categorical dimensions: {cat_dims}")

    # Verifikasi bentuk data
    assert X_train.shape[1] == 15
    assert X_val.shape[1] == 15
    assert X_test.shape[1] == 15
    assert len(cat_idxs) == len(cat_dims) == 2

    # Distribusi kelas training
    unique, counts = np.unique(
        y_train,
        return_counts=True,
    )

    print("\nDistribusi kelas training:")
    for label, count in zip(unique, counts):
        print(f"Class {label}: {count}")

    # ========================================================
    # MEMBANGUN MODEL TABNET
    # ========================================================

    model = TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=3,
        gamma=1.3,
        lambda_sparse=1e-4,

        cat_idxs=cat_idxs,
        cat_dims=cat_dims,
        cat_emb_dim=1,

        optimizer_fn=torch.optim.Adam,
        optimizer_params={
            "lr": LEARNING_RATE,
        },

        seed=RANDOM_STATE,
        device_name=device,
        verbose=1,
    )

    # ========================================================
    # TRAINING
    # ========================================================

    print("\nMemulai training TabNet...")

    start_time = time.time()

    model.fit(
        X_train=X_train,
        y_train=y_train,

        eval_set=[
            (X_val, y_val),
        ],

        eval_name=[
            "validation",
        ],

        eval_metric=[
            F1Score,
        ],

        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,

        batch_size=BATCH_SIZE,
        virtual_batch_size=VIRTUAL_BATCH_SIZE,

        weights=1,
        drop_last=False,

        pin_memory=(device == "cuda"),
    )

    total_training_time = time.time() - start_time

    # ========================================================
    # RIWAYAT TRAINING
    # ========================================================

    history_data = model.history.history

    history_df = pd.DataFrame(history_data)

    history_df.insert(
        0,
        "epoch",
        range(1, len(history_df) + 1),
    )

    history_df.to_csv(
        METRICS_DIR / "tabnet_training_history.csv",
        index=False,
    )

    # Best epoch berdasarkan validation F1
    validation_f1_history = history_data["validation_f1"]

    best_epoch = int(
        np.argmax(validation_f1_history) + 1
    )

    best_validation_f1 = float(
        np.max(validation_f1_history)
    )

    # ========================================================
    # SIMPAN MODEL TERBAIK
    # ========================================================

    model_path = MODEL_DIR / "best_model"

    model.save_model(str(model_path))

    # Simpan konfigurasi
    config = {
        "model": "TabNet",
        "input_dim": int(X_train.shape[1]),
        "n_d": 16,
        "n_a": 16,
        "n_steps": 3,
        "gamma": 1.3,
        "lambda_sparse": 1e-4,
        "cat_idxs": cat_idxs,
        "cat_dims": cat_dims,
        "cat_emb_dim": 1,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "virtual_batch_size": VIRTUAL_BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "weights": 1,
        "threshold": THRESHOLD,
        "random_state": RANDOM_STATE,
        "best_epoch": best_epoch,
        "best_validation_f1": best_validation_f1,
        "training_time_seconds": total_training_time,
        "device": device,
    }

    with open(
        MODEL_DIR / "training_config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(config, file, indent=4)

    # ========================================================
    # EVALUASI FINAL TEST SET
    # ========================================================

    print("\nMengevaluasi model terbaik pada test set...")

    test_metrics = evaluate_model(
        model,
        X_test,
        y_test,
    )

    test_result = {
        "model": "TabNet",
        "best_epoch": best_epoch,
        **test_metrics,
    }

    with open(
        METRICS_DIR / "tabnet_test_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(test_result, file, indent=4)

    # ========================================================
    # HASIL AKHIR
    # ========================================================

    print("\n" + "=" * 60)
    print("HASIL EVALUASI FINAL TABNET")
    print("=" * 60)

    print(f"Best epoch : {best_epoch}")
    print(f"Accuracy   : {test_metrics['accuracy']:.4f}")
    print(f"Precision  : {test_metrics['precision']:.4f}")
    print(f"Recall     : {test_metrics['recall']:.4f}")
    print(f"F1-score   : {test_metrics['f1']:.4f}")
    print(f"ROC-AUC    : {test_metrics['roc_auc']:.4f}")

    print(f"\nWaktu training: {total_training_time:.2f} detik")

    print("\nFile hasil:")
    print(f"- {MODEL_DIR / 'best_model.zip'}")
    print(f"- {MODEL_DIR / 'training_config.json'}")
    print(f"- {METRICS_DIR / 'tabnet_training_history.csv'}")
    print(f"- {METRICS_DIR / 'tabnet_test_metrics.json'}")

    print("\nPelatihan TabNet selesai.")


if __name__ == "__main__":
    train()
