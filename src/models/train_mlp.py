
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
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

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "mlp"
MODEL_DIR = PROJECT_ROOT / "models" / "mlp"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
MAX_EPOCHS = 50
PATIENCE = 10
BATCH_SIZE = 256
LEARNING_RATE = 0.001
THRESHOLD = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)


# ============================================================
# 3. ARSITEKTUR MODEL MLP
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
        y_train.astype(np.float32),
        y_val.astype(np.int64),
        y_test.astype(np.int64),
    )


# ============================================================
# 5. DATA LOADER
# ============================================================

def create_loader(X, y, shuffle=False):
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32).reshape(-1, 1),
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        pin_memory=(DEVICE.type == "cuda"),
    )


# ============================================================
# 6. EVALUASI MODEL
# ============================================================

def evaluate_model(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    all_targets = []
    all_probabilities = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            total_loss += loss.item() * X_batch.size(0)

            probabilities = torch.sigmoid(logits)

            all_probabilities.extend(
                probabilities.cpu().numpy().ravel()
            )

            all_targets.extend(
                y_batch.cpu().numpy().ravel()
            )

    y_true = np.array(all_targets).astype(int)
    y_prob = np.array(all_probabilities)
    y_pred = (y_prob >= THRESHOLD).astype(int)

    metrics = {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }

    return metrics


# ============================================================
# 7. PROSES PELATIHAN
# ============================================================

def train():
    print("=" * 60)
    print("ORDERINSIGHT AI - MLP TRAINING")
    print("=" * 60)

    print(f"Device: {DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Memuat data
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    input_dim = X_train.shape[1]

    print("\nDataset:")
    print(f"Training   : {X_train.shape}")
    print(f"Validation : {X_val.shape}")
    print(f"Testing    : {X_test.shape}")
    print(f"Input features: {input_dim}")

    # Class weight dihitung dari data training saja
    negative_count = np.sum(y_train == 0)
    positive_count = np.sum(y_train == 1)

    pos_weight_value = negative_count / positive_count

    print(f"\nJumlah On-time : {negative_count}")
    print(f"Jumlah Late    : {positive_count}")
    print(f"Positive weight: {pos_weight_value:.4f}")

    # Data loader
    train_loader = create_loader(X_train, y_train, shuffle=True)
    val_loader = create_loader(X_val, y_val)
    test_loader = create_loader(X_test, y_test)

    # Model
    model = MLPClassifier(input_dim=input_dim).to(DEVICE)

    # Loss dan optimizer
    pos_weight = torch.tensor(
        [pos_weight_value],
        dtype=torch.float32,
        device=DEVICE,
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # Catatan eksperimen
    history = []

    best_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    start_time = time.time()

    # ========================================================
    # LOOP EPOCH
    # ========================================================

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()

        model.train()
        total_train_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * X_batch.size(0)

        train_loss = total_train_loss / len(train_loader.dataset)

        # Evaluasi validation
        val_metrics = evaluate_model(
            model,
            val_loader,
            criterion,
        )

        epoch_time = time.time() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "epoch_time_seconds": epoch_time,
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val F1: {val_metrics['f1']:.4f} | "
            f"Val AUC: {val_metrics['roc_auc']:.4f}"
        )

        # Best checkpoint:
        # 1. F1 lebih tinggi
        # 2. Jika F1 sama, validation loss lebih rendah
        is_better = (
            val_metrics["f1"] > best_f1
            or (
                val_metrics["f1"] == best_f1
                and val_metrics["loss"] < best_val_loss
            )
        )

        if is_better:
            best_f1 = val_metrics["f1"]
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_model.pth",
            )

            print("  -> Best model checkpoint disimpan.")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= PATIENCE:
            print(
                f"\nEarly stopping pada epoch {epoch}. "
                f"Best epoch: {best_epoch}"
            )
            break

    total_training_time = time.time() - start_time

    # ========================================================
    # SIMPAN RIWAYAT PELATIHAN
    # ========================================================

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        METRICS_DIR / "mlp_training_history.csv",
        index=False,
    )

    # Simpan konfigurasi eksperimen
    config = {
        "model": "MLP",
        "input_dim": input_dim,
        "hidden_layers": [128, 64],
        "activation": "ReLU",
        "dropout": 0.3,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "threshold": THRESHOLD,
        "pos_weight": float(pos_weight_value),
        "random_state": RANDOM_STATE,
        "best_epoch": best_epoch,
        "best_validation_f1": float(best_f1),
        "best_validation_loss": float(best_val_loss),
        "training_time_seconds": total_training_time,
    }

    with open(
        MODEL_DIR / "training_config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(config, file, indent=4)

    # ========================================================
    # EVALUASI FINAL PADA TEST SET
    # ========================================================

    print("\nMemuat best checkpoint untuk evaluasi test...")

    model.load_state_dict(
        torch.load(
            MODEL_DIR / "best_model.pth",
            map_location=DEVICE,
            weights_only=True,
        )
    )

    test_metrics = evaluate_model(
        model,
        test_loader,
        criterion,
    )

    test_result = {
        "model": "MLP",
        "best_epoch": best_epoch,
        "accuracy": test_metrics["accuracy"],
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1": test_metrics["f1"],
        "roc_auc": test_metrics["roc_auc"],
        "test_loss": test_metrics["loss"],
    }

    with open(
        METRICS_DIR / "mlp_test_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(test_result, file, indent=4)

    print("\n" + "=" * 60)
    print("HASIL EVALUASI FINAL MLP")
    print("=" * 60)

    print(f"Best epoch : {best_epoch}")
    print(f"Accuracy   : {test_metrics['accuracy']:.4f}")
    print(f"Precision  : {test_metrics['precision']:.4f}")
    print(f"Recall     : {test_metrics['recall']:.4f}")
    print(f"F1-score   : {test_metrics['f1']:.4f}")
    print(f"ROC-AUC    : {test_metrics['roc_auc']:.4f}")

    print(f"\nWaktu training: {total_training_time:.2f} detik")

    print("\nFile hasil:")
    print(f"- {MODEL_DIR / 'best_model.pth'}")
    print(f"- {MODEL_DIR / 'training_config.json'}")
    print(f"- {METRICS_DIR / 'mlp_training_history.csv'}")
    print(f"- {METRICS_DIR / 'mlp_test_metrics.json'}")

    print("\nPelatihan MLP selesai.")


if __name__ == "__main__":
    train()
