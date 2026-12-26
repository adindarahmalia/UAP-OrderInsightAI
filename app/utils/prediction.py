
from pathlib import Path
import json

import joblib
import numpy as np
import torch
import torch.nn as nn

from pytorch_tabnet.tab_model import TabNetClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MLP_DIR = PROJECT_ROOT / "models" / "mlp"
TABNET_DIR = PROJECT_ROOT / "models" / "tabnet"

THRESHOLDS = {
    "MLP": 0.68,
    "TabNet": 0.62,
}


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
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.network(x)


def load_mlp():
    config_path = MLP_DIR / "training_config.json"
    checkpoint_path = MLP_DIR / "best_model.pth"
    preprocessor_path = MLP_DIR / "preprocessor.joblib"

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = MLP(config["input_dim"])

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    # Mendukung checkpoint berupa state_dict langsung
    # maupun dictionary yang memiliki key state_dict.
    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint,
    ) if isinstance(checkpoint, dict) else checkpoint

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    preprocessor = joblib.load(preprocessor_path)

    return model, preprocessor, device


def load_tabnet():
    checkpoint_path = TABNET_DIR / "best_model.zip"
    preprocessor_path = TABNET_DIR / "preprocessor.joblib"

    device_name = (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=3,
        gamma=1.3,
        lambda_sparse=0.0001,
        cat_idxs=[13, 14],
        cat_dims=[28, 23],
        cat_emb_dim=1,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=0.001),
        mask_type="sparsemax",
        device_name=device_name,
    )

    model.load_model(str(checkpoint_path))

    preprocessor = joblib.load(preprocessor_path)

    return model, preprocessor


def predict_mlp(model, preprocessor, device, features):
    """
    features harus berupa dictionary dengan 15 fitur
    sesuai urutan training.
    """

    feature_order = [
        "purchase_hour",
        "purchase_dayofweek",
        "purchase_month",
        "purchase_day",
        "approval_duration_hours",
        "item_count",
        "total_price",
        "total_freight",
        "unique_product_count",
        "unique_seller_count",
        "avg_product_weight_g",
        "avg_product_volume_cm3",
        "seller_state_count",
        "customer_state",
        "seller_state",
    ]

    data = np.array(
        [[features[column] for column in feature_order]],
        dtype=object,
    )

    transformed = preprocessor.transform(
        __import__("pandas").DataFrame(
            data,
            columns=feature_order,
        )
    )

    transformed = np.asarray(
        transformed,
        dtype=np.float32,
    )

    tensor = torch.tensor(
        transformed,
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        logits = model(tensor)
        probability = torch.sigmoid(logits).cpu().numpy()[0, 0]

    threshold = THRESHOLDS["MLP"]

    return {
        "model": "MLP",
        "probability": float(probability),
        "threshold": threshold,
        "prediction": int(probability >= threshold),
        "label": (
            "Late"
            if probability >= threshold
            else "On-time"
        ),
    }



def predict_tabnet(model, preprocessor, features):
    import pandas as pd

    # Membentuk DataFrame dari input.
    data = pd.DataFrame([features])

    numeric_features = preprocessor["numeric_features"]
    categorical_features = preprocessor["categorical_features"]

    # 1. Preprocessing fitur numerik.
    numeric_data = data[numeric_features].copy()

    numeric_imputed = preprocessor["imputer"].transform(
        numeric_data
    )

    numeric_scaled = preprocessor["scaler"].transform(
        numeric_imputed
    )

    # 2. Encoding fitur kategorikal.
    categorical_data = data[categorical_features].copy()

    categorical_encoded = preprocessor["encoder"].transform(
        categorical_data
    )

    # Konsisten dengan preprocessing TabNet saat training:
    # kategori dimulai dari indeks 1.
    categorical_encoded = categorical_encoded + 1

    # 3. Menggabungkan fitur numerik dan kategorikal.
    transformed = np.concatenate(
        [
            numeric_scaled,
            categorical_encoded,
        ],
        axis=1,
    ).astype(np.float32)

    # 4. Prediksi probabilitas.
    probability = float(
        model.predict_proba(transformed)[0, 1]
    )

    threshold = THRESHOLDS["TabNet"]

    return {
        "model": "TabNet",
        "probability": probability,
        "threshold": threshold,
        "prediction": int(probability >= threshold),
        "label": (
            "Late"
            if probability >= threshold
            else "On-time"
        ),
    }
