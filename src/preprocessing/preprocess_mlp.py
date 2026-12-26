
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

SPLIT_DIR = BASE_DIR / "data" / "processed" / "splits"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "mlp"
MODEL_DIR = BASE_DIR / "models" / "mlp"

TARGET_COLUMN = "target"
ID_COLUMN = "order_id"

NUMERIC_FEATURES = [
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
    "seller_state_count"
]

CATEGORICAL_FEATURES = [
    "customer_state",
    "seller_state"
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ============================================================
# 2. MEMBACA DATA SPLIT
# ============================================================

print("=" * 65)
print("ORDERINSIGHT AI - MLP PREPROCESSING")
print("=" * 65)

print("\n[1/6] Membaca dataset split...")

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "validation.csv")
test_df = pd.read_csv(SPLIT_DIR / "test.csv")

print(f"Training   : {len(train_df):,}")
print(f"Validation : {len(val_df):,}")
print(f"Testing    : {len(test_df):,}")


# ============================================================
# 3. MEMISAHKAN FITUR DAN TARGET
# ============================================================

print("\n[2/6] Memisahkan fitur dan target...")

for name, data in {
    "train": train_df,
    "validation": val_df,
    "test": test_df
}.items():
    missing_columns = set(ALL_FEATURES + [TARGET_COLUMN]) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Kolom hilang pada {name}: {missing_columns}"
        )

X_train = train_df[ALL_FEATURES]
X_val = val_df[ALL_FEATURES]
X_test = test_df[ALL_FEATURES]

y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

# order_id sengaja tidak dimasukkan ke ALL_FEATURES.


# ============================================================
# 4. MEMBUAT PIPELINE PREPROCESSING
# ============================================================

print("\n[3/6] Membuat preprocessing pipeline...")

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float32
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ],
    remainder="drop"
)


# ============================================================
# 5. FIT PADA TRAINING, TRANSFORM SEMUA SPLIT
# ============================================================

print("\n[4/6] Melakukan fit dan transform...")

# Hanya training yang digunakan untuk mempelajari parameter.
X_train_processed = preprocessor.fit_transform(X_train)

# Validation dan testing hanya ditransformasi.
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# Konversi ke float32 untuk PyTorch.
X_train_processed = np.asarray(
    X_train_processed, dtype=np.float32
)
X_val_processed = np.asarray(
    X_val_processed, dtype=np.float32
)
X_test_processed = np.asarray(
    X_test_processed, dtype=np.float32
)

print("Fit hanya dilakukan pada training.")
print("Transform training, validation, dan testing berhasil.")


# ============================================================
# 6. MENYIMPAN HASIL PREPROCESSING
# ============================================================

print("\n[5/6] Menyimpan hasil preprocessing...")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

np.save(OUTPUT_DIR / "X_train.npy", X_train_processed)
np.save(OUTPUT_DIR / "X_validation.npy", X_val_processed)
np.save(OUTPUT_DIR / "X_test.npy", X_test_processed)

np.save(OUTPUT_DIR / "y_train.npy", y_train)
np.save(OUTPUT_DIR / "y_validation.npy", y_val)
np.save(OUTPUT_DIR / "y_test.npy", y_test)

joblib.dump(
    preprocessor,
    MODEL_DIR / "preprocessor.joblib"
)

feature_names = preprocessor.get_feature_names_out()

feature_info = pd.DataFrame({
    "feature_index": range(len(feature_names)),
    "feature_name": feature_names
})

feature_info.to_csv(
    OUTPUT_DIR / "feature_names.csv",
    index=False
)


# ============================================================
# 7. LAPORAN HASIL
# ============================================================

print("\n[6/6] Memeriksa hasil preprocessing...")

print("\nBentuk matriks fitur:")
print(f"Training   : {X_train_processed.shape}")
print(f"Validation : {X_val_processed.shape}")
print(f"Testing    : {X_test_processed.shape}")

print("\nTipe data:")
print(f"X_train: {X_train_processed.dtype}")
print(f"y_train: {y_train.dtype}")

print("\nPemeriksaan NaN:")
print(f"Training   : {np.isnan(X_train_processed).sum()}")
print(f"Validation : {np.isnan(X_val_processed).sum()}")
print(f"Testing    : {np.isnan(X_test_processed).sum()}")

print("\nDistribusi target training:")
print(pd.Series(y_train).value_counts().sort_index())

print("\n" + "=" * 65)
print("MLP PREPROCESSING SELESAI")
print("=" * 65)

print(f"Jumlah fitur hasil encoding: {X_train_processed.shape[1]}")
print(f"Preprocessor: {MODEL_DIR / 'preprocessor.joblib'}")
print(f"Data output : {OUTPUT_DIR}")
