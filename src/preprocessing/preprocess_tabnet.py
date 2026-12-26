
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder


# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

SPLIT_DIR = BASE_DIR / "data" / "processed" / "splits"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "tabnet"
MODEL_DIR = BASE_DIR / "models" / "tabnet"

TARGET_COLUMN = "target"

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


# ============================================================
# 2. MEMBACA DATASET
# ============================================================

print("=" * 65)
print("ORDERINSIGHT AI - TABNET PREPROCESSING")
print("=" * 65)

print("\n[1/7] Membaca dataset split...")

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "validation.csv")
test_df = pd.read_csv(SPLIT_DIR / "test.csv")

print(f"Training   : {len(train_df):,}")
print(f"Validation : {len(val_df):,}")
print(f"Testing    : {len(test_df):,}")


# ============================================================
# 3. MEMISAHKAN FITUR DAN TARGET
# ============================================================

print("\n[2/7] Memisahkan fitur dan target...")

for name, data in {
    "train": train_df,
    "validation": val_df,
    "test": test_df
}.items():

    required_columns = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + [TARGET_COLUMN]
    )

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Kolom hilang pada {name}: {missing_columns}"
        )

X_train_num = train_df[NUMERIC_FEATURES]
X_val_num = val_df[NUMERIC_FEATURES]
X_test_num = test_df[NUMERIC_FEATURES]

X_train_cat = train_df[CATEGORICAL_FEATURES]
X_val_cat = val_df[CATEGORICAL_FEATURES]
X_test_cat = test_df[CATEGORICAL_FEATURES]

y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int64)


# ============================================================
# 4. PREPROCESSING FITUR NUMERIK
# ============================================================

print("\n[3/7] Memproses fitur numerik...")

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

# Fit hanya pada training.
X_train_num_processed = imputer.fit_transform(X_train_num)
X_train_num_processed = scaler.fit_transform(
    X_train_num_processed
)

# Validation dan testing hanya transform.
X_val_num_processed = imputer.transform(X_val_num)
X_val_num_processed = scaler.transform(X_val_num_processed)

X_test_num_processed = imputer.transform(X_test_num)
X_test_num_processed = scaler.transform(X_test_num_processed)


# ============================================================
# 5. INTEGER ENCODING FITUR KATEGORIKAL
# ============================================================

print("\n[4/7] Melakukan integer encoding...")

encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1,
    dtype=np.int64
)

# Fit hanya pada training.
X_train_cat_encoded = encoder.fit_transform(X_train_cat)

# Validation dan testing hanya transform.
X_val_cat_encoded = encoder.transform(X_val_cat)
X_test_cat_encoded = encoder.transform(X_test_cat)

# Geser semua kode +1.
# Kode 0 disediakan untuk kategori yang tidak dikenal.
X_train_cat_encoded += 1
X_val_cat_encoded += 1
X_test_cat_encoded += 1

# Jumlah kategori setiap fitur, termasuk kode unknown.
cat_dims = [
    len(categories) + 1
    for categories in encoder.categories_
]

# Posisi fitur kategorikal pada matriks akhir.
cat_idxs = list(
    range(
        len(NUMERIC_FEATURES),
        len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)
    )
)

print(f"Categorical indices: {cat_idxs}")
print(f"Categorical dimensions: {cat_dims}")


# ============================================================
# 6. MENGGABUNGKAN FITUR DAN MENYIMPAN HASIL
# ============================================================

print("\n[5/7] Menggabungkan fitur...")

X_train_processed = np.concatenate(
    [X_train_num_processed, X_train_cat_encoded],
    axis=1
).astype(np.float32)

X_val_processed = np.concatenate(
    [X_val_num_processed, X_val_cat_encoded],
    axis=1
).astype(np.float32)

X_test_processed = np.concatenate(
    [X_test_num_processed, X_test_cat_encoded],
    axis=1
).astype(np.float32)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

np.save(OUTPUT_DIR / "X_train.npy", X_train_processed)
np.save(OUTPUT_DIR / "X_validation.npy", X_val_processed)
np.save(OUTPUT_DIR / "X_test.npy", X_test_processed)

np.save(OUTPUT_DIR / "y_train.npy", y_train)
np.save(OUTPUT_DIR / "y_validation.npy", y_val)
np.save(OUTPUT_DIR / "y_test.npy", y_test)

# Simpan semua komponen preprocessing.
preprocessing_artifacts = {
    "imputer": imputer,
    "scaler": scaler,
    "encoder": encoder,
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "cat_idxs": cat_idxs,
    "cat_dims": cat_dims
}

joblib.dump(
    preprocessing_artifacts,
    MODEL_DIR / "preprocessor.joblib"
)


# ============================================================
# 7. VALIDASI HASIL
# ============================================================

print("\n[6/7] Memvalidasi hasil preprocessing...")

for name, data in {
    "Training": X_train_processed,
    "Validation": X_val_processed,
    "Testing": X_test_processed
}.items():

    if np.isnan(data).any():
        raise ValueError(f"NaN ditemukan pada {name}.")

    if not np.isfinite(data).all():
        raise ValueError(f"Nilai tidak finite ditemukan pada {name}.")

    # Pastikan kolom kategori berisi integer nonnegatif.
    categorical_data = data[:, cat_idxs]

    if not np.all(categorical_data == np.floor(categorical_data)):
        raise ValueError(
            f"Kode kategori tidak bulat pada {name}."
        )

    if np.any(categorical_data < 0):
        raise ValueError(
            f"Kode kategori negatif ditemukan pada {name}."
        )

    for idx, dim in zip(cat_idxs, cat_dims):
        if np.any(categorical_data[:, cat_idxs.index(idx)] >= dim):
            raise ValueError(
                f"Kode kategori melebihi cat_dim pada {name}."
            )

    print(
        f"{name}: {data.shape}, "
        f"dtype={data.dtype}, "
        f"NaN={np.isnan(data).sum()}"
    )

print("\nDistribusi target training:")
print(pd.Series(y_train).value_counts().sort_index())


# ============================================================
# SELESAI
# ============================================================

print("\n[7/7] Menyimpan konfigurasi TabNet...")

print(f"Jumlah fitur total: {X_train_processed.shape[1]}")
print(f"Cat idxs: {cat_idxs}")
print(f"Cat dims: {cat_dims}")

print("\n" + "=" * 65)
print("TABNET PREPROCESSING SELESAI")
print("=" * 65)

print(f"Preprocessor: {MODEL_DIR / 'preprocessor.joblib'}")
print(f"Data output : {OUTPUT_DIR}")
