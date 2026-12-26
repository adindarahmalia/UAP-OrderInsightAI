
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# KONFIGURASI
# ============================================================

RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "processed" / "order_features.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "splits"

TARGET_COLUMN = "target"


# ============================================================
# MEMBACA DATASET
# ============================================================

print("=" * 65)
print("ORDERINSIGHT AI - DATASET SPLITTING")
print("=" * 65)

print("\n[1/5] Membaca dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Jumlah data: {len(df):,}")
print(f"Jumlah kolom: {len(df.columns)}")


# ============================================================
# VALIDASI AWAL
# ============================================================

print("\n[2/5] Memvalidasi dataset...")

if TARGET_COLUMN not in df.columns:
    raise ValueError("Kolom target tidak ditemukan.")

if df[TARGET_COLUMN].isna().any():
    raise ValueError("Target memiliki missing values.")

if df["order_id"].duplicated().any():
    raise ValueError("Ditemukan order_id duplikat.")

if set(df[TARGET_COLUMN].unique()) != {0, 1}:
    raise ValueError("Target harus memiliki kelas 0 dan 1.")

print("Validasi awal berhasil.")


# ============================================================
# SPLIT PERTAMA: TRAINING 70% DAN SISA 30%
# ============================================================

print("\n[3/5] Membagi training dan data sementara...")

train_df, temp_df = train_test_split(
    df,
    train_size=0.70,
    stratify=df[TARGET_COLUMN],
    random_state=RANDOM_STATE
)


# ============================================================
# SPLIT KEDUA: VALIDATION 15% DAN TESTING 15%
# ============================================================

print("\n[4/5] Membagi validation dan testing...")

validation_df, test_df = train_test_split(
    temp_df,
    test_size=14467,
    stratify=temp_df[TARGET_COLUMN],
    random_state=RANDOM_STATE
)


# ============================================================
# MENYIMPAN DATASET
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
validation_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)


# ============================================================
# LAPORAN HASIL SPLIT
# ============================================================

print("\n[5/5] Memeriksa hasil pembagian...")

datasets = {
    "TRAINING": train_df,
    "VALIDATION": validation_df,
    "TESTING": test_df
}

for name, data in datasets.items():
    print(f"\n{name}")
    print("-" * 45)
    print(f"Jumlah data: {len(data):,}")
    print("Distribusi target:")
    print(data[TARGET_COLUMN].value_counts().sort_index())

    print("\nPersentase target:")
    print(
        data[TARGET_COLUMN]
        .value_counts(normalize=True)
        .sort_index()
        .mul(100)
        .round(2)
    )

# Memastikan seluruh data terbagi tepat satu kali
assert len(train_df) + len(validation_df) + len(test_df) == len(df)

assert set(train_df["order_id"]).isdisjoint(validation_df["order_id"])
assert set(train_df["order_id"]).isdisjoint(test_df["order_id"])
assert set(validation_df["order_id"]).isdisjoint(test_df["order_id"])

print("\n" + "=" * 65)
print("DATASET SPLITTING BERHASIL")
print("=" * 65)

print(f"Training   : {len(train_df):,} baris")
print(f"Validation : {len(validation_df):,} baris")
print(f"Testing    : {len(test_df):,} baris")

print(f"\nLokasi output: {OUTPUT_DIR}")
print("Tidak ditemukan order_id yang tumpang tindih.")
print("DATASET SPLITTING SELESAI.")
