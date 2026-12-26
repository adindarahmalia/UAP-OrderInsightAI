
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "order_features.csv"
TARGET_PATH = PROJECT_ROOT / "data" / "processed" / "target_labels.csv"


def validate_features():

    df = pd.read_csv(DATA_PATH)
    original_target = pd.read_csv(TARGET_PATH)

    print("=" * 65)
    print("ORDERINSIGHT AI - FINAL FEATURE VALIDATION")
    print("=" * 65)

    # 1. Struktur dataset
    print("\n1. STRUKTUR DATASET")
    print(f"Baris  : {len(df):,}")
    print(f"Kolom  : {len(df.columns)}")
    print(f"Duplikat order_id: {df['order_id'].duplicated().sum()}")

    # 2. Tipe data
    print("\n2. TIPE DATA")
    print(df.dtypes.to_string())

    # 3. Statistik numerik
    numeric_columns = [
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

    print("\n3. STATISTIK NUMERIK")
    print(df[numeric_columns].describe().round(2).to_string())

    # 4. Pemeriksaan nilai negatif
    print("\n4. PEMERIKSAAN NILAI NEGATIF")

    non_negative_columns = [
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

    for column in non_negative_columns:
        count = (df[column] < 0).sum()
        print(f"{column}: {count}")

    # 5. Rentang fitur waktu
    print("\n5. VALIDASI FITUR WAKTU")

    print(
        "purchase_hour di luar 0-23:",
        (~df["purchase_hour"].between(0, 23)).sum()
    )
    print(
        "purchase_dayofweek di luar 0-6:",
        (~df["purchase_dayofweek"].between(0, 6)).sum()
    )
    print(
        "purchase_month di luar 1-12:",
        (~df["purchase_month"].between(1, 12)).sum()
    )
    print(
        "purchase_day di luar 1-31:",
        (~df["purchase_day"].between(1, 31)).sum()
    )

    # 6. Kategori lokasi
    print("\n6. VALIDASI KATEGORI LOKASI")
    print("Customer state:", df["customer_state"].nunique())
    print("Seller state:", df["seller_state"].nunique())

    print("\nDistribusi customer state:")
    print(df["customer_state"].value_counts().to_string())

    print("\nDistribusi seller state:")
    print(df["seller_state"].value_counts().to_string())

    # 7. Validasi target
    print("\n7. VALIDASI TARGET")

    print("Target dataset fitur:")
    print(df["target"].value_counts().sort_index().to_string())

    print("\nTarget sumber:")
    print(
        original_target["target"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    target_match = (
        df[["order_id", "target"]]
        .sort_values("order_id")
        .reset_index(drop=True)
        .equals(
            original_target[["order_id", "target"]]
            .sort_values("order_id")
            .reset_index(drop=True)
        )
    )

    print("\nTarget sesuai sumber:", target_match)

    print("\n8. MISSING VALUES")
    print(df.isna().sum().to_string())

    print("\nFINAL FEATURE VALIDATION SELESAI")


if __name__ == "__main__":
    validate_features()
