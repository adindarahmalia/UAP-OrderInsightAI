
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


# ==========================================
# 1. KONFIGURASI
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "olist.zip"
TARGET_PATH = PROJECT_ROOT / "data" / "processed" / "target_labels.csv"


def read_csv_from_zip(archive, filename):
    with archive.open(filename) as file:
        return pd.read_csv(file)


# ==========================================
# 2. AUDIT AGREGASI
# ==========================================

def audit_feature_aggregation():

    with ZipFile(ZIP_PATH, "r") as archive:

        items = read_csv_from_zip(
            archive, "olist_order_items_dataset.csv"
        )

        products = read_csv_from_zip(
            archive, "olist_products_dataset.csv"
        )

        sellers = read_csv_from_zip(
            archive, "olist_sellers_dataset.csv"
        )

    targets = pd.read_csv(TARGET_PATH)

    valid_order_ids = set(targets["order_id"])

    # Ambil item dari pesanan valid
    valid_items = items[
        items["order_id"].isin(valid_order_ids)
    ].copy()

    # Gabungkan informasi produk
    item_product = valid_items.merge(
        products,
        on="product_id",
        how="left",
        validate="many_to_one"
    )

    # Gabungkan informasi penjual
    item_product_seller = item_product.merge(
        sellers,
        on="seller_id",
        how="left",
        validate="many_to_one"
    )

    # Hitung volume produk
    item_product_seller["product_volume_cm3"] = (
        item_product_seller["product_length_cm"]
        * item_product_seller["product_height_cm"]
        * item_product_seller["product_width_cm"]
    )

    # Agregasi menjadi satu baris per order
    order_features = (
        item_product_seller
        .groupby("order_id")
        .agg(
            item_count=("order_item_id", "count"),
            total_price=("price", "sum"),
            total_freight=("freight_value", "sum"),
            unique_product_count=("product_id", "nunique"),
            unique_seller_count=("seller_id", "nunique"),
            avg_product_weight_g=("product_weight_g", "mean"),
            avg_product_volume_cm3=("product_volume_cm3", "mean"),
            seller_state_count=("seller_state", "nunique")
        )
        .reset_index()
    )

    # ==========================================
    # 3. PEMERIKSAAN HASIL
    # ==========================================

    print("=" * 65)
    print("ORDERINSIGHT AI - FEATURE AGGREGATION AUDIT")
    print("=" * 65)

    print("\n1. UKURAN DATA")
    print(f"Pesanan valid       : {len(targets):,}")
    print(f"Baris item          : {len(valid_items):,}")
    print(f"Hasil agregasi      : {len(order_features):,}")
    print(
        "Jumlah order hilang:",
        f"{len(valid_order_ids - set(order_features['order_id'])):,}"
    )

    print("\n2. STATISTIK FITUR NUMERIK")

    numeric_columns = [
        "item_count",
        "total_price",
        "total_freight",
        "unique_product_count",
        "unique_seller_count",
        "avg_product_weight_g",
        "avg_product_volume_cm3",
        "seller_state_count"
    ]

    print(
        order_features[numeric_columns]
        .describe()
        .round(2)
        .to_string()
    )

    print("\n3. MISSING VALUES SETELAH AGREGASI")

    missing = order_features[numeric_columns].isna().sum()

    for column, count in missing.items():
        percentage = count / len(order_features) * 100
        print(
            f"{column}: {count:,} "
            f"({percentage:.2f}%)"
        )

    print("\n4. VALIDASI JUMLAH BARIS")

    if len(order_features) == len(targets):
        print("BERHASIL: satu baris fitur untuk setiap order.")
    else:
        print("PERINGATAN: jumlah baris fitur tidak sama dengan target.")

    print("\nFEATURE AGGREGATION AUDIT SELESAI")


if __name__ == "__main__":
    audit_feature_aggregation()
