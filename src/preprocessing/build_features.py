
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "olist.zip"
TARGET_PATH = PROJECT_ROOT / "data" / "processed" / "target_labels.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "order_features.csv"


def read_csv_from_zip(archive, filename):
    with archive.open(filename) as file:
        return pd.read_csv(file)


def build_features():

    print("=" * 65)
    print("ORDERINSIGHT AI - BUILD ORDER FEATURES")
    print("=" * 65)

    # 1. Membaca dataset
    print("\n[1/7] Membaca dataset...")

    with ZipFile(ZIP_PATH, "r") as archive:
        orders = read_csv_from_zip(
            archive, "olist_orders_dataset.csv"
        )
        items = read_csv_from_zip(
            archive, "olist_order_items_dataset.csv"
        )
        products = read_csv_from_zip(
            archive, "olist_products_dataset.csv"
        )
        sellers = read_csv_from_zip(
            archive, "olist_sellers_dataset.csv"
        )
        customers = read_csv_from_zip(
            archive, "olist_customers_dataset.csv"
        )

    targets = pd.read_csv(TARGET_PATH)

    # 2. Mengambil pesanan valid
    print("[2/7] Memilih pesanan valid...")

    valid_order_ids = set(targets["order_id"])

    valid_orders = orders[
        orders["order_id"].isin(valid_order_ids)
    ].copy()

    valid_items = items[
        items["order_id"].isin(valid_order_ids)
    ].copy()

    # 3. Membuat fitur waktu
    print("[3/7] Membuat fitur waktu...")

    valid_orders["order_purchase_timestamp"] = pd.to_datetime(
        valid_orders["order_purchase_timestamp"],
        errors="coerce"
    )

    valid_orders["order_approved_at"] = pd.to_datetime(
        valid_orders["order_approved_at"],
        errors="coerce"
    )

    purchase_time = valid_orders["order_purchase_timestamp"]

    valid_orders["purchase_hour"] = purchase_time.dt.hour
    valid_orders["purchase_dayofweek"] = purchase_time.dt.day_of_week
    valid_orders["purchase_month"] = purchase_time.dt.month
    valid_orders["purchase_day"] = purchase_time.dt.day

    valid_orders["approval_duration_hours"] = (
        valid_orders["order_approved_at"] - purchase_time
    ).dt.total_seconds() / 3600

    time_features = valid_orders[
        ["order_id", "customer_id", "purchase_hour",
         "purchase_dayofweek", "purchase_month",
         "purchase_day", "approval_duration_hours"]
    ].copy()

    # 4. Agregasi item, produk, dan penjual
    print("[4/7] Mengagregasi item, produk, dan penjual...")

    # Berat 0 gram dianggap sebagai missing value
    products["product_weight_g"] = products[
        "product_weight_g"
    ].replace(0, float("nan"))
    
    item_data = valid_items.merge(
        products,
        on="product_id",
        how="left",
        validate="many_to_one"
    )

    item_data = item_data.merge(
        sellers[["seller_id", "seller_state"]],
        on="seller_id",
        how="left",
        validate="many_to_one"
    )

    item_data["product_volume_cm3"] = (
        item_data["product_length_cm"]
        * item_data["product_height_cm"]
        * item_data["product_width_cm"]
    )

    order_item_features = (
        item_data.groupby("order_id")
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

    # Modus seller_state, tie-break alfabetis
    seller_state_mode = (
        item_data.groupby("order_id")["seller_state"]
        .agg(
            lambda values: (
                values.dropna()
                .value_counts()
                .sort_index()
                .loc[lambda counts: counts == counts.max()]
                .index[0]
                if values.notna().any()
                else pd.NA
            )
        )
        .rename("seller_state")
        .reset_index()
    )

    order_item_features = order_item_features.merge(
        seller_state_mode,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    # 5. Menggabungkan lokasi pelanggan
    print("[5/7] Menggabungkan data pelanggan...")

    customer_features = customers[
        ["customer_id", "customer_state"]
    ].copy()

    features = time_features.merge(
        customer_features,
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    features = features.merge(
        order_item_features,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    # 6. Menggabungkan target
    print("[6/7] Menggabungkan target...")

    features = features.merge(
        targets[["order_id", "target"]],
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    # Pilih kolom akhir
    final_columns = [
        "order_id",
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
        "target"
    ]

    features = features[final_columns]

    # 7. Validasi dan simpan
    print("[7/7] Memvalidasi dan menyimpan dataset...")

    if len(features) != len(targets):
        raise ValueError(
            "Jumlah baris fitur tidak sama dengan jumlah target."
        )

    if features["order_id"].duplicated().any():
        raise ValueError("Ditemukan order_id duplikat.")

    if features["target"].isna().any():
        raise ValueError("Ditemukan target kosong.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 65)
    print("FEATURE DATASET BERHASIL DIBUAT")
    print("=" * 65)

    print(f"Jumlah baris : {len(features):,}")
    print(f"Jumlah kolom : {len(features.columns)}")
    print(f"Lokasi file  : {OUTPUT_PATH}")

    print("\nDistribusi target:")
    print(features["target"].value_counts().sort_index())

    print("\nMissing values:")
    print(features.isna().sum().to_string())

    print("\nFEATURE BUILD SELESAI")


if __name__ == "__main__":
    build_features()
