
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "olist.zip"
FEATURE_PATH = PROJECT_ROOT / "data" / "processed" / "order_features.csv"


def read_csv_from_zip(archive, filename):
    with archive.open(filename) as file:
        return pd.read_csv(file)


def audit_suspicious_values():

    features = pd.read_csv(FEATURE_PATH)

    with ZipFile(ZIP_PATH, "r") as archive:
        products = read_csv_from_zip(
            archive, "olist_products_dataset.csv"
        )

        items = read_csv_from_zip(
            archive, "olist_order_items_dataset.csv"
        )

        orders = read_csv_from_zip(
            archive, "olist_orders_dataset.csv"
        )

    print("=" * 65)
    print("ORDERINSIGHT AI - SUSPICIOUS VALUES AUDIT")
    print("=" * 65)

    # 1. Berat produk nol
    print("\n1. PRODUK DENGAN BERAT NOL")

    zero_weight = products[
        products["product_weight_g"] == 0
    ]

    print("Jumlah produk:", len(zero_weight))
    print(
        zero_weight[
            ["product_id", "product_weight_g",
             "product_length_cm", "product_height_cm",
             "product_width_cm"]
        ].to_string(index=False)
    )

    # 2. Missing berat dan dimensi produk
    print("\n2. PRODUK DENGAN DATA BERAT/DIMENSI KOSONG")

    missing_product = products[
        products[
            ["product_weight_g", "product_length_cm",
             "product_height_cm", "product_width_cm"]
        ].isna().any(axis=1)
    ]

    print("Jumlah produk:", len(missing_product))
    print(
        missing_product[
            ["product_id", "product_weight_g",
             "product_length_cm", "product_height_cm",
             "product_width_cm"]
        ].to_string(index=False)
    )

    # 3. Pesanan dengan total freight nol
    print("\n3. PESANAN DENGAN TOTAL FREIGHT NOL")

    zero_freight = features[
        features["total_freight"] == 0
    ]

    print("Jumlah pesanan:", len(zero_freight))
    print(
        zero_freight[
            ["order_id", "item_count", "total_price",
             "total_freight", "target"]
        ].head(10).to_string(index=False)
    )

    # 4. Approval duration ekstrem
    print("\n4. APPROVAL DURATION LEBIH DARI 72 JAM")

    long_approval = features[
        features["approval_duration_hours"] > 72
    ].sort_values(
        "approval_duration_hours", ascending=False
    )

    print("Jumlah pesanan:", len(long_approval))
    print(
        long_approval[
            ["order_id", "approval_duration_hours", "target"]
        ].head(10).to_string(index=False)
    )

    # Cocokkan timestamp mentah untuk 10 nilai terbesar
    print("\n5. VERIFIKASI TIMESTAMP MENTAH")

    selected_ids = long_approval.head(10)["order_id"]

    selected_orders = orders[
        orders["order_id"].isin(selected_ids)
    ].copy()

    selected_orders["order_purchase_timestamp"] = pd.to_datetime(
        selected_orders["order_purchase_timestamp"]
    )

    selected_orders["order_approved_at"] = pd.to_datetime(
        selected_orders["order_approved_at"]
    )

    selected_orders["duration_hours_check"] = (
        selected_orders["order_approved_at"]
        - selected_orders["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600

    print(
        selected_orders[
            ["order_id", "order_purchase_timestamp",
             "order_approved_at", "duration_hours_check"]
        ].sort_values(
            "duration_hours_check", ascending=False
        ).to_string(index=False)
    )

    print("\nSUSPICIOUS VALUES AUDIT SELESAI")


if __name__ == "__main__":
    audit_suspicious_values()
