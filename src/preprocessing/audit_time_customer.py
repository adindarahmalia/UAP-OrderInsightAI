
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "olist.zip"
TARGET_PATH = PROJECT_ROOT / "data" / "processed" / "target_labels.csv"


def read_csv_from_zip(archive, filename):
    with archive.open(filename) as file:
        return pd.read_csv(file)


def audit_time_customer():

    with ZipFile(ZIP_PATH, "r") as archive:

        orders = read_csv_from_zip(
            archive, "olist_orders_dataset.csv"
        )

        customers = read_csv_from_zip(
            archive, "olist_customers_dataset.csv"
        )

    targets = pd.read_csv(TARGET_PATH)

    # Ambil pesanan valid
    valid_orders = orders[
        orders["order_id"].isin(targets["order_id"])
    ].copy()

    # Konversi tanggal
    valid_orders["order_purchase_timestamp"] = pd.to_datetime(
        valid_orders["order_purchase_timestamp"],
        errors="coerce"
    )

    valid_orders["order_approved_at"] = pd.to_datetime(
        valid_orders["order_approved_at"],
        errors="coerce"
    )

    # Buat fitur waktu
    valid_orders["purchase_hour"] = (
        valid_orders["order_purchase_timestamp"].dt.hour
    )

    valid_orders["purchase_dayofweek"] = (
        valid_orders["order_purchase_timestamp"].dt.dayofweek
    )

    valid_orders["purchase_month"] = (
        valid_orders["order_purchase_timestamp"].dt.month
    )

    valid_orders["purchase_day"] = (
        valid_orders["order_purchase_timestamp"].dt.day
    )

    valid_orders["approval_duration_hours"] = (
        valid_orders["order_approved_at"]
        - valid_orders["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600

    # Gabungkan lokasi pelanggan
    merged = valid_orders.merge(
        customers[
            ["customer_id", "customer_state"]
        ],
        on="customer_id",
        how="left",
        validate="one_to_one"
    )

    feature_columns = [
        "purchase_hour",
        "purchase_dayofweek",
        "purchase_month",
        "purchase_day",
        "approval_duration_hours"
    ]

    print("=" * 65)
    print("ORDERINSIGHT AI - TIME & CUSTOMER AUDIT")
    print("=" * 65)

    print("\n1. STATISTIK FITUR WAKTU")
    print(
        merged[feature_columns]
        .describe()
        .round(2)
        .to_string()
    )

    print("\n2. MISSING VALUES")
    print(merged[feature_columns + ["customer_state"]].isna().sum())

    print("\n3. DISTRIBUSI CUSTOMER STATE")
    print(
        merged["customer_state"]
        .value_counts()
        .to_string()
    )

    print("\n4. VALIDASI RELASI CUSTOMER")
    print(f"Pesanan valid: {len(valid_orders):,}")
    print(f"Hasil penggabungan: {len(merged):,}")
    print(
        "Customer state kosong:",
        f"{merged['customer_state'].isna().sum():,}"
    )

    print("\nTIME & CUSTOMER AUDIT SELESAI")


if __name__ == "__main__":
    audit_time_customer()
