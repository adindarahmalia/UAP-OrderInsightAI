
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


# Lokasi proyek
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "olist.zip"


def audit_orders():

    with ZipFile(ZIP_PATH, "r") as archive:
        with archive.open("olist_orders_dataset.csv") as file:
            df = pd.read_csv(file)

    print("=" * 65)
    print("ORDERINSIGHT AI - ORDERS DEEP AUDIT")
    print("=" * 65)

    # 1. Distribusi status pesanan
    print("\n1. DISTRIBUSI STATUS PESANAN")

    status_counts = df["order_status"].value_counts(dropna=False)

    print(status_counts.to_string())

    print("\nPersentase status:")
    print(
        (df["order_status"].value_counts(normalize=True) * 100)
        .round(2)
        .to_string()
    )

    # 2. Missing values berdasarkan status
    print("\n2. MISSING VALUES BERDASARKAN STATUS")

    date_columns = [
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date"
    ]

    missing_by_status = (
        df.groupby("order_status")[date_columns]
        .apply(lambda group: group.isna().sum())
    )

    print(missing_by_status.to_string())

    # 3. Konversi tanggal untuk pemeriksaan
    print("\n3. PEMERIKSAAN VALIDITAS TANGGAL")

    for column in date_columns:
        df[column] = pd.to_datetime(
            df[column],
            errors="coerce"
        )

    approved = df["order_approved_at"]
    estimated = df["order_estimated_delivery_date"]

    invalid_estimate = (
        approved.notna()
        & estimated.notna()
        & (estimated < approved)
    )

    print(
        "Estimasi lebih awal daripada approval:",
        f"{invalid_estimate.sum():,}"
    )

    # 4. Pesanan delivered
    print("\n4. PESANAN DELIVERED")

    delivered = df[df["order_status"] == "delivered"].copy()

    print(f"Jumlah pesanan delivered: {len(delivered):,}")

    print(
        "Approval kosong:",
        f"{delivered['order_approved_at'].isna().sum():,}"
    )

    print(
        "Tanggal delivered kosong:",
        f"{delivered['order_delivered_customer_date'].isna().sum():,}"
    )

    print(
        "Tanggal estimasi kosong:",
        f"{delivered['order_estimated_delivery_date'].isna().sum():,}"
    )


    # 5. Audit irisan masalah pada pesanan delivered
    print("\n5. IRISAN MASALAH DATA DELIVERED")

    approved_missing = delivered["order_approved_at"].isna()

    actual_missing = (
        delivered["order_delivered_customer_date"].isna()
    )

    estimate_before_approval = (
        delivered["order_approved_at"].notna()
        & delivered["order_estimated_delivery_date"].notna()
        & (
            delivered["order_estimated_delivery_date"]
            < delivered["order_approved_at"]
        )
    )

    print(
        "Approval kosong:",
        f"{approved_missing.sum():,}"
    )

    print(
        "Tanggal delivered kosong:",
        f"{actual_missing.sum():,}"
    )

    print(
        "Estimasi lebih awal dari approval:",
        f"{estimate_before_approval.sum():,}"
    )

    print(
        "Approval dan tanggal delivered sama-sama kosong:",
        f"{(approved_missing & actual_missing).sum():,}"
    )

    invalid_any = (
        approved_missing
        | actual_missing
        | estimate_before_approval
    )

    valid_mask = ~invalid_any

    print("\nRINGKASAN PENYARINGAN")

    print(f"Total delivered awal : {len(delivered):,}")
    print(f"Total tidak valid    : {invalid_any.sum():,}")
    print(f"Total kandidat valid : {valid_mask.sum():,}")


    print("\nAUDIT ORDERS SELESAI")


if __name__ == "__main__":
    audit_orders()
