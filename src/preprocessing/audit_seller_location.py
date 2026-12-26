
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "olist.zip"
TARGET_PATH = PROJECT_ROOT / "data" / "processed" / "target_labels.csv"


def read_csv_from_zip(archive, filename):
    with archive.open(filename) as file:
        return pd.read_csv(file)


def audit_seller_location():

    with ZipFile(ZIP_PATH, "r") as archive:
        items = read_csv_from_zip(
            archive, "olist_order_items_dataset.csv"
        )
        sellers = read_csv_from_zip(
            archive, "olist_sellers_dataset.csv"
        )

    targets = pd.read_csv(TARGET_PATH)

    valid_items = items[
        items["order_id"].isin(targets["order_id"])
    ].copy()

    merged = valid_items.merge(
        sellers[["seller_id", "seller_state"]],
        on="seller_id",
        how="left",
        validate="many_to_one"
    )

    print("=" * 65)
    print("ORDERINSIGHT AI - SELLER LOCATION AUDIT")
    print("=" * 65)

    print("\n1. VALIDASI PENGGABUNGAN")
    print(f"Baris item valid       : {len(valid_items):,}")
    print(f"Hasil penggabungan    : {len(merged):,}")
    print(
        "Seller state kosong  :",
        f"{merged['seller_state'].isna().sum():,}"
    )

    print("\n2. DISTRIBUSI SELLER STATE")
    print(
        merged["seller_state"]
        .value_counts()
        .to_string()
    )

    print("\n3. JUMLAH KATEGORI LOKASI")
    print(
        "Jumlah seller state:",
        merged["seller_state"].nunique()
    )

    print("\n4. VALIDASI")
    if (
        len(valid_items) == len(merged)
        and merged["seller_state"].isna().sum() == 0
    ):
        print("BERHASIL: seluruh item memiliki lokasi seller.")
    else:
        print("PERLU PEMERIKSAAN: terdapat data yang tidak cocok.")

    print("\nSELLER LOCATION AUDIT SELESAI")


if __name__ == "__main__":
    audit_seller_location()
