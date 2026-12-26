
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "olist.zip"
TARGET_PATH = PROJECT_ROOT / "data" / "processed" / "target_labels.csv"


def read_csv_from_zip(archive, filename):
    with archive.open(filename) as file:
        return pd.read_csv(file)


def audit_relationships():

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

    targets = pd.read_csv(TARGET_PATH)

    valid_order_ids = set(targets["order_id"])

    # Ambil item yang termasuk dalam pesanan valid
    valid_items = items[
        items["order_id"].isin(valid_order_ids)
    ].copy()

    # Audit hubungan order
    item_order_ids = set(items["order_id"])
    order_ids = set(orders["order_id"])

    unmatched_orders = item_order_ids - order_ids

    # Audit hubungan product dan seller
    product_ids = set(products["product_id"])
    seller_ids = set(sellers["seller_id"])

    unmatched_products = (
        set(valid_items["product_id"]) - product_ids
    )

    unmatched_sellers = (
        set(valid_items["seller_id"]) - seller_ids
    )

    # Jumlah item per pesanan valid
    items_per_order = (
        valid_items.groupby("order_id")
        .size()
    )

    print("=" * 60)
    print("ORDERINSIGHT AI - RELATIONSHIP AUDIT")
    print("=" * 60)

    print("\n1. RELASI ORDER")
    print(f"Order pada tabel Orders: {orders['order_id'].nunique():,}")
    print(f"Order pada tabel Items: {len(item_order_ids):,}")
    print(f"Order Items tanpa pasangan Orders: {len(unmatched_orders):,}")

    print("\n2. ITEM PADA PESANAN VALID")
    print(f"Pesanan valid: {len(valid_order_ids):,}")
    print(f"Baris item: {len(valid_items):,}")
    print(f"Pesanan tanpa item: {len(valid_order_ids - set(valid_items['order_id'])):,}")
    print(f"Rata-rata item per pesanan: {items_per_order.mean():.2f}")
    print(f"Minimum item: {items_per_order.min()}")
    print(f"Maksimum item: {items_per_order.max()}")

    print("\n3. RELASI PRODUCT")
    print(f"Product pada tabel Products: {len(product_ids):,}")
    print(f"Product tidak ditemukan: {len(unmatched_products):,}")

    print("\n4. RELASI SELLER")
    print(f"Seller pada tabel Sellers: {len(seller_ids):,}")
    print(f"Seller tidak ditemukan: {len(unmatched_sellers):,}")

    print("\nRELATIONSHIP AUDIT SELESAI")


if __name__ == "__main__":
    audit_relationships()
