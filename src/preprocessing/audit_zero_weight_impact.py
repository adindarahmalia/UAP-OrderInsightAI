
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "olist.zip"
TARGET_PATH = PROJECT_ROOT / "data" / "processed" / "target_labels.csv"


def read_csv_from_zip(archive, filename):
    with archive.open(filename) as file:
        return pd.read_csv(file)


def audit_zero_weight_impact():

    with ZipFile(ZIP_PATH, "r") as archive:
        items = read_csv_from_zip(
            archive, "olist_order_items_dataset.csv"
        )
        products = read_csv_from_zip(
            archive, "olist_products_dataset.csv"
        )

    targets = pd.read_csv(TARGET_PATH)

    valid_items = items[
        items["order_id"].isin(targets["order_id"])
    ].copy()

    item_products = valid_items.merge(
        products[["product_id", "product_weight_g"]],
        on="product_id",
        how="left",
        validate="many_to_one"
    )

    zero_weight_items = item_products[
        item_products["product_weight_g"] == 0
    ]

    missing_weight_items = item_products[
        item_products["product_weight_g"].isna()
    ]

    zero_weight_orders = set(zero_weight_items["order_id"])
    missing_weight_orders = set(missing_weight_items["order_id"])

    print("=" * 65)
    print("ORDERINSIGHT AI - ZERO WEIGHT IMPACT AUDIT")
    print("=" * 65)

    print("\n1. DAMPAK PRODUK BERAT NOL")
    print("Baris item berat nol:", len(zero_weight_items))
    print("Pesanan terdampak:", len(zero_weight_orders))

    print("\n2. DAMPAK BERAT KOSONG")
    print("Baris item berat kosong:", len(missing_weight_items))
    print("Pesanan terdampak:", len(missing_weight_orders))

    print("\n3. IRISAN PESANAN")
    print(
        "Pesanan dengan keduanya:",
        len(zero_weight_orders & missing_weight_orders)
    )

    print("\n4. TOTAL PESANAN TERDAMPAK")
    all_affected = zero_weight_orders | missing_weight_orders
    print("Total pesanan unik:", len(all_affected))
    print(
        "Persentase:",
        f"{len(all_affected) / len(targets) * 100:.4f}%"
    )

    print("\n5. DISTRIBUSI TARGET PESANAN TERDAMPAK")

    affected_targets = targets[
        targets["order_id"].isin(all_affected)
    ]

    print(
        affected_targets["target"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nZERO WEIGHT IMPACT AUDIT SELESAI")


if __name__ == "__main__":
    audit_zero_weight_impact()
