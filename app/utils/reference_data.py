
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "olist.zip"


def load_reference_data():
    """
    Memuat data referensi produk, penjual, dan kombinasi
    produk-penjual yang valid dari dataset Olist.
    """

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {ZIP_PATH}"
        )

    with ZipFile(ZIP_PATH, "r") as archive:

        products = pd.read_csv(
            archive.open("olist_products_dataset.csv"),
            usecols=[
                "product_id",
                "product_weight_g",
                "product_length_cm",
                "product_height_cm",
                "product_width_cm",
            ],
        )

        sellers = pd.read_csv(
            archive.open("olist_sellers_dataset.csv"),
            usecols=[
                "seller_id",
                "seller_state",
            ],
        )

        order_items = pd.read_csv(
            archive.open("olist_order_items_dataset.csv"),
            usecols=[
                "product_id",
                "seller_id",
            ],
        )

    # Konsisten dengan feature engineering saat training:
    # berat 0 gram dianggap sebagai missing value.
    products["product_weight_g"] = (
        products["product_weight_g"].replace(0, float("nan"))
    )

    # Menggabungkan informasi produk dan penjual.
    product_seller = (
        order_items
        .drop_duplicates()
        .merge(
            products,
            on="product_id",
            how="inner",
            validate="many_to_one",
        )
        .merge(
            sellers,
            on="seller_id",
            how="inner",
            validate="many_to_one",
        )
    )

    # Menghitung volume produk.
    product_seller["product_volume_cm3"] = (
        product_seller["product_length_cm"]
        * product_seller["product_height_cm"]
        * product_seller["product_width_cm"]
    )

    # Menghapus kombinasi yang tidak memiliki ID valid.
    product_seller = product_seller.dropna(
        subset=["product_id", "seller_id", "seller_state"]
    )

    return products, sellers, product_seller


def load_customer_states():
    """
    Memuat daftar unik customer_state dari dataset Olist.
    """

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {ZIP_PATH}"
        )

    with ZipFile(ZIP_PATH, "r") as archive:

        customers = pd.read_csv(
            archive.open("olist_customers_dataset.csv"),
            usecols=["customer_state"],
        )

    customer_states = sorted(
        customers["customer_state"]
        .dropna()
        .unique()
        .tolist()
    )

    return customer_states



if __name__ == "__main__":
    products, sellers, product_seller = load_reference_data()

    print("=" * 60)
    print("ORDERINSIGHT AI - REFERENCE DATA")
    print("=" * 60)

    print(f"Jumlah produk       : {len(products):,}")
    print(f"Jumlah penjual      : {len(sellers):,}")
    print(f"Kombinasi valid     : {len(product_seller):,}")

    print("\nContoh data kombinasi produk dan penjual:")
    print(product_seller.head())

    print("\nMissing values:")
    print(
        product_seller[
            [
                "product_weight_g",
                "product_volume_cm3",
            ]
        ].isna().sum()
    )
