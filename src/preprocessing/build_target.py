
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


# ==========================================
# 1. KONFIGURASI
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "olist.zip"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "target_labels.csv"


# ==========================================
# 2. MEMBACA DATA ORDERS
# ==========================================

def build_target():

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {ZIP_PATH}"
        )

    with ZipFile(ZIP_PATH, "r") as archive:
        with archive.open("olist_orders_dataset.csv") as file:
            df = pd.read_csv(file)

    print("=" * 60)
    print("ORDERINSIGHT AI - TARGET CONSTRUCTION")
    print("=" * 60)

    print(f"Total data awal: {len(df):,}")

    # ==========================================
    # 3. KONVERSI KOLOM TANGGAL
    # ==========================================

    date_columns = [
        "order_approved_at",
        "order_delivered_customer_date",
        "order_estimated_delivery_date"
    ]

    for column in date_columns:
        df[column] = pd.to_datetime(
            df[column],
            errors="coerce"
        )

    # ==========================================
    # 4. SELEKSI PESANAN VALID
    # ==========================================

    valid_mask = (
        (df["order_status"] == "delivered")
        & df["order_approved_at"].notna()
        & df["order_delivered_customer_date"].notna()
        & df["order_estimated_delivery_date"].notna()
        & (
            df["order_estimated_delivery_date"]
            >= df["order_approved_at"]
        )
    )

    valid_orders = df.loc[valid_mask].copy()

    print(f"Pesanan delivered awal: {(df['order_status'] == 'delivered').sum():,}")
    print(f"Pesanan valid: {len(valid_orders):,}")
    print(f"Pesanan dikeluarkan: {len(df) - len(valid_orders):,}")

    # ==========================================
    # 5. MEMBENTUK TARGET
    # ==========================================

    valid_orders["target"] = (
        valid_orders["order_delivered_customer_date"]
        > valid_orders["order_estimated_delivery_date"]
    ).astype("int8")

    valid_orders["target_label"] = (
        valid_orders["target"]
        .map({
            0: "On-time",
            1: "Late"
        })
    )

    # Simpan hanya ID dan label.
    # Tanggal aktual tidak disimpan sebagai fitur.
    target_df = valid_orders[
        ["order_id", "target", "target_label"]
    ].copy()

    # ==========================================
    # 6. VALIDASI HASIL
    # ==========================================

    if target_df["order_id"].duplicated().any():
        raise ValueError("Ditemukan order_id duplikat!")

    if len(target_df) != 96450:
        raise ValueError(
            f"Jumlah data tidak sesuai: {len(target_df):,}. "
            "Periksa kembali aturan seleksi."
        )

    print("\nDISTRIBUSI TARGET")
    print("-" * 40)

    distribution = (
        target_df["target_label"]
        .value_counts()
        .reindex(["On-time", "Late"], fill_value=0)
    )

    percentages = (
        target_df["target_label"]
        .value_counts(normalize=True)
        .reindex(["On-time", "Late"], fill_value=0)
        * 100
    )

    for label in ["On-time", "Late"]:
        print(
            f"{label:10s}: "
            f"{distribution[label]:,} "
            f"({percentages[label]:.2f}%)"
        )

    print(f"\nTotal label: {len(target_df):,}")

    # ==========================================
    # 7. SIMPAN HASIL
    # ==========================================

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    target_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 60)
    print("TARGET CONSTRUCTION BERHASIL")
    print("=" * 60)
    print(f"File tersimpan: {OUTPUT_PATH}")
    print(f"Jumlah baris: {len(target_df):,}")
    print(f"Jumlah kolom: {len(target_df.columns)}")
    print("Kolom:", ", ".join(target_df.columns))


if __name__ == "__main__":
    build_target()
