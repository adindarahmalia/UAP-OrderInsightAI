
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


# ==========================================
# 1. KONFIGURASI LOKASI
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "olist.zip"

REPORT_DIR = PROJECT_ROOT / "results" / "reports"
REPORT_PATH = REPORT_DIR / "dataset_audit.txt"


# ==========================================
# 2. FUNGSI AUDIT DATASET
# ==========================================

def audit_dataset():

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {ZIP_PATH}"
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = []

    report.append("ORDERINSIGHT AI - DATASET AUDIT")
    report.append("=" * 60)
    report.append(f"Dataset: {ZIP_PATH.name}")
    report.append("")

    with ZipFile(ZIP_PATH, "r") as archive:

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        report.append(f"Jumlah file CSV: {len(csv_files)}")
        report.append("")

        for file_name in csv_files:

            report.append("=" * 60)
            report.append(f"FILE: {file_name}")
            report.append("=" * 60)

            with archive.open(file_name) as file:
                df = pd.read_csv(file)

            rows, columns = df.shape

            report.append(f"Jumlah baris       : {rows:,}")
            report.append(f"Jumlah kolom       : {columns}")
            report.append(
                f"Duplikasi baris    : {df.duplicated().sum():,}"
            )

            report.append("")
            report.append("DAFTAR KOLOM DAN TIPE DATA:")

            for column, dtype in df.dtypes.items():
                report.append(f"- {column}: {dtype}")

            report.append("")
            report.append("MISSING VALUES:")

            missing = df.isna().sum()
            missing = missing[missing > 0]

            if missing.empty:
                report.append("Tidak ada missing values.")
            else:
                for column, count in missing.items():
                    percentage = count / len(df) * 100
                    report.append(
                        f"- {column}: {count:,} "
                        f"({percentage:.2f}%)"
                    )

            report.append("")

            print(
                f"Berhasil audit: {file_name} "
                f"({rows:,} baris x {columns} kolom)"
            )

            del df

    report_text = "\n".join(report)

    REPORT_PATH.write_text(
        report_text,
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("AUDIT DATASET SELESAI")
    print("=" * 60)
    print(f"Jumlah file CSV: {len(csv_files)}")
    print(f"Laporan tersimpan di: {REPORT_PATH}")


# ==========================================
# 3. EKSEKUSI PROGRAM
# ==========================================

if __name__ == "__main__":
    audit_dataset()
