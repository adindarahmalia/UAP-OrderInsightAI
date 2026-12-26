
import math
import pandas as pd

from app.utils.order_features import build_order_item_features


def test_order_features():
    print("=" * 60)
    print("TEST ORDER ITEM FEATURES - ORDERINSIGHT AI")
    print("=" * 60)

    # Data simulasi: produk dan penjual.
    items = [
        {
            "product_id": "PRODUCT_A",
            "seller_id": "SELLER_1",
            "price": 100000,
            "freight_value": 10000,
            "product_weight_g": 500,
            "product_volume_cm3": 1000,
            "seller_state": "SP",
        },
        {
            "product_id": "PRODUCT_B",
            "seller_id": "SELLER_2",
            "price": 150000,
            "freight_value": 15000,
            "product_weight_g": 1000,
            "product_volume_cm3": 2000,
            "seller_state": "RJ",
        },
        {
            "product_id": "PRODUCT_A",
            "seller_id": "SELLER_1",
            "price": 50000,
            "freight_value": 5000,
            "product_weight_g": 500,
            "product_volume_cm3": 1000,
            "seller_state": "SP",
        },
    ]

    result = build_order_item_features(items)

    # 1. Jumlah item.
    assert result["item_count"] == 3
    print("[PASS] Jumlah item benar.")

    # 2. Jumlah produk unik.
    assert result["unique_product_count"] == 2
    print("[PASS] Jumlah produk unik benar.")

    # 3. Jumlah penjual unik.
    assert result["unique_seller_count"] == 2
    print("[PASS] Jumlah penjual unik benar.")

    # 4. Total harga.
    assert result["total_price"] == 300000
    print("[PASS] Total harga benar.")

    # 5. Total ongkir.
    assert result["total_freight"] == 30000
    print("[PASS] Total ongkir benar.")

    # 6. Rata-rata berat.
    assert result["avg_product_weight_g"] == 2000 / 3
    print("[PASS] Rata-rata berat benar.")

    # 7. Rata-rata volume.
    assert result["avg_product_volume_cm3"] == 4000 / 3
    print("[PASS] Rata-rata volume benar.")

    # 8. Jumlah lokasi penjual unik.
    assert result["seller_state_count"] == 2
    print("[PASS] Jumlah lokasi penjual unik benar.")

    # 9. Modus lokasi penjual.
    assert result["seller_state"] == "SP"
    print("[PASS] Modus lokasi penjual benar.")

    # 10. Tie-break alfabetis.
    tie_items = [
        {**items[0], "seller_state": "RJ"},
        {**items[1], "seller_state": "SP"},
    ]

    tie_result = build_order_item_features(tie_items)

    assert tie_result["seller_state"] == "RJ"
    print("[PASS] Tie-break lokasi penjual berdasarkan alfabet.")

    # 11. Data berat dan volume kosong.
    missing_items = [
        {
            **items[0],
            "product_weight_g": float("nan"),
            "product_volume_cm3": float("nan"),
        }
    ]

    missing_result = build_order_item_features(missing_items)

    assert math.isnan(missing_result["avg_product_weight_g"])
    assert math.isnan(missing_result["avg_product_volume_cm3"])
    print("[PASS] Missing value berat dan volume ditangani.")

    # 12. Pesanan kosong harus ditolak.
    try:
        build_order_item_features([])
        raise AssertionError("Pesanan kosong seharusnya ditolak.")
    except ValueError:
        print("[PASS] Pesanan kosong berhasil ditolak.")

    print("\n" + "=" * 60)
    print("SEMUA PENGUJIAN BERHASIL")
    print("=" * 60)


if __name__ == "__main__":
    test_order_features()
