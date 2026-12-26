
import pandas as pd

from app.utils.reference_data import load_reference_data
from app.utils.order_features import build_order_item_features


def test_order_integration():
    print("=" * 65)
    print("TEST INTEGRASI DATA OLIST - ORDERINSIGHT AI")
    print("=" * 65)

    # 1. Muat data referensi Olist.
    products, sellers, product_seller = load_reference_data()

    assert not product_seller.empty
    print("[PASS] Data referensi Olist berhasil dimuat.")

    # 2. Ambil dua kombinasi produk-penjual yang valid.
    sample = product_seller.head(2).copy()

    assert len(sample) == 2
    print("[PASS] Dua kombinasi produk dan penjual tersedia.")

    # 3. Simulasikan input dua baris barang.
    items = []

    for _, row in sample.iterrows():
        items.append({
            "product_id": row["product_id"],
            "seller_id": row["seller_id"],
            "price": 100000,
            "freight_value": 10000,
            "product_weight_g": row["product_weight_g"],
            "product_volume_cm3": row["product_volume_cm3"],
            "seller_state": row["seller_state"],
        })

    # 4. Jalankan agregasi.
    result = build_order_item_features(items)

    assert result["item_count"] == 2
    assert result["total_price"] == 200000
    assert result["total_freight"] == 20000

    print("[PASS] Agregasi data barang berhasil.")

    # 5. Pastikan lokasi penjual berasal dari Olist.
    valid_states = set(sample["seller_state"].dropna())

    assert result["seller_state"] in valid_states
    print("[PASS] Lokasi penjual sesuai data Olist.")

    # 6. Pastikan ID produk dan penjual benar-benar valid.
    for item in items:
        valid_pair = product_seller[
            (product_seller["product_id"] == item["product_id"])
            & (product_seller["seller_id"] == item["seller_id"])
        ]

        assert not valid_pair.empty

    print("[PASS] Semua pasangan ID produk dan penjual valid.")

    # 7. Uji pengulangan kombinasi produk-penjual.
    repeated_items = [items[0], items[0]]

    repeated_result = build_order_item_features(repeated_items)

    assert repeated_result["item_count"] == 2
    assert repeated_result["unique_product_count"] == 1
    assert repeated_result["unique_seller_count"] == 1
    assert repeated_result["total_price"] == 200000

    print("[PASS] Produk dan penjual berulang dihitung dengan benar.")

    # 8. Tampilkan ringkasan.
    print("\nRingkasan hasil integrasi:")
    print(f"Jumlah item          : {result['item_count']}")
    print(f"Jumlah produk unik   : {result['unique_product_count']}")
    print(f"Jumlah penjual unik  : {result['unique_seller_count']}")
    print(f"Total harga          : {result['total_price']}")
    print(f"Total ongkir         : {result['total_freight']}")
    print(f"Lokasi penjual       : {result['seller_state']}")

    print("\n" + "=" * 65)
    print("SEMUA PENGUJIAN INTEGRASI BERHASIL")
    print("=" * 65)


if __name__ == "__main__":
    test_order_integration()
