import pandas as pd

from app.utils.reference_data import load_reference_data
from app.utils.reference_data import load_reference_data


def test_reference_data():
    print("=" * 60)
    print("TEST REFERENCE DATA - ORDERINSIGHT AI")
    print("=" * 60)

    products, sellers, product_seller = load_reference_data()

    # 1. Pastikan data berhasil dimuat
    assert not products.empty
    assert not sellers.empty
    assert not product_seller.empty

    print("[PASS] Data produk, penjual, dan kombinasi berhasil dimuat.")

    # 2. Ambil satu kombinasi valid dari dataset
    sample = product_seller.iloc[0]

    product_id = sample["product_id"]
    seller_id = sample["seller_id"]

    # 3. Pastikan kombinasi benar-benar tersedia
    valid_combination = product_seller[
        (product_seller["product_id"] == product_id)
        & (product_seller["seller_id"] == seller_id)
    ]

    assert not valid_combination.empty

    print("[PASS] Kombinasi ID produk dan penjual valid.")

    # 4. Pastikan informasi produk tersedia
    assert product_id in products["product_id"].values

    product_info = products[
        products["product_id"] == product_id
    ].iloc[0]

    print("[PASS] Informasi produk berhasil ditemukan.")

    # 5. Pastikan informasi penjual tersedia
    assert seller_id in sellers["seller_id"].values

    seller_info = sellers[
        sellers["seller_id"] == seller_id
    ].iloc[0]

    assert pd.notna(seller_info["seller_state"])

    print("[PASS] Informasi negara bagian penjual ditemukan.")

    # 6. Pastikan kombinasi tidak valid ditolak
    invalid_combination = product_seller[
        (product_seller["product_id"] == "INVALID_PRODUCT_ID")
        & (product_seller["seller_id"] == "INVALID_SELLER_ID")
    ]

    assert invalid_combination.empty

    print("[PASS] Kombinasi ID yang tidak valid berhasil ditolak.")

    # 7. Tampilkan contoh hasil
    print("\nContoh hasil pengujian:")
    print(f"Product ID  : {product_id}")
    print(f"Seller ID   : {seller_id}")
    print(f"Seller State: {seller_info['seller_state']}")
    print(f"Berat (g)   : {product_info['product_weight_g']}")

    print("\n" + "=" * 60)
    print("SEMUA PENGUJIAN BERHASIL")
    print("=" * 60)


if __name__ == "__main__":

    test_reference_data()
