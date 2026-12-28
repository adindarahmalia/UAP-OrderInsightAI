
import pandas as pd


def build_order_item_features(items):
    """
    Mengubah daftar barang menjadi fitur agregat
    dengan definisi yang sama seperti proses training.

    Parameters
    ----------
    items : list[dict]
        Setiap barang berisi:
        product_id, seller_id, price, freight_value,
        product_weight_g, product_volume_cm3, seller_state

    Returns
    -------
    dict
        Delapan fitur agregat dan seller_state.
    """

    if not items:
        raise ValueError("Pesanan harus memiliki minimal satu barang.")

    item_data = pd.DataFrame(items)

    required_columns = [
        "product_id",
        "seller_id",
        "price",
        "freight_value",
        "product_weight_g",
        "product_volume_cm3",
        "seller_state",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in item_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom barang tidak lengkap: {missing_columns}"
        )

    # Validasi nilai harga dan ongkir.
    for column in ["price", "freight_value"]:
        item_data[column] = pd.to_numeric(
            item_data[column],
            errors="coerce",
        )

        if item_data[column].isna().any():
            raise ValueError(
                f"Nilai {column} harus berupa angka."
            )

        if (item_data[column] < 0).any():
            raise ValueError(
                f"Nilai {column} tidak boleh negatif."
            )

    # Pastikan nilai berat dan volume numerik.
    for column in [
        "product_weight_g",
        "product_volume_cm3",
    ]:
        item_data[column] = pd.to_numeric(
            item_data[column],
            errors="coerce",
        )

    # Samakan perlakuan berat nol dengan proses training.
    item_data["product_weight_g"] = (
        item_data["product_weight_g"].replace(0, float("nan"))
    )

    # Agregasi mengikuti build_features.py.
    result = {
        "item_count": int(len(item_data)),
        "total_price": float(item_data["price"].sum()),
        "total_freight": float(
            item_data["freight_value"].sum()
        ),
        "unique_product_count": int(
            item_data["product_id"].nunique()
        ),
        "unique_seller_count": int(
            item_data["seller_id"].nunique()
        ),
        "avg_product_weight_g": (
            float(item_data["product_weight_g"].mean())
            if item_data["product_weight_g"].notna().any()
            else float("nan")
        ),
        "avg_product_volume_cm3": (
            float(item_data["product_volume_cm3"].mean())
            if item_data["product_volume_cm3"].notna().any()
            else float("nan")
        ),
        "seller_state_count": int(
            item_data["seller_state"].nunique()
        ),
    }

    # Modus seller_state dengan tie-break alfabetis.
    seller_states = item_data["seller_state"].dropna()

    if seller_states.empty:
        raise ValueError(
            "Lokasi penjual tidak boleh seluruhnya kosong."
        )

    state_counts = seller_states.value_counts()

    max_count = state_counts.max()

    result["seller_state"] = sorted(
        state_counts[
            state_counts == max_count
        ].index.tolist()
    )[0]

    return result
