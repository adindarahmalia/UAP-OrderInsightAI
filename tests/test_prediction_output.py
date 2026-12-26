
import math

from app.utils.prediction import (
    load_mlp,
    load_tabnet,
    predict_mlp,
    predict_tabnet,
)


def test_prediction_output():
    print("=" * 65)
    print("TEST PREDICTION OUTPUT - ORDERINSIGHT AI")
    print("=" * 65)

    # 1. Contoh input simulasi.
    features = {
        "purchase_hour": 14,
        "purchase_dayofweek": 2,
        "purchase_month": 6,
        "purchase_day": 15,
        "approval_duration_hours": 2.5,
        "item_count": 2,
        "total_price": 250000.0,
        "total_freight": 30000.0,
        "unique_product_count": 2,
        "unique_seller_count": 1,
        "avg_product_weight_g": 750.0,
        "avg_product_volume_cm3": 1500.0,
        "seller_state_count": 1,
        "customer_state": "SP",
        "seller_state": "SP",
    }

    assert len(features) == 15
    print("[PASS] Input memiliki 15 fitur.")

    # 2. Muat MLP.
    mlp, mlp_preprocessor, device = load_mlp()

    # 3. Prediksi MLP.
    mlp_result = predict_mlp(
        mlp,
        mlp_preprocessor,
        device,
        features,
    )

    assert 0 <= mlp_result["probability"] <= 1
    assert mlp_result["threshold"] == 0.68
    assert mlp_result["prediction"] in [0, 1]

    print("[PASS] Prediksi MLP berhasil.")
    print(f"[INFO] Probabilitas MLP: {mlp_result['probability']:.4f}")
    print(f"[INFO] Label MLP: {mlp_result['label']}")

    # 4. Muat TabNet.
    tabnet, tabnet_preprocessor = load_tabnet()

    # 5. Prediksi TabNet.
    tabnet_result = predict_tabnet(
        tabnet,
        tabnet_preprocessor,
        features,
    )

    assert 0 <= tabnet_result["probability"] <= 1
    assert tabnet_result["threshold"] == 0.62
    assert tabnet_result["prediction"] in [0, 1]

    print("[PASS] Prediksi TabNet berhasil.")
    print(f"[INFO] Probabilitas TabNet: {tabnet_result['probability']:.4f}")
    print(f"[INFO] Label TabNet: {tabnet_result['label']}")

    # 6. Pastikan label konsisten dengan threshold.
    for result in [mlp_result, tabnet_result]:
        expected_prediction = int(
            result["probability"] >= result["threshold"]
        )

        assert result["prediction"] == expected_prediction

    print("[PASS] Threshold dan label prediksi konsisten.")

    print("\n" + "=" * 65)
    print("SEMUA PENGUJIAN PREDIKSI BERHASIL")
    print("=" * 65)


if __name__ == "__main__":
    test_prediction_output()
