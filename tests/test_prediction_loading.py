
from app.utils.prediction import load_mlp, load_tabnet


def test_prediction_loading():
    print("=" * 60)
    print("TEST MODEL LOADING - ORDERINSIGHT AI")
    print("=" * 60)

    # 1. Memuat MLP dan preprocessornya.
    mlp, mlp_preprocessor, device = load_mlp()

    assert mlp is not None
    assert mlp_preprocessor is not None
    assert not mlp.training

    print("[PASS] Model MLP berhasil dimuat.")
    print(f"[INFO] Device MLP: {device}")
    print("[PASS] Preprocessor MLP berhasil dimuat.")
    print("[PASS] MLP berada dalam mode evaluasi.")

    # 2. Memuat TabNet dan preprocessornya.
    tabnet, tabnet_preprocessor = load_tabnet()

    assert tabnet is not None
    assert tabnet_preprocessor is not None

    print("[PASS] Model TabNet berhasil dimuat.")
    print("[PASS] Preprocessor TabNet berhasil dimuat.")

    # 3. Periksa jumlah fitur model.
    assert mlp.network[0].in_features == 62
    assert tabnet.input_dim == 15

    print("[PASS] Dimensi input MLP dan TabNet sesuai.")

    print("\n" + "=" * 60)
    print("SEMUA PENGUJIAN PEMUATAN MODEL BERHASIL")
    print("=" * 60)


if __name__ == "__main__":
    test_prediction_loading()
