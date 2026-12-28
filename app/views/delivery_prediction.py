
import streamlit as st
import pandas as pd
from datetime import date, time, datetime

from app.utils.reference_data import load_customer_states
from app.utils.reference_data import load_reference_data
from app.utils.order_features import build_order_item_features

from app.utils.prediction import (
    load_mlp,
    load_tabnet,
    predict_mlp,
    predict_tabnet,
)

@st.cache_data
def get_reference_data():
    return load_reference_data()

@st.cache_resource
def get_mlp_model():
    return load_mlp()


@st.cache_resource
def get_tabnet_model():
    return load_tabnet()


def render_delivery_prediction():
    products, sellers, product_seller = get_reference_data()

    # ==================================================
    # STATUS MODEL
    # ==================================================

    with st.container(border=True):
        st.markdown("**Status Model Prediksi**")

        status_col1, status_col2 = st.columns(2)

        mlp_model = None
        mlp_preprocessor = None
        mlp_device = None

        tabnet_model = None
        tabnet_preprocessor = None

        with status_col1:
            try:
                mlp_model, mlp_preprocessor, mlp_device = get_mlp_model()
                st.success(f"MLP Aktif · {mlp_device}")
            except Exception as error:
                st.error(f"MLP gagal dimuat: {error}")

        with status_col2:
            try:
                tabnet_model, tabnet_preprocessor = get_tabnet_model()
                st.success("TabNet Aktif")
            except Exception as error:
                st.error(f"TabNet gagal dimuat: {error}")

        st.caption(
            f"Referensi dataset: {len(products):,} produk · "
            f"{len(sellers):,} seller · "
            f"{len(product_seller):,} kombinasi produk-seller"
        )

    # ==================================================
    # HEADER DELIVERY PREDICTION
    # ==================================================

    st.markdown(
        """
        <div class="oi-prediction-hero">
            <h1>Delivery Prediction</h1>
            <p>
                Analisis potensi keterlambatan pengiriman
                berdasarkan informasi pesanan e-commerce.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Lengkapi informasi pesanan di bawah ini "
        "untuk menjalankan prediksi menggunakan model Machine Learning."
    )

    st.divider()



    # ==================================================
    # 1. INFORMASI WAKTU PESANAN
    # ==================================================

    st.markdown(
        '<div class="oi-prediction-section">1. Informasi Waktu Pesanan</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):

        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown("**Waktu Pembelian**")

            purchase_date = st.date_input(
                "Tanggal pembelian",
                value=date(2017, 1, 1),
                key="purchase_date",
            )

            purchase_time = st.time_input(
                "Jam pembelian",
                value=time(10, 0),
                key="purchase_time",
            )

        with col2:
            st.markdown("**Waktu Persetujuan**")

            approval_date = st.date_input(
                "Tanggal persetujuan",
                value=date(2017, 1, 1),
                key="approval_date",
            )

            approval_time = st.time_input(
                "Jam persetujuan",
                value=time(10, 30),
                key="approval_time",
            )

    purchase_datetime = datetime.combine(
        purchase_date,
        purchase_time,
    )

    approval_datetime = datetime.combine(
        approval_date,
        approval_time,
    )

    st.write("")


    
    # ==================================================
    # 2. INFORMASI PELANGGAN
    # ==================================================

    st.markdown(
        '<div class="oi-prediction-section">2. Informasi Pelanggan</div>',
        unsafe_allow_html=True,
    )

    customer_states = load_customer_states()

    with st.container(border=True):

        st.markdown("**Wilayah Pelanggan**")

        customer_state = st.selectbox(
            "Pilih state pelanggan",
            options=customer_states,
            index=None,
            placeholder="Pilih kode state pelanggan...",
            key="customer_state",
        )

        st.caption(
            "Pilihan state diambil dari 27 kode wilayah "
            "yang tersedia pada dataset Olist."
        )

    st.write("")

    # ==================================================
    # 3. INFORMASI BARANG PESANAN
    # ==================================================

    st.subheader("3. Informasi Barang Pesanan")

    # Jumlah item disimpan agar tidak kembali ke satu
    # setiap kali Streamlit melakukan rerun.
    if "item_count" not in st.session_state:
        st.session_state.item_count = 1

    product_options = sorted(
        product_seller["product_id"].unique().tolist()
    )

    order_items = []

    for i in range(st.session_state.item_count):

        item_number = i + 1

        with st.container(border=True):

            st.markdown(
                f'<div class="oi-item-heading">📦 Item {item_number}</div>',
                unsafe_allow_html=True,
            )

            product_key = f"product_{item_number}"
            seller_key = f"seller_{item_number}"

            selected_product = st.selectbox(
                "Pilih produk",
                options=product_options,
                key=product_key,
            )

        # Seller hanya berasal dari kombinasi produk terpilih.
        available_sellers = (
            product_seller.loc[
                product_seller["product_id"] == selected_product,
                "seller_id",
            ]
            .drop_duplicates()
            .sort_values()
            .tolist()
        )

        # Pastikan seller tetap valid ketika produk berubah.
        if (
            seller_key not in st.session_state
            or st.session_state[seller_key] not in available_sellers
        ):
            st.session_state[seller_key] = available_sellers[0]

        selected_seller = st.selectbox(
            "Pilih seller",
            options=available_sellers,
            key=seller_key,
        )

        # Ambil atribut produk dan seller secara otomatis.
        selected_item = product_seller.loc[
            (product_seller["product_id"] == selected_product)
            & (product_seller["seller_id"] == selected_seller)
        ].iloc[0]

        st.markdown("**Informasi otomatis dari dataset Olist**")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Berat Produk",
                (
                    f"{selected_item['product_weight_g']:.0f} gram"
                    if pd.notna(selected_item["product_weight_g"])
                    else "Tidak tersedia"
                ),
            )

        with col2:
            st.metric(
                "Volume Produk",
                (
                    f"{selected_item['product_volume_cm3']:.0f} cm³"
                    if pd.notna(selected_item["product_volume_cm3"])
                    else "Tidak tersedia"
                ),
            )

        with col3:
            st.metric(
                "State Seller",
                selected_item["seller_state"],
            )

        col_price, col_freight = st.columns(2)

        with col_price:
            item_price = st.number_input(
                "Harga barang (R$)",
                min_value=0.0,
                value=100.0,
                step=1.0,
                key=f"price_{item_number}",
            )

        with col_freight:
            item_freight = st.number_input(
                "Ongkos kirim (R$)",
                min_value=0.0,
                value=15.0,
                step=1.0,
                key=f"freight_{item_number}",
            )

        # Simpan informasi setiap item untuk agregasi nanti.
        order_items.append({
            "product_id": selected_product,
            "seller_id": selected_seller,
            "price": item_price,
            "freight_value": item_freight,
            "product_weight_g": selected_item["product_weight_g"],
            "product_volume_cm3": selected_item["product_volume_cm3"],
            "seller_state": selected_item["seller_state"],
        })

        st.divider()

    # Tombol tambah dan hapus item.
    col_add, col_remove = st.columns(2)

    with col_add:
        if st.button(
            "➕ Tambah Barang",
            disabled=st.session_state.item_count >= 10,
            use_container_width=True,
        ):
            st.session_state.item_count += 1
            st.rerun()

    with col_remove:
        if st.button(
            "➖ Hapus Barang Terakhir",
            disabled=st.session_state.item_count <= 1,
            use_container_width=True,
        ):
            last_item = st.session_state.item_count

            for key in [
                f"product_{last_item}",
                f"seller_{last_item}",
                f"price_{last_item}",
                f"freight_{last_item}",
            ]:
                st.session_state.pop(key, None)

            st.session_state.item_count -= 1
            st.rerun()

    
    
    # ==================================================
    # 4. RINGKASAN AGREGASI BARANG PESANAN
    # ==================================================

    st.markdown(
        '<div class="oi-prediction-section">4. Ringkasan Barang Pesanan</div>',
        unsafe_allow_html=True,
    )

    aggregated_features = build_order_item_features(order_items)

    st.caption("Ringkasan hasil penggabungan seluruh barang pesanan.")

    summary_col1, summary_col2, summary_col3 = st.columns(3)

    with summary_col1:
        st.metric(
            "Jumlah Item",
            aggregated_features["item_count"],
        )
        st.metric(
            "Total Harga",
            f"R$ {aggregated_features['total_price']:,.2f}",
        )

    with summary_col2:
        st.metric(
            "Total Ongkos Kirim",
            f"R$ {aggregated_features['total_freight']:,.2f}",
        )
        st.metric(
            "Jumlah Produk Unik",
            aggregated_features["unique_product_count"],
        )

    with summary_col3:
        st.metric(
            "Jumlah Seller Unik",
            aggregated_features["unique_seller_count"],
        )
        st.metric(
            "Jumlah State Seller",
            aggregated_features["seller_state_count"],
        )

    with st.expander("Lihat seluruh hasil agregasi"):
        st.json(aggregated_features)

    st.write("")


    # ==================================================
    # 2. VALIDASI WAKTU
    # ==================================================

    if approval_datetime < purchase_datetime:

        st.error(
            "Waktu persetujuan tidak boleh lebih awal "
            "daripada waktu pembelian."
        )

    else:

        approval_duration_hours = (
            approval_datetime - purchase_datetime
        ).total_seconds() / 3600

        st.success("Informasi waktu pesanan valid.")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Durasi Persetujuan",
                f"{approval_duration_hours:.2f} jam",
            )

        with col2:
            st.metric(
                "Jam Pembelian",
                purchase_datetime.strftime("%H:%M"),
            )

        # Fitur kalender yang akan digunakan model.
        purchase_features = {
            "purchase_hour": purchase_datetime.hour,
            "purchase_dayofweek": purchase_datetime.weekday(),
            "purchase_month": purchase_datetime.month,
            "purchase_day": purchase_datetime.day,
            "approval_duration_hours": approval_duration_hours,
        }

        with st.expander("Lihat hasil ekstraksi fitur waktu"):
            st.json(purchase_features)

                    # ==================================================
        # 5. PENGGABUNGAN 15 FITUR MODEL
        # ==================================================

        st.markdown(
            '<div class="oi-prediction-section">5. Data Fitur untuk Model</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            "Berikut merupakan 15 fitur yang disiapkan sebagai input "
            "untuk proses prediksi keterlambatan pengiriman."
        )

       
        if customer_state is None:
            st.warning(
                "Silakan pilih state pelanggan terlebih dahulu."
            )

        else:
            input_features = {
                "purchase_hour": purchase_features["purchase_hour"],
                "purchase_dayofweek": purchase_features["purchase_dayofweek"],
                "purchase_month": purchase_features["purchase_month"],
                "purchase_day": purchase_features["purchase_day"],
                "approval_duration_hours": purchase_features["approval_duration_hours"],
                "item_count": aggregated_features["item_count"],
                "total_price": aggregated_features["total_price"],
                "total_freight": aggregated_features["total_freight"],
                "unique_product_count": aggregated_features["unique_product_count"],
                "unique_seller_count": aggregated_features["unique_seller_count"],
                "avg_product_weight_g": aggregated_features["avg_product_weight_g"],
                "avg_product_volume_cm3": aggregated_features["avg_product_volume_cm3"],
                "seller_state_count": aggregated_features["seller_state_count"],
                "customer_state": customer_state,
                "seller_state": aggregated_features["seller_state"],
            }

            feature_order = [
                "purchase_hour",
                "purchase_dayofweek",
                "purchase_month",
                "purchase_day",
                "approval_duration_hours",
                "item_count",
                "total_price",
                "total_freight",
                "unique_product_count",
                "unique_seller_count",
                "avg_product_weight_g",
                "avg_product_volume_cm3",
                "seller_state_count",
                "customer_state",
                "seller_state",
            ]

            input_df = pd.DataFrame(
                [input_features],
                columns=feature_order,
            )

            with st.container(border=True):

                st.success(
                    f"Berhasil membentuk {len(feature_order)} fitur pesanan."
                )

                st.markdown("**Preview Data Input Model**")

                st.dataframe(
                    input_df,
                    use_container_width=True,
                    hide_index=True,
                )

            
            st.markdown(
                '<div class="oi-prediction-section">6. Pilihan Model Prediksi</div>',
                unsafe_allow_html=True,
            )

            with st.container(border=True):

                st.markdown("**Tentukan model yang akan digunakan**")

                selected_model = st.radio(
                    "Pilih model prediksi:",
                    options=[
                        "TabNet",
                        "MLP",
                        "Bandingkan Kedua Model",
                    ],
                    index=0,
                    key="selected_model",
                )

                if selected_model == "TabNet":
                    st.info(
                        "TabNet merupakan model utama dalam penelitian ini."
                    )

                elif selected_model == "MLP":
                    st.info(
                        "MLP digunakan sebagai model alternatif "
                        "untuk memprediksi pesanan."
                    )

                else:
                    st.info(
                        "TabNet dan MLP akan memprediksi pesanan "
                        "yang sama untuk dibandingkan."
                    )

            st.write("")
            st.divider()


            if st.button(
                "Prediksi Keterlambatan",
                type="primary",
                use_container_width=True,
            ):
                try:
                    results = []

                    if selected_model in [
                        "TabNet",
                        "Bandingkan Kedua Model",
                    ]:
                        if tabnet_model is None or tabnet_preprocessor is None:
                            raise RuntimeError(
                                "Model TabNet belum berhasil dimuat."
                            )

                        tabnet_result = predict_tabnet(
                            tabnet_model,
                            tabnet_preprocessor,
                            input_features,
                        )
                        results.append(tabnet_result)

                    if selected_model in [
                        "MLP",
                        "Bandingkan Kedua Model",
                    ]:
                        if mlp_model is None or mlp_preprocessor is None or mlp_device is None:
                            raise RuntimeError(
                                "Model MLP belum berhasil dimuat."
                            )

                        mlp_result = predict_mlp(
                            mlp_model,
                            mlp_preprocessor,
                            mlp_device,
                            input_features,
                        )
                        results.append(mlp_result)

                    
                    st.subheader("7. Hasil Prediksi")

                    result_columns = st.columns(len(results))

                    
                    for column, result in zip(
                        result_columns,
                        results,
                    ):
                        with column:
                            with st.container(border=True):

                                st.markdown(
                                    f"### {result['model']}"
                                )

                                probability = result["probability"]

                                # Status prediksi
                                if result["prediction"] == 1:
                                    st.error("Berpotensi Terlambat")
                                else:
                                    st.success("Berpotensi Tepat Waktu")

                                st.markdown("**Probabilitas Keterlambatan**")

                                st.markdown(
                                    f"""
                                    <div class="oi-result-probability">
                                        {probability * 100:.2f}%
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )

                                st.progress(
                                    min(max(probability, 0.0), 1.0),
                                    text="Tingkat probabilitas keterlambatan",
                                )

                                # Kategori risiko — threshold tetap
                                if probability < 0.30:
                                    risk_label = "Rendah"
                                    risk_message = (
                                        "Probabilitas keterlambatan relatif rendah."
                                    )
                                elif probability < 0.60:
                                    risk_label = "Sedang"
                                    risk_message = (
                                        "Perlu memperhatikan potensi keterlambatan."
                                    )
                                else:
                                    risk_label = "Tinggi"
                                    risk_message = (
                                        "Potensi keterlambatan relatif tinggi."
                                    )

                                st.markdown(
                                    f"**Tingkat Risiko: {risk_label}**"
                                )

                                st.caption(risk_message)

                                st.caption(
                                    f"Threshold klasifikasi: "
                                    f"{result['threshold']:.2f}"
                                )



                except Exception as error:
                    st.error(
                        f"Prediksi gagal dijalankan: {error}"
                    )

