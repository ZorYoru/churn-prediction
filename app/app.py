import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Churn Pelanggan", page_icon="📉")


@st.cache_resource
def load_model():
    path = os.path.join(os.path.dirname(__file__), "..", "models", "churn_lr.joblib")
    return joblib.load(path)


model = load_model()

st.title("Prediksi Churn Pelanggan")
st.write("Masukkan ringkasan perilaku belanja pelanggan, lalu lihat peluang churn-nya.")

with st.sidebar:
    st.header("Asumsi biaya")
    c_fn = st.slider("Biaya pelanggan churn yang lolos (C_FN)", 10, 500, 100, 10)
    c_fp = st.slider("Biaya penawaran retensi (C_FP)", 5, 100, 20, 5)
    threshold = c_fp / (c_fp + c_fn)
    st.write(f"Threshold keputusan: **{threshold:.2f}**")
    st.caption("Threshold = C_FP / (C_FP + C_FN). Angka biaya ini asumsi, bukan data asli.")

col1, col2 = st.columns(2)
frequency = col1.number_input("Jumlah order", min_value=1, value=3, step=1)
monetary = col1.number_input("Total belanja", min_value=1.0, value=800.0)
total_items = col2.number_input("Total barang dibeli", min_value=1, value=400, step=1)
unique_products = col2.number_input("Jumlah produk unik", min_value=1, value=40, step=1)
is_uk = st.checkbox("Pelanggan dari United Kingdom", value=True)

if st.button("Prediksi"):
    row = pd.DataFrame([{
        "Frequency": frequency,
        "Monetary": monetary,
        "AvgOrderValue": monetary / frequency,
        "TotalItems": total_items,
        "UniqueProducts": unique_products,
        "AvgQuantityPerOrder": total_items / frequency,
        "AvgPricePerItem": monetary / total_items,
        "is_UK": int(is_uk),
    }])
    proba = model.predict_proba(row)[0, 1]

    st.metric("Peluang churn", f"{proba:.1%}")
    if proba >= threshold:
        st.warning("Berisiko churn: layak ditawari program retensi.")
    else:
        st.success("Risiko churn rendah: penawaran retensi kemungkinan tidak sepadan biayanya.")

st.caption(
    "Model ini mengenali pelanggan yang sudah tidak aktif berdasarkan pola belanja kumulatif, "
    "bukan peramal masa depan murni."
)