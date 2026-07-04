import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import joblib
import plotly.graph_objects as go

# 1. KONFIGURASI HALAMAN UTAMA WEB
st.set_page_config(
    page_title="Prediksi Harga Kripto SVR", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. MEMUAT MODEL DAN SCALER (.PKL)
@st.cache_resource
def load_model_artifacts():
    model = joblib.load('model_svr_bitcoin.pkl')
    scaler = joblib.load('scaler_bitcoin.pkl')
    return model, scaler

try:
    model, scaler = load_model_artifacts()
except Exception as e:
    st.error("Gagal memuat file model. Pastikan 'model_svr_bitcoin.pkl' dan 'scaler_bitcoin.pkl' berada di folder yang sama dengan file app.py ini.")

# 3. SIDEBAR (MENU SAMPING APLIKASI)
st.sidebar.title("Menu Aplikasi")
st.sidebar.write("Proyek Akhir Praktikum Data Mining 2026")
st.sidebar.markdown("---")
st.sidebar.write("**Anggota Kelompok:**")
st.sidebar.write("- Karina Ikhwani 312310436")
st.sidebar.write("- Risal Subekti 312310386")


# 4. KONTEN UTAMA HALAMAN WEB
st.title("📈 Aplikasi Prediksi Harga Kripto Menggunakan Support Vector Regression (SVR)")
st.write("Aplikasi ini dirancang untuk memprediksi harga penutupan aset kripto berdasarkan pola historis 30 hari ke belakang menggunakan algoritma Machine Learning SVR.")
st.markdown("---")

# FITUR A: UPLOAD DATASET (.CSV) - SYARAT WAJIB DARI DOSEN
st.subheader("📁 1. Fitur Unggah Dataset Mandiri (.CSV)")
uploaded_file = st.file_uploader("Unggah file dataset historis kamu di sini jika ada:", type=["csv"])

if uploaded_file is not None:
    df_user = pd.read_csv(uploaded_file)
    st.success("Dataset Mandiri Berhasil Diunggah!")
    st.write("Pratinjau Data yang Diunggah (5 Baris Teratas):")
    st.dataframe(df_user.head())
else:
    st.info("Sistem mendeteksi belum ada file .csv yang diunggah. Secara otomatis sistem akan menarik data tren real-time dari Yahoo Finance API di bawah ini:")

# FITUR B: DRAW LIVE DATA & VISUALISASI GRAFIK INTERAKTIF
st.subheader("📊 2. Visualisasi Grafik Tren Penutupan Aktual (30 Hari Terakhir)")

# Menarik data live 30 hari terakhir untuk Bitcoin (BTC-USD) sebagai bahan input prediksi
df_live = yf.download("BTC-USD", period="30d", interval="1d")
if isinstance(df_live.columns, pd.MultiIndex):
    df_live.columns = df_live.columns.droplevel(1)
df_live.reset_index(inplace=True)

# Membuat chart interaktif Plotly
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df_live['Date'], 
    y=df_live['Close'], 
    mode='lines+markers', 
    name='Harga Penutupan Aktual',
    line=dict(color='#00CC96', width=3)
))
fig.update_layout(
    title="Grafik Pergerakan Harga Penutupan Aset Kripto",
    xaxis_title="Tanggal Perdagangan",
    yaxis_title="Harga Aktual (USD)",
    template="plotly_dark"
)
st.plotly_chart(fig, use_container_width=True)

# FITUR C: PROSES PREDIKSI HARI ESOK (TESTING LIVE)
st.subheader("🔮 3. Hasil Estimasi / Prediksi Nilai Harga Hari Besok")
st.write("Klik tombol di bawah ini untuk memerintahkan model SVR membaca tren 30 hari ke belakang dan memperkirakan harga untuk esok hari.")

if st.button("Jalankan Prediksi SVR"):
    with st.spinner("Model SVR sedang menghitung estimasi..."):
        # Mengambil data harga close 30 hari terakhir
        last_30_days = df_live['Close'].values[-30:].reshape(-1, 1)
        
        # Transformasi data sesuai skala model saat training
        last_30_days_scaled = scaler.transform(last_30_days)
        
        # Reshape menjadi bentuk input tunggal (1 baris, 30 fitur)
        X_input = last_30_days_scaled.reshape(1, -1)
        
        # Lakukan prediksi skala
        prediction_scaled = model.predict(X_input)
        
        # Mengembalikan angka prediksi ke bentuk mata uang USD asli
        prediction_actual = scaler.inverse_transform(prediction_scaled.reshape(-1, 1))[0][0]
        
        # Tampilkan metrik hasil prediksi di layar browser
        st.balloons()
        st.metric(
            label="Estimasi Hasil Prediksi Harga Besok (USD)", 
            value=f"${prediction_actual:,.2f}"
        )
        st.success("Prediksi sukses dikeluarkan berdasarkan kalkulasi cerdas model SVR!")