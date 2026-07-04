# Proyek_DataMining_SVR

# 📈 Proyek Akhir Praktikum Data Mining 2026

Aplikasi Web Prediksi Harga Kripto menggunakan algoritma **Support Vector Regression (SVR)** dengan **Kernel RBF**.

## 👥 Anggota Kelompok
* **Karina Ikhwani 312310436**
* **Risal Subekti 312310386**

## 📊 Detail Dataset & Metodologi
* **Sumber Data:** Yahoo Finance API (Data historis gabungan BTC-USD dan ETH-USD)
* **Total Jumlah Data:** 7.401 baris (Lolos kriteria minimal > 5.000 baris)
* **Pembagian Data (Data Splitting):** 80% Training Data (5.896 baris) & 20% Testing Data (1.475 baris)
* **Metode Sliding Window:** Menggunakan histori 30 hari ke belakang untuk memprediksi harga 1 hari ke depan.

## 📉 Performa & Evaluasi Model SVR
Berdasarkan hasil pengujian pada data uji (*Testing Data*), model SVR menghasilkan tingkat kesalahan (*error rate*) sebesar:
* **MAE (Mean Absolute Error):** 5,653.83 USD
* **RMSE (Root Mean Squared Error):** 5,663.87 USD

## 🚀 Cara Menjalankan Aplikasi Secara Lokal
1. Download atau Clone repository ini.
2. pip install streamlit yfinance pandas numpy scikit-learn joblib plotly
3. streamlit run app.py
4. Buka Command Prompt / Terminal, lalu arahkan ke folder utama:
   ```bash
   cd Proyek_DataMining_SVR/"Pratikum Data Mining"
