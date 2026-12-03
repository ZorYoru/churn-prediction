# Prediksi Churn Pelanggan

Proyek data science untuk memprediksi pelanggan e-commerce yang berisiko churn, lengkap dengan analisis biaya keputusan dan demo Streamlit.

## Data
- Dataset: `customer_features` (Mendeley Data, April 2026), 5.878 pelanggan, 17 kolom.
- Fitur berupa ringkasan perilaku belanja per pelanggan (frekuensi, total belanja, jumlah barang, dll).
- Target: `ChurnLabel` (0 = aktif, 1 = churn). Tingkat churn 44,5%.
- Sumber: Hagag, Ahmed (2026). *customer_features*. Mendeley Data, V1. DOI: [10.17632/krt74v58kt.1](https://doi.org/10.17632/krt74v58kt.1). Lisensi CC BY 4.0.
- Menurut deskripsi penyusunnya, data ini adalah hasil agregasi dari log transaksi (diadaptasi dari UCI Online Retail) dan ulasan (dari Kaggle Women's E-Commerce Reviews). Definisi detail label churn tidak dijelaskan di halaman dataset.

## Temuan penting: data leakage
- `Recency` bocor: pohon keputusan sedalam 2 level dengan fitur ini saja menghasilkan ROC-AUC 0,993, sehingga fitur ini dibuang.
- `AccountAgeDays` (dibuat dari tanggal order pertama) ternyata identik dengan `Recency` untuk pelanggan yang hanya order sekali (27,6% data). Setelah dibuang, ROC-AUC Random Forest turun dari 0,926 ke 0,790.
- Kolom duplikat atau turunan (`LastOrderDate`, `CustomerLifespanDays`, `JoinDate`, `TotalOrders`, `Region`) juga dibuang.

## Hasil model (5-fold cross-validation di data training)
| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression | 0,825 ± 0,013 | 0,768 ± 0,019 |
| Random Forest (diregulasi) | 0,822 ± 0,012 | 0,766 ± 0,014 |
| XGBoost | 0,816 ± 0,012 | 0,759 ± 0,015 |
| Random Forest (default) | 0,789 ± 0,015 | 0,728 ± 0,014 |

- Tiga model teratas selisihnya lebih kecil dari simpangan baku, jadi dianggap setara. Dipilih Logistic Regression karena paling sederhana dan mudah dijelaskan.
- Aturan satu fitur (`Frequency` saja) sudah menghasilkan ROC-AUC 0,813, jadi tambahan nilai dari fitur lain moderat.
- SHAP (XGBoost) dan koefisien regresi sama-sama menempatkan `Frequency`, `TotalItems`, dan `Monetary` sebagai fitur paling berpengaruh.

## Insight bisnis
- Tingkat churn turun dari 78% (1 order) menjadi 5,7% (lebih dari 10 order).
- Pelanggan dengan 1-2 order hanya 43,7% dari basis pelanggan, tetapi menyumbang 71,6% dari seluruh churn.
- Rekomendasi untuk diuji (A/B test): fokus retensi pada masa antara order pertama dan kedua.

![Churn per jumlah order](reports/figures/churn_by_frequency.png)
![SHAP summary](reports/figures/shap_summary.png)

## Analisis biaya
Biaya diasumsikan karena dataset tidak menyediakan margin atau biaya kampanye. Threshold dipilih dari prediksi cross-validation, lalu dievaluasi sekali di test set:

| Rasio biaya (C_FN:C_FP) | Threshold | Biaya per pelanggan (model) | Baseline terbaik | Recall churn | Pelanggan di-flag |
|---|---|---|---|---|---|
| 2:1 | 0,30 | 6,8 | 11,1 | 0,89 | 65% |
| 5:1 | 0,20 | 8,4 | 11,1 | 0,96 | 75% |
| 10:1 | 0,10 | 9,1 | 11,1 | 0,99 | 86% |

Baseline terbaik adalah menawarkan program retensi ke semua pelanggan. Makin mahal biaya kehilangan pelanggan, makin mirip model ini dengan strategi tersebut.

## Keterbatasan
- Fitur dihitung dari seluruh periode sampai tanggal acuan, sedangkan label churn ditentukan pada tanggal yang sama. Model ini lebih tepat disebut pengenali pelanggan yang sudah tidak aktif, bukan peramal masa depan murni. Perbaikannya: pisahkan periode fitur dan periode label.
- Biaya pada analisis biaya adalah asumsi, dan penawaran retensi dianggap selalu berhasil.
- Kolom-kolom nilai belanja saling berkorelasi tinggi, sehingga koefisien regresi per fitur tidak boleh ditafsirkan mentah (misalnya `AvgOrderValue`).
- Hasil tiap skenario biaya belum disertai interval kepercayaan.

## Cara menjalankan
1. Buat environment dan install library:

        python -m venv .venv
        .venv\Scripts\activate
        pip install -r requirements.txt

2. Jalankan notebook di folder `notebook/` dari atas ke bawah.
3. Jalankan demo:

        streamlit run app/app.py

## Struktur
- `data/raw/`: dataset asli
- `notebook/`: EDA dan modeling
- `models/`: model tersimpan (`churn_lr.joblib`)
- `reports/figures/`: grafik
- `app/`: aplikasi Streamlit