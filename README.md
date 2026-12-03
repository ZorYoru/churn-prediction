# Prediksi Churn Pelanggan
https://customer-churn-prediction-zoryoru.streamlit.app/

Proyek data science end-to-end untuk memprediksi pelanggan e-commerce yang berisiko churn: mulai dari inspeksi data dan penelusuran *data leakage*, perbandingan model, analisis biaya keputusan, sampai demo interaktif dengan Streamlit.

## Ringkasan

- **Masalah:** mengenali pelanggan yang berisiko churn agar tim retensi bisa menawarkan program yang tepat sasaran.
- **Data:** 5.878 pelanggan, 17 kolom, tingkat churn 44,5%.
- **Temuan utama:** dua fitur (`Recency` dan `AccountAgeDays`) ternyata membocorkan label churn. Setelah dibuang, skor model turun ke tingkat yang realistis.
- **Model:** Logistic Regression dengan ROC-AUC 0,825 (cross-validation) dan 0,825 di test set. Tiga model teratas hasilnya setara.
- **Insight bisnis:** pelanggan dengan 1-2 order hanya 43,7% dari basis pelanggan, tetapi menyumbang 71,6% dari seluruh churn.
- **Analisis biaya:** threshold keputusan dipilih berdasarkan biaya salah prediksi dan dibandingkan dengan strategi "tawarkan ke semua pelanggan".
- **Demo:** aplikasi Streamlit dengan slider asumsi biaya yang mengubah keputusan secara langsung.

## Daftar isi

1. [Data](#data)
2. [Metodologi](#metodologi)
3. [Temuan penting: data leakage](#temuan-penting-data-leakage)
4. [Hasil model](#hasil-model)
5. [Insight bisnis](#insight-bisnis)
6. [Interpretasi model](#interpretasi-model)
7. [Analisis biaya](#analisis-biaya)
8. [Demo aplikasi Streamlit](#demo-aplikasi-streamlit)
9. [Keterbatasan](#keterbatasan)
10. [Pengembangan lanjutan](#pengembangan-lanjutan)
11. [Cara menjalankan](#cara-menjalankan)
12. [Struktur repo](#struktur-repo)
13. [Teknologi](#teknologi)
14. [Sumber data dan lisensi](#sumber-data-dan-lisensi)

## Data

- Dataset: `customer_features` (Mendeley Data, April 2026), 5.878 pelanggan, 17 kolom.
- Satu baris mewakili satu pelanggan. Fitur berupa ringkasan perilaku belanja kumulatif (frekuensi, total belanja, jumlah barang, dan sebagainya).
- Target: `ChurnLabel` (0 = aktif, 1 = churn). Tingkat churn 44,5%, relatif seimbang.
- Menurut deskripsi penyusunnya, data ini adalah hasil agregasi dari log transaksi (diadaptasi dari UCI Online Retail) dan ulasan (dari Kaggle Women's E-Commerce Reviews). Definisi detail label churn tidak dijelaskan di halaman dataset, sehingga perilakunya diuji sendiri (lihat bagian leakage).

**Hasil inspeksi data:** tidak ada missing value dan tidak ada duplikat. Kolom turunan konsisten 100% (misalnya `Frequency` sama dengan `TotalOrders`). Data sangat timpang secara geografis: sekitar 91% pelanggan berasal dari United Kingdom. Outlier nilai belanja ekstrem berasal dari pelanggan aktif dengan jumlah order tinggi (terlihat seperti pelanggan grosir), sehingga tidak dibuang dan ditangani lewat transformasi log.

### Fitur yang dipakai dan dibuang

| Status | Kolom | Alasan |
|---|---|---|
| Dipakai | `Frequency`, `Monetary`, `TotalItems`, `UniqueProducts` | Perilaku belanja kumulatif |
| Dipakai | `AvgOrderValue`, `AvgQuantityPerOrder`, `AvgPricePerItem` | Rasio turunan (saling berkorelasi tinggi) |
| Dipakai | `is_UK` (dari `Country`) | `Country` dan `Region` terlalu timpang, diringkas menjadi satu fitur biner |
| Dibuang | `Recency`, `LastOrderDate` | Membocorkan label churn |
| Dibuang | `AccountAgeDays` (fitur buatan), `CustomerLifespanDays` | Membawa informasi `Recency` secara tidak langsung |
| Dibuang | `JoinDate`, `TotalOrders`, `Region`, `CustomerID` | Duplikat, turunan, atau hanya pengenal |

## Metodologi

1. **Inspeksi data:** cek missing value, duplikat, konsistensi kolom turunan, kategori, dan outlier.
2. **Investigasi leakage:** menguji apakah ada fitur yang terlalu "tahu" jawabannya (lihat bagian berikutnya).
3. **Pembagian data:** 80% training (4.702 baris) dan 20% test (1.176 baris), stratified berdasarkan label, `random_state=42`.
4. **Preprocessing:** transformasi `log1p` dan `StandardScaler` pada fitur numerik, di dalam `Pipeline` sehingga test set tidak ikut "dipelajari".
5. **Perbandingan model:** 5-fold stratified cross-validation di data training saja, dengan metrik ROC-AUC dan PR-AUC.
6. **Pemilihan threshold:** berdasarkan biaya salah prediksi, dipilih dari prediksi cross-validation, lalu dievaluasi sekali di test set.
7. **Interpretasi:** koefisien regresi dan SHAP.
8. **Penyimpanan model dan demo:** model disimpan dengan `joblib` dan dipakai aplikasi Streamlit.

## Temuan penting: data leakage

- **`Recency` bocor.** Pohon keputusan sedalam 2 level dengan fitur ini saja menghasilkan ROC-AUC 0,993. Rentang `Recency` kedua kelas memang tumpang tindih (64-180 hari), tetapi tingkat churn melonjak tajam seiring `Recency`, sehingga fitur ini dibuang.
- **`AccountAgeDays` bocor lewat pintu belakang.** Fitur ini dibuat dari tanggal order pertama. Untuk pelanggan yang hanya order sekali (27,6% data), tanggal order pertama sama dengan tanggal order terakhir, sehingga nilainya identik dengan `Recency` (selisih nol untuk semua pelanggan tersebut). Setelah dibuang, ROC-AUC Random Forest turun dari 0,926 ke 0,790, dan fitur itu sebelumnya menjadi yang paling dominan.
- **Pelajaran metodologis:** uji satu fitur sendirian (AUC `AccountAgeDays` saja hanya 0,535) gagal mendeteksi kebocoran ini, karena kebocorannya lewat interaksi dengan `Frequency`. Yang berhasil mendeteksinya adalah *ablation*: melatih ulang tanpa fitur tersebut dan membandingkan skornya.

## Hasil model

### Cross-validation (5-fold, data training)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression | 0,825 ± 0,013 | 0,768 ± 0,019 |
| Random Forest (diregulasi) | 0,822 ± 0,012 | 0,766 ± 0,014 |
| XGBoost | 0,816 ± 0,012 | 0,759 ± 0,015 |
| Random Forest (default) | 0,789 ± 0,015 | 0,728 ± 0,014 |

- Tiga model teratas selisihnya lebih kecil dari simpangan baku, jadi dianggap setara. Dipilih **Logistic Regression** karena paling sederhana dan mudah dijelaskan.
- Random Forest default overfit. Cukup dengan membatasi `max_depth=6` dan `min_samples_leaf=10`, skornya naik dari 0,789 ke 0,822.
- Aturan satu fitur (`Frequency` saja) sudah menghasilkan ROC-AUC 0,813, jadi tambahan nilai dari fitur lain moderat. Batas performa di dataset ini lebih ditentukan oleh fitur yang tersedia daripada oleh jenis model.

### Test set (Logistic Regression, threshold 0,5)

ROC-AUC 0,825 dan PR-AUC 0,772. Untuk kelas churn: precision 0,73, recall 0,70, F1 0,71. Akurasi keseluruhan 0,75. Hasil ini konsisten dengan cross-validation.

## Insight bisnis

- Tingkat churn turun tajam seiring jumlah order: **78%** pada pelanggan 1 order menjadi **5,7%** pada pelanggan dengan lebih dari 10 order.
- Pelanggan dengan 1-2 order hanya **43,7%** dari basis pelanggan, tetapi menyumbang **71,6%** dari seluruh churn.
- Rekomendasi untuk diuji (A/B test): fokus retensi pada masa antara order pertama dan kedua. Ini masih hipotesis dari korelasi, belum terbukti sebagai hubungan sebab-akibat.

![Churn per jumlah order](reports/figures/churn_by_frequency.png)

## Interpretasi model

SHAP dijalankan pada XGBoost untuk mengecek konsistensi dengan model linear. `Frequency` paling berpengaruh, diikuti `TotalItems` dan `Monetary`. Nilai tinggi pada fitur-fitur ini menurunkan peluang churn. Urutan ini sejalan dengan koefisien Logistic Regression.

![SHAP summary](reports/figures/shap_summary.png)

Catatan penafsiran: `Monetary`, `AvgOrderValue`, `TotalItems`, dan `AvgQuantityPerOrder` saling berkorelasi tinggi (multikolinearitas), sehingga tanda koefisien per fitur bisa berbalik dari intuisi. Contohnya `AvgOrderValue` yang koefisiennya positif padahal median pelanggan churn lebih rendah. Itu bukan temuan bisnis, melainkan efek multikolinearitas.

## Analisis biaya

Threshold 0,5 hanyalah default. Kehilangan pelanggan yang lolos (**C_FN**) biasanya lebih mahal daripada menawarkan program retensi ke pelanggan yang sebenarnya tidak akan pergi (**C_FP**). Dataset tidak menyediakan margin atau biaya kampanye, sehingga **biaya diasumsikan** dan dianalisis untuk tiga rasio. Threshold dipilih dari prediksi cross-validation di data training, lalu dievaluasi sekali di test set:

| Rasio biaya (C_FN:C_FP) | Threshold | Biaya per pelanggan (model) | Baseline terbaik | Recall churn | Pelanggan di-flag |
|---|---|---|---|---|---|
| 2:1 | 0,30 | 6,8 | 11,1 | 0,89 | 65% |
| 5:1 | 0,20 | 8,4 | 11,1 | 0,96 | 75% |
| 10:1 | 0,10 | 9,1 | 11,1 | 0,99 | 86% |

Baseline terbaik pada ketiga skenario adalah menawarkan program retensi ke semua pelanggan. Model selalu lebih murah, tetapi keunggulannya menyusut saat biaya kehilangan pelanggan makin mahal, karena threshold turun dan model mulai mirip strategi "tawarkan ke semua". Dalam praktik, model ini paling berguna sebagai penyaring pelanggan yang aman dilewati, bukan penebak churn yang sangat tajam.

## Demo aplikasi Streamlit

Aplikasi di `app/app.py` memuat model tersimpan dan memprediksi peluang churn dari ringkasan perilaku belanja pelanggan.

- **Input:** jumlah order, total belanja, total barang, jumlah produk unik, dan status pelanggan UK. Tiga fitur turunan (`AvgOrderValue`, `AvgQuantityPerOrder`, `AvgPricePerItem`) dihitung otomatis.
- **Slider asumsi biaya:** C_FN dan C_FP di sidebar. Threshold keputusan dihitung dari `C_FP / (C_FP + C_FN)`, sehingga keputusan "layak ditawari program retensi" ikut berubah saat asumsi biaya digeser.
- **Contoh hasil:**

| Pelanggan | Order | Total belanja | Barang | Produk unik | Peluang churn |
|---|---|---|---|---|---|
| Baru | 1 | 150 | 60 | 10 | 83,2% |
| Setia | 20 | 8.000 | 4.000 | 150 | 4,3% |

Jalankan demo dengan `streamlit run app/app.py` (lihat bagian cara menjalankan).

## Keterbatasan

- **Bukan peramal masa depan murni.** Fitur dihitung dari seluruh periode sampai tanggal acuan, sedangkan label churn ditentukan pada tanggal yang sama. Pelanggan yang churn otomatis punya nilai kumulatif lebih rendah, sehingga model ini lebih tepat disebut pengenali pelanggan yang sudah tidak aktif.
- **Label churn tidak terdokumentasi.** Aturan pembuatan label tidak dijelaskan oleh penyusun dataset, dan label tampaknya sangat bergantung pada waktu order terakhir.
- **Biaya adalah asumsi.** Penawaran retensi dianggap selalu berhasil dan tanpa ongkos untuk pelanggan churn yang ditawari.
- **Multikolinearitas.** Koefisien regresi per fitur tidak boleh ditafsirkan mentah.
- **Belum ada interval kepercayaan** untuk hasil tiap skenario biaya di test set.
- **Basis pelanggan timpang.** Sekitar 91% pelanggan berasal dari United Kingdom, sehingga hasil untuk negara lain kurang bisa diandalkan.

## Pengembangan lanjutan

- Memisahkan periode fitur dan periode label (fitur dari periode sebelum tanggal batas, churn dilihat setelahnya). Ini membutuhkan data transaksi mentah.
- Menambahkan interval kepercayaan lewat bootstrap dan mengecek kalibrasi probabilitas model.
- Menguji hipotesis retensi pada order pertama dengan A/B test.

## Cara menjalankan

Gunakan Python 3.11 atau lebih baru.

**1. Siapkan environment**

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**2. Jalankan demo**

```
streamlit run app/app.py
```

**3. Jalankan notebook (opsional)**

Notebook membutuhkan library tambahan di luar demo:

```
pip install matplotlib xgboost shap ipykernel
```

Buka `notebook/churn_prediction.ipynb`, lalu jalankan semua sel dari atas ke bawah. Notebook membaca `data/raw/customer_features.csv` dan menulis ulang grafik di `reports/figures/` serta model di `models/`.

Catatan: `churn_lr.joblib` dibuat dengan scikit-learn 1.9.1. Versi library di `requirements.txt` dikunci agar model bisa dimuat tanpa masalah.

## Struktur repo

```
Churn-Prediction/
├── app/
│   └── app.py                      # aplikasi Streamlit
├── data/
│   └── raw/
│       └── customer_features.csv   # dataset asli
├── models/
│   └── churn_lr.joblib             # model Logistic Regression + preprocessing
├── notebook/
│   └── churn_prediction.ipynb      # inspeksi data, leakage, modeling, SHAP, analisis biaya
├── reports/
│   └── figures/                    # grafik untuk README
├── requirements.txt
└── README.md
```

## Teknologi

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, Matplotlib, Streamlit, joblib.

## Sumber data dan lisensi

Hagag, Ahmed (2026). *customer_features*. Mendeley Data, V1. DOI: [10.17632/krt74v58kt.1](https://doi.org/10.17632/krt74v58kt.1). Dataset dilisensikan CC BY 4.0 dan disertakan di repo ini dengan atribusi kepada pembuatnya.
