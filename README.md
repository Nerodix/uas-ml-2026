# UAS Machine Learning 2026 — Deteksi Fraud, Peramalan Ritel, dan Segmentasi Pelanggan

Repositori kelompok untuk Ujian Akhir Semester (UAS) mata kuliah Machine Learning:

1. **Tugas 1 — Klasifikasi (*Fraud Detection*):** Prediksi probabilitas transaksi *fraud* pada pembayaran digital (`is_fraud`) untuk mendukung antrean pemeriksaan manual 250 transaksi per hari.
2. **Tugas 2 — Regresi (*Retail Demand Forecasting*):** Peramalan penjualan mingguan (`unit`) empat pekan sekaligus (Desember 2024) untuk 1.000 produk di 32 cabang.
3. **Tugas 3 — *Clustering* (*Customer Segmentation*):** Pengelompokan 500.000 pelanggan *e-commerce* dari riwayat pesanan, interaksi aplikasi, voucher, dan ulasan untuk penentuan program pemasaran 90 hari ke depan.

## Anggota Kelompok

| Nama | NIM | GitHub |
| --- | --- | --- |
| Firdaus Arif Ramadhani | 101032300131 | [@fxrdhan](https://github.com/fxrdhan) |
| Rainaldi Pakpahan | 101032300084 | [@rainaldipakpahan](https://github.com/rainaldipakpahan) |

## Ringkasan Model Terpilih

| Tugas | Model Terpilih | Skor Validasi Utama | Berkas Submisi |
| --- | --- | --- | --- |
| Tugas 1 (Klasifikasi) | Ensemble GBDT (LGBM + XGB + CatBoost, Top-80) | Daily Recall@250 **28,25%** (Prec 31,88%, AP 0,2117) | [`prediksi_klasifikasi.csv`](prediksi_klasifikasi.csv) (500.000 baris) |
| Tugas 2 (Regresi) | Ensemble Tweedie (LightGBM + XGBoost, 64 fitur) | WAPE 4 pekan **24,74%** (MAE 11,79, RMSE 24,38) | [`prediksi_regresi.csv`](prediksi_regresi.csv) (128.000 baris) |
| Tugas 3 (*Clustering*) | KMeans Scaled 38D (K = 12) | Temporal R² rata-rata **0,3036** (ARI 5-run 0,9848) | [`cluster.csv`](cluster.csv) (500.000 baris, 12 segmen) |

## Struktur Repositori (`main`)

```text
.
├── laporan.pdf                 # Laporan lengkap Tugas 1–3
├── code/                       # Seluruh kode sumber, notebook, pengujian, dan panduan reproduksi
│   └── README.md               # Versi pustaka, path data, seed, dan perintah tunggal reproduksi
├── prediksi_klasifikasi.csv    # event_id,probability (500.000 baris)
├── prediksi_regresi.csv        # id,unit (128.000 baris)
├── cluster.csv                 # customer_id,cluster (500.000 baris)
└── kontribusi.md               # Pembagian peran, tautan PR, dan deklarasi penggunaan AI
```

## Reproduksi Hasil

Panduan instalasi lingkungan, lokasi dataset, *random seed* (`42`), versi pustaka, dan satu perintah (`python code/run_all.py`) untuk mereproduksi seluruh tabel laporan, grafik, serta ketiga berkas prediksi tersedia di [`code/README.md`](code/README.md).
