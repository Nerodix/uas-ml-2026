# Panduan Reproduksi Kode — UAS Machine Learning 2026

Seluruh eksperimen, audit data, pelatihan model, tabel hasil laporan, grafik, serta ketiga berkas prediksi (`prediksi_klasifikasi.csv`, `prediksi_regresi.csv`, dan `cluster.csv`) dirancang agar dapat direproduksi secara deterministik melalui satu perintah dari dataset yang disediakan.

> **Status:** Kerangka awal repositori. Daftar versi pustaka terkunci (`uv.lock`, `requirements.txt`), struktur modul lengkap, dan perintah reproduksi final akan dilengkapi seiring penggabungan *pull request* tiap tahap.

## Lokasi Dataset

Letakkan ketiga paket dataset UAS pada direktori `data/` di root repositori (tidak ikut di-*commit* ke Git) atau atur variabel lingkungan `UAS_ML_DATA_DIR`:

```text
data/
├── Fraud_Mahasiswa/        # fitur.csv, sample_submission.csv, train/, validation/, test/
├── Ritel_Mahasiswa/        # train.csv, validation.csv, test.csv, stok.csv, sample_submission.csv
└── Segmentasi_Mahasiswa/   # customers.parquet, products.parquet, vouchers.parquet, customer_reviews.parquet, transactions/, browsing_history/
```

## Perintah Reproduksi (Rencana)

```bash
python code/run_all.py
```

Pengaturan *seed* global (`SEED = 42`), versi Python & pustaka, spesifikasi perangkat keras, serta panduan menjalankan masing-masing notebook di `code/notebooks/` akan diperbarui setelah *pipeline* penuh selesai diintegrasikan.
