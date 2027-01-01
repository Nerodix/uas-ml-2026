# UAS Machine Learning 2026 — Deteksi Fraud, Peramalan Ritel, dan Segmentasi Pelanggan

Repositori kelompok untuk Ujian Akhir Semester (UAS) mata kuliah Machine Learning:

1. **Tugas 1 — Klasifikasi (*Fraud Detection*):** Prediksi probabilitas transaksi *fraud* pada pembayaran digital (`is_fraud`) untuk mendukung kapasitas pemeriksaan harian 250 transaksi per hari.
2. **Tugas 2 — Regresi (*Retail Demand Forecasting*):** Peramalan penjualan mingguan (`unit`) empat pekan sekaligus (Desember 2024) untuk 1.000 produk di 32 cabang.
3. **Tugas 3 — *Clustering* (*Customer Segmentation*):** Pengelompokan 500.000 pelanggan *e-commerce* dari riwayat pesanan, interaksi aplikasi, voucher, dan ulasan untuk penentuan program pemasaran 90 hari ke depan.

## Anggota Kelompok

| Nama | NIM | GitHub |
| --- | --- | --- |
| Firdaus Arif Ramadhani | 101032300131 | [@fxrdhan](https://github.com/fxrdhan) |
| Rainaldi Pakpahan | 101032300084 | [@rainaldipakpahan](https://github.com/rainaldipakpahan) |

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

Panduan instalasi lingkungan, lokasi dataset, *random seed*, versi pustaka, dan satu perintah untuk mereproduksi seluruh tabel laporan serta ketiga berkas prediksi tersedia di [`code/README.md`](code/README.md).
