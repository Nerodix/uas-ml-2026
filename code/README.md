# Panduan Reproduksi Kode — UAS Machine Learning 2026

Seluruh eksperimen, audit data, pelatihan model, tabel hasil laporan, grafik, dan ketiga berkas prediksi (`prediksi_klasifikasi.csv`, `prediksi_regresi.csv`, `cluster.csv`) disusun agar dapat direproduksi secara deterministik dari dataset yang disediakan.

## Struktur Direktori `code/`

```text
code/
├── README.md                  # Panduan reproduksi ini
├── pyproject.toml             # Spesifikasi dependensi Python, Ruff, dan Pytest
├── uv.lock                    # Lockfile dependensi persis
├── requirements.txt           # Versi paket terkunci untuk pip
├── run_all.py                 # Entrypoint tunggal seluruh pipeline & verifikasi
├── notebooks/                 # Notebook per tugas yang memanggil fungsi modular di src/
├── tests/                     # Unit test metrik, guard anti-leakage, dan validator CSV
├── results/                   # Ringkasan JSON dan tabel CSV sumber angka laporan
├── figures/                   # Grafik siap cetak (lebar 6,7 inci, 300 DPI)
└── src/
    ├── config.py              # Path dataset, konstanta domain, dan SEED global (= 42)
    ├── core/
    │   ├── guards.py          # Pemeriksaan batas cutoff waktu dan rekonsiliasi join
    │   ├── io.py              # Baca/tulis JSON, tabel laporan, dan validator ketat 3 CSV
    │   ├── metrics.py         # Metrik evaluasi seragam untuk Tugas 1, 2, dan 3
    │   ├── plotting.py        # Tema grafik EYD (koma desimal, palet seragam, 300 DPI)
    │   └── profiling.py       # Penguncian seed, metadata lingkungan, waktu, dan peak RSS
    ├── ritel/                 # Pipeline Tugas 2 (peramalan penjualan 4 pekan)
    ├── segmentasi/            # Pipeline Tugas 3 (segmentasi 500.000 pelanggan)
    └── fraud/                 # Pipeline Tugas 1 (deteksi fraud 5 juta transaksi)
```

## Prasyarat Dataset

Ekstrak ketiga arsip dataset UAS ke direktori `data/` di root repositori (tidak ikut di-*commit* ke Git), atau setel variabel lingkungan `UAS_ML_DATA_DIR=/path/ke/data`:

```text
data/
├── Fraud_Mahasiswa/        # fitur.csv, sample_submission.csv, train/ (16), validation/ (2), test/ (2)
├── Ritel_Mahasiswa/        # train.csv, validation.csv, test.csv, stok.csv, sample_submission.csv
└── Segmentasi_Mahasiswa/   # customers/products/vouchers/reviews parquet, transactions/ (21), browsing_history/ (21)
```

## Instalasi Lingkungan

### Opsi 1 — Menggunakan `uv` (direkomendasikan)

```bash
cd code
uv sync --python 3.12
```

### Opsi 2 — Menggunakan `pip` + `venv`

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
```

## Menjalankan Pemeriksaan & Pipeline

```bash
# 1. Verifikasi versi Python, pustaka, dan kelengkapan dataset
python code/run_all.py --check-env

# 2. Jalankan unit test metrik, guard anti-leakage, dan validator CSV
pytest -c code/pyproject.toml code/tests

# 3. Jalankan seluruh pipeline dan reproduksi tabel laporan + 3 CSV prediksi
python code/run_all.py

# 4. Validasi ulang ketiga berkas CSV terhadap sample_submission.csv
python code/run_all.py --validate-csvs
```

Untuk menjalankan satu tugas saja, gunakan opsi `--stages`, misalnya `python code/run_all.py --stages ritel`.

## Versi Pustaka, Perangkat Keras, & Random Seed

- **Python:** `3.12.13`
- **Global Seed:** `SEED = 42` (`PYTHONHASHSEED`, `random`, `numpy`, serta parameter `random_state`/`seed` pada model)
- **Perangkat Keras Referensi:** `macOS (arm64), 10 CPU`
- **Pustaka Utama (terkunci di `code/uv.lock` dan `code/requirements.txt`):**

| Pustaka | Versi | Pustaka | Versi | Pustaka | Versi |
| --- | --- | --- | --- | --- | --- |
| `catboost` | `1.2.10` | `matplotlib` | `3.11.2` | `scipy` | `1.18.1` |
| `duckdb` | `2.0.1` | `numpy` | `2.2.6` | `seaborn` | `0.13.2` |
| `imbalanced-learn` | `0.14.2` | `optuna` | `5.1.0` | `shap` | `0.54.1` |
| `joblib` | `1.6.0` | `pandas` | `3.1.2` | `statsmodels` | `0.15.0` |
| `lightgbm` | `4.7.0` | `pyarrow` | `27.0.0` | `umap-learn` | `0.6.1` |
| `scikit-learn` | `1.10.0` | `xgboost` | `3.5.0` | | |
