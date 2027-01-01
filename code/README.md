# Panduan Reproduksi Kode — UAS Machine Learning 2026

Seluruh audit data, rekayasa fitur, pelatihan model, simulasi keputusan, tabel laporan, grafik, dan ketiga berkas prediksi (`prediksi_klasifikasi.csv`, `prediksi_regresi.csv`, `cluster.csv`) disusun agar dapat direproduksi secara deterministik dari dataset yang disediakan.

## Struktur Direktori `code/`

```text
code/
├── README.md                  # Panduan reproduksi ini
├── pyproject.toml             # Spesifikasi dependensi Python, Ruff, dan Pytest
├── uv.lock                    # Lockfile dependensi persis
├── requirements.txt           # Versi paket terkunci untuk pip
├── run_all.py                 # Entrypoint tunggal seluruh pipeline & verifikasi
├── notebooks/
│   ├── 01_fraud_klasifikasi.ipynb     # Ringkasan interaktif Tugas 1 (terjalankan)
│   ├── 02_ritel_regresi.ipynb         # Ringkasan interaktif Tugas 2 (terjalankan)
│   └── 03_segmentasi_clustering.ipynb # Ringkasan interaktif Tugas 3 (terjalankan)
├── tests/                     # 23 unit test (metrik, guard anti-leakage, fitur, validator CSV)
├── results/                   # Ringkasan JSON dan 22 tabel CSV sumber angka laporan
├── figures/                   # 12 grafik siap cetak (lebar 6,7 inci, 300 DPI)
└── src/
    ├── config.py              # Path dataset, konstanta domain, dan SEED global (= 42)
    ├── core/
    │   ├── guards.py          # Pemeriksaan batas cutoff waktu dan rekonsiliasi join
    │   ├── io.py              # Baca/tulis JSON, tabel laporan, dan validator ketat 3 CSV
    │   ├── metrics.py         # Metrik evaluasi seragam untuk Tugas 1, 2, dan 3
    │   ├── plotting.py        # Tema grafik EYD (koma desimal, palet seragam, 300 DPI)
    │   └── profiling.py       # Penguncian seed, metadata lingkungan, waktu, dan peak RSS
    ├── fraud/                 # Tugas 1: audit, loader, baseline, models, analysis, pipeline
    ├── ritel/                 # Tugas 2: audit, baseline, features, models, analysis, restock, pipeline
    └── segmentasi/            # Tugas 3: audit, features, representation, clustering, profiling, pipeline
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

## Perintah Tunggal Reproduksi & Verifikasi

```bash
# 1. Verifikasi versi Python, pustaka, dan kelengkapan dataset
python code/run_all.py --check-env

# 2. Jalankan 23 unit test metrik, guard anti-leakage, fitur, dan validator CSV
pytest -c code/pyproject.toml code/tests

# 3. Satu perintah untuk mereproduksi seluruh tabel laporan, grafik, dan 3 berkas CSV
python code/run_all.py

# 4. Validasi ulang ketiga berkas CSV di root terhadap sample_submission.csv
python code/run_all.py --validate-csvs
```

Untuk menjalankan satu tahap saja, gunakan opsi `--stages`:

```bash
python code/run_all.py --stages ritel
python code/run_all.py --stages segmentasi
python code/run_all.py --stages fraud
```

Setiap notebook di `code/notebooks/` memakai `RETRAIN_MODELS = False` secara baku agar pembaca dapat memeriksa tabel, grafik, dan validasi submisi dalam beberapa detik; ubah ke `True` untuk memicu pelatihan ulang dari notebook.

## Perkiraan Waktu Jalan & Pemakaian Memori

Pengukuran dilakukan pada perangkat referensi (`macOS (arm64), 10 CPU`, RAM 32 GiB) dengan `SEED = 42`:

| Tahap (`--stages`) | Cakupan Utama | Perkiraan Durasi | Peak RSS | Keluaran CSV |
| --- | --- | ---: | ---: | --- |
| `ritel` | Audit, panel 64 fitur, 6 model + 3 ablasi, refit Des 2024, simulasi stok | ~16 menit | ~17,6 GiB | `prediksi_regresi.csv` (128.000 baris) |
| `segmentasi` | Audit DuckDB, 38 fitur 5 sumber, 23 eksperimen + 5-run ARI, refit hari 630 | ~3 menit | ~6,4 GiB | `cluster.csv` (500.000 baris) |
| `fraud` | Audit 5 jt baris, SGD streaming, LGBM 526 -> Top-80, 3 GBDT + SHAP, refit | ~33 menit | ~11,0 GiB | `prediksi_klasifikasi.csv` (500.000 baris) |
| **Total penuh** | **`python code/run_all.py`** | **~52 menit** | **~17,6 GiB** | **3 CSV + 22 tabel + 12 grafik** |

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
