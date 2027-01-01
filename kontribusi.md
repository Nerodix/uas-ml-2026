# Kontribusi Anggota Kelompok — UAS Machine Learning 2026

## Anggota

1. **Firdaus Arif Ramadhani** — NIM `101032300131` ([@fxrdhan](https://github.com/fxrdhan))
2. **Rainaldi Pakpahan** — NIM `101032300084` ([@rainaldipakpahan](https://github.com/rainaldipakpahan))

## Alur Kerja Kolaborasi

Seluruh kode, pengujian, dokumentasi, berkas prediksi, dan laporan akhir dikembangkan melalui *fork* masing-masing anggota (`fxrdhan/uas-ml-2026` dan `rainaldipakpahan/uas-ml-2026`), diajukan melalui *pull request* (PR) ke `Nerodix/uas-ml-2026`, melewati pemeriksaan otomatis GitHub Actions (`ruff`, `pytest`, validasi skema CSV), ditinjau serta disetujui anggota lain sebelum digabungkan ke `main`, lalu disinkronkan kembali ke kedua *fork*.

## Pembagian Peran & Daftar Pull Request

### Firdaus Arif Ramadhani (`@fxrdhan`)
- **Peran:**
  - Fondasi rekayasa & reproduksibilitas: konfigurasi `uv`/`pyproject.toml`, modul utilitas inti (`src/core/{io,metrics,guards,plotting,profiling}.py`), CLI tunggal `code/run_all.py`, unit test awal, dan alur GitHub Actions CI.
  - Tugas 2 (Regresi Ritel): pelatihan dan perbandingan 6 model + 3 uji ablasi fitur (`src/ritel/models.py`), analisis galat segmen & kasus meleset terbesar (`src/ritel/analysis.py`), simulasi restock asimetris Newsvendor (`src/ritel/restock.py`), orkestrasi refit Desember 2024 (`prediksi_regresi.csv`), serta notebook `02_ritel_regresi.ipynb`.
  - Tugas 3 (*Clustering* Segmentasi): audit rekonsiliasi 64-bit lintas 5 sumber data dan ekstraksi 38 fitur perilaku ternormalisasi *tenure* dengan guard `review_day <= cutoff` (`src/segmentasi/{audit,features}.py`, `tests/test_segmentasi_features.py`).
  - Tugas 1 (Klasifikasi Fraud): seleksi fitur Top-80 berbasis gain data latih, pelatihan LightGBM/XGBoost/CatBoost + *ensemble* (`src/fraud/models.py`), simulasi antrean 250/hari, uji keterbatasan metrik, analisis lokal TreeSHAP (`src/fraud/analysis.py`), refit hari 1–180 (`prediksi_klasifikasi.csv`), serta notebook `01_fraud_klasifikasi.ipynb`.
  - Penyusunan dan pemeriksaan akhir `laporan.pdf`, serta *code review* dan penggabungan PR #2, PR #5, PR #6, dan PR #8.
- **Pull Requests:**
  - [PR #1](https://github.com/Nerodix/uas-ml-2026/pull/1) — `feat(foundation): environment uv, core utilities, unit tests, and CI`
  - [PR #3](https://github.com/Nerodix/uas-ml-2026/pull/3) — `feat(ritel): perbandingan model, ablasi fitur, simulasi stok, notebook, dan prediksi_regresi.csv`
  - [PR #4](https://github.com/Nerodix/uas-ml-2026/pull/4) — `feat(segmentasi): audit rekonsiliasi int64 dan 38 fitur perilaku lintas 5 sumber`
  - [PR #7](https://github.com/Nerodix/uas-ml-2026/pull/7) — `feat(fraud): complete GBDT modeling, 250/day queue analysis, and prediksi_klasifikasi.csv`
  - [PR #9](https://github.com/Nerodix/uas-ml-2026/pull/9) — `docs: add final laporan.pdf covering Tasks 1–3, ablations, simulations, and citations`

### Rainaldi Pakpahan (`@rainaldipakpahan`)
- **Peran:** *(diperbarui oleh Rainaldi pada PR kontribusi berikutnya)*
- **Pull Requests:** *(diperbarui oleh Rainaldi pada PR kontribusi berikutnya)*

## Penggunaan Alat AI dan Verifikasi

Dalam pengerjaan UAS ini, kelompok memanfaatkan asisten pemrograman berbasis AI (**Antigravity / Gemini**) untuk membantu perancangan struktur modul, penyusunan kerangka awal kode dan *docstring*, debugging optimasi memori (seperti penggantian *join* DuckDB yang mengalami *disk spill* menjadi matriks panel NumPy pada Tugas 2 serta penanganan matriks kovarians singular GMM pada Tugas 3), dan penyuntingan tata bahasa EYD.

Seluruh keluaran yang dibantu AI tidak diterima begitu saja, melainkan diverifikasi melalui langkah-langkah berikut:
1. **Pengujian otomatis (23 unit test `pytest`):** mencakup verifikasi rumus metrik (`test_metrics.py`), guard anti-kebocoran waktu (`test_leakage_guards.py`), uji perturbasi langsung Tugas 2 untuk memastikan perubahan aktual pekan validasi ke-1 tidak memengaruhi fitur pekan 2–4 (`test_ritel_features.py`), uji filter ulasan terlambat `review_day <= cutoff` pada Tugas 3 (`test_segmentasi_features.py`), uji perlakuan sentinel `-1` dan rasio kausal Tugas 1 (`test_fraud_loader.py`), serta validator ketat ketiga berkas submisi CSV (`test_validators.py`).
2. **Eksekusi penuh di perangkat lokal pada dataset asli:** seluruh angka pada 22 tabel CSV dan berkas JSON di `code/results/` serta ketiga berkas prediksi akhir dihasilkan langsung dari eksekusi `python code/run_all.py` dengan `SEED = 42`.
3. **Pemeriksaan visual dan *cross-review* PR:** setiap grafik (12 gambar di `code/figures/`) dan seluruh 16 halaman `laporan.pdf` diperiksa satu per satu secara visual untuk memastikan kesesuaian angka dan tata letak, dan setiap PR ditinjau anggota lain dengan status GitHub Actions CI hijau sebelum digabungkan ke `main`.

## Persetujuan Anggota

Seluruh anggota telah meninjau, memahami, dan menyetujui pembagian kontribusi serta deklarasi di atas:
- [x] Firdaus Arif Ramadhani (`101032300131`)
- [ ] Rainaldi Pakpahan (`101032300084`)
