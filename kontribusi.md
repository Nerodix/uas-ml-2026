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
  - [PR #10](https://github.com/Nerodix/uas-ml-2026/pull/10) — `docs(kontribusi): update Firdaus role, PR links, AI disclosure, and sign-off`

### Rainaldi Pakpahan (`@rainaldipakpahan`)
- **Peran:**
  - Tugas 2 (Regresi Ritel): audit panel lengkap, efek promosi multiplikatif, musiman kategori, definisi *slow sellers* murni data latih, baseline 4 pekan, mesin rekayasa 64 fitur langsung berbasis matriks padat 2D NumPy bebas *disk spill* (`src/ritel/{audit,baseline,features}.py`, `tests/test_ritel_features.py`), serta perbaikan konfigurasi *working-directory* CI.
  - Tugas 3 (*Clustering* Segmentasi): pembangunan representasi RFM/Scaled 38D/PCA 13D/UMAP 8D (`src/segmentasi/representation.py`), eksperimen 3 keluarga algoritma (`MiniBatchKMeans`, `KMeans`, `GMM`, `Birch+Ward`) beserta validasi temporal 540->630 dan uji stabilitas 5-run ARI/NMI (`src/segmentasi/clustering.py`), profil 12 segmen hari 630 + pasangan kembar RFM + desain RCT (`src/segmentasi/{profiling,pipeline}.py`), keluaran `cluster.csv`, serta notebook `03_segmentasi_clustering.ipynb`.
  - Tugas 1 (Klasifikasi Fraud): audit 5 juta transaksi via DuckDB (lonjakan laju fraud, batas atas teoretis kapasitas 250/hari, pola sentinel `-1`), loader *streaming* PyArrow + 14 fitur rasio kausal, baseline `SGDClassifier` 80 vs 512 fitur (`src/fraud/{audit,loader,baseline}.py`, `tests/test_fraud_loader.py`).
  - Dokumentasi akhir panduan reproduksi (`code/README.md`) dan ringkasan repositori (`README.md`), serta *code review* dan penggabungan PR #1, PR #3, PR #4, PR #7, PR #9, dan PR #10.
- **Pull Requests:**
  - [PR #2](https://github.com/Nerodix/uas-ml-2026/pull/2) — `feat(ritel): audit data, baseline 4 pekan, dan fitur direct multi-step`
  - [PR #5](https://github.com/Nerodix/uas-ml-2026/pull/5) — `feat(segmentasi): representasi, 3 algoritma clustering, stabilitas, validasi 540->630, dan cluster.csv`
  - [PR #6](https://github.com/Nerodix/uas-ml-2026/pull/6) — `feat(fraud): audit fraud rate dan sentinel -1, loader streaming, serta baseline SGD`
  - [PR #8](https://github.com/Nerodix/uas-ml-2026/pull/8) — `docs: finalize reproduction guide, module layout, and runtime profile`
  - [PR #11](https://github.com/Nerodix/uas-ml-2026/pull/11) — `docs(kontribusi): complete Rainaldi role, PR links, and final member sign-off`

## Penggunaan Alat AI dan Verifikasi

Dalam pengerjaan UAS ini, kelompok memanfaatkan asisten pemrograman berbasis AI (**Antigravity / Gemini**) untuk membantu perancangan struktur modul, penyusunan kerangka awal kode dan *docstring*, debugging optimasi memori (seperti penggantian *join* DuckDB yang mengalami *disk spill* menjadi matriks panel NumPy pada Tugas 2 serta penanganan matriks kovarians singular GMM pada Tugas 3), dan penyuntingan tata bahasa EYD.

Seluruh keluaran yang dibantu AI tidak diterima begitu saja, melainkan diverifikasi melalui langkah-langkah berikut:
1. **Pengujian otomatis (23 unit test `pytest`):** mencakup verifikasi rumus metrik (`test_metrics.py`), guard anti-kebocoran waktu (`test_leakage_guards.py`), uji perturbasi langsung Tugas 2 untuk memastikan perubahan aktual pekan validasi ke-1 tidak memengaruhi fitur pekan 2–4 (`test_ritel_features.py`), uji filter ulasan terlambat `review_day <= cutoff` pada Tugas 3 (`test_segmentasi_features.py`), uji perlakuan sentinel `-1` dan rasio kausal Tugas 1 (`test_fraud_loader.py`), serta validator ketat ketiga berkas submisi CSV (`test_validators.py`).
2. **Eksekusi penuh di perangkat lokal pada dataset asli:** seluruh angka pada 22 tabel CSV dan berkas JSON di `code/results/` serta ketiga berkas prediksi akhir dihasilkan langsung dari eksekusi `python code/run_all.py` dengan `SEED = 42`.
3. **Pemeriksaan visual dan *cross-review* PR:** setiap grafik (12 gambar di `code/figures/`) dan seluruh 16 halaman `laporan.pdf` diperiksa satu per satu secara visual untuk memastikan kesesuaian angka dan tata letak, dan setiap PR ditinjau anggota lain dengan status GitHub Actions CI hijau sebelum digabungkan ke `main`.

## Persetujuan Anggota

Seluruh anggota telah meninjau, memahami, dan menyetujui pembagian kontribusi serta deklarasi di atas:
- [x] Firdaus Arif Ramadhani (`101032300131`)
- [x] Rainaldi Pakpahan (`101032300084`)
