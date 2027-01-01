"""Konfigurasi terpusat jalur berkas, konstanta domain, dan batas validasi UAS.

Seluruh modul di ``code/src/`` mengambil path data, direktori keluaran, benih acak
global, serta spesifikasi skema ketiga tugas dari modul ini agar tidak ada path
atau konstanta bisnis yang tersebar di dalam skrip eksperimen.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SEED: int = 42

CODE_DIR: Path = Path(__file__).resolve().parents[1]
REPO_ROOT: Path = CODE_DIR.parent
RESULTS_DIR: Path = CODE_DIR / "results"
TABLES_DIR: Path = RESULTS_DIR / "tables"
FIGURES_DIR: Path = CODE_DIR / "figures"
CACHE_DIR: Path = CODE_DIR / "cache"

PRED_FRAUD_PATH: Path = REPO_ROOT / "prediksi_klasifikasi.csv"
PRED_RITEL_PATH: Path = REPO_ROOT / "prediksi_regresi.csv"
PRED_CLUSTER_PATH: Path = REPO_ROOT / "cluster.csv"


@dataclass(frozen=True)
class FraudSpec:
    """Spesifikasi domain dan validasi untuk Tugas 1 (deteksi fraud pembayaran)."""

    folder_name: str = "Fraud_Mahasiswa"
    train_files: int = 16
    val_files: int = 2
    test_files: int = 2
    rows_per_file: int = 250_000
    rows_per_day: int = 25_000
    train_days: tuple[int, int] = (1, 160)
    val_days: tuple[int, int] = (161, 180)
    test_days: tuple[int, int] = (181, 200)
    daily_review_capacity: int = 250
    n_features: int = 512
    expected_test_rows: int = 500_000
    missing_signal_sentinel: int = -1
    submission_columns: tuple[str, str] = ("event_id", "probability")


@dataclass(frozen=True)
class RitelSpec:
    """Spesifikasi domain dan validasi untuk Tugas 2 (peramalan penjualan ritel)."""

    folder_name: str = "Ritel_Mahasiswa"
    n_branches: int = 32
    n_products: int = 1_000
    rows_per_week: int = 32_000
    train_weeks: int = 148
    val_weeks: int = 4
    test_weeks: int = 4
    val_cutoff_date: str = "2024-11-03"
    test_cutoff_date: str = "2024-12-01"
    expected_test_rows: int = 128_000
    leftover_cost_rp: float = 1_000.0
    stockout_cost_rp: float = 4_000.0
    submission_columns: tuple[str, str] = ("id", "unit")


@dataclass(frozen=True)
class SegmentasiSpec:
    """Spesifikasi domain dan validasi untuk Tugas 3 (segmentasi pelanggan)."""

    folder_name: str = "Segmentasi_Mahasiswa"
    n_customers: int = 500_000
    n_products: int = 25_000
    n_months: int = 21
    days_per_month: int = 30
    full_cutoff_day: int = 630
    temporal_val_cutoff_day: int = 540
    min_clusters: int = 2
    max_clusters: int = 30
    max_cluster_id: int = 9_999
    noise_label: int = -1
    max_noise_share: float = 0.10
    submission_columns: tuple[str, str] = ("customer_id", "cluster")


FRAUD_SPEC = FraudSpec()
RITEL_SPEC = RitelSpec()
SEGMENTASI_SPEC = SegmentasiSpec()


def resolve_data_dir() -> Path:
    """Tentukan direktori root yang memuat ketiga folder dataset UAS.

    Urutan pencarian:
    1. Variabel lingkungan ``UAS_ML_DATA_DIR`` bila disetel.
    2. Direktori ``data/`` di root repositori (bisa berupa folder asli atau symlink).
    3. Direktori ``../data-uas`` sejajar dengan root repositori.

    Returns:
        Path absolut menuju direktori dataset.

    Raises:
        FileNotFoundError: Jika tidak ada kandidat direktori yang ditemukan.
    """
    candidates: list[Path] = []
    env_dir = os.environ.get("UAS_ML_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend([REPO_ROOT / "data", REPO_ROOT.parent / "data-uas"])

    for path in candidates:
        if path.exists():
            return path.resolve()

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Direktori dataset UAS tidak ditemukan. Lokasi yang diperiksa: {searched}. "
        "Letakkan dataset di folder data/ atau setel UAS_ML_DATA_DIR."
    )


def ensure_output_dirs() -> None:
    """Buat seluruh direktori keluaran pipeline jika belum tersedia."""
    for directory in (RESULTS_DIR, TABLES_DIR, FIGURES_DIR, CACHE_DIR):
        directory.mkdir(parents=True, exist_ok=True)
