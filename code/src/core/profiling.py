"""Utilitas reproduksibilitas, pencatatan lingkungan, dan pengukuran waktu serta memori.

Modul ini menyediakan penguncian *seed* global, pengumpulan versi pustaka tanpa
menyertakan informasi mesin yang bersifat sensitif, serta *context manager* untuk
mengukur durasi dan puncak penggunaan RAM (*peak RSS*) setiap tahap eksperimen.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import random
import resource
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from src.config import SEED

TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "pyarrow",
    "duckdb",
    "scikit-learn",
    "lightgbm",
    "xgboost",
    "catboost",
    "statsmodels",
    "imbalanced-learn",
    "shap",
    "optuna",
    "umap-learn",
    "matplotlib",
    "seaborn",
    "joblib",
)


@dataclass
class RunProfile:
    """Ringkasan durasi dan penggunaan memori dari satu blok eksekusi.

    Attributes:
        label: Nama ringkas tahap atau model yang diukur.
        elapsed_sec: Waktu dinding (*wall-clock*) dalam detik.
        rss_before_mb: Puncak RSS proses sebelum blok dimulai (MiB).
        peak_rss_mb: Puncak RSS proses sesudah blok selesai (MiB).
        hardware: Ringkasan perangkat keras generik (arsitektur CPU dan jumlah core).
    """

    label: str
    elapsed_sec: float = 0.0
    rss_before_mb: float = 0.0
    peak_rss_mb: float = 0.0
    hardware: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Konversi profil eksekusi ke kamus siap-JSON."""
        return asdict(self)


def set_global_seed(seed: int = SEED) -> None:
    """Kunci benih acak Python dan NumPy untuk menjaga determinisme eksperimen.

    Args:
        seed: Nilai bilangan bulat untuk ``PYTHONHASHSEED``, ``random``, dan ``numpy``.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def get_peak_rss_mb() -> float:
    """Ambil puncak penggunaan memori fisik proses saat ini dalam satuan MiB.

    Catatan:
        Pada macOS (``darwin``), ``ru_maxrss`` dilaporkan dalam byte, sedangkan
        pada Linux dilaporkan dalam kibibyte (KiB).
    """
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return float(raw) / divisor


def get_generic_hardware_summary() -> str:
    """Susun ringkasan perangkat keras generik untuk tabel komparasi laporan.

    Hanya memuat sistem operasi, arsitektur prosesor, dan jumlah *logical CPU*
    tanpa menyertakan nama host, nomor seri, atau alamat jaringan.

    Returns:
        String ringkas, misalnya ``"macOS (arm64), 10 CPU"``.
    """
    system = "macOS" if platform.system() == "Darwin" else platform.system()
    arch = platform.machine() or "unknown"
    cpu_count = os.cpu_count() or 0
    return f"{system} ({arch}), {cpu_count} CPU"


def collect_environment_info(seed: int = SEED) -> dict[str, Any]:
    """Kumpulkan versi Python, benih acak, perangkat keras generik, dan versi pustaka.

    Args:
        seed: Benih acak global yang dicatat pada metadata lingkungan.

    Returns:
        Kamus metadata lingkungan yang siap disimpan ke ``environment.json``.
    """
    packages: dict[str, str] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = "not-installed"
    return {
        "python": platform.python_version(),
        "seed": seed,
        "hardware": get_generic_hardware_summary(),
        "packages": packages,
    }


@contextmanager
def profile_block(label: str) -> Iterator[RunProfile]:
    """Ukur waktu eksekusi dan puncak memori RSS untuk satu blok kode.

    Args:
        label: Penanda nama tahap atau model yang sedang dijalankan.

    Yields:
        Objek :class:`RunProfile` yang nilainya terisi otomatis saat blok selesai.
    """
    prof = RunProfile(
        label=label,
        rss_before_mb=round(get_peak_rss_mb(), 2),
        hardware=get_generic_hardware_summary(),
    )
    start = time.perf_counter()
    try:
        yield prof
    finally:
        prof.elapsed_sec = round(time.perf_counter() - start, 3)
        prof.peak_rss_mb = round(get_peak_rss_mb(), 2)
