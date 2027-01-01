"""Konfigurasi visualisasi kelas cetak (300 DPI) mengikuti ejaan Indonesia (EYD).

Seluruh grafik pada ketiga tugas dibuat selebar area cetak A4 (``FIGURE_WIDTH_IN = 6.7``
inci) dengan palet tenang ramah buta warna, koma desimal Indonesia, dan tata letak bersih
tanpa bingkai atas maupun kanan.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

FIGURE_WIDTH_IN: float = 6.7
FIGURE_DPI: int = 300

# Palet terukur (colorblind-safe): biru tua untuk kandidat utama, abu-abu untuk baseline.
PALETTE: dict[str, str] = {
    "primary": "#1F4E79",
    "secondary": "#2E8B8B",
    "accent": "#C86D2D",
    "warning": "#B23A48",
    "neutral": "#6C757D",
    "light_neutral": "#B8C0C8",
    "grid": "#E2E6EA",
}


def format_id_number(value: float, decimals: int = 2) -> str:
    """Format bilangan dengan pemisah ribuan titik dan koma desimal gaya Indonesia.

    Args:
        value: Bilangan numerik yang akan diformat.
        decimals: Jumlah angka di belakang koma.

    Returns:
        String terformat, misalnya ``"1.234,56"``.
    """
    quant = Decimal(1).scaleb(-decimals)
    rounded = Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP)
    if rounded == 0:
        rounded = abs(rounded)
    sign = "-" if rounded < 0 else ""
    text = f"{abs(rounded):,.{decimals}f}"
    # Tukar koma ribuan dan titik desimal Inggris menjadi titik ribuan dan koma desimal ID.
    text = text.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"{sign}{text}"


def format_id_percent(ratio: float, decimals: int = 1) -> str:
    """Ubah proporsi ``[0, 1]`` menjadi string persen dengan koma desimal Indonesia.

    Args:
        ratio: Proporsi pada skala 0 sampai 1.
        decimals: Jumlah angka di belakang koma.

    Returns:
        String persen, misalnya ``"84,5%"``.
    """
    return f"{format_id_number(ratio * 100.0, decimals)}%"


def configure_plot_style() -> None:
    """Terapkan gaya Matplotlib seragam untuk seluruh grafik laporan UAS."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": FIGURE_DPI,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "semibold",
            "axes.labelsize": 8.5,
            "axes.edgecolor": "#495057",
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
            "grid.alpha": 0.85,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "legend.frameon": False,
        }
    )


def apply_comma_axis(ax: Axes, axis: str = "y", decimals: int = 1, suffix: str = "") -> None:
    """Pasang pemformat angka berkoma Indonesia pada sumbu ``x``, ``y``, atau keduanya.

    Args:
        ax: Objek sumbu Matplotlib.
        axis: Pilihan ``"x"``, ``"y"``, atau ``"both"``.
        decimals: Jumlah digit desimal.
        suffix: Akhiran opsional, misalnya ``"%"`` atau ``" jt"``.
    """
    formatter = FuncFormatter(lambda val, _: f"{format_id_number(val, decimals)}{suffix}")
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(formatter)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(formatter)


def save_figure(fig: Figure, path: Path) -> Path:
    """Simpan gambar pada resolusi cetak 300 DPI lalu tutup figure agar hemat memori.

    Args:
        fig: Objek figure Matplotlib.
        path: Lokasi berkas PNG keluaran.

    Returns:
        Path berkas gambar yang tersimpan.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
