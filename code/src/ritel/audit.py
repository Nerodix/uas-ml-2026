"""Audit data, definisi *slow sellers*, dan visualisasi musiman untuk Tugas 2 (Ritel).

Modul ini memuat berkas CSV ritel dengan tipe data ringkas, memeriksa keutuhan
panel 32 cabang x 1.000 produk per pekan, menetapkan definisi *slow sellers*
hanya dari data latih, serta menghasilkan grafik dan tabel audit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, RESULTS_DIR, RITEL_SPEC, resolve_data_dir
from src.core.io import save_report_table, write_json
from src.core.plotting import (
    FIGURE_WIDTH_IN,
    PALETTE,
    apply_comma_axis,
    configure_plot_style,
    format_id_number,
    save_figure,
)

RITEL_DTYPES: dict[str, str] = {
    "id": "string",
    "cabang": "string",
    "produk": "string",
    "kategori": "string",
    "harga_normal_rp": "int32",
    "diskon_persen": "uint8",
    "pajangan_utama": "uint8",
    "acara_cabang": "uint8",
}


def load_ritel_split(split_name: str, data_dir: Path | None = None) -> pd.DataFrame:
    """Muat satu berkas pembagian ritel (``train``, ``validation``, atau ``test``).

    Args:
        split_name: Nama pembagian (``"train"``, ``"validation"``, atau ``"test"``).
        data_dir: Direktori root dataset UAS. Jika ``None``, dicari otomatis.

    Returns:
        DataFrame dengan tipe kolom ringkas dan ``awal_pekan`` bertipe ``datetime64[ns]``.

    Raises:
        ValueError: Jika nama pembagian tidak valid atau jumlah baris/pekan tidak sesuai kontrak.
    """
    expected_weeks = {
        "train": RITEL_SPEC.train_weeks,
        "validation": RITEL_SPEC.val_weeks,
        "test": RITEL_SPEC.test_weeks,
    }
    if split_name not in expected_weeks:
        raise ValueError(f"split_name harus salah satu dari {sorted(expected_weeks)}.")

    base = (data_dir or resolve_data_dir()) / RITEL_SPEC.folder_name
    dtypes = dict(RITEL_DTYPES)
    if split_name != "test":
        dtypes["unit"] = "int32"

    df = pd.read_csv(base / f"{split_name}.csv", dtype=dtypes, parse_dates=["awal_pekan"])
    n_weeks = expected_weeks[split_name]
    expected_rows = n_weeks * RITEL_SPEC.rows_per_week
    if len(df) != expected_rows:
        raise ValueError(
            f"Jumlah baris {split_name} ({len(df):,}) tidak sesuai harapan ({expected_rows:,})."
        )
    if df["awal_pekan"].nunique() != n_weeks:
        raise ValueError(f"Jumlah pekan unik {split_name} bukan {n_weeks}.")
    if split_name == "test" and ("unit" in df.columns or not df["id"].is_unique):
        raise ValueError("Berkas test tidak boleh memiliki kolom unit atau ID duplikat.")
    return df


def load_stok_table(data_dir: Path | None = None) -> pd.DataFrame:
    """Muat ``stok.csv`` khusus untuk simulasi pemesanan (dilarang masuk fitur model).

    Args:
        data_dir: Direktori root dataset UAS.

    Returns:
        DataFrame 32.000 baris berisi ``cabang``, ``produk``, ``stok_awal``, dan ``isi_karton``.
    """
    base = (data_dir or resolve_data_dir()) / RITEL_SPEC.folder_name
    stok = pd.read_csv(
        base / "stok.csv",
        dtype={
            "cabang": "string",
            "produk": "string",
            "stok_awal": "int32",
            "isi_karton": "int16",
        },
    )
    if len(stok) != RITEL_SPEC.rows_per_week:
        raise ValueError(f"stok.csv harus berisi {RITEL_SPEC.rows_per_week:,} baris.")
    return stok


def define_slow_sellers(
    train_df: pd.DataFrame,
    quantile: float = 0.25,
) -> tuple[pd.DataFrame, float]:
    """Tetapkan daftar *slow sellers* dari data latih saja berdasarkan kuantil rata-rata mingguan.

    Definisi: pasangan ``(cabang, produk)`` yang rata-rata penjualan mingguannya
    sepanjang 148 pekan data latih berada pada atau di bawah kuantil ``quantile``
    (baku: kuartil bawah P25). Definisi ini ditentukan sebelum melihat data validasi.

    Args:
        train_df: DataFrame ``train.csv`` (148 pekan).
        quantile: Ambang kuantil seri (baku: ``0.25``).

    Returns:
        Tuple ``(series_stats_df, threshold_mean_unit)`` dengan kolom boolean ``is_slow_seller``.
    """
    stats = (
        train_df.groupby(["cabang", "produk"], observed=True, as_index=False)
        .agg(
            train_mean_unit=("unit", "mean"),
            train_total_unit=("unit", "sum"),
            train_zero_rate=("unit", lambda s: float((s == 0).mean())),
        )
        .sort_values(["cabang", "produk"], ignore_index=True)
    )
    threshold = float(stats["train_mean_unit"].quantile(quantile))
    stats["is_slow_seller"] = stats["train_mean_unit"] <= threshold
    return stats, threshold


def _plot_audit_seasonality_and_promo(
    weekly_df: pd.DataFrame,
    promo_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Gambar figur audit dua panel: musiman akhir tahun dan efek multiplikatif promo."""
    configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(FIGURE_WIDTH_IN, 2.85),
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    year_styles = {
        2022: (PALETTE["light_neutral"], "--", "2022"),
        2023: (PALETTE["secondary"], "-.", "2023"),
        2024: (PALETTE["primary"], "-", "2024 (Okt–Nov)"),
    }
    for yr, (color, ls, label) in year_styles.items():
        sub = weekly_df[weekly_df["yr"] == yr].sort_values("iso_week")
        ax1.plot(
            sub["iso_week"],
            sub["mean_unit"],
            color=color,
            linestyle=ls,
            marker="o",
            markersize=3.0,
            linewidth=1.6 if yr == 2024 else 1.2,
            label=label,
        )
    ax1.axvspan(46.6, 51.4, color=PALETTE["accent"], alpha=0.10)
    ax1.text(
        49.0, 54.4, "Puncak pekan 47–51", ha="center", va="bottom", fontsize=7.5, color="#5A3E1B"
    )
    ax1.set_title("Musiman Penjualan Pekan 40–52")
    ax1.set_xlabel("Pekan ISO")
    ax1.set_ylabel("Rata-rata unit / (cabang, produk)")
    ax1.set_xticks(range(40, 53, 2))
    ax1.set_ylim(34, 57.5)
    apply_comma_axis(ax1, axis="y", decimals=0)
    ax1.legend(loc="upper left")

    combo_names = {
        (False, 0, 0): "Tanpa promo",
        (False, 0, 1): "Acara cabang",
        (False, 1, 0): "Pajangan utama",
        (False, 1, 1): "Pajangan + acara",
        (True, 0, 0): "Diskon",
        (True, 0, 1): "Diskon + acara",
        (True, 1, 0): "Diskon + pajangan",
        (True, 1, 1): "Ketiganya",
    }
    promo_sorted = promo_df.copy()
    promo_sorted["label"] = [
        combo_names[(bool(r.has_discount), int(r.has_display), int(r.has_event))]
        for r in promo_sorted.itertuples(index=False)
    ]
    base_val = float(promo_sorted.loc[promo_sorted["label"] == "Tanpa promo", "mean_unit"].iloc[0])
    promo_sorted["lift"] = promo_sorted["mean_unit"] / base_val
    promo_sorted = promo_sorted.sort_values("lift", ascending=True).reset_index(drop=True)

    labels = promo_sorted["label"].tolist()
    lifts = promo_sorted["lift"].to_numpy(dtype=np.float64)
    y_pos = np.arange(len(labels))
    colors = [
        PALETTE["neutral"]
        if lbl == "Tanpa promo"
        else (PALETTE["primary"] if lbl == "Ketiganya" else PALETTE["secondary"])
        for lbl in labels
    ]
    bars = ax2.barh(y_pos, lifts, color=colors, height=0.65)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel("Kelipatan rata-rata unit terhadap non-promo")
    ax2.set_title("Efek Multiplikatif Promosi (Data Latih)")
    ax2.set_xlim(0, 3.15)
    apply_comma_axis(ax2, axis="x", decimals=1, suffix="x")
    for bar, lift in zip(bars, lifts, strict=True):
        ax2.text(
            lift + 0.05,
            bar.get_y() + bar.get_height() / 2.0,
            f"{format_id_number(lift, 2)}x",
            va="center",
            ha="left",
            fontsize=7.3,
        )

    fig.tight_layout(w_pad=1.8)
    return save_figure(fig, output_path)


def run_ritel_audit(data_dir: Path | None = None) -> dict[str, Any]:
    """Jalankan audit lengkap dataset Tugas 2 dan simpan ringkasan JSON, tabel, serta grafik.

    Args:
        data_dir: Direktori root dataset UAS.

    Returns:
        Kamus hasil audit ritel (skema, distribusi target, *slow sellers*, lift promo,
        musiman kategori, dan ringkasan ``stok.csv``).
    """
    base = (data_dir or resolve_data_dir()) / RITEL_SPEC.folder_name
    con = duckdb.connect()
    for split in ("train", "validation", "test"):
        con.execute(
            f"CREATE VIEW {split} AS SELECT * FROM read_csv_auto('{base / f'{split}.csv'}')"
        )

    overview_rows: list[dict[str, Any]] = []
    for split in ("train", "validation", "test"):
        has_unit = split != "test"
        unit_sql = (
            "AVG(unit) AS mean_unit, SUM(unit) AS total_unit, "
            "AVG(CASE WHEN unit = 0 THEN 1.0 ELSE 0.0 END) AS zero_rate"
            if has_unit
            else "NULL AS mean_unit, NULL AS total_unit, NULL AS zero_rate"
        )
        row = (
            con.execute(
                f"""
                SELECT '{split}' AS split,
                       COUNT(*) AS n_rows,
                       CAST(MIN(awal_pekan) AS VARCHAR) AS start_week,
                       CAST(MAX(awal_pekan) AS VARCHAR) AS end_week,
                       COUNT(DISTINCT awal_pekan) AS n_weeks,
                       AVG(harga_normal_rp) AS avg_price_rp,
                       AVG(CASE WHEN diskon_persen > 0 THEN 1.0 ELSE 0.0 END) AS discount_rate,
                       AVG(pajangan_utama) AS display_rate,
                       AVG(acara_cabang) AS event_rate,
                       {unit_sql}
                FROM {split}
                """
            )
            .df()
            .iloc[0]
            .to_dict()
        )
        overview_rows.append(row)

    overview_df = pd.DataFrame(overview_rows)
    save_report_table(overview_df, "ritel_audit_overview")

    promo_df = con.execute(
        """
        SELECT (diskon_persen > 0) AS has_discount,
               pajangan_utama AS has_display,
               acara_cabang AS has_event,
               COUNT(*) AS n_rows,
               AVG(unit) AS mean_unit,
               AVG(diskon_persen) AS avg_discount_pct
        FROM train
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
        """
    ).df()
    promo_df["lift_vs_nonpromo"] = promo_df["mean_unit"] / float(promo_df.iloc[0]["mean_unit"])
    save_report_table(promo_df, "ritel_promo_lift")

    cat_season_df = con.execute(
        """
        SELECT kategori,
               COUNT(DISTINCT produk) AS n_products,
               AVG(unit) AS train_mean_unit,
               AVG(CASE WHEN unit = 0 THEN 1.0 ELSE 0.0 END) AS zero_rate,
               AVG(CASE WHEN EXTRACT(YEAR FROM awal_pekan) IN (2022, 2023)
                        AND EXTRACT(MONTH FROM awal_pekan) = 10 THEN unit END) AS oct_mean_22_23,
               AVG(CASE WHEN EXTRACT(YEAR FROM awal_pekan) IN (2022, 2023)
                        AND EXTRACT(MONTH FROM awal_pekan) = 11 THEN unit END) AS nov_mean_22_23,
               AVG(CASE WHEN EXTRACT(YEAR FROM awal_pekan) IN (2022, 2023)
                        AND EXTRACT(MONTH FROM awal_pekan) = 12 THEN unit END) AS dec_mean_22_23
        FROM train
        GROUP BY 1
        ORDER BY train_mean_unit DESC
        """
    ).df()
    cat_season_df["dec_vs_oct_ratio"] = (
        cat_season_df["dec_mean_22_23"] / cat_season_df["oct_mean_22_23"]
    )
    save_report_table(cat_season_df, "ritel_category_seasonality")

    weekly_df = con.execute(
        """
        SELECT EXTRACT(YEAR FROM awal_pekan) AS yr,
               EXTRACT(WEEK FROM awal_pekan) AS iso_week,
               AVG(unit) AS mean_unit
        FROM (
            SELECT awal_pekan, unit FROM train
            UNION ALL
            SELECT awal_pekan, unit FROM validation
        )
        WHERE EXTRACT(WEEK FROM awal_pekan) BETWEEN 40 AND 52
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).df()

    series_stats = con.execute(
        """
        SELECT cabang, produk,
               AVG(unit) AS train_mean_unit,
               SUM(unit) AS train_total_unit,
               AVG(CASE WHEN unit = 0 THEN 1.0 ELSE 0.0 END) AS train_zero_rate
        FROM train
        GROUP BY 1, 2
        """
    ).df()
    slow_threshold = float(series_stats["train_mean_unit"].quantile(0.25))
    slow_mask = series_stats["train_mean_unit"] <= slow_threshold
    slow_summary = {
        "definition": "Pasangan (cabang, produk) pada kuartil bawah (P25) rata-rata unit mingguan di train",
        "quantile": 0.25,
        "threshold_mean_unit": slow_threshold,
        "n_slow_series": int(slow_mask.sum()),
        "n_total_series": int(len(series_stats)),
        "slow_series_share": float(slow_mask.mean()),
        "slow_volume_share_train": float(
            series_stats.loc[slow_mask, "train_total_unit"].sum()
            / series_stats["train_total_unit"].sum()
        ),
        "slow_mean_zero_rate": float(series_stats.loc[slow_mask, "train_zero_rate"].mean()),
        "regular_mean_zero_rate": float(series_stats.loc[~slow_mask, "train_zero_rate"].mean()),
    }

    stok_df = load_stok_table(data_dir)
    stok_summary = {
        "n_rows": int(len(stok_df)),
        "stok_awal_mean": float(stok_df["stok_awal"].mean()),
        "stok_awal_median": float(stok_df["stok_awal"].median()),
        "stok_awal_zero_count": int((stok_df["stok_awal"] == 0).sum()),
        "isi_karton_counts": {
            str(k): int(v) for k, v in stok_df["isi_karton"].value_counts().sort_index().items()
        },
    }

    fig_path = _plot_audit_seasonality_and_promo(
        weekly_df,
        promo_df,
        FIGURES_DIR / "ritel_audit_seasonality_promo.png",
    )

    result = {
        "overview": overview_rows,
        "slow_sellers": slow_summary,
        "promo_lift": promo_df.to_dict(orient="records"),
        "category_seasonality": cat_season_df.to_dict(orient="records"),
        "stok_summary": stok_summary,
        "figure_path": str(fig_path.relative_to(RESULTS_DIR.parent)),
    }
    write_json(result, RESULTS_DIR / "ritel_audit.json")
    return result
