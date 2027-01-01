"""Analisis galat, contoh *large miss*, keterbatasan metrik WAPE, dan grafik Tugas 2 (Ritel)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, RESULTS_DIR, RITEL_SPEC
from src.core.io import save_report_table, write_json
from src.core.plotting import (
    FIGURE_WIDTH_IN,
    PALETTE,
    apply_comma_axis,
    configure_plot_style,
    format_id_number,
    save_figure,
)


def _plot_model_and_ablation(
    models_summary: dict[str, Any],
    ablation_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Gambar figur dua panel: perbandingan WAPE antar-model dan dampak ablasi fitur."""
    configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(FIGURE_WIDTH_IN, 2.85),
        gridspec_kw={"width_ratios": [1.1, 1.0]},
    )

    m_rows = models_summary["models"]
    best_name = models_summary["selected_model"]
    m_names = [r["model"] for r in m_rows]
    m_wapes = [r["wape_pct"] for r in m_rows]
    y1 = np.arange(len(m_names))
    c1 = [
        PALETTE["neutral"]
        if n == "Baseline 4-pekan"
        else (PALETTE["primary"] if n == best_name else PALETTE["secondary"])
        for n in m_names
    ]
    bars1 = ax1.barh(y1, m_wapes, color=c1, height=0.62)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(m_names)
    ax1.invert_yaxis()
    ax1.set_xlabel("WAPE validasi (%)")
    ax1.set_title("Perbandingan Model (Nov 2024)", fontsize=9.0)
    ax1.set_xlim(0, max(m_wapes) * 1.24)
    ax1.set_xticks([0, 10, 20, 30, 40])
    apply_comma_axis(ax1, axis="x", decimals=0, suffix="%")
    for bar, val in zip(bars1, m_wapes, strict=True):
        ax1.text(
            val + 0.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{format_id_number(val, 2)}%",
            va="center",
            ha="left",
            fontsize=7.3,
        )

    ab_rows = ablation_summary["ablation"]
    label_map = {
        "-": "Model penuh",
        "promo_schedule": "Tanpa jadwal promo",
        "seasonality": "Tanpa musiman",
        "hierarchy_history": "Tanpa hierarki",
    }
    ab_names = [label_map.get(r["removed_group"], r["experiment"]) for r in ab_rows]
    ab_wapes = [r["wape_pct"] for r in ab_rows]
    y2 = np.arange(len(ab_names))
    c2 = [
        PALETTE["primary"]
        if r["removed_group"] == "-"
        else (PALETTE["warning"] if r["delta_wape_pp"] > 3.0 else PALETTE["accent"])
        for r in ab_rows
    ]
    bars2 = ax2.barh(y2, ab_wapes, color=c2, height=0.58)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(ab_names)
    ax2.invert_yaxis()
    ax2.set_xlabel("WAPE validasi (%)")
    ax2.set_title("Ablasi Fitur (LightGBM Tweedie)", fontsize=9.0)
    ax2.set_xlim(0, max(ab_wapes) * 1.38)
    ax2.set_xticks([0, 20, 40])
    apply_comma_axis(ax2, axis="x", decimals=0, suffix="%")
    for bar, row in zip(bars2, ab_rows, strict=True):
        val = row["wape_pct"]
        delta = row["delta_wape_pp"]
        txt = (
            f"{format_id_number(val, 2)}%"
            if row["removed_group"] == "-"
            else f"{format_id_number(val, 2)}% (+{format_id_number(delta, 2)})"
        )
        ax2.text(
            val + 0.4,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha="left",
            fontsize=7.2,
        )

    fig.tight_layout(w_pad=2.2)
    return save_figure(fig, output_path)


def _plot_segment_and_horizon_errors(
    selected_entry: dict[str, Any],
    baseline_entry: dict[str, Any],
    output_path: Path,
) -> Path:
    """Gambar figur dua panel: galat per horizon (Nov 4–25) dan segmen slow/promo."""
    configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH_IN, 2.75))

    wk_labels = [
        f"P{r['horizon']}\n({r['awal_pekan'][5:]})" for r in selected_entry["breakdown"]["by_week"]
    ]
    sel_w = [r["wape_pct"] for r in selected_entry["breakdown"]["by_week"]]
    bas_w = [r["wape_pct"] for r in baseline_entry["breakdown"]["by_week"]]
    x1 = np.arange(len(wk_labels))
    ax1.plot(
        x1,
        bas_w,
        color=PALETTE["neutral"],
        linestyle="--",
        marker="s",
        linewidth=1.4,
        label="Baseline 4-pekan",
    )
    ax1.plot(
        x1,
        sel_w,
        color=PALETTE["primary"],
        linestyle="-",
        marker="o",
        linewidth=1.8,
        label=selected_entry["model"],
    )
    for xi, sv in zip(x1, sel_w, strict=True):
        ax1.text(
            xi, sv + 1.0, f"{format_id_number(sv, 1)}%", ha="center", va="bottom", fontsize=7.3
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(wk_labels)
    ax1.set_ylabel("WAPE (%)")
    ax1.set_title("WAPE per Horizon (4 Pekan Sekaligus)")
    ax1.set_ylim(0, max(bas_w) * 1.20)
    apply_comma_axis(ax1, axis="y", decimals=0, suffix="%")
    ax1.legend(loc="lower right")

    seg_names = ["Keseluruhan", "Reguler", "Slow sellers", "Non-promo", "Pekan promo"]
    b_bk = baseline_entry["breakdown"]
    s_bk = selected_entry["breakdown"]
    bas_seg = [
        b_bk["overall"]["wape_pct"],
        b_bk["regular_sellers"]["wape_pct"],
        b_bk["slow_sellers"]["wape_pct"],
        b_bk["nonpromo_weeks"]["wape_pct"],
        b_bk["promo_weeks"]["wape_pct"],
    ]
    sel_seg = [
        s_bk["overall"]["wape_pct"],
        s_bk["regular_sellers"]["wape_pct"],
        s_bk["slow_sellers"]["wape_pct"],
        s_bk["nonpromo_weeks"]["wape_pct"],
        s_bk["promo_weeks"]["wape_pct"],
    ]
    x2 = np.arange(len(seg_names))
    w = 0.36
    ax2.bar(x2 - w / 2, bas_seg, width=w, color=PALETTE["light_neutral"], label="Baseline 4-pekan")
    bars_sel = ax2.bar(
        x2 + w / 2, sel_seg, width=w, color=PALETTE["primary"], label=selected_entry["model"]
    )
    for bar, sv in zip(bars_sel, sel_seg, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            sv + 1.0,
            f"{format_id_number(sv, 1)}%",
            ha="center",
            va="bottom",
            fontsize=6.8,
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(seg_names, rotation=16, ha="right")
    ax2.set_ylabel("WAPE (%)")
    ax2.set_title("WAPE Segmen Slow Sellers & Pekan Promo")
    ax2.set_ylim(0, max(bas_seg) * 1.18)
    apply_comma_axis(ax2, axis="y", decimals=0, suffix="%")

    fig.tight_layout(w_pad=2.2)
    return save_figure(fig, output_path)


def run_error_and_metric_analysis(
    val_df: pd.DataFrame,
    val_preds: dict[str, np.ndarray],
    models_summary: dict[str, Any],
    ablation_summary: dict[str, Any],
    slow_seller_keys: set[tuple[str, str]],
) -> dict[str, Any]:
    """Analisis kesalahan terbesar, segmen *slow/promo*, dan keterbatasan metrik WAPE.

    Menghasilkan:
    - Daftar 10 kesalahan absolut terbesar (dan bedah 1 *large miss* teratas lengkap
      dengan dampak biaya asimetris Rp1.000/Rp4.000).
    - Bukti empiris keterbatasan WAPE pada validasi: simulasi perbandingan seberapa
      kecil pengaruh memprediksi 0 pada seluruh *slow sellers* terhadap WAPE total
      karena pangsa volumenya kecil, serta perbandingan peringkat WAPE vs RMSE.
    - Dua figur publikasi di ``code/figures/``.
    """
    selected_name = models_summary["selected_model"]
    pred_sel = val_preds[selected_name]
    actual = val_df["unit"].to_numpy(dtype=np.float64)
    abs_err = np.abs(actual - pred_sel)
    signed_err = pred_sel - actual

    eval_table = val_df[
        [
            "id",
            "awal_pekan",
            "cabang",
            "produk",
            "kategori",
            "harga_normal_rp",
            "diskon_persen",
            "pajangan_utama",
            "acara_cabang",
            "unit",
        ]
    ].copy()
    eval_table["pred_unit"] = pred_sel
    eval_table["signed_error"] = signed_err
    eval_table["abs_error"] = abs_err
    eval_table["asymmetric_cost_rp"] = np.where(
        signed_err < 0.0,
        (-signed_err) * RITEL_SPEC.stockout_cost_rp,
        signed_err * RITEL_SPEC.leftover_cost_rp,
    )
    eval_table["awal_pekan"] = eval_table["awal_pekan"].dt.strftime("%Y-%m-%d")

    top10 = eval_table.sort_values("abs_error", ascending=False).head(10).reset_index(drop=True)
    save_report_table(top10, "ritel_top10_misses")
    largest_miss = top10.iloc[0].to_dict()

    # Contoh nyata keterbatasan WAPE pada validasi:
    # Jika seluruh 8.000 seri slow sellers (25% SKU!) diprediksi 0, seberapa kecil WAPE berubah?
    pair_list = list(zip(val_df["cabang"].astype(str), val_df["produk"].astype(str), strict=True))
    is_slow = np.array([pair in slow_seller_keys for pair in pair_list], dtype=bool)
    pred_zero_slow = pred_sel.copy()
    pred_zero_slow[is_slow] = 0.0
    wape_full = float(100.0 * np.sum(np.abs(actual - pred_sel)) / np.sum(actual))
    wape_zero_slow = float(100.0 * np.sum(np.abs(actual - pred_zero_slow)) / np.sum(actual))
    slow_vol_share = float(np.sum(actual[is_slow]) / np.sum(actual))
    slow_stockout_cost_zero = float(np.sum(actual[is_slow]) * RITEL_SPEC.stockout_cost_rp)

    wape_limitation = {
        "slow_series_share_rows": float(np.mean(is_slow)),
        "slow_volume_share_val": slow_vol_share,
        "wape_selected_pct": wape_full,
        "wape_if_all_slow_predicted_zero_pct": wape_zero_slow,
        "wape_delta_pp": wape_zero_slow - wape_full,
        "slow_stockout_units_if_zero": float(np.sum(actual[is_slow])),
        "slow_stockout_cost_rp_if_zero": slow_stockout_cost_zero,
        "best_by_wape": models_summary["selected_model"],
        "best_by_rmse": models_summary["best_by_rmse"],
        "best_by_slow_wape": models_summary["best_by_slow_wape"],
    }

    selected_entry = next(r for r in models_summary["models"] if r["model"] == selected_name)
    baseline_entry = next(r for r in models_summary["models"] if r["model"] == "Baseline 4-pekan")

    fig_models = _plot_model_and_ablation(
        models_summary,
        ablation_summary,
        FIGURES_DIR / "ritel_model_ablation.png",
    )
    fig_seg = _plot_segment_and_horizon_errors(
        selected_entry,
        baseline_entry,
        FIGURES_DIR / "ritel_segment_horizon_errors.png",
    )

    # Simpan juga rincian horizon dan kategori model terpilih sebagai tabel CSV laporan.
    save_report_table(pd.DataFrame(selected_entry["breakdown"]["by_week"]), "ritel_val_by_week")
    save_report_table(
        pd.DataFrame(selected_entry["breakdown"]["by_category"]), "ritel_val_by_category"
    )

    result = {
        "selected_model": selected_name,
        "largest_miss": largest_miss,
        "top10_misses": top10.to_dict(orient="records"),
        "wape_limitation_example": wape_limitation,
        "figures": [
            str(fig_models.relative_to(RESULTS_DIR.parent)),
            str(fig_seg.relative_to(RESULTS_DIR.parent)),
        ],
    }
    write_json(result, RESULTS_DIR / "ritel_error_analysis.json")
    return result
