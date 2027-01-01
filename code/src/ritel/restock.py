"""Simulasi pemesanan kelipatan karton (tantangan tambahan ``stok.csv``) untuk Tugas 2.

Aturan domain:
- ``stok.csv`` hanya digunakan sesudah prediksi selesai (tidak pernah masuk fitur model).
- Biaya akhir periode: Rp1.000 per unit sisa (``c_o``) dan Rp4.000 per unit permintaan
  tidak terpenuhi (``c_u``), menghasilkan rasio kritis *newsvendor* ``q* = 4000 / 5000 = 0,80``.
- Pesanan dilakukan satu kali sebelum pekan pertama Desember dalam kelipatan ``isi_karton``
  penuh dan langsung tiba.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, RESULTS_DIR, RITEL_SPEC, SEED
from src.core.io import save_report_table, write_json
from src.core.metrics import compute_asymmetric_inventory_cost
from src.core.plotting import (
    FIGURE_WIDTH_IN,
    PALETTE,
    apply_comma_axis,
    configure_plot_style,
    format_id_number,
    save_figure,
)


def _compute_order_units(
    target_demand: np.ndarray,
    stok_awal: np.ndarray,
    isi_karton: np.ndarray,
    rounding: str = "ceil",
) -> np.ndarray:
    """Konversi kebutuhan bersih menjadi pesanan kelipatan karton penuh nonnegatif."""
    net_need = np.maximum(target_demand - stok_awal, 0.0)
    cartons_float = net_need / isi_karton
    cartons = np.rint(cartons_float) if rounding == "nearest" else np.ceil(cartons_float)
    return (np.maximum(cartons, 0.0) * isi_karton).astype(np.float64)


def _plot_restock_scenarios(scenario_df: pd.DataFrame, output_path: Path) -> Path:
    """Gambar perbandingan total biaya (miliar Rp) Kebijakan A vs B pada skenario risiko."""
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 2.7))

    scenarios = scenario_df["scenario_label"].tolist()
    cost_a = scenario_df["policy_a_cost_b_rp"].to_numpy(dtype=np.float64)
    cost_b = scenario_df["policy_b_cost_b_rp"].to_numpy(dtype=np.float64)

    x = np.arange(len(scenarios))
    w = 0.36
    bars_a = ax.bar(
        x - w / 2, cost_a, width=w, color=PALETTE["neutral"], label="Tanpa stok pengaman (A)"
    )
    bars_b = ax.bar(
        x + w / 2,
        cost_b,
        width=w,
        color=PALETTE["primary"],
        label="Stok pengaman kuantil 0,80 (B)",
    )
    for bar, val in zip(bars_a, cost_a, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.08,
            f"{format_id_number(val, 2)}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#495057",
        )
    for bar, val in zip(bars_b, cost_b, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.08,
            f"{format_id_number(val, 2)}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=PALETTE["primary"],
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=10, ha="right")
    ax.set_ylabel("Total biaya asimetris (miliar Rp)")
    ax.set_title("Simulasi Biaya Persediaan Desember 2024 (Sisa Rp1.000 vs Kurang Rp4.000)")
    ax.set_ylim(0, max(cost_a.max(), cost_b.max()) * 1.22)
    apply_comma_axis(ax, axis="y", decimals=1)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return save_figure(fig, output_path)


def run_restock_simulation(
    val_df: pd.DataFrame,
    val_pred: np.ndarray,
    test_df: pd.DataFrame,
    test_pred: np.ndarray,
    stok_df: pd.DataFrame,
    seed: int = SEED,
) -> dict[str, Any]:
    """Bandingkan kebijakan pemesanan tanpa *safety stock* vs *newsvendor* kuantil 0,80.

    Metode kalibrasi *safety stock* berbasis galat 4 pekan validasi:
    1. Agregasikan aktual dan prediksi 4 pekan validasi per ``(cabang, produk)`` menjadi
       rasio realisasi ``r_i = D_actual_4w / max(D_pred_4w, 1)``.
    2. Kelompokkan seri ke dalam 5 kuintil volume prediksi (agar seri *slow sellers* dengan
       varians relatif lebih lebar mendapat faktor pengaman sendiri, terpisah dari *fast sellers*).
    3. Hitung kuantil empiris ke-80 (``q* = 4000 / (4000 + 1000) = 0,80``) dari ``r_i`` pada
       setiap kuintil volume.
    4. Terapkan kedua kebijakan pada prediksi 4 pekan Desember 2024 + ``stok.csv``, lalu uji
       risikonya pada 4 skenario galat empiris (bootstrap normal, lonjakan permintaan +10%,
       permintaan melambat -10%, dan skenario ekstrem ekor kanan +20%).

    Args:
        val_df: Data validasi November 2024 (aktual 4 pekan).
        val_pred: Prediksi model terpilih pada validasi.
        test_df: Data uji Desember 2024.
        test_pred: Prediksi *refit* akhir untuk Desember 2024.
        stok_df: Data ``stok.csv`` (32.000 pasangan ``cabang, produk``).
        seed: Benih acak untuk skenario simulasi bootstrap.

    Returns:
        Ringkasan perbandingan kebijakan pemesanan dan risiko lintas skenario.
    """
    val_4w = (
        val_df[["cabang", "produk", "unit"]]
        .assign(pred=val_pred)
        .groupby(["cabang", "produk"], observed=True, as_index=False)
        .agg(actual_4w=("unit", "sum"), pred_4w=("pred", "sum"))
    )
    val_4w["rel_ratio"] = val_4w["actual_4w"] / np.maximum(val_4w["pred_4w"], 1.0)
    val_4w["vol_bin"], bin_edges = pd.qcut(
        val_4w["pred_4w"], q=5, labels=False, retbins=True, duplicates="drop"
    )
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    q_star = RITEL_SPEC.stockout_cost_rp / (
        RITEL_SPEC.stockout_cost_rp + RITEL_SPEC.leftover_cost_rp
    )
    bin_q80 = val_4w.groupby("vol_bin")["rel_ratio"].quantile(q_star).to_dict()
    bin_ratios = {
        int(b): grp["rel_ratio"].to_numpy(dtype=np.float64) for b, grp in val_4w.groupby("vol_bin")
    }

    test_4w = (
        test_df[["cabang", "produk"]]
        .assign(pred=test_pred)
        .groupby(["cabang", "produk"], observed=True, as_index=False)
        .agg(pred_4w=("pred", "sum"))
    )
    plan = stok_df.merge(test_4w, on=["cabang", "produk"], how="inner", validate="one_to_one")
    if len(plan) != RITEL_SPEC.rows_per_week:
        raise ValueError(
            "Penggabungan stok.csv dengan prediksi 4 pekan tidak berjumlah 32.000 baris."
        )

    plan["vol_bin"] = pd.cut(plan["pred_4w"], bins=bin_edges, labels=False).astype(int)
    plan["safety_factor"] = plan["vol_bin"].map(bin_q80).astype(np.float64)

    stok_awal = plan["stok_awal"].to_numpy(dtype=np.float64)
    isi_karton = plan["isi_karton"].to_numpy(dtype=np.float64)
    pred_4w = plan["pred_4w"].to_numpy(dtype=np.float64)
    target_b = pred_4w * plan["safety_factor"].to_numpy(dtype=np.float64)

    # Kebijakan A: tanpa stok pengaman (pembulatan ke kelipatan karton terdekat/ceil dari pred_4w).
    order_a = _compute_order_units(pred_4w, stok_awal, isi_karton, rounding="ceil")
    # Kebijakan B: stok pengaman newsvendor q*=0,80 dibulatkan ke kelipatan karton penuh.
    order_b = _compute_order_units(target_b, stok_awal, isi_karton, rounding="ceil")

    avail_a = stok_awal + order_a
    avail_b = stok_awal + order_b

    rng = np.random.default_rng(seed)
    vol_bins = plan["vol_bin"].to_numpy(dtype=np.int32)

    # Sampling 30 realisasi bootstrap galat empiris validasi per skenario untuk estimasi stabil.
    scenarios = [
        ("normal_empirical", "Galat empiris validasi (1,00x)", 1.00),
        ("soft_demand", "Permintaan melambat (0,90x)", 0.90),
        ("surge_demand", "Lonjakan akhir tahun (1,10x)", 1.10),
        ("high_surge", "Lonjakan kuat (1,20x)", 1.20),
    ]
    n_draws = 30
    scenario_rows: list[dict[str, Any]] = []

    for sc_key, sc_label, shift_mult in scenarios:
        costs_a: list[float] = []
        costs_b: list[float] = []
        stockout_a: list[float] = []
        stockout_b: list[float] = []
        leftover_a: list[float] = []
        leftover_b: list[float] = []

        for _ in range(n_draws):
            sampled_ratio = np.empty(len(plan), dtype=np.float64)
            for b_id, pool in bin_ratios.items():
                mask = vol_bins == b_id
                sampled_ratio[mask] = rng.choice(pool, size=int(np.sum(mask)), replace=True)
            sim_demand = np.maximum(pred_4w * sampled_ratio * shift_mult, 0.0)
            ca = compute_asymmetric_inventory_cost(sim_demand, avail_a)
            cb = compute_asymmetric_inventory_cost(sim_demand, avail_b)
            costs_a.append(ca["total_cost_rp"])
            costs_b.append(cb["total_cost_rp"])
            stockout_a.append(ca["stockout_units"])
            stockout_b.append(cb["stockout_units"])
            leftover_a.append(ca["leftover_units"])
            leftover_b.append(cb["leftover_units"])

        mean_a = float(np.mean(costs_a))
        mean_b = float(np.mean(costs_b))
        saving_rp = mean_a - mean_b
        saving_pct = 100.0 * saving_rp / mean_a if mean_a > 0 else 0.0
        scenario_rows.append(
            {
                "scenario": sc_key,
                "scenario_label": sc_label,
                "demand_multiplier": shift_mult,
                "policy_a_cost_rp": mean_a,
                "policy_b_cost_rp": mean_b,
                "policy_a_cost_b_rp": mean_a / 1e9,
                "policy_b_cost_b_rp": mean_b / 1e9,
                "saving_rp": saving_rp,
                "saving_pct": saving_pct,
                "policy_a_stockout_units": float(np.mean(stockout_a)),
                "policy_b_stockout_units": float(np.mean(stockout_b)),
                "policy_a_leftover_units": float(np.mean(leftover_a)),
                "policy_b_leftover_units": float(np.mean(leftover_b)),
            }
        )

    scenario_df = pd.DataFrame(scenario_rows)
    save_report_table(scenario_df, "ritel_restock_scenarios")

    fig_path = _plot_restock_scenarios(
        scenario_df,
        FIGURES_DIR / "ritel_restock_simulation.png",
    )

    result = {
        "critical_quantile": q_star,
        "safety_factors_by_volume_quintile": {
            str(k): round(float(v), 4) for k, v in bin_q80.items()
        },
        "december_plan_summary": {
            "total_predicted_4w_units": float(np.sum(pred_4w)),
            "total_stok_awal_units": float(np.sum(stok_awal)),
            "policy_a_total_order_units": float(np.sum(order_a)),
            "policy_b_total_order_units": float(np.sum(order_b)),
            "extra_safety_units": float(np.sum(order_b - order_a)),
            "policy_a_zero_order_series": int(np.sum(order_a == 0)),
            "policy_b_zero_order_series": int(np.sum(order_b == 0)),
        },
        "scenarios": scenario_rows,
        "figure_path": str(fig_path.relative_to(RESULTS_DIR.parent)),
    }
    write_json(result, RESULTS_DIR / "ritel_restock.json")
    return result
