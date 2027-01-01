"""Simulasi antrean harian 250/hari, kurva trade-off, keterbatasan metrik, dan analisis SHAP Tugas 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, FRAUD_SPEC, RESULTS_DIR
from src.core.io import save_report_table, write_json
from src.core.metrics import compute_daily_review_metrics, select_daily_top_k
from src.core.plotting import (
    FIGURE_WIDTH_IN,
    PALETTE,
    apply_comma_axis,
    configure_plot_style,
    format_id_number,
    save_figure,
)
from src.fraud.loader import load_fraud_feature_matrix


def _plot_fraud_models(
    models_summary: dict[str, Any],
    recall_ceiling: float,
    output_path: Path,
) -> Path:
    """Gambar perbandingan Daily Recall@250 dan Average Precision seluruh model."""
    configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH_IN, 3.3), sharey=True)

    # Urutkan tampilannya dari baseline sampai model terbaik (kecuali duplikat skor mentah).
    rows = [r for r in models_summary["models"] if "mentah" not in r["model"]]
    best_name = models_summary["selected_model"]
    short_names = [
        r["model"]
        .replace("SGD Streaming ", "SGD ")
        .replace("LightGBM ", "LGBM ")
        .replace("XGBoost hist ", "XGB ")
        .replace(" (Top-80 terpilih)", " (Top-80)")
        .replace(" (Top-80, under 1:10 + Bayes)", " (Under 1:10)")
        .replace(" (526 lengkap + rasio)", " (526 penuh)")
        for r in rows
    ]
    rec_pct = [r["recall_at_250"] * 100.0 for r in rows]
    ap_pct = [r["average_precision"] * 100.0 for r in rows]
    y = np.arange(len(rows))
    colors = [
        PALETTE["neutral"]
        if r["model"].startswith("SGD")
        else (PALETTE["primary"] if r["model"] == best_name else PALETTE["secondary"])
        for r in rows
    ]

    bars1 = ax1.barh(y, rec_pct, color=colors, height=0.62)
    ax1.axvline(
        recall_ceiling * 100.0,
        color=PALETTE["warning"],
        linestyle="--",
        linewidth=1.1,
    )
    ax1.text(
        recall_ceiling * 100.0 - 2.0,
        0.1,
        f"Batas kapasitas\n({format_id_number(recall_ceiling * 100, 1)}%)",
        ha="right",
        va="top",
        fontsize=6.9,
        color=PALETTE["warning"],
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_names, fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Daily Recall@250 (%)")
    ax1.set_title("Recall Antrean 250/Hari", fontsize=9.0)
    ax1.set_xlim(0, 102)
    ax1.set_xticks([0, 25, 50, 75, 100])
    apply_comma_axis(ax1, axis="x", decimals=0, suffix="%")
    for bar, v in zip(bars1, rec_pct, strict=True):
        ax1.text(
            v + 1.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{format_id_number(v, 1)}%",
            va="center",
            fontsize=7.0,
        )

    bars2 = ax2.barh(y, ap_pct, color=colors, height=0.62)
    ax2.set_xlabel("Average Precision / PR-AUC (%)")
    ax2.set_title("Average Precision (Global)", fontsize=9.0)
    ax2.set_xlim(0, max(ap_pct) * 1.22)
    apply_comma_axis(ax2, axis="x", decimals=0, suffix="%")
    for bar, v in zip(bars2, ap_pct, strict=True):
        ax2.text(
            v + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{format_id_number(v, 1)}%",
            va="center",
            fontsize=7.0,
        )

    fig.tight_layout(w_pad=1.6)
    return save_figure(fig, output_path)


def _plot_queue_tradeoff_and_daily(
    tradeoff_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Gambar kurva trade-off kapasitas K=50..1000 dan capaian harian hari 161–180."""
    configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH_IN, 2.85))

    k_vals = tradeoff_df["k_per_day"].to_numpy()
    ax1.plot(
        k_vals,
        tradeoff_df["recall_at_k"] * 100.0,
        color=PALETTE["primary"],
        marker="o",
        markersize=3.6,
        linewidth=1.7,
        label="Recall fraud (%)",
    )
    ax1.plot(
        k_vals,
        tradeoff_df["precision_at_k"] * 100.0,
        color=PALETTE["accent"],
        marker="s",
        markersize=3.4,
        linewidth=1.5,
        linestyle="--",
        label="Precision antrean (%)",
    )
    ax1.axvline(250, color=PALETTE["warning"], linestyle=":", linewidth=1.2)
    ax1.text(268, 6, "Kapasitas\n250/hari", fontsize=7.0, color=PALETTE["warning"])
    ax1.set_xlabel("Kapasitas pemeriksaan per hari (K)")
    ax1.set_ylabel("Persentase (%)")
    ax1.set_title("Trade-Off Precision vs Recall Lintas K", fontsize=9.0)
    ax1.set_ylim(0, 78)
    apply_comma_axis(ax1, axis="y", decimals=0, suffix="%")
    ax1.legend(loc="upper right", fontsize=7.0)

    days = daily_df["day"].to_numpy()
    ax2.bar(
        days,
        daily_df["n_true_fraud"],
        color=PALETTE["light_neutral"],
        width=0.72,
        label="Total fraud harian",
    )
    ax2.bar(
        days,
        daily_df["n_caught"],
        color=PALETTE["primary"],
        width=0.72,
        label="Tertangkap top-250",
    )
    ax2.axhline(
        250, color=PALETTE["warning"], linestyle="--", linewidth=1.0, label="Batas 250 tinjauan"
    )
    ax2.set_xlabel("Hari validasi (161–180)")
    ax2.set_ylabel("Jumlah transaksi fraud")
    ax2.set_title("Deteksi Harian Antrean Top-250", fontsize=9.0)
    ax2.set_xticks(range(161, 181, 3))
    ax2.set_ylim(0, max(daily_df["n_true_fraud"].max(), 260) * 1.44)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.5, columnspacing=0.9)

    fig.tight_layout(w_pad=1.8)
    return save_figure(fig, output_path)


def _plot_error_shap(
    fa_case: dict[str, Any],
    fn_case: dict[str, Any],
    output_path: Path,
) -> Path:
    """Gambar kontribusi lokal TreeSHAP (log-odds) untuk 1 False Alarm dan 1 Missed Fraud."""
    configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH_IN, 3.0))

    for ax, case, title in (
        (
            ax1,
            fa_case,
            f"False Alarm (ID {fa_case['event_id']}, p={format_id_number(fa_case['probability'], 3)})",
        ),
        (
            ax2,
            fn_case,
            f"Missed Fraud (ID {fn_case['event_id']}, p={format_id_number(fn_case['probability'], 4)})",
        ),
    ):
        drivers = case["top_shap_drivers"][:7]
        names = [f"{d['feature']} ({format_id_number(d['value'], 1)})" for d in drivers]
        vals = [d["shap_log_odds"] for d in drivers]
        y = np.arange(len(names))
        cols = [PALETTE["warning"] if v > 0 else PALETTE["secondary"] for v in vals]
        ax.barh(y, vals, color=cols, height=0.62)
        ax.axvline(0.0, color="#495057", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=6.9)
        ax.invert_yaxis()
        ax.set_xlabel("Kontribusi SHAP (log-odds)")
        ax.set_title(title, fontsize=8.4)
        apply_comma_axis(ax, axis="x", decimals=1)

    fig.tight_layout(w_pad=1.8)
    return save_figure(fig, output_path)


def run_fraud_queue_and_error_analysis(
    val_meta: pd.DataFrame,
    val_probs: dict[str, np.ndarray],
    models_summary: dict[str, Any],
    top80_features: list[str],
    lgb_top_model: lgb.LGBMClassifier,
    recall_ceiling: float,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Simulasikan antrean 250/hari, uji keterbatasan metrik, dan bedah 1 FA + 1 FN via TreeSHAP."""
    selected_name = models_summary["selected_model"]
    probs_sel = val_probs[selected_name]
    y_val = val_meta["is_fraud"].to_numpy(dtype=np.int8)
    days_val = val_meta["day"].to_numpy()
    ids_val = val_meta["event_id"].to_numpy()
    amt_val = val_meta["amount_rp"].to_numpy(dtype=np.float64)

    # 1. Kurva trade-off kapasitas K = 50..1000.
    capacities = (50, 100, 150, 200, 250, 350, 500, 750, 1_000)
    tradeoff_rows = [
        compute_daily_review_metrics(
            y_val, probs_sel, days_val, ids_val, amounts_rp=amt_val, k=k
        ).to_dict()
        for k in capacities
    ]
    tradeoff_df = pd.DataFrame(tradeoff_rows)
    save_report_table(tradeoff_df, "fraud_queue_tradeoff")

    # 2. Rincian harian pada K=250 (hari 161..180).
    sel_mask_250 = select_daily_top_k(
        days_val, ids_val, probs_sel, k=FRAUD_SPEC.daily_review_capacity
    )
    daily_rows: list[dict[str, Any]] = []
    for d in sorted(np.unique(days_val)):
        dm = days_val == d
        n_true = int(np.sum(y_val[dm] == 1))
        n_cat = int(np.sum(sel_mask_250[dm] & (y_val[dm] == 1)))
        n_rev = int(np.sum(sel_mask_250[dm]))
        daily_rows.append(
            {
                "day": int(d),
                "n_reviewed": n_rev,
                "n_true_fraud": n_true,
                "n_caught": n_cat,
                "false_alarms": n_rev - n_cat,
                "missed_fraud": n_true - n_cat,
                "precision_at_250": n_cat / n_rev,
                "recall_at_250": n_cat / n_true if n_true > 0 else 0.0,
            }
        )
    daily_df = pd.DataFrame(daily_rows)
    save_report_table(daily_df, "fraud_daily_queue_250")

    # 3. Contoh nyata keterbatasan Daily Recall@250 pada validasi:
    # (a) Ranking berdasarkan expected loss (p * amount_rp) vs probabilitas (p):
    #     menangkap lebih banyak nilai rupiah tetapi menurunkan Recall@250 berbasis jumlah kasus!
    exp_loss_scores = probs_sel * amt_val
    exp_loss_norm = exp_loss_scores / (float(np.max(exp_loss_scores)) + 1e-12)
    m_prob = compute_daily_review_metrics(
        y_val, probs_sel, days_val, ids_val, amounts_rp=amt_val, k=250
    )
    m_eloss = compute_daily_review_metrics(
        y_val, exp_loss_norm, days_val, ids_val, amounts_rp=amt_val, k=250
    )

    # (b) Skor undersampling mentah vs terkalibrasi Bayes: Recall@250 persis sama, LogLoss beda jauh.
    raw_us = next(r for r in models_summary["models"] if "mentah" in r["model"])
    cal_us = next(r for r in models_summary["models"] if "Bayes" in r["model"])

    metric_limitation = {
        "prob_ranking_recall_at_250": m_prob.recall_at_k,
        "prob_ranking_rupiah_recall_at_250": m_prob.rupiah_recall_at_k,
        "expected_loss_ranking_recall_at_250": m_eloss.recall_at_k,
        "expected_loss_ranking_rupiah_recall_at_250": m_eloss.rupiah_recall_at_k,
        "rupiah_gain_from_expected_loss_pp": 100.0
        * ((m_eloss.rupiah_recall_at_k or 0.0) - (m_prob.rupiah_recall_at_k or 0.0)),
        "count_recall_drop_from_expected_loss_pp": 100.0
        * (m_eloss.recall_at_k - m_prob.recall_at_k),
        "undersampled_raw_recall_at_250": raw_us["recall_at_250"],
        "undersampled_cal_recall_at_250": cal_us["recall_at_250"],
        "undersampled_raw_log_loss": raw_us["log_loss"],
        "undersampled_cal_log_loss": cal_us["log_loss"],
        "best_by_recall_at_250": models_summary["selected_model"],
        "best_by_ap": models_summary["best_by_ap"],
        "best_by_rupiah_recall": models_summary["best_by_rupiah_recall"],
        "best_by_log_loss": models_summary["best_by_log_loss"],
    }

    # 4. Error Analysis: 1 False Alarm terkuat + 1 Missed Fraud bernilai besar dengan lokal TreeSHAP.
    fa_candidates = np.flatnonzero(sel_mask_250 & (y_val == 0))
    fa_idx = int(fa_candidates[np.argmax(probs_sel[fa_candidates])])

    # Pilih missed fraud di luar top-250 dengan probabilitas rendah & nominal tinggi (> Rp500rb) agar bermakna.
    fn_candidates = np.flatnonzero((~sel_mask_250) & (y_val == 1) & (amt_val >= 500_000))
    if len(fn_candidates) == 0:
        fn_candidates = np.flatnonzero((~sel_mask_250) & (y_val == 1))
    # Ambil kuantil ke-15 probabilitas terendah dari missed fraud bernominal >= Rp500rb (kasus nyata sulit di-rank).
    fn_order = fn_candidates[np.argsort(probs_sel[fn_candidates])]
    fn_idx = int(fn_order[min(len(fn_order) // 6, len(fn_order) - 1)])

    # Hitung peringkat harian masing-masing kasus dan TreeSHAP lokal dari model LightGBM Top-80.
    x_va_top, _ = load_fraud_feature_matrix(("validation",), top80_features, data_dir=data_dir)
    cases_x = x_va_top[[fa_idx, fn_idx]]
    shap_raw = lgb_top_model.booster_.predict(cases_x, pred_contrib=True)

    def _summarize_case(
        row_idx: int, shap_vec: np.ndarray, x_row: np.ndarray, case_type: str
    ) -> dict[str, Any]:
        d_val = int(days_val[row_idx])
        dm = np.flatnonzero(days_val == d_val)
        order = np.lexsort((ids_val[dm], -probs_sel[dm]))
        day_rank = int(np.flatnonzero(dm[order] == row_idx)[0]) + 1
        contrib = shap_vec[:-1]  # elemen terakhir adalah bias/base value
        top_j = np.argsort(np.abs(contrib))[::-1][:10]
        drivers = [
            {
                "feature": top80_features[int(j)],
                "value": float(x_row[int(j)]) if np.isfinite(x_row[int(j)]) else -1.0,
                "shap_log_odds": round(float(contrib[int(j)]), 4),
            }
            for j in top_j
        ]
        return {
            "case_type": case_type,
            "event_id": int(ids_val[row_idx]),
            "day": d_val,
            "second": int(val_meta["second"].iloc[row_idx]),
            "amount_rp": int(amt_val[row_idx]),
            "is_fraud": int(y_val[row_idx]),
            "probability": float(probs_sel[row_idx]),
            "daily_rank": day_rank,
            "in_top_250": bool(sel_mask_250[row_idx]),
            "shap_base_value": round(float(shap_vec[-1]), 4),
            "top_shap_drivers": drivers,
        }

    fa_case = _summarize_case(fa_idx, shap_raw[0], cases_x[0], "false_alarm")
    fn_case = _summarize_case(fn_idx, shap_raw[1], cases_x[1], "missed_fraud")

    fig_models = _plot_fraud_models(
        models_summary, recall_ceiling, FIGURES_DIR / "fraud_model_comparison.png"
    )
    fig_queue = _plot_queue_tradeoff_and_daily(
        tradeoff_df, daily_df, FIGURES_DIR / "fraud_queue_tradeoff.png"
    )
    fig_shap = _plot_error_shap(fa_case, fn_case, FIGURES_DIR / "fraud_error_shap.png")

    result = {
        "selected_model": selected_name,
        "queue_tradeoff": tradeoff_rows,
        "daily_250_summary": {
            "days": int(len(daily_df)),
            "caught_min": int(daily_df["n_caught"].min()),
            "caught_median": float(daily_df["n_caught"].median()),
            "caught_max": int(daily_df["n_caught"].max()),
            "precision_min": float(daily_df["precision_at_250"].min()),
            "precision_max": float(daily_df["precision_at_250"].max()),
        },
        "metric_limitation": metric_limitation,
        "false_alarm_case": fa_case,
        "missed_fraud_case": fn_case,
        "figures": [
            str(fig_models.relative_to(RESULTS_DIR.parent)),
            str(fig_queue.relative_to(RESULTS_DIR.parent)),
            str(fig_shap.relative_to(RESULTS_DIR.parent)),
        ],
    }
    write_json(result, RESULTS_DIR / "fraud_error_and_queue.json")
    return result
