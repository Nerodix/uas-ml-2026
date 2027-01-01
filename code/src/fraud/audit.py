"""Audit data, tren *fraud rate*, dan analisis sentinel ``-1`` untuk Tugas 1 (Fraud).

Menjalankan pemindaian sekali jalan (*single-pass*) via DuckDB pada seluruh 20 berkas
Parquet (4 juta latih, 500 ribu validasi, 500 ribu uji) untuk memeriksa:
- Pergeseran proporsi fraud antara periode latih (hari 1–160) dan validasi (hari 161–180),
  serta batas atas teoritis Recall@250 akibat kapasitas pemeriksaan harian 250 transaksi.
- Kolom mana saja dari 512 fitur yang menggunakan nilai sentinel ``-1``, proporsi hilangnya
  di latih vs validasi, serta apakah status hilang berkorelasi dengan label fraud.
- Tumpang-tindih entitas (``account_id``, ``merchant_id``, ``device_id``) lintas periode.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, FRAUD_SPEC, RESULTS_DIR, resolve_data_dir
from src.core.io import save_report_table, write_json
from src.core.plotting import (
    FIGURE_WIDTH_IN,
    PALETTE,
    apply_comma_axis,
    configure_plot_style,
    save_figure,
)


def _plot_fraud_audit(
    block_df: pd.DataFrame,
    signal_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Gambar figur audit dua panel: tren fraud rate per blok 10 hari dan audit sentinel -1."""
    configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(FIGURE_WIDTH_IN, 2.8),
        gridspec_kw={"width_ratios": [1.1, 1.0]},
    )

    tr_blk = block_df[block_df["d_end"] <= FRAUD_SPEC.train_days[1]]
    va_blk = block_df[block_df["d_start"] >= FRAUD_SPEC.val_days[0]]

    ax1.plot(
        tr_blk["d_end"],
        tr_blk["fraud_pct"],
        color=PALETTE["secondary"],
        marker="o",
        markersize=3.2,
        linewidth=1.5,
        label="Latih (hari 1–160)",
    )
    ax1.plot(
        va_blk["d_end"],
        va_blk["fraud_pct"],
        color=PALETTE["warning"],
        marker="s",
        markersize=4.5,
        linewidth=1.8,
        label="Validasi (hari 161–180)",
    )
    ax1.axhline(
        1.0,
        color=PALETTE["neutral"],
        linestyle="--",
        linewidth=1.1,
        label="Kapasitas 250/hari (1,00%)",
    )
    ax1.axvline(160.5, color="#868E96", linestyle=":", linewidth=0.9)
    ax1.set_xlabel("Hari akhir blok 10-harian")
    ax1.set_ylabel("Proporsi fraud (%)")
    ax1.set_title("Tren Fraud Rate vs Kapasitas Harian", fontsize=9.0)
    ax1.set_ylim(0.88, 1.24)
    apply_comma_axis(ax1, axis="y", decimals=2, suffix="%")
    ax1.legend(loc="upper left", fontsize=7.1)

    x2 = np.arange(len(signal_df))
    w = 0.38
    ax2.bar(
        x2 - w / 2,
        signal_df["tr_miss_pct"],
        width=w,
        color=PALETTE["primary"],
        label="Latih (-1)",
    )
    ax2.bar(
        x2 + w / 2,
        signal_df["va_miss_pct"],
        width=w,
        color=PALETTE["light_neutral"],
        label="Validasi (-1)",
    )
    ax2.set_xticks(x2[::2])
    ax2.set_xticklabels([f"S{i:02d}" for i in range(1, 17, 2)], fontsize=7.3)
    ax2.set_xlabel("Kolom telemetri (signal_01 s.d. signal_16)")
    ax2.set_ylabel("Proporsi sentinel -1 (%)")
    ax2.set_title("Laju Nilai Hilang (-1) Latih vs Validasi", fontsize=9.0)
    ax2.set_ylim(0, 10.5)
    apply_comma_axis(ax2, axis="y", decimals=0, suffix="%")
    ax2.legend(loc="upper right", fontsize=7.2)

    fig.tight_layout(w_pad=2.0)
    return save_figure(fig, output_path)


def run_fraud_audit(data_dir: Path | None = None) -> dict[str, Any]:
    """Jalankan audit lengkap dataset Tugas 1 secara hemat memori via DuckDB.

    Args:
        data_dir: Direktori root dataset UAS (opsional).

    Returns:
        Kamus hasil audit mencakup ringkasan split, tren 10-harian, batas atas teoritis
        Recall@250, audit sentinel ``-1``, serta tumpang-tindih entitas.
    """
    root = (data_dir or resolve_data_dir()) / FRAUD_SPEC.folder_name
    kamus = pd.read_csv(root / "fitur.csv")
    group_counts = kamus["group"].value_counts().to_dict()

    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")

    split_rows: list[dict[str, Any]] = []
    for split in ("train", "validation", "test"):
        has_y = split != "test"
        y_sql = (
            "SUM(is_fraud) AS n_fraud, AVG(CAST(is_fraud AS DOUBLE)) AS fraud_rate, "
            "AVG(CASE WHEN is_fraud = 1 THEN CAST(amount_rp AS DOUBLE) END) AS fraud_mean_amt, "
            "AVG(CASE WHEN is_fraud = 0 THEN CAST(amount_rp AS DOUBLE) END) AS normal_mean_amt"
            if has_y
            else "NULL AS n_fraud, NULL AS fraud_rate, NULL AS fraud_mean_amt, NULL AS normal_mean_amt"
        )
        row = (
            con.execute(
                f"""
                SELECT '{split}' AS split,
                       COUNT(*) AS n_rows,
                       MIN(day) AS min_day,
                       MAX(day) AS max_day,
                       COUNT(DISTINCT day) AS n_days,
                       COUNT(DISTINCT account_id) AS n_accounts,
                       COUNT(DISTINCT merchant_id) AS n_merchants,
                       COUNT(DISTINCT device_id) AS n_devices,
                       AVG(CAST(amount_rp AS DOUBLE)) AS mean_amount_rp,
                       {y_sql}
                FROM read_parquet('{root}/{split}/*.parquet')
                """
            )
            .df()
            .iloc[0]
            .to_dict()
        )
        split_rows.append(row)

    split_df = pd.DataFrame(split_rows)
    save_report_table(split_df, "fraud_audit_splits")

    block_df = con.execute(
        f"""
        SELECT ((day - 1) // 10) + 1 AS block_id,
               MIN(day) AS d_start,
               MAX(day) AS d_end,
               COUNT(*) AS n_rows,
               SUM(is_fraud) AS n_fraud,
               100.0 * AVG(CAST(is_fraud AS DOUBLE)) AS fraud_pct
        FROM (
            SELECT day, is_fraud FROM read_parquet('{root}/train/*.parquet')
            UNION ALL
            SELECT day, is_fraud FROM read_parquet('{root}/validation/*.parquet')
        )
        GROUP BY 1
        ORDER BY 1
        """
    ).df()
    save_report_table(block_df, "fraud_audit_10day_trend")

    # Audit sentinel -1 pada seluruh 16 kolom telemetri signal_01..signal_16.
    exprs_tr: list[str] = []
    exprs_va: list[str] = []
    for i in range(1, 17):
        col = f"signal_{i:02d}"
        exprs_tr.append(f"AVG(CASE WHEN {col} = -1 THEN 1.0 ELSE 0.0 END) AS m_{i:02d}")
        exprs_tr.append(
            f"AVG(CASE WHEN {col} = -1 THEN CAST(is_fraud AS DOUBLE) END) AS fm_{i:02d}"
        )
        exprs_tr.append(
            f"AVG(CASE WHEN {col} != -1 THEN CAST(is_fraud AS DOUBLE) END) AS fo_{i:02d}"
        )
        exprs_va.append(f"AVG(CASE WHEN {col} = -1 THEN 1.0 ELSE 0.0 END) AS vm_{i:02d}")

    tr_sig = (
        con.execute(f"SELECT {', '.join(exprs_tr)} FROM read_parquet('{root}/train/*.parquet')")
        .df()
        .iloc[0]
        .to_dict()
    )
    va_sig = (
        con.execute(
            f"SELECT {', '.join(exprs_va)} FROM read_parquet('{root}/validation/*.parquet')"
        )
        .df()
        .iloc[0]
        .to_dict()
    )

    signal_rows = [
        {
            "signal": f"signal_{i:02d}",
            "tr_miss_pct": round(100.0 * float(tr_sig[f"m_{i:02d}"]), 3),
            "va_miss_pct": round(100.0 * float(va_sig[f"vm_{i:02d}"]), 3),
            "fraud_rate_if_missing_pct": round(100.0 * float(tr_sig[f"fm_{i:02d}"] or 0.0), 3),
            "fraud_rate_if_observed_pct": round(100.0 * float(tr_sig[f"fo_{i:02d}"] or 0.0), 3),
        }
        for i in range(1, 17)
    ]
    signal_df = pd.DataFrame(signal_rows)
    save_report_table(signal_df, "fraud_audit_signals_sentinel")

    # Konfirmasi bahwa selain signal_01..16 tidak ada kolom fitur lain yang bernilai negatif.
    non_sig_cols = [c for c in kamus["feature"].tolist() if not c.startswith("signal_")]
    min_exprs = ", ".join(f"MIN({c}) AS min_{idx}" for idx, c in enumerate(non_sig_cols))
    mins_row = (
        con.execute(f"SELECT {min_exprs} FROM read_parquet('{root}/train/part-001.parquet')")
        .df()
        .iloc[0]
    )
    negative_non_signals = [
        non_sig_cols[idx] for idx in range(len(non_sig_cols)) if float(mins_row[f"min_{idx}"]) < 0
    ]

    entity_overlap: dict[str, dict[str, float]] = {}
    for col in ("account_id", "merchant_id", "device_id"):
        res = con.execute(
            f"""
            WITH tr AS (SELECT DISTINCT {col} FROM read_parquet('{root}/train/*.parquet')),
                 va AS (SELECT DISTINCT {col} FROM read_parquet('{root}/validation/*.parquet')),
                 te AS (SELECT DISTINCT {col} FROM read_parquet('{root}/test/*.parquet'))
            SELECT
                (SELECT COUNT(*) FROM va WHERE {col} IN (SELECT {col} FROM tr)) * 1.0
                    / (SELECT COUNT(*) FROM va),
                (SELECT COUNT(*) FROM te WHERE {col} IN (SELECT {col} FROM tr UNION SELECT {col} FROM va)) * 1.0
                    / (SELECT COUNT(*) FROM te)
            """
        ).fetchone()
        entity_overlap[col] = {
            "val_seen_in_train": float(res[0]),
            "test_seen_in_train_val": float(res[1]),
        }
    con.close()

    val_info = split_rows[1]
    val_total_capacity = int(val_info["n_days"]) * FRAUD_SPEC.daily_review_capacity
    val_n_fraud = int(val_info["n_fraud"])
    recall_ceiling = min(1.0, val_total_capacity / val_n_fraud)

    fig_path = _plot_fraud_audit(block_df, signal_df, FIGURES_DIR / "fraud_audit_rate_signals.png")

    result = {
        "feature_group_counts": {str(k): int(v) for k, v in group_counts.items()},
        "splits": split_rows,
        "train_fraud_rate": float(split_rows[0]["fraud_rate"]),
        "val_fraud_rate": float(val_info["fraud_rate"]),
        "val_fraud_rate_relative_shift_pct": float(
            100.0 * (float(val_info["fraud_rate"]) / float(split_rows[0]["fraud_rate"]) - 1.0)
        ),
        "val_review_capacity_total": val_total_capacity,
        "val_n_fraud": val_n_fraud,
        "val_recall_at_250_theoretical_ceiling": recall_ceiling,
        "val_unavoidable_missed_fraud_floor": max(0, val_n_fraud - val_total_capacity),
        "signals_with_sentinel_minus1": [f"signal_{i:02d}" for i in range(1, 17)],
        "negative_non_signal_columns_sample": negative_non_signals,
        "signal_treatment": (
            "Konversi nilai sentinel -1 menjadi NaN (native missing split pada GBDT; "
            "imputasi median train pada model linear SGD) ditambah fitur agregat n_missing_signals."
        ),
        "signal_audit": signal_rows,
        "entity_overlap": entity_overlap,
        "figure_path": str(fig_path.relative_to(RESULTS_DIR.parent)),
    }
    write_json(result, RESULTS_DIR / "fraud_audit.json")
    return result
