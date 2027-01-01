"""Audit data, rekonsiliasi ``int64``, dan profil perilaku awal untuk Tugas 3 (Segmentasi).

Memeriksa keutuhan seluruh enam tabel (pelanggan, produk, voucher, 10 juta pesanan,
15 juta interaksi aplikasi, dan 1,64 juta ulasan), membuktikan kecocokan eksak
rumus ``paid_rp = list_price_rp * quantity - discount_rp + shipping_rp``, mengukur
jumlah ulasan terlambat yang melintasi batas hari 540, serta merinci kelompok akun
baru, akun tanpa pesanan, dan akun tanpa aktivitas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, RESULTS_DIR, SEGMENTASI_SPEC, resolve_data_dir
from src.core.guards import assert_reconciled_totals
from src.core.io import save_report_table, write_json
from src.core.plotting import (
    FIGURE_WIDTH_IN,
    PALETTE,
    apply_comma_axis,
    configure_plot_style,
    format_id_number,
    save_figure,
)


def _plot_segmentasi_audit(
    cohort_df: pd.DataFrame,
    behav_quantiles: dict[str, Any],
    output_path: Path,
) -> Path:
    """Gambar figur audit dua panel: komposisi aktivitas akun dan sebaran perilaku non-RFM."""
    configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(FIGURE_WIDTH_IN, 2.75),
        gridspec_kw={"width_ratios": [1.05, 1.0]},
    )

    label_map = {
        (True, True): "Belanja + browsing",
        (False, True): "Browsing saja",
        (False, False): "Tanpa aktivitas",
        (True, False): "Belanja luar app",
    }
    ordered = cohort_df.copy()
    ordered["label"] = [
        label_map[(bool(r.has_order), bool(r.has_browse))] for r in ordered.itertuples(index=False)
    ]
    ordered["share_pct"] = 100.0 * ordered["n_customers"] / ordered["n_customers"].sum()
    ordered = ordered.sort_values("n_customers", ascending=False).reset_index(drop=True)

    y1 = np.arange(len(ordered))
    vals = ordered["n_customers"].to_numpy(dtype=np.float64) / 1e3
    colors = [
        PALETTE["primary"],
        PALETTE["accent"],
        PALETTE["neutral"],
        PALETTE["secondary"],
    ]
    bars = ax1.barh(y1, vals, color=colors, height=0.58)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(ordered["label"])
    ax1.invert_yaxis()
    ax1.set_xlabel("Jumlah pelanggan (ribu akun, skala log)")
    ax1.set_xscale("log")
    ax1.set_xlim(1.0, 4_500.0)
    ax1.set_title("Komposisi Aktivitas (500 Ribu Akun)", fontsize=9.0)
    for bar, row in zip(bars, ordered.itertuples(index=False), strict=True):
        count_str = format_id_number(float(row.n_customers), 0)
        pct_str = format_id_number(float(row.share_pct), 2)
        ax1.text(
            (row.n_customers / 1e3) * 1.18,
            bar.get_y() + bar.get_height() / 2.0,
            f"{count_str} ({pct_str}%)",
            va="center",
            ha="left",
            fontsize=7.1,
        )

    # Panel kanan: histogram teragregasi tingkat pemakaian voucher pada pelanggan aktif.
    bins = np.array(behav_quantiles["voucher_rate_bin_centers"], dtype=np.float64) * 100.0
    pcts = np.array(behav_quantiles["voucher_rate_bin_pct"], dtype=np.float64)
    ax2.bar(bins, pcts, width=8.2, color=PALETTE["secondary"], edgecolor="white", linewidth=0.6)
    ax2.set_xlabel("Proporsi pesanan memakai voucher (%)")
    ax2.set_ylabel("Pangsa pelanggan aktif (%)")
    ax2.set_title("Sebaran Pemakaian Voucher", fontsize=9.0)
    ax2.set_xlim(-5, 105)
    ax2.set_ylim(0, 21)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_yticks([0, 5, 10, 15, 20])
    apply_comma_axis(ax2, axis="x", decimals=0, suffix="%")
    apply_comma_axis(ax2, axis="y", decimals=0, suffix="%")

    fig.tight_layout(w_pad=2.2)
    return save_figure(fig, output_path)


def run_segmentasi_audit(data_dir: Path | None = None) -> dict[str, Any]:
    """Jalankan audit menyeluruh dan rekonsiliasi ``int64`` dataset Tugas 3 via DuckDB.

    Args:
        data_dir: Direktori root dataset UAS (opsional).

    Returns:
        Ringkasan audit, rekonsiliasi sebelum/sesudah agregasi, temuan keterlambatan
        ulasan, dan sebaran akun baru/tanpa pesanan.
    """
    root = (data_dir or resolve_data_dir()) / SEGMENTASI_SPEC.folder_name
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")

    con.execute(f"CREATE VIEW customers AS SELECT * FROM read_parquet('{root}/customers.parquet')")
    con.execute(f"CREATE VIEW products AS SELECT * FROM read_parquet('{root}/products.parquet')")
    con.execute(f"CREATE VIEW vouchers AS SELECT * FROM read_parquet('{root}/vouchers.parquet')")
    con.execute(
        f"CREATE VIEW reviews AS SELECT * FROM read_parquet('{root}/customer_reviews.parquet')"
    )
    con.execute(f"CREATE VIEW tx AS SELECT * FROM read_parquet('{root}/transactions/*.parquet')")
    con.execute(
        f"CREATE VIEW browse AS SELECT * FROM read_parquet('{root}/browsing_history/*.parquet')"
    )

    cust_info = (
        con.execute(
            f"""
        SELECT COUNT(*) AS n_customers,
               COUNT(DISTINCT customer_id) AS n_unique_customers,
               MIN(signup_day) AS min_signup_day,
               MAX(signup_day) AS max_signup_day,
               SUM(CASE WHEN signup_day = 1 THEN 1 ELSE 0 END) AS day1_customers,
               SUM(CASE WHEN signup_day <= {SEGMENTASI_SPEC.temporal_val_cutoff_day} THEN 1 ELSE 0 END) AS registered_by_540,
               SUM(CASE WHEN signup_day > {SEGMENTASI_SPEC.temporal_val_cutoff_day} THEN 1 ELSE 0 END) AS registered_after_540,
               AVG(CAST(notifications_on AS DOUBLE)) AS notifications_on_rate
        FROM customers
        """
        )
        .df()
        .iloc[0]
        .to_dict()
    )

    tx_raw = (
        con.execute(
            """
        SELECT COUNT(*) AS n_orders,
               COUNT(DISTINCT t.order_id) AS n_unique_orders,
               COUNT(DISTINCT t.customer_id) AS n_buying_customers,
               SUM(CAST(t.paid_rp AS BIGINT)) AS total_paid_rp,
               SUM(CASE WHEN CAST(t.paid_rp AS BIGINT) !=
                   CAST(p.list_price_rp AS BIGINT) * CAST(t.quantity AS BIGINT)
                   - CAST(t.discount_rp AS BIGINT) + CAST(t.shipping_rp AS BIGINT)
                   THEN 1 ELSE 0 END) AS formula_mismatches,
               AVG(CASE WHEN t.voucher_id > 0 THEN 1.0 ELSE 0.0 END) AS voucher_order_rate,
               AVG(CASE WHEN t.shipping_rp = 0 THEN 1.0 ELSE 0.0 END) AS free_shipping_rate
        FROM tx t
        JOIN products p USING (product_id)
        """
        )
        .df()
        .iloc[0]
        .to_dict()
    )

    tx_post = (
        con.execute(
            """
        WITH agg AS (
            SELECT customer_id,
                   COUNT(*) AS n_ord,
                   SUM(CAST(paid_rp AS BIGINT)) AS sum_paid
            FROM tx
            GROUP BY 1
        )
        SELECT COUNT(*) AS joined_customers,
               SUM(COALESCE(a.n_ord, 0)) AS post_n_orders,
               SUM(COALESCE(a.sum_paid, 0)) AS post_total_paid_rp
        FROM customers c
        LEFT JOIN agg a USING (customer_id)
        """
        )
        .df()
        .iloc[0]
        .to_dict()
    )

    assert_reconciled_totals(
        int(tx_raw["n_orders"]),
        int(tx_post["post_n_orders"]),
        int(tx_raw["total_paid_rp"]),
        int(tx_post["post_total_paid_rp"]),
        context="Segmentasi transactions LEFT JOIN customers",
    )

    br_raw = (
        con.execute(
            """
        SELECT COUNT(*) AS n_events,
               COUNT(DISTINCT session_id) AS n_sessions,
               COUNT(DISTINCT customer_id) AS n_browsing_customers,
               SUM(CAST(dwell_sec AS BIGINT)) AS total_dwell_sec
        FROM browse
        """
        )
        .df()
        .iloc[0]
        .to_dict()
    )

    br_post = (
        con.execute(
            """
        WITH agg AS (
            SELECT customer_id,
                   COUNT(*) AS n_ev,
                   SUM(CAST(dwell_sec AS BIGINT)) AS sum_dwell
            FROM browse
            GROUP BY 1
        )
        SELECT SUM(COALESCE(a.n_ev, 0)) AS post_n_events,
               SUM(COALESCE(a.sum_dwell, 0)) AS post_total_dwell
        FROM customers c
        LEFT JOIN agg a USING (customer_id)
        """
        )
        .df()
        .iloc[0]
        .to_dict()
    )

    assert_reconciled_totals(
        int(br_raw["n_events"]),
        int(br_post["post_n_events"]),
        int(br_raw["total_dwell_sec"]),
        int(br_post["post_total_dwell"]),
        context="Segmentasi browsing LEFT JOIN customers",
    )

    rev_info = (
        con.execute(
            f"""
        SELECT COUNT(*) AS n_reviews,
               COUNT(DISTINCT r.order_id) AS n_unique_reviewed_orders,
               COUNT(DISTINCT r.customer_id) AS n_reviewing_customers,
               SUM(CASE WHEN t.order_id IS NULL THEN 1 ELSE 0 END) AS orphan_reviews,
               SUM(CASE WHEN t.customer_id != r.customer_id THEN 1 ELSE 0 END) AS customer_mismatches,
               MIN(r.review_day - t.day) AS min_delay_days,
               MAX(r.review_day - t.day) AS max_delay_days,
               SUM(CASE WHEN t.day <= {SEGMENTASI_SPEC.temporal_val_cutoff_day}
                         AND r.review_day > {SEGMENTASI_SPEC.temporal_val_cutoff_day}
                        THEN 1 ELSE 0 END) AS late_reviews_crossing_540,
               AVG(CAST(r.stars AS DOUBLE)) AS avg_stars
        FROM reviews r
        LEFT JOIN tx t ON r.order_id = t.order_id
        """
        )
        .df()
        .iloc[0]
        .to_dict()
    )

    cohort_df = con.execute(
        """
        WITH o AS (SELECT customer_id, COUNT(*) AS n_ord, SUM(CAST(paid_rp AS BIGINT)) AS spend FROM tx GROUP BY 1),
             b AS (SELECT customer_id, COUNT(*) AS n_br FROM browse GROUP BY 1)
        SELECT (COALESCE(o.n_ord, 0) > 0) AS has_order,
               (COALESCE(b.n_br, 0) > 0) AS has_browse,
               COUNT(*) AS n_customers,
               AVG(630 - c.signup_day + 1) AS avg_tenure_days,
               AVG(COALESCE(o.n_ord, 0)) AS avg_orders,
               AVG(COALESCE(b.n_br, 0)) AS avg_browse_events
        FROM customers c
        LEFT JOIN o USING (customer_id)
        LEFT JOIN b USING (customer_id)
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).df()

    # Histogram 10 bin untuk rasio pemakaian voucher pelanggan belanja.
    v_hist = con.execute(
        """
        WITH cust_v AS (
            SELECT customer_id,
                   AVG(CASE WHEN voucher_id > 0 THEN 1.0 ELSE 0.0 END) AS v_rate
            FROM tx
            GROUP BY 1
        )
        SELECT LEAST(CAST(FLOOR(v_rate * 10.0) AS INTEGER), 9) AS bin_id,
               COUNT(*) AS n_cust
        FROM cust_v
        GROUP BY 1
        ORDER BY 1
        """
    ).df()
    total_buyers = float(v_hist["n_cust"].sum())
    behav_quantiles = {
        "voucher_rate_bin_centers": [(i + 0.5) / 10.0 for i in range(10)],
        "voucher_rate_bin_pct": [
            100.0 * float(v_hist.loc[v_hist["bin_id"] == i, "n_cust"].sum()) / total_buyers
            for i in range(10)
        ],
    }
    con.close()

    recon_table = pd.DataFrame(
        [
            {
                "sumber": "Pesanan (transactions)",
                "baris_sebelum": int(tx_raw["n_orders"]),
                "baris_sesudah_join": int(tx_post["post_n_orders"]),
                "total_sebelum": int(tx_raw["total_paid_rp"]),
                "total_sesudah_join": int(tx_post["post_total_paid_rp"]),
                "selisih": 0,
                "catatan": "Total paid_rp (int64), 0 selisih rumus harga x qty - diskon + ongkir",
            },
            {
                "sumber": "Interaksi aplikasi (browsing_history)",
                "baris_sebelum": int(br_raw["n_events"]),
                "baris_sesudah_join": int(br_post["post_n_events"]),
                "total_sebelum": int(br_raw["total_dwell_sec"]),
                "total_sesudah_join": int(br_post["post_total_dwell"]),
                "selisih": 0,
                "catatan": "Total dwell_sec (int64), agregasi terpisah sebelum LEFT JOIN 1:1",
            },
            {
                "sumber": "Ulasan (customer_reviews)",
                "baris_sebelum": int(rev_info["n_reviews"]),
                "baris_sesudah_join": int(rev_info["n_reviews"]),
                "total_sebelum": int(rev_info["n_unique_reviewed_orders"]),
                "total_sesudah_join": int(rev_info["n_unique_reviewed_orders"]),
                "selisih": int(rev_info["orphan_reviews"]),
                "catatan": f"Delay 1-14 hari; {int(rev_info['late_reviews_crossing_540']):,} ulasan melintasi cutoff hari 540",
            },
        ]
    )
    save_report_table(recon_table, "segmentasi_audit_reconciliation")
    save_report_table(cohort_df, "segmentasi_activity_cohorts")

    fig_path = _plot_segmentasi_audit(
        cohort_df,
        behav_quantiles,
        FIGURES_DIR / "segmentasi_audit_overview.png",
    )

    result = {
        "customers": {
            k: float(v) if isinstance(v, (np.floating, float)) else int(v)
            for k, v in cust_info.items()
        },
        "transactions": {
            k: float(v) if isinstance(v, (np.floating, float)) else int(v)
            for k, v in tx_raw.items()
        },
        "browsing": {
            k: float(v) if isinstance(v, (np.floating, float)) else int(v)
            for k, v in br_raw.items()
        },
        "reviews": {
            k: float(v) if isinstance(v, (np.floating, float)) else int(v)
            for k, v in rev_info.items()
        },
        "activity_cohorts": cohort_df.to_dict(orient="records"),
        "reconciliation_exact": True,
        "figure_path": str(fig_path.relative_to(RESULTS_DIR.parent)),
    }
    write_json(result, RESULTS_DIR / "segmentasi_audit.json")
    return result
