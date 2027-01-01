"""Rekayasa fitur RFM dan perilaku multi-sumber (35 fitur) untuk Tugas 3 (Segmentasi).

Kontrak keutuhan data dan anti-leakage:
1. Setiap tabel sumber (``transactions``, ``browsing_history``, ``customer_reviews``)
   diagregasi secara **terpisah** ke tingkat ``customer_id`` sebelum ``LEFT JOIN``
   satu-ke-satu ke tabel pelanggan, sehingga tidak pernah terjadi ledakan Cartesian
   dan pelanggan tanpa pesanan tetap dipertahankan.
2. Pada batas waktu ``cutoff_day`` (misalnya hari 540 untuk validasi temporal atau
   hari 630 untuk model penuh), pelanggan disaring ``signup_day <= cutoff_day``,
   pesanan dan interaksi disaring ``day <= cutoff_day``, serta ulasan disaring ketat
   dengan ``review_day <= cutoff_day`` (mencegah kebocoran ulasan terlambat 1–14 hari).
3. Lama keanggotaan (``tenure_days``) dipisahkan dari intensitas aktivitas melalui
   normalisasi laju per 30 hari dan rasio recency relatif.
4. Tidak ada kolom kode ID nominal (``customer_id``, ``region_id``, ``product_id``,
   ``brand_id``, ``seller_id``) yang dipakai sebagai jarak numerik.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import SEGMENTASI_SPEC, resolve_data_dir
from src.core.guards import (
    assert_max_not_after_cutoff,
    assert_reconciled_totals,
    assert_unique_key,
)

RFM_FEATURES: list[str] = [
    "rfm_recency",
    "rfm_frequency",
    "rfm_monetary",
]

BEHAVIORAL_FEATURE_GROUPS: dict[str, list[str]] = {
    "transaksi_dinamika": [
        "orders_per_30d",
        "spend_per_30d",
        "active_days_per_30d",
        "avg_order_value",
        "avg_quantity",
        "recency_days",
        "recency_ratio_tenure",
        "orders_last_90d",
        "spend_last_90d",
        "active_days_last_90d",
        "order_trend_90d_ratio",
        "weekend_order_share",
        "night_order_share",
        "free_shipping_share",
    ],
    "promosi_voucher": [
        "voucher_order_rate",
        "avg_discount_rate",
        "voucher_spend_share",
        "distinct_vouchers_per_order",
    ],
    "produk_kategori": [
        "n_distinct_categories",
        "category_entropy",
        "top_category_share",
        "avg_list_price_rp",
        "n_distinct_brands",
    ],
    "browsing_aplikasi": [
        "browse_events_per_30d",
        "browse_sessions_per_30d",
        "browse_events_last_90d",
        "browse_recency_ratio",
        "avg_dwell_sec",
        "cart_add_rate",
        "wishlist_rate",
        "share_rate",
        "order_to_session_ratio",
    ],
    "ulasan_profil": [
        "review_rate",
        "avg_stars_filled",
        "low_star_rate",
        "has_order",
        "has_browse",
        "notifications_on",
    ],
}

BEHAVIORAL_FEATURES: list[str] = [
    col for cols in BEHAVIORAL_FEATURE_GROUPS.values() for col in cols
]

# Fitur miring kanan yang ditransformasi log1p sebelum penskalaan.
LOG1P_FEATURES: tuple[str, ...] = (
    "orders_per_30d",
    "spend_per_30d",
    "active_days_per_30d",
    "avg_order_value",
    "avg_quantity",
    "recency_days",
    "orders_last_90d",
    "spend_last_90d",
    "active_days_last_90d",
    "order_trend_90d_ratio",
    "n_distinct_categories",
    "avg_list_price_rp",
    "n_distinct_brands",
    "browse_events_per_30d",
    "browse_sessions_per_30d",
    "browse_events_last_90d",
    "avg_dwell_sec",
    "order_to_session_ratio",
)


def build_customer_features_from_duckdb(
    con: duckdb.DuckDBPyConnection,
    cutoff_day: int,
) -> pd.DataFrame:
    """Bangun matriks fitur per pelanggan (RFM + 38 fitur perilaku) hingga ``cutoff_day``.

    Fungsi ini menerima koneksi DuckDB yang sudah mendaftarkan view ``customers``,
    ``products``, ``tx``, ``browse``, dan ``reviews``, sehingga mudah diuji baik pada
    dataset penuh maupun pada data sintetis di unit test.

    Args:
        con: Koneksi DuckDB dengan lima view tabel sumber terdaftar.
        cutoff_day: Hari batas akhir inklusif (misalnya 540 atau 630).

    Returns:
        DataFrame dengan satu baris per pelanggan (``signup_day <= cutoff_day``),
        terurut berdasarkan ``customer_id``, memuat ``customer_id``, ``tenure_days``,
        ``RFM_FEATURES``, dan ``BEHAVIORAL_FEATURES``.
    """
    prev_90_start = max(1, cutoff_day - 179)
    last_90_start = max(1, cutoff_day - 89)

    # Verifikasi batas waktu review sebelum agregasi untuk mencegah kebocoran ulasan terlambat.
    max_rev_day = con.execute(
        f"SELECT MAX(review_day) FROM reviews WHERE review_day <= {cutoff_day}"
    ).fetchone()[0]
    if max_rev_day is not None:
        assert_max_not_after_cutoff(
            np.array([max_rev_day]), cutoff_day, context=f"reviews review_day <= {cutoff_day}"
        )

    # Totalkan sebelum agregasi untuk rekonsiliasi int64 eksak setelah LEFT JOIN.
    pre_tx = con.execute(
        f"""
        SELECT COUNT(*) AS n_ord, COALESCE(SUM(CAST(t.paid_rp AS BIGINT)), 0) AS sum_paid
        FROM tx t
        JOIN customers c ON t.customer_id = c.customer_id
        WHERE c.signup_day <= {cutoff_day} AND t.day <= {cutoff_day}
        """
    ).fetchone()
    pre_br = con.execute(
        f"""
        SELECT COUNT(*) AS n_ev, COALESCE(SUM(CAST(b.dwell_sec AS BIGINT)), 0) AS sum_dwell
        FROM browse b
        JOIN customers c ON b.customer_id = c.customer_id
        WHERE c.signup_day <= {cutoff_day} AND b.day <= {cutoff_day}
        """
    ).fetchone()

    # 1. Agregasi terpisah transaksi + produk + voucher (day <= cutoff_day).
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE agg_tx AS
        WITH filtered AS (
            SELECT
                t.customer_id,
                t.day,
                t.hour,
                t.quantity,
                t.voucher_id,
                CAST(t.discount_rp AS DOUBLE) AS discount_rp,
                CAST(t.shipping_rp AS DOUBLE) AS shipping_rp,
                CAST(t.paid_rp AS BIGINT) AS paid_rp,
                CAST(p.list_price_rp AS DOUBLE) AS list_price_rp,
                p.category_id,
                p.brand_id
            FROM tx t
            JOIN products p ON t.product_id = p.product_id
            WHERE t.day <= {cutoff_day}
        ),
        cat_counts AS (
            SELECT customer_id, category_id, COUNT(*) AS cat_n
            FROM filtered
            GROUP BY 1, 2
        ),
        cat_stats AS (
            SELECT customer_id,
                   COUNT(*) AS n_distinct_categories,
                   MAX(cat_n) * 1.0 / SUM(cat_n) AS top_category_share,
                   -SUM((cat_n * 1.0 / tot_n) * LN(cat_n * 1.0 / tot_n)) AS category_entropy
            FROM (
                SELECT customer_id, category_id, cat_n,
                       SUM(cat_n) OVER (PARTITION BY customer_id) AS tot_n
                FROM cat_counts
            )
            GROUP BY 1
        ),
        base_agg AS (
            SELECT
                customer_id,
                COUNT(*) AS total_orders,
                SUM(paid_rp) AS total_paid_rp,
                COUNT(DISTINCT day) AS total_active_days,
                MAX(day) AS last_order_day,
                AVG(CAST(paid_rp AS DOUBLE)) AS avg_order_value,
                AVG(CAST(quantity AS DOUBLE)) AS avg_quantity,
                SUM(CASE WHEN day >= {last_90_start} THEN 1 ELSE 0 END) AS orders_last_90d,
                SUM(CASE WHEN day >= {last_90_start} THEN paid_rp ELSE 0 END) AS spend_last_90d,
                COUNT(DISTINCT CASE WHEN day >= {last_90_start} THEN day ELSE NULL END) AS active_days_last_90d,
                SUM(CASE WHEN day >= {prev_90_start} AND day < {last_90_start} THEN 1 ELSE 0 END) AS orders_prev_90d,
                AVG(CASE WHEN ((day - 1) % 7) IN (5, 6) THEN 1.0 ELSE 0.0 END) AS weekend_order_share,
                AVG(CASE WHEN hour >= 22 OR hour <= 5 THEN 1.0 ELSE 0.0 END) AS night_order_share,
                AVG(CASE WHEN shipping_rp = 0 THEN 1.0 ELSE 0.0 END) AS free_shipping_share,
                AVG(CASE WHEN voucher_id > 0 THEN 1.0 ELSE 0.0 END) AS voucher_order_rate,
                AVG(discount_rp / NULLIF(list_price_rp * quantity, 0.0)) AS avg_discount_rate,
                SUM(CASE WHEN voucher_id > 0 THEN paid_rp ELSE 0 END) * 1.0 / NULLIF(SUM(paid_rp), 0) AS voucher_spend_share,
                COUNT(DISTINCT CASE WHEN voucher_id > 0 THEN voucher_id ELSE NULL END) * 1.0 / COUNT(*) AS distinct_vouchers_per_order,
                AVG(list_price_rp) AS avg_list_price_rp,
                COUNT(DISTINCT brand_id) AS n_distinct_brands
            FROM filtered
            GROUP BY 1
        )
        SELECT b.*, c.n_distinct_categories, c.top_category_share, c.category_entropy
        FROM base_agg b
        JOIN cat_stats c ON b.customer_id = c.customer_id
        """
    )

    # 2. Agregasi terpisah interaksi aplikasi (day <= cutoff_day).
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE agg_browse AS
        SELECT
            customer_id,
            COUNT(*) AS total_browse_events,
            COUNT(DISTINCT session_id) AS total_browse_sessions,
            SUM(CAST(dwell_sec AS BIGINT)) AS total_dwell_sec,
            MAX(day) AS last_browse_day,
            SUM(CASE WHEN day >= {last_90_start} THEN 1 ELSE 0 END) AS browse_events_last_90d,
            AVG(CAST(dwell_sec AS DOUBLE)) AS avg_dwell_sec,
            AVG(CASE WHEN event_type = 3 THEN 1.0 ELSE 0.0 END) AS cart_add_rate,
            AVG(CASE WHEN event_type = 2 THEN 1.0 ELSE 0.0 END) AS wishlist_rate,
            AVG(CASE WHEN event_type = 4 THEN 1.0 ELSE 0.0 END) AS share_rate
        FROM browse
        WHERE day <= {cutoff_day}
        GROUP BY 1
        """
    )

    # 3. Agregasi terpisah ulasan (ketat review_day <= cutoff_day!).
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE agg_reviews AS
        SELECT
            customer_id,
            COUNT(*) AS total_reviews,
            AVG(CAST(stars AS DOUBLE)) AS avg_stars,
            AVG(CASE WHEN stars <= 2 THEN 1.0 ELSE 0.0 END) AS low_star_rate
        FROM reviews
        WHERE review_day <= {cutoff_day}
        GROUP BY 1
        """
    )

    # Gabungkan satu-ke-satu ke pelanggan terdaftar <= cutoff_day.
    df = con.execute(
        f"""
        SELECT
            c.customer_id,
            c.signup_day,
            ({cutoff_day} - c.signup_day + 1) AS tenure_days,
            CAST(c.notifications_on AS TINYINT) AS notifications_on,
            COALESCE(t.total_orders, 0) AS total_orders,
            COALESCE(t.total_paid_rp, 0) AS total_paid_rp,
            COALESCE(t.total_active_days, 0) AS total_active_days,
            COALESCE(t.last_order_day, 0) AS last_order_day,
            COALESCE(t.avg_order_value, 0.0) AS avg_order_value,
            COALESCE(t.avg_quantity, 0.0) AS avg_quantity,
            COALESCE(t.orders_last_90d, 0) AS orders_last_90d,
            COALESCE(t.spend_last_90d, 0) AS spend_last_90d,
            COALESCE(t.active_days_last_90d, 0) AS active_days_last_90d,
            COALESCE(t.orders_prev_90d, 0) AS orders_prev_90d,
            COALESCE(t.weekend_order_share, 0.0) AS weekend_order_share,
            COALESCE(t.night_order_share, 0.0) AS night_order_share,
            COALESCE(t.free_shipping_share, 0.0) AS free_shipping_share,
            COALESCE(t.voucher_order_rate, 0.0) AS voucher_order_rate,
            COALESCE(t.avg_discount_rate, 0.0) AS avg_discount_rate,
            COALESCE(t.voucher_spend_share, 0.0) AS voucher_spend_share,
            COALESCE(t.distinct_vouchers_per_order, 0.0) AS distinct_vouchers_per_order,
            COALESCE(t.n_distinct_categories, 0) AS n_distinct_categories,
            COALESCE(t.top_category_share, 0.0) AS top_category_share,
            COALESCE(t.category_entropy, 0.0) AS category_entropy,
            COALESCE(t.avg_list_price_rp, 0.0) AS avg_list_price_rp,
            COALESCE(t.n_distinct_brands, 0) AS n_distinct_brands,
            COALESCE(b.total_browse_events, 0) AS total_browse_events,
            COALESCE(b.total_browse_sessions, 0) AS total_browse_sessions,
            COALESCE(b.total_dwell_sec, 0) AS total_dwell_sec,
            COALESCE(b.last_browse_day, 0) AS last_browse_day,
            COALESCE(b.browse_events_last_90d, 0) AS browse_events_last_90d,
            COALESCE(b.avg_dwell_sec, 0.0) AS avg_dwell_sec,
            COALESCE(b.cart_add_rate, 0.0) AS cart_add_rate,
            COALESCE(b.wishlist_rate, 0.0) AS wishlist_rate,
            COALESCE(b.share_rate, 0.0) AS share_rate,
            COALESCE(r.total_reviews, 0) AS total_reviews,
            r.avg_stars AS avg_stars_raw,
            COALESCE(r.low_star_rate, 0.0) AS low_star_rate
        FROM customers c
        LEFT JOIN agg_tx t ON c.customer_id = t.customer_id
        LEFT JOIN agg_browse b ON c.customer_id = b.customer_id
        LEFT JOIN agg_reviews r ON c.customer_id = r.customer_id
        WHERE c.signup_day <= {cutoff_day}
        ORDER BY c.customer_id
        """
    ).df()

    assert_unique_key(df["customer_id"], "customer_id", f"customer_features(day={cutoff_day})")
    assert_reconciled_totals(
        int(pre_tx[0]),
        int(df["total_orders"].sum()),
        int(pre_tx[1]),
        int(df["total_paid_rp"].astype(np.int64).sum()),
        context=f"customer_features tx (day={cutoff_day})",
    )
    assert_reconciled_totals(
        int(pre_br[0]),
        int(df["total_browse_events"].sum()),
        int(pre_br[1]),
        int(df["total_dwell_sec"].astype(np.int64).sum()),
        context=f"customer_features browse (day={cutoff_day})",
    )

    tenure = df["tenure_days"].to_numpy(dtype=np.float64)
    tenure_months = np.maximum(tenure / 30.0, 1.0 / 30.0)
    orders = df["total_orders"].to_numpy(dtype=np.float64)
    spend = df["total_paid_rp"].to_numpy(dtype=np.float64)
    active_days = df["total_active_days"].to_numpy(dtype=np.float64)
    last_ord = df["last_order_day"].to_numpy(dtype=np.int64)
    last_br = df["last_browse_day"].to_numpy(dtype=np.int64)
    br_events = df["total_browse_events"].to_numpy(dtype=np.float64)
    br_sessions = df["total_browse_sessions"].to_numpy(dtype=np.float64)

    has_order = (orders > 0).astype(np.float32)
    has_browse = (br_events > 0).astype(np.float32)

    # RFM baseline sesuai notebook awal (penanda cutoff_day + 1 untuk tanpa pesanan).
    df["rfm_recency"] = np.where(last_ord > 0, cutoff_day - last_ord, cutoff_day + 1).astype(
        np.float32
    )
    df["rfm_frequency"] = orders.astype(np.float32)
    df["rfm_monetary"] = spend.astype(np.float32)

    # Fitur perilaku dinormalisasi terhadap lama keanggotaan agar terpisah dari tenure.
    recency_capped = np.where(last_ord > 0, cutoff_day - last_ord, tenure).astype(np.float64)
    browse_recency_capped = np.where(last_br > 0, cutoff_day - last_br, tenure).astype(np.float64)

    df["orders_per_30d"] = (orders / tenure_months).astype(np.float32)
    df["spend_per_30d"] = (spend / tenure_months).astype(np.float32)
    df["active_days_per_30d"] = (active_days / tenure_months).astype(np.float32)
    df["recency_days"] = recency_capped.astype(np.float32)
    df["recency_ratio_tenure"] = np.clip(recency_capped / tenure, 0.0, 1.0).astype(np.float32)
    df["order_trend_90d_ratio"] = (
        (df["orders_last_90d"].to_numpy(dtype=np.float64) + 0.5)
        / (df["orders_prev_90d"].to_numpy(dtype=np.float64) + 0.5)
    ).astype(np.float32)

    df["browse_events_per_30d"] = (br_events / tenure_months).astype(np.float32)
    df["browse_sessions_per_30d"] = (br_sessions / tenure_months).astype(np.float32)
    df["browse_recency_ratio"] = np.clip(browse_recency_capped / tenure, 0.0, 1.0).astype(
        np.float32
    )
    df["order_to_session_ratio"] = np.clip(orders / (br_sessions + 1.0), 0.0, 20.0).astype(
        np.float32
    )

    df["review_rate"] = np.where(
        orders > 0, df["total_reviews"] / np.maximum(orders, 1.0), 0.0
    ).astype(np.float32)
    mean_stars = float(df["avg_stars_raw"].mean()) if df["avg_stars_raw"].notna().any() else 4.0
    df["avg_stars_filled"] = df["avg_stars_raw"].fillna(mean_stars).astype(np.float32)
    df["has_order"] = has_order
    df["has_browse"] = has_browse

    for col in BEHAVIORAL_FEATURES:
        df[col] = df[col].astype(np.float32)

    # Pastikan tidak ada ID nominal dalam daftar fitur clustering.
    forbidden = {"customer_id", "region_id", "product_id", "brand_id", "seller_id", "order_id"}
    if forbidden.intersection(BEHAVIORAL_FEATURES):
        raise ValueError(
            f"Kolom ID nominal ditemukan di fitur: {forbidden.intersection(BEHAVIORAL_FEATURES)}"
        )

    keep_cols = [
        "customer_id",
        "signup_day",
        "tenure_days",
        "total_orders",
        "total_paid_rp",
        "total_browse_events",
        *RFM_FEATURES,
        *BEHAVIORAL_FEATURES,
    ]
    return df[keep_cols]


def load_customer_features(cutoff_day: int, data_dir: Path | None = None) -> pd.DataFrame:
    """Bangun matriks fitur pelanggan dari berkas Parquet asli hingga ``cutoff_day``.

    Args:
        cutoff_day: Hari batas akhir inklusif (540 untuk validasi temporal, 630 untuk penuh).
        data_dir: Direktori root dataset UAS (opsional).

    Returns:
        DataFrame fitur lengkap yang siap untuk penskalaan dan reduksi dimensi.
    """
    root = (data_dir or resolve_data_dir()) / SEGMENTASI_SPEC.folder_name
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute(f"CREATE VIEW customers AS SELECT * FROM read_parquet('{root}/customers.parquet')")
    con.execute(f"CREATE VIEW products AS SELECT * FROM read_parquet('{root}/products.parquet')")
    con.execute(
        f"CREATE VIEW reviews AS SELECT * FROM read_parquet('{root}/customer_reviews.parquet')"
    )
    con.execute(f"CREATE VIEW tx AS SELECT * FROM read_parquet('{root}/transactions/*.parquet')")
    con.execute(
        f"CREATE VIEW browse AS SELECT * FROM read_parquet('{root}/browsing_history/*.parquet')"
    )
    try:
        return build_customer_features_from_duckdb(con, cutoff_day=cutoff_day)
    finally:
        con.close()


def load_future_90d_outcomes(
    cutoff_day: int = SEGMENTASI_SPEC.temporal_val_cutoff_day,
    end_day: int = SEGMENTASI_SPEC.full_cutoff_day,
    data_dir: Path | None = None,
) -> pd.DataFrame:
    """Hitung perilaku aktual 90 hari berikutnya (hari 541–630) bagi pelanggan ``signup_day <= 540``.

    Digunakan untuk mengevaluasi separasi prediktif out-of-sample segmen pada periode
    yang belum terlihat (``orders_90d``, ``paid_rp_90d``, ``active_days_90d``).

    Args:
        cutoff_day: Hari terakhir periode pembentukan fitur (baku: 540).
        end_day: Hari terakhir periode evaluasi masa depan (baku: 630).
        data_dir: Direktori root dataset UAS (opsional).

    Returns:
        DataFrame sejajar urutan ``customer_id`` dengan kolom ``orders_90d``, ``paid_rp_90d``,
        dan ``active_days_90d``.
    """
    root = (data_dir or resolve_data_dir()) / SEGMENTASI_SPEC.folder_name
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    df = con.execute(
        f"""
        WITH elig AS (
            SELECT customer_id
            FROM read_parquet('{root}/customers.parquet')
            WHERE signup_day <= {cutoff_day}
        ),
        fut AS (
            SELECT customer_id,
                   COUNT(*) AS orders_90d,
                   SUM(CAST(paid_rp AS BIGINT)) AS paid_rp_90d,
                   COUNT(DISTINCT day) AS active_days_90d
            FROM read_parquet('{root}/transactions/*.parquet')
            WHERE day > {cutoff_day} AND day <= {end_day}
            GROUP BY 1
        )
        SELECT e.customer_id,
               COALESCE(f.orders_90d, 0) AS orders_90d,
               COALESCE(f.paid_rp_90d, 0) AS paid_rp_90d,
               COALESCE(f.active_days_90d, 0) AS active_days_90d
        FROM elig e
        LEFT JOIN fut f ON e.customer_id = f.customer_id
        ORDER BY e.customer_id
        """
    ).df()
    con.close()
    return df
