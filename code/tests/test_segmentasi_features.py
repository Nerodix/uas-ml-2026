"""Pengujian unit khusus anti-leakage ulasan dan rekonsiliasi join Tugas 3 (Segmentasi)."""

from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from src.segmentasi.features import (
    BEHAVIORAL_FEATURE_GROUPS,
    BEHAVIORAL_FEATURES,
    build_customer_features_from_duckdb,
)


def _register_synthetic_segmentasi(con: duckdb.DuckDBPyConnection) -> None:
    """Daftarkan 5 tabel sintetis kecil dengan kasus akun baru, tanpa order, dan ulasan terlambat."""
    customers = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "signup_day": [1, 10, 500, 560],  # cust 4 daftar setelah cutoff 540
            "region_id": [1, 2, 3, 4],
            "acquisition_channel": [1, 2, 1, 3],
            "device_family": [1, 1, 2, 3],
            "notifications_on": [1, 0, 1, 1],
        }
    )
    products = pd.DataFrame(
        {
            "product_id": [10, 20],
            "category_id": [1, 2],
            "brand_id": [100, 200],
            "seller_id": [1000, 2000],
            "list_price_rp": [50_000, 100_000],
        }
    )
    tx = pd.DataFrame(
        {
            "order_id": [101, 102, 103],
            "customer_id": [1, 1, 4],
            "day": [535, 538, 570],
            "hour": [10, 23, 14],
            "product_id": [10, 20, 10],
            "quantity": [2, 1, 1],
            "voucher_id": [5, 0, 0],
            "discount_rp": [10_000, 0, 0],
            "shipping_rp": [0, 15_000, 10_000],
            "paid_rp": [90_000, 115_000, 60_000],
            "payment_method": [1, 2, 1],
        }
    )
    browse = pd.DataFrame(
        {
            "session_id": [1, 1, 2, 3],
            "customer_id": [
                1,
                1,
                2,
                4,
            ],  # cust 2: window shopper (browse tanpa order), cust 3: zero activity
            "day": [534, 534, 520, 565],
            "hour": [9, 9, 15, 11],
            "product_id": [10, 10, 20, 10],
            "event_type": [1, 3, 2, 1],
            "dwell_sec": [30, 45, 25, 15],
        }
    )
    # Order 101 (day=535) diulas day=539 (masuk cutoff 540).
    # Order 102 (day=538) diulas day=545 (terlambat -> WAJIB keluar di cutoff 540!).
    reviews = pd.DataFrame(
        {
            "order_id": [101, 102],
            "customer_id": [1, 1],
            "review_day": [539, 545],
            "stars": [5, 1],
            "topic": [1, 2],
        }
    )
    con.register("customers", customers)
    con.register("products", products)
    con.register("tx", tx)
    con.register("browse", browse)
    con.register("reviews", reviews)


def test_behavioral_feature_count_and_no_nominal_ids() -> None:
    assert len(BEHAVIORAL_FEATURES) >= 20
    assert len(BEHAVIORAL_FEATURE_GROUPS) >= 3
    forbidden = {"customer_id", "region_id", "product_id", "brand_id", "seller_id"}
    assert forbidden.isdisjoint(set(BEHAVIORAL_FEATURES))


def test_late_review_excluded_at_cutoff_540_and_included_at_630() -> None:
    con = duckdb.connect()
    _register_synthetic_segmentasi(con)

    df_540 = build_customer_features_from_duckdb(con, cutoff_day=540)
    # Pelanggan 4 (signup_day=560) belum ada pada cutoff 540 -> harus tepat 3 pelanggan.
    assert df_540["customer_id"].tolist() == [1, 2, 3]
    c1_540 = df_540.loc[df_540["customer_id"] == 1].iloc[0]
    # Hanya ulasan day=539 (bintang 5) yang boleh terlihat; ulasan day=545 (bintang 1) dilarang bocor!
    assert c1_540["avg_stars_filled"] == pytest.approx(5.0)
    assert c1_540["low_star_rate"] == pytest.approx(0.0)
    assert c1_540["review_rate"] == pytest.approx(0.5)

    # Pada cutoff 630, kedua ulasan (bintang 5 dan 1) masuk -> rata-rata 3,0 dan low_star_rate 0,5.
    df_630 = build_customer_features_from_duckdb(con, cutoff_day=630)
    assert df_630["customer_id"].tolist() == [1, 2, 3, 4]
    c1_630 = df_630.loc[df_630["customer_id"] == 1].iloc[0]
    assert c1_630["avg_stars_filled"] == pytest.approx(3.0)
    assert c1_630["low_star_rate"] == pytest.approx(0.5)
    assert c1_630["review_rate"] == pytest.approx(1.0)
    con.close()


def test_zero_order_and_window_shopper_customers_preserved_without_duplication() -> None:
    con = duckdb.connect()
    _register_synthetic_segmentasi(con)

    df_540 = build_customer_features_from_duckdb(con, cutoff_day=540)
    c2 = df_540.loc[df_540["customer_id"] == 2].iloc[0]
    c3 = df_540.loc[df_540["customer_id"] == 3].iloc[0]

    # Pelanggan 2: window shopper (has_order=0, has_browse=1).
    assert c2["has_order"] == 0.0
    assert c2["has_browse"] == 1.0
    assert c2["rfm_recency"] == 541.0
    # Pelanggan 3: tanpa aktivitas sama sekali (tetap hadir di baris output).
    assert c3["has_order"] == 0.0
    assert c3["has_browse"] == 0.0
    assert c3["total_orders"] == 0
    con.close()
