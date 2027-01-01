"""Pengujian unit untuk loader hemat memori, sentinel -1, dan fitur kausal Tugas 1 (Fraud)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.fraud.loader import (
    CAUSAL_ENGINEERED_FEATURES,
    SIGNAL_COLUMNS,
    transform_fraud_batch,
)


def _make_sample_fraud_batch() -> pd.DataFrame:
    data: dict[str, object] = {
        "event_id": [101, 102],
        "day": [1, 1],
        "is_fraud": [0, 1],
        "amount_rp": [100_000, 500_000],
        "reference_amount_rp": [50_000, 0],  # uji pembagi nol pada baris kedua
        "limit_rp": [1_000_000, 250_000],
        "basket_ref_rp": [100_000, 100_000],
        "channel": [0, 1],
        "preferred_channel": [0, 0],
        "region": [5, 8],
        "home_region": [5, 2],
        "guest_device": [0, 1],
        "acct_1d_txn": [1, 6],
        "acct_30d_txn": [30, 0],
        "acct_1d_value_k": [100, 500],
        "acct_30d_value_k": [3_000, 0],
        "dev_1d_txn": [1, 5],
        "dev_30d_txn": [30, 5],
        "shop_1d_txn": [10, 20],
        "shop_30d_txn": [300, 300],
        "acct_1d_new_device": [0, 3],
        "acct_7d_night": [0, 4],
        "acct_7d_txn": [5, 7],
    }
    for idx, col in enumerate(SIGNAL_COLUMNS):
        # Baris 0 punya 2 sentinel -1 (signal_01 dan signal_02); baris 1 punya 1 sentinel (signal_03).
        v0 = -1 if idx in (0, 1) else 50
        v1 = -1 if idx == 2 else 80
        data[col] = [v0, v1]
    return pd.DataFrame(data)


def test_sentinel_minus1_converted_to_nan_and_counted_accurately() -> None:
    df = _make_sample_fraud_batch()
    feats = list(SIGNAL_COLUMNS[:3]) + ["n_missing_signals"]
    mat = transform_fraud_batch(df, feats)

    assert mat.dtype == np.float32
    assert np.isnan(mat[0, 0]) and np.isnan(mat[0, 1]) and mat[0, 2] == 50.0
    assert mat[1, 0] == 80.0 and mat[1, 1] == 80.0 and np.isnan(mat[1, 2])
    assert mat[0, 3] == pytest.approx(2.0)
    assert mat[1, 3] == pytest.approx(1.0)


def test_causal_engineered_features_are_finite_even_on_zero_denominators() -> None:
    df = _make_sample_fraud_batch()
    mat = transform_fraud_batch(df, list(CAUSAL_ENGINEERED_FEATURES))

    assert mat.shape == (2, len(CAUSAL_ENGINEERED_FEATURES))
    assert np.isfinite(mat).all()
    # channel_mismatch: baris 0 = 0, baris 1 = 1; region_mismatch: baris 0 = 0, baris 1 = 1.
    ch_idx = CAUSAL_ENGINEERED_FEATURES.index("channel_mismatch")
    rg_idx = CAUSAL_ENGINEERED_FEATURES.index("region_mismatch")
    assert mat[0, ch_idx] == 0.0 and mat[1, ch_idx] == 1.0
    assert mat[0, rg_idx] == 0.0 and mat[1, rg_idx] == 1.0


def test_meta_and_target_columns_rejected_from_feature_matrix() -> None:
    df = _make_sample_fraud_batch()
    with pytest.raises(ValueError, match="dilarang"):
        transform_fraud_batch(df, ["amount_rp", "event_id"])
    with pytest.raises(ValueError, match="dilarang"):
        transform_fraud_batch(df, ["amount_rp", "is_fraud"])
