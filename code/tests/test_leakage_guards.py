"""Pengujian unit untuk guard anti-kebocoran waktu dan rekonsiliasi join."""

from __future__ import annotations

import pandas as pd
import pytest

from src.core.guards import (
    assert_max_not_after_cutoff,
    assert_reconciled_totals,
    assert_unique_key,
)


def test_cutoff_guard_catches_future_review_day() -> None:
    valid_days = pd.Series([120, 400, 540])
    assert_max_not_after_cutoff(valid_days, cutoff=540, context="review_day validasi")

    leaked_days = pd.Series([120, 540, 543])
    with pytest.raises(ValueError, match="Kebocoran waktu"):
        assert_max_not_after_cutoff(leaked_days, cutoff=540, context="review_day validasi")


def test_cutoff_guard_catches_future_retail_week() -> None:
    cutoff = pd.Timestamp("2024-11-03")
    valid_weeks = pd.Series(pd.to_datetime(["2024-10-14", "2024-10-21", "2024-10-28"]))
    assert_max_not_after_cutoff(valid_weeks, cutoff=cutoff, context="fitur lag ritel")

    leaked_weeks = pd.Series(pd.to_datetime(["2024-10-28", "2024-11-04"]))
    with pytest.raises(ValueError, match="Kebocoran waktu"):
        assert_max_not_after_cutoff(leaked_weeks, cutoff=cutoff, context="fitur lag ritel")


def test_unique_key_and_reconciliation_guards() -> None:
    assert_unique_key(pd.Series([1, 2, 3]), "customer_id", "agg_orders")
    with pytest.raises(ValueError, match="tidak unik"):
        assert_unique_key(pd.Series([1, 2, 2]), "customer_id", "agg_orders")

    assert_reconciled_totals(10_000_000, 10_000_000, 999_999_999_999, 999_999_999_999, "orders")
    with pytest.raises(ValueError, match="Rekonsiliasi total eksak"):
        assert_reconciled_totals(100, 100, 50_000, 49_999, "orders")
