"""Pengujian unit untuk seluruh metrik evaluasi Tugas 1, 2, dan 3."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.core.metrics import (
    compute_asymmetric_inventory_cost,
    compute_daily_review_metrics,
    compute_forecast_metrics,
    compute_pairwise_stability,
    compute_split_half_temporal_r2,
    compute_wape,
    select_daily_top_k,
)


def test_select_daily_top_k_tie_break_prefers_smaller_event_id() -> None:
    days = np.array([1, 1, 1, 1, 2, 2, 2])
    event_ids = np.array([30, 10, 20, 40, 200, 100, 150])
    probs = np.array([0.8, 0.8, 0.8, 0.95, 0.5, 0.5, 0.9])

    # Hari 1 (k=2): id 40 (0.95) dan id 10 (0.8, terkecil di antara seri 10/20/30).
    # Hari 2 (k=2): id 150 (0.9) dan id 100 (0.5, terkecil di antara seri 100/200).
    mask = select_daily_top_k(days, event_ids, probs, k=2)
    chosen_ids = set(event_ids[mask].tolist())
    assert chosen_ids == {40, 10, 150, 100}


def test_compute_daily_review_metrics_aggregates_across_days() -> None:
    days = np.array([1, 1, 1, 2, 2, 2])
    event_ids = np.array([1, 2, 3, 4, 5, 6])
    probs = np.array([0.9, 0.7, 0.1, 0.8, 0.6, 0.2])
    y_true = np.array([1, 0, 1, 1, 1, 0])
    amounts = np.array([100.0, 50.0, 300.0, 200.0, 400.0, 20.0])

    # Top-1 per hari: hari 1 -> id 1 (fraud, 100), hari 2 -> id 4 (fraud, 200).
    res = compute_daily_review_metrics(y_true, probs, days, event_ids, amounts_rp=amounts, k=1)
    assert res.n_reviewed == 2
    assert res.n_caught == 2
    assert res.false_alarms == 0
    assert res.missed_fraud == 2
    assert res.precision_at_k == pytest.approx(1.0)
    assert res.recall_at_k == pytest.approx(0.5)
    assert res.rupiah_recall_at_k == pytest.approx(300.0 / 1000.0)


def test_compute_wape_and_forecast_metrics() -> None:
    actual = np.array([0.0, 10.0, 20.0, 70.0])
    pred = np.array([2.0, 8.0, 25.0, 65.0])
    # |diff| = [2, 2, 5, 5] -> sum = 14, total actual = 100 -> WAPE = 14%
    metrics = compute_forecast_metrics(actual, pred)
    assert metrics.wape_pct == pytest.approx(14.0)
    assert metrics.mae == pytest.approx(3.5)
    assert metrics.bias == pytest.approx(0.0)

    with pytest.raises(ValueError, match="negatif"):
        compute_wape(actual, np.array([-0.1, 10.0, 20.0, 70.0]))


def test_compute_asymmetric_inventory_cost() -> None:
    demand = np.array([100.0, 50.0])
    stock = np.array([90.0, 70.0])
    # Item 1: stockout 10 * 4000 = 40_000; Item 2: leftover 20 * 1000 = 20_000.
    cost = compute_asymmetric_inventory_cost(demand, stock)
    assert cost["stockout_cost_rp"] == pytest.approx(40_000.0)
    assert cost["leftover_cost_rp"] == pytest.approx(20_000.0)
    assert cost["total_cost_rp"] == pytest.approx(60_000.0)


def test_split_half_temporal_r2_distinguishes_signal_from_random() -> None:
    rng = np.random.default_rng(42)
    n = 1_000
    true_seg = np.repeat([0, 1, 2, 3], n // 4)
    base = np.array([0.0, 2.0, 10.0, 40.0])[true_seg]
    future = pd.DataFrame(
        {
            "orders_90d": base + rng.uniform(0, 1, size=n),
            "paid_rp_90d": base * 50_000 + rng.uniform(0, 10_000, size=n),
            "active_days_90d": np.minimum(base, 30.0) + rng.uniform(0, 0.5, size=n),
        }
    )

    good = compute_split_half_temporal_r2(true_seg, future, seed=42)
    shuffled = compute_split_half_temporal_r2(rng.permutation(true_seg), future, seed=42)

    assert good.mean_r2 > 0.90
    assert shuffled.mean_r2 < 0.05


def test_pairwise_stability_is_permutation_invariant() -> None:
    run1 = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    # Tukar semua nomor segmen (0->7, 1->4, 2->9, 3->1) tanpa mengubah keanggotaan.
    run2 = np.array([7, 7, 4, 4, 9, 9, 1, 1])
    run3 = np.array([2, 2, 0, 0, 3, 3, 1, 1])

    stab = compute_pairwise_stability([run1, run2, run3])
    assert stab["ari_mean"] == pytest.approx(1.0)
    assert stab["nmi_mean"] == pytest.approx(1.0)
    assert stab["n_pairs"] == 3
