"""Baseline wajib 4 pekan terakhir dan evaluator tersegmen untuk Tugas 2 (Ritel).

Baseline wajib UAS: rata-rata penjualan empat pekan terakhir sebelum batas waktu
(*cutoff*) untuk setiap pasangan ``(cabang, produk)``, diulang bernilai sama pada
keempat pekan peramalan.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.core.guards import assert_max_not_after_cutoff
from src.core.metrics import compute_forecast_metrics


def predict_trailing_4w_baseline(
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    cutoff_date: str | pd.Timestamp,
) -> np.ndarray:
    """Hitung prediksi baseline rata-rata 4 pekan terakhir per ``(cabang, produk)``.

    Nilai yang sama digunakan untuk keempat pekan target secara serentak tanpa
    memperbarui riwayat dengan penjualan pekan 1–3.

    Args:
        history_df: Data historis yang memuat kolom ``awal_pekan``, ``cabang``,
            ``produk``, dan ``unit``.
        target_df: Data target 4 pekan yang urutannya dipertahankan.
        cutoff_date: Tanggal batas akhir inklusif (misalnya ``"2024-11-03"``).

    Returns:
        Array float64 sepanjang ``len(target_df)`` bernilai nonnegatif.

    Raises:
        ValueError: Jika data historis kurang dari 4 pekan atau ada pasangan hilang.
    """
    cutoff = pd.Timestamp(cutoff_date)
    hist = history_df.loc[history_df["awal_pekan"] <= cutoff]
    assert_max_not_after_cutoff(hist["awal_pekan"], cutoff, context="baseline 4 pekan ritel")

    recent_weeks = sorted(hist["awal_pekan"].unique())[-4:]
    if len(recent_weeks) < 4:
        raise ValueError(f"Diperlukan minimal 4 pekan riwayat <= {cutoff.date()}.")

    last4 = (
        hist.loc[hist["awal_pekan"].isin(recent_weeks)]
        .groupby(["cabang", "produk"], observed=True, as_index=False)["unit"]
        .mean()
        .rename(columns={"unit": "pred_baseline"})
    )
    merged = target_df[["cabang", "produk"]].merge(
        last4,
        on=["cabang", "produk"],
        how="left",
        validate="many_to_one",
    )
    if merged["pred_baseline"].isna().any():
        raise ValueError("Terdapat pasangan (cabang, produk) yang tidak ditemukan di riwayat.")
    return np.maximum(merged["pred_baseline"].to_numpy(dtype=np.float64), 0.0)


def evaluate_ritel_predictions(
    eval_df: pd.DataFrame,
    y_pred: np.ndarray,
    slow_seller_keys: set[tuple[str, str]],
) -> dict[str, Any]:
    """Evaluasi prediksi ritel secara menyeluruh serta terpecah per segmen wajib.

    Segmen yang dihitung:
    - Keseluruhan 4 pekan (WAPE, MAE, RMSE, bias).
    - Per pekan horizon (1 s.d. 4).
    - *Slow sellers* vs produk reguler (berdasarkan definisi dari data latih).
    - Pekan promo (diskon > 0, pajangan utama = 1, atau acara cabang = 1) vs non-promo.
    - Per kategori produk.

    Args:
        eval_df: DataFrame validasi dengan kolom aktual ``unit`` dan atribut jadwal.
        y_pred: Vektor prediksi nonnegatif sejajar dengan ``eval_df``.
        slow_seller_keys: Himpunan tuple ``(cabang, produk)`` berstatus *slow seller*.

    Returns:
        Kamus metrik terstruktur untuk penyimpanan JSON dan tabel laporan.
    """
    y_true = eval_df["unit"].to_numpy(dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    overall = compute_forecast_metrics(y_true, pred).to_dict()

    weeks = sorted(eval_df["awal_pekan"].unique())
    by_week: list[dict[str, Any]] = []
    for horizon_idx, wk in enumerate(weeks, start=1):
        mask = (eval_df["awal_pekan"] == wk).to_numpy()
        m = compute_forecast_metrics(y_true[mask], pred[mask]).to_dict()
        m["horizon"] = horizon_idx
        m["awal_pekan"] = pd.Timestamp(wk).strftime("%Y-%m-%d")
        by_week.append(m)

    pair_series = list(
        zip(eval_df["cabang"].astype(str), eval_df["produk"].astype(str), strict=True)
    )
    is_slow = np.array([pair in slow_seller_keys for pair in pair_series], dtype=bool)
    slow_metrics = compute_forecast_metrics(y_true[is_slow], pred[is_slow]).to_dict()
    regular_metrics = compute_forecast_metrics(y_true[~is_slow], pred[~is_slow]).to_dict()

    is_promo = (
        (eval_df["diskon_persen"] > 0)
        | (eval_df["pajangan_utama"] == 1)
        | (eval_df["acara_cabang"] == 1)
    ).to_numpy()
    promo_metrics = compute_forecast_metrics(y_true[is_promo], pred[is_promo]).to_dict()
    nonpromo_metrics = compute_forecast_metrics(y_true[~is_promo], pred[~is_promo]).to_dict()

    is_discount = (eval_df["diskon_persen"] > 0).to_numpy()
    discount_metrics = compute_forecast_metrics(y_true[is_discount], pred[is_discount]).to_dict()

    by_category: list[dict[str, Any]] = []
    for cat in sorted(eval_df["kategori"].astype(str).unique()):
        mask = (eval_df["kategori"].astype(str) == cat).to_numpy()
        m = compute_forecast_metrics(y_true[mask], pred[mask]).to_dict()
        m["kategori"] = cat
        by_category.append(m)

    return {
        "overall": overall,
        "by_week": by_week,
        "slow_sellers": slow_metrics,
        "regular_sellers": regular_metrics,
        "promo_weeks": promo_metrics,
        "nonpromo_weeks": nonpromo_metrics,
        "discount_weeks": discount_metrics,
        "by_category": by_category,
    }
