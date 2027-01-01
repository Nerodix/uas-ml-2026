"""Implementasi metrik evaluasi untuk ketiga tugas UAS Machine Learning.

Seluruh perbandingan kandidat model pada satu tugas wajib memanggil fungsi dari
modul ini agar prosedur evaluasi, aturan *tie-breaking*, dan definisi matematisnya
seragam di seluruh eksperimen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    normalized_mutual_info_score,
)

from src.config import FRAUD_SPEC, RITEL_SPEC, SEED, SEGMENTASI_SPEC


@dataclass(frozen=True)
class DailyReviewMetrics:
    """Hasil simulasi antrean pemeriksaan harian (top-K per hari) Tugas 1.

    Attributes:
        k_per_day: Kapasitas pemeriksaan per hari (baku: 250).
        n_days: Jumlah hari yang dievaluasi.
        n_reviewed: Total transaksi yang diperiksa selama seluruh periode.
        n_true_fraud: Total transaksi fraud aktual pada periode evaluasi.
        n_caught: Jumlah fraud yang berhasil masuk antrean top-K harian.
        false_alarms: Jumlah transaksi normal yang masuk antrean top-K harian.
        missed_fraud: Jumlah fraud yang lolos di luar antrean top-K harian.
        precision_at_k: Proporsi fraud di antara seluruh transaksi yang diperiksa.
        recall_at_k: Proporsi fraud aktual yang tertangkap antrean top-K harian.
        rupiah_recall_at_k: Proporsi total nominal fraud (Rp) yang tertangkap (opsional).
        daily_caught_min: Jumlah fraud tertangkap paling rendah dalam satu hari.
        daily_caught_median: Median jumlah fraud tertangkap per hari.
        daily_caught_max: Jumlah fraud tertangkap paling tinggi dalam satu hari.
    """

    k_per_day: int
    n_days: int
    n_reviewed: int
    n_true_fraud: int
    n_caught: int
    false_alarms: int
    missed_fraud: int
    precision_at_k: float
    recall_at_k: float
    rupiah_recall_at_k: float | None
    daily_caught_min: int
    daily_caught_median: float
    daily_caught_max: int

    def to_dict(self) -> dict[str, Any]:
        """Konversi ringkasan metrik ke kamus siap-JSON."""
        return asdict(self)


@dataclass(frozen=True)
class ForecastMetrics:
    """Ringkasan metrik galat peramalan penjualan ritel Tugas 2.

    Attributes:
        wape_pct: *Weighted Absolute Percentage Error* dalam persen:
            ``100 * sum(|y - y_hat|) / sum(y)``.
        mae: *Mean Absolute Error* per baris (unit).
        rmse: *Root Mean Squared Error* per baris (unit).
        bias: Rata-rata selisih bertanda ``mean(y_hat - y)`` (positif = over-forecast).
        total_actual: Total unit terjual aktual.
        total_pred: Total unit hasil prediksi.
        n_rows: Jumlah baris yang dievaluasi.
    """

    wape_pct: float
    mae: float
    rmse: float
    bias: float
    total_actual: float
    total_pred: float
    n_rows: int

    def to_dict(self) -> dict[str, Any]:
        """Konversi ringkasan metrik ke kamus siap-JSON."""
        return asdict(self)


@dataclass(frozen=True)
class TemporalSeparationMetrics:
    """Hasil evaluasi separasi perilaku 90 hari mendatang (*split-half* OOS) Tugas 3.

    Attributes:
        mean_r2: Rata-rata out-of-sample $R^2$ pada tiga variabel target skala ``log1p``.
        r2_orders: Out-of-sample $R^2$ untuk ``log1p(orders_90d)``.
        r2_spend: Out-of-sample $R^2$ untuk ``log1p(paid_rp_90d)``.
        r2_active_days: Out-of-sample $R^2$ untuk ``log1p(active_days_90d)``.
        n_evaluated: Jumlah pelanggan pada himpunan validasi temporal.
        noise_share: Proporsi pelanggan berlabel noise (``-1``).
    """

    mean_r2: float
    r2_orders: float
    r2_spend: float
    r2_active_days: float
    n_evaluated: int
    noise_share: float

    def to_dict(self) -> dict[str, Any]:
        """Konversi ringkasan metrik ke kamus siap-JSON."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Metrik Tugas 1 — Deteksi Fraud
# ---------------------------------------------------------------------------
def select_daily_top_k(
    days: np.ndarray,
    event_ids: np.ndarray,
    probabilities: np.ndarray,
    k: int = FRAUD_SPEC.daily_review_capacity,
) -> np.ndarray:
    """Pilih ``k`` transaksi dengan skor tertinggi setiap hari sesuai aturan *tie-break* UAS.

    Aturan pengurutan harian: probabilitas tertinggi didahulukan; jika skor seri,
    ``event_id`` yang lebih kecil dipilih terlebih dahulu.

    Args:
        days: Vektor integer hari simulasi dengan panjang ``N``.
        event_ids: Vektor ID unik transaksi dengan panjang ``N`` (integer atau string).
        probabilities: Vektor probabilitas fraud pada ``[0, 1]`` dengan panjang ``N``.
        k: Jumlah transaksi yang ditinjau setiap hari (baku: 250).

    Returns:
        Masker boolean panjang ``N`` bernilai ``True`` untuk transaksi yang masuk antrean.

    Raises:
        ValueError: Jika panjang array tidak cocok, ``k <= 0``, atau probabilitas tidak valid.
    """
    day_arr = np.asarray(days)
    id_arr = np.asarray(event_ids)
    prob_arr = np.asarray(probabilities, dtype=np.float64)

    if not (len(day_arr) == len(id_arr) == len(prob_arr)):
        raise ValueError("Panjang days, event_ids, dan probabilities harus sama.")
    if k <= 0:
        raise ValueError(f"Kapasitas harian k harus positif, diterima {k}.")
    if not np.isfinite(prob_arr).all() or ((prob_arr < 0.0) | (prob_arr > 1.0)).any():
        raise ValueError("Seluruh probabilitas harus berhingga dalam rentang [0, 1].")

    selected = np.zeros(len(prob_arr), dtype=bool)
    for day_val in np.unique(day_arr):
        idx = np.flatnonzero(day_arr == day_val)
        # lexsort mengurutkan dari kunci terakhir ke pertama: -probabilitas lalu event_id naik.
        order = np.lexsort((id_arr[idx], -prob_arr[idx]))
        top_idx = idx[order[: min(k, len(idx))]]
        selected[top_idx] = True
    return selected


def compute_daily_review_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    days: np.ndarray,
    event_ids: np.ndarray,
    amounts_rp: np.ndarray | None = None,
    k: int = FRAUD_SPEC.daily_review_capacity,
) -> DailyReviewMetrics:
    """Hitung metrik antrean pemeriksaan harian (Precision@K dan Recall@K agregat).

    Hasil seleksi ``k`` transaksi teratas dari seluruh hari digabungkan sebelum
    menghitung precision dan recall agregat, sesuai ketentuan rubrik Tugas 1.

    Args:
        y_true: Label biner aktual (0 normal, 1 fraud).
        probabilities: Probabilitas prediksi pada rentang ``[0, 1]``.
        days: Hari simulasi tiap transaksi.
        event_ids: ID unik transaksi untuk *tie-break* skor yang sama.
        amounts_rp: Nominal transaksi opsional (Rp) untuk menghitung *rupiah recall*.
        k: Kapasitas tinjauan harian (baku: 250).

    Returns:
        Objek :class:`DailyReviewMetrics`.
    """
    y = np.asarray(y_true, dtype=np.int8)
    day_arr = np.asarray(days)
    selected = select_daily_top_k(day_arr, event_ids, probabilities, k=k)

    n_reviewed = int(np.sum(selected))
    n_true_fraud = int(np.sum(y == 1))
    n_caught = int(np.sum(selected & (y == 1)))
    false_alarms = int(n_reviewed - n_caught)
    missed_fraud = int(n_true_fraud - n_caught)

    precision = float(n_caught / n_reviewed) if n_reviewed > 0 else 0.0
    recall = float(n_caught / n_true_fraud) if n_true_fraud > 0 else 0.0

    rupiah_recall: float | None = None
    if amounts_rp is not None:
        amt = np.asarray(amounts_rp, dtype=np.float64)
        total_fraud_amt = float(np.sum(amt[y == 1]))
        caught_fraud_amt = float(np.sum(amt[selected & (y == 1)]))
        rupiah_recall = float(caught_fraud_amt / total_fraud_amt) if total_fraud_amt > 0 else 0.0

    daily_caught = [
        int(np.sum(selected[day_arr == d] & (y[day_arr == d] == 1))) for d in np.unique(day_arr)
    ]
    return DailyReviewMetrics(
        k_per_day=int(k),
        n_days=len(daily_caught),
        n_reviewed=n_reviewed,
        n_true_fraud=n_true_fraud,
        n_caught=n_caught,
        false_alarms=false_alarms,
        missed_fraud=missed_fraud,
        precision_at_k=precision,
        recall_at_k=recall,
        rupiah_recall_at_k=rupiah_recall,
        daily_caught_min=min(daily_caught) if daily_caught else 0,
        daily_caught_median=float(np.median(daily_caught)) if daily_caught else 0.0,
        daily_caught_max=max(daily_caught) if daily_caught else 0,
    )


def compute_fraud_ranking_summary(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    days: np.ndarray,
    event_ids: np.ndarray,
    amounts_rp: np.ndarray | None = None,
    k: int = FRAUD_SPEC.daily_review_capacity,
) -> dict[str, Any]:
    """Hitung paket metrik lengkap Tugas 1: Daily Recall@250, Precision@250, AP, LogLoss, Brier.

    Args:
        y_true: Label biner aktual (0/1).
        probabilities: Probabilitas prediksi pada rentang ``[0, 1]``.
        days: Hari simulasi per transaksi.
        event_ids: ID unik transaksi.
        amounts_rp: Nominal transaksi dalam rupiah (opsional).
        k: Kapasitas pemeriksaan harian (baku: 250).

    Returns:
        Kamus gabungan metrik antrean harian, *average precision* global, log-loss, dan Brier score.
    """
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(probabilities, dtype=np.float64)
    p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)

    daily = compute_daily_review_metrics(y, p, days, event_ids, amounts_rp=amounts_rp, k=k)
    summary = daily.to_dict()
    summary["average_precision"] = float(average_precision_score(y, p))
    summary["log_loss"] = float(log_loss(y, p_clip))
    summary["brier_score"] = float(brier_score_loss(y, p))
    return summary


# ---------------------------------------------------------------------------
# Metrik Tugas 2 — Peramalan Penjualan Ritel
# ---------------------------------------------------------------------------
def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Hitung *Weighted Absolute Percentage Error* (WAPE) dalam persen.

    Rumus: ``WAPE (%) = 100 * sum(|y_true - y_pred|) / sum(y_true)``.

    Args:
        y_true: Penjualan aktual nonnegatif (unit).
        y_pred: Prediksi penjualan nonnegatif (unit).

    Returns:
        Nilai WAPE dalam persen (semakin kecil semakin baik).

    Raises:
        ValueError: Jika prediksi mengandung nilai negatif/NaN atau total aktual <= 0.
    """
    actual = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if actual.shape != pred.shape:
        raise ValueError(f"Bentuk y_true {actual.shape} tidak sama dengan y_pred {pred.shape}.")
    if not np.isfinite(pred).all() or (pred < 0.0).any():
        raise ValueError("Prediksi unit harus berhingga dan tidak boleh negatif.")
    denom = float(np.sum(actual))
    if denom <= 0.0:
        raise ValueError("Total unit aktual harus lebih besar dari nol untuk menghitung WAPE.")
    return float(100.0 * np.sum(np.abs(actual - pred)) / denom)


def compute_forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> ForecastMetrics:
    """Hitung rangkaian metrik peramalan penjualan ritel (WAPE, MAE, RMSE, bias).

    Args:
        y_true: Penjualan aktual (unit).
        y_pred: Prediksi penjualan nonnegatif (unit).

    Returns:
        Objek :class:`ForecastMetrics`.
    """
    actual = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    wape = compute_wape(actual, pred)
    diff = pred - actual
    return ForecastMetrics(
        wape_pct=wape,
        mae=float(np.mean(np.abs(diff))),
        rmse=float(np.sqrt(np.mean(diff * diff))),
        bias=float(np.mean(diff)),
        total_actual=float(np.sum(actual)),
        total_pred=float(np.sum(pred)),
        n_rows=int(len(actual)),
    )


def compute_asymmetric_inventory_cost(
    actual_demand: np.ndarray,
    available_stock: np.ndarray,
    leftover_cost_rp: float = RITEL_SPEC.leftover_cost_rp,
    stockout_cost_rp: float = RITEL_SPEC.stockout_cost_rp,
) -> dict[str, float]:
    """Hitung total biaya persediaan asimetris untuk simulasi pemesanan ``stok.csv``.

    Args:
        actual_demand: Permintaan aktual 4 pekan per pasangan ``(cabang, produk)``.
        available_stock: Total ketersediaan barang ``stok_awal + unit_dipesan``.
        leftover_cost_rp: Biaya per unit tersisa di akhir periode (baku: Rp1.000).
        stockout_cost_rp: Biaya per unit permintaan tak terpenuhi (baku: Rp4.000).

    Returns:
        Kamus rincian unit sisa, unit stockout, biaya sisa, biaya stockout, dan total biaya.
    """
    demand = np.asarray(actual_demand, dtype=np.float64)
    stock = np.asarray(available_stock, dtype=np.float64)
    leftover_units = np.maximum(stock - demand, 0.0)
    stockout_units = np.maximum(demand - stock, 0.0)
    leftover_total = float(np.sum(leftover_units) * leftover_cost_rp)
    stockout_total = float(np.sum(stockout_units) * stockout_cost_rp)
    return {
        "leftover_units": float(np.sum(leftover_units)),
        "stockout_units": float(np.sum(stockout_units)),
        "leftover_cost_rp": leftover_total,
        "stockout_cost_rp": stockout_total,
        "total_cost_rp": leftover_total + stockout_total,
    }


# ---------------------------------------------------------------------------
# Metrik Tugas 3 — Segmentasi Pelanggan
# ---------------------------------------------------------------------------
def compute_split_half_temporal_r2(
    clusters: np.ndarray,
    future_outcomes: pd.DataFrame,
    seed: int = SEED,
    noise_label: int = SEGMENTASI_SPEC.noise_label,
) -> TemporalSeparationMetrics:
    """Hitung separasi prediktif out-of-sample (*split-half* $R^2$) pada periode 90 hari berikutnya.

    Prosedur:
    1. Pelanggan dibagi acak secara merata (50/50) menggunakan ``seed`` tetap.
    2. Rerata tiap segmen untuk ``log1p(orders_90d)``, ``log1p(paid_rp_90d)``, dan
       ``log1p(active_days_90d)`` diestimasi pada separuh pertama.
    3. Rerata tersebut dipakai memprediksi separuh kedua; pelanggan berlabel ``noise_label``
       (atau segmen yang tidak muncul pada separuh estimasi) menggunakan rerata populasi.
    4. Nilai ``R^2 = 1 - SSE / SST`` dihitung dua arah (A->B dan B->A) lalu
       dirata-ratakan agar tidak bias terhadap satu pembagian acak.

    Args:
        clusters: Label segmen integer untuk setiap pelanggan pada periode evaluasi.
        future_outcomes: DataFrame dengan kolom ``orders_90d``, ``paid_rp_90d``, dan
            ``active_days_90d`` sejajar dengan urutan ``clusters``.
        seed: Benih acak untuk pembagian *split-half*.
        noise_label: Kode label noise yang diprediksi dengan rerata populasi (baku: -1).

    Returns:
        Objek :class:`TemporalSeparationMetrics`.
    """
    required = ("orders_90d", "paid_rp_90d", "active_days_90d")
    missing = [c for c in required if c not in future_outcomes.columns]
    if missing:
        raise ValueError(f"Kolom target masa depan tidak lengkap: {missing}.")

    labels = np.asarray(clusters, dtype=np.int64)
    n = len(labels)
    if n != len(future_outcomes):
        raise ValueError("Panjang clusters tidak cocok dengan jumlah baris future_outcomes.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    half = n // 2
    splits = ((perm[:half], perm[half:]), (perm[half:], perm[:half]))

    scores: dict[str, float] = {}
    for col in required:
        y = np.log1p(np.maximum(future_outcomes[col].to_numpy(dtype=np.float64), 0.0))
        fold_r2: list[float] = []
        for fit_idx, eval_idx in splits:
            fit_labels = labels[fit_idx]
            fit_y = y[fit_idx]
            pop_mean = float(np.mean(fit_y))

            # Estimasi rerata hanya untuk segmen non-noise.
            seg_means: dict[int, float] = {}
            for seg in np.unique(fit_labels):
                if int(seg) == noise_label:
                    continue
                seg_means[int(seg)] = float(np.mean(fit_y[fit_labels == seg]))

            eval_labels = labels[eval_idx]
            eval_y = y[eval_idx]
            preds = np.full(len(eval_idx), pop_mean, dtype=np.float64)
            for seg, mean_val in seg_means.items():
                preds[eval_labels == seg] = mean_val

            sst = float(np.sum((eval_y - np.mean(eval_y)) ** 2))
            sse = float(np.sum((eval_y - preds) ** 2))
            fold_r2.append(1.0 - sse / sst if sst > 0.0 else 0.0)
        scores[col] = float(np.mean(fold_r2))

    noise_share = float(np.mean(labels == noise_label))
    mean_r2 = float(np.mean(list(scores.values())))
    return TemporalSeparationMetrics(
        mean_r2=mean_r2,
        r2_orders=scores["orders_90d"],
        r2_spend=scores["paid_rp_90d"],
        r2_active_days=scores["active_days_90d"],
        n_evaluated=n,
        noise_share=noise_share,
    )


def compute_pairwise_stability(label_runs: list[np.ndarray]) -> dict[str, Any]:
    """Hitung stabilitas keanggotaan klaster antar-percobaan secara *permutation-invariant*.

    Menggunakan *Adjusted Rand Index* (ARI) dan *Normalized Mutual Information* (NMI)
    pada seluruh pasangan percobaan sehingga pertukaran nomor segmen antar-run tidak
    memengaruhi skor stabilitas.

    Args:
        label_runs: Daftar minimal 2 vektor label dengan panjang sama untuk pelanggan yang sama.

    Returns:
        Kamus rata-rata, minimum, maksimum, dan standar deviasi ARI serta NMI.

    Raises:
        ValueError: Jika jumlah percobaan < 2 atau panjang vektor label berbeda.
    """
    if len(label_runs) < 2:
        raise ValueError("Diperlukan minimal dua vektor label untuk menghitung stabilitas.")
    lengths = {len(r) for r in label_runs}
    if len(lengths) != 1:
        raise ValueError(f"Seluruh vektor label harus sama panjang, ditemukan {lengths}.")

    ari_vals: list[float] = []
    nmi_vals: list[float] = []
    for a, b in combinations(label_runs, 2):
        ari_vals.append(float(adjusted_rand_score(a, b)))
        nmi_vals.append(float(normalized_mutual_info_score(a, b)))

    return {
        "n_runs": len(label_runs),
        "n_pairs": len(ari_vals),
        "ari_mean": float(np.mean(ari_vals)),
        "ari_std": float(np.std(ari_vals)),
        "ari_min": float(np.min(ari_vals)),
        "ari_max": float(np.max(ari_vals)),
        "nmi_mean": float(np.mean(nmi_vals)),
        "nmi_std": float(np.std(nmi_vals)),
        "nmi_min": float(np.min(nmi_vals)),
        "nmi_max": float(np.max(nmi_vals)),
    }
