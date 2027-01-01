"""Baseline klasifikasi *streaming* hemat memori (``SGDClassifier``) untuk Tugas 1 (Fraud).

Melatih model logistik bertahap (``partial_fit``) tanpa pernah memuat seluruh matriks
4 juta baris sekaligus ke RAM, untuk dua himpunan fitur:
1. 80 fitur non-riwayat (transaksi, profil akun, merchant, perangkat, dan telemetri).
2. 512 fitur penuh (80 non-riwayat + 432 fitur riwayat pra-transaksi).

Statistik imputasi (rata-rata kolom teramati pada train) dan ``StandardScaler`` dihitung
secara *online* hanya pada data latih (hari 1–160).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from src.config import FRAUD_SPEC, RESULTS_DIR, SEED
from src.core.io import write_json
from src.core.metrics import compute_fraud_ranking_summary
from src.core.profiling import profile_block
from src.fraud.loader import (
    iter_fraud_feature_batches,
    load_feature_catalog,
    load_fraud_meta_and_target,
)

LOGGER = logging.getLogger("uas_ml.fraud")


def _fit_online_stats_and_scaler(
    feature_cols: list[str],
    data_dir: Path | None = None,
    batch_size: int = 125_000,
) -> tuple[np.ndarray, StandardScaler]:
    """Hitung rata-rata imputasi (untuk NaN sentinel ``-1``) dan ``StandardScaler`` di train saja."""
    n_f = len(feature_cols)
    sum_obs = np.zeros(n_f, dtype=np.float64)
    cnt_obs = np.zeros(n_f, dtype=np.float64)

    for x_b, _ in iter_fraud_feature_batches(
        "train", feature_cols, batch_size=batch_size, include_target=False, data_dir=data_dir
    ):
        valid = np.isfinite(x_b)
        sum_obs += np.where(valid, x_b, 0.0).sum(axis=0, dtype=np.float64)
        cnt_obs += valid.sum(axis=0, dtype=np.float64)
    impute_means = np.where(cnt_obs > 0.0, sum_obs / np.maximum(cnt_obs, 1.0), 0.0).astype(
        np.float32
    )

    scaler = StandardScaler()
    for x_b, _ in iter_fraud_feature_batches(
        "train", feature_cols, batch_size=batch_size, include_target=False, data_dir=data_dir
    ):
        nan_mask = ~np.isfinite(x_b)
        if nan_mask.any():
            x_b = x_b.copy()
            x_b[nan_mask] = np.take(impute_means, np.nonzero(nan_mask)[1])
        scaler.partial_fit(np.log1p(np.maximum(x_b, 0.0)))
    return impute_means, scaler


def _prep_batch_for_sgd(
    x_b: np.ndarray,
    impute_means: np.ndarray,
    scaler: StandardScaler,
) -> np.ndarray:
    """Imputasi nilai NaN dengan rata-rata train, terapkan ``log1p``, lalu standarisasi."""
    nan_mask = ~np.isfinite(x_b)
    if nan_mask.any():
        x_b = x_b.copy()
        x_b[nan_mask] = np.take(impute_means, np.nonzero(nan_mask)[1])
    return scaler.transform(np.log1p(np.maximum(x_b, 0.0)))


def train_eval_streaming_sgd(
    model_label: str,
    feature_cols: list[str],
    val_meta: pd.DataFrame,
    data_dir: Path | None = None,
    batch_size: int = 125_000,
) -> tuple[dict[str, Any], np.ndarray]:
    """Latih ``SGDClassifier(loss='log_loss')`` secara *streaming* dan evaluasi pada validasi.

    Args:
        model_label: Nama ringkas eksperimen baseline.
        feature_cols: Daftar fitur yang dipakai.
        val_meta: DataFrame meta validasi (``event_id``, ``day``, ``amount_rp``, ``is_fraud``).
        data_dir: Direktori root dataset UAS (opsional).
        batch_size: Ukuran batch *streaming* (baku: 125.000 baris).

    Returns:
        Tuple ``(result_entry_dict, val_probabilities)``.
    """
    with profile_block(model_label) as prof:
        impute_means, scaler = _fit_online_stats_and_scaler(
            feature_cols, data_dir=data_dir, batch_size=batch_size
        )
        clf = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-4,
            learning_rate="optimal",
            random_state=SEED,
        )
        classes = np.array([0, 1], dtype=np.int8)
        first = True
        for x_b, y_b in iter_fraud_feature_batches(
            "train", feature_cols, batch_size=batch_size, include_target=True, data_dir=data_dir
        ):
            assert y_b is not None
            x_s = _prep_batch_for_sgd(x_b, impute_means, scaler)
            if first:
                clf.partial_fit(x_s, y_b, classes=classes)
                first = False
            else:
                clf.partial_fit(x_s, y_b)

        val_probs_parts: list[np.ndarray] = []
        for x_b, _ in iter_fraud_feature_batches(
            "validation",
            feature_cols,
            batch_size=batch_size,
            include_target=False,
            data_dir=data_dir,
        ):
            x_s = _prep_batch_for_sgd(x_b, impute_means, scaler)
            val_probs_parts.append(clf.predict_proba(x_s)[:, 1])
        val_probs = np.clip(np.concatenate(val_probs_parts), 0.0, 1.0)

    metrics = compute_fraud_ranking_summary(
        y_true=val_meta["is_fraud"].to_numpy(dtype=np.int8),
        probabilities=val_probs,
        days=val_meta["day"].to_numpy(),
        event_ids=val_meta["event_id"].to_numpy(),
        amounts_rp=val_meta["amount_rp"].to_numpy(dtype=np.float64),
        k=FRAUD_SPEC.daily_review_capacity,
    )
    entry = {
        "model": model_label,
        "n_features": len(feature_cols),
        "settings": "SGD log_loss (partial_fit streaming), alpha=1e-4, log1p+Std",
        "metrics": metrics,
        "profile": prof.to_dict(),
    }
    LOGGER.info(
        "%-30s | Recall@250=%.4f | Prec@250=%.4f | AP=%.4f | %.1fs | peak %.0f MiB",
        model_label,
        metrics["recall_at_k"],
        metrics["precision_at_k"],
        metrics["average_precision"],
        prof.elapsed_sec,
        prof.peak_rss_mb,
    )
    return entry, val_probs


def run_fraud_streaming_baselines(data_dir: Path | None = None) -> dict[str, Any]:
    """Jalankan kedua baseline *streaming* (80 non-riwayat vs 512 penuh) dan simpan ke JSON."""
    catalog = load_feature_catalog(data_dir)
    val_meta = load_fraud_meta_and_target("validation", data_dir)

    b80, _ = train_eval_streaming_sgd(
        "SGD Streaming (80 non-riwayat)",
        catalog["non_history_80"],
        val_meta,
        data_dir=data_dir,
    )
    b512, _ = train_eval_streaming_sgd(
        "SGD Streaming (512 lengkap)",
        catalog["all_512"],
        val_meta,
        data_dir=data_dir,
    )
    result = {
        "baselines": [b80, b512],
        "history_gain_recall_at_250_pp": 100.0
        * (b512["metrics"]["recall_at_k"] - b80["metrics"]["recall_at_k"]),
        "history_gain_ap_pp": 100.0
        * (b512["metrics"]["average_precision"] - b80["metrics"]["average_precision"]),
    }
    write_json(result, RESULTS_DIR / "fraud_streaming_baselines.json")
    return result
