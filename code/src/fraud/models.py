"""Seleksi fitur (train-only), perbandingan multi-model GBDT, resampling, dan refit Tugas 1 (Fraud).

Seluruh eksperimen menjaga disiplin memori (< 16 GiB RAM pada 4 juta transaksi)
dengan membebaskan matriks lebar segera setelah seleksi fitur selesai:
1. ``LightGBM (80 non-riwayat)``: mengukur kemampuan fitur transaksi & profil tanpa riwayat.
2. ``LightGBM (526 lengkap: 512 + 14 rasio kausal)``: mengukur lonjakan saat riwayat
   ditambahkan sekaligus memilih Top-80 fitur murni dari *gain* data latih (hari 1–160).
3. ``LightGBM (Top-80 terpilih)``: menguji apakah 80 fitur terpilih menyamai set 526 fitur
   dengan RAM dan waktu latih jauh lebih ringkas.
4. ``LightGBM (Top-80 + undersampling 1:10 train-only)``: menguji *resampling* pada train
   saja (validasi tetap pada fraud rate asli 1,129%) beserta koreksi *prior-odds* Bayes.
5. ``XGBoost hist (Top-80 terpilih)`` & ``CatBoost (Top-80 terpilih)``: pembanding dua
   keluarga GBDT berbeda pada baris validasi yang sama persis.
6. ``Ensemble (LGBM + XGB + CatBoost, Top-80)``: gabungan probabilitas tiga keluarga GBDT.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier

from src.config import FRAUD_SPEC, RESULTS_DIR, SEED
from src.core.io import read_json, save_report_table, write_json
from src.core.metrics import compute_fraud_ranking_summary
from src.core.profiling import profile_block
from src.fraud.loader import (
    CATEGORICAL_FRAUD_FEATURES,
    CAUSAL_ENGINEERED_FEATURES,
    load_feature_catalog,
    load_fraud_feature_matrix,
)

LOGGER = logging.getLogger("uas_ml.fraud")

SELECTED_TOP_K_FEATURES: int = 80


def _categorical_indices(feature_cols: list[str]) -> list[int]:
    """Indeks kolom kategorikal nominal yang ada di dalam daftar ``feature_cols``."""
    cat_set = set(CATEGORICAL_FRAUD_FEATURES)
    return [idx for idx, col in enumerate(feature_cols) if col in cat_set]


def _bayes_prior_recalibrate(
    probs_sampled: np.ndarray,
    prior_original: float,
    prior_sampled: float,
) -> np.ndarray:
    """Koreksi probabilitas hasil *undersampling* kembali ke *base rate* asli via teorema Bayes.

    Rumus: ``p_cal = (r * p) / (1 - p + r * p)`` dengan rasio *odds*
    ``r = (pi_0 / (1 - pi_0)) / (pi_s / (1 - pi_s))``.
    Transformasi ini bersifat monotonik naik sehingga peringkat (Recall@250 & AP) tetap
    identik, sedangkan kalibrasi (LogLoss & Brier) kembali selaras dengan populasi asli.
    """
    p = np.clip(probs_sampled.astype(np.float64), 1e-12, 1.0 - 1e-12)
    odds_ratio = (prior_original / (1.0 - prior_original)) / (prior_sampled / (1.0 - prior_sampled))
    return np.clip((odds_ratio * p) / (1.0 - p + odds_ratio * p), 0.0, 1.0)


def _fit_predict_lgbm_fraud(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    feature_cols: list[str],
    n_estimators: int = 750,
    learning_rate: float = 0.05,
    num_leaves: int = 63,
    colsample_bytree: float = 0.75,
    min_child_samples: int = 120,
) -> tuple[np.ndarray, lgb.LGBMClassifier]:
    """Latih satu model ``LightGBM`` klasifikasi biner pada array ``float32``."""
    cat_idx = _categorical_indices(feature_cols)
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=colsample_bytree,
        reg_alpha=1.0,
        reg_lambda=5.0,
        max_bin=255,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(x_tr, y_tr, categorical_feature=cat_idx)
    probs = np.clip(model.predict_proba(x_ev)[:, 1].astype(np.float64), 0.0, 1.0)
    return probs, model


def _fit_predict_xgb_fraud(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    n_estimators: int = 650,
    learning_rate: float = 0.05,
    max_depth: int = 7,
) -> np.ndarray:
    """Latih ``XGBoost`` histogram pada matriks fitur terpilih ``float32``."""
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_child_weight=80.0,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(x_tr, y_tr)
    probs = np.clip(model.predict_proba(x_ev)[:, 1].astype(np.float64), 0.0, 1.0)
    del model
    gc.collect()
    return probs


def _fit_predict_catboost_fraud(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    iterations: int = 850,
    learning_rate: float = 0.06,
    depth: int = 6,
) -> np.ndarray:
    """Latih ``CatBoostClassifier`` (*oblivious trees*) pada fitur terpilih ``float32``."""
    model = CatBoostClassifier(
        loss_function="Logloss",
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=5.0,
        random_seed=SEED,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_tr, y_tr)
    probs = np.clip(model.predict_proba(x_ev)[:, 1].astype(np.float64), 0.0, 1.0)
    del model
    gc.collect()
    return probs


def run_fraud_model_experiments(
    val_meta: pd.DataFrame,
    data_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[str], lgb.LGBMClassifier]:
    """Jalankan seluruh perbandingan model, seleksi Top-80 train-only, dan resampling Tugas 1.

    Args:
        val_meta: DataFrame meta dan target validasi (500.000 baris hari 161–180).
        data_dir: Direktori root dataset UAS (opsional).

    Returns:
        Tuple ``(summary_dict, val_probs_by_model, top80_features, lgbm_top80_model)``.
    """
    catalog = load_feature_catalog(data_dir)
    y_val = val_meta["is_fraud"].to_numpy(dtype=np.int8)
    days_val = val_meta["day"].to_numpy()
    ids_val = val_meta["event_id"].to_numpy()
    amt_val = val_meta["amount_rp"].to_numpy(dtype=np.float64)

    records: list[dict[str, Any]] = []
    val_probs: dict[str, np.ndarray] = {}

    def _eval_and_store(
        name: str,
        feat_label: str,
        n_feat: int,
        settings: str,
        probs: np.ndarray,
        prof_dict: dict[str, Any],
    ) -> dict[str, Any]:
        m = compute_fraud_ranking_summary(
            y_true=y_val,
            probabilities=probs,
            days=days_val,
            event_ids=ids_val,
            amounts_rp=amt_val,
            k=FRAUD_SPEC.daily_review_capacity,
        )
        entry = {
            "model": name,
            "feature_set": feat_label,
            "n_features": int(n_feat),
            "settings": settings,
            "recall_at_250": m["recall_at_k"],
            "precision_at_250": m["precision_at_k"],
            "average_precision": m["average_precision"],
            "rupiah_recall_at_250": m["rupiah_recall_at_k"],
            "log_loss": m["log_loss"],
            "brier_score": m["brier_score"],
            "n_caught": m["n_caught"],
            "false_alarms": m["false_alarms"],
            "missed_fraud": m["missed_fraud"],
            "daily_caught_min": m["daily_caught_min"],
            "daily_caught_median": m["daily_caught_median"],
            "daily_caught_max": m["daily_caught_max"],
            "train_time_sec": prof_dict["elapsed_sec"],
            "peak_rss_mb": prof_dict["peak_rss_mb"],
            "hardware": prof_dict["hardware"],
        }
        records.append(entry)
        val_probs[name] = probs
        LOGGER.info(
            "%-38s | Rec@250=%.4f | Prec@250=%.4f | AP=%.4f | RpRec=%.4f | LL=%.5f | %.1fs",
            name,
            entry["recall_at_250"],
            entry["precision_at_250"],
            entry["average_precision"],
            entry["rupiah_recall_at_250"] or 0.0,
            entry["log_loss"],
            entry["train_time_sec"],
        )
        return entry

    # Sertakan dua baseline streaming SGD dari PR #6 jika sudah tersedia di results/.
    sgd_json_path = RESULTS_DIR / "fraud_streaming_baselines.json"
    if sgd_json_path.is_file():
        sgd_data = read_json(sgd_json_path)
        for b in sgd_data["baselines"]:
            bm = b["metrics"]
            bp = b["profile"]
            records.append(
                {
                    "model": b["model"],
                    "feature_set": (
                        "80 non-riwayat"
                        if b["n_features"] == 80
                        else "512 lengkap (80 + 432 riwayat)"
                    ),
                    "n_features": int(b["n_features"]),
                    "settings": b["settings"],
                    "recall_at_250": bm["recall_at_k"],
                    "precision_at_250": bm["precision_at_k"],
                    "average_precision": bm["average_precision"],
                    "rupiah_recall_at_250": bm["rupiah_recall_at_k"],
                    "log_loss": bm["log_loss"],
                    "brier_score": bm["brier_score"],
                    "n_caught": bm["n_caught"],
                    "false_alarms": bm["false_alarms"],
                    "missed_fraud": bm["missed_fraud"],
                    "daily_caught_min": bm["daily_caught_min"],
                    "daily_caught_median": bm["daily_caught_median"],
                    "daily_caught_max": bm["daily_caught_max"],
                    "train_time_sec": bp["elapsed_sec"],
                    "peak_rss_mb": bp["peak_rss_mb"],
                    "hardware": bp["hardware"],
                }
            )

    # 1. LightGBM 80 fitur non-riwayat (mengukur kontribusi sebelum riwayat ditambahkan).
    non_hist_80 = catalog["non_history_80"]
    with profile_block("lgbm_80_nonhist") as p80:
        x_tr80, y_tr = load_fraud_feature_matrix(("train",), non_hist_80, data_dir=data_dir)
        x_va80, _ = load_fraud_feature_matrix(("validation",), non_hist_80, data_dir=data_dir)
        assert y_tr is not None
        prob_lgb_80, m80 = _fit_predict_lgbm_fraud(
            x_tr80, y_tr, x_va80, non_hist_80, n_estimators=650, learning_rate=0.05
        )
    _eval_and_store(
        "LightGBM (80 non-riwayat)",
        "80 non-riwayat",
        len(non_hist_80),
        "binary, 650 trees, leaves=63, lr=0.05",
        prob_lgb_80,
        p80.to_dict(),
    )
    del x_tr80, x_va80, m80
    gc.collect()

    # 2. LightGBM 526 fitur lengkap (512 + 14 rasio kausal) & seleksi Top-80 dari train saja.
    all_526 = catalog["all_526"]
    with profile_block("lgbm_526_full") as p526:
        x_tr526, y_tr = load_fraud_feature_matrix(("train",), all_526, data_dir=data_dir)
        x_va526, _ = load_fraud_feature_matrix(("validation",), all_526, data_dir=data_dir)
        assert y_tr is not None
        prob_lgb_526, m526 = _fit_predict_lgbm_fraud(
            x_tr526,
            y_tr,
            x_va526,
            all_526,
            n_estimators=700,
            learning_rate=0.05,
            num_leaves=63,
            colsample_bytree=0.55,
            min_child_samples=150,
        )
    _eval_and_store(
        "LightGBM (526 lengkap + rasio)",
        "526 (80 + 432 riwayat + 14 rasio kausal)",
        len(all_526),
        "binary, 700 trees, leaves=63, colsample=0.55",
        prob_lgb_526,
        p526.to_dict(),
    )

    # Seleksi Top-80 murni berdasarkan gain fitur pada model data latih (hari 1-160).
    gains = m526.booster_.feature_importance(importance_type="gain")
    total_gain = float(np.sum(gains)) or 1.0
    ranked = sorted(zip(all_526, gains, strict=True), key=lambda kv: kv[1], reverse=True)
    top80_features = [feat for feat, _ in ranked[:SELECTED_TOP_K_FEATURES]]
    top80_gain_share = float(sum(g for _, g in ranked[:SELECTED_TOP_K_FEATURES]) / total_gain)

    non_hist_set = set(non_hist_80)
    causal_set = set(CAUSAL_ENGINEERED_FEATURES)
    top80_comp = {
        "non_history": sum(f in non_hist_set for f in top80_features),
        "acct_history": sum(f.startswith("acct_") and f not in causal_set for f in top80_features),
        "shop_history": sum(f.startswith("shop_") and f not in causal_set for f in top80_features),
        "dev_history": sum(f.startswith("dev_") and f not in causal_set for f in top80_features),
        "causal_engineered": sum(f in causal_set for f in top80_features),
    }
    write_json(
        {
            "selection_method": "Top-80 berdasarkan total gain LightGBM pada data latih hari 1-160 (tanpa validasi)",
            "n_selected": len(top80_features),
            "cumulative_gain_share": top80_gain_share,
            "composition": top80_comp,
            "selected_features": top80_features,
            "top_25_with_gain_share": [
                {"feature": feat, "gain_share": round(float(g / total_gain), 5)}
                for feat, g in ranked[:25]
            ],
        },
        RESULTS_DIR / "fraud_selected_features.json",
    )
    LOGGER.info(
        "Seleksi Top-%d (train-only): pangsa gain=%.2f%% | komposisi=%s",
        SELECTED_TOP_K_FEATURES,
        top80_gain_share * 100.0,
        top80_comp,
    )

    # Bebaskan matriks lebar 526 kolom (~9,5 GiB) sebelum melatih model-model Top-80.
    del x_tr526, x_va526, m526
    gc.collect()

    # 3. Muat matriks kompak Top-80 (1,28 GiB train + 160 MiB val) untuk perbandingan multi-model.
    x_tr_top, y_tr = load_fraud_feature_matrix(("train",), top80_features, data_dir=data_dir)
    x_va_top, _ = load_fraud_feature_matrix(("validation",), top80_features, data_dir=data_dir)
    assert y_tr is not None

    # 3a. LightGBM Top-80 (unweighted).
    with profile_block("lgbm_top80") as p_lt:
        prob_lgb_top, lgb_top_model = _fit_predict_lgbm_fraud(
            x_tr_top,
            y_tr,
            x_va_top,
            top80_features,
            n_estimators=850,
            learning_rate=0.045,
            num_leaves=63,
            colsample_bytree=0.8,
            min_child_samples=100,
        )
    _eval_and_store(
        "LightGBM (Top-80 terpilih)",
        f"Top-{SELECTED_TOP_K_FEATURES} (seleksi train-only)",
        len(top80_features),
        "binary, 850 trees, leaves=63, lr=0.045",
        prob_lgb_top,
        p_lt.to_dict(),
    )

    # 3b. LightGBM Top-80 + Undersampling 1:10 pada train saja (validasi tetap 1,129% asli!).
    with profile_block("lgbm_top80_under10") as p_us:
        rng = np.random.default_rng(SEED)
        pos_idx = np.flatnonzero(y_tr == 1)
        neg_idx = np.flatnonzero(y_tr == 0)
        neg_sample = rng.choice(neg_idx, size=min(len(neg_idx), len(pos_idx) * 10), replace=False)
        sub_idx = np.sort(np.concatenate([pos_idx, neg_sample]))
        prob_us_raw, m_us = _fit_predict_lgbm_fraud(
            x_tr_top[sub_idx],
            y_tr[sub_idx],
            x_va_top,
            top80_features,
            n_estimators=600,
            learning_rate=0.045,
            num_leaves=63,
            colsample_bytree=0.8,
            min_child_samples=60,
        )
        prior_orig = float(np.mean(y_tr == 1))
        prior_samp = float(np.mean(y_tr[sub_idx] == 1))
        prob_us_cal = _bayes_prior_recalibrate(prob_us_raw, prior_orig, prior_samp)
    del m_us
    gc.collect()

    _eval_and_store(
        "LightGBM (Top-80, under 1:10 mentah)",
        f"Top-{SELECTED_TOP_K_FEATURES} (train under 1:10)",
        len(top80_features),
        "Undersampling train 1:10 (445k baris), skor mentah",
        prob_us_raw,
        p_us.to_dict(),
    )
    _eval_and_store(
        "LightGBM (Top-80, under 1:10 + Bayes)",
        f"Top-{SELECTED_TOP_K_FEATURES} (train under 1:10)",
        len(top80_features),
        "Undersampling train 1:10 + koreksi prior-odds Bayes",
        prob_us_cal,
        p_us.to_dict(),
    )

    # 3c. XGBoost hist Top-80.
    with profile_block("xgb_top80") as p_xgb:
        prob_xgb_top = _fit_predict_xgb_fraud(x_tr_top, y_tr, x_va_top)
    _eval_and_store(
        "XGBoost hist (Top-80 terpilih)",
        f"Top-{SELECTED_TOP_K_FEATURES} (seleksi train-only)",
        len(top80_features),
        "hist, 650 trees, depth=7, lr=0.05",
        prob_xgb_top,
        p_xgb.to_dict(),
    )

    # 3d. CatBoost Top-80.
    with profile_block("catboost_top80") as p_cb:
        prob_cb_top = _fit_predict_catboost_fraud(x_tr_top, y_tr, x_va_top)
    _eval_and_store(
        "CatBoost (Top-80 terpilih)",
        f"Top-{SELECTED_TOP_K_FEATURES} (seleksi train-only)",
        len(top80_features),
        "oblivious, 850 trees, depth=6, lr=0.06",
        prob_cb_top,
        p_cb.to_dict(),
    )

    # 3e. Ensemble tiga keluarga GBDT pada Top-80.
    prob_ens = (prob_lgb_top + prob_xgb_top + prob_cb_top) / 3.0
    ens_prof = {
        "elapsed_sec": round(p_lt.elapsed_sec + p_xgb.elapsed_sec + p_cb.elapsed_sec, 3),
        "peak_rss_mb": max(p_lt.peak_rss_mb, p_xgb.peak_rss_mb, p_cb.peak_rss_mb),
        "hardware": p_lt.hardware,
    }
    _eval_and_store(
        "Ensemble (LGBM + XGB + CatBoost)",
        f"Top-{SELECTED_TOP_K_FEATURES} (seleksi train-only)",
        len(top80_features),
        "Rata-rata probabilitas 3 keluarga GBDT (Top-80)",
        prob_ens,
        ens_prof,
    )

    del x_tr_top, x_va_top
    gc.collect()

    best_by_recall = max(records, key=lambda r: r["recall_at_250"])["model"]
    best_by_ap = max(records, key=lambda r: r["average_precision"])["model"]
    best_by_rupiah = max(records, key=lambda r: r["rupiah_recall_at_250"] or 0.0)["model"]
    best_by_logloss = min(records, key=lambda r: r["log_loss"])["model"]

    table_df = pd.DataFrame(
        [
            {
                "model": r["model"],
                "feature_set": r["feature_set"],
                "n_features": r["n_features"],
                "settings": r["settings"],
                "recall_at_250": round(r["recall_at_250"], 4),
                "precision_at_250": round(r["precision_at_250"], 4),
                "average_precision": round(r["average_precision"], 4),
                "rupiah_recall_at_250": round(r["rupiah_recall_at_250"] or 0.0, 4),
                "log_loss": round(r["log_loss"], 5),
                "brier_score": round(r["brier_score"], 5),
                "train_time_sec": r["train_time_sec"],
                "peak_rss_mb": r["peak_rss_mb"],
                "hardware": r["hardware"],
            }
            for r in records
        ]
    )
    save_report_table(table_df, "fraud_model_comparison")

    summary = {
        "primary_metric": "Aggregate Daily Recall@250 (tie-break event_id terkecil)",
        "selected_model": best_by_recall,
        "best_by_ap": best_by_ap,
        "best_by_rupiah_recall": best_by_rupiah,
        "best_by_log_loss": best_by_logloss,
        "models": records,
    }
    write_json(summary, RESULTS_DIR / "fraud_models.json")
    return summary, val_probs, top80_features, lgb_top_model


def refit_and_predict_fraud_test(
    top80_features: list[str],
    selected_model_name: str,
    data_dir: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Latih ulang model terpilih pada gabungan ``train + validation`` (4,5 juta baris) dan skor ``test``.

    Args:
        top80_features: Daftar 80 fitur terpilih dari data latih.
        selected_model_name: Nama model pemenang pada validasi.
        data_dir: Direktori root dataset UAS (opsional).

    Returns:
        Tuple ``(test_probabilities, refit_profile_dict)``.
    """
    with profile_block("fraud_final_refit") as prof:
        if "526" in selected_model_name:
            feats = load_feature_catalog(data_dir)["all_526"]
            x_full, y_full = load_fraud_feature_matrix(
                ("train", "validation"), feats, data_dir=data_dir
            )
            x_test, _ = load_fraud_feature_matrix(("test",), feats, data_dir=data_dir)
            assert y_full is not None
            probs, m = _fit_predict_lgbm_fraud(
                x_full,
                y_full,
                x_test,
                feats,
                n_estimators=770,
                learning_rate=0.05,
                num_leaves=63,
                colsample_bytree=0.55,
                min_child_samples=150,
            )
            del x_full, x_test, m
            gc.collect()
        else:
            x_full, y_full = load_fraud_feature_matrix(
                ("train", "validation"), top80_features, data_dir=data_dir
            )
            x_test, _ = load_fraud_feature_matrix(("test",), top80_features, data_dir=data_dir)
            assert y_full is not None
            if selected_model_name == "Ensemble (LGBM + XGB + CatBoost)":
                p1, m1 = _fit_predict_lgbm_fraud(
                    x_full,
                    y_full,
                    x_test,
                    top80_features,
                    n_estimators=920,
                    learning_rate=0.045,
                    num_leaves=63,
                    colsample_bytree=0.8,
                    min_child_samples=100,
                )
                del m1
                gc.collect()
                p2 = _fit_predict_xgb_fraud(
                    x_full, y_full, x_test, n_estimators=710, learning_rate=0.045, max_depth=7
                )
                p3 = _fit_predict_catboost_fraud(
                    x_full, y_full, x_test, iterations=920, learning_rate=0.06, depth=6
                )
                probs = np.clip((p1 + p2 + p3) / 3.0, 0.0, 1.0)
            elif selected_model_name == "XGBoost hist (Top-80 terpilih)":
                probs = _fit_predict_xgb_fraud(
                    x_full, y_full, x_test, n_estimators=710, learning_rate=0.045, max_depth=7
                )
            elif selected_model_name == "CatBoost (Top-80 terpilih)":
                probs = _fit_predict_catboost_fraud(
                    x_full, y_full, x_test, iterations=920, learning_rate=0.06, depth=6
                )
            else:
                probs, m1 = _fit_predict_lgbm_fraud(
                    x_full,
                    y_full,
                    x_test,
                    top80_features,
                    n_estimators=920,
                    learning_rate=0.045,
                    num_leaves=63,
                    colsample_bytree=0.8,
                    min_child_samples=100,
                )
                del m1
            del x_full, x_test
            gc.collect()

    LOGGER.info(
        "Refit akhir (%s) selesai dalam %.1fs | mean_prob_test=%.5f",
        selected_model_name,
        prof.elapsed_sec,
        float(np.mean(probs)),
    )
    return probs.astype(np.float64), prof.to_dict()
