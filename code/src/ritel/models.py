"""Pelatihan, perbandingan model, ablasi fitur, dan *refit* akhir untuk Tugas 2 (Ritel).

Kandidat regresi yang dibandingkan terhadap *baseline* 4 pekan:
1. ``Ridge (log1p)``: model linear terregularisasi pada skala ``log1p(unit)`` untuk
   menangkap struktur multiplikatif promo x musiman secara transparan.
2. ``LightGBM (MAE)``: GBDT dengan fungsi rugi L1 yang selaras langsung dengan pembilang WAPE.
3. ``LightGBM (Tweedie)``: GBDT *log-link* yang dirancang khusus untuk data cacah miring
   kanan dengan proporsi nol dan efek multiplikatif.
4. ``XGBoost (Tweedie)``: keluarga GBDT kedua dengan histogram ``hist`` dan *log-link* Tweedie.
5. ``Ensemble (LGBM + XGB Tweedie)``: rata-rata berbobot dua kandidat GBDT terbaik.

Seluruh model dilatih murni pada ``train.csv`` (tanpa *early stopping* pada validasi)
dan dinilai dengan prosedur identik pada ``validation.csv``.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RESULTS_DIR, RITEL_SPEC, SEED
from src.core.io import save_report_table, write_json
from src.core.profiling import profile_block
from src.ritel.baseline import evaluate_ritel_predictions, predict_trailing_4w_baseline
from src.ritel.features import ALL_FEATURES, CATEGORICAL_FEATURES, FEATURE_GROUPS

LOGGER = logging.getLogger("uas_ml.ritel")

# Fitur numerik positif miring kanan yang dilogaritmakan khusus untuk model linear Ridge.
_LOG_NUMERIC_COLS: tuple[str, ...] = (
    "harga_normal_rp",
    "harga_efektif_rp",
    "lag_0_origin",
    "lag_1_origin",
    "lag_2_origin",
    "lag_3_origin",
    "lag_4_origin",
    "lag_8_origin",
    "lag_12_origin",
    "roll_mean_4w",
    "roll_std_4w",
    "roll_mean_8w",
    "roll_mean_12w",
    "roll_std_12w",
    "roll_max_12w",
    "roll_mean_26w",
    "ewm_mean_8w",
    "nonpromo_mean_12w",
    "nonpromo_mean_all",
    "prod_roll_mean_4w",
    "prod_roll_mean_12w",
    "branch_roll_mean_4w",
    "branch_roll_mean_12w",
    "cat_roll_mean_4w",
    "cat_roll_mean_12w",
    "lag_52w_unit",
)


def _prepare_gbdt_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Siapkan DataFrame fitur dengan kolom kategorikal bertipe ``category`` untuk GBDT."""
    x = df[feature_cols].copy()
    for col in CATEGORICAL_FEATURES:
        if col in x.columns:
            x[col] = x[col].astype("category")
    return x


def _fit_predict_ridge_log1p(
    train_panel: pd.DataFrame,
    eval_panel: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Latih regresi Ridge pada target ``log1p(unit)`` lalu balikkan dengan ``expm1``."""
    ohe_cols = [
        c
        for c in ("cabang_code", "kategori_code", "promo_combo_code", "horizon")
        if c in feature_cols
    ]
    # produk_code (1.000 kategori) diwakili oleh agregat historis produk untuk mencegah 1.000 dummy padat.
    num_cols = [c for c in feature_cols if c not in ohe_cols and c != "produk_code"]

    def _transform_num(df: pd.DataFrame) -> np.ndarray:
        arr = df[num_cols].to_numpy(dtype=np.float32, copy=True)
        for idx, col in enumerate(num_cols):
            if col in _LOG_NUMERIC_COLS:
                col_vals = arr[:, idx]
                mask = np.isfinite(col_vals)
                col_vals[mask] = np.log1p(np.maximum(col_vals[mask], 0.0))
        return arr

    x_tr_num = _transform_num(train_panel)
    x_ev_num = _transform_num(eval_panel)
    x_tr_cat = train_panel[ohe_cols].to_numpy(dtype=np.int16)
    x_ev_cat = eval_panel[ohe_cols].to_numpy(dtype=np.int16)

    num_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    pre = ColumnTransformer(
        [
            ("num", num_pipe, list(range(len(num_cols)))),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                list(range(len(num_cols), len(num_cols) + len(ohe_cols))),
            ),
        ],
        sparse_threshold=0.8,
    )
    x_tr_all = np.hstack([x_tr_num, x_tr_cat])
    x_ev_all = np.hstack([x_ev_num, x_ev_cat])
    y_tr_log = np.log1p(np.maximum(train_panel["target_unit"].to_numpy(dtype=np.float64), 0.0))

    model = Pipeline([("pre", pre), ("ridge", Ridge(alpha=25.0, random_state=SEED))])
    model.fit(x_tr_all, y_tr_log)
    pred_log = model.predict(x_ev_all)
    preds = np.maximum(np.expm1(np.clip(pred_log, -2.0, 10.0)), 0.0)
    settings = {
        "model_family": "Ridge (log1p)",
        "alpha": 25.0,
        "target_transform": "log1p",
        "n_features": len(num_cols) + len(ohe_cols),
    }
    return preds.astype(np.float64), settings


def _fit_predict_lgbm(
    train_panel: pd.DataFrame,
    eval_panel: pd.DataFrame,
    feature_cols: list[str],
    objective: str,
    n_estimators: int = 800,
    learning_rate: float = 0.055,
    num_leaves: int = 127,
    tweedie_variance_power: float = 1.25,
) -> tuple[np.ndarray, dict[str, Any], lgb.LGBMRegressor]:
    """Latih satu model LightGBM pada panel latih dan hasilkan prediksi nonnegatif."""
    params: dict[str, Any] = {
        "objective": objective,
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "max_bin": 255,
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }
    if objective == "tweedie":
        params["tweedie_variance_power"] = tweedie_variance_power

    x_tr = _prepare_gbdt_frame(train_panel, feature_cols)
    x_ev = _prepare_gbdt_frame(eval_panel, feature_cols)
    y_tr = train_panel["target_unit"].to_numpy(dtype=np.float32)

    cat_cols = [c for c in CATEGORICAL_FEATURES if c in feature_cols]
    model = lgb.LGBMRegressor(**params)
    model.fit(x_tr, y_tr, categorical_feature=cat_cols)
    preds = np.maximum(model.predict(x_ev).astype(np.float64), 0.0)
    settings = {
        "objective": objective,
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "min_child_samples": 100,
        "n_features": len(feature_cols),
    }
    if objective == "tweedie":
        settings["tweedie_variance_power"] = tweedie_variance_power
    return preds, settings, model


def _fit_predict_xgboost_tweedie(
    train_panel: pd.DataFrame,
    eval_panel: pd.DataFrame,
    feature_cols: list[str],
    n_estimators: int = 600,
    learning_rate: float = 0.055,
    max_depth: int = 8,
    tweedie_variance_power: float = 1.25,
) -> tuple[np.ndarray, dict[str, Any], xgb.XGBRegressor]:
    """Latih XGBoost histogram dengan fungsi rugi Tweedie (*log-link*) dan kategori native."""
    x_tr = _prepare_gbdt_frame(train_panel, feature_cols)
    x_ev = _prepare_gbdt_frame(eval_panel, feature_cols)
    y_tr = train_panel["target_unit"].to_numpy(dtype=np.float32)

    model = xgb.XGBRegressor(
        objective="reg:tweedie",
        tweedie_variance_power=tweedie_variance_power,
        tree_method="hist",
        enable_categorical=True,
        max_cat_to_onehot=8,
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
    preds = np.maximum(model.predict(x_ev).astype(np.float64), 0.0)
    settings = {
        "objective": "reg:tweedie",
        "tweedie_variance_power": tweedie_variance_power,
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "n_features": len(feature_cols),
    }
    return preds, settings, model


def run_model_comparison(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_panel: pd.DataFrame,
    val_panel: pd.DataFrame,
    slow_seller_keys: set[tuple[str, str]],
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, float]]:
    """Bandingkan baseline 4 pekan dan kandidat regresi pada ``validation.csv``.

    Args:
        train_df: Data mentah ``train.csv`` (untuk baseline 4 pekan).
        val_df: Data mentah ``validation.csv``.
        train_panel: Panel fitur latih hasil :func:`build_direct_datasets`.
        val_panel: Panel fitur validasi sejajar dengan urutan ``val_df``.
        slow_seller_keys: Himpunan ``(cabang, produk)`` berstatus *slow seller*.

    Returns:
        Tuple ``(results_dict, val_predictions_by_model, lgbm_feature_importance)``.
    """
    records: list[dict[str, Any]] = []
    val_preds: dict[str, np.ndarray] = {}
    feature_importance: dict[str, float] = {}

    def _record(
        model_name: str,
        feature_set_label: str,
        settings_str: str,
        preds: np.ndarray,
        prof_dict: dict[str, Any],
    ) -> dict[str, Any]:
        ev = evaluate_ritel_predictions(val_df, preds, slow_seller_keys)
        entry = {
            "model": model_name,
            "feature_set": feature_set_label,
            "settings": settings_str,
            "wape_pct": ev["overall"]["wape_pct"],
            "mae": ev["overall"]["mae"],
            "rmse": ev["overall"]["rmse"],
            "bias": ev["overall"]["bias"],
            "slow_wape_pct": ev["slow_sellers"]["wape_pct"],
            "regular_wape_pct": ev["regular_sellers"]["wape_pct"],
            "promo_wape_pct": ev["promo_weeks"]["wape_pct"],
            "nonpromo_wape_pct": ev["nonpromo_weeks"]["wape_pct"],
            "train_time_sec": prof_dict["elapsed_sec"],
            "peak_rss_mb": prof_dict["peak_rss_mb"],
            "hardware": prof_dict["hardware"],
            "breakdown": ev,
        }
        records.append(entry)
        val_preds[model_name] = preds
        LOGGER.info(
            "Model %-24s | WAPE=%.3f%% | MAE=%.3f | RMSE=%.3f | Slow=%.3f%% | Promo=%.3f%% | %.1fs",
            model_name,
            entry["wape_pct"],
            entry["mae"],
            entry["rmse"],
            entry["slow_wape_pct"],
            entry["promo_wape_pct"],
            entry["train_time_sec"],
        )
        return entry

    # 1. Baseline wajib 4 pekan terakhir.
    with profile_block("ritel_baseline_4w") as p_base:
        pred_base = predict_trailing_4w_baseline(
            train_df, val_df, cutoff_date=RITEL_SPEC.val_cutoff_date
        )
    _record(
        "Baseline 4-pekan",
        "Rata-rata 4 pekan terakhir",
        "Mean(t-3..t) konstan h=1..4",
        pred_base,
        p_base.to_dict(),
    )

    # 2. Ridge pada skala log1p.
    with profile_block("ritel_ridge_log1p") as p_ridge:
        pred_ridge, _ = _fit_predict_ridge_log1p(train_panel, val_panel, ALL_FEATURES)
    _record(
        "Ridge (log1p)",
        f"Lengkap ({len(ALL_FEATURES)} fitur, non-produk OHE)",
        "alpha=25, target log1p",
        pred_ridge,
        p_ridge.to_dict(),
    )
    gc.collect()

    # 3. LightGBM MAE (L1).
    with profile_block("ritel_lgbm_mae") as p_mae:
        pred_lgb_mae, _, _ = _fit_predict_lgbm(
            train_panel, val_panel, ALL_FEATURES, objective="regression_l1"
        )
    _record(
        "LightGBM (MAE)",
        f"Lengkap ({len(ALL_FEATURES)} fitur)",
        "L1, 800 trees, leaves=127, lr=0.055",
        pred_lgb_mae,
        p_mae.to_dict(),
    )
    gc.collect()

    # 4. LightGBM Tweedie (log-link).
    with profile_block("ritel_lgbm_tweedie") as p_tw:
        pred_lgb_tw, _, lgb_tw_model = _fit_predict_lgbm(
            train_panel, val_panel, ALL_FEATURES, objective="tweedie", tweedie_variance_power=1.25
        )
    _record(
        "LightGBM (Tweedie)",
        f"Lengkap ({len(ALL_FEATURES)} fitur)",
        "Tweedie p=1.25, 800 trees, leaves=127, lr=0.055",
        pred_lgb_tw,
        p_tw.to_dict(),
    )
    gains = lgb_tw_model.booster_.feature_importance(importance_type="gain")
    total_gain = float(np.sum(gains)) or 1.0
    feature_importance = {
        feat: float(g / total_gain)
        for feat, g in sorted(
            zip(ALL_FEATURES, gains, strict=True), key=lambda kv: kv[1], reverse=True
        )
    }
    del lgb_tw_model
    gc.collect()

    # 5. XGBoost Tweedie (log-link).
    with profile_block("ritel_xgb_tweedie") as p_xgb:
        pred_xgb_tw, _, xgb_model = _fit_predict_xgboost_tweedie(
            train_panel, val_panel, ALL_FEATURES, tweedie_variance_power=1.25
        )
    _record(
        "XGBoost (Tweedie)",
        f"Lengkap ({len(ALL_FEATURES)} fitur)",
        "Tweedie p=1.25, hist, 600 trees, depth=8, lr=0.055",
        pred_xgb_tw,
        p_xgb.to_dict(),
    )
    del xgb_model
    gc.collect()

    # 6. Ensemble dua GBDT Tweedie (bobot rata-rata 50/50 — tanpa tuning berlebihan pada validasi).
    pred_ens = 0.5 * pred_lgb_tw + 0.5 * pred_xgb_tw
    ens_prof = {
        "elapsed_sec": round(p_tw.elapsed_sec + p_xgb.elapsed_sec, 3),
        "peak_rss_mb": max(p_tw.peak_rss_mb, p_xgb.peak_rss_mb),
        "hardware": p_tw.hardware,
    }
    _record(
        "Ensemble (LGBM + XGB)",
        f"Lengkap ({len(ALL_FEATURES)} fitur)",
        "0,50 LightGBM-Tweedie + 0,50 XGBoost-Tweedie",
        pred_ens,
        ens_prof,
    )

    best_by_wape = min(records, key=lambda r: r["wape_pct"])["model"]
    best_by_rmse = min(records, key=lambda r: r["rmse"])["model"]
    best_by_slow = min(records, key=lambda r: r["slow_wape_pct"])["model"]

    table_df = pd.DataFrame(
        [
            {
                "model": r["model"],
                "feature_set": r["feature_set"],
                "settings": r["settings"],
                "wape_pct": round(r["wape_pct"], 4),
                "mae": round(r["mae"], 4),
                "rmse": round(r["rmse"], 4),
                "bias": round(r["bias"], 4),
                "slow_wape_pct": round(r["slow_wape_pct"], 4),
                "promo_wape_pct": round(r["promo_wape_pct"], 4),
                "train_time_sec": r["train_time_sec"],
                "peak_rss_mb": r["peak_rss_mb"],
                "hardware": r["hardware"],
            }
            for r in records
        ]
    )
    save_report_table(table_df, "ritel_model_comparison")

    summary = {
        "primary_metric": "WAPE (%)",
        "selected_model": best_by_wape,
        "best_by_rmse": best_by_rmse,
        "best_by_slow_wape": best_by_slow,
        "models": records,
        "top_20_feature_importance": dict(list(feature_importance.items())[:20]),
    }
    write_json(summary, RESULTS_DIR / "ritel_models.json")
    return summary, val_preds, feature_importance


def run_feature_ablation(
    val_df: pd.DataFrame,
    train_panel: pd.DataFrame,
    val_panel: pd.DataFrame,
    slow_seller_keys: set[tuple[str, str]],
    full_lgbm_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Jalankan studi ablasi kelompok fitur dengan melatih ulang ``LightGBM (Tweedie)``.

    Tiga kelompok utama dihapus satu per satu (``promo_schedule``, ``seasonality``,
    dan ``hierarchy_history``) lalu perubahan galat WAPE, MAE, *slow sellers*, dan
    pekan promo diukur pada baris validasi yang sama persis.

    Args:
        val_df: Data mentah ``validation.csv``.
        train_panel: Panel latih lengkap.
        val_panel: Panel validasi lengkap.
        slow_seller_keys: Himpunan pasangan *slow seller*.
        full_lgbm_metrics: Entri metrik ``LightGBM (Tweedie)`` penuh sebagai acuan.

    Returns:
        Kamus hasil ablasi yang juga disimpan ke ``ritel_ablation.json`` dan tabel CSV.
    """
    groups_to_ablate = ("promo_schedule", "seasonality", "hierarchy_history")
    base_wape = float(full_lgbm_metrics["wape_pct"])
    base_mae = float(full_lgbm_metrics["mae"])
    base_promo_wape = float(full_lgbm_metrics["promo_wape_pct"])

    ablation_rows: list[dict[str, Any]] = [
        {
            "experiment": "Penuh (semua 5 kelompok)",
            "removed_group": "-",
            "n_features": len(ALL_FEATURES),
            "wape_pct": base_wape,
            "delta_wape_pp": 0.0,
            "mae": base_mae,
            "delta_mae": 0.0,
            "slow_wape_pct": float(full_lgbm_metrics["slow_wape_pct"]),
            "promo_wape_pct": base_promo_wape,
            "delta_promo_wape_pp": 0.0,
            "train_time_sec": float(full_lgbm_metrics["train_time_sec"]),
        }
    ]

    for grp in groups_to_ablate:
        removed = set(FEATURE_GROUPS[grp])
        kept = [c for c in ALL_FEATURES if c not in removed]
        with profile_block(f"ritel_ablation_no_{grp}") as prof:
            preds, _, model = _fit_predict_lgbm(
                train_panel,
                val_panel,
                kept,
                objective="tweedie",
                tweedie_variance_power=1.25,
            )
        del model
        gc.collect()
        ev = evaluate_ritel_predictions(val_df, preds, slow_seller_keys)
        row = {
            "experiment": f"Tanpa {grp}",
            "removed_group": grp,
            "n_features": len(kept),
            "wape_pct": ev["overall"]["wape_pct"],
            "delta_wape_pp": ev["overall"]["wape_pct"] - base_wape,
            "mae": ev["overall"]["mae"],
            "delta_mae": ev["overall"]["mae"] - base_mae,
            "slow_wape_pct": ev["slow_sellers"]["wape_pct"],
            "promo_wape_pct": ev["promo_weeks"]["wape_pct"],
            "delta_promo_wape_pp": ev["promo_weeks"]["wape_pct"] - base_promo_wape,
            "train_time_sec": prof.elapsed_sec,
        }
        ablation_rows.append(row)
        LOGGER.info(
            "Ablasi tanpa %-18s | WAPE=%.3f%% (%+.3f pp) | Promo=%.3f%% (%+.3f pp) | %.1fs",
            grp,
            row["wape_pct"],
            row["delta_wape_pp"],
            row["promo_wape_pct"],
            row["delta_promo_wape_pp"],
            prof.elapsed_sec,
        )

    save_report_table(pd.DataFrame(ablation_rows), "ritel_ablation")
    result = {"base_model": "LightGBM (Tweedie)", "ablation": ablation_rows}
    write_json(result, RESULTS_DIR / "ritel_ablation.json")
    return result


def refit_and_predict_test(
    full_train_panel: pd.DataFrame,
    test_panel: pd.DataFrame,
    selected_model_name: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Latih ulang model terpilih pada gabungan ``train + validation`` dan prediksi Desember 2024.

    Args:
        full_train_panel: Panel latih dibangun hingga cutoff ``2024-12-01`` (152 pekan).
        test_panel: Panel fitur ``test.csv`` (4 pekan Desember 2024) dari origin ``2024-11-25``.
        selected_model_name: Nama model pemenang pada validasi.

    Returns:
        Tuple ``(test_predictions, refit_profile_dict)``.
    """
    fitters: dict[str, Callable[[], np.ndarray]] = {}

    def _run_lgbm_tw() -> np.ndarray:
        preds, _, m = _fit_predict_lgbm(
            full_train_panel,
            test_panel,
            ALL_FEATURES,
            objective="tweedie",
            tweedie_variance_power=1.25,
        )
        del m
        gc.collect()
        return preds

    def _run_lgbm_mae() -> np.ndarray:
        preds, _, m = _fit_predict_lgbm(
            full_train_panel,
            test_panel,
            ALL_FEATURES,
            objective="regression_l1",
        )
        del m
        gc.collect()
        return preds

    def _run_xgb_tw() -> np.ndarray:
        preds, _, m = _fit_predict_xgboost_tweedie(
            full_train_panel,
            test_panel,
            ALL_FEATURES,
            tweedie_variance_power=1.25,
        )
        del m
        gc.collect()
        return preds

    def _run_ensemble() -> np.ndarray:
        return 0.5 * _run_lgbm_tw() + 0.5 * _run_xgb_tw()

    fitters = {
        "LightGBM (Tweedie)": _run_lgbm_tw,
        "LightGBM (MAE)": _run_lgbm_mae,
        "XGBoost (Tweedie)": _run_xgb_tw,
        "Ensemble (LGBM + XGB)": _run_ensemble,
    }
    if selected_model_name not in fitters:
        raise ValueError(f"Model terpilih tidak didukung untuk refit: {selected_model_name!r}")

    with profile_block("ritel_final_refit") as prof:
        preds = np.maximum(fitters[selected_model_name](), 0.0)
    LOGGER.info(
        "Refit akhir (%s) selesai dalam %.1fs | total prediksi Des=%.1f unit",
        selected_model_name,
        prof.elapsed_sec,
        float(np.sum(preds)),
    )
    return preds, prof.to_dict()
