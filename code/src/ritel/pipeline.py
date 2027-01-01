"""Orkestrator end-to-end untuk seluruh eksperimen dan keluaran Tugas 2 (Ritel).

Dipanggil langsung oleh ``python code/run_all.py --stages ritel`` atau dari
notebook ``code/notebooks/02_ritel_regresi.ipynb``.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    PRED_RITEL_PATH,
    RESULTS_DIR,
    RITEL_SPEC,
    SEED,
    ensure_output_dirs,
    resolve_data_dir,
)
from src.core.io import save_report_table, write_json, write_validated_csv
from src.core.profiling import set_global_seed
from src.ritel.analysis import run_error_and_metric_analysis
from src.ritel.audit import define_slow_sellers, load_ritel_split, load_stok_table, run_ritel_audit
from src.ritel.features import build_category_maps, build_direct_datasets
from src.ritel.models import refit_and_predict_test, run_feature_ablation, run_model_comparison
from src.ritel.restock import run_restock_simulation

LOGGER = logging.getLogger("uas_ml.ritel")


def run_pipeline(data_dir: Path | None = None) -> dict[str, Any]:
    """Jalankan seluruh tahapan Tugas 2: audit, fitur, model, ablasi, analisis, refit, dan restock.

    Args:
        data_dir: Direktori root dataset UAS (opsional).

    Returns:
        Ringkasan akhir seluruh tahapan Tugas 2 termasuk hasil validasi ``prediksi_regresi.csv``.
    """
    set_global_seed(SEED)
    ensure_output_dirs()
    base_dir = data_dir or resolve_data_dir()

    LOGGER.info("Tahap 1/6: Audit dataset Ritel...")
    audit = run_ritel_audit(base_dir)

    LOGGER.info("Tahap 2/6: Muat data dan bangun panel fitur direct multi-step (validasi)...")
    train_df = load_ritel_split("train", base_dir)
    val_df = load_ritel_split("validation", base_dir)
    slow_df, _ = define_slow_sellers(train_df)
    slow_keys = set(
        zip(
            slow_df.loc[slow_df["is_slow_seller"], "cabang"].astype(str),
            slow_df.loc[slow_df["is_slow_seller"], "produk"].astype(str),
            strict=True,
        )
    )
    cat_maps = build_category_maps(train_df)
    train_panel, val_panel = build_direct_datasets(
        train_df,
        val_df,
        cutoff_date=RITEL_SPEC.val_cutoff_date,
        cat_maps=cat_maps,
    )

    LOGGER.info("Tahap 3/6: Perbandingan model pada validation.csv...")
    models_summary, val_preds, _ = run_model_comparison(
        train_df, val_df, train_panel, val_panel, slow_keys
    )
    selected_model = models_summary["selected_model"]
    lgbm_tw_entry = next(r for r in models_summary["models"] if r["model"] == "LightGBM (Tweedie)")

    LOGGER.info("Tahap 4/6: Studi ablasi kelompok fitur...")
    ablation_summary = run_feature_ablation(
        val_df, train_panel, val_panel, slow_keys, lgbm_tw_entry
    )

    LOGGER.info("Tahap 5/6: Analisis galat, slow sellers, promo, dan keterbatasan WAPE...")
    error_summary = run_error_and_metric_analysis(
        val_df, val_preds, models_summary, ablation_summary, slow_keys
    )

    del train_panel, val_panel
    gc.collect()

    LOGGER.info(
        "Tahap 6/6: Refit train+val hingga 1 Des 2024, prediksi test.csv, dan simulasi stok..."
    )
    test_df = load_ritel_split("test", base_dir)
    full_hist = pd.concat([train_df, val_df], ignore_index=True)
    del train_df
    gc.collect()

    full_train_panel, test_panel = build_direct_datasets(
        full_hist,
        test_df,
        cutoff_date=RITEL_SPEC.test_cutoff_date,
        cat_maps=cat_maps,
    )
    del full_hist
    gc.collect()

    test_pred, refit_profile = refit_and_predict_test(full_train_panel, test_panel, selected_model)
    del full_train_panel, test_panel
    gc.collect()

    sub_df = pd.DataFrame({"id": test_df["id"].astype(str), "unit": test_pred})
    template_path = base_dir / RITEL_SPEC.folder_name / "sample_submission.csv"
    sub_check = write_validated_csv(
        sub_df,
        PRED_RITEL_PATH,
        task="ritel",
        template_path=template_path,
    )

    # Ringkasan profil mingguan prediksi Desember 2024 sebagai pemeriksaan kewajaran.
    dec_weekly = (
        test_df[["awal_pekan", "diskon_persen", "pajangan_utama", "acara_cabang"]]
        .assign(pred_unit=test_pred)
        .groupby("awal_pekan", as_index=False)
        .agg(
            total_pred_units=("pred_unit", "sum"),
            mean_pred_unit=("pred_unit", "mean"),
            discount_rate=("diskon_persen", lambda s: float((s > 0).mean())),
            event_rate=("acara_cabang", "mean"),
        )
    )
    dec_weekly["awal_pekan"] = dec_weekly["awal_pekan"].dt.strftime("%Y-%m-%d")
    save_report_table(dec_weekly, "ritel_december_forecast_weekly")

    stok_df = load_stok_table(base_dir)
    restock_summary = run_restock_simulation(
        val_df, val_preds[selected_model], test_df, test_pred, stok_df, seed=SEED
    )

    summary = {
        "selected_model": selected_model,
        "refit_profile": refit_profile,
        "submission_validation": sub_check,
        "december_weekly_forecast": dec_weekly.to_dict(orient="records"),
        "audit_slow_threshold": audit["slow_sellers"]["threshold_mean_unit"],
        "largest_miss_abs_error": error_summary["largest_miss"]["abs_error"],
        "restock_normal_saving_pct": restock_summary["scenarios"][0]["saving_pct"],
    }
    write_json(summary, RESULTS_DIR / "ritel_pipeline_summary.json")
    LOGGER.info(
        "Tugas 2 selesai | Model=%s | prediksi_regresi.csv valid (%d baris, total=%.1f unit)",
        selected_model,
        sub_check["rows"],
        sub_check["total_units"],
    )
    return summary
