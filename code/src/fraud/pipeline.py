"""Orkestrator end-to-end untuk seluruh eksperimen dan keluaran Tugas 1 (Fraud).

Dipanggil langsung oleh ``python code/run_all.py --stages fraud`` atau dari
notebook ``code/notebooks/01_fraud_klasifikasi.ipynb``.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    FRAUD_SPEC,
    PRED_FRAUD_PATH,
    RESULTS_DIR,
    SEED,
    ensure_output_dirs,
    resolve_data_dir,
)
from src.core.io import write_json, write_validated_csv
from src.core.profiling import set_global_seed
from src.fraud.analysis import run_fraud_queue_and_error_analysis
from src.fraud.audit import run_fraud_audit
from src.fraud.baseline import run_fraud_streaming_baselines
from src.fraud.loader import load_fraud_meta_and_target
from src.fraud.models import refit_and_predict_fraud_test, run_fraud_model_experiments

LOGGER = logging.getLogger("uas_ml.fraud")


def run_pipeline(data_dir: Path | None = None) -> dict[str, Any]:
    """Jalankan seluruh tahapan Tugas 1: audit, baseline, seleksi Top-80, GBDT, SHAP, refit, dan CSV.

    Args:
        data_dir: Direktori root dataset UAS (opsional).

    Returns:
        Ringkasan akhir Tugas 1 termasuk hasil validasi ``prediksi_klasifikasi.csv``.
    """
    set_global_seed(SEED)
    ensure_output_dirs()
    base_dir = data_dir or resolve_data_dir()

    LOGGER.info("Tahap 1/5: Audit dataset Fraud (tren fraud rate & sentinel -1)...")
    audit = run_fraud_audit(base_dir)

    LOGGER.info("Tahap 2/5: Baseline streaming SGD (80 non-riwayat vs 512 lengkap)...")
    run_fraud_streaming_baselines(base_dir)

    LOGGER.info(
        "Tahap 3/5: Perbandingan GBDT, seleksi Top-80 train-only, & resampling train-only..."
    )
    val_meta = load_fraud_meta_and_target("validation", base_dir)
    models_summary, val_probs, top80_features, lgb_top_model = run_fraud_model_experiments(
        val_meta, data_dir=base_dir
    )
    selected_model = models_summary["selected_model"]

    LOGGER.info("Tahap 4/5: Simulasi antrean 250/hari, trade-off kapasitas, & analisis SHAP...")
    analysis_summary = run_fraud_queue_and_error_analysis(
        val_meta=val_meta,
        val_probs=val_probs,
        models_summary=models_summary,
        top80_features=top80_features,
        lgb_top_model=lgb_top_model,
        recall_ceiling=audit["val_recall_at_250_theoretical_ceiling"],
        data_dir=base_dir,
    )
    del lgb_top_model, val_probs, val_meta
    gc.collect()

    LOGGER.info("Tahap 5/5: Refit akhir (train + val) dan penulisan prediksi_klasifikasi.csv...")
    test_probs, refit_profile = refit_and_predict_fraud_test(
        top80_features, selected_model, data_dir=base_dir
    )
    test_meta = load_fraud_meta_and_target("test", base_dir)
    sub_df = pd.DataFrame(
        {
            "event_id": test_meta["event_id"].to_numpy(),
            "probability": test_probs,
        }
    )
    template_path = base_dir / FRAUD_SPEC.folder_name / "sample_submission.csv"
    sub_check = write_validated_csv(
        sub_df,
        PRED_FRAUD_PATH,
        task="fraud",
        template_path=template_path,
    )

    best_entry = next(r for r in models_summary["models"] if r["model"] == selected_model)
    summary = {
        "selected_model": selected_model,
        "recall_at_250": best_entry["recall_at_250"],
        "precision_at_250": best_entry["precision_at_250"],
        "average_precision": best_entry["average_precision"],
        "rupiah_recall_at_250": best_entry["rupiah_recall_at_250"],
        "val_recall_ceiling": audit["val_recall_at_250_theoretical_ceiling"],
        "refit_profile": refit_profile,
        "submission_validation": sub_check,
        "false_alarm_event_id": analysis_summary["false_alarm_case"]["event_id"],
        "missed_fraud_event_id": analysis_summary["missed_fraud_case"]["event_id"],
    }
    write_json(summary, RESULTS_DIR / "fraud_pipeline_summary.json")
    LOGGER.info(
        "Tugas 1 selesai | Model=%s | Rec@250=%.4f | Prec@250=%.4f | AP=%.4f | "
        "prediksi_klasifikasi.csv valid (%d baris)",
        selected_model,
        summary["recall_at_250"],
        summary["precision_at_250"],
        summary["average_precision"],
        sub_check["rows"],
    )
    return summary
