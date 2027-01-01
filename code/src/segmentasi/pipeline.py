"""Orkestrator end-to-end untuk seluruh eksperimen dan keluaran Tugas 3 (Segmentasi).

Dipanggil langsung oleh ``python code/run_all.py --stages segmentasi`` atau dari
notebook ``code/notebooks/03_segmentasi_clustering.ipynb``.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    PRED_CLUSTER_PATH,
    RESULTS_DIR,
    SEED,
    SEGMENTASI_SPEC,
    ensure_output_dirs,
    resolve_data_dir,
)
from src.core.io import write_json, write_validated_csv
from src.core.profiling import set_global_seed
from src.segmentasi.audit import run_segmentasi_audit
from src.segmentasi.clustering import SELECTED_K, run_temporal_experiments
from src.segmentasi.features import load_customer_features, load_future_90d_outcomes
from src.segmentasi.profiling import build_profiles_and_recommendations, fit_final_day630_segments

LOGGER = logging.getLogger("uas_ml.segmentasi")


def run_pipeline(data_dir: Path | None = None) -> dict[str, Any]:
    """Jalankan seluruh tahapan Tugas 3: audit, fitur, eksperimen 540->630, refit 630, dan ``cluster.csv``.

    Args:
        data_dir: Direktori root dataset UAS (opsional).

    Returns:
        Ringkasan akhir seluruh tahapan Tugas 3 beserta hasil validasi ``cluster.csv``.
    """
    set_global_seed(SEED)
    ensure_output_dirs()
    base_dir = data_dir or resolve_data_dir()

    LOGGER.info("Tahap 1/5: Audit dan rekonsiliasi int64 dataset Segmentasi...")
    audit = run_segmentasi_audit(base_dir)

    LOGGER.info("Tahap 2/5: Bangun fitur hari 1-540 dan target perilaku aktual hari 541-630...")
    df_540 = load_customer_features(SEGMENTASI_SPEC.temporal_val_cutoff_day, base_dir)
    fut_outcomes = load_future_90d_outcomes(
        SEGMENTASI_SPEC.temporal_val_cutoff_day,
        SEGMENTASI_SPEC.full_cutoff_day,
        base_dir,
    )

    LOGGER.info(
        "Tahap 3/5: Perbandingan RFM vs 38 fitur, 3 representasi, 3 algoritma, dan stabilitas 5-run..."
    )
    exp_summary, labels_540 = run_temporal_experiments(df_540, fut_outcomes, seed=SEED)

    LOGGER.info(
        "Tahap 4/5: Bangun ulang fitur hari 1-630 untuk 500.000 pelanggan dan fit segmen final..."
    )
    df_630 = load_customer_features(SEGMENTASI_SPEC.full_cutoff_day, base_dir)
    labels_630, final_profile = fit_final_day630_segments(df_630, k=SELECTED_K, seed=SEED)

    LOGGER.info(
        "Tahap 5/5: Susun profil bisnis, pasangan mirip-RFM, desain RCT, dan validasi cluster.csv..."
    )
    profiles_summary = build_profiles_and_recommendations(
        df_540, labels_540, fut_outcomes, df_630, labels_630, exp_summary
    )

    sub_df = pd.DataFrame(
        {
            "customer_id": df_630["customer_id"].to_numpy(),
            "cluster": labels_630,
        }
    )
    template_path = base_dir / SEGMENTASI_SPEC.folder_name / "sample_submission.csv"
    sub_check = write_validated_csv(
        sub_df,
        PRED_CLUSTER_PATH,
        task="segmentasi",
        template_path=template_path,
    )

    del df_540, fut_outcomes, df_630
    gc.collect()

    summary = {
        "selected_model": exp_summary["selected_model"],
        "selected_k": SELECTED_K,
        "temporal_r2_mean": exp_summary["metric_limitation"]["selected_temporal_r2"],
        "stability_ari_mean": exp_summary["stability_5runs"]["ari_mean"],
        "stability_nmi_mean": exp_summary["stability_5runs"]["nmi_mean"],
        "final_day630_profile": final_profile,
        "submission_validation": sub_check,
        "rfm_similar_pair": profiles_summary["rfm_similar_pair"],
        "late_reviews_crossing_540": audit["reviews"]["late_reviews_crossing_540"],
    }
    write_json(summary, RESULTS_DIR / "segmentasi_pipeline_summary.json")
    LOGGER.info(
        "Tugas 3 selesai | Model=%s | R2=%.4f | ARI=%.4f | cluster.csv valid (%d baris, %d segmen)",
        summary["selected_model"],
        summary["temporal_r2_mean"],
        summary["stability_ari_mean"],
        sub_check["rows"],
        sub_check["n_clusters"],
    )
    return summary
