"""Eksperimen clustering multi-algoritma, validasi temporal 540->630, dan uji stabilitas Tugas 3.

Membandingkan:
- Baseline RFM (``MiniBatchKMeans`` K=4, K=8) vs 38 fitur perilaku.
- Tiga representasi: ``Scaled (38D)``, ``PCA (13D)``, dan ``UMAP (8D)``.
- Tiga algoritma clustering: ``KMeans`` (penuh), ``GaussianMixture`` (sampel stratifikasi
  50.000 + penugasan probabilistik penuh), dan ``Birch + Ward`` (sampel stratifikasi
  50.000 + penugasan penuh).
- Beberapa kerincian ``K`` (4, 6, 8, 10, 12, serta uji titik jenuh K=20 untuk keterbatasan metrik).
- Uji stabilitas 5 percobaan (3 seed penuh + 2 subsampel 80%) dengan ARI dan NMI.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import Birch, KMeans, MiniBatchKMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from src.config import RESULTS_DIR, SEED
from src.core.io import save_report_table, write_json
from src.core.metrics import compute_pairwise_stability, compute_split_half_temporal_r2
from src.core.profiling import profile_block
from src.segmentasi.representation import (
    build_representations,
    preprocess_behavioral_features,
    preprocess_rfm,
    sample_stratified_indices,
)

LOGGER = logging.getLogger("uas_ml.segmentasi")

SELECTED_K: int = 12
INTERNAL_SAMPLE_SIZE: int = 10_000
MODEL_SAMPLE_SIZE: int = 50_000


def _internal_metrics_on_sample(
    x_eval: np.ndarray,
    labels: np.ndarray,
    eval_idx: np.ndarray,
) -> dict[str, float]:
    """Hitung Silhouette, Davies-Bouldin, dan Calinski-Harabasz pada sampel tetap yang sama."""
    xs = x_eval[eval_idx]
    ls = labels[eval_idx]
    valid = ls != -1
    if len(np.unique(ls[valid])) < 2:
        return {"silhouette": 0.0, "davies_bouldin": 99.0, "calinski_harabasz": 0.0}
    return {
        "silhouette": float(silhouette_score(xs[valid], ls[valid])),
        "davies_bouldin": float(davies_bouldin_score(xs[valid], ls[valid])),
        "calinski_harabasz": float(calinski_harabasz_score(xs[valid], ls[valid])),
    }


def _evaluate_candidate(
    name: str,
    feature_set: str,
    representation: str,
    algorithm: str,
    k: int,
    settings: str,
    x_for_internal: np.ndarray,
    labels: np.ndarray,
    fut_outcomes: pd.DataFrame,
    eval_idx: np.ndarray,
    prof_dict: dict[str, Any],
) -> dict[str, Any]:
    """Evaluasi satu kandidat clustering dengan metrik temporal 90 hari dan metrik internal."""
    tr2 = compute_split_half_temporal_r2(labels, fut_outcomes, seed=SEED)
    internal = _internal_metrics_on_sample(x_for_internal, labels, eval_idx)
    counts = pd.Series(labels).value_counts(normalize=True)
    non_noise_counts = counts[counts.index != -1]
    noise_share = float(counts.get(-1, 0.0))

    entry = {
        "experiment": name,
        "feature_set": feature_set,
        "representation": representation,
        "algorithm": algorithm,
        "k": int(k),
        "settings": settings,
        "temporal_r2_mean": tr2.mean_r2,
        "temporal_r2_orders": tr2.r2_orders,
        "temporal_r2_spend": tr2.r2_spend,
        "temporal_r2_active_days": tr2.r2_active_days,
        "silhouette": internal["silhouette"],
        "davies_bouldin": internal["davies_bouldin"],
        "calinski_harabasz": internal["calinski_harabasz"],
        "min_cluster_share": float(non_noise_counts.min()) if len(non_noise_counts) else 0.0,
        "max_cluster_share": float(non_noise_counts.max()) if len(non_noise_counts) else 0.0,
        "noise_share": noise_share,
        "train_time_sec": prof_dict["elapsed_sec"],
        "peak_rss_mb": prof_dict["peak_rss_mb"],
        "hardware": prof_dict["hardware"],
    }
    LOGGER.info(
        "%-30s | R2=%.4f (ord=%.4f spd=%.4f day=%.4f) | Sil=%.4f DB=%.3f | %.1fs",
        name,
        entry["temporal_r2_mean"],
        entry["temporal_r2_orders"],
        entry["temporal_r2_spend"],
        entry["temporal_r2_active_days"],
        entry["silhouette"],
        entry["davies_bouldin"],
        entry["train_time_sec"],
    )
    return entry


def run_temporal_experiments(
    df_540: pd.DataFrame,
    fut_outcomes: pd.DataFrame,
    seed: int = SEED,
) -> tuple[dict[str, Any], np.ndarray]:
    """Jalankan seluruh eksperimen perbandingan pada hari 1–540 dan validasi di hari 541–630.

    Args:
        df_540: Matriks fitur pelanggan ``signup_day <= 540`` (477.031 baris).
        fut_outcomes: Perilaku aktual hari 541–630 sejajar dengan ``df_540``.
        seed: Benih acak global.

    Returns:
        Tuple ``(experiments_summary_dict, selected_day540_labels)``.
    """
    eval_idx = sample_stratified_indices(df_540, sample_size=INTERNAL_SAMPLE_SIZE, seed=seed)
    fit_idx = sample_stratified_indices(df_540, sample_size=MODEL_SAMPLE_SIZE, seed=seed + 1)

    x_rfm = preprocess_rfm(df_540)
    scaled_bundle = preprocess_behavioral_features(df_540)
    reps, rep_meta = build_representations(df_540, scaled_bundle.x_scaled, seed=seed)
    pca_key = next(k for k in reps if k.startswith("PCA"))
    x_scaled = reps["Scaled (38D)"]
    x_pca = reps[pca_key]
    x_umap = reps["UMAP (8D)"]

    records: list[dict[str, Any]] = []
    selected_labels_540: np.ndarray | None = None

    # 1. Baseline RFM (3 fitur) sesuai notebook awal.
    for k in (4, 8):
        with profile_block(f"rfm_mbkm_k{k}") as prof:
            lbl = MiniBatchKMeans(
                n_clusters=k, batch_size=8192, n_init=3, random_state=seed
            ).fit_predict(x_rfm)
        records.append(
            _evaluate_candidate(
                name=f"RFM MiniBatchKMeans (K={k})",
                feature_set="RFM (3 fitur)",
                representation="RFM log1p+Std (3D)",
                algorithm="MiniBatchKMeans",
                k=k,
                settings="batch=8192, n_init=3",
                x_for_internal=x_rfm,
                labels=lbl,
                fut_outcomes=fut_outcomes,
                eval_idx=eval_idx,
                prof_dict=prof.to_dict(),
            )
        )

    # 2. Perbandingan representasi (Scaled 38D vs PCA 13D vs UMAP 8D) dengan KMeans lintas K.
    for rep_name, x_mat in (("Scaled (38D)", x_scaled), (pca_key, x_pca), ("UMAP (8D)", x_umap)):
        k_list = (4, 6, 8, 10, 12) if rep_name != "UMAP (8D)" else (6, 8, 10, 12)
        for k in k_list:
            with profile_block(f"km_{rep_name}_k{k}") as prof:
                lbl = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x_mat)
            records.append(
                _evaluate_candidate(
                    name=f"KMeans {rep_name} (K={k})",
                    feature_set="Perilaku (38 fitur, 5 sumber)",
                    representation=rep_name,
                    algorithm="KMeans",
                    k=k,
                    settings="Lloyd/Elkan penuh, n_init=10",
                    x_for_internal=x_mat,
                    labels=lbl,
                    fut_outcomes=fut_outcomes,
                    eval_idx=eval_idx,
                    prof_dict=prof.to_dict(),
                )
            )
            if rep_name == "Scaled (38D)" and k == SELECTED_K:
                selected_labels_540 = lbl.copy()

    # 3. Perbandingan 3 algoritma clustering pada PCA (13D): GMM dan Birch+Ward pada sampel 50k.
    for k in (8, 10, 12):
        with profile_block(f"gmm_pca_k{k}") as prof:
            gmm = GaussianMixture(
                n_components=k,
                covariance_type="full",
                reg_covar=1e-3,
                n_init=2,
                random_state=seed,
            )
            gmm.fit(x_pca[fit_idx])
            lbl_gmm = gmm.predict(x_pca)
        records.append(
            _evaluate_candidate(
                name=f"GMM (full) {pca_key} (K={k})",
                feature_set="Perilaku (38 fitur, 5 sumber)",
                representation=pca_key,
                algorithm="GaussianMixture",
                k=k,
                settings=f"full, reg=1e-3, fit={MODEL_SAMPLE_SIZE:,} -> predict penuh",
                x_for_internal=x_pca,
                labels=lbl_gmm,
                fut_outcomes=fut_outcomes,
                eval_idx=eval_idx,
                prof_dict=prof.to_dict(),
            )
        )

        with profile_block(f"birch_pca_k{k}") as prof:
            birch = Birch(n_clusters=k, threshold=1.6, branching_factor=50)
            birch.fit(x_pca[fit_idx])
            lbl_b = birch.predict(x_pca)
        records.append(
            _evaluate_candidate(
                name=f"Birch+Ward {pca_key} (K={k})",
                feature_set="Perilaku (38 fitur, 5 sumber)",
                representation=pca_key,
                algorithm="Birch+Ward",
                k=k,
                settings=f"thr=1.6, bf=50, fit={MODEL_SAMPLE_SIZE:,} -> predict penuh",
                x_for_internal=x_pca,
                labels=lbl_b,
                fut_outcomes=fut_outcomes,
                eval_idx=eval_idx,
                prof_dict=prof.to_dict(),
            )
        )

    # 4. Uji titik jenuh K=20 untuk menunjukkan keterbatasan metrik temporal R2 tanpa batas K.
    with profile_block("km_scaled_k20") as prof:
        lbl_20 = KMeans(n_clusters=20, n_init=10, random_state=seed).fit_predict(x_scaled)
    k20_entry = _evaluate_candidate(
        name="KMeans Scaled (38D) (K=20, uji batas)",
        feature_set="Perilaku (38 fitur, 5 sumber)",
        representation="Scaled (38D)",
        algorithm="KMeans",
        k=20,
        settings="Uji over-fragmentasi (K=20)",
        x_for_internal=x_scaled,
        labels=lbl_20,
        fut_outcomes=fut_outcomes,
        eval_idx=eval_idx,
        prof_dict=prof.to_dict(),
    )
    records.append(k20_entry)

    # 5. Uji stabilitas kandidat terpilih (Scaled 38D + KMeans K=12): 5 percobaan (3 seed + 2 subsampel 80%).
    assert selected_labels_540 is not None
    stability_runs: list[np.ndarray] = [selected_labels_540]
    run_labels = ["seed=42 (penuh)"]
    for s in (101, 202):
        stability_runs.append(
            KMeans(n_clusters=SELECTED_K, n_init=10, random_state=s).fit_predict(x_scaled)
        )
        run_labels.append(f"seed={s} (penuh)")
    for s in (303, 404):
        sub = np.random.default_rng(s).choice(
            len(x_scaled), size=int(0.8 * len(x_scaled)), replace=False
        )
        km_sub = KMeans(n_clusters=SELECTED_K, n_init=10, random_state=s).fit(x_scaled[sub])
        stability_runs.append(km_sub.predict(x_scaled))
        run_labels.append(f"seed={s} (subsampel 80%)")

    stability = compute_pairwise_stability(stability_runs)
    # Hitung kesesuaian label per pelanggan setelah Hungarian matching terhadap run acuan.
    aligned_match_rates: list[float] = []
    ref = stability_runs[0]
    for other in stability_runs[1:]:
        cm = confusion_matrix(ref, other, labels=list(range(SELECTED_K)))
        r_ind, c_ind = linear_sum_assignment(-cm)
        aligned_match_rates.append(float(cm[r_ind, c_ind].sum() / len(ref)))
    stability["hungarian_match_mean"] = float(np.mean(aligned_match_rates))
    stability["hungarian_match_min"] = float(np.min(aligned_match_rates))
    stability["run_descriptions"] = run_labels
    stability["noise_excluded_count"] = 0

    LOGGER.info(
        "Stabilitas 5-run (Scaled 38D K=%d): ARI=%.4f (min=%.4f), NMI=%.4f, Hungarian=%.2f%%",
        SELECTED_K,
        stability["ari_mean"],
        stability["ari_min"],
        stability["nmi_mean"],
        stability["hungarian_match_mean"] * 100.0,
    )

    # Ringkas tabel perbandingan untuk laporan.
    table_df = pd.DataFrame(
        [
            {
                "experiment": r["experiment"],
                "feature_set": r["feature_set"],
                "representation": r["representation"],
                "algorithm": r["algorithm"],
                "k": r["k"],
                "settings": r["settings"],
                "temporal_r2_mean": round(r["temporal_r2_mean"], 4),
                "temporal_r2_orders": round(r["temporal_r2_orders"], 4),
                "temporal_r2_spend": round(r["temporal_r2_spend"], 4),
                "temporal_r2_active_days": round(r["temporal_r2_active_days"], 4),
                "silhouette": round(r["silhouette"], 4),
                "davies_bouldin": round(r["davies_bouldin"], 3),
                "train_time_sec": r["train_time_sec"],
                "peak_rss_mb": r["peak_rss_mb"],
                "hardware": r["hardware"],
            }
            for r in records
        ]
    )
    save_report_table(table_df, "segmentasi_model_comparison")

    best_by_silhouette = max(records, key=lambda r: r["silhouette"])
    best_operational_r2 = next(
        r for r in records if r["experiment"] == f"KMeans Scaled (38D) (K={SELECTED_K})"
    )
    rfm_k4 = next(r for r in records if r["experiment"] == "RFM MiniBatchKMeans (K=4)")

    metric_limitation = {
        "primary_metric": "Out-of-sample Temporal R2 (split-half rata-rata log1p pesanan, belanja, hari aktif hari 541-630)",
        "selected_model": best_operational_r2["experiment"],
        "selected_temporal_r2": best_operational_r2["temporal_r2_mean"],
        "selected_silhouette": best_operational_r2["silhouette"],
        "best_by_silhouette_model": best_by_silhouette["experiment"],
        "best_by_silhouette_value": best_by_silhouette["silhouette"],
        "best_by_silhouette_temporal_r2": best_by_silhouette["temporal_r2_mean"],
        "rfm_k4_silhouette": rfm_k4["silhouette"],
        "rfm_k4_temporal_r2": rfm_k4["temporal_r2_mean"],
        "k20_temporal_r2": k20_entry["temporal_r2_mean"],
        "k20_min_cluster_share": k20_entry["min_cluster_share"],
    }

    summary = {
        "n_customers_day540": int(len(df_540)),
        "internal_eval_sample_size": int(len(eval_idx)),
        "internal_eval_sampling": "Stratified by (has_order, has_browse), same rows for all candidates",
        "selected_model": best_operational_r2["experiment"],
        "selected_k": SELECTED_K,
        "representation_metadata": rep_meta,
        "experiments": records,
        "stability_5runs": stability,
        "metric_limitation": metric_limitation,
    }
    write_json(summary, RESULTS_DIR / "segmentasi_experiments.json")
    return summary, selected_labels_540
