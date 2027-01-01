"""Penskalaan fitur dan dua metode reduksi dimensi (PCA dan UMAP) untuk Tugas 3.

Membandingkan tiga representasi dari 38 fitur perilaku:
1. ``Scaled (38D)``: transformasi ``log1p`` pada fitur miring kanan, *winsorizing*
   persentil 0,5–99,5, ``StandardScaler``, dan penyesuaian bobot ringan pada atribut
   sekunder biner/ulasan agar izin notifikasi tidak memecah persona belanja.
2. ``PCA (90% variansi)``: proyeksi linear ortogonal yang mempertahankan >= 90%
   variansi global beserta ringkasan komponen utama.
3. ``UMAP (8D)``: proyeksi non-linear dilatih pada sampel stratifikasi terkontrol
   (30.000 pelanggan) lalu diproyeksikan ke seluruh populasi.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import umap
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import SEED
from src.core.profiling import profile_block
from src.segmentasi.features import BEHAVIORAL_FEATURES, LOG1P_FEATURES, RFM_FEATURES

# Bobot pengurang untuk atribut sekunder agar fitur biner notifikasi dan ulasan parsial
# tidak mendominasi jarak Euclidean terhadap pola belanja, voucher, kategori, dan browsing.
AUXILIARY_FEATURE_WEIGHTS: dict[str, float] = {
    "notifications_on": 0.25,
    "weekend_order_share": 0.50,
    "night_order_share": 0.50,
    "avg_stars_filled": 0.50,
    "low_star_rate": 0.50,
    "review_rate": 0.50,
}


@dataclass
class ScaledFeatureBundle:
    """Kumpulan matriks fitur perilaku terskala beserta parameter transformasinya."""

    x_scaled: np.ndarray
    feature_names: list[str]
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray


def preprocess_rfm(df: pd.DataFrame) -> np.ndarray:
    """Terapkan ``log1p`` dan ``StandardScaler`` pada 3 fitur RFM baseline."""
    x = np.log1p(np.maximum(df[RFM_FEATURES].to_numpy(dtype=np.float64), 0.0))
    return StandardScaler().fit_transform(x).astype(np.float64)


def preprocess_behavioral_features(df: pd.DataFrame) -> ScaledFeatureBundle:
    """Transformasikan 38 fitur perilaku menjadi matriks numerik terskala ``float64``.

    Args:
        df: DataFrame keluaran :func:`load_customer_features`.

    Returns:
        Objek :class:`ScaledFeatureBundle` berisi matriks ``(N, 38)`` siap clustering.
    """
    x = df[BEHAVIORAL_FEATURES].to_numpy(dtype=np.float64, copy=True)
    for idx, col in enumerate(BEHAVIORAL_FEATURES):
        if col in LOG1P_FEATURES:
            x[:, idx] = np.log1p(np.maximum(x[:, idx], 0.0))

    lo = np.percentile(x, 0.5, axis=0)
    hi = np.percentile(x, 99.5, axis=0)
    x_clipped = np.clip(x, lo, hi)
    x_scaled = StandardScaler().fit_transform(x_clipped)

    for idx, col in enumerate(BEHAVIORAL_FEATURES):
        if col in AUXILIARY_FEATURE_WEIGHTS:
            x_scaled[:, idx] *= AUXILIARY_FEATURE_WEIGHTS[col]

    return ScaledFeatureBundle(
        x_scaled=x_scaled.astype(np.float64),
        feature_names=list(BEHAVIORAL_FEATURES),
        lower_bounds=lo,
        upper_bounds=hi,
    )


def sample_stratified_indices(
    df: pd.DataFrame,
    sample_size: int,
    seed: int = SEED,
) -> np.ndarray:
    """Ambil indeks sampel terkontrol terstratifikasi menurut kohor ``(has_order, has_browse)``.

    Stratifikasi menjamin kelompok minoritas penting (seperti *window shoppers* dan
    akun tanpa aktivitas) tetap terwakili proporsional saat melatih UMAP, GMM, dan Birch.

    Args:
        df: DataFrame fitur pelanggan yang memuat kolom ``has_order`` dan ``has_browse``.
        sample_size: Total sampel target.
        seed: Benih acak deterministik.

    Returns:
        Array indeks baris terurut sepanjang ``min(sample_size, len(df))``.
    """
    n = len(df)
    if sample_size >= n:
        return np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(seed)
    strata = df["has_order"].to_numpy(dtype=np.int8) * 2 + df["has_browse"].to_numpy(dtype=np.int8)
    chosen: list[np.ndarray] = []
    for s_val in np.unique(strata):
        idx = np.flatnonzero(strata == s_val)
        k_s = max(1, int(round(sample_size * len(idx) / n)))
        k_s = min(k_s, len(idx))
        chosen.append(rng.choice(idx, size=k_s, replace=False))
    merged = np.sort(np.concatenate(chosen))
    if len(merged) > sample_size:
        merged = np.sort(rng.choice(merged, size=sample_size, replace=False))
    return merged.astype(np.int64)


def build_representations(
    df: pd.DataFrame,
    x_scaled: np.ndarray,
    umap_fit_size: int = 30_000,
    seed: int = SEED,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Bangun tiga representasi fitur (``Scaled``, ``PCA``, dan ``UMAP``) beserta ringkasannya.

    Args:
        df: DataFrame fitur pelanggan (untuk stratifikasi sampel UMAP).
        x_scaled: Matriks 38 fitur perilaku terskala.
        umap_fit_size: Ukuran sampel terkontrol untuk melatih UMAP (baku: 30.000).
        seed: Benih acak global.

    Returns:
        Tuple ``(representations_dict, metadata_dict)``.
    """
    with profile_block("seg_pca") as p_pca:
        pca = PCA(n_components=0.90, random_state=seed)
        x_pca = pca.fit_transform(x_scaled).astype(np.float64)

    # Identifikasi 4 fitur terkuat pada masing-masing 4 komponen utama pertama.
    pc_loadings: dict[str, list[dict[str, float | str]]] = {}
    for pc_i in range(min(4, pca.n_components_)):
        weights = pca.components_[pc_i]
        top_idx = np.argsort(np.abs(weights))[::-1][:4]
        pc_loadings[f"PC{pc_i + 1}"] = [
            {"feature": BEHAVIORAL_FEATURES[int(j)], "loading": round(float(weights[j]), 4)}
            for j in top_idx
        ]

    # UMAP 8D pada sampel stratifikasi terkontrol 30.000 pelanggan lalu transform seluruh data.
    umap_idx = sample_stratified_indices(df, sample_size=umap_fit_size, seed=seed)
    with profile_block("seg_umap") as p_umap:
        reducer = umap.UMAP(
            n_components=8,
            n_neighbors=25,
            min_dist=0.05,
            random_state=seed,
            n_jobs=1,
            compatibility_layout=True,
        )
        reducer.fit(x_pca[umap_idx])
        x_umap = reducer.transform(x_pca).astype(np.float64)

    reps = {
        "Scaled (38D)": x_scaled,
        f"PCA ({x_pca.shape[1]}D)": x_pca,
        "UMAP (8D)": x_umap,
    }
    meta = {
        "scaled_dim": int(x_scaled.shape[1]),
        "auxiliary_weights": AUXILIARY_FEATURE_WEIGHTS,
        "pca": {
            "n_components": int(pca.n_components_),
            "variance_retained": float(np.sum(pca.explained_variance_ratio_)),
            "variance_lost": float(1.0 - np.sum(pca.explained_variance_ratio_)),
            "top_4_ratios": [round(float(v), 4) for v in pca.explained_variance_ratio_[:4]],
            "pc_loadings": pc_loadings,
            "profile": p_pca.to_dict(),
        },
        "umap": {
            "n_components": 8,
            "fit_sample_size": int(len(umap_idx)),
            "sampling_method": "Stratified by (has_order, has_browse)",
            "profile": p_umap.to_dict(),
        },
    }
    return reps, meta
