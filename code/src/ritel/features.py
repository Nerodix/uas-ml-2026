"""Rekayasa fitur *direct multi-step* bebas kebocoran waktu untuk Tugas 2 (Ritel).

Karena data ritel membentuk panel reguler lengkap ``(n_pekan x n_seri)`` dengan
``n_seri = n_cabang * n_produk``, seluruh fitur lag, *rolling window*, rata-rata
non-promo, agregat hierarki, dan indeks musiman tahunan dihitung secara vektorisasi
pada matriks 2D padat ``(W, S)`` tanpa *join* berat maupun *disk spill*.

Kontrak anti-leakage:
- Untuk setiap baris target pada pekan ``t`` dan horizon ``h`` (1..4), seluruh
  statistik historis diambil tepat pada baris indeks ``origin_idx = t - h`` yang
  hanya merangkum pengamatan dengan ``awal_pekan <= origin``.
- Atribut terjadwal yang memang sudah diketahui sebelum titik potong (``harga_normal_rp``,
  ``diskon_persen``, ``pajangan_utama``, ``acara_cabang``, serta porsi promo cabang
  dan kategori pada pekan ``t``) diambil dari pekan target ``t``.
- Kolom ``id`` dan tabel ``stok.csv`` tidak pernah dimasukkan ke fitur.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.guards import assert_max_not_after_cutoff

FEATURE_GROUPS: dict[str, list[str]] = {
    "entity_meta": [
        "cabang_code",
        "produk_code",
        "kategori_code",
        "horizon",
        "harga_normal_rp",
        "log_harga_normal",
    ],
    "promo_schedule": [
        "diskon_persen",
        "has_diskon",
        "pajangan_utama",
        "acara_cabang",
        "harga_efektif_rp",
        "promo_combo_code",
        "promo_intensity",
        "price_ratio_vs_hist",
        "branch_promo_share_t",
        "cat_promo_share_t",
    ],
    "series_history": [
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
        "roll_zero_rate_12w",
        "nonpromo_mean_12w",
        "nonpromo_mean_all",
        "recent_promo_share_4w",
        "recent_mean_disc_4w",
        "recent_disp_share_4w",
        "recent_event_share_4w",
        "trend_4w_vs_12w",
        "trend_12w_vs_26w",
        "prod_promo_lift_hist",
        "cat_promo_lift_hist",
        "cat_disp_lift_hist",
        "cat_event_lift_hist",
    ],
    "hierarchy_history": [
        "prod_roll_mean_4w",
        "prod_roll_mean_12w",
        "branch_roll_mean_4w",
        "branch_roll_mean_12w",
        "cat_roll_mean_4w",
        "cat_roll_mean_12w",
        "series_share_in_prod",
        "series_share_in_branch",
    ],
    "seasonality": [
        "iso_week",
        "month",
        "week_sin",
        "week_cos",
        "week_sin2",
        "week_cos2",
        "week_index_num",
        "lag_52w_unit",
        "lag_52w_has_promo",
        "cat_isoweek_seasonal_idx",
        "branch_isoweek_seasonal_idx",
        "global_isoweek_seasonal_idx",
    ],
}

ALL_FEATURES: list[str] = [col for cols in FEATURE_GROUPS.values() for col in cols]
CATEGORICAL_FEATURES: list[str] = [
    "cabang_code",
    "produk_code",
    "kategori_code",
    "promo_combo_code",
]


def build_category_maps(reference_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Susun pemetaan deterministik kode integer untuk ``cabang``, ``produk``, dan ``kategori``.

    Args:
        reference_df: DataFrame referensi (misalnya ``train.csv``).

    Returns:
        Kamus pemetaan ``{nama_kolom: {label_str: kode_int}}``.
    """
    maps: dict[str, dict[str, int]] = {}
    for col in ("cabang", "produk", "kategori"):
        uniques = sorted(reference_df[col].astype(str).unique().tolist())
        maps[col] = {val: idx for idx, val in enumerate(uniques)}
    return maps


def _rolling_sum_and_count(mat: np.ndarray, window: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Hitung jumlah dan panjang jendela trailing ``[max(0, t-w+1) .. t]`` sepanjang sumbu 0."""
    w_len, n_cols = mat.shape
    cs = np.zeros((w_len + 1, n_cols), dtype=np.float64)
    np.cumsum(mat, axis=0, dtype=np.float64, out=cs[1:])
    idx = np.arange(1, w_len + 1)
    if window is None:
        return cs[1:], idx[:, None].astype(np.float64)
    starts = np.maximum(idx - window, 0)
    sums = cs[idx] - cs[starts]
    counts = (idx - starts)[:, None].astype(np.float64)
    return sums, counts


def _rolling_mean(mat: np.ndarray, window: int | None) -> np.ndarray:
    """Rata-rata trailing inklusif sampai baris ``t`` sepanjang sumbu 0."""
    sums, counts = _rolling_sum_and_count(mat, window)
    return (sums / counts).astype(np.float32)


def _rolling_std(mat: np.ndarray, window: int) -> np.ndarray:
    """Simpangan baku populasi trailing inklusif sampai baris ``t`` sepanjang sumbu 0."""
    mean_1 = _rolling_mean(mat, window).astype(np.float64)
    sums_sq, counts = _rolling_sum_and_count(mat.astype(np.float64) ** 2, window)
    var = np.maximum(sums_sq / counts - mean_1 * mean_1, 0.0)
    return np.sqrt(var).astype(np.float32)


def _rolling_max(mat: np.ndarray, window: int) -> np.ndarray:
    """Nilai maksimum trailing sepanjang ``window`` pekan sampai baris ``t``."""
    out = mat.astype(np.float32, copy=True)
    for shift in range(1, window):
        out[shift:] = np.maximum(out[shift:], mat[:-shift])
    return out


def _masked_rolling_mean(
    mat: np.ndarray,
    mask: np.ndarray,
    window: int | None,
) -> np.ndarray:
    """Rata-rata trailing hanya pada entri di mana ``mask == 1`` (NaN jika hitungan nol)."""
    masked_val = mat.astype(np.float64) * mask.astype(np.float64)
    val_sum, _ = _rolling_sum_and_count(masked_val, window)
    cnt_sum, _ = _rolling_sum_and_count(mask.astype(np.float64), window)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(cnt_sum > 0.0, val_sum / cnt_sum, np.nan)
    return res.astype(np.float32)


def _ewm_mean(mat: np.ndarray, span: int = 8) -> np.ndarray:
    """*Exponentially weighted moving average* kausal sepanjang sumbu 0."""
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(mat, dtype=np.float32)
    out[0] = mat[0]
    for t in range(1, mat.shape[0]):
        out[t] = alpha * mat[t] + (1.0 - alpha) * out[t - 1]
    return out


def _lag_matrix(mat: np.ndarray, lag: int) -> np.ndarray:
    """Geser matriks ``lag`` pekan ke masa lalu dengan isian NaN di awal periode."""
    out = np.full_like(mat, np.nan, dtype=np.float32)
    if lag < mat.shape[0]:
        out[lag:] = mat[:-lag]
    return out


def _compute_expanding_lift(
    pos_sum: np.ndarray,
    pos_cnt: np.ndarray,
    neg_sum: np.ndarray,
    neg_cnt: np.ndarray,
    prior_lift: float,
    smooth_cnt: float = 10.0,
) -> np.ndarray:
    """Hitung rasio *lift* kumulatif kausal ``mean(flag=1) / mean(flag=0)`` sepanjang sumbu 0."""
    c_pos_s = np.cumsum(pos_sum, axis=0, dtype=np.float64)
    c_pos_n = np.cumsum(pos_cnt, axis=0, dtype=np.float64)
    c_neg_s = np.cumsum(neg_sum, axis=0, dtype=np.float64)
    c_neg_n = np.cumsum(neg_cnt, axis=0, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_neg_mean = np.where(c_neg_n > 0.0, c_neg_s / c_neg_n, 1.0)
        pos_mean = (c_pos_s + smooth_cnt * prior_lift * raw_neg_mean) / (c_pos_n + smooth_cnt)
        neg_mean = (c_neg_s + smooth_cnt * raw_neg_mean) / (c_neg_n + smooth_cnt)
        lift = np.where(neg_mean > 0.0, pos_mean / neg_mean, prior_lift)
    return lift.astype(np.float32)


def _compute_causal_seasonal_lookup(
    weekly_group_mean: np.ndarray,
    hist_iso_weeks: np.ndarray,
    origin_indices: np.ndarray,
    target_iso_weeks: np.ndarray,
) -> dict[tuple[int, int], np.ndarray]:
    """Hitung indeks musiman kausal ``mean(iso_week, <=origin) / mean(all, <=origin)``."""
    lookup: dict[tuple[int, int], np.ndarray] = {}
    unique_pairs = sorted(
        {(int(o), int(w)) for o, w in zip(origin_indices, target_iso_weeks, strict=True)}
    )
    for o_idx, t_iso in unique_pairs:
        hist_slice = weekly_group_mean[: o_idx + 1]
        overall = np.mean(hist_slice, axis=0)
        iso_mask = hist_iso_weeks[: o_idx + 1] == t_iso
        if np.any(iso_mask):
            wk_mean = np.mean(hist_slice[iso_mask], axis=0)
            ratio = np.where(overall > 0.0, wk_mean / overall, 1.0)
        else:
            ratio = np.ones(weekly_group_mean.shape[1], dtype=np.float64)
        lookup[(o_idx, t_iso)] = ratio.astype(np.float32)
    return lookup


def _prepare_history_grids(
    hist: pd.DataFrame,
    cat_maps: dict[str, dict[str, int]],
) -> dict[str, object]:
    """Ubah tabel riwayat lengkap menjadi matriks 2D padat ``(W, S)`` dan statistik kausal."""
    n_branches = len(cat_maps["cabang"])
    n_products = len(cat_maps["produk"])
    n_cats = len(cat_maps["kategori"])
    n_series = n_branches * n_products

    unique_weeks = np.sort(hist["awal_pekan"].unique())
    n_weeks = len(unique_weeks)
    week_to_idx = {pd.Timestamp(w): i for i, w in enumerate(unique_weeks)}

    if len(hist) != n_weeks * n_series:
        raise ValueError(
            f"Panel riwayat tidak lengkap: ditemukan {len(hist):,} baris, "
            f"diharapkan {n_weeks} pekan x {n_series} seri = {n_weeks * n_series:,}."
        )

    w_idx = hist["awal_pekan"].map(week_to_idx).to_numpy(dtype=np.int32)
    b_code = hist["cabang"].astype(str).map(cat_maps["cabang"]).to_numpy(dtype=np.int32)
    p_code = hist["produk"].astype(str).map(cat_maps["produk"]).to_numpy(dtype=np.int32)
    c_code = hist["kategori"].astype(str).map(cat_maps["kategori"]).to_numpy(dtype=np.int32)
    s_idx = b_code * n_products + p_code

    unit_mat = np.empty((n_weeks, n_series), dtype=np.float32)
    price_mat = np.empty((n_weeks, n_series), dtype=np.float32)
    disc_mat = np.empty((n_weeks, n_series), dtype=np.float32)
    disp_mat = np.empty((n_weeks, n_series), dtype=np.float32)
    ev_mat = np.empty((n_weeks, n_series), dtype=np.float32)

    unit_mat[w_idx, s_idx] = hist["unit"].to_numpy(dtype=np.float32)
    price_mat[w_idx, s_idx] = hist["harga_normal_rp"].to_numpy(dtype=np.float32)
    disc_mat[w_idx, s_idx] = hist["diskon_persen"].to_numpy(dtype=np.float32)
    disp_mat[w_idx, s_idx] = hist["pajangan_utama"].to_numpy(dtype=np.float32)
    ev_mat[w_idx, s_idx] = hist["acara_cabang"].to_numpy(dtype=np.float32)

    # Pemetaan deterministik produk -> kategori (tiap produk terikat 1 kategori).
    prod_to_cat = np.zeros(n_products, dtype=np.int16)
    prod_to_cat[p_code] = c_code

    has_disc = (disc_mat > 0.0).astype(np.float32)
    any_promo = ((disc_mat > 0.0) | (disp_mat > 0.0) | (ev_mat > 0.0)).astype(np.float32)
    nonpromo_mask = 1.0 - any_promo

    roll_mean_4w = _rolling_mean(unit_mat, 4)
    roll_mean_12w = _rolling_mean(unit_mat, 12)
    roll_mean_26w = _rolling_mean(unit_mat, 26)

    nonpromo_12w = _masked_rolling_mean(unit_mat, nonpromo_mask, 12)
    nonpromo_all = _masked_rolling_mean(unit_mat, nonpromo_mask, None)
    nonpromo_all_filled = np.where(np.isnan(nonpromo_all), roll_mean_12w, nonpromo_all)
    nonpromo_12w_filled = np.where(np.isnan(nonpromo_12w), nonpromo_all_filled, nonpromo_12w)

    # Agregat hierarki 3D (W, B, P) -> cepat untuk produk, cabang, dan kategori.
    unit_3d = unit_mat.reshape(n_weeks, n_branches, n_products)
    disc_3d = has_disc.reshape(n_weeks, n_branches, n_products)
    disp_3d = disp_mat.reshape(n_weeks, n_branches, n_products)
    ev_3d = ev_mat.reshape(n_weeks, n_branches, n_products)

    prod_weekly = unit_3d.mean(axis=1)  # (W, P)
    branch_weekly = unit_3d.mean(axis=2)  # (W, B)
    global_weekly = unit_mat.mean(axis=1, keepdims=True)  # (W, 1)

    cat_weekly = np.zeros((n_weeks, n_cats), dtype=np.float64)
    cat_d_s = np.zeros((n_weeks, n_cats), dtype=np.float64)
    cat_d_n = np.zeros((n_weeks, n_cats), dtype=np.float64)
    cat_nd_s = np.zeros((n_weeks, n_cats), dtype=np.float64)
    cat_nd_n = np.zeros((n_weeks, n_cats), dtype=np.float64)
    cat_p_s = np.zeros((n_weeks, n_cats), dtype=np.float64)
    cat_p_n = np.zeros((n_weeks, n_cats), dtype=np.float64)
    cat_np_s = np.zeros((n_weeks, n_cats), dtype=np.float64)
    cat_np_n = np.zeros((n_weeks, n_cats), dtype=np.float64)
    cat_e_s = np.zeros((n_weeks, n_cats), dtype=np.float64)
    cat_e_n = np.zeros((n_weeks, n_cats), dtype=np.float64)
    cat_ne_s = np.zeros((n_weeks, n_cats), dtype=np.float64)
    cat_ne_n = np.zeros((n_weeks, n_cats), dtype=np.float64)

    for cat_i in range(n_cats):
        p_mask = prod_to_cat == cat_i
        u_c = unit_3d[:, :, p_mask]
        d_c = disc_3d[:, :, p_mask]
        p_c = disp_3d[:, :, p_mask]
        e_c = ev_3d[:, :, p_mask]
        cat_weekly[:, cat_i] = u_c.mean(axis=(1, 2))
        cat_d_s[:, cat_i] = (u_c * d_c).sum(axis=(1, 2))
        cat_d_n[:, cat_i] = d_c.sum(axis=(1, 2))
        cat_nd_s[:, cat_i] = (u_c * (1.0 - d_c)).sum(axis=(1, 2))
        cat_nd_n[:, cat_i] = (1.0 - d_c).sum(axis=(1, 2))
        cat_p_s[:, cat_i] = (u_c * p_c).sum(axis=(1, 2))
        cat_p_n[:, cat_i] = p_c.sum(axis=(1, 2))
        cat_np_s[:, cat_i] = (u_c * (1.0 - p_c)).sum(axis=(1, 2))
        cat_np_n[:, cat_i] = (1.0 - p_c).sum(axis=(1, 2))
        cat_e_s[:, cat_i] = (u_c * e_c).sum(axis=(1, 2))
        cat_e_n[:, cat_i] = e_c.sum(axis=(1, 2))
        cat_ne_s[:, cat_i] = (u_c * (1.0 - e_c)).sum(axis=(1, 2))
        cat_ne_n[:, cat_i] = (1.0 - e_c).sum(axis=(1, 2))

    prod_promo_lift = _compute_expanding_lift(
        (unit_3d * disc_3d).sum(axis=1),
        disc_3d.sum(axis=1),
        (unit_3d * (1.0 - disc_3d)).sum(axis=1),
        (1.0 - disc_3d).sum(axis=1),
        prior_lift=1.50,
    )
    cat_promo_lift = _compute_expanding_lift(cat_d_s, cat_d_n, cat_nd_s, cat_nd_n, prior_lift=1.50)
    cat_disp_lift = _compute_expanding_lift(cat_p_s, cat_p_n, cat_np_s, cat_np_n, prior_lift=1.38)
    cat_event_lift = _compute_expanding_lift(cat_e_s, cat_e_n, cat_ne_s, cat_ne_n, prior_lift=1.28)

    hist_iso_weeks = pd.DatetimeIndex(unique_weeks).isocalendar().week.to_numpy(dtype=np.int32)

    return {
        "unique_weeks": unique_weeks,
        "week_to_idx": week_to_idx,
        "hist_iso_weeks": hist_iso_weeks,
        "n_branches": n_branches,
        "n_products": n_products,
        "n_cats": n_cats,
        "unit_mat": unit_mat,
        "any_promo": any_promo,
        "hist_mean_price": _rolling_mean(price_mat, None),
        "lag_0_origin": unit_mat,
        "lag_1_origin": _lag_matrix(unit_mat, 1),
        "lag_2_origin": _lag_matrix(unit_mat, 2),
        "lag_3_origin": _lag_matrix(unit_mat, 3),
        "lag_4_origin": _lag_matrix(unit_mat, 4),
        "lag_8_origin": _lag_matrix(unit_mat, 8),
        "lag_12_origin": _lag_matrix(unit_mat, 12),
        "roll_mean_4w": roll_mean_4w,
        "roll_std_4w": _rolling_std(unit_mat, 4),
        "roll_mean_8w": _rolling_mean(unit_mat, 8),
        "roll_mean_12w": roll_mean_12w,
        "roll_std_12w": _rolling_std(unit_mat, 12),
        "roll_max_12w": _rolling_max(unit_mat, 12),
        "roll_mean_26w": roll_mean_26w,
        "ewm_mean_8w": _ewm_mean(unit_mat, span=8),
        "roll_zero_rate_12w": _rolling_mean((unit_mat == 0.0).astype(np.float32), 12),
        "nonpromo_mean_12w": nonpromo_12w_filled.astype(np.float32),
        "nonpromo_mean_all": nonpromo_all_filled.astype(np.float32),
        "recent_promo_share_4w": _rolling_mean(any_promo, 4),
        "recent_mean_disc_4w": _rolling_mean(disc_mat, 4),
        "recent_disp_share_4w": _rolling_mean(disp_mat, 4),
        "recent_event_share_4w": _rolling_mean(ev_mat, 4),
        "prod_roll_mean_4w": _rolling_mean(prod_weekly, 4),
        "prod_roll_mean_12w": _rolling_mean(prod_weekly, 12),
        "branch_roll_mean_4w": _rolling_mean(branch_weekly, 4),
        "branch_roll_mean_12w": _rolling_mean(branch_weekly, 12),
        "cat_roll_mean_4w": _rolling_mean(cat_weekly, 4),
        "cat_roll_mean_12w": _rolling_mean(cat_weekly, 12),
        "prod_promo_lift_hist": prod_promo_lift,
        "cat_promo_lift_hist": cat_promo_lift,
        "cat_disp_lift_hist": cat_disp_lift,
        "cat_event_lift_hist": cat_event_lift,
        "cat_weekly": cat_weekly,
        "branch_weekly": branch_weekly,
        "global_weekly": global_weekly,
    }


def _extract_panel(
    grids: dict[str, object],
    targets: pd.DataFrame,
    origin_indices: np.ndarray,
    horizons: np.ndarray,
    cat_maps: dict[str, dict[str, int]],
) -> pd.DataFrame:
    """Bangun DataFrame fitur kausal untuk baris target memakai pengindeksan matriks ``[origin, seri]``."""
    n_products = int(grids["n_products"])  # type: ignore[arg-type]
    unique_weeks: np.ndarray = grids["unique_weeks"]  # type: ignore[assignment]
    week_to_idx: dict[pd.Timestamp, int] = grids["week_to_idx"]  # type: ignore[assignment]
    hist_iso_weeks: np.ndarray = grids["hist_iso_weeks"]  # type: ignore[assignment]

    b_code = targets["cabang"].astype(str).map(cat_maps["cabang"]).to_numpy(dtype=np.int16)
    p_code = targets["produk"].astype(str).map(cat_maps["produk"]).to_numpy(dtype=np.int16)
    c_code = targets["kategori"].astype(str).map(cat_maps["kategori"]).to_numpy(dtype=np.int8)
    s_idx = b_code.astype(np.int32) * n_products + p_code.astype(np.int32)

    o_idx = origin_indices.astype(np.int32)
    h_arr = horizons.astype(np.int8)

    target_dt = pd.to_datetime(targets["awal_pekan"])
    min_week_ts = pd.Timestamp(unique_weeks[0])
    iso_week = target_dt.dt.isocalendar().week.to_numpy(dtype=np.int16)
    month = target_dt.dt.month.to_numpy(dtype=np.int8)
    week_index_num = ((target_dt - min_week_ts).dt.days // 7).to_numpy(dtype=np.int16)

    harga = targets["harga_normal_rp"].to_numpy(dtype=np.float32)
    diskon = targets["diskon_persen"].to_numpy(dtype=np.float32)
    has_diskon = (diskon > 0.0).astype(np.int8)
    pajangan = targets["pajangan_utama"].to_numpy(dtype=np.int8)
    acara = targets["acara_cabang"].to_numpy(dtype=np.int8)

    # Porsi promo terjadwal di tingkat cabang dan kategori pada pekan target t.
    sched_tmp = pd.DataFrame(
        {
            "wk": target_dt.to_numpy(),
            "b": b_code,
            "c": c_code,
            "hd": has_diskon.astype(np.float32),
        }
    )
    branch_promo_share_t = (
        sched_tmp.groupby(["wk", "b"])["hd"].transform("mean").to_numpy(dtype=np.float32)
    )
    cat_promo_share_t = (
        sched_tmp.groupby(["wk", "c"])["hd"].transform("mean").to_numpy(dtype=np.float32)
    )

    hist_mean_price = grids["hist_mean_price"][o_idx, s_idx]  # type: ignore[index]
    roll_mean_4w = grids["roll_mean_4w"][o_idx, s_idx]  # type: ignore[index]
    roll_mean_12w = grids["roll_mean_12w"][o_idx, s_idx]  # type: ignore[index]
    roll_mean_26w = grids["roll_mean_26w"][o_idx, s_idx]  # type: ignore[index]
    prod_roll_12w = grids["prod_roll_mean_12w"][o_idx, p_code]  # type: ignore[index]
    branch_roll_12w = grids["branch_roll_mean_12w"][o_idx, b_code]  # type: ignore[index]

    # Lag 52 pekan sebelum target_week (selalu <= origin karena h <= 4).
    lag52_dates = target_dt - pd.Timedelta(weeks=52)
    lag52_idx = np.array(
        [week_to_idx.get(pd.Timestamp(d), -1) for d in lag52_dates], dtype=np.int32
    )
    valid_52 = (lag52_idx >= 0) & (lag52_idx <= o_idx)
    lag_52w_unit = np.full(len(targets), np.nan, dtype=np.float32)
    lag_52w_has_promo = np.full(len(targets), np.nan, dtype=np.float32)
    if np.any(valid_52):
        lag_52w_unit[valid_52] = grids["unit_mat"][lag52_idx[valid_52], s_idx[valid_52]]  # type: ignore[index]
        lag_52w_has_promo[valid_52] = grids["any_promo"][lag52_idx[valid_52], s_idx[valid_52]]  # type: ignore[index]

    # Indeks musiman kausal per kategori, cabang, dan global.
    cat_lookup = _compute_causal_seasonal_lookup(
        grids["cat_weekly"],  # type: ignore[arg-type]
        hist_iso_weeks,
        o_idx,
        iso_week,
    )
    br_lookup = _compute_causal_seasonal_lookup(
        grids["branch_weekly"],  # type: ignore[arg-type]
        hist_iso_weeks,
        o_idx,
        iso_week,
    )
    gl_lookup = _compute_causal_seasonal_lookup(
        grids["global_weekly"],  # type: ignore[arg-type]
        hist_iso_weeks,
        o_idx,
        iso_week,
    )

    cat_seas = np.empty(len(targets), dtype=np.float32)
    br_seas = np.empty(len(targets), dtype=np.float32)
    gl_seas = np.empty(len(targets), dtype=np.float32)
    for (ov, wv), cat_vec in cat_lookup.items():
        mask = (o_idx == ov) & (iso_week == wv)
        cat_seas[mask] = cat_vec[c_code[mask]]
        br_seas[mask] = br_lookup[(ov, wv)][b_code[mask]]
        gl_seas[mask] = gl_lookup[(ov, wv)][0]

    data: dict[str, np.ndarray] = {
        "awal_pekan": target_dt.to_numpy(),
        "origin_week": unique_weeks[o_idx],
        "cabang_code": b_code,
        "produk_code": p_code,
        "kategori_code": c_code,
        "horizon": h_arr,
        "harga_normal_rp": harga,
        "log_harga_normal": np.log1p(harga).astype(np.float32),
        "diskon_persen": diskon,
        "has_diskon": has_diskon,
        "pajangan_utama": pajangan,
        "acara_cabang": acara,
        "harga_efektif_rp": (harga * (1.0 - diskon / 100.0)).astype(np.float32),
        "promo_combo_code": (has_diskon * 4 + pajangan * 2 + acara).astype(np.int8),
        "promo_intensity": (diskon / 30.0 + pajangan + acara).astype(np.float32),
        "price_ratio_vs_hist": (harga / np.maximum(hist_mean_price, 1.0)).astype(np.float32),
        "branch_promo_share_t": branch_promo_share_t,
        "cat_promo_share_t": cat_promo_share_t,
        "lag_0_origin": grids["lag_0_origin"][o_idx, s_idx],  # type: ignore[index]
        "lag_1_origin": grids["lag_1_origin"][o_idx, s_idx],  # type: ignore[index]
        "lag_2_origin": grids["lag_2_origin"][o_idx, s_idx],  # type: ignore[index]
        "lag_3_origin": grids["lag_3_origin"][o_idx, s_idx],  # type: ignore[index]
        "lag_4_origin": grids["lag_4_origin"][o_idx, s_idx],  # type: ignore[index]
        "lag_8_origin": grids["lag_8_origin"][o_idx, s_idx],  # type: ignore[index]
        "lag_12_origin": grids["lag_12_origin"][o_idx, s_idx],  # type: ignore[index]
        "roll_mean_4w": roll_mean_4w,
        "roll_std_4w": grids["roll_std_4w"][o_idx, s_idx],  # type: ignore[index]
        "roll_mean_8w": grids["roll_mean_8w"][o_idx, s_idx],  # type: ignore[index]
        "roll_mean_12w": roll_mean_12w,
        "roll_std_12w": grids["roll_std_12w"][o_idx, s_idx],  # type: ignore[index]
        "roll_max_12w": grids["roll_max_12w"][o_idx, s_idx],  # type: ignore[index]
        "roll_mean_26w": roll_mean_26w,
        "ewm_mean_8w": grids["ewm_mean_8w"][o_idx, s_idx],  # type: ignore[index]
        "roll_zero_rate_12w": grids["roll_zero_rate_12w"][o_idx, s_idx],  # type: ignore[index]
        "nonpromo_mean_12w": grids["nonpromo_mean_12w"][o_idx, s_idx],  # type: ignore[index]
        "nonpromo_mean_all": grids["nonpromo_mean_all"][o_idx, s_idx],  # type: ignore[index]
        "recent_promo_share_4w": grids["recent_promo_share_4w"][o_idx, s_idx],  # type: ignore[index]
        "recent_mean_disc_4w": grids["recent_mean_disc_4w"][o_idx, s_idx],  # type: ignore[index]
        "recent_disp_share_4w": grids["recent_disp_share_4w"][o_idx, s_idx],  # type: ignore[index]
        "recent_event_share_4w": grids["recent_event_share_4w"][o_idx, s_idx],  # type: ignore[index]
        "trend_4w_vs_12w": ((roll_mean_4w + 1.0) / (roll_mean_12w + 1.0)).astype(np.float32),
        "trend_12w_vs_26w": ((roll_mean_12w + 1.0) / (roll_mean_26w + 1.0)).astype(np.float32),
        "prod_promo_lift_hist": grids["prod_promo_lift_hist"][o_idx, p_code],  # type: ignore[index]
        "cat_promo_lift_hist": grids["cat_promo_lift_hist"][o_idx, c_code],  # type: ignore[index]
        "cat_disp_lift_hist": grids["cat_disp_lift_hist"][o_idx, c_code],  # type: ignore[index]
        "cat_event_lift_hist": grids["cat_event_lift_hist"][o_idx, c_code],  # type: ignore[index]
        "prod_roll_mean_4w": grids["prod_roll_mean_4w"][o_idx, p_code],  # type: ignore[index]
        "prod_roll_mean_12w": prod_roll_12w,
        "branch_roll_mean_4w": grids["branch_roll_mean_4w"][o_idx, b_code],  # type: ignore[index]
        "branch_roll_mean_12w": branch_roll_12w,
        "cat_roll_mean_4w": grids["cat_roll_mean_4w"][o_idx, c_code],  # type: ignore[index]
        "cat_roll_mean_12w": grids["cat_roll_mean_12w"][o_idx, c_code],  # type: ignore[index]
        "series_share_in_prod": (roll_mean_12w / (prod_roll_12w + 1e-5)).astype(np.float32),
        "series_share_in_branch": (roll_mean_12w / (branch_roll_12w + 1e-5)).astype(np.float32),
        "iso_week": iso_week.astype(np.int8),
        "month": month,
        "week_sin": np.sin(2.0 * np.pi * iso_week / 52.0).astype(np.float32),
        "week_cos": np.cos(2.0 * np.pi * iso_week / 52.0).astype(np.float32),
        "week_sin2": np.sin(4.0 * np.pi * iso_week / 52.0).astype(np.float32),
        "week_cos2": np.cos(4.0 * np.pi * iso_week / 52.0).astype(np.float32),
        "week_index_num": week_index_num,
        "lag_52w_unit": lag_52w_unit,
        "lag_52w_has_promo": lag_52w_has_promo,
        "cat_isoweek_seasonal_idx": cat_seas,
        "branch_isoweek_seasonal_idx": br_seas,
        "global_isoweek_seasonal_idx": gl_seas,
    }
    if "unit" in targets.columns:
        data["target_unit"] = targets["unit"].to_numpy(dtype=np.float32)
    else:
        data["target_unit"] = np.full(len(targets), np.nan, dtype=np.float32)
    return pd.DataFrame(data)


def build_direct_datasets(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    cutoff_date: str | pd.Timestamp,
    cat_maps: dict[str, dict[str, int]],
    min_origin_week_idx: int = 11,
    origin_step: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bangun pasangan panel latih dan panel peramalan 4 pekan secara seragam tanpa kebocoran.

    Prosedur:
    1. Seluruh riwayat disaring ketat ``awal_pekan <= cutoff_date``.
    2. Panel latih mengambil blok 4 pekan non-tumpang-tindih (``origin_step = 4``)
       sehingga setiap pekan target latih muncul tepat satu kali dengan horizon
       seimbang ``h in {1, 2, 3, 4}``, serta seluruh fitur dihitung dari ``origin = t - h``.
    3. Panel peramalan (validasi atau uji) menggunakan satu titik potong yang sama
       (``origin = pekan terakhir <= cutoff_date``) untuk keempat pekan target sekaligus.

    Args:
        history_df: Data historis (``train`` untuk tahap validasi, atau ``train + validation``
            untuk tahap *refit* akhir).
        forecast_df: Data 4 pekan target (``validation`` atau ``test``).
        cutoff_date: Tanggal batas akhir inklusif riwayat (misalnya ``"2024-11-03"``).
        cat_maps: Pemetaan kode integer kategori hasil :func:`build_category_maps`.
        min_origin_week_idx: Indeks pekan asal paling awal (baku: 11 agar 12 pekan awal tersedia).
        origin_step: Jarak antar titik potong latih dalam satuan pekan (baku: 4).

    Returns:
        Tuple ``(train_panel_df, forecast_panel_df)`` yang keduanya memuat seluruh kolom
        pada :data:`ALL_FEATURES`, dan ``train_panel_df`` juga memuat ``target_unit``.

    Raises:
        ValueError: Jika terdeteksi kebocoran tanggal atau jumlah baris peramalan tidak utuh.
    """
    cutoff = pd.Timestamp(cutoff_date)
    hist = history_df.loc[history_df["awal_pekan"] <= cutoff]
    assert_max_not_after_cutoff(hist["awal_pekan"], cutoff, context="history_df direct features")

    grids = _prepare_history_grids(hist, cat_maps)
    unique_weeks: np.ndarray = grids["unique_weeks"]  # type: ignore[assignment]
    week_to_idx: dict[pd.Timestamp, int] = grids["week_to_idx"]  # type: ignore[assignment]
    last_origin_idx = len(unique_weeks) - 1
    last_origin_week = pd.Timestamp(unique_weeks[last_origin_idx])

    forecast_weeks = sorted(pd.to_datetime(forecast_df["awal_pekan"].unique()))
    if min(forecast_weeks) <= last_origin_week:
        raise ValueError(
            f"Pekan target paling awal ({min(forecast_weeks).date()}) harus sesudah "
            f"pekan riwayat terakhir ({last_origin_week.date()})."
        )

    # Susun pemetaan target_week_idx -> (origin_idx, horizon) untuk panel latih.
    max_train_origin_idx = len(unique_weeks) - 5
    origin_indices = list(range(max_train_origin_idx, min_origin_week_idx - 1, -origin_step))
    origin_indices.reverse()

    target_to_origin: dict[int, tuple[int, int]] = {}
    for o_idx in origin_indices:
        for h in (1, 2, 3, 4):
            target_to_origin[o_idx + h] = (o_idx, h)

    hist_w_idx = hist["awal_pekan"].map(week_to_idx).to_numpy(dtype=np.int32)
    train_mask = np.isin(hist_w_idx, list(target_to_origin.keys()))
    train_targets = hist.loc[train_mask].reset_index(drop=True)
    t_w_idx = hist_w_idx[train_mask]
    train_o_idx = np.array([target_to_origin[int(w)][0] for w in t_w_idx], dtype=np.int32)
    train_h = np.array([target_to_origin[int(w)][1] for w in t_w_idx], dtype=np.int8)

    fc_o_idx = np.full(len(forecast_df), last_origin_idx, dtype=np.int32)
    fc_h = ((pd.to_datetime(forecast_df["awal_pekan"]) - last_origin_week).dt.days // 7).to_numpy(
        dtype=np.int8
    )

    train_panel = _extract_panel(grids, train_targets, train_o_idx, train_h, cat_maps)
    fc_panel = _extract_panel(grids, forecast_df, fc_o_idx, fc_h, cat_maps)

    if len(fc_panel) != len(forecast_df):
        raise ValueError(
            f"Jumlah baris fitur peramalan ({len(fc_panel):,}) tidak cocok dengan target ({len(forecast_df):,})."
        )
    forbidden = {"id", "stok_awal", "isi_karton", "unit", "target_unit"}
    if forbidden.intersection(ALL_FEATURES):
        raise ValueError(
            f"Kolom terlarang ditemukan di ALL_FEATURES: {forbidden.intersection(ALL_FEATURES)}"
        )

    return train_panel, fc_panel
