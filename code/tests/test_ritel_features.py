"""Pengujian unit khusus anti-leakage dan baseline untuk Tugas 2 (Ritel)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ritel.baseline import predict_trailing_4w_baseline
from src.ritel.features import ALL_FEATURES, build_category_maps, build_direct_datasets


def _make_synthetic_ritel(n_train_weeks: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Buat panel sintetis kecil (2 cabang x 3 produk) untuk menguji fitur & kebocoran."""
    rng = np.random.default_rng(7)
    all_weeks = pd.date_range("2023-01-02", periods=n_train_weeks + 4, freq="7D")
    rows: list[dict[str, object]] = []
    idx = 0
    for wk in all_weeks:
        for c in ("C01", "C02"):
            for p_i, (p, kat) in enumerate((("P01", "Kamar"), ("P02", "Hadiah"), ("P03", "Dapur"))):
                idx += 1
                rows.append(
                    {
                        "id": f"R{idx:06d}",
                        "awal_pekan": wk,
                        "cabang": c,
                        "produk": p,
                        "kategori": kat,
                        "harga_normal_rp": 20_000 + p_i * 5_000,
                        "diskon_persen": int(rng.choice([0, 0, 10, 20])),
                        "pajangan_utama": int(rng.choice([0, 0, 1])),
                        "acara_cabang": int(rng.choice([0, 0, 1])),
                        "unit": int(rng.integers(5, 60)),
                    }
                )
    full = pd.DataFrame(rows)
    cutoff = all_weeks[n_train_weeks - 1]
    train = full.loc[full["awal_pekan"] <= cutoff].reset_index(drop=True)
    val = full.loc[full["awal_pekan"] > cutoff].reset_index(drop=True)
    return train, val


def test_forbidden_columns_excluded_from_feature_list() -> None:
    forbidden = {"id", "stok_awal", "isi_karton", "unit", "target_unit"}
    assert forbidden.isdisjoint(set(ALL_FEATURES))


def test_baseline_repeats_exact_4w_average_across_all_4_weeks() -> None:
    train, val = _make_synthetic_ritel(n_train_weeks=20)
    cutoff = train["awal_pekan"].max()
    preds = predict_trailing_4w_baseline(train, val, cutoff_date=cutoff)

    assert len(preds) == len(val)
    # Cek satu pasangan: nilai prediksi harus sama di keempat pekan validasi.
    mask = (val["cabang"] == "C01") & (val["produk"] == "P01")
    vals = preds[mask.to_numpy()]
    assert np.allclose(vals, vals[0])

    expected = (
        train.loc[(train["cabang"] == "C01") & (train["produk"] == "P01")]
        .sort_values("awal_pekan")
        .tail(4)["unit"]
        .mean()
    )
    assert vals[0] == pytest.approx(expected)


def test_validation_week1_sales_cannot_leak_into_weeks_2_to_4_features() -> None:
    train, val = _make_synthetic_ritel(n_train_weeks=60)
    cutoff = train["awal_pekan"].max()
    cat_maps = build_category_maps(train)

    _, fc_original = build_direct_datasets(train, val, cutoff_date=cutoff, cat_maps=cat_maps)

    # Ubah ekstrem penjualan aktual pada pekan 1 validasi (bahkan beri 999.999 unit).
    val_perturbed = val.copy()
    first_val_week = val_perturbed["awal_pekan"].min()
    val_perturbed.loc[val_perturbed["awal_pekan"] == first_val_week, "unit"] = 999_999

    _, fc_perturbed = build_direct_datasets(
        train, val_perturbed, cutoff_date=cutoff, cat_maps=cat_maps
    )

    # Seluruh fitur pada pekan 1..4 validasi harus 100% identik (nol kebocoran).
    pd.testing.assert_frame_equal(
        fc_original[ALL_FEATURES].reset_index(drop=True),
        fc_perturbed[ALL_FEATURES].reset_index(drop=True),
        check_exact=False,
        rtol=0.0,
        atol=0.0,
    )


def test_direct_training_panel_respects_origin_strictly_before_target() -> None:
    train, val = _make_synthetic_ritel(n_train_weeks=60)
    cutoff = train["awal_pekan"].max()
    cat_maps = build_category_maps(train)
    train_panel, fc_panel = build_direct_datasets(train, val, cutoff_date=cutoff, cat_maps=cat_maps)

    assert (
        pd.to_datetime(train_panel["origin_week"]) < pd.to_datetime(train_panel["awal_pekan"])
    ).all()
    assert set(train_panel["horizon"].unique()) == {1, 2, 3, 4}
    assert set(fc_panel["horizon"].unique()) == {1, 2, 3, 4}
    # Di panel peramalan, semua 4 pekan memakai satu origin_week tunggal.
    assert fc_panel["origin_week"].nunique() == 1
