"""Pemuat data hemat memori (*streaming* PyArrow) dan fitur rasio kausal untuk Tugas 1 (Fraud).

Kontrak memori & anti-leakage:
- Tidak pernah memuat matriks penuh ``5 juta x 512`` sekaligus. Pembacaan selalu memilih
  kolom yang dibutuhkan saja secara bertahap per berkas Parquet dan menyimpan array
  ``float32`` ringkas.
- Kolom identitas/waktu (``event_id``, ``day``, ``second``, ``account_id``, ``merchant_id``,
  ``device_id``) dilarang masuk matriks fitur.
- Sentinel ``-1`` pada ``signal_01..signal_16`` dikonversi menjadi ``np.nan`` sambil
  mencatat jumlah sinyal hilang per transaksi (``n_missing_signals``).
- Seluruh 14 fitur rasio/interaksi turunan dihitung hanya dari nilai transaksi saat ini dan
  ringkasan riwayat pra-transaksi yang sudah tersedia pada detik kejadian.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import FRAUD_SPEC, resolve_data_dir

META_COLUMNS: tuple[str, ...] = (
    "event_id",
    "day",
    "second",
    "account_id",
    "merchant_id",
    "device_id",
)
TARGET_COLUMN: str = "is_fraud"
SIGNAL_COLUMNS: tuple[str, ...] = tuple(f"signal_{i:02d}" for i in range(1, 17))

# Fitur kategorikal nominal di antara 80 fitur non-riwayat (untuk GBDT native categorical).
CATEGORICAL_FRAUD_FEATURES: tuple[str, ...] = (
    "channel",
    "transaction_type",
    "funding_source",
    "currency",
    "checkout_mode",
    "auth_method",
    "region",
    "origin_app",
    "home_region",
    "language",
    "preferred_channel",
    "account_group",
    "membership",
    "merchant_category",
    "merchant_region",
    "merchant_segment",
    "merchant_group",
    "provider",
    "os",
    "browser",
    "brand",
    "network_type",
    "network_zone",
    "entry_point",
)

# 14 fitur turunan 100% kausal yang hanya memakai informasi saat detik transaksi.
CAUSAL_ENGINEERED_FEATURES: tuple[str, ...] = (
    "n_missing_signals",
    "log_amount_rp",
    "amount_to_ref_ratio",
    "amount_to_limit_ratio",
    "amount_to_basket_ratio",
    "channel_mismatch",
    "region_mismatch",
    "amount_x_guest_device",
    "acct_vel_1d_vs_30d",
    "acct_val_1d_vs_30d",
    "dev_vel_1d_vs_30d",
    "shop_vel_1d_vs_30d",
    "acct_1d_new_dev_share",
    "acct_7d_night_share",
)

# Kolom mentah minimal yang diperlukan bila fitur turunan kausal diminta.
_CAUSAL_SOURCE_MAP: dict[str, tuple[str, ...]] = {
    "n_missing_signals": SIGNAL_COLUMNS,
    "log_amount_rp": ("amount_rp",),
    "amount_to_ref_ratio": ("amount_rp", "reference_amount_rp"),
    "amount_to_limit_ratio": ("amount_rp", "limit_rp"),
    "amount_to_basket_ratio": ("amount_rp", "basket_ref_rp"),
    "channel_mismatch": ("channel", "preferred_channel"),
    "region_mismatch": ("region", "home_region"),
    "amount_x_guest_device": ("amount_rp", "guest_device"),
    "acct_vel_1d_vs_30d": ("acct_1d_txn", "acct_30d_txn"),
    "acct_val_1d_vs_30d": ("acct_1d_value_k", "acct_30d_value_k"),
    "dev_vel_1d_vs_30d": ("dev_1d_txn", "dev_30d_txn"),
    "shop_vel_1d_vs_30d": ("shop_1d_txn", "shop_30d_txn"),
    "acct_1d_new_dev_share": ("acct_1d_new_device", "acct_1d_txn"),
    "acct_7d_night_share": ("acct_7d_night", "acct_7d_txn"),
}


def load_feature_catalog(data_dir: Path | None = None) -> dict[str, list[str]]:
    """Baca ``fitur.csv`` dan pisahkan 80 fitur non-riwayat dari 432 fitur riwayat.

    Args:
        data_dir: Direktori root dataset UAS (opsional).

    Returns:
        Kamus berisi kunci ``all_512``, ``non_history_80``, ``history_432``, dan
        ``all_526`` (512 fitur asli + 14 fitur rasio kausal).
    """
    root = (data_dir or resolve_data_dir()) / FRAUD_SPEC.folder_name
    kamus = pd.read_csv(root / "fitur.csv")
    all_512 = kamus["feature"].tolist()
    non_hist = kamus.loc[~kamus["group"].str.startswith("Riwayat"), "feature"].tolist()
    hist = kamus.loc[kamus["group"].str.startswith("Riwayat"), "feature"].tolist()
    if len(all_512) != FRAUD_SPEC.n_features or len(non_hist) != 80 or len(hist) != 432:
        raise ValueError(
            f"Jumlah fitur katalog tidak sesuai: total={len(all_512)}, "
            f"non_hist={len(non_hist)}, hist={len(hist)}."
        )
    return {
        "all_512": all_512,
        "non_history_80": non_hist,
        "history_432": hist,
        "all_526": all_512 + list(CAUSAL_ENGINEERED_FEATURES),
    }


def get_split_files(split: str, data_dir: Path | None = None) -> list[Path]:
    """Ambil daftar berkas Parquet terurut secara kronologis untuk ``train``, ``validation``, atau ``test``."""
    if split not in ("train", "validation", "test"):
        raise ValueError("split harus 'train', 'validation', atau 'test'.")
    root = (data_dir or resolve_data_dir()) / FRAUD_SPEC.folder_name
    files = sorted((root / split).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"Tidak ada berkas Parquet di {root / split}.")
    return files


def transform_fraud_batch(
    raw_df: pd.DataFrame,
    requested_features: list[str],
) -> np.ndarray:
    """Konversi satu potongan DataFrame mentah menjadi matriks ``float32`` dengan penanganan ``-1``.

    Prosedur:
    1. Hitung fitur rasio/interaksi kausal yang diminta (sebelum ``-1`` diubah menjadi ``NaN``
       untuk ``n_missing_signals``).
    2. Ubah sentinel ``-1`` pada kolom ``signal_01..signal_16`` menjadi ``np.nan``.
    3. Susun matriks ``float32`` mengikuti urutan ``requested_features``.

    Args:
        raw_df: DataFrame mentah berisi kolom sumber yang dibutuhkan.
        requested_features: Daftar nama fitur keluaran (tidak boleh berisi kolom meta/target).

    Returns:
        Array ``float32`` berbentuk ``(len(raw_df), len(requested_features))``.
    """
    forbidden = set(META_COLUMNS) | {TARGET_COLUMN}
    leaked = forbidden.intersection(requested_features)
    if leaked:
        raise ValueError(f"Kolom meta/target dilarang masuk fitur: {sorted(leaked)}")

    n = len(raw_df)
    out = np.empty((n, len(requested_features)), dtype=np.float32)

    # Hitung terlebih dahulu jumlah sinyal hilang jika diminta.
    n_miss_cache: np.ndarray | None = None
    if "n_missing_signals" in requested_features:
        miss = np.zeros(n, dtype=np.float32)
        for s_col in SIGNAL_COLUMNS:
            miss += (raw_df[s_col].to_numpy() == FRAUD_SPEC.missing_signal_sentinel).astype(
                np.float32
            )
        n_miss_cache = miss

    for j, col in enumerate(requested_features):
        if col in raw_df.columns:
            vals = raw_df[col].to_numpy(dtype=np.float32, copy=True)
            if col in SIGNAL_COLUMNS:
                vals[vals == float(FRAUD_SPEC.missing_signal_sentinel)] = np.nan
            out[:, j] = vals
        elif col == "n_missing_signals":
            assert n_miss_cache is not None
            out[:, j] = n_miss_cache
        elif col == "log_amount_rp":
            out[:, j] = np.log1p(np.maximum(raw_df["amount_rp"].to_numpy(dtype=np.float32), 0.0))
        elif col == "amount_to_ref_ratio":
            amt = raw_df["amount_rp"].to_numpy(dtype=np.float32)
            ref = np.maximum(raw_df["reference_amount_rp"].to_numpy(dtype=np.float32), 1.0)
            out[:, j] = np.clip(amt / ref, 0.0, 100.0)
        elif col == "amount_to_limit_ratio":
            amt = raw_df["amount_rp"].to_numpy(dtype=np.float32)
            lim = np.maximum(raw_df["limit_rp"].to_numpy(dtype=np.float32), 1.0)
            out[:, j] = np.clip(amt / lim, 0.0, 100.0)
        elif col == "amount_to_basket_ratio":
            amt = raw_df["amount_rp"].to_numpy(dtype=np.float32)
            bsk = np.maximum(raw_df["basket_ref_rp"].to_numpy(dtype=np.float32), 1.0)
            out[:, j] = np.clip(amt / bsk, 0.0, 100.0)
        elif col == "channel_mismatch":
            out[:, j] = (
                raw_df["channel"].to_numpy() != raw_df["preferred_channel"].to_numpy()
            ).astype(np.float32)
        elif col == "region_mismatch":
            out[:, j] = (raw_df["region"].to_numpy() != raw_df["home_region"].to_numpy()).astype(
                np.float32
            )
        elif col == "amount_x_guest_device":
            log_amt = np.log1p(np.maximum(raw_df["amount_rp"].to_numpy(dtype=np.float32), 0.0))
            out[:, j] = log_amt * raw_df["guest_device"].to_numpy(dtype=np.float32)
        elif col == "acct_vel_1d_vs_30d":
            v1 = raw_df["acct_1d_txn"].to_numpy(dtype=np.float32)
            v30 = raw_df["acct_30d_txn"].to_numpy(dtype=np.float32) / 30.0
            out[:, j] = v1 / (v30 + 0.1)
        elif col == "acct_val_1d_vs_30d":
            v1 = raw_df["acct_1d_value_k"].to_numpy(dtype=np.float32)
            v30 = raw_df["acct_30d_value_k"].to_numpy(dtype=np.float32) / 30.0
            out[:, j] = v1 / (v30 + 1.0)
        elif col == "dev_vel_1d_vs_30d":
            v1 = raw_df["dev_1d_txn"].to_numpy(dtype=np.float32)
            v30 = raw_df["dev_30d_txn"].to_numpy(dtype=np.float32) / 30.0
            out[:, j] = v1 / (v30 + 0.1)
        elif col == "shop_vel_1d_vs_30d":
            v1 = raw_df["shop_1d_txn"].to_numpy(dtype=np.float32)
            v30 = raw_df["shop_30d_txn"].to_numpy(dtype=np.float32) / 30.0
            out[:, j] = v1 / (v30 + 0.1)
        elif col == "acct_1d_new_dev_share":
            nd = raw_df["acct_1d_new_device"].to_numpy(dtype=np.float32)
            tx = raw_df["acct_1d_txn"].to_numpy(dtype=np.float32)
            out[:, j] = nd / (tx + 1.0)
        elif col == "acct_7d_night_share":
            ng = raw_df["acct_7d_night"].to_numpy(dtype=np.float32)
            tx = raw_df["acct_7d_txn"].to_numpy(dtype=np.float32)
            out[:, j] = ng / (tx + 1.0)
        else:
            raise KeyError(f"Fitur tidak dikenali: {col!r}")
    return out


def _required_raw_columns(requested_features: list[str]) -> list[str]:
    """Kumpulkan himpunan minimal kolom mentah Parquet untuk menghasilkan ``requested_features``."""
    raw_cols: list[str] = []
    seen: set[str] = set()

    def _add(c: str) -> None:
        if c not in seen:
            seen.add(c)
            raw_cols.append(c)

    for feat in requested_features:
        if feat in _CAUSAL_SOURCE_MAP:
            for src in _CAUSAL_SOURCE_MAP[feat]:
                _add(src)
        else:
            _add(feat)
    return raw_cols


def iter_fraud_feature_batches(
    split: str,
    requested_features: list[str],
    batch_size: int = 65_536,
    include_target: bool = True,
    data_dir: Path | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray | None]]:
    """Iterasikan matriks fitur ``float32`` dan label opsional secara *streaming* per batch.

    Cocok untuk model bertahap (``partial_fit``) dan pengumpulan statistik imputasi
    tanpa pernah menyimpan seluruh 4 juta baris di RAM.

    Args:
        split: Salah satu dari ``"train"``, ``"validation"``, atau ``"test"``.
        requested_features: Daftar fitur yang dibaca dan ditransformasi.
        batch_size: Ukuran potongan baris per iterasi (baku: 65.536).
        include_target: Jika ``True`` dan ``split != "test"``, kembalikan juga ``is_fraud``.
        data_dir: Direktori root dataset UAS (opsional).

    Yields:
        Tuple ``(X_batch_float32, y_batch_int8_or_None)``.
    """
    raw_cols = _required_raw_columns(requested_features)
    want_y = include_target and split != "test"
    read_cols = raw_cols + ([TARGET_COLUMN] if want_y else [])

    for path in get_split_files(split, data_dir):
        with pq.ParquetFile(path) as pf:
            for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
                df_b = batch.to_pandas()
                x_b = transform_fraud_batch(df_b, requested_features)
                y_b = df_b[TARGET_COLUMN].to_numpy(dtype=np.int8) if want_y else None
                yield x_b, y_b


def load_fraud_meta_and_target(
    split: str,
    data_dir: Path | None = None,
) -> pd.DataFrame:
    """Muat hanya kolom meta ringan (``event_id``, ``day``, ``amount_rp``, dan ``is_fraud``).

    Args:
        split: ``"train"``, ``"validation"``, atau ``"test"``.
        data_dir: Direktori root dataset UAS (opsional).

    Returns:
        DataFrame ringkas terurut persis mengikuti urutan berkas dan baris Parquet asli.
    """
    cols = ["event_id", "day", "second", "amount_rp", "account_id", "merchant_id", "device_id"]
    if split != "test":
        cols.append(TARGET_COLUMN)
    parts = [pq.read_table(p, columns=cols).to_pandas() for p in get_split_files(split, data_dir)]
    return pd.concat(parts, ignore_index=True)


def load_fraud_feature_matrix(
    splits: tuple[str, ...],
    requested_features: list[str],
    data_dir: Path | None = None,
    batch_size: int = 125_000,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Muat matriks fitur ``float32`` teralokasi awal (*pre-allocated*) agar puncak RAM terkendali.

    Alokasi array tunggal menghindari penggandaan memori akibat ``np.vstack``/``pd.concat``.
    Sebagai gambaran: 4 juta x 80 fitur = 1,28 GiB; 4 juta x 526 fitur = 8,42 GiB.

    Args:
        splits: Tuple nama pembagian, misalnya ``("train",)`` atau ``("train", "validation")``.
        requested_features: Daftar fitur terpilih.
        data_dir: Direktori root dataset UAS (opsional).
        batch_size: Ukuran potongan pembacaan Parquet.

    Returns:
        Tuple ``(X_float32, y_int8_or_None)``.
    """
    files = [p for sp in splits for p in get_split_files(sp, data_dir)]
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in files)
    want_y = all(sp != "test" for sp in splits)

    x_out = np.empty((total_rows, len(requested_features)), dtype=np.float32)
    y_out = np.empty(total_rows, dtype=np.int8) if want_y else None

    raw_cols = _required_raw_columns(requested_features)
    read_cols = raw_cols + ([TARGET_COLUMN] if want_y else [])

    offset = 0
    for path in files:
        with pq.ParquetFile(path) as pf:
            for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
                df_b = batch.to_pandas()
                n_b = len(df_b)
                x_out[offset : offset + n_b] = transform_fraud_batch(df_b, requested_features)
                if y_out is not None:
                    y_out[offset : offset + n_b] = df_b[TARGET_COLUMN].to_numpy(dtype=np.int8)
                offset += n_b

    if offset != total_rows:
        raise ValueError(
            f"Jumlah baris terbaca ({offset}) tidak sama dengan metadata ({total_rows})."
        )
    return x_out, y_out
