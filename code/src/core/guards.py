"""Pemeriksaan kontrak anti-kebocoran waktu (*anti-leakage*) dan keutuhan *join*.

Fungsi pada modul ini dipanggil di titik-titik kritis *pipeline* (batas tanggal
fitur historis Ritel, batas ``review_day`` Segmentasi, batas hari Fraud, serta
*left join* satu-ke-satu ke tabel pelanggan) agar kebocoran data atau ledakan baris
langsung terhenti dengan pesan kesalahan yang jelas.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def assert_max_not_after_cutoff(
    values: pd.Series | np.ndarray,
    cutoff: Any,
    context: str,
) -> None:
    """Pastikan tidak ada nilai waktu/hari fitur yang melewati batas *cutoff*.

    Args:
        values: Deret tanggal (``datetime64``) atau nomor hari (integer) sumber fitur.
        cutoff: Batas waktu inklusif paling akhir yang diperbolehkan.
        context: Keterangan singkat konteks fitur untuk pesan kesalahan.

    Raises:
        ValueError: Jika terdapat nilai di atas ``cutoff``.
    """
    series = pd.Series(values).dropna()
    if series.empty:
        return
    max_val = series.max()
    if max_val > cutoff:
        raise ValueError(
            f"Kebocoran waktu terdeteksi pada {context}: nilai maksimum {max_val} "
            f"melewati batas cutoff {cutoff}."
        )


def assert_unique_key(keys: pd.Series, key_name: str, table_name: str) -> None:
    """Pastikan kolom kunci pada tabel agregasi bersifat unik dan tidak kosong.

    Digunakan sebelum ``merge(..., how="left", validate="one_to_one")`` untuk
    mencegah duplikasi baris pelanggan atau pesanan.

    Args:
        keys: Kolom kunci yang diperiksa.
        key_name: Nama kolom kunci.
        table_name: Nama tabel asal untuk pesan kesalahan.

    Raises:
        ValueError: Jika terdapat nilai kosong atau kunci duplikat.
    """
    if keys.isna().any():
        raise ValueError(f"Kunci {key_name} pada {table_name} mengandung nilai kosong.")
    if not keys.is_unique:
        n_dup = int(len(keys) - keys.nunique())
        raise ValueError(
            f"Kunci {key_name} pada {table_name} tidak unik ({n_dup:,} baris duplikat)."
        )


def assert_reconciled_totals(
    before_count: int,
    after_count: int,
    before_sum: int | float,
    after_sum: int | float,
    context: str,
    rtol: float = 0.0,
) -> None:
    """Pastikan jumlah baris dan total agregat identik sebelum dan sesudah penggabungan.

    Args:
        before_count: Jumlah catatan sebelum agregasi/join.
        after_count: Jumlah catatan setelah agregasi/join.
        before_sum: Total nilai (misalnya total rupiah ``int64``) sebelum agregasi/join.
        after_sum: Total nilai setelah agregasi/join.
        context: Keterangan tabel yang direkonsiliasi.
        rtol: Toleransi relatif untuk nilai pecahan (baku ``0.0`` untuk bilangan bulat eksak).

    Raises:
        ValueError: Jika jumlah catatan atau total nilai tidak cocok.
    """
    if before_count != after_count:
        raise ValueError(
            f"Rekonsiliasi jumlah catatan gagal pada {context}: "
            f"sebelum={before_count:,}, sesudah={after_count:,}."
        )
    if rtol == 0.0:
        if before_sum != after_sum:
            raise ValueError(
                f"Rekonsiliasi total eksak gagal pada {context}: "
                f"sebelum={before_sum:,}, sesudah={after_sum:,}."
            )
    elif not np.isclose(before_sum, after_sum, rtol=rtol, atol=0.0):
        raise ValueError(
            f"Rekonsiliasi total gagal pada {context}: "
            f"sebelum={before_sum}, sesudah={after_sum} (rtol={rtol})."
        )
