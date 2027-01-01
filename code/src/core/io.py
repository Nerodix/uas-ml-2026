"""Utilitas baca/tulis artefak JSON, tabel laporan, dan validator ketat berkas CSV.

Setiap berkas prediksi yang ditulis ke root repositori wajib melalui fungsi
validasi pada modul ini agar jumlah baris, header, keunikan ID, kesesuaian
dengan ``sample_submission.csv``, serta rentang nilai selalu terjamin.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import FRAUD_SPEC, RITEL_SPEC, SEGMENTASI_SPEC, TABLES_DIR


def _json_default(obj: Any) -> Any:
    """Konversi tipe NumPy dan Path agar dapat diserialisasi ke JSON."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Objek bertipe {type(obj).__name__} tidak dapat diserialisasi ke JSON.")


def write_json(data: Any, path: Path) -> None:
    """Simpan objek Python ke berkas JSON secara deterministik.

    Args:
        data: Struktur data yang dapat diserialisasi ke JSON.
        path: Lokasi berkas keluaran. Direktori induk dibuat otomatis bila belum ada.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, sort_keys=True, default=_json_default)
        fh.write("\n")


def read_json(path: Path) -> Any:
    """Baca berkas JSON dengan pengkodean UTF-8.

    Args:
        path: Lokasi berkas JSON.

    Returns:
        Objek Python hasil parsing JSON.
    """
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_report_table(df: pd.DataFrame, table_name: str, output_dir: Path = TABLES_DIR) -> Path:
    """Simpan satu tabel hasil eksperimen dalam format CSV di ``code/results/tables/``.

    Berkas CSV ini menjadi sumber rujukan langsung untuk tabel di laporan sehingga
    seluruh angka dapat direproduksi dari satu perintah.

    Args:
        df: DataFrame tabel yang akan disimpan.
        table_name: Nama berkas tanpa ekstensi (misalnya ``"ritel_model_comparison"``).
        output_dir: Direktori tujuan penyimpanan tabel.

    Returns:
        Path menuju berkas CSV yang tersimpan.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{table_name}.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")
    return out_path


def _check_template_ids(
    actual_ids: pd.Series,
    template_path: Path | None,
    id_col: str,
) -> None:
    """Pastikan kolom ID unik, tidak kosong, dan persis cocok dengan template pengumpulan."""
    if actual_ids.isna().any():
        raise ValueError(f"Kolom {id_col} mengandung nilai kosong (NaN).")
    if not actual_ids.is_unique:
        raise ValueError(f"Kolom {id_col} mengandung ID duplikat.")
    if template_path is not None:
        template_ids = pd.read_csv(template_path, usecols=[id_col])[id_col]
        if len(actual_ids) != len(template_ids):
            raise ValueError(
                f"Jumlah baris ({len(actual_ids)}) berbeda dari template ({len(template_ids)})."
            )
        if set(actual_ids.tolist()) != set(template_ids.tolist()):
            raise ValueError(f"Himpunan {id_col} tidak sama persis dengan {template_path.name}.")


def validate_fraud_submission(
    df: pd.DataFrame,
    template_path: Path | None = None,
    expected_rows: int = FRAUD_SPEC.expected_test_rows,
) -> dict[str, Any]:
    """Periksa kepatuhan DataFrame terhadap kontrak ``prediksi_klasifikasi.csv``.

    Args:
        df: DataFrame kandidat pengumpulan Tugas 1.
        template_path: Path opsional menuju ``sample_submission.csv`` untuk mencocokkan ID.
        expected_rows: Jumlah baris yang wajib dipenuhi (baku: 500.000).

    Returns:
        Ringkasan statistik validasi (jumlah baris, min, median, max probabilitas).

    Raises:
        ValueError: Jika header, jumlah baris, ID, atau rentang probabilitas tidak valid.
    """
    expected_cols = list(FRAUD_SPEC.submission_columns)
    if list(df.columns) != expected_cols:
        raise ValueError(f"Header harus {expected_cols}, ditemukan {list(df.columns)}.")
    if len(df) != expected_rows:
        raise ValueError(f"Jumlah baris harus {expected_rows}, ditemukan {len(df)}.")

    _check_template_ids(df["event_id"], template_path, "event_id")

    probs = df["probability"].to_numpy(dtype=np.float64)
    if not np.isfinite(probs).all():
        raise ValueError("Kolom probability mengandung NaN atau nilai tak hingga.")
    if ((probs < 0.0) | (probs > 1.0)).any():
        raise ValueError("Kolom probability harus berada pada rentang tertutup [0, 1].")

    return {
        "rows": int(len(df)),
        "min_prob": float(np.min(probs)),
        "median_prob": float(np.median(probs)),
        "mean_prob": float(np.mean(probs)),
        "max_prob": float(np.max(probs)),
    }


def validate_ritel_submission(
    df: pd.DataFrame,
    template_path: Path | None = None,
    expected_rows: int = RITEL_SPEC.expected_test_rows,
) -> dict[str, Any]:
    """Periksa kepatuhan DataFrame terhadap kontrak ``prediksi_regresi.csv``.

    Args:
        df: DataFrame kandidat pengumpulan Tugas 2.
        template_path: Path opsional menuju ``sample_submission.csv`` untuk mencocokkan ID.
        expected_rows: Jumlah baris yang wajib dipenuhi (baku: 128.000).

    Returns:
        Ringkasan statistik validasi (jumlah baris, total unit, min, median, max).

    Raises:
        ValueError: Jika header, jumlah baris, ID, atau prediksi negatif/tidak berhingga.
    """
    expected_cols = list(RITEL_SPEC.submission_columns)
    if list(df.columns) != expected_cols:
        raise ValueError(f"Header harus {expected_cols}, ditemukan {list(df.columns)}.")
    if len(df) != expected_rows:
        raise ValueError(f"Jumlah baris harus {expected_rows}, ditemukan {len(df)}.")

    _check_template_ids(df["id"], template_path, "id")

    units = df["unit"].to_numpy(dtype=np.float64)
    if not np.isfinite(units).all():
        raise ValueError("Kolom unit mengandung NaN atau nilai tak hingga.")
    if (units < 0.0).any():
        raise ValueError("Kolom unit tidak boleh bernilai negatif.")

    return {
        "rows": int(len(df)),
        "total_units": float(np.sum(units)),
        "min_unit": float(np.min(units)),
        "median_unit": float(np.median(units)),
        "max_unit": float(np.max(units)),
    }


def validate_cluster_submission(
    df: pd.DataFrame,
    template_path: Path | None = None,
    expected_rows: int = SEGMENTASI_SPEC.n_customers,
) -> dict[str, Any]:
    """Periksa kepatuhan DataFrame terhadap kontrak ``cluster.csv``.

    Aturan UAS:
    - Tepat dua kolom ``customer_id,cluster`` dan 500.000 baris.
    - Label segmen berupa bilangan bulat dalam rentang ``0..9999`` sebanyak ``2..30``
      nilai berbeda, ditambah label opsional ``-1`` (noise) maksimal 10% populasi.

    Args:
        df: DataFrame kandidat pengumpulan Tugas 3.
        template_path: Path opsional menuju ``sample_submission.csv`` untuk mencocokkan ID.
        expected_rows: Jumlah baris yang wajib dipenuhi (baku: 500.000).

    Returns:
        Ringkasan validasi (jumlah baris, jumlah segmen, jumlah dan proporsi noise).

    Raises:
        ValueError: Jika ada pelanggaran skema, tipe integer, batas klaster, atau proporsi noise.
    """
    expected_cols = list(SEGMENTASI_SPEC.submission_columns)
    if list(df.columns) != expected_cols:
        raise ValueError(f"Header harus {expected_cols}, ditemukan {list(df.columns)}.")
    if len(df) != expected_rows:
        raise ValueError(f"Jumlah baris harus {expected_rows}, ditemukan {len(df)}.")

    _check_template_ids(df["customer_id"], template_path, "customer_id")

    if not pd.api.types.is_integer_dtype(df["cluster"].dtype):
        raise ValueError("Kolom cluster harus bertipe bilangan bulat (integer).")

    labels = df["cluster"].to_numpy(dtype=np.int64)
    invalid = (labels != SEGMENTASI_SPEC.noise_label) & (
        (labels < 0) | (labels > SEGMENTASI_SPEC.max_cluster_id)
    )
    if invalid.any():
        raise ValueError("Label klaster harus berada di rentang 0..9999 atau -1 untuk noise.")

    noise_count = int(np.sum(labels == SEGMENTASI_SPEC.noise_label))
    noise_share = noise_count / len(labels)
    if noise_share > SEGMENTASI_SPEC.max_noise_share:
        raise ValueError(
            f"Proporsi noise ({noise_share:.2%}) melebihi batas {SEGMENTASI_SPEC.max_noise_share:.0%}."
        )

    distinct_clusters = sorted(
        int(c) for c in np.unique(labels) if c != SEGMENTASI_SPEC.noise_label
    )
    if not (SEGMENTASI_SPEC.min_clusters <= len(distinct_clusters) <= SEGMENTASI_SPEC.max_clusters):
        raise ValueError(
            f"Jumlah segmen non-noise ({len(distinct_clusters)}) harus di rentang "
            f"{SEGMENTASI_SPEC.min_clusters}..{SEGMENTASI_SPEC.max_clusters}."
        )

    return {
        "rows": int(len(df)),
        "n_clusters": len(distinct_clusters),
        "cluster_ids": distinct_clusters,
        "noise_count": noise_count,
        "noise_share": float(noise_share),
    }


def write_validated_csv(
    df: pd.DataFrame,
    output_path: Path,
    task: str,
    template_path: Path | None = None,
) -> dict[str, Any]:
    """Validasi DataFrame pengumpulan, simpan ke UTF-8 CSV, lalu baca ulang untuk verifikasi.

    Args:
        df: DataFrame keluaran prediksi.
        output_path: Path tujuan berkas CSV (misalnya ``prediksi_regresi.csv``).
        task: Salah satu dari ``"fraud"``, ``"ritel"``, atau ``"segmentasi"``.
        template_path: Path opsional menuju ``sample_submission.csv``.

    Returns:
        Kamus ringkasan hasil validasi berkas yang baru ditulis.

    Raises:
        ValueError: Jika nama tugas tidak dikenali atau berkas melanggar kontrak.
    """
    validators = {
        "fraud": validate_fraud_submission,
        "ritel": validate_ritel_submission,
        "segmentasi": validate_cluster_submission,
    }
    if task not in validators:
        raise ValueError(f"Tugas tidak dikenali: {task!r}. Pilih dari {sorted(validators)}.")

    validator = validators[task]
    validator(df, template_path=template_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")

    # Baca ulang dari disk untuk memastikan serialisasi CSV tidak mengubah tipe atau nilai.
    reloaded = pd.read_csv(output_path)
    return validator(reloaded, template_path=template_path)
