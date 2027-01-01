"""Pengujian unit untuk validator format berkas CSV pengumpulan UAS."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.core.io import (
    validate_cluster_submission,
    validate_fraud_submission,
    validate_ritel_submission,
    write_validated_csv,
)


def test_validate_fraud_submission_rules(tmp_path: Path) -> None:
    template = tmp_path / "sample_fraud.csv"
    pd.DataFrame({"event_id": [1, 2, 3, 4], "probability": [0.0] * 4}).to_csv(template, index=False)

    valid = pd.DataFrame({"event_id": [4, 2, 1, 3], "probability": [0.1, 0.2, 0.9, 0.0]})
    info = validate_fraud_submission(valid, template_path=template, expected_rows=4)
    assert info["rows"] == 4

    out_of_range = valid.copy()
    out_of_range.loc[0, "probability"] = 1.05
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_fraud_submission(out_of_range, template_path=template, expected_rows=4)

    dup_id = valid.copy()
    dup_id.loc[1, "event_id"] = dup_id.loc[0, "event_id"]
    with pytest.raises(ValueError, match="duplikat"):
        validate_fraud_submission(dup_id, template_path=template, expected_rows=4)


def test_validate_ritel_submission_rules(tmp_path: Path) -> None:
    template = tmp_path / "sample_ritel.csv"
    pd.DataFrame({"id": ["R1", "R2", "R3"], "unit": [0, 0, 0]}).to_csv(template, index=False)

    valid = pd.DataFrame({"id": ["R1", "R2", "R3"], "unit": [0.0, 12.5, 3.25]})
    info = validate_ritel_submission(valid, template_path=template, expected_rows=3)
    assert info["total_units"] == pytest.approx(15.75)

    negative = valid.copy()
    negative.loc[2, "unit"] = -0.01
    with pytest.raises(ValueError, match="negatif"):
        validate_ritel_submission(negative, template_path=template, expected_rows=3)


def test_validate_cluster_submission_rules(tmp_path: Path) -> None:
    template = tmp_path / "sample_cluster.csv"
    ids = list(range(1, 21))
    pd.DataFrame({"customer_id": ids, "cluster": [0] * 20}).to_csv(template, index=False)

    # 2 baris noise (-1) dari 20 = tepat 10%, 3 segmen valid -> harus lolos.
    labels = [-1, -1] + [0] * 6 + [1] * 6 + [2] * 6
    valid = pd.DataFrame({"customer_id": ids, "cluster": labels})
    info = validate_cluster_submission(valid, template_path=template, expected_rows=20)
    assert info["n_clusters"] == 3
    assert info["noise_share"] == pytest.approx(0.10)

    # 3 baris noise dari 20 = 15% > 10% -> harus gagal.
    too_much_noise = valid.copy()
    too_much_noise.loc[2, "cluster"] = -1
    with pytest.raises(ValueError, match="noise"):
        validate_cluster_submission(too_much_noise, template_path=template, expected_rows=20)

    # Hanya 1 segmen non-noise -> harus gagal (minimal 2).
    one_cluster = pd.DataFrame({"customer_id": ids, "cluster": [0] * 20})
    with pytest.raises(ValueError, match="Jumlah segmen"):
        validate_cluster_submission(one_cluster, template_path=template, expected_rows=20)


def test_write_validated_csv_roundtrip(tmp_path: Path) -> None:
    out_csv = tmp_path / "prediksi_regresi.csv"
    df = pd.DataFrame({"id": [f"R{i}" for i in range(128_000)], "unit": [1.5] * 128_000})
    info = write_validated_csv(df, out_csv, task="ritel")
    assert out_csv.is_file()
    assert info["rows"] == 128_000
