"""Entrypoint perintah tunggal untuk seluruh pipeline UAS Machine Learning 2026.

Contoh penggunaan:
    python code/run_all.py --check-env
    python code/run_all.py --stages ritel
    python code/run_all.py
    python code/run_all.py --validate-csvs
"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.config import (  # noqa: E402
    FRAUD_SPEC,
    PRED_CLUSTER_PATH,
    PRED_FRAUD_PATH,
    PRED_RITEL_PATH,
    RESULTS_DIR,
    RITEL_SPEC,
    SEED,
    SEGMENTASI_SPEC,
    ensure_output_dirs,
    resolve_data_dir,
)
from src.core.io import (  # noqa: E402
    validate_cluster_submission,
    validate_fraud_submission,
    validate_ritel_submission,
    write_json,
)
from src.core.profiling import (  # noqa: E402
    collect_environment_info,
    profile_block,
    set_global_seed,
)

LOGGER = logging.getLogger("uas_ml")

STAGE_MODULES: dict[str, str] = {
    "ritel": "src.ritel.pipeline",
    "segmentasi": "src.segmentasi.pipeline",
    "fraud": "src.fraud.pipeline",
}


def configure_logging(verbose: bool = False) -> None:
    """Atur format log teks polos yang rapi tanpa kode warna atau simbol dekoratif."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%H:%M:%S",
    )


def check_datasets(data_dir: Path) -> dict[str, Any]:
    """Periksa keberadaan folder dan jumlah berkas wajib untuk ketiga dataset UAS.

    Args:
        data_dir: Path root direktori dataset UAS.

    Returns:
        Ringkasan ketersediaan berkas per tugas.

    Raises:
        FileNotFoundError: Jika berkas inti pada salah satu tugas tidak ditemukan.
    """
    summary: dict[str, Any] = {"data_dir": str(data_dir), "tasks": {}}

    fraud_dir = data_dir / FRAUD_SPEC.folder_name
    fraud_train = sorted((fraud_dir / "train").glob("*.parquet"))
    fraud_val = sorted((fraud_dir / "validation").glob("*.parquet"))
    fraud_test = sorted((fraud_dir / "test").glob("*.parquet"))
    if (
        not (fraud_dir / "fitur.csv").is_file()
        or not (fraud_dir / "sample_submission.csv").is_file()
        or len(fraud_train) != FRAUD_SPEC.train_files
        or len(fraud_val) != FRAUD_SPEC.val_files
        or len(fraud_test) != FRAUD_SPEC.test_files
    ):
        raise FileNotFoundError(f"Berkas dataset Fraud tidak lengkap di {fraud_dir}.")
    summary["tasks"]["fraud"] = {
        "train_files": len(fraud_train),
        "val_files": len(fraud_val),
        "test_files": len(fraud_test),
    }

    ritel_dir = data_dir / RITEL_SPEC.folder_name
    ritel_required = (
        "train.csv",
        "validation.csv",
        "test.csv",
        "stok.csv",
        "sample_submission.csv",
    )
    missing_ritel = [f for f in ritel_required if not (ritel_dir / f).is_file()]
    if missing_ritel:
        raise FileNotFoundError(f"Berkas Ritel tidak lengkap di {ritel_dir}: {missing_ritel}.")
    summary["tasks"]["ritel"] = {"files": list(ritel_required)}

    seg_dir = data_dir / SEGMENTASI_SPEC.folder_name
    seg_required = (
        "customers.parquet",
        "products.parquet",
        "vouchers.parquet",
        "customer_reviews.parquet",
        "sample_submission.csv",
    )
    missing_seg = [f for f in seg_required if not (seg_dir / f).is_file()]
    tx_files = sorted((seg_dir / "transactions").glob("*.parquet"))
    br_files = sorted((seg_dir / "browsing_history").glob("*.parquet"))
    if (
        missing_seg
        or len(tx_files) != SEGMENTASI_SPEC.n_months
        or len(br_files) != SEGMENTASI_SPEC.n_months
    ):
        raise FileNotFoundError(f"Berkas Segmentasi tidak lengkap di {seg_dir}.")
    summary["tasks"]["segmentasi"] = {
        "transaction_files": len(tx_files),
        "browsing_files": len(br_files),
    }
    return summary


def run_check_env() -> dict[str, Any]:
    """Verifikasi lingkungan Python, versi pustaka, dan kelengkapan dataset UAS."""
    ensure_output_dirs()
    env = collect_environment_info(seed=SEED)
    data_dir = resolve_data_dir()
    data_summary = check_datasets(data_dir)
    env["datasets_verified"] = True
    env["dataset_counts"] = data_summary["tasks"]
    write_json(env, RESULTS_DIR / "environment.json")

    LOGGER.info("Python %s | %s | SEED=%d", env["python"], env["hardware"], env["seed"])
    missing_pkgs = [k for k, v in env["packages"].items() if v == "not-installed"]
    if missing_pkgs:
        LOGGER.warning("Pustaka belum terpasang: %s", ", ".join(missing_pkgs))
    else:
        LOGGER.info("Seluruh %d pustaka utama terpasang.", len(env["packages"]))
    LOGGER.info(
        "Dataset terverifikasi di %s (Fraud=%d+%d+%d parquet, Ritel=5 CSV, Segmentasi=%d+%d parquet).",
        data_dir,
        data_summary["tasks"]["fraud"]["train_files"],
        data_summary["tasks"]["fraud"]["val_files"],
        data_summary["tasks"]["fraud"]["test_files"],
        data_summary["tasks"]["segmentasi"]["transaction_files"],
        data_summary["tasks"]["segmentasi"]["browsing_files"],
    )
    return env


def validate_existing_csvs() -> None:
    """Validasi setiap berkas prediksi CSV yang sudah ada di root repositori."""
    data_dir = resolve_data_dir()
    checks = [
        (
            PRED_FRAUD_PATH,
            data_dir / FRAUD_SPEC.folder_name / "sample_submission.csv",
            validate_fraud_submission,
        ),
        (
            PRED_RITEL_PATH,
            data_dir / RITEL_SPEC.folder_name / "sample_submission.csv",
            validate_ritel_submission,
        ),
        (
            PRED_CLUSTER_PATH,
            data_dir / SEGMENTASI_SPEC.folder_name / "sample_submission.csv",
            validate_cluster_submission,
        ),
    ]
    for csv_path, template_path, validator in checks:
        if not csv_path.is_file():
            LOGGER.info("SKIP: %s belum tersedia.", csv_path.name)
            continue
        df = pd.read_csv(csv_path)
        info = validator(df, template_path=template_path)
        LOGGER.info("VALID: %s -> %s", csv_path.name, info)


def run_stages(stages: list[str]) -> None:
    """Jalankan tahap pipeline yang dipilih secara berurutan dengan pencatatan profil."""
    set_global_seed(SEED)
    ensure_output_dirs()
    run_check_env()

    for stage in stages:
        module_path = STAGE_MODULES[stage]
        try:
            module = importlib.import_module(module_path)
        except ModuleNotFoundError as exc:
            raise NotImplementedError(
                f"Tahap '{stage}' ({module_path}) belum diimplementasikan pada cabang ini."
            ) from exc

        LOGGER.info("Memulai tahap: %s", stage)
        with profile_block(stage) as prof:
            module.run_pipeline()
        LOGGER.info(
            "Selesai tahap %s dalam %.2f detik (peak RSS %.1f MiB).",
            stage,
            prof.elapsed_sec,
            prof.peak_rss_mb,
        )


def build_parser() -> argparse.ArgumentParser:
    """Susun parser argumen baris perintah untuk ``run_all.py``."""
    parser = argparse.ArgumentParser(
        description="Pipeline reproduksi UAS Machine Learning 2026 (Ritel, Segmentasi, Fraud)."
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Periksa lingkungan Python, versi pustaka, dan kelengkapan dataset tanpa melatih model.",
    )
    parser.add_argument(
        "--validate-csvs",
        action="store_true",
        help="Validasi berkas prediksi CSV di root repositori terhadap sample_submission.csv.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=list(STAGE_MODULES.keys()),
        default=list(STAGE_MODULES.keys()),
        help="Daftar tahap yang dijalankan (baku: seluruh tugas secara berurutan).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Tampilkan log debug rinci.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Titik masuk utama CLI."""
    args = build_parser().parse_args(argv)
    configure_logging(verbose=args.verbose)

    if args.check_env:
        run_check_env()
        return 0
    if args.validate_csvs:
        validate_existing_csvs()
        return 0

    run_stages(args.stages)
    validate_existing_csvs()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
