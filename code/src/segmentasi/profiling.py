"""Rekonstruksi segmen hari 630, profil bisnis, pasangan mirip-RFM, desain RCT, dan grafik Tugas 3."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.config import FIGURES_DIR, RESULTS_DIR, SEED
from src.core.io import save_report_table, write_json
from src.core.plotting import (
    FIGURE_WIDTH_IN,
    PALETTE,
    apply_comma_axis,
    configure_plot_style,
    format_id_number,
    save_figure,
)
from src.core.profiling import profile_block
from src.segmentasi.clustering import SELECTED_K
from src.segmentasi.representation import preprocess_behavioral_features

LOGGER = logging.getLogger("uas_ml.segmentasi")


def fit_final_day630_segments(
    df_630: pd.DataFrame,
    k: int = SELECTED_K,
    seed: int = SEED,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bangun ulang segmentasi final (``Scaled 38D + KMeans``) pada seluruh 500.000 pelanggan hari 630.

    Nomor segmen diurutkan secara deterministik dari nilai rata-rata belanja 90 hari
    tertinggi (segmen 0) hingga terendah (segmen K-1) agar nomor klaster intuitif dan
    konsisten lintas eksekusi.

    Args:
        df_630: Matriks fitur lengkap 500.000 pelanggan hingga hari 630.
        k: Jumlah segmen terpilih (baku: 12).
        seed: Benih acak global.

    Returns:
        Tuple ``(sorted_cluster_labels, fit_profile_dict)``.
    """
    bundle = preprocess_behavioral_features(df_630)
    with profile_block("seg_final_day630") as prof:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        raw_labels = km.fit_predict(bundle.x_scaled)

    # Urutkan ID klaster 0..K-1 berdasarkan rata-rata belanja 90 hari terakhir menurun.
    order_stats = (
        pd.DataFrame(
            {
                "raw": raw_labels,
                "spend90": df_630["spend_last_90d"].to_numpy(dtype=np.float64),
                "orders": df_630["total_orders"].to_numpy(dtype=np.float64),
                "browse": df_630["total_browse_events"].to_numpy(dtype=np.float64),
            }
        )
        .groupby("raw", as_index=False)
        .mean()
        .sort_values(["spend90", "orders", "browse"], ascending=False)
        .reset_index(drop=True)
    )
    remap = {int(row.raw): new_id for new_id, row in enumerate(order_stats.itertuples(index=False))}
    labels = np.array([remap[int(lbl)] for lbl in raw_labels], dtype=np.int64)
    return labels, prof.to_dict()


def _assign_persona_and_action(row: pd.Series, pop: dict[str, float]) -> dict[str, str]:
    """Tetapkan nama segmen, satu aksi bisnis, KPI, dan alasan dari profil numerik segmen."""
    has_ord = float(row["has_order_rate"])
    has_br = float(row["has_browse_rate"])
    ord90 = float(row["mean_orders_last_90d"])
    rec = float(row["median_recency"])
    v_rate = float(row["mean_voucher_rate"])
    n_cat = float(row["mean_n_categories"])
    br30 = float(row["mean_browse_per_30d"])
    aov = float(row["mean_aov_k"])
    low_star = float(row["mean_low_star_rate"])
    trend = float(row["mean_trend_90d"])

    if has_ord < 0.1 and has_br < 0.1:
        return {
            "name": "Dorman Tanpa Aktivitas",
            "action": "Tanpa kontak",
            "kpi": "Biaya kontak dihemat; aktivasi organik 90 hari",
            "guardrail": "Tingkat berhenti berlangganan notifikasi",
            "rationale": "Belum menunjukkan transaksi maupun sesi aplikasi; hindari kejenuhan pesan.",
        }
    if has_ord < 0.1 and has_br >= 0.5:
        return {
            "name": "Window Shopper App",
            "action": "Voucher",
            "kpi": "Tingkat konversi pesanan pertama 90 hari",
            "guardrail": "Biaya subsidi per pembeli baru (CAC)",
            "rationale": "Aktif menjelajah produk di aplikasi tetapi belum pernah bertransaksi.",
        }
    if has_br < 0.1:
        return {
            "name": "Pembeli Kanal Luar App",
            "action": "Pengingat",
            "kpi": "Frekuensi pesanan ulang dan adopsi sesi aplikasi",
            "guardrail": "Tingkat klik pesan pengingat",
            "rationale": "Bertransaksi tanpa sesi aplikasi; undang kembali dengan pengingat kanal utama.",
        }
    if ord90 >= 7.0:
        return {
            "name": "VIP Multi-Kategori",
            "action": "Rekomendasi produk",
            "kpi": "Pertumbuhan GMV dan retensi 90 hari",
            "guardrail": "Margin kontribusi bersih (tanpa diskon boros)",
            "rationale": "Belanja sangat rutin lintas banyak kategori tanpa bergantung voucher.",
        }
    if rec >= 110.0 or ord90 < 0.35:
        if v_rate >= 0.55:
            return {
                "name": "Pemburu Voucher Pasif",
                "action": "Voucher",
                "kpi": "Tingkat reaktivasi transaksi 90 hari",
                "guardrail": "Margin pascadiskon per transaksi reaktivasi",
                "rationale": "Lama tidak bertransaksi dengan riwayat ketergantungan voucher tinggi.",
            }
        return {
            "name": "Lama Berisiko Churn",
            "action": "Pengingat",
            "kpi": "Tingkat kembali berbelanja 90 hari",
            "guardrail": "Tingkat opt-out notifikasi",
            "rationale": "Recency panjang dengan sensitivitas diskon moderat; cocok diuji pengingat hemat biaya.",
        }
    if v_rate >= 0.60:
        if ord90 >= 3.5:
            return {
                "name": "Pemburu Voucher Aktif",
                "action": "Voucher",
                "kpi": "Tambahan jumlah pesanan inkremental vs kontrol",
                "guardrail": "Rasio biaya voucher terhadap GMV inkremental",
                "rationale": "Aktif berbelanja multi-kategori namun mayoritas transaksi memakai voucher.",
            }
        return {
            "name": "Pemburu Voucher Menengah",
            "action": "Voucher",
            "kpi": "Peningkatan frekuensi pesanan 90 hari vs kontrol",
            "guardrail": "Rasio biaya voucher terhadap GMV inkremental",
            "rationale": "Frekuensi menengah tetapi sangat responsif voucher (rasio pemakaian tinggi).",
        }
    if aov >= pop["mean_aov_k"] * 1.25 and ord90 >= 4.0:
        return {
            "name": "Loyal Bernilai Tinggi",
            "action": "Rekomendasi produk",
            "kpi": "Nilai transaksi rata-rata (AOV) dan GMV 90 hari",
            "guardrail": "Margin kotor per pesanan tanpa subsidi voucher",
            "rationale": "Frekuensi tinggi dengan AOV di atas populasi dan ketergantungan voucher rendah.",
        }
    if low_star >= pop["mean_low_star_rate"] * 2.0 and low_star >= 0.15:
        return {
            "name": "Aktif Ulasan Rendah",
            "action": "Tanpa kontak",
            "kpi": "Pemulihan rating ulasan dan retensi organik 90 hari",
            "guardrail": "Tingkat keluhan berulang",
            "rationale": "Rasio ulasan bintang 1–2 tinggi; tunda promosi agresif sebelum pemulihan layanan.",
        }
    if br30 >= pop["mean_browse_per_30d"] * 1.45:
        return {
            "name": "Penjelajah App Intensif",
            "action": "Rekomendasi produk",
            "kpi": "Konversi sesi-ke-pesanan dan tambahan pesanan 90 hari",
            "guardrail": "Rasio klik rekomendasi produk",
            "rationale": "Intensitas browsing tertinggi dengan konversi menengah; cocok dorongan rekomendasi personal.",
        }
    if n_cat >= pop["mean_n_categories"] * 1.25:
        return {
            "name": "Multi-Kategori Organik",
            "action": "Rekomendasi produk",
            "kpi": "Tambahan jumlah pesanan dan kategori aktif 90 hari",
            "guardrail": "Margin bersih tanpa subsidi voucher",
            "rationale": "Berbelanja lintas banyak kategori dengan pemakaian voucher rendah.",
        }
    if trend < 0.75:
        return {
            "name": "Reguler Mulai Melambat",
            "action": "Pengingat",
            "kpi": "Pemulihan tren pesanan 90 hari vs kontrol",
            "guardrail": "Biaya kontak dan tingkat opt-out",
            "rationale": "Tren pesanan 90 hari menurun dibanding kuartal sebelumnya; perlu pengingat dini.",
        }
    return {
        "name": "Spesialis Kategori",
        "action": "Rekomendasi produk",
        "kpi": "Penambahan kategori baru dan frekuensi 90 hari",
        "guardrail": "Retensi kategori inti",
        "rationale": "Belanja rutin terfokus pada sedikit kategori; potensial lintas-kategori lewat rekomendasi.",
    }


def _find_rfm_similar_pair(profiles_df: pd.DataFrame) -> dict[str, Any]:
    """Temukan pasangan segmen aktif yang paling mirip di RFM tetapi tajam berbeda di non-RFM."""
    active = profiles_df.loc[profiles_df["has_order_rate"] > 0.9].reset_index(drop=True)
    rfm_mat = StandardScaler().fit_transform(
        active[["median_recency", "median_frequency", "median_monetary_m"]].to_numpy(
            dtype=np.float64
        )
    )
    non_rfm_mat = StandardScaler().fit_transform(
        active[
            ["mean_voucher_rate", "mean_n_categories", "mean_browse_per_30d", "mean_aov_k"]
        ].to_numpy(dtype=np.float64)
    )

    best_score = -1.0
    best_pair: tuple[int, int] = (0, 1)
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            d_rfm = float(np.linalg.norm(rfm_mat[i] - rfm_mat[j]))
            d_non = float(np.linalg.norm(non_rfm_mat[i] - non_rfm_mat[j]))
            # Cari pasangan dengan jarak RFM kecil (< 1,2) dan jarak perilaku non-RFM besar.
            if d_rfm < 1.25:
                ratio = d_non / (d_rfm + 0.25)
                if ratio > best_score:
                    best_score = ratio
                    best_pair = (i, j)

    a = active.iloc[best_pair[0]]
    b = active.iloc[best_pair[1]]
    return {
        "cluster_a": int(a["cluster"]),
        "name_a": str(a["segment_name"]),
        "action_a": str(a["action"]),
        "cluster_b": int(b["cluster"]),
        "name_b": str(b["segment_name"]),
        "action_b": str(b["action"]),
        "rfm_distance_std": round(
            float(np.linalg.norm(rfm_mat[best_pair[0]] - rfm_mat[best_pair[1]])), 3
        ),
        "non_rfm_distance_std": round(
            float(np.linalg.norm(non_rfm_mat[best_pair[0]] - non_rfm_mat[best_pair[1]])), 3
        ),
        "comparison": {
            "median_recency": [float(a["median_recency"]), float(b["median_recency"])],
            "median_frequency": [float(a["median_frequency"]), float(b["median_frequency"])],
            "median_monetary_m": [float(a["median_monetary_m"]), float(b["median_monetary_m"])],
            "mean_voucher_rate": [float(a["mean_voucher_rate"]), float(b["mean_voucher_rate"])],
            "mean_n_categories": [float(a["mean_n_categories"]), float(b["mean_n_categories"])],
            "mean_browse_per_30d": [
                float(a["mean_browse_per_30d"]),
                float(b["mean_browse_per_30d"]),
            ],
            "mean_aov_k": [float(a["mean_aov_k"]), float(b["mean_aov_k"])],
        },
    }


def _plot_representation_and_metric_tradeoff(
    exp_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Gambar figur dua panel: kurva Temporal R2 per representasi/K dan trade-off Silhouette vs R2."""
    configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH_IN, 2.85))
    exps = exp_summary["experiments"]

    series_cfg = [
        ("RFM (3 fitur)", "MiniBatchKMeans", PALETTE["neutral"], "--", "s", "RFM baseline"),
        ("Scaled (38D)", "KMeans", PALETTE["primary"], "-", "o", "KMeans Scaled (38D)"),
        ("PCA", "KMeans", PALETTE["secondary"], "-.", "^", "KMeans PCA (13D)"),
        ("UMAP (8D)", "KMeans", PALETTE["accent"], ":", "D", "KMeans UMAP (8D)"),
    ]
    for match_key, alg, color, ls, marker, label in series_cfg:
        pts = [
            r
            for r in exps
            if r["algorithm"] == alg
            and r["k"] <= 12
            and (r["feature_set"] == match_key or r["representation"].startswith(match_key))
        ]
        pts.sort(key=lambda r: r["k"])
        ax1.plot(
            [p["k"] for p in pts],
            [p["temporal_r2_mean"] for p in pts],
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=4.5,
            linewidth=1.6 if match_key == "Scaled (38D)" else 1.25,
            label=label,
        )
    ax1.set_xticks([4, 6, 8, 10, 12])
    ax1.set_xlabel("Jumlah segmen (K)")
    ax1.set_ylabel("Temporal R² (hari 541–630)")
    ax1.set_title("Separasi 90 Hari Lintas Representasi", fontsize=9.0)
    ax1.set_ylim(0.13, 0.335)
    apply_comma_axis(ax1, axis="y", decimals=2)
    ax1.legend(loc="lower right", fontsize=7.3)

    # Panel kanan: Silhouette vs Temporal R2 (menunjukkan titik buta Silhouette).
    alg_colors = {
        "MiniBatchKMeans": PALETTE["neutral"],
        "KMeans": PALETTE["primary"],
        "GaussianMixture": PALETTE["warning"],
        "Birch+Ward": PALETTE["secondary"],
    }
    for r in exps:
        if r["k"] > 12:
            continue
        is_umap = r["representation"].startswith("UMAP")
        c = PALETTE["accent"] if is_umap else alg_colors[r["algorithm"]]
        mk = "D" if is_umap else ("o" if r["algorithm"] == "KMeans" else "s")
        ax2.scatter(
            r["silhouette"],
            r["temporal_r2_mean"],
            color=c,
            marker=mk,
            s=34 if r["experiment"] != exp_summary["selected_model"] else 75,
            edgecolors="black" if r["experiment"] == exp_summary["selected_model"] else "white",
            linewidths=0.9 if r["experiment"] == exp_summary["selected_model"] else 0.4,
            alpha=0.9,
        )

    sel = next(r for r in exps if r["experiment"] == exp_summary["selected_model"])
    rfm4 = next(r for r in exps if r["experiment"] == "RFM MiniBatchKMeans (K=4)")
    um10 = next(r for r in exps if r["experiment"] == "KMeans UMAP (8D) (K=10)")
    ax2.annotate(
        "Terpilih\n(Scaled K=12)",
        xy=(sel["silhouette"], sel["temporal_r2_mean"]),
        xytext=(sel["silhouette"] + 0.05, sel["temporal_r2_mean"] - 0.015),
        fontsize=7.1,
        fontweight="bold",
        color=PALETTE["primary"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["primary"], "lw": 0.8},
    )
    ax2.annotate(
        "UMAP K=10\n(Sil tinggi, R² turun)",
        xy=(um10["silhouette"], um10["temporal_r2_mean"]),
        xytext=(0.205, 0.198),
        fontsize=7.0,
        color="#7A4115",
        arrowprops={"arrowstyle": "->", "color": PALETTE["accent"], "lw": 0.8},
    )
    ax2.annotate(
        "RFM K=4",
        xy=(rfm4["silhouette"], rfm4["temporal_r2_mean"]),
        xytext=(rfm4["silhouette"] - 0.11, rfm4["temporal_r2_mean"] + 0.01),
        fontsize=7.0,
        color="#495057",
        arrowprops={"arrowstyle": "->", "color": PALETTE["neutral"], "lw": 0.8},
    )
    ax2.set_xlabel("Skor Silhouette (sampel 10.000 pelanggan)")
    ax2.set_ylabel("Temporal R² (hari 541–630)")
    ax2.set_title("Silhouette vs Separasi Masa Depan", fontsize=9.0)
    ax2.set_xlim(0.0, 0.49)
    ax2.set_ylim(0.13, 0.335)
    apply_comma_axis(ax2, axis="both", decimals=2)

    fig.tight_layout(w_pad=2.0)
    return save_figure(fig, output_path)


def _plot_temporal_validation_bars(
    val_seg_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Gambar figur dua panel: separasi jumlah pesanan dan belanja aktual hari 541–630 per segmen."""
    configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH_IN, 3.0))

    df_ord = val_seg_df.sort_values("mean_fut_orders", ascending=False).reset_index(drop=True)
    y = np.arange(len(df_ord))
    lbls = [f"S{int(r.seg_540)}" for r in df_ord.itertuples(index=False)]

    bars1 = ax1.barh(y, df_ord["mean_fut_orders"], color=PALETTE["primary"], height=0.65)
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls)
    ax1.invert_yaxis()
    ax1.set_xlabel("Rata-rata pesanan aktual (hari 541–630)")
    ax1.set_title("Pesanan 90 Hari Mendatang per Segmen", fontsize=9.0)
    ax1.set_xlim(0, df_ord["mean_fut_orders"].max() * 1.22)
    apply_comma_axis(ax1, axis="x", decimals=0)
    for bar, v in zip(bars1, df_ord["mean_fut_orders"], strict=True):
        ax1.text(
            v + 0.15,
            bar.get_y() + bar.get_height() / 2.0,
            format_id_number(v, 2),
            va="center",
            fontsize=7.0,
        )

    spend_m = df_ord["mean_fut_spend_rp"] / 1e6
    bars2 = ax2.barh(y, spend_m, color=PALETTE["secondary"], height=0.65)
    ax2.set_yticks(y)
    ax2.set_yticklabels(lbls)
    ax2.invert_yaxis()
    ax2.set_xlabel("Rata-rata belanja aktual (juta Rp, hari 541–630)")
    ax2.set_title("Belanja 90 Hari Mendatang per Segmen", fontsize=9.0)
    ax2.set_xlim(0, spend_m.max() * 1.24)
    apply_comma_axis(ax2, axis="x", decimals=1)
    for bar, v in zip(bars2, spend_m, strict=True):
        ax2.text(
            v + 0.04,
            bar.get_y() + bar.get_height() / 2.0,
            format_id_number(v, 2),
            va="center",
            fontsize=7.0,
        )

    fig.tight_layout(w_pad=1.8)
    return save_figure(fig, output_path)


def _plot_segment_profiles_heatmap(
    profiles_df: pd.DataFrame,
    rfm_pair: dict[str, Any],
    output_path: Path,
) -> Path:
    """Gambar peta panas (*heatmap*) z-score perilaku 12 segmen hari 630."""
    configure_plot_style()
    cols = [
        ("mean_orders_last_90d", "Pesanan\n90h"),
        ("median_monetary_m", "Belanja\ntotal"),
        ("median_recency", "Recency\n(hari)"),
        ("mean_voucher_rate", "Rasio\nvoucher"),
        ("mean_n_categories", "Jumlah\nkategori"),
        ("mean_browse_per_30d", "Browsing\n/30h"),
        ("mean_aov_k", "AOV\n(Rp)"),
        ("mean_low_star_rate", "Ulasan\n<=2*"),
    ]
    mat = profiles_df[[c for c, _ in cols]].to_numpy(dtype=np.float64)
    z = (mat - mat.mean(axis=0)) / np.where(mat.std(axis=0) > 0, mat.std(axis=0), 1.0)
    z = np.clip(z, -2.2, 2.2)

    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 3.8))
    im = ax.imshow(z, cmap="RdBu_r", vmin=-2.2, vmax=2.2, aspect="auto")

    pair_ids = {rfm_pair["cluster_a"], rfm_pair["cluster_b"]}
    y_labels = [
        f"S{int(r.cluster)} {r.segment_name} ({format_id_number(r.share_pct, 1)}%)"
        + (" *" if int(r.cluster) in pair_ids else "")
        for r in profiles_df.itertuples(index=False)
    ]
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=7.3)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([lbl for _, lbl in cols], fontsize=7.6)
    ax.grid(False)
    ax.set_title("Profil Relatif 12 Segmen Hari 630 (* = pasangan mirip-RFM)", fontsize=9.2)

    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            val = z[i, j]
            txt_color = "white" if abs(val) > 1.25 else "#222222"
            ax.text(
                j,
                i,
                format_id_number(val, 1),
                ha="center",
                va="center",
                fontsize=6.6,
                color=txt_color,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Skor-z relatif antar-segmen", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.3)
    fig.tight_layout()
    return save_figure(fig, output_path)


def build_profiles_and_recommendations(
    df_540: pd.DataFrame,
    labels_540: np.ndarray,
    fut_outcomes: pd.DataFrame,
    df_630: pd.DataFrame,
    labels_630: np.ndarray,
    exp_summary: dict[str, Any],
) -> dict[str, Any]:
    """Susun profil lengkap 12 segmen hari 630, validasi 541–630, pasangan mirip-RFM, dan desain RCT."""
    # Ringkasan validasi temporal per segmen hari 1-540 -> perilaku aktual 541-630.
    val_seg_df = (
        pd.DataFrame(
            {
                "seg_540": labels_540,
                "orders_90d": fut_outcomes["orders_90d"].to_numpy(dtype=np.float64),
                "paid_rp_90d": fut_outcomes["paid_rp_90d"].to_numpy(dtype=np.float64),
                "active_days_90d": fut_outcomes["active_days_90d"].to_numpy(dtype=np.float64),
            }
        )
        .groupby("seg_540", as_index=False)
        .agg(
            n_customers=("orders_90d", "size"),
            active_rate_90d=("orders_90d", lambda s: float((s > 0).mean())),
            mean_fut_orders=("orders_90d", "mean"),
            mean_fut_spend_rp=("paid_rp_90d", "mean"),
            mean_fut_active_days=("active_days_90d", "mean"),
        )
        .sort_values("mean_fut_orders", ascending=False)
        .reset_index(drop=True)
    )
    save_report_table(val_seg_df, "segmentasi_temporal_val_segments")

    # Statistik populasi hari 630 untuk membandingkan 2 angka pembeda per segmen.
    pop = {
        "median_recency": float(df_630["rfm_recency"].median()),
        "median_frequency": float(df_630["rfm_frequency"].median()),
        "median_monetary_m": float(df_630["rfm_monetary"].median() / 1e6),
        "mean_orders_last_90d": float(df_630["orders_last_90d"].mean()),
        "mean_voucher_rate": float(df_630["voucher_order_rate"].mean()),
        "mean_n_categories": float(df_630["n_distinct_categories"].mean()),
        "mean_browse_per_30d": float(df_630["browse_events_per_30d"].mean()),
        "mean_aov_k": float(df_630["avg_order_value"].mean() / 1e3),
        "mean_low_star_rate": float(df_630["low_star_rate"].mean()),
        "mean_trend_90d": float(df_630["order_trend_90d_ratio"].mean()),
        "notifications_on_rate": float(df_630["notifications_on"].mean()),
    }

    prof_df = (
        df_630.assign(cluster=labels_630)
        .groupby("cluster", as_index=False)
        .agg(
            n_customers=("customer_id", "size"),
            has_order_rate=("has_order", "mean"),
            has_browse_rate=("has_browse", "mean"),
            median_tenure=("tenure_days", "median"),
            median_recency=("rfm_recency", "median"),
            median_frequency=("rfm_frequency", "median"),
            median_monetary_m=("rfm_monetary", lambda s: float(s.median() / 1e6)),
            mean_orders_last_90d=("orders_last_90d", "mean"),
            mean_spend_last_90d_k=("spend_last_90d", lambda s: float(s.mean() / 1e3)),
            mean_trend_90d=("order_trend_90d_ratio", "mean"),
            mean_voucher_rate=("voucher_order_rate", "mean"),
            mean_n_categories=("n_distinct_categories", "mean"),
            mean_browse_per_30d=("browse_events_per_30d", "mean"),
            mean_aov_k=("avg_order_value", lambda s: float(s.mean() / 1e3)),
            mean_low_star_rate=("low_star_rate", "mean"),
            notifications_on_rate=("notifications_on", "mean"),
        )
        .sort_values("cluster")
        .reset_index(drop=True)
    )
    prof_df["share_pct"] = 100.0 * prof_df["n_customers"] / float(len(df_630))

    # Pastikan nama unik apabila dua segmen jatuh ke pola serupa.
    names: list[str] = []
    actions: list[str] = []
    kpis: list[str] = []
    guardrails: list[str] = []
    rationales: list[str] = []
    seen_names: dict[str, int] = {}
    for _, r in prof_df.iterrows():
        info = _assign_persona_and_action(r, pop)
        base_name = info["name"]
        seen_names[base_name] = seen_names.get(base_name, 0) + 1
        final_name = (
            base_name if seen_names[base_name] == 1 else f"{base_name} ({seen_names[base_name]})"
        )
        names.append(final_name)
        actions.append(info["action"])
        kpis.append(info["kpi"])
        guardrails.append(info["guardrail"])
        rationales.append(info["rationale"])

    prof_df["segment_name"] = names
    prof_df["action"] = actions
    prof_df["kpi"] = kpis
    prof_df["guardrail"] = guardrails
    prof_df["rationale"] = rationales

    # Desain eksperimen RCT terstratifikasi (80% perlakuan / 20% kontrol per segmen selama 90 hari).
    prof_df["rct_treatment_n"] = (prof_df["n_customers"] * 0.80).round().astype(int)
    prof_df["rct_control_n"] = prof_df["n_customers"] - prof_df["rct_treatment_n"]

    rfm_pair = _find_rfm_similar_pair(prof_df)
    save_report_table(prof_df, "segmentasi_profiles_day630")

    fig_rep = _plot_representation_and_metric_tradeoff(
        exp_summary, FIGURES_DIR / "segmentasi_representation_k.png"
    )
    fig_val = _plot_temporal_validation_bars(
        val_seg_df, FIGURES_DIR / "segmentasi_temporal_validation.png"
    )
    fig_heat = _plot_segment_profiles_heatmap(
        prof_df, rfm_pair, FIGURES_DIR / "segmentasi_profiles_heatmap.png"
    )

    action_summary = (
        prof_df.groupby("action", as_index=False)
        .agg(n_segments=("cluster", "size"), total_customers=("n_customers", "sum"))
        .assign(share_pct=lambda d: 100.0 * d["total_customers"] / float(len(df_630)))
    )
    save_report_table(action_summary, "segmentasi_action_summary")

    result = {
        "population_benchmarks_day630": pop,
        "action_summary": action_summary.to_dict(orient="records"),
        "rfm_similar_pair": rfm_pair,
        "rct_design": {
            "method": "Randomized Controlled Trial (RCT) terstratifikasi per segmen selama 90 hari",
            "allocation": "80% kelompok perlakuan / 20% kelompok kontrol (holdout tanpa intervensi)",
            "randomization_unit": "customer_id (deterministik dengan salt kampanye)",
            "evaluation": "Selisih inkremental (uplift) pesanan, GMV bersih pascadiskon, dan opt-out antar-kelompok",
        },
        "profiles": prof_df.to_dict(orient="records"),
        "figures": [
            str(fig_rep.relative_to(RESULTS_DIR.parent)),
            str(fig_val.relative_to(RESULTS_DIR.parent)),
            str(fig_heat.relative_to(RESULTS_DIR.parent)),
        ],
    }
    write_json(result, RESULTS_DIR / "segmentasi_profiles.json")
    return result
