"""
generate_plots.py
=================
4. Aşama — Yayın Kalitesinde Grafikler (300 DPI PNG).

results/figures/ dizinine şu 3 temiz grafiği üretir:
1. ablation_comparison.png : both_cold üzerinde One-Hot ID vs Sadece RDKit vs
   Sadece Tahoe-100M vs Model v3 (Multi-Modal + Etkileşim) Pearson r ve RMSE kıyası.
2. orthogonality_synergy.png : Test setinde cos_sim değerine karşı gerçek
   Synergy_ZIP dağılımı ve yolak rejimlerine göre güçlü sinerji oranı.
3. feature_importance.png : Model v3 LightGBM modelinde en belirleyici ilk 15
   öznitelik ve öznitelik ailelerinin toplam Gain payı (%).
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch


# Temiz akademik stil ve renk-körlüğüne uyumlu palet
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
plt.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "grid.alpha": 0.3,
        "font.family": "sans-serif",
    }
)


FAMILY_COLORS = {
    "Mekanistik Etkileşim": "#D55E00",
    "Tahoe-100M SVD": "#0072B2",
    "RDKit Kimya": "#009E73",
    "Hücre Bağlamı": "#CC79A7",
}


def plot_ablation_comparison(
    ablation_csv: str = "./results/ablation_both_cold_summary.csv",
    out_path: str = "./results/figures/ablation_comparison.png",
) -> None:
    df = pd.read_csv(ablation_csv)
    model_order = [
        "One-Hot ID\n(Kontrol)",
        "Yalnızca Tahoe-100M\n(Biyoloji)",
        "Yalnızca RDKit\n(Kimya)",
        "Model v3 Multi-Modal\n(+ Etkileşim)",
    ]
    colors = ["#8C8C8C", "#56B4E9", "#009E73", "#D55E00"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), sharex=True)
    fig.suptitle(
        "Katı Çift Yönlü Bölme (both_cold) Ablation Karşılaştırması — 5-Fold Drug-Group CV (17 Ortak Hücre Hattı)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    panels = [
        (0, 0, "CSS", "pearson_mean", "pearson_std", "CSS — Pearson Korelasyonu (r ↑)", "{:.3f}"),
        (0, 1, "Synergy_ZIP", "pearson_mean", "pearson_std", "Synergy_ZIP — Pearson Korelasyonu (r ↑)", "{:.3f}"),
        (1, 0, "CSS", "rmse_mean", "rmse_std", "CSS — Hata (RMSE ↓)", "{:.2f}"),
        (1, 1, "Synergy_ZIP", "rmse_mean", "rmse_std", "Synergy_ZIP — Hata (RMSE ↓)", "{:.2f}"),
    ]

    x = np.arange(len(model_order))
    n_folds = 5.0

    for r_idx, c_idx, target, m_col, s_col, title, fmt in panels:
        ax = axes[r_idx, c_idx]
        sub = df[df["target"] == target].set_index("model_short").reindex(model_order)
        vals = sub[m_col].to_numpy(dtype=float)
        # 5-fold CV için SEM = std / sqrt(5)
        errs = sub[s_col].to_numpy(dtype=float) / np.sqrt(n_folds)

        bars = ax.bar(
            x,
            vals,
            yerr=errs,
            capsize=4,
            width=0.58,
            color=colors,
            edgecolor="#222222",
            linewidth=0.8,
            error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
            zorder=3,
        )

        # En iyi çubuğu vurgula
        best_i = int(np.argmax(vals)) if "pearson" in m_col else int(np.argmin(vals))
        bars[best_i].set_linewidth(1.8)

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(model_order, fontsize=9.8)
        ax.grid(axis="x", visible=False)

        if "rmse" in m_col:
            ymin = min(vals - errs) * 0.90
            ymax = max(vals + errs) * 1.07
            ax.set_ylim(ymin, ymax)
            ax.set_ylabel("RMSE (Düşük = Daha İyi)", fontsize=10)
        else:
            ymin = min(0.0, min(vals - errs) - 0.04)
            ymax = max(vals + errs) * 1.22
            ax.set_ylim(ymin, ymax)
            ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8, zorder=2)
            ax.set_ylabel("Pearson r (Yüksek = Daha İyi)", fontsize=10)

        span = ymax - ymin
        for i, (v, e) in enumerate(zip(vals, errs)):
            offset = e + span * 0.025
            ax.text(
                i,
                v + offset,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold" if i == best_i else "normal",
                color="#111111",
            )

    fig.text(
        0.5,
        0.012,
        "Not: Çubuklar 5-Fold Drug-Group CV ortalamasını, hata çubukları standart hatayı (± SEM, n=5) göstermektedir. Tüm modellerde test ilaçları eğitimde sıfır kez görülmüştür.",
        ha="center",
        fontsize=9.2,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_orthogonality_synergy(
    oof_parquet: str = "./data/model_v3_oof_predictions.parquet",
    out_path: str = "./results/figures/orthogonality_synergy.png",
) -> None:
    oof = pd.read_parquet(oof_parquet)
    # Gerçek bağlam imzasına sahip benzersiz test üçlüleri üzerinde analiz
    ctx_oof = oof[oof["both_has_ctx"]].copy()
    agg = (
        ctx_oof.groupby(["Drug1_ID", "Drug2_ID", "Cell_Line_ID", "regime"], as_index=False)
        .agg(
            actual_ZIP=("Synergy_ZIP", "mean"),
            pred_ZIP=("pred_Synergy_ZIP", "mean"),
            cos_sim=("cos_sim", "mean"),
            opp_sign_ratio=("opp_sign_ratio", "mean"),
        )
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.8), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.suptitle(
        "Mekanistik Yolak Ortogonalliği ve İlaç Sinerjisi İlişkisi (Tahoe-100M Test Seti)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    # Sol Panel: cos_sim vs actual Synergy_ZIP + binned ortalama eğrisi
    x_vals = agg["cos_sim"].to_numpy()
    y_vals = agg["actual_ZIP"].to_numpy()

    ax1.axvspan(-0.15, 0.15, color="#009E73", alpha=0.10, zorder=1, label="Ortogonal Bölge (|cos_sim| ≤ 0.15)")
    ax1.axhline(5.0, color="#D55E00", linestyle="--", linewidth=1.0, zorder=2, label="Güçlü Sinerji Eşiği (ZIP = 5)")
    ax1.axhline(0.0, color="#777777", linestyle=":", linewidth=0.8, zorder=2)

    normal_mask = y_vals <= 10.0
    high_mask = y_vals > 10.0
    ax1.scatter(
        x_vals[normal_mask],
        y_vals[normal_mask],
        s=14,
        alpha=0.25,
        color="#4C72B0",
        edgecolors="none",
        zorder=3,
        label=f"Test Çiftleri (n={len(agg):,})",
    )
    ax1.scatter(
        x_vals[high_mask],
        y_vals[high_mask],
        s=28,
        alpha=0.75,
        color="#D55E00",
        edgecolors="#222222",
        linewidths=0.4,
        zorder=4,
        label=f"Yüksek Sinerji (ZIP > 10, n={int(high_mask.sum())})",
    )

    # Dilimlenmiş ortalama eğrisi
    bins = np.linspace(max(-0.55, float(np.quantile(x_vals, 0.01))), min(0.85, float(np.quantile(x_vals, 0.99))), 14)
    bin_idx = np.digitize(x_vals, bins)
    bx, by, berr = [], [], []
    for b in range(1, len(bins)):
        m = bin_idx == b
        if np.sum(m) >= 15:
            bx.append(float(np.mean(x_vals[m])))
            by.append(float(np.mean(y_vals[m])))
            berr.append(float(np.std(y_vals[m]) / np.sqrt(np.sum(m))))
    if bx:
        ax1.errorbar(
            bx,
            by,
            yerr=berr,
            color="#111111",
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            capsize=2.5,
            zorder=5,
            label="Dilimlenmiş Ortalama (± SEM)",
        )

    # Öne çıkan gerçek sinerjik örnekleri işaretle (çakışmasız farklı konumlarda)
    pick_specs = [
        ("VISMODEGIB", "PACLITAXEL", "LOX IMVI", (-175, 22)),
        ("VANDETANIB", "PACLITAXEL", "HS 578T", (-185, -18)),
        ("VISMODEGIB", "PACLITAXEL", "HT29", (45, 22)),
    ]
    for d1, d2, cell, (ox, oy) in pick_specs:
        m_row = agg[(agg["Drug1_ID"] == d1) & (agg["Drug2_ID"] == d2) & (agg["Cell_Line_ID"] == cell)]
        if m_row.empty:
            continue
        hrow = m_row.iloc[0]
        lbl = f"{hrow['Drug1_ID'].title()} + {hrow['Drug2_ID'].title()}\n({hrow['Cell_Line_ID']}, ZIP={hrow['actual_ZIP']:.1f})"
        ax1.annotate(
            lbl,
            xy=(hrow["cos_sim"], hrow["actual_ZIP"]),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF9EE", ec="#D55E00", lw=0.8, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9, connectionstyle="arc3,rad=0.08"),
            zorder=6,
        )

    ax1.set_xlim(-0.55, 0.85)
    ax1.set_ylim(-25, max(28, float(np.max(y_vals)) + 4))
    ax1.set_xlabel("Transkriptomik Pertürbasyon Kosinüs Benzerliği — cos_sim(v1, v2)", fontsize=10.5)
    ax1.set_ylabel("Gerçekleşen Sinerji Skoru (Synergy_ZIP)", fontsize=10.5)
    ax1.set_title("A) Yolak Benzerliği vs. Gerçekleşen Sinerji", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True, framealpha=0.92)

    # Sağ Panel: Rejimlere göre güçlü sinerji oranı (ZIP > 5 ve ZIP > 10)
    def assign_regime(c: float) -> str:
        if c < 0.0:
            return "Zıt Yolak\n(cos < 0.0)"
        if c <= 0.15:
            return "Ortogonal Yolak\n(0 ≤ cos ≤ 0.15)"
        return "Çakışan Yolak\n(cos > 0.15)"

    agg["path_regime"] = agg["cos_sim"].map(assign_regime)
    reg_order = ["Zıt Yolak\n(cos < 0.0)", "Ortogonal Yolak\n(0 ≤ cos ≤ 0.15)", "Çakışan Yolak\n(cos > 0.15)"]
    stats_rows = []
    for reg in reg_order:
        part = agg[agg["path_regime"] == reg]
        n_reg = len(part)
        rate5 = 100.0 * float(np.mean(part["actual_ZIP"] > 5.0)) if n_reg else 0.0
        rate10 = 100.0 * float(np.mean(part["actual_ZIP"] > 10.0)) if n_reg else 0.0
        stats_rows.append({"regime": reg, "n": n_reg, "rate5": rate5, "rate10": rate10})
    st_df = pd.DataFrame(stats_rows)

    rx = np.arange(len(reg_order))
    w_bar = 0.36
    b1 = ax2.bar(rx - w_bar / 2, st_df["rate5"], width=w_bar, color="#009E73", edgecolor="#222222", label="ZIP > 5.0 (%)")
    b2 = ax2.bar(rx + w_bar / 2, st_df["rate10"], width=w_bar, color="#D55E00", edgecolor="#222222", label="ZIP > 10.0 (%)")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.35,
            f"%{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    ax2.set_xticks(rx)
    ax2.set_xticklabels([f"{r}\n(n={n:,})" for r, n in zip(st_df["regime"], st_df["n"])], fontsize=9.2)
    ax2.set_ylim(0, max(st_df["rate5"].max(), 5.0) * 1.28)
    ax2.set_ylabel("Güçlü Sinerjik Çift Oranı (%)", fontsize=10.5)
    ax2.set_title("B) Yolak Rejimlerine Göre Sinerji Zenginleşmesi", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right", fontsize=8.8, frameon=True)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    imp_csv: str = "./data/model_v3_feature_importance.csv",
    out_path: str = "./results/figures/feature_importance.png",
) -> None:
    df = pd.read_csv(imp_csv).sort_values("gain_mean", ascending=False).reset_index(drop=True)
    top15 = df.head(15).iloc[::-1].reset_index(drop=True)

    total_gain = float(df["gain_mean"].sum())
    fam_share = (
        df.groupby("family", as_index=False)["gain_mean"]
        .sum()
        .assign(pct=lambda d: 100.0 * d["gain_mean"] / max(total_gain, 1e-8))
        .sort_values("pct", ascending=True)
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 6.4), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.suptitle(
        "Model v3 (LightGBM) Öznitelik Önem Analizi — 5-Fold Ortalama Gain (Synergy_ZIP)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Sol Panel: İlk 15 öznitelik
    y_pos = np.arange(len(top15))
    bar_colors = [FAMILY_COLORS.get(f, "#666666") for f in top15["family"]]
    errs = top15["gain_std"].fillna(0.0).to_numpy() / np.sqrt(5.0)

    ax1.barh(
        y_pos,
        top15["gain_mean"],
        xerr=errs,
        capsize=3,
        color=bar_colors,
        edgecolor="#222222",
        linewidth=0.7,
        error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        zorder=3,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top15["feature"], fontsize=9.3)
    ax1.set_xlabel("Ortalama Bölünme Kazancı (LightGBM Gain ± SEM)", fontsize=10.2)
    ax1.set_title("A) En Belirleyici İlk 15 Öznitelik", fontsize=11.2, fontweight="bold")
    ax1.grid(axis="y", visible=False)
    ax1.set_xlim(0, float((top15["gain_mean"] + errs).max()) * 1.14)

    legend_handles = [
        Patch(facecolor=col, edgecolor="#222222", label=fam)
        for fam, col in FAMILY_COLORS.items()
        if fam in set(top15["family"]) or fam in set(fam_share["family"])
    ]
    ax1.legend(handles=legend_handles, loc="lower right", fontsize=8.8, frameon=True, title="Öznitelik Ailesi")

    # Sağ Panel: Öznitelik ailelerinin toplam kümülatif Gain payı (%)
    fy = np.arange(len(fam_share))
    f_colors = [FAMILY_COLORS.get(f, "#666666") for f in fam_share["family"]]
    bars_f = ax2.barh(
        fy,
        fam_share["pct"],
        height=0.55,
        color=f_colors,
        edgecolor="#222222",
        linewidth=0.8,
        zorder=3,
    )
    ax2.set_yticks(fy)
    ax2.set_yticklabels(fam_share["family"], fontsize=10)
    ax2.set_xlabel("Toplam Model Kazancı Payı (%)", fontsize=10.2)
    ax2.set_title("B) Öznitelik Ailelerinin Kümülatif Ağırlığı", fontsize=11.2, fontweight="bold")
    ax2.grid(axis="y", visible=False)
    ax2.set_xlim(0, max(108.0, float(fam_share["pct"].max()) * 1.28))

    # Her ailedeki öznitelik sayısını da yaz
    fam_counts = df.groupby("family").size().to_dict()
    for bar, fam, pct in zip(bars_f, fam_share["family"], fam_share["pct"]):
        cnt = fam_counts.get(fam, 0)
        ax2.text(
            pct + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"%{pct:.1f} ({cnt} öz.)",
            va="center",
            ha="left",
            fontsize=9.3,
            fontweight="bold",
        )

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs("./results/figures", exist_ok=True)
    plot_ablation_comparison()
    print("[Grafik 1/3] Kaydedildi: ./results/figures/ablation_comparison.png")
    plot_orthogonality_synergy()
    print("[Grafik 2/3] Kaydedildi: ./results/figures/orthogonality_synergy.png")
    plot_feature_importance()
    print("[Grafik 3/3] Kaydedildi: ./results/figures/feature_importance.png")


if __name__ == "__main__":
    main()
