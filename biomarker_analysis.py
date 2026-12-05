import os
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

# CCLE / DepMap doğrulanmış sürücü mutasyon etiketleri (Tahoe-100M hatları)
GENOTYPES = {
    "MIA PaCa-2": ("KRAS", "KRAS G12C", "Pancreas"),
    "PANC-1":     ("KRAS", "KRAS G12D", "Pancreas"),
    "CFPAC-1":    ("KRAS", "KRAS G12V", "Pancreas"),
    "A549":       ("KRAS", "KRAS G12S", "Lung"),
    "SHP-77":     ("KRAS", "KRAS G12V", "Lung (SCLC)"),
    "SW480":      ("KRAS", "KRAS G12V", "Colon"),
    "LoVo":       ("KRAS", "KRAS G13D", "Colon"),
    "NCI-H460":   ("KRAS", "KRAS Q61H", "Lung"),
    "COLO 205":   ("BRAF", "BRAF V600E", "Colon"),
    "RKO":        ("BRAF", "BRAF V600E", "Colon"),
    "HT-29":      ("BRAF", "BRAF V600E", "Colon"),
    "SW1417":     ("BRAF", "BRAF V600E", "Colon"),
    "HS-578T":    ("HRAS/Other", "HRAS G12D", "Breast"),
    "KATO III":   ("FGFR2/Other", "FGFR2 amp", "Gastric"),
    "hTERT-HPNE": ("HEALTHY", "Non-malignant", "Healthy Pancreas"),
}

atlas = pd.read_csv("results/v2_pan50_atlas.csv")
atlas["driver_group"] = atlas["cell"].map(lambda c: GENOTYPES.get(c, ("Other", "Other", "Other"))[0])
atlas["mutation"] = atlas["cell"].map(lambda c: GENOTYPES.get(c, ("Other", "Other", "Other"))[1])
atlas["organ"] = atlas["cell"].map(lambda c: GENOTYPES.get(c, ("Other", "Other", "Other"))[2])

p1_name = "LY-2584702 -> PH-797804"
p2_name = "AZD-8055 -> Abemaciclib"

print("================ v2.0 BİYOBELİRTEÇ ANALİZİ: KRAS vs. BRAF V600E ================")
stats_summary = {}
for pname, target_grp, alt_grp in [
    (p1_name, "BRAF", "KRAS"),
    (p2_name, "KRAS", "BRAF"),
]:
    sub = atlas[atlas["pair"] == pname]
    g_t = sub[sub["driver_group"] == target_grp]["trap_AB"].values
    g_a = sub[sub["driver_group"] == alt_grp]["trap_AB"].values
    u_stat, p_val = mannwhitneyu(g_t, g_a, alternative="greater")
    stats_summary[pname] = (p_val, float(np.mean(g_t)), float(np.mean(g_a)), len(g_t), len(g_a))
    print(f"\n>>> [{pname}]")
    print(f"    {target_grp}-mutant (n={len(g_t)}): ort = {np.mean(g_t):+.3f} | {alt_grp}-mutant (n={len(g_a)}): ort = {np.mean(g_a):+.3f}")
    print(f"    Mann-Whitney U (tek yönlü {target_grp} > {alt_grp}): p = {p_val:.4f}")

# İki protokolün ortak olduğu hatlarda 2D Karar Haritası
piv = atlas.pivot_table(index="cell", columns="pair", values="trap_AB", aggfunc="mean").dropna()
piv["driver_group"] = piv.index.map(lambda c: GENOTYPES.get(c, ("Other", "Other", "Other"))[0])
piv["mutation"] = piv.index.map(lambda c: GENOTYPES.get(c, ("Other", "Other", "Other"))[1])
piv.to_csv("results/v2_biomarker_kras_braf.csv")

# Yayın Kalitesinde 3 Panelli Biyobelirteç Grafiği
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

# Panel A & B: Kutu + Nokta Karşılaştırması (KRAS vs BRAF vs Healthy)
for ax, pname, title_short in [
    (axes[0], p1_name, "A. LY-2584702 → PH-797804\n(BRAF V600E-Enriched Trap)"),
    (axes[1], p2_name, "B. AZD-8055 → Abemaciclib\n(KRAS-Enriched Trap)"),
]:
    sub = atlas[atlas["pair"] == pname]
    groups = ["BRAF", "KRAS", "HEALTHY"]
    labels = ["BRAF V600E\nMutant", "KRAS\nMutant", "Healthy\nhTERT-HPNE"]
    colors = ["#7c3aed", "#dc2626", "#0f766e"]

    for i, (g, col) in enumerate(zip(groups, colors)):
        vals = sub[sub["driver_group"] == g]["trap_AB"].values
        if len(vals) == 0:
            continue
        if len(vals) > 1:
            ax.boxplot(vals, positions=[i], widths=0.45, patch_artist=True,
                       boxprops=dict(facecolor=col, alpha=0.25, edgecolor=col, linewidth=1.4),
                       medianprops=dict(color=col, linewidth=2.0),
                       whiskerprops=dict(color=col), capprops=dict(color=col), showfliers=False)
        jitter = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else [0.0]
        ax.scatter(np.full(len(vals), i) + jitter, vals, color=col, s=55, zorder=5, edgecolors="#111827", linewidths=0.6)
        for xj, yv, cname in zip(np.full(len(vals), i) + jitter, vals, sub[sub["driver_group"] == g]["cell"].values):
            if g != "HEALTHY" and (yv == np.max(vals) or yv == np.min(vals)):
                ax.annotate(cname, (xj, yv), xytext=(5, 2), textcoords="offset points", fontsize=7.2, color="#1f2937")

    p_val = stats_summary[pname][0]
    ax.axhline(0, color="#111827", linewidth=0.8, linestyle="--")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Genome-Wide LFC Trap Score", fontsize=9.2, fontweight="bold")
    ax.set_title(f"{title_short}\nMann-Whitney p = {p_val:.4f}", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

# Panel C: 2D Precision Oncology Karar Haritası (Tamamlayıcı Zafiyet)
ax3 = axes[2]
col_map = {"KRAS": ("#dc2626", "o", "KRAS-mutant"), "BRAF": ("#7c3aed", "^", "BRAF V600E-mutant"),
           "HRAS/Other": ("#f59e0b", "s", "HRAS-mutant"), "HEALTHY": ("#0f766e", "D", "Healthy hTERT-HPNE")}

for grp, (col, mk, lbl) in col_map.items():
    s = piv[piv["driver_group"] == grp]
    if s.empty:
        continue
    ax3.scatter(s[p2_name], s[p1_name], c=col, marker=mk, s=85, edgecolors="#111827", linewidths=0.7, label=lbl, zorder=5)
    for cname, r in s.iterrows():
        ax3.annotate(cname, (r[p2_name], r[p1_name]), xytext=(5, 4), textcoords="offset points", fontsize=7.6, fontweight="bold", color=col)

ax3.axhline(0, color="#64748b", linestyle="--", linewidth=0.9)
ax3.axvline(0, color="#64748b", linestyle="--", linewidth=0.9)
ax3.set_xlabel("AZD-8055 → Abemaciclib Trap Score (KRAS Axis)", fontsize=9.0, fontweight="bold")
ax3.set_ylabel("LY-2584702 → PH-797804 Trap Score (BRAF/OXPHOS Axis)", fontsize=9.0, fontweight="bold")
ax3.set_title("C. Complementary Precision Oncology Map\n(KRAS vs. BRAF V600E Bifurcation)", fontsize=10.2, fontweight="bold")
ax3.legend(loc="upper right", fontsize=7.8)
ax3.grid(linestyle=":", alpha=0.45)

plt.tight_layout()
fig_path = "results/figures/v2_biomarker_kras_braf.png"
plt.savefig(fig_path, bbox_inches="tight", pad_inches=0.2)
plt.close()
print(f"\nGrafik kaydedildi: {fig_path}")
subprocess.run(["open", fig_path], check=False)