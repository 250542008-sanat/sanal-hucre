import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

# Verileri yükle
top50 = pd.read_csv("results/sequential_traps_top50.csv")
df_mat = pd.read_parquet("data/tahoe_cancer_genes_all_drugs.parquet").fillna(0.0)

PATHWAY_MAP = {
    "TWIST1": "EMT", "SNAI2": "EMT", "ABCB1": "Ilac Pompasi", "BAK1": "Apoptoz",
    "AXIN2": "Wnt", "IL6": "Inflamasyon", "CCN2": "Hippo", "SPRY4": "MAPK-Feedback",
    "ERBB3": "RTK/HER3", "NOTCH1": "Notch", "ETV4": "MAPK-Hedef", "AURKB": "Mitoz",
    "MMP9": "EMT", "SNAI1": "EMT", "SOX2": "Kok Hucre", "BCL2": "Apoptoz",
}

# --- GRAFİK 1: Asimetri Dağılımı (A -> B vs B -> A) ---
fig, ax = plt.subplots(figsize=(8.5, 6.0))
sc = ax.scatter(
    top50["rev_B_to_A"],
    top50["trap_A_to_B"],
    c=top50["closure_pct"],
    s=top50["asymmetry"] * 38,
    cmap="viridis",
    alpha=0.88,
    edgecolors="#1f2937",
    linewidths=0.7,
)

ax.axvline(0, color="#9ca3af", linestyle="--", linewidth=1)
ax.axhline(0, color="#9ca3af", linestyle="--", linewidth=1)
ax.axvspan(top50["rev_B_to_A"].min() - 0.15, 0, color="#fef2f2", alpha=0.35, zorder=0)

# Şampiyon ve en yüksek kapanma oranlı çifti etiketle
champ = top50.iloc[0]
best_close = top50.loc[top50["closure_pct"].idxmax()]

ax.annotate(
    f"1. Şampiyon:\n{champ['primer_A']} → {champ['finisher_B']}\n(Asimetri: +{champ['asymmetry']:.2f})",
    xy=(champ["rev_B_to_A"], champ["trap_A_to_B"]),
    xytext=(champ["rev_B_to_A"] + 0.18, champ["trap_A_to_B"] + 0.08),
    fontsize=8.5,
    fontweight="bold",
    color="#991b1b",
    arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.2),
)

if best_close.name != champ.name:
    ax.annotate(
        f"En Yüksek Kapanma (%{best_close['closure_pct']:.1f}):\n{best_close['primer_A']} → {best_close['finisher_B']}",
        xy=(best_close["rev_B_to_A"], best_close["trap_A_to_B"]),
        xytext=(best_close["rev_B_to_A"] - 0.55, best_close["trap_A_to_B"] + 0.06),
        fontsize=8.5,
        fontweight="bold",
        color="#065f46",
        arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.2),
    )

cbar = plt.colorbar(sc, ax=ax)
cbar.set_label("Kaçış Kapanma Oranı (%)", fontsize=9.5)
ax.set_xlabel("Ters Sıra Skoru (B → A)  [Negatif = Ters sırada çalışmıyor]", fontsize=10)
ax.set_ylabel("Doğru Sıra Tuzak Skoru (A → B)", fontsize=10)
ax.set_title("Sıralı Evrimsel Tuzak Asimetrisi (A549 | İlk 50 Aday, FDR < 0.001)", fontsize=11.5, fontweight="bold")
ax.grid(True, linestyle=":", alpha=0.5)
plt.tight_layout()
plt.savefig("results/figures/sequential_trap_asymmetry.png")
plt.close()

# --- GRAFİK 2: Şampiyon Çift İçin Bir-İki Yumruk Gen Tersine Çevirme ---
va = df_mat.loc[(champ["cell"], champ["primer_A"])]
vb = df_mat.loc[(champ["cell"], champ["finisher_B"])]

genes_df = pd.DataFrame({"A": va, "B": vb, "impact": -va * vb})
genes_df = genes_df[(genes_df["A"] > 0.5) & (genes_df["B"] < 0)].sort_values("impact", ascending=False).head(12)
genes_df = genes_df.iloc[::-1]  # En güçlü üstte görünsün

labels = [f"{g}  [{PATHWAY_MAP.get(g, 'Kanser')}]" for g in genes_df.index]
y = np.arange(len(labels))

fig, ax = plt.subplots(figsize=(9.5, 6.2))
ax.barh(y, genes_df["A"], height=0.65, color="#dc2626", alpha=0.88, label=f"1. Hamle (Açıyor): {champ['primer_A']}")
ax.barh(y, genes_df["B"], height=0.65, color="#2563eb", alpha=0.88, label=f"2. Hamle (Kapatıyor): {champ['finisher_B']}")
ax.axvline(0, color="#111827", linewidth=1.1)

for idx, (a_val, b_val) in enumerate(zip(genes_df["A"], genes_df["B"])):
    ax.text(a_val + 0.12, idx, f"+{a_val:.2f}", va="center", ha="left", fontsize=8, color="#991b1b", fontweight="bold")
    ax.text(b_val - 0.12, idx, f"{b_val:.2f}", va="center", ha="right", fontsize=8, color="#1e40af", fontweight="bold")

ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlim(genes_df["B"].min() - 1.1, genes_df["A"].max() + 1.1)
ax.set_xlabel("Gen İfadesi Değişimi (log2FoldChange)", fontsize=10)
ax.set_title(
    f"One-Two Punch Mekanizması: {champ['primer_A']} → {champ['finisher_B']} ({champ['cell'].upper()})",
    fontsize=11.5,
    fontweight="bold",
)
ax.legend(loc="lower right", frameon=True)
ax.grid(axis="x", linestyle=":", alpha=0.5)
plt.tight_layout()
plt.savefig("results/figures/one_two_punch_genes.png")
plt.close()

print("Grafikler oluşturuldu:")
print("  - results/figures/sequential_trap_asymmetry.png")
print("  - results/figures/one_two_punch_genes.png")