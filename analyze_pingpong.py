import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

PATHWAY_MAP = {
    "TWIST1": "EMT", "SNAI2": "EMT", "SNAI1": "EMT", "VIM": "EMT", "ZEB1": "EMT",
    "MMP2": "EMT", "MMP9": "EMT", "FN1": "EMT", "CDH2": "EMT", "CDH1": "EMT",
    "ABCB1": "IlacPompasi", "ABCG2": "IlacPompasi", "ABCC1": "IlacPompasi",
    "BCL2": "Apoptoz", "BCL2L1": "Apoptoz", "MCL1": "Apoptoz", "BAK1": "Apoptoz",
    "BAX": "Apoptoz", "BBC3": "Apoptoz", "PMAIP1": "Apoptoz", "BIRC5": "Apoptoz",
    "AXIN2": "Wnt", "CTNNB1": "Wnt", "IL6": "Inflamasyon", "CXCL8": "Inflamasyon",
    "STAT3": "JAK/STAT", "STAT1": "Interferon", "NFKB1": "NF-kB", "RELA": "NF-kB",
    "NFKBIA": "NF-kB", "TNFAIP3": "NF-kB", "SOCS3": "JAK/STAT",
    "EGFR": "RTK/EGFR", "ERBB2": "RTK/HER2", "ERBB3": "RTK/HER3", "MET": "RTK/MET",
    "AXL": "RTK/Direnc", "PIK3CA": "PI3K/AKT", "AKT1": "PI3K/AKT", "SGK1": "PI3K/Direnc",
    "NOTCH1": "Notch", "HES1": "Notch", "YAP1": "Hippo", "CCN2": "Hippo", "CCN1": "Hippo",
    "SOX2": "KokHucre", "CD44": "KokHucre", "ALDH1A1": "KokHucre",
    "HIF1A": "Hipoksi", "VEGFA": "Anjiyogenez", "LDHA": "Metabolizma", "SLC2A1": "Metabolizma",
    "HK2": "Metabolizma", "CD274": "PD-L1", "GPX4": "Ferroptoz", "SLC7A11": "Ferroptoz",
    "SQSTM1": "Otofaji", "DDIT3": "ER-Stresi", "ATF4": "ER-Stresi", "ATF3": "Stres",
    "HSPA5": "ER-Stresi", "XBP1": "ER-Stresi", "HMOX1": "OksidatifStres", "NQO1": "OksidatifStres",
    "SPRY4": "MAPK-Feedback", "DUSP4": "MAPK-Feedback", "DUSP6": "MAPK-Feedback",
    "ETV4": "MAPK-Hedef", "ETV5": "MAPK-Hedef", "FOS": "MAPK/AP1", "JUN": "MAPK/AP1",
    "EGR1": "MAPK/Erken", "AURKA": "Mitoz", "AURKB": "Mitoz", "PLK1": "Mitoz",
    "MYC": "Proliferasyon", "CCND1": "HucreDongusu", "CDKN1A": "p53/Dongu", "GADD45A": "DNA-Hasari",
    "SERPINE1": "TGF-beta", "TGFB1": "TGF-beta", "ID1": "Farklilasma", "ID2": "Farklilasma",
}

df_raw = pd.read_parquet("data/tahoe_cancer_genes_all_drugs.parquet").fillna(0.0)
if isinstance(df_raw.index, pd.MultiIndex):
    mask = df_raw.index.get_level_values(0).astype(str).str.lower() == "a549"
    df_raw = df_raw.loc[mask].droplevel(0)
df_raw = df_raw.groupby(level=0).mean()

target_pairs = [
    ("Belzutifan", "HI-TOPK-032", "pingpong_belzutifan_hitopk.png"),
    ("Belzutifan", "Ixazomib", "pingpong_belzutifan_ixazomib.png"),
    ("Adagrasib", "Belzutifan", "pingpong_adagrasib_belzutifan.png"),
]

md_lines = ["# Evrimsel Ping-Pong Döngüsü ($A \\leftrightarrow B$) Gen Mekanizma Raporu (A549)\n"]

def get_loop_genes(va, vb, top_n=8):
    ab = pd.DataFrame({"A": va, "B": vb, "impact": -va * vb})
    ab = ab[(ab["A"] > 0.4) & (ab["B"] < -0.2)].sort_values("impact", ascending=False).head(top_n)
    ba = pd.DataFrame({"A": va, "B": vb, "impact": -vb * va})
    ba = ba[(ba["B"] > 0.4) & (ba["A"] < -0.2)].sort_values("impact", ascending=False).head(top_n)
    return ab, ba

def plot_pingpong(da, db, ab, ba, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4))
    panels = [
        (axes[0], ab.iloc[::-1], "A", "B", f"1. Yön: {da} açıyor → {db} kapatıyor", "#dc2626", "#2563eb"),
        (axes[1], ba.iloc[::-1], "B", "A", f"2. Yön: {db} açıyor → {da} kapatıyor", "#ea580c", "#0d9488"),
    ]
    for ax, sub, col_open, col_close, title, c_open, c_close in panels:
        if len(sub) == 0:
            ax.text(0.5, 0.5, "Eşik üstü gen yok", ha="center", va="center")
            ax.set_title(title)
            continue
        labels = [f"{g} [{PATHWAY_MAP.get(g, 'Kanser')}]" for g in sub.index]
        y = np.arange(len(labels))
        ax.barh(y, sub[col_open], height=0.62, color=c_open, alpha=0.88, label=f"Açan ({da if col_open=='A' else db})")
        ax.barh(y, sub[col_close], height=0.62, color=c_close, alpha=0.88, label=f"Kapatan ({db if col_close=='B' else da})")
        ax.axvline(0, color="#111827", linewidth=1.0)
        for i, (vo, vc) in enumerate(zip(sub[col_open], sub[col_close])):
            ax.text(vo + 0.08, i, f"+{vo:.2f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color=c_open)
            ax.text(vc - 0.08, i, f"{vc:.2f}", va="center", ha="right", fontsize=7.8, fontweight="bold", color=c_close)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlim(sub[col_close].min() - 1.1, sub[col_open].max() + 1.1)
        ax.set_xlabel("log2FoldChange")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    fig.suptitle(f"Karşılıklı Evrimsel Kısır Döngü (Ping-Pong): {da} ↔ {db} (A549)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

generated_figs = []
for da, db, fname in target_pairs:
    if da not in df_raw.index or db not in df_raw.index:
        continue
    va, vb = df_raw.loc[da], df_raw.loc[db]
    ab, ba = get_loop_genes(va, vb, top_n=8)

    print(f"\n================ PING-PONG: [{da}] <---> [{db}] ================")
    print(f"  YÖN 1 ({da} açıyor -> {db} kapatıyor) | {len(ab)} kilit gen:")
    for g, r in ab.iterrows():
        print(f"    {g:8s} [{PATHWAY_MAP.get(g, 'Kanser'):14s}] | {da}: {r['A']:+5.2f}  --->  {db}: {r['B']:+5.2f}")
    print(f"  YÖN 2 ({db} açıyor -> {da} kapatıyor) | {len(ba)} kilit gen:")
    for g, r in ba.iterrows():
        print(f"    {g:8s} [{PATHWAY_MAP.get(g, 'Kanser'):14s}] | {db}: {r['B']:+5.2f}  --->  {da}: {r['A']:+5.2f}")

    fig_path = os.path.join("results/figures", fname)
    plot_pingpong(da, db, ab, ba, fig_path)
    generated_figs.append(fig_path)

    md_lines.append(f"## {da} $\\leftrightarrow$ {db}\n")
    md_lines.append(f"### Yön 1: `{da}` açıyor $\\rightarrow$ `{db}` kapatıyor\n")
    md_lines.append(f"| Gen | Yolak | {da} (LFC) | {db} (LFC) |\n|---|---|---:|---:|")
    for g, r in ab.iterrows():
        md_lines.append(f"| {g} | {PATHWAY_MAP.get(g, 'Kanser')} | {r['A']:+.2f} | {r['B']:+.2f} |")
    md_lines.append(f"\n### Yön 2: `{db}` açıyor $\\rightarrow$ `{da}` kapatıyor\n")
    md_lines.append(f"| Gen | Yolak | {db} (LFC) | {da} (LFC) |\n|---|---|---:|---:|")
    for g, r in ba.iterrows():
        md_lines.append(f"| {g} | {PATHWAY_MAP.get(g, 'Kanser')} | {r['B']:+.2f} | {r['A']:+.2f} |")
    md_lines.append(f"\n![{da} <-> {db}](figures/{fname})\n")

# Pan-kanser / sağlıklı doku (hTERT-HPNE) varlık kontrolü
if os.path.exists("data/tahoe_pancancer_genes.parquet"):
    df_pan = pd.read_parquet("data/tahoe_pancancer_genes.parquet").fillna(0.0)
    print("\n>>> PAN-KANSER / SAĞLIKLI DOKU (hTERT-HPNE) KONTROLÜ:")
    for drug_check in ["Belzutifan", "HI-TOPK-032", "Ixazomib", "Adagrasib"]:
        matches = df_pan.index[df_pan.index.get_level_values("drug") == drug_check].get_level_values("cell").unique().tolist()
        if matches:
            print(f"  {drug_check:12s} bulundu -> {', '.join(matches)}")

with open("results/pingpong_mechanism_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md_lines) + "\n")

print("\nRapor ve grafikler kaydedildi:")
for fp in generated_figs:
    print("  -", fp)