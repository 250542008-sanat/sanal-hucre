import os
import re
import time
from collections import defaultdict
import numpy as np
import pandas as pd
from datasets import load_dataset
from tdc.multi_pred import DrugSyn

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

PATHWAY_MAP = {
    "MCL1": "Apoptoz", "BCL2": "Apoptoz", "BCL2L1": "Apoptoz", "BAX": "Apoptoz",
    "BAK1": "Apoptoz", "BBC3": "Apoptoz", "PMAIP1": "Apoptoz", "BIRC5": "Apoptoz",
    "XIAP": "Apoptoz", "CASP3": "Apoptoz", "CASP8": "Apoptoz", "TP53": "Apoptoz/p53",
    "MDM2": "Apoptoz/p53", "CDKN1A": "HucreDongusu/p53", "GADD45A": "DNA-Hasari",
    "CDKN1B": "HucreDongusu", "CDKN2A": "HucreDongusu", "RB1": "HucreDongusu",
    "CCND1": "HucreDongusu", "CCNE1": "HucreDongusu", "CCNB1": "HucreDongusu",
    "CDK2": "HucreDongusu", "CDK4": "HucreDongusu", "CDK6": "HucreDongusu",
    "MYC": "MYC/Proliferasyon", "E2F1": "HucreDongusu", "MKI67": "Proliferasyon",
    "TOP2A": "Proliferasyon", "PCNA": "Proliferasyon", "AURKA": "Mitoz",
    "AURKB": "Mitoz", "PLK1": "Mitoz", "FOXM1": "HucreDongusu",
    "EGFR": "RTK/EGFR", "ERBB2": "RTK/HER2", "ERBB3": "RTK/HER3", "MET": "RTK/MET",
    "IGF1R": "RTK", "FGFR1": "RTK", "FGFR2": "RTK", "AXL": "RTK/Direnc",
    "KRAS": "MAPK", "NRAS": "MAPK", "BRAF": "MAPK", "MAP2K1": "MAPK",
    "MAPK1": "MAPK", "MAPK3": "MAPK", "DUSP4": "MAPK-Feedback", "DUSP6": "MAPK-Feedback",
    "SPRY2": "MAPK-Feedback", "SPRY4": "MAPK-Feedback", "FOS": "MAPK/AP1",
    "JUN": "MAPK/AP1", "EGR1": "MAPK/ErkenYanit", "ETV4": "MAPK-Hedef", "ETV5": "MAPK-Hedef",
    "PIK3CA": "PI3K/AKT", "AKT1": "PI3K/AKT", "AKT2": "PI3K/AKT", "MTOR": "mTOR",
    "PTEN": "PI3K/AKT", "TSC1": "mTOR", "TSC2": "mTOR", "FOXO3": "PI3K/Direnc",
    "RPS6KB1": "mTOR", "EIF4EBP1": "mTOR", "SGK1": "PI3K/Direnc",
    "STAT3": "JAK/STAT", "STAT1": "Interferon", "JAK1": "JAK/STAT", "JAK2": "JAK/STAT",
    "SOCS3": "JAK/STAT", "NFKB1": "NF-kB", "RELA": "NF-kB", "NFKBIA": "NF-kB",
    "TNFAIP3": "NF-kB", "IL6": "Inflamasyon", "CXCL8": "Inflamasyon",
    "IRF1": "Interferon", "ISG15": "Interferon", "IFIT1": "Interferon",
    "VEGFA": "Hipoksi/Anjiyogenez", "HIF1A": "Hipoksi", "LDHA": "Metabolizma",
    "SLC2A1": "Metabolizma", "HK2": "Metabolizma", "PKM": "Metabolizma",
    "NFE2L2": "OksidatifStres", "HMOX1": "OksidatifStres", "NQO1": "OksidatifStres",
    "GPX4": "Ferroptoz", "SLC7A11": "Ferroptoz/Direnc", "SOD2": "OksidatifStres",
    "TXNRD1": "OksidatifStres", "DDIT3": "ER-Stresi", "ATF4": "ER-Stresi",
    "ATF3": "StresYaniti", "HSPA5": "ER-Stresi", "XBP1": "ER-Stresi",
    "SQSTM1": "Otofaji", "MAP1LC3B": "Otofaji", "BECN1": "Otofaji",
    "VIM": "EMT", "CDH1": "EMT", "CDH2": "EMT", "SNAI1": "EMT", "SNAI2": "EMT",
    "ZEB1": "EMT", "TWIST1": "EMT", "FN1": "EMT", "MMP2": "EMT", "MMP9": "EMT",
    "ABCB1": "IlacPompasi", "ABCG2": "IlacPompasi", "ABCC1": "IlacPompasi",
    "ALDH1A1": "KokHucre/Direnc", "SOX2": "KokHucre", "CD44": "KokHucre",
    "NOTCH1": "Notch", "HES1": "Notch", "CTNNB1": "Wnt", "AXIN2": "Wnt",
    "YAP1": "Hippo/Direnc", "WWTR1": "Hippo/Direnc", "CCN2": "Hippo", "CCN1": "Hippo",
    "TGFB1": "TGF-beta", "SMAD3": "TGF-beta", "SERPINE1": "TGF-beta",
    "ID1": "Farklilasma", "ID2": "Farklilasma", "ID3": "Farklilasma",
    "BRCA1": "DNA-Onarimi", "BRCA2": "DNA-Onarimi", "RAD51": "DNA-Onarimi",
    "CHEK1": "DNA-Onarimi", "CHEK2": "DNA-Onarimi", "ATM": "DNA-Onarimi",
    "ATR": "DNA-Onarimi", "PARP1": "DNA-Onarimi", "CD274": "ImmunKacis/PDL1",
    "B2M": "AntijenSunumu", "HLA-A": "AntijenSunumu", "EPCAM": "Epitel",
}
TARGET_GENES = set(PATHWAY_MAP.keys())
MAX_SECONDS = 480  # 5 dakikalık Pan-Kanser akış taraması

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

print(f"1) Pan-Kanser Tahoe-100M akışı başlıyor (Tüm kanser hatları, {len(TARGET_GENES)} kanser geni, max {MAX_SECONDS} sn)...")
ds = load_dataset("tahoebio/Tahoe-100M", "pseudobulk_differential_expression", split="train", streaming=True).shuffle(seed=42, buffer_size=1000)

sums = defaultdict(float)
cnts = defaultdict(int)
cell_drugs = defaultdict(set)

t0 = time.time()
rows = 0
hits = 0

try:
    for row in ds:
        rows += 1
        gene = row.get("gene_name")
        if gene in TARGET_GENES:
            cell_raw = row.get("Cell_Name_Vevo")
            drug = str(row.get("drug", "")).strip()
            if cell_raw and drug and "dmso" not in drug.lower():
                lfc = row.get("log2FoldChange")
                if lfc is not None and np.isfinite(lfc):
                    cell = str(cell_raw).strip()
                    key = (cell, drug, gene)
                    sums[key] += float(lfc)
                    cnts[key] += 1
                    cell_drugs[cell].add(drug)
                    hits += 1
        if rows % 250000 == 0:
            el = time.time() - t0
            top_cells = sorted(((len(v), k) for k, v in cell_drugs.items()), reverse=True)[:5]
            summary_str = ", ".join(f"{c}:{n}" for n, c in top_cells)
            print(f"   [{el:5.1f}s] {rows:,} satır | Kayıt: {hits:,} | Kanser hattı: {len(cell_drugs)} | İlk 5: {summary_str}")
            if el >= MAX_SECONDS:
                print("   Zaman sınırına ulaşıldı, Pan-Kanser analizine geçiliyor...")
                break
except KeyboardInterrupt:
    print("\n   Erken durduruldu; toplanan tüm kanser hatlarıyla analize geçiliyor...")

if hits == 0:
    raise RuntimeError("Hiç kayıt yakalanamadı. İnternet bağlantısını kontrol edin.")

records = [{"cell": k[0], "drug": k[1], "gene": k[2], "lfc": sums[k] / cnts[k]} for k in sums]
df_mat = pd.DataFrame(records).pivot_table(index=["cell", "drug"], columns="gene", values="lfc")
df_mat.to_parquet("data/tahoe_pancancer_genes.parquet")

# En az 20 kanser geni ölçülmüş profilleri tut
df_mat = df_mat[df_mat.notna().sum(axis=1) >= 20].fillna(0.0)
cell_counts = df_mat.groupby(level="cell").size()
valid_cells = cell_counts[cell_counts >= 5].index.tolist()
df_mat = df_mat.loc[df_mat.index.get_level_values("cell").isin(valid_cells)]

print(f"\n2) Pan-Kanser matrisi hazır: {len(valid_cells)} kanser hattı, {len(df_mat)} (hücre x ilaç) profili, {df_mat.shape[1]} gen")
print("   Analiz edilen kanser hatları:", ", ".join(f"{c} ({cell_counts[c]})" for c in valid_cells))

print("3) DrugComb geçmişi yükleniyor (Sıfır Geçmiş filtresi)...")
dc = DrugSyn(name="DrugComb").get_data()
tested_pairs = {tuple(sorted((norm(d1), norm(d2)))) for d1, d2 in zip(dc["Drug1_ID"], dc["Drug2_ID"])}

df_centered = df_mat.groupby(level="cell").transform(lambda x: x - x.mean())

def cosine(v1, v2):
    d = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / d) if d > 1e-12 else 0.0

def dir_trap(va, vb, k=15):
    idx = np.argsort(va)[-k:]
    return -float(np.mean(va[idx] * vb[idx]))

def closure(ra, rb):
    op = ra > 0.5
    n_op = int(np.sum(op))
    if n_op == 0:
        return 0.0
    return 100.0 * int(np.sum(op & (rb < -0.15))) / n_op

K = 15
all_traps = []

print("4) Tüm kanser hatlarında Sıralı Evrimsel Tuzaklar (A -> B vs B -> A) taranıyor...")
for cell in valid_cells:
    mat_c = df_centered.xs(cell, level="cell")
    mat_r = df_mat.xs(cell, level="cell")
    drugs = mat_c.index.tolist()
    for i, da in enumerate(drugs):
        for j, db in enumerate(drugs):
            if i == j:
                continue
            na, nb = norm(da), norm(db)
            if na == nb or tuple(sorted((na, nb))) in tested_pairs:
                continue
            va, vb = mat_c.loc[da].values, mat_c.loc[db].values
            cos = cosine(va, vb)
            if cos > 0.20:
                continue
            s_ab = dir_trap(va, vb, k=K)
            s_ba = dir_trap(vb, va, k=K)
            asym = s_ab - s_ba
            if s_ab > 0.5 and asym > 0.25:
                all_traps.append({
                    "cell": cell, "primer_A": da, "finisher_B": db,
                    "trap_A_to_B": s_ab, "rev_B_to_A": s_ba, "asymmetry": asym,
                    "closure_pct": closure(mat_r.loc[da].values, mat_r.loc[db].values),
                    "cos_sim": cos, "rank_score": s_ab * (1.0 + asym)
                })

atlas_df = pd.DataFrame(all_traps).sort_values("rank_score", ascending=False).reset_index(drop=True)
atlas_df.to_csv("results/pancancer_trap_atlas.csv", index=False)
print(f"   Toplam keşfedilen asimetrik sıralı tuzak: {len(atlas_df):,}")

# Evrensel (Pan-Kanser) Tuzaklar: Birden fazla kanser hattında çalışanlar
pan_agg = (
    atlas_df.groupby(["primer_A", "finisher_B"])
    .agg(
        n_cells=("cell", "nunique"),
        cells=("cell", lambda x: ", ".join(sorted(set(x)))),
        mean_trap=("trap_A_to_B", "mean"),
        mean_asym=("asymmetry", "mean"),
        mean_closure=("closure_pct", "mean"),
    )
    .reset_index()
    .sort_values(["n_cells", "mean_asym"], ascending=[False, False])
)

print("\n================ PAN-KANSER SIRALI TUZAK ATLASI ================")
print(">>> HER KANSER HATTININ 1 NUMARALI TUZAĞI:")
best_per_cell = atlas_df.sort_values("rank_score", ascending=False).groupby("cell").first().reset_index()
print(best_per_cell[["cell", "primer_A", "finisher_B", "trap_A_to_B", "rev_B_to_A", "asymmetry", "closure_pct"]].to_string(index=False))

multi = pan_agg[pan_agg["n_cells"] >= 2]
print(f"\n>>> BİRDEN FAZLA KANSER HATTINDA ÇALIŞAN EVRENSEL TUZAK SAYISI: {len(multi)}")
if len(multi) > 0:
    print(multi.head(10).to_string(index=False))

md = [
    "# Pan-Kanser Sıralı Evrimsel Tuzak Atlası (One-Two Punch)\n",
    f"- Analiz edilen kanser hattı sayısı: **{len(valid_cells)}**",
    f"- Toplam keşfedilen asimetrik sıralı tuzak: **{len(atlas_df):,}**",
    f"- Birden fazla kanser hattında çalışan evrensel tuzak: **{len(multi)}**\n",
    "## Her Kanser Hattının 1 Numaralı Tuzağı\n",
    "| Kanser Hattı | 1. Hamle (Primer A) | 2. Hamle (Finisher B) | A→B Skoru | B→A Ters | Asimetri | Kapanma % |",
    "|---|---|---|---:|---:|---:|---:|",
]
for _, r in best_per_cell.iterrows():
    md.append(f"| {r['cell']} | {r['primer_A']} | {r['finisher_B']} | {r['trap_A_to_B']:.3f} | {r['rev_B_to_A']:.3f} | +{r['asymmetry']:.3f} | %{r['closure_pct']:.1f} |")

if len(multi) > 0:
    md.extend([
        "\n## Evrensel (Çoklu Kanser) Tuzaklar\n",
        "| 1. Hamle (A) | 2. Hamle (B) | Kanser Sayısı | Kanser Hatları | Ort. A→B | Ort. Asimetri | Ort. Kapanma % |",
        "|---|---|---:|---|---:|---:|---:|",
    ])
    for _, r in multi.head(15).iterrows():
        md.append(f"| {r['primer_A']} | {r['finisher_B']} | {r['n_cells']} | {r['cells']} | {r['mean_trap']:.3f} | +{r['mean_asym']:.3f} | %{r['mean_closure']:.1f} |")

with open("results/pancancer_trap_atlas.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")
print("\nAtlas raporu kaydedildi: results/pancancer_trap_atlas.md")