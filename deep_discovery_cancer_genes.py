import os
import re
import time
from collections import defaultdict
from itertools import combinations
import numpy as np
import pandas as pd
from datasets import load_dataset
from tdc.multi_pred import DrugSyn

os.makedirs("results", exist_ok=True)

# 1. Altın-Standart Kanser Sinyal & Direnç Gen Paneli (~150 protein-kodlayan gen)
PATHWAY_MAP = {
    # Apoptoz ve Hayatta Kalma
    "MCL1": "Apoptoz", "BCL2": "Apoptoz", "BCL2L1": "Apoptoz", "BAX": "Apoptoz",
    "BAK1": "Apoptoz", "BBC3": "Apoptoz", "PMAIP1": "Apoptoz", "BIRC5": "Apoptoz",
    "XIAP": "Apoptoz", "CASP3": "Apoptoz", "CASP8": "Apoptoz", "TP53": "Apoptoz/p53",
    "MDM2": "Apoptoz/p53", "CDKN1A": "HucreDongusu/p53", "GADD45A": "DNA-Hasari",
    # Hücre Döngüsü ve Proliferasyon
    "CDKN1B": "HucreDongusu", "CDKN2A": "HucreDongusu", "RB1": "HucreDongusu",
    "CCND1": "HucreDongusu", "CCNE1": "HucreDongusu", "CCNB1": "HucreDongusu",
    "CDK2": "HucreDongusu", "CDK4": "HucreDongusu", "CDK6": "HucreDongusu",
    "MYC": "MYC/Proliferasyon", "E2F1": "HucreDongusu", "MKI67": "Proliferasyon",
    "TOP2A": "Proliferasyon", "PCNA": "Proliferasyon", "AURKA": "Mitoz",
    "AURKB": "Mitoz", "PLK1": "Mitoz", "FOXM1": "HucreDongusu",
    # RTK / EGFR / MAPK / ERK
    "EGFR": "RTK/EGFR", "ERBB2": "RTK/HER2", "ERBB3": "RTK/HER3", "MET": "RTK/MET",
    "IGF1R": "RTK", "FGFR1": "RTK", "FGFR2": "RTK", "AXL": "RTK/Direnc",
    "KRAS": "MAPK", "NRAS": "MAPK", "BRAF": "MAPK", "MAP2K1": "MAPK",
    "MAPK1": "MAPK", "MAPK3": "MAPK", "DUSP4": "MAPK-Feedback", "DUSP6": "MAPK-Feedback",
    "SPRY2": "MAPK-Feedback", "SPRY4": "MAPK-Feedback", "FOS": "MAPK/AP1",
    "JUN": "MAPK/AP1", "EGR1": "MAPK/ErkenYanit", "ETV4": "MAPK-Hedef", "ETV5": "MAPK-Hedef",
    # PI3K / AKT / mTOR
    "PIK3CA": "PI3K/AKT", "AKT1": "PI3K/AKT", "AKT2": "PI3K/AKT", "MTOR": "mTOR",
    "PTEN": "PI3K/AKT", "TSC1": "mTOR", "TSC2": "mTOR", "FOXO3": "PI3K/Direnc",
    "RPS6KB1": "mTOR", "EIF4EBP1": "mTOR", "SGK1": "PI3K/Direnc",
    # JAK / STAT / NF-kB / İnflamasyon
    "STAT3": "JAK/STAT", "STAT1": "Interferon", "JAK1": "JAK/STAT", "JAK2": "JAK/STAT",
    "SOCS3": "JAK/STAT", "NFKB1": "NF-kB", "RELA": "NF-kB", "NFKBIA": "NF-kB",
    "TNFAIP3": "NF-kB", "IL6": "Inflamasyon", "CXCL8": "Inflamasyon",
    "IRF1": "Interferon", "ISG15": "Interferon", "IFIT1": "Interferon",
    # Metabolizma / Hipoksi / Ferroptoz / Oksidatif Stres
    "VEGFA": "Hipoksi/Anjiyogenez", "HIF1A": "Hipoksi", "LDHA": "Metabolizma",
    "SLC2A1": "Metabolizma", "HK2": "Metabolizma", "PKM": "Metabolizma",
    "NFE2L2": "OksidatifStres", "HMOX1": "OksidatifStres", "NQO1": "OksidatifStres",
    "GPX4": "Ferroptoz", "SLC7A11": "Ferroptoz/Direnc", "SOD2": "OksidatifStres",
    "TXNRD1": "OksidatifStres", "DDIT3": "ER-Stresi", "ATF4": "ER-Stresi",
    "ATF3": "StresYaniti", "HSPA5": "ER-Stresi", "XBP1": "ER-Stresi",
    "SQSTM1": "Otofaji", "MAP1LC3B": "Otofaji", "BECN1": "Otofaji",
    # EMT / Kök Hücre / İlaç Pompaları / Wnt / Hippo / Notch
    "VIM": "EMT", "CDH1": "EMT", "CDH2": "EMT", "SNAI1": "EMT", "SNAI2": "EMT",
    "ZEB1": "EMT", "TWIST1": "EMT", "FN1": "EMT", "MMP2": "EMT", "MMP9": "EMT",
    "ABCB1": "IlacPompasi", "ABCG2": "IlacPompasi", "ABCC1": "IlacPompasi",
    "ALDH1A1": "KokHucre/Direnc", "SOX2": "KokHucre", "CD44": "KokHucre",
    "NOTCH1": "Notch", "HES1": "Notch", "CTNNB1": "Wnt", "AXIN2": "Wnt",
    "YAP1": "Hippo/Direnc", "WWTR1": "Hippo/Direnc", "CCN2": "Hippo", "CCN1": "Hippo",
    "TGFB1": "TGF-beta", "SMAD3": "TGF-beta", "SERPINE1": "TGF-beta",
    "ID1": "Farklilasma", "ID2": "Farklilasma", "ID3": "Farklilasma",
    # DNA Onarımı ve İmmün Kaçış
    "BRCA1": "DNA-Onarimi", "BRCA2": "DNA-Onarimi", "RAD51": "DNA-Onarimi",
    "CHEK1": "DNA-Onarimi", "CHEK2": "DNA-Onarimi", "ATM": "DNA-Onarimi",
    "ATR": "DNA-Onarimi", "PARP1": "DNA-Onarimi", "CD274": "ImmunKacis/PDL1",
    "B2M": "AntijenSunumu", "HLA-A": "AntijenSunumu", "EPCAM": "Epitel",
}
TARGET_GENES = set(PATHWAY_MAP.keys())
TARGET_CELLS = {"a549", "colo205"}
MAX_SECONDS = 240  # 4 dakikalık akıllı tarama limiti

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

print(f"1) Tahoe-100M akışı başlatılıyor (Hedef: {len(TARGET_GENES)} kanser geni, A549 & COLO 205, max {MAX_SECONDS} sn)...")
ds = load_dataset("tahoebio/Tahoe-100M", "pseudobulk_differential_expression", split="train", streaming=True)

sums = defaultdict(float)
cnts = defaultdict(int)
seen_drugs = defaultdict(set)

t0 = time.time()
rows = 0
hits = 0

try:
    for row in ds:
        rows += 1
        cell_raw = row.get("Cell_Name_Vevo")
        if cell_raw is not None:
            cell = norm(cell_raw)
            if cell in TARGET_CELLS:
                gene = row.get("gene_name")
                if gene in TARGET_GENES:
                    drug = str(row.get("drug", "")).strip()
                    if drug and "dmso" not in drug.lower():
                        lfc = row.get("log2FoldChange")
                        if lfc is not None and np.isfinite(lfc):
                            key = (cell, drug, gene)
                            sums[key] += float(lfc)
                            cnts[key] += 1
                            seen_drugs[cell].add(drug)
                            hits += 1
        if rows % 200000 == 0:
            el = time.time() - t0
            print(f"   [{el:5.1f}s] {rows:,} satır tarandı | Kanser-geni kaydı: {hits:,} | A549 ilaç: {len(seen_drugs['a549'])}, COLO205 ilaç: {len(seen_drugs['colo205'])}")
            if el >= MAX_SECONDS:
                print("   Zaman sınırına ulaşıldı, toplanan veriyle analize geçiliyor...")
                break
except KeyboardInterrupt:
    print("\n   Erken durduruldu; şu ana kadar toplanan veriyle analize geçiliyor...")

if hits == 0:
    raise RuntimeError("Hiç kayıt yakalanamadı. İnternet bağlantısını kontrol edin.")

# Matris oluştur
records = [
    {"cell": k[0], "drug": k[1], "gene": k[2], "lfc": sums[k] / cnts[k]}
    for k in sums
]
df_long = pd.DataFrame(records)
df_mat = df_long.pivot_table(index=["cell", "drug"], columns="gene", values="lfc")
df_mat.to_parquet("data/tahoe_cancer_genes_all_drugs.parquet")
print(f"\n2) Kanser-geni matrisi kaydedildi: {df_mat.shape} (satır=hücre×ilaç, sütun=kanser geni)")

# En az 20 kanser geni ölçülmüş ilaçları tut
valid_mask = df_mat.notna().sum(axis=1) >= 20
df_mat = df_mat[valid_mask].fillna(0.0)
print(f"   Yeterli kapsama sahip (en az 20 kanser geni) profil sayısı: {len(df_mat)}")

# DrugComb geçmişini yükle (Sıfır Geçmiş filtresi)
print("3) DrugComb geçmişi yükleniyor...")
dc = DrugSyn(name="DrugComb").get_data()
tested_pairs = {
    tuple(sorted((norm(d1), norm(d2))))
    for d1, d2 in zip(dc["Drug1_ID"], dc["Drug2_ID"])
}

def cosine(v1, v2):
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / denom) if denom > 1e-12 else 0.0

def escape_score(v1, v2, k=15):
    idx1 = np.argsort(v1)[-k:]
    idx2 = np.argsort(v2)[-k:]
    s12 = -float(np.mean(v1[idx1] * v2[idx1]))
    s21 = -float(np.mean(v2[idx2] * v1[idx2]))
    return 0.5 * (s12 + s21)

# Hücre bazlı merkezleme (genel toksisite/stres artifaktını temizle)
df_centered = df_mat.groupby(level="cell").transform(lambda x: x - x.mean())

K = min(15, max(8, df_centered.shape[1] // 8))
candidates = []

print(f"4) Tüm yeni ilaç çiftleri taranıyor (K={K} kanser kaçış geni)...")
for cell, sub in df_centered.groupby(level="cell"):
    drugs = sub.index.get_level_values("drug").unique().tolist()
    mat = sub.droplevel("cell")
    for d1, d2 in combinations(drugs, 2):
        # Aynı ilacın farklı tuzu/yazımı veya DrugComb geçmişi varsa atla
        n1, n2 = norm(d1), norm(d2)
        if n1 == n2 or tuple(sorted((n1, n2))) in tested_pairs:
            continue
        v1, v2 = mat.loc[d1].values, mat.loc[d2].values
        cos = cosine(v1, v2)
        if cos > 0.25:
            continue
        sc = escape_score(v1, v2, k=K)
        candidates.append({
            "cell": cell, "drug1": d1, "drug2": d2,
            "score": sc, "cos_sim": cos
        })

cand_df = pd.DataFrame(candidates).sort_values("score", ascending=False).reset_index(drop=True)
print(f"   Taranan ve filtrelerden geçen yeni çift sayısı: {len(cand_df):,}")

# İlk 50 aday için 5.000 permütasyon + Benjamini-Hochberg FDR
top50 = cand_df.head(50).copy()
rng = np.random.default_rng(42)
n_perm = 5000
pvals = []

print("5) İlk 50 aday için 5.000 permütasyon testi çalışıyor...")
for _, row in top50.iterrows():
    v1 = df_centered.loc[(row["cell"], row["drug1"])].values
    v2 = df_centered.loc[(row["cell"], row["drug2"])].values
    obs = row["score"]
    idx1 = np.argsort(v1)[-K:]
    idx2 = np.argsort(v2)[-K:]
    v1_top, v2_top = v1[idx1], v2[idx2]
    ge = 0
    for _ in range(n_perm):
        p1 = rng.permutation(len(v1))
        p2 = rng.permutation(len(v2))
        s_perm = 0.5 * (-np.mean(v1_top * v2[p1[:K]]) - np.mean(v2_top * v1[p2[:K]]))
        if s_perm >= obs:
            ge += 1
    pvals.append((ge + 1) / (n_perm + 1))

top50["p_value"] = pvals
order = np.argsort(pvals)
ranks = np.empty_like(order)
ranks[order] = np.arange(1, len(pvals) + 1)
fdr = np.array(pvals) * len(pvals) / ranks
fdr = np.minimum.accumulate(fdr[order][::-1])[::-1]
fdr_final = np.empty_like(fdr)
fdr_final[order] = np.clip(fdr, 0, 1)
top50["fdr"] = fdr_final

top50.to_csv("results/cancer_gene_discovery_top50.csv", index=False)
sig = top50[top50["fdr"] < 0.05]

print("\n================ DERİN KEŞİF SONUÇLARI (KANSER GENLERİ) ================")
print(f"FDR < 0.05 istatistiksel eşiğini geçen yeni aday sayısı: {len(sig)}")
print(top50.head(10).to_string(index=False))

champ = top50.iloc[0]
v1_raw = df_mat.loc[(champ["cell"], champ["drug1"])]
v2_raw = df_mat.loc[(champ["cell"], champ["drug2"])]
opp = (v1_raw * v2_raw).sort_values().head(12)

print(f"\n>>> 1. SIRADAKİ ADAY: {champ['drug1']} + {champ['drug2']} @ {champ['cell'].upper()} (FDR = {champ['fdr']:.4f}, cos_sim = {champ['cos_sim']:+.3f})")
print("    Zıt Yönde Düzenlenen (Kaçış-Kilitleme) İlk 12 Kanser Geni:")
md_lines = [
    f"# Kanser Gen Paneli Derin Keşif Raporu\n",
    f"- Taranan profil: `{df_mat.shape[0]}` (hücre × ilaç), Kanser geni: `{df_mat.shape[1]}`",
    f"- Filtreden geçen yeni çift: `{len(cand_df):,}`",
    f"- `FDR < 0.05` geçen aday sayısı: `{len(sig)}`\n",
    f"## 1. Sıradaki Şampiyon Aday: **{champ['drug1']} + {champ['drug2']}** (`{champ['cell'].upper()}`)",
    f"- Escape-Blocking Skoru: `{champ['score']:.4f}` | `p = {champ['p_value']:.4f}` | `FDR = {champ['fdr']:.4f}` | `cos_sim = {champ['cos_sim']:+.3f}`\n",
    "| Gen | Yolak | " + champ["drug1"] + " (log2FC) | " + champ["drug2"] + " (log2FC) |",
    "|---|---|---:|---:|"
]
for g in opp.index:
    pw = PATHWAY_MAP.get(g, "-")
    print(f"    {g:10s} [{pw:18s}] | {champ['drug1']}: {v1_raw[g]:+.3f} | {champ['drug2']}: {v2_raw[g]:+.3f}")
    md_lines.append(f"| {g} | {pw} | {v1_raw[g]:+.3f} | {v2_raw[g]:+.3f} |")

with open("results/cancer_gene_discovery.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md_lines) + "\n")
print("\nRapor kaydedildi: results/cancer_gene_discovery.md")