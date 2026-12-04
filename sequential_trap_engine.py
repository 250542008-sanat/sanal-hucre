import os
import re
import numpy as np
import pandas as pd
from tdc.multi_pred import DrugSyn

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

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

print("1) Kanser-geni matrisi yükleniyor...")
df_mat = pd.read_parquet("data/tahoe_cancer_genes_all_drugs.parquet")
df_mat = df_mat[df_mat.notna().sum(axis=1) >= 20].fillna(0.0)
print(f"   Aktif matris: {df_mat.shape[0]} profil x {df_mat.shape[1]} kanser geni")

print("2) DrugComb geçmişi yükleniyor (Sıfır Geçmiş filtresi)...")
dc = DrugSyn(name="DrugComb").get_data()
tested_pairs = {
    tuple(sorted((norm(d1), norm(d2))))
    for d1, d2 in zip(dc["Drug1_ID"], dc["Drug2_ID"])
}

# Hücre bazlı merkezleme
df_centered = df_mat.groupby(level="cell").transform(lambda x: x - x.mean())

def cosine(v1, v2):
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / denom) if denom > 1e-12 else 0.0

def directional_trap_score(v_a, v_b, k=15):
    # A'nın en güçlü artırdığı k kaçış genini B ne kadar baskılıyor?
    idx_a = np.argsort(v_a)[-k:]
    return -float(np.mean(v_a[idx_a] * v_b[idx_a]))

def escape_closure_rate(raw_a, raw_b):
    # A'nın log2FC > 0.5 ile açtığı kaçış genlerinin yüzde kaçını B negatif bölgeye çekiyor?
    opened = raw_a > 0.5
    n_open = int(np.sum(opened))
    if n_open == 0:
        return 0.0, 0
    closed = int(np.sum(opened & (raw_b < -0.15)))
    return (100.0 * closed / n_open), n_open

K = 15
rows = []

print(f"3) Yönlü Evrimsel Tuzaklar (A -> B vs B -> A) taranıyor (K={K})...")
for cell, sub in df_centered.groupby(level="cell"):
    drugs = sub.index.get_level_values("drug").unique().tolist()
    mat_c = sub.droplevel("cell")
    mat_r = df_mat.xs(cell, level="cell")

    for i, d_a in enumerate(drugs):
        for j, d_b in enumerate(drugs):
            if i == j:
                continue
            na, nb = norm(d_a), norm(d_b)
            if na == nb or tuple(sorted((na, nb))) in tested_pairs:
                continue

            va, vb = mat_c.loc[d_a].values, mat_c.loc[d_b].values
            cos = cosine(va, vb)
            if cos > 0.20:
                continue

            s_ab = directional_trap_score(va, vb, k=K)
            s_ba = directional_trap_score(vb, va, k=K)
            asym = s_ab - s_ba  # Pozitif = sadece A->B çalışıyor, B->A zayıf

            # Gerçek sıralı tuzak: A->B güçlü ve B->A'dan belirgin biçimde üstün
            if s_ab > 0.5 and asym > 0.25:
                closure_pct, n_open = escape_closure_rate(
                    mat_r.loc[d_a].values, mat_r.loc[d_b].values
                )
                rows.append({
                    "cell": cell,
                    "primer_A": d_a,
                    "finisher_B": d_b,
                    "trap_A_to_B": s_ab,
                    "rev_B_to_A": s_ba,
                    "asymmetry": asym,
                    "closure_pct": closure_pct,
                    "n_opened_genes": n_open,
                    "cos_sim": cos,
                    "combined_rank_score": s_ab * (1.0 + asym),
                })

res_df = pd.DataFrame(rows).sort_values("combined_rank_score", ascending=False).reset_index(drop=True)
print(f"   Sıraya bağımlı güçlü tuzak adayı sayısı: {len(res_df):,}")

if len(res_df) == 0:
    raise RuntimeError("Eşikleri geçen asimetrik tuzak bulunamadı.")

# İlk 50 aday için 5.000 permütasyon testi (hem A->B hem de Asimetri için)
top50 = res_df.head(50).copy()
rng = np.random.default_rng(42)
n_perm = 5000
p_trap, p_asym = [], []

print("4) İlk 50 sıralı tuzak için 5.000 permütasyon testi çalışıyor...")
for _, r in top50.iterrows():
    va = df_centered.loc[(r["cell"], r["primer_A"])].values
    vb = df_centered.loc[(r["cell"], r["finisher_B"])].values
    idx_a = np.argsort(va)[-K:]
    idx_b = np.argsort(vb)[-K:]
    va_top, vb_top = va[idx_a], vb[idx_b]

    obs_ab = r["trap_A_to_B"]
    obs_asym = r["asymmetry"]
    ge_ab, ge_asym = 0, 0
    n_genes = len(va)

    for _ in range(n_perm):
        perm = rng.permutation(n_genes)
        vb_p = vb[perm]
        s_ab_p = -float(np.mean(va_top * vb_p[idx_a]))
        idx_bp = np.argsort(vb_p)[-K:]
        s_ba_p = -float(np.mean(vb_p[idx_bp] * va[idx_bp]))
        if s_ab_p >= obs_ab:
            ge_ab += 1
        if (s_ab_p - s_ba_p) >= obs_asym:
            ge_asym += 1

    p_trap.append((ge_ab + 1) / (n_perm + 1))
    p_asym.append((ge_asym + 1) / (n_perm + 1))

def bh_fdr(pvals):
    p = np.array(pvals)
    order = np.argsort(p)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(p) + 1)
    f = p * len(p) / ranks
    f = np.minimum.accumulate(f[order][::-1])[::-1]
    out = np.empty_like(f)
    out[order] = np.clip(f, 0, 1)
    return out

top50["fdr_trap"] = bh_fdr(p_trap)
top50["fdr_asym"] = bh_fdr(p_asym)
top50.to_csv("results/sequential_traps_top50.csv", index=False)

sig = top50[(top50["fdr_trap"] < 0.05) & (top50["fdr_asym"] < 0.05)]

print("\n================ SIRALI EVRİMSEL TUZAK MOTORU (ONE-TWO PUNCH) ================")
print(f"Hem Tuzak hem Asimetri için FDR < 0.05 geçen aday sayısı: {len(sig)}")
cols_show = ["cell", "primer_A", "finisher_B", "trap_A_to_B", "rev_B_to_A", "asymmetry", "closure_pct", "fdr_trap", "fdr_asym"]
print(top50[cols_show].head(10).to_string(index=False))

champ = sig.iloc[0] if len(sig) > 0 else top50.iloc[0]
va_raw = df_mat.loc[(champ["cell"], champ["primer_A"])]
vb_raw = df_mat.loc[(champ["cell"], champ["finisher_B"])]

# A'nın açtığı (log2FC > 0.5) ve B'nin en sert kapattığı genler
trap_genes = pd.DataFrame({
    "A_lfc": va_raw,
    "B_lfc": vb_raw,
    "trap_impact": -va_raw * vb_raw
})
trap_genes = trap_genes[(trap_genes["A_lfc"] > 0.5) & (trap_genes["B_lfc"] < 0)].sort_values("trap_impact", ascending=False).head(12)

print(f"\n>>> 1. SIRADAKİ SIRALI TUZAK: [{champ['primer_A']}] ---> [{champ['finisher_B']}] @ {champ['cell'].upper()}")
print(f"    A->B Skoru: {champ['trap_A_to_B']:.3f} | Ters Sıra (B->A): {champ['rev_B_to_A']:.3f} | Asimetri: +{champ['asymmetry']:.3f}")
print(f"    Kaçış Kapanma Oranı: %{champ['closure_pct']:.1f} ({int(champ['n_opened_genes'])} açık kaçış geninden) | FDR(Tuzak)={champ['fdr_trap']:.4f}, FDR(Asimetri)={champ['fdr_asym']:.4f}")
print("    1. Yumruk (A açıyor) -> 2. Yumruk (B kapatıyor) Gen Listesi:")

md = [
    "# Sıralı Evrimsel Tuzak Motoru (One-Two Punch) Keşif Raporu\n",
    f"- Hem Yönlü Tuzak hem Asimetri için `FDR < 0.05` geçen aday sayısı: **{len(sig)}**\n",
    f"## 1. Sıradaki Şampiyon Tuzak: `{champ['primer_A']}` $\\rightarrow$ `{champ['finisher_B']}` (`{champ['cell'].upper()}`)",
    f"- **A → B Tuzak Skoru:** `{champ['trap_A_to_B']:.3f}`",
    f"- **B → A Ters Sıra Skoru:** `{champ['rev_B_to_A']:.3f}`",
    f"- **Asimetri İndeksi (Δ):** `+{champ['asymmetry']:.3f}` (`FDR = {champ['fdr_asym']:.4f}`)",
    f"- **Kaçış Kapanma Oranı:** `%{champ['closure_pct']:.1f}`\n",
    f"| Gen | Yolak | 1. Hamle: {champ['primer_A']} (log2FC) | 2. Hamle: {champ['finisher_B']} (log2FC) |",
    "|---|---|---:|---:|"
]
for g, row in trap_genes.iterrows():
    pw = PATHWAY_MAP.get(g, "-")
    print(f"    {g:10s} [{pw:18s}] | A: {row['A_lfc']:+.3f}  --->  B: {row['B_lfc']:+.3f}")
    md.append(f"| {g} | {pw} | {row['A_lfc']:+.3f} | {row['B_lfc']:+.3f} |")

with open("results/sequential_trap_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")
print("\nRapor kaydedildi: results/sequential_trap_report.md")