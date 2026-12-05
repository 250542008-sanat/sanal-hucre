import os
import re
import numpy as np
import pandas as pd
from tdc.multi_pred import DrugSyn

os.makedirs("results", exist_ok=True)
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

TOX_GENES = {
    "DDIT3", "ATF4", "ATF3", "HSPA5", "XBP1",
    "HMOX1", "NQO1", "NFE2L2", "SOD2", "TXNRD1", "GPX4",
    "GADD45A", "CDKN1A", "TP53", "MDM2", "BAX", "CASP3"
}

PATHWAY_MAP = {
    "TWIST1": "EMT", "SNAI2": "EMT", "SNAI1": "EMT", "VIM": "EMT", "ZEB1": "EMT",
    "MMP2": "EMT", "MMP9": "EMT", "FN1": "EMT", "CDH2": "EMT",
    "ABCB1": "IlacPompasi", "ABCG2": "IlacPompasi", "ABCC1": "IlacPompasi",
    "BCL2": "Apoptoz", "BCL2L1": "Apoptoz", "MCL1": "Apoptoz", "BAK1": "Apoptoz",
    "AXIN2": "Wnt", "CTNNB1": "Wnt", "IL6": "Inflamasyon", "CXCL8": "Inflamasyon",
    "STAT3": "JAK/STAT", "NFKB1": "NF-kB", "RELA": "NF-kB",
    "EGFR": "RTK/EGFR", "ERBB2": "RTK/HER2", "ERBB3": "RTK/HER3", "MET": "RTK/MET",
    "AXL": "RTK/Direnc", "PIK3CA": "PI3K/AKT", "AKT1": "PI3K/AKT", "SGK1": "PI3K/Direnc",
    "NOTCH1": "Notch", "HES1": "Notch", "YAP1": "Hippo", "CCN2": "Hippo", "CCN1": "Hippo",
    "SOX2": "KokHucre", "CD44": "KokHucre", "ALDH1A1": "KokHucre",
    "HIF1A": "Hipoksi", "VEGFA": "Anjiyogenez", "CD274": "PD-L1",
    "GPX4": "Ferroptoz", "SLC7A11": "Ferroptoz/Direnc", "SQSTM1": "Otofaji",
    "SPRY4": "MAPK-Feedback", "DUSP6": "MAPK-Feedback", "ETV4": "MAPK-Hedef",
    "AURKA": "Mitoz", "AURKB": "Mitoz", "MYC": "Proliferasyon", "CCND1": "HucreDongusu",
}

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    ranked = p[order]
    fdr = np.empty(n, dtype=float)
    min_val = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        min_val = min(min_val, val)
        fdr[i] = min_val
    out = np.empty(n, dtype=float)
    out[order] = np.clip(fdr, 0.0, 1.0)
    return out

def cosine(v1, v2):
    d = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / d) if d > 1e-12 else 0.0

def dir_trap(va, vb, k=15):
    idx = np.argsort(va)[-k:]
    return -float(np.mean(va[idx] * vb[idx]))

print("1) A549 kanser-geni matrisi yükleniyor...")
df_raw = pd.read_parquet("data/tahoe_cancer_genes_all_drugs.parquet").fillna(0.0)
if isinstance(df_raw.index, pd.MultiIndex):
    mask = df_raw.index.get_level_values(0).astype(str).str.lower() == "a549"
    df_raw = df_raw.loc[mask].droplevel(0)
df_raw = df_raw.groupby(level=0).mean()
df_c = df_raw - df_raw.mean(axis=0)

genes = df_raw.columns.tolist()
drugs = df_raw.index.tolist()
tox_mask = np.array([g in TOX_GENES for g in genes])
print(f"   Matris hazır: {len(drugs)} ilaç x {len(genes)} kanser geni")

print("2) DrugComb geçmişi yükleniyor (Sıfır Geçmiş filtresi)...")
dc = DrugSyn(name="DrugComb").get_data()
tested_pairs = {tuple(sorted((norm(d1), norm(d2)))) for d1, d2 in zip(dc["Drug1_ID"], dc["Drug2_ID"])}

# --- BÖLÜM 1: 3-HAMLELİ EVRİMSEL ŞAH-MAT (A -> B -> C) ---
print("3) 3-Hamleli Evrimsel Şah-Mat (A -> B -> C) taranıyor...")
top50 = pd.read_csv("results/sequential_traps_top50.csv")
seed_pairs = top50.head(25)

K = 15
checkmate_rows = []

for _, row in seed_pairs.iterrows():
    da, db = str(row["primer_A"]), str(row["finisher_B"])
    if da not in df_raw.index or db not in df_raw.index:
        continue
    va_r, vb_r = df_raw.loc[da].values, df_raw.loc[db].values
    va_c, vb_c = df_c.loc[da].values, df_c.loc[db].values

    s2_r = va_r + vb_r
    s2_c = va_c + vb_c

    esc_mask = s2_r > 0.5
    neu_mask = ~esc_mask
    if int(np.sum(esc_mask)) < 5 or int(np.sum(neu_mask)) < 5:
        continue

    e2_esc = float(np.sum(s2_r[esc_mask]))
    top_res_idx = np.argsort(s2_c)[-K:]

    na, nb = norm(da), norm(db)
    for dc_name in drugs:
        nc = norm(dc_name)
        if nc in (na, nb):
            continue
        if tuple(sorted((na, nc))) in tested_pairs or tuple(sorted((nb, nc))) in tested_pairs:
            continue

        vc_r = df_raw.loc[dc_name].values
        vc_c = df_c.loc[dc_name].values

        # C ilacı A veya B'nin birebir kopyası olmamalı
        if cosine(vc_c, va_c) > 0.45 or cosine(vc_c, vb_c) > 0.45:
            continue

        trap_c = -float(np.mean(s2_c[top_res_idx] * vc_c[top_res_idx]))
        if trap_c <= 0.30:
            continue

        # Hedef özgüllüğü: Açık kalan kaçış genlerini nötr genlerden daha sert mi vuruyor?
        supp_esc = -float(np.mean(vc_r[esc_mask]))
        supp_neu = -float(np.mean(vc_r[neu_mask]))
        specificity = supp_esc - supp_neu
        if specificity <= 0.05:
            continue

        # Kalan kaçış enerjisi sönümleme & yeni kaçış sızıntısı
        s3_r = s2_r + vc_r
        e3_esc = float(np.sum(np.maximum(0.0, s3_r[esc_mask])))
        res_drop_pct = 100.0 * (e2_esc - e3_esc) / max(e2_esc, 1e-6)
        if res_drop_pct <= 10.0:
            continue

        new_leak = float(np.sum(np.maximum(0.0, s3_r[neu_mask] - 0.5)))
        closed_by_c_pct = 100.0 * float(np.sum(esc_mask & (vc_r < -0.25))) / float(np.sum(esc_mask))
        tox_c = float(np.mean(np.abs(vc_r[tox_mask])))
        cm_score = (trap_c * (1.0 + specificity) * (res_drop_pct / 100.0)) / (1.0 + 0.5 * tox_c + 0.02 * new_leak)

        checkmate_rows.append({
            "primer_A": da,
            "finisher_B": db,
            "checkmate_C": dc_name,
            "trap_C_on_AB": trap_c,
            "specificity": specificity,
            "res_drop_pct": res_drop_pct,
            "res_closed_pct": closed_by_c_pct,
            "new_leak": new_leak,
            "tox_C": tox_c,
            "checkmate_score": cm_score,
        })

rng = np.random.default_rng(42)
N_PERM = 2000

if checkmate_rows:
    cm_df = pd.DataFrame(checkmate_rows).sort_values("checkmate_score", ascending=False).reset_index(drop=True)
    print(f"   Güçlü 3-hamleli Şah-Mat adayı sayısı: {len(cm_df)}")
    cm_top = cm_df.head(20).copy()
    pvals_cm = []
    for _, r in cm_top.iterrows():
        s2_c = df_c.loc[r["primer_A"]].values + df_c.loc[r["finisher_B"]].values
        vc_c = df_c.loc[r["checkmate_C"]].values
        top_idx = np.argsort(s2_c)[-K:]
        obs = r["trap_C_on_AB"]
        hits = 0
        for _ in range(N_PERM):
            perm = rng.permutation(vc_c)
            if -float(np.mean(s2_c[top_idx] * perm[top_idx])) >= obs:
                hits += 1
        pvals_cm.append((hits + 1) / (N_PERM + 1))
    cm_top["fdr_checkmate"] = bh_fdr(pvals_cm)
    cm_top.to_csv("results/evolutionary_checkmate_top20.csv", index=False)
else:
    cm_df = pd.DataFrame()
    cm_top = pd.DataFrame()
    print("   3-hamleli Şah-Mat eşiğinden geçen aday bulunamadı.")

# --- BÖLÜM 2: KARŞILIKLI EVRİMSEL KISIR DÖNGÜ (A <-> B PING-PONG) ---
print("4) Karşılıklı Evrimsel Kısır Döngü (A <-> B Ping-Pong Tuzağı) taranıyor...")
pp_rows = []
for i in range(len(drugs)):
    for j in range(i + 1, len(drugs)):
        da, db = drugs[i], drugs[j]
        na, nb = norm(da), norm(db)
        if na == nb or tuple(sorted((na, nb))) in tested_pairs:
            continue
        va_c, vb_c = df_c.loc[da].values, df_c.loc[db].values
        cos = cosine(va_c, vb_c)
        if cos > 0.20:
            continue
        s_ab = dir_trap(va_c, vb_c, k=K)
        s_ba = dir_trap(vb_c, va_c, k=K)
        if s_ab > 0.35 and s_ba > 0.35:
            va_r, vb_r = df_raw.loc[da].values, df_raw.loc[db].values
            tox_pair = float(np.mean(np.abs(va_r[tox_mask])) + np.mean(np.abs(vb_r[tox_mask])))
            harm = 2.0 * s_ab * s_ba / (s_ab + s_ba)
            pp_rows.append({
                "drug_A": da,
                "drug_B": db,
                "trap_A_to_B": s_ab,
                "trap_B_to_A": s_ba,
                "cycle_min": min(s_ab, s_ba),
                "cycle_harmonic": harm,
                "cos_sim": cos,
                "tox_pair": tox_pair,
            })

if pp_rows:
    pp_df = pd.DataFrame(pp_rows).sort_values("cycle_min", ascending=False).reset_index(drop=True)
    print(f"   Karşılıklı Ping-Pong adayı sayısı: {len(pp_df)}")
    pp_top = pp_df.head(15).copy()
    pvals_pp = []
    for _, r in pp_top.iterrows():
        va_c = df_c.loc[r["drug_A"]].values
        vb_c = df_c.loc[r["drug_B"]].values
        idx_a = np.argsort(va_c)[-K:]
        obs_min = r["cycle_min"]
        hits = 0
        for _ in range(N_PERM):
            perm = rng.permutation(vb_c)
            s1 = -float(np.mean(va_c[idx_a] * perm[idx_a]))
            idx_p = np.argsort(perm)[-K:]
            s2 = -float(np.mean(perm[idx_p] * va_c[idx_p]))
            if min(s1, s2) >= obs_min:
                hits += 1
        pvals_pp.append((hits + 1) / (N_PERM + 1))
    pp_top["fdr_cycle"] = bh_fdr(pvals_pp)
    pp_top.to_csv("results/pingpong_cycles_top15.csv", index=False)
else:
    pp_df = pd.DataFrame()
    pp_top = pd.DataFrame()

# --- EKRAN ÇIKTISI ---
print("\n================ 3-HAMLELİ EVRİMSEL ŞAH-MAT (A -> B -> C) ================")
if len(cm_top) > 0:
    cols = ["primer_A", "finisher_B", "checkmate_C", "trap_C_on_AB", "specificity", "res_drop_pct", "res_closed_pct", "fdr_checkmate"]
    print(cm_top[cols].head(10).to_string(index=False))

    champ = cm_top.iloc[0]
    da, db, dc_n = champ["primer_A"], champ["finisher_B"], champ["checkmate_C"]
    va_r, vb_r, vc_r = df_raw.loc[da], df_raw.loc[db], df_raw.loc[dc_n]
    s2_r = va_r + vb_r

    print(f"\n>>> 1. SIRADAKİ ŞAH-MAT: [{da}] -> [{db}] -> [{dc_n}] (FDR={champ['fdr_checkmate']:.4f})")
    print(f"    Kalan Kaçış Enerjisi Düşüşü: %{champ['res_drop_pct']:.1f} | Özgüllük: +{champ['specificity']:.2f} | Yeni Sızıntı: {champ['new_leak']:.1f}")
    print("    3. Hamlenin (C) Kapattığı Kalan / İkincil Kaçış Genleri:")
    g_df = pd.DataFrame({"A": va_r, "B": vb_r, "A+B": s2_r, "C": vc_r, "impact": -s2_r * vc_r})
    g_df = g_df[(g_df["A+B"] > 0.5) & (g_df["C"] < -0.25)].sort_values("impact", ascending=False).head(10)
    for g, gr in g_df.iterrows():
        origin = "IKINCIL(B acti)" if gr["A"] <= 0.5 and gr["B"] > 0.5 else "KALAN(A+B acik)"
        pw = PATHWAY_MAP.get(g, "Kanser")
        print(f"      {g:8s} [{pw:14s}] ({origin:15s}) | A:{gr['A']:+5.2f} B:{gr['B']:+5.2f} -> A+B:{gr['A+B']:+5.2f} ==> C:{gr['C']:+5.2f}")

    alp_cm = cm_df[(cm_df["primer_A"] == "PF-06260933") & (cm_df["finisher_B"] == "Alpelisib")]
    if len(alp_cm) > 0:
        best_alp = alp_cm.iloc[0]
        print(f"\n>>> PF-06260933 -> Alpelisib İÇİN EN İYİ 3. HAMLE: -> [{best_alp['checkmate_C']}]")
        print(f"    Trap_C: {best_alp['trap_C_on_AB']:.2f} | Özgüllük: +{best_alp['specificity']:.2f} | Kalan Enerji Düşüşü: %{best_alp['res_drop_pct']:.1f}")
else:
    print("Aday bulunamadı.")

print("\n================ KARŞILIKLI EVRİMSEL KISIR DÖNGÜ (A <-> B) ================")
if len(pp_top) > 0:
    print(pp_top[["drug_A", "drug_B", "trap_A_to_B", "trap_B_to_A", "cycle_min", "cos_sim", "fdr_cycle"]].head(10).to_string(index=False))
else:
    print("Eşik üstü karşılıklı ping-pong döngüsü bulunamadı.")

md = ["# Evrimsel Şah-Mat ($A \\rightarrow B \\rightarrow C$) ve Ping-Pong Döngüsü ($A \\leftrightarrow B$) Raporu\n"]
if len(cm_top) > 0:
    md.append("## 1. 3-Hamleli Evrimsel Şah-Mat (İlk 10)\n")
    md.append("| 1. Hamle (A) | 2. Hamle (B) | 3. Şah-Mat (C) | C Tuzak Skoru | Özgüllük | Kalan Enerji Düşüşü | Kapanan Kalan Gen % | FDR |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|")
    for _, r in cm_top.head(10).iterrows():
        md.append(f"| {r['primer_A']} | {r['finisher_B']} | {r['checkmate_C']} | {r['trap_C_on_AB']:.3f} | +{r['specificity']:.2f} | %{r['res_drop_pct']:.1f} | %{r['res_closed_pct']:.1f} | {r['fdr_checkmate']:.4f} |")

if len(pp_top) > 0:
    md.append("\n## 2. Karşılıklı Evrimsel Kısır Döngü — Ping-Pong Tuzakları ($A \\leftrightarrow B$)\n")
    md.append("| İlaç A | İlaç B | A→B Skoru | B→A Skoru | Döngü Tabanı (Min) | Kosinüs | FDR |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for _, r in pp_top.head(10).iterrows():
        md.append(f"| {r['drug_A']} | {r['drug_B']} | {r['trap_A_to_B']:.3f} | {r['trap_B_to_A']:.3f} | **{r['cycle_min']:.3f}** | {r['cos_sim']:.3f} | {r['fdr_cycle']:.4f} |")

with open("results/evolutionary_checkmate_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")
print("\nRapor kaydedildi: results/evolutionary_checkmate_report.md")