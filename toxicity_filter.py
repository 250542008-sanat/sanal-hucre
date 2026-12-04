import os
import re
import numpy as np
import pandas as pd

os.makedirs("results", exist_ok=True)
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

# Toksisite / Hücresel Stres ile ilişkili kritik genler (ER stresi, oksidatif stres, DNA hasarı)
TOX_GENES = {
    "DDIT3", "ATF4", "ATF3", "HSPA5", "XBP1",
    "HMOX1", "NQO1", "NFE2L2", "SOD2", "TXNRD1", "GPX4",
    "GADD45A", "CDKN1A", "TP53", "MDM2", "BAX", "CASP3"
}

print("1) Yerel Tahoe-100M matrisleri birleştiriliyor...")
df_a549 = pd.read_parquet("data/tahoe_cancer_genes_all_drugs.parquet").fillna(0.0)
df_pan = pd.read_parquet("data/tahoe_pancancer_genes.parquet").fillna(0.0)

# İki matrisi birleştir (hücre adını standartlaştır)
df_a549.index = pd.MultiIndex.from_tuples(
    [(str(c).upper(), str(d)) for c, d in df_a549.index], names=["cell", "drug"]
)
df_pan.index = pd.MultiIndex.from_tuples(
    [(str(c).upper() if str(c).lower() == "a549" else str(c), str(d)) for c, d in df_pan.index],
    names=["cell", "drug"],
)
df_all = pd.concat([df_a549, df_pan]).groupby(level=["cell", "drug"]).mean().fillna(0.0)

# Sağlıklı doku (hTERT-HPNE) ile ortak ilaç kontrolü
healthy_drugs = set(df_all.xs("hTERT-HPNE", level="cell").index) if "hTERT-HPNE" in df_all.index.get_level_values("cell") else set()
cancer_cells = [c for c in df_all.index.get_level_values("cell").unique() if c != "hTERT-HPNE"]

overlap_info = []
for c in cancer_cells:
    c_drugs = set(df_all.xs(c, level="cell").index)
    ov = sorted(c_drugs.intersection(healthy_drugs))
    if ov:
        overlap_info.append((c, len(ov), ov))

print(f"   Toplam profil: {len(df_all)} | Sağlıklı (hTERT-HPNE) ilaç sayısı: {len(healthy_drugs)}")
if overlap_info:
    for c, n, ov in overlap_info:
        print(f"   Sağlıklı doku ile ortak ilaç ({c} ∩ hTERT-HPNE): {n} adet -> {', '.join(ov[:5])}")
else:
    print("   Not: hTERT-HPNE ile doğrudan ortak ilaç çıkmadı; genel stres/toksisite yükü filtresi uygulanıyor.")

# Mevcut keşif tablolarını yükle (A549 Top 50 + Pan-Kanser Atlası)
traps_list = []
if os.path.exists("results/sequential_traps_top50.csv"):
    t1 = pd.read_csv("results/sequential_traps_top50.csv")
    t1["cell"] = t1["cell"].str.upper()
    traps_list.append(t1[["cell", "primer_A", "finisher_B", "trap_A_to_B", "rev_B_to_A", "asymmetry", "closure_pct"]])

if os.path.exists("results/pancancer_trap_atlas.csv"):
    t2 = pd.read_csv("results/pancancer_trap_atlas.csv")
    t2 = t2[t2["cell"] != "hTERT-HPNE"]
    traps_list.append(t2[["cell", "primer_A", "finisher_B", "trap_A_to_B", "rev_B_to_A", "asymmetry", "closure_pct"]])

if not traps_list:
    raise RuntimeError("Değerlendirilecek tuzak CSV dosyası bulunamadı.")

df_traps = pd.concat(traps_list, ignore_index=True).drop_duplicates(subset=["cell", "primer_A", "finisher_B"])
tox_cols = [g for g in df_all.columns if g in TOX_GENES]

rows = []
for _, r in df_traps.iterrows():
    cell, da, db = r["cell"], r["primer_A"], r["finisher_B"]
    if (cell, da) not in df_all.index or (cell, db) not in df_all.index:
        continue

    va = df_all.loc[(cell, da)]
    vb = df_all.loc[(cell, db)]

    # 1) Stres / Toksisite gen yükü (düşük = daha az hücresel stres)
    tox_stress = float(np.mean(np.abs(va[tox_cols])) + np.mean(np.abs(vb[tox_cols])))
    # 2) Genel transkriptomik bozulma (off-target yükü)
    global_disruption = float(np.mean(np.abs(va.values)) + np.mean(np.abs(vb.values)))
    # 3) Sağlıklı doku (hTERT-HPNE) verisi varsa doğrudan ekle
    healthy_pen = 0.0
    has_healthy = False
    if ("hTERT-HPNE", da) in df_all.index and ("hTERT-HPNE", db) in df_all.index:
        ha = df_all.loc[("hTERT-HPNE", da)].values
        hb = df_all.loc[("hTERT-HPNE", db)].values
        healthy_pen = float(np.mean(np.abs(ha)) + np.mean(np.abs(hb)))
        has_healthy = True

    # Terapötik Güvenlik İndeksi: Yüksek Tuzak & Asimetri / Düşük Stres & Bozulma
    safety_penalty = 1.0 + 0.5 * tox_stress + 0.5 * global_disruption + healthy_pen
    therapeutic_index = (r["trap_A_to_B"] * (1.0 + r["asymmetry"])) / safety_penalty

    rows.append({
        "cell": cell,
        "primer_A": da,
        "finisher_B": db,
        "trap_A_to_B": r["trap_A_to_B"],
        "asymmetry": r["asymmetry"],
        "closure_pct": r["closure_pct"],
        "tox_stress": tox_stress,
        "global_disrupt": global_disruption,
        "healthy_ref": "Evet" if has_healthy else "Panel",
        "therapeutic_index": therapeutic_index,
    })

res = pd.DataFrame(rows).sort_values("therapeutic_index", ascending=False).reset_index(drop=True)
res.to_csv("results/toxicity_filtered_traps.csv", index=False)

print("\n================ TOKSİSİTE & TERAPÖTİK PENCERE FİLTRESİ ================")
print(f"Değerlendirilen toplam benzersiz sıralı tuzak: {len(res)}")
print(res.head(12).to_string(index=False))

md = [
    "# Toksisite ve Terapötik Pencere Filtresi Raporu\n",
    f"- Değerlendirilen benzersiz sıralı tuzak sayısı: **{len(res)}**",
    f"- Kullanılan hücresel stres/toksisite gen paneli: **{len(tox_cols)} gen** (ER stresi, oksidatif stres, DNA hasarı)\n",
    "## En Yüksek Terapötik Güvenlik İndeksine Sahip İlk 12 Sıralı Tuzak\n",
    "| Kanser | 1. Hamle (A) | 2. Hamle (B) | A→B Skoru | Asimetri | Kapanma % | Stres Yükü | Terapötik İndeks |",
    "|---|---|---|---:|---:|---:|---:|---:|",
]
for _, r in res.head(12).iterrows():
    md.append(
        f"| {r['cell']} | {r['primer_A']} | {r['finisher_B']} | {r['trap_A_to_B']:.3f} | "
        f"+{r['asymmetry']:.3f} | %{r['closure_pct']:.1f} | {r['tox_stress']:.3f} | **{r['therapeutic_index']:.3f}** |"
    )

with open("results/toxicity_filter_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")
print("\nRapor kaydedildi: results/toxicity_filter_report.md")