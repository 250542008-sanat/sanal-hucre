import os
import re
import json
import subprocess
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
HK_REGEX = re.compile(r"^(RPL|RPS|MRPL|MRPS|MT-|MALAT1|NEAT1|EEF1|EEF2|TPT1|FTL|FTH1|ACTB|ACTG1|GAPDH|TMSB|HSP90|HSPA|UBA52|FAU|B2M)")

CHAMPIONS = [
    ("LY-2584702 (tosylate salt)", "PH-797804", "LY-2584702 → PH-797804 (p70S6K → p38 MAPK)"),
    ("AZD-8055", "Abemaciclib", "AZD-8055 → Abemaciclib (mTORC1/2 → CDK4/6)"),
    ("Palbociclib", "PH-797804", "Palbociclib → PH-797804 (CDK4/6 → p38 MAPK)"),
]
TARGET_DRUGS = {norm(d): d for a, b, _ in CHAMPIONS for d in (a, b)}

print("1) Diskteki keşif + dış doğrulama verileri birleştiriliyor...")
d1 = pd.read_parquet("data/plate3_highconf_3lines.parquet")[["cell", "drug", "gene_name", "baseMean", "lfc", "padj"]]
d2 = pd.read_parquet("data/external_validation_plate3.parquet")[["cell", "drug", "gene_name", "baseMean", "lfc", "padj"]]
df = pd.concat([d1, d2], ignore_index=True)
df = df[~df["gene_name"].astype(str).str.match(HK_REGEX)].copy()
df["dnorm"] = df["drug"].map(norm)
df = df[df["dnorm"].isin(TARGET_DRUGS)].copy()
df["drug"] = df["dnorm"].map(TARGET_DRUGS)
df = df.groupby(["cell", "drug", "gene_name"], as_index=False).agg(
    baseMean=("baseMean", "mean"), lfc=("lfc", "mean"), padj=("padj", "min")
)

CELL_ORDER = ["PANC-1", "A549", "CFPAC-1", "MIA PaCa-2", "NCI-H460", "SW480", "KATO III", "hTERT-HPNE"]
CANCER_CELLS = [c for c in CELL_ORDER if c != "hTERT-HPNE"]

def exact_paired_perm_p(diffs):
    """Exact one-sided sign-flip permutation test for mean(diffs) > 0 (n <= 12)."""
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    if n == 0:
        return np.nan
    obs = np.mean(diffs)
    ge = 0
    total = 1 << n
    for mask in range(total):
        signs = np.array([1.0 if (mask & (1 << i)) else -1.0 for i in range(n)])
        if np.mean(diffs * signs) >= obs - 1e-12:
            ge += 1
    return ge / total

def eval_pair_cell(sub_cell, da, db):
    sa = sub_cell[sub_cell["drug"] == da].set_index("gene_name")
    sb = sub_cell[sub_cell["drug"] == db].set_index("gene_name")
    if sa.empty or sb.empty:
        return None
    def calc(s1, s2):
        op = s1[(s1["padj"] < 0.05) & (s1["lfc"] >= 0.5)]
        if len(op) < 5:
            return 0.0, len(op), 0, set()
        l1 = op["lfc"].clip(-6, 6)
        l2 = s2["lfc"].reindex(op.index).fillna(0.0).clip(-6, 6)
        p2 = s2["padj"].reindex(op.index).fillna(1.0)
        closed_mask = (p2 < 0.05) & (l2 <= -0.35)
        trap = -float(np.mean(l1.values * l2.values))
        return trap, len(op), int(closed_mask.sum()), set(op.index[closed_mask])

    t_ab, op_ab, cl_ab, g_ab = calc(sa, sb)
    t_ba, op_ba, cl_ba, g_ba = calc(sb, sa)
    return {
        "trap_AB": t_ab, "trap_BA": t_ba, "asymmetry": t_ab - t_ba,
        "open_AB": op_ab, "closed_AB": cl_ab, "closed_BA": cl_ba,
        "genes_AB": g_ab, "sa": sa, "sb": sb,
    }

def run_enrichr(gene_list, desc):
    if len(gene_list) < 5:
        return pd.DataFrame()
    try:
        r = requests.post(
            "https://maayanlab.cloud/Enrichr/addList",
            files={"list": (None, "\n".join(gene_list)), "description": (None, desc)},
            timeout=15,
        )
        r.raise_for_status()
        uid = r.json()["userListId"]
        libs = ["MSigDB_Hallmark_2020", "Reactome_2022", "KEGG_2021_Human", "GO_Biological_Process_2023"]
        rows = []
        for lib in libs:
            er = requests.get(f"https://maayanlab.cloud/Enrichr/enrich?userListId={uid}&backgroundType={lib}", timeout=15)
            if er.status_code != 200:
                continue
            data = er.json().get(lib, [])
            for item in data[:8]:
                # [rank, term, pval, zscore, combined, overlap_genes, adj_pval, ...]
                rows.append({
                    "library": lib,
                    "pathway": item[1],
                    "pval": float(item[2]),
                    "adj_pval": float(item[6]),
                    "combined_score": float(item[4]),
                    "n_genes": len(item[5]),
                    "genes": ", ".join(item[5][:6]),
                })
        edf = pd.DataFrame(rows)
        if not edf.empty:
            edf = edf.sort_values(["adj_pval", "pval"]).reset_index(drop=True)
        return edf
    except Exception as e:
        print(f"   [Uyarı] Enrichr API erişilemedi ({e}); yerel gen listesiyle devam ediliyor.")
        return pd.DataFrame()

md = ["# Aşama 2: Pan-Kanser Mekanistik Kanıt, Asimetri İstatistiği ve Yolak Zenginleştirmesi\n"]
pair_results = {}

for da, db, label in CHAMPIONS:
    print(f"\n================ {label} ================")
    cell_rows = []
    gene_hits = {}
    gene_lfc_records = []
    hpne_sa, hpne_sb = None, None

    for c in CELL_ORDER:
        sub_c = df[df["cell"] == c]
        res = eval_pair_cell(sub_c, da, db)
        if res is None:
            continue
        is_h = (c == "hTERT-HPNE")
        cell_rows.append({
            "cell": c, "tissue": "SAGLIKLI" if is_h else "KANSER",
            "trap_AB": res["trap_AB"], "trap_BA": res["trap_BA"],
            "asymmetry": res["asymmetry"], "closed_AB": res["closed_AB"], "closed_BA": res["closed_BA"],
        })
        if is_h:
            hpne_sa, hpne_sb = res["sa"], res["sb"]
        else:
            for g in res["genes_AB"]:
                gene_hits.setdefault(g, []).append(c)
                a_v = float(res["sa"].loc[g, "lfc"])
                b_v = float(res["sb"].loc[g, "lfc"])
                gene_lfc_records.append({"gene": g, "cell": c, "A_lfc": a_v, "B_lfc": b_v, "impact": -a_v * b_v})

    cdf = pd.DataFrame(cell_rows)
    canc = cdf[cdf["tissue"] == "KANSER"]
    hlth = cdf[cdf["tissue"] == "SAGLIKLI"]
    n_c = len(canc)
    n_pos = int((canc["trap_AB"] > 0).sum())
    n_asym_pos = int((canc["asymmetry"] > 0).sum())
    p_sign = (0.5 ** n_c) if n_pos == n_c else np.nan
    p_asym = exact_paired_perm_p(canc["asymmetry"].values)
    hpne_ab = float(hlth["trap_AB"].iloc[0]) if not hlth.empty else np.nan
    p_vs_hpne = exact_paired_perm_p((canc["trap_AB"].values - hpne_ab)) if not np.isnan(hpne_ab) else np.nan

    print(f"  Kanser pozitif: {n_pos}/{n_c} (Kanser Ort A->B: {canc['trap_AB'].mean():+.3f} vs Ters B->A: {canc['trap_BA'].mean():+.3f} vs Sağlıklı HPNE: {hpne_ab:+.3f})")
    print(f"  Yön Asimetrisi (A->B > B->A): {n_asym_pos}/{n_c} hat | Kesin Permütasyon p = {p_asym:.4f}")
    print(f"  Kanser > Sağlıklı (hTERT-HPNE) Ayrışma p = {p_vs_hpne:.4f}")
    print(cdf.round(3).to_string(index=False))

    # Çekirdek ortak kaçış genleri (en az 3 kanser hattında ortak)
    g_rec_df = pd.DataFrame(gene_lfc_records)
    core_df = pd.DataFrame()
    if not g_rec_df.empty:
        core_df = g_rec_df.groupby("gene", as_index=False).agg(
            n_cancer_lines=("cell", "nunique"),
            mean_A_lfc=("A_lfc", "mean"),
            mean_B_lfc=("B_lfc", "mean"),
            mean_impact=("impact", "mean"),
            cells=("cell", lambda s: ",".join(sorted(s))),
        )
        if hpne_sa is not None and hpne_sb is not None:
            core_df["HPNE_A_lfc"] = core_df["gene"].map(lambda g: float(hpne_sa.loc[g, "lfc"]) if g in hpne_sa.index else 0.0)
            core_df["HPNE_B_lfc"] = core_df["gene"].map(lambda g: float(hpne_sb.loc[g, "lfc"]) if g in hpne_sb.index else 0.0)
            core_df["HPNE_closed"] = core_df["gene"].map(
                lambda g: (g in hpne_sa.index and g in hpne_sb.index and hpne_sa.loc[g, "padj"] < 0.05 and hpne_sa.loc[g, "lfc"] >= 0.5 and hpne_sb.loc[g, "padj"] < 0.05 and hpne_sb.loc[g, "lfc"] <= -0.35)
            )
        core_df = core_df.sort_values(["n_cancer_lines", "mean_impact"], ascending=[False, False]).reset_index(drop=True)

        min_lines = 3 if n_c >= 5 else 2
        conserved = core_df[core_df["n_cancer_lines"] >= min_lines]
        safe_key = norm(da) + "_" + norm(db)
        core_df.to_csv(f"results/core_escape_genes_{safe_key}.csv", index=False)

        print(f"\n  >>> ORTAK PAN-KANSER KAÇIŞ GENLERİ (>= {min_lines}/{n_c} kanser hattında ortak: {len(conserved)} gen | HPNE'de kapanan: {int(conserved['HPNE_closed'].sum()) if 'HPNE_closed' in conserved else 0})")
        print(conserved[["gene", "n_cancer_lines", "mean_A_lfc", "mean_B_lfc", "HPNE_A_lfc", "HPNE_B_lfc", "cells"]].head(12).round(2).to_string(index=False))

        # Enrichr yolak zenginleştirmesi
        enrich_genes = conserved["gene"].head(150).tolist()
        edf = run_enrichr(enrich_genes, label)
        if not edf.empty:
            edf.to_csv(f"results/pathways_{safe_key}.csv", index=False)
            sig_p = edf[edf["adj_pval"] < 0.10]
            show_p = sig_p if len(sig_p) >= 3 else edf.head(8)
            print(f"\n  >>> ZENGİNLEŞTİRİLMİŞ BİYOLOJİK YOLAKLAR (Enrichr, {len(enrich_genes)} çekirdek gen):")
            print(show_p[["library", "pathway", "adj_pval", "n_genes", "genes"]].head(8).to_string(index=False))
        else:
            edf = pd.DataFrame()

        pair_results[label] = {"cdf": cdf, "core": conserved, "enrich": edf, "p_asym": p_asym, "p_vs_hpne": p_vs_hpne, "da": da, "db": db}

        md.append(f"## {label}\n")
        md.append(f"- **Kanser tutarlılığı:** {n_pos}/{n_c} hat pozitif | **Kanser Ort ($A\\to B$):** `{canc['trap_AB'].mean():+.3f}` | **Ters Sıra ($B\\to A$):** `{canc['trap_BA'].mean():+.3f}` | **Sağlıklı (`hTERT-HPNE`):** `{hpne_ab:+.3f}`")
        md.append(f"- **Yön Asimetrisi Permütasyon p-değeri:** `p = {p_asym:.4f}` | **Kanser > Sağlıklı p-değeri:** `p = {p_vs_hpne:.4f}`")
        md.append(f"- **Ortak Pan-Kanser Çekirdek Geni ($\\ge {min_lines}$ hat):** **{len(conserved)} gen** (`hTERT-HPNE`'de kapanan: `{int(conserved['HPNE_closed'].sum())}`)\n")
        md.append("| Gen | Kanser Hattı | Ort. A LFC | Ort. B LFC | HPNE A | HPNE B |")
        md.append("|---|---:|---:|---:|---:|---:|")
        for _, r in conserved.head(12).iterrows():
            md.append(f"| {r['gene']} | {int(r['n_cancer_lines'])}/{n_c} | {r['mean_A_lfc']:+.2f} | {r['mean_B_lfc']:+.2f} | {r['HPNE_A_lfc']:+.2f} | {r['HPNE_B_lfc']:+.2f} |")
        if not edf.empty:
            md.append("\n**Zenginleştirilmiş Biyolojik Yolaklar (Enrichr):**\n")
            md.append("| Veritabanı | Yolak | FDR (adj. p) | Gen Sayısı | Örnek Genler |")
            md.append("|---|---|---:|---:|---|")
            for _, r in edf.head(8).iterrows():
                md.append(f"| {r['library']} | {r['pathway']} | {r['adj_pval']:.2e} | {int(r['n_genes'])} | {r['genes']} |")
        md.append("")

# --- YAYIN KALİTESİNDE FİGÜR 3 (2x2: İKİ PAN-KANSER ŞAMPİYONU İÇİN ASİMETRİ + ÇEKİRDEK GENLER) ---
main_labels = [x[2] for x in CHAMPIONS[:2] if x[2] in pair_results]
if len(main_labels) == 2:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2))
    for row_i, lbl in enumerate(main_labels):
        pr = pair_results[lbl]
        cdf = pr["cdf"]
        core = pr["core"].head(10).iloc[::-1]
        da_s = pr["da"].split(" ")[0]
        db_s = pr["db"]

        # Sol: A->B vs B->A Asimetri (Tüm hatlar + hTERT-HPNE)
        ax_l = axes[row_i, 0]
        x = np.arange(len(cdf))
        w = 0.36
        colors_ab = ["#0f766e" if t == "SAGLIKLI" else "#dc2626" for t in cdf["tissue"]]
        ax_l.bar(x - w/2, cdf["trap_AB"], width=w, color=colors_ab, alpha=0.88, label=f"Doğru Sıra: {da_s} → {db_s}")
        ax_l.bar(x + w/2, cdf["trap_BA"], width=w, color="#94a3b8", alpha=0.85, label=f"Ters Sıra: {db_s} → {da_s}")
        ax_l.axhline(0, color="#111827", linewidth=0.9)
        if "hTERT-HPNE" in set(cdf["cell"]):
            ax_l.axvline(len(cdf) - 1.5, color="#0f766e", linestyle="--", linewidth=1.6)
        ax_l.set_xticks(x)
        xlabels = ["★ hTERT-HPNE\n(SAĞLIKLI)" if c == "hTERT-HPNE" else c for c in cdf["cell"]]
        ax_l.set_xticklabels(xlabels, rotation=24, ha="right", fontsize=8.3)
        ax_l.set_ylabel("Tüm Genom LFC Tuzak Skoru")
        ax_l.set_title(f"{lbl}\nYön Asimetrisi p={pr['p_asym']:.4f} | Kanser>HPNE p={pr['p_vs_hpne']:.4f}", fontsize=10.2, fontweight="bold")
        ax_l.legend(loc="upper right", fontsize=8)
        ax_l.grid(axis="y", linestyle=":", alpha=0.5)

        # Sağ: Ortak Pan-Kanser Çekirdek Kaçış Genleri (Kanser Ort. vs Sağlıklı HPNE)
        ax_r = axes[row_i, 1]
        y = np.arange(len(core))
        ax_r.barh(y, core["mean_A_lfc"], height=0.60, color="#dc2626", alpha=0.86, label=f"Kanser Ort.: {da_s} açıyor")
        ax_r.barh(y, core["mean_B_lfc"], height=0.60, color="#2563eb", alpha=0.86, label=f"Kanser Ort.: {db_s} kapatıyor")
        ax_r.scatter(core["HPNE_A_lfc"], y + 0.14, color="#0f766e", marker="D", s=34, zorder=5, label="Sağlıklı HPNE (A)")
        ax_r.scatter(core["HPNE_B_lfc"], y - 0.14, color="#14b8a6", marker="s", s=34, zorder=5, label="Sağlıklı HPNE (B)")
        ax_r.axvline(0, color="#111827", linewidth=0.9)
        ax_r.set_yticks(y)
        n_c_tot = int((cdf["tissue"] == "KANSER").sum())
        ax_r.set_yticklabels([f"{g} ({int(n)}/{n_c_tot} hat)" for g, n in zip(core["gene"], core["n_cancer_lines"])], fontsize=8.3)
        ax_r.set_xlabel("Ortalama log2FoldChange (Tüm Kanserde Ortak Kaçış Genleri)")
        ax_r.set_title(f"Korunmuş Pan-Kanser Çekirdek Kaçış İmzası ({da_s} → {db_s})", fontsize=10.2, fontweight="bold")
        ax_r.legend(loc="lower right", fontsize=7.5)
        ax_r.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig_path = "results/figures/fig3_pancancer_mechanism_and_asymmetry.png"
    plt.savefig(fig_path)
    plt.close()
    md.append(f"![Figür 3: Pan-Kanser Mekanizma ve Asimetri](figures/fig3_pancancer_mechanism_and_asymmetry.png)\n")
    print(f"\nFigür 3 kaydedildi: {fig_path}")
    subprocess.run(["open", fig_path], check=False)

with open("results/stage2_mechanistic_proof.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")
print("Rapor kaydedildi: results/stage2_mechanistic_proof.md")