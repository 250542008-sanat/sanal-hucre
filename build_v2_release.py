import os
import re
import html
import shutil
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("deliverables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
BT = "`" * 3

# --- 1) TCGA KLİNİK KAPSAM FİGÜRÜNDEKİ LEJANT ÇAKIŞMASINI DÜZELT ---
cov_df = pd.read_csv("results/v2_tcga_clinical_coverage.csv")
tot_pts = int(cov_df["n_sequenced"].sum())
tot_cov = int(cov_df["total_biomarker_n"].sum())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
x = np.arange(len(cov_df))
w = 0.54
p_kras = cov_df["kras_pct"].values
p_braf = cov_df["braf_v600e_pct"].values + cov_df["dual_pct"].values
p_wt = cov_df["wt_pct"].values

ax1.bar(x, p_kras, width=w, color="#dc2626", alpha=0.90, edgecolor="#111827", linewidth=0.6,
        label="KRAS-mutant -> Arm 1: AZD-8055 → Abemaciclib (p = 0.0081)")
ax1.bar(x, p_braf, width=w, bottom=p_kras, color="#7c3aed", alpha=0.90, edgecolor="#111827", linewidth=0.6,
        label="BRAF V600E-mutant -> Arm 2: LY-2584702 → PH-797804")
ax1.bar(x, p_wt, width=w, bottom=p_kras + p_braf, color="#cbd5e1", alpha=0.85, edgecolor="#111827", linewidth=0.6,
        label="KRAS/BRAF-V600E WT (Pan-genotype backup arm)")

for i, r in cov_df.iterrows():
    if r["kras_pct"] >= 8:
        ax1.text(i, r["kras_pct"] / 2, f"KRAS\n{r['kras_pct']:.1f}%\n(n={int(r['kras_n'])})",
                 ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
    bv = r["braf_v600e_pct"] + r["dual_pct"]
    if bv >= 6:
        ax1.text(i, r["kras_pct"] + bv / 2, f"BRAF V600E\n{bv:.1f}%",
                 ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
    elif bv > 0.5:
        ax1.annotate(f"BRAF V600E: {bv:.1f}%", xy=(i, r["kras_pct"] + bv),
                     xytext=(i, r["kras_pct"] + bv + 8.5), ha="center",
                     fontsize=7.6, fontweight="bold", color="#6d28d9",
                     arrowprops=dict(arrowstyle="->", color="#6d28d9", lw=1.0))
    ax1.text(i, 102.5, f"Biomarker Eligible:\n{r['total_biomarker_pct']:.1f}% ({int(r['total_biomarker_n'])}/{int(r['n_sequenced'])})",
             ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0f172a")

ax1.set_xticks(x)
ax1.set_xticklabels([f"{r['label']}\n(N = {int(r['n_sequenced'])})" for _, r in cov_df.iterrows()], fontsize=8.8, fontweight="bold")
ax1.set_ylabel("Percentage of Sequenced TCGA Patients (%)", fontsize=9.3, fontweight="bold")
ax1.set_ylim(0, 118)
ax1.set_xlim(-0.52, len(cov_df) - 0.48)
ax1.set_title("A. Real-World TCGA Patient Eligibility for Two-Arm Sequential Traps", fontsize=10.5, fontweight="bold")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=8.0, frameon=True)
ax1.grid(axis="y", linestyle=":", alpha=0.45)

y_pos = np.arange(len(cov_df))
ax2.barh(y_pos, cov_df["kras_n"], height=0.52, color="#dc2626", alpha=0.90, edgecolor="#111827", linewidth=0.5, label="Arm 1: KRAS-mutant")
ax2.barh(y_pos, cov_df["braf_v600e_n"] + cov_df["dual_n"], left=cov_df["kras_n"], height=0.52, color="#7c3aed", alpha=0.90, edgecolor="#111827", linewidth=0.5, label="Arm 2: BRAF V600E-mutant")
for i, r in cov_df.iterrows():
    ax2.text(r["total_biomarker_n"] + 8, i, f"{int(r['total_biomarker_n'])} pts ({r['total_biomarker_pct']:.1f}%)",
             va="center", fontsize=8.6, fontweight="bold", color="#0f172a")
ax2.set_yticks(y_pos)
ax2.set_yticklabels([r["label"] for _, r in cov_df.iterrows()], fontsize=8.8, fontweight="bold")
ax2.invert_yaxis()
ax2.set_xlim(0, float(cov_df["total_biomarker_n"].max()) * 1.40)
ax2.set_xlabel("Biomarker-Matched TCGA Patients (Count)", fontsize=9.3, fontweight="bold")
ax2.set_title(f"B. Total Addressable Cohort Volume\n({tot_cov} / {tot_pts} Patients = {100*tot_cov/tot_pts:.1f}% Across 3 Solid Tumors)", fontsize=10.3, fontweight="bold")
ax2.legend(loc="lower right", fontsize=8.2)
ax2.grid(axis="x", linestyle=":", alpha=0.45)

plt.tight_layout()
plt.savefig("results/figures/v2_tcga_clinical_coverage.png", bbox_inches="tight", pad_inches=0.22)
plt.close()
print("1) TCGA klinik kapsam figürü çakışmasız yeniden üretildi.")

# --- 2) %100 İNGİLİZCE MEKANİSTİK YOLAK VE ÇEKİRDEK GEN HARİTASI (13 KANSER + HPNE) ---
df_pan = pd.read_parquet("data/pan50_4drugs_plate3.parquet")
CELL_COLS = [
    "COLO 205", "RKO", "HT-29", "SW1417",
    "NCI-H460", "A549", "MIA PaCa-2", "PANC-1", "CFPAC-1", "SW480", "LoVo", "SHP-77", "KATO III",
    "hTERT-HPNE"
]
avail_cells = [c for c in CELL_COLS if c in set(df_pan["cell"].unique())]

fig = plt.figure(figsize=(16.2, 7.2))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.30)
ax1 = fig.add_subplot(gs[0, 0])

def pick_pw(fpath, pair_lbl, color, kws, max_n=3):
    if not os.path.exists(fpath):
        return []
    pdf = pd.read_csv(fpath)
    out, seen = [], set()
    for _, r in pdf.iterrows():
        pname, lib = str(r["pathway"]), str(r["library"])
        if any(k in pname.lower() for k in kws):
            short = re.sub(r"\s*R-HSA-\d+|\s*\(GO:\d+\)", "", pname).strip()
            if len(short) > 42:
                short = "Respiratory Electron Transport & ATP" if "respiratory electron" in short.lower() else short[:40] + "..."
            if (pair_lbl, short.lower()) in seen:
                continue
            seen.add((pair_lbl, short.lower()))
            tag = "KEGG" if "KEGG" in lib else ("Hallmark" if "Hallmark" in lib else "Reactome")
            out.append({"label": f"[{pair_lbl}]\n{short} ({tag})", "mlog10": -np.log10(max(float(r["adj_pval"]), 1e-30)),
                        "n_genes": int(r["n_genes"]), "color": color, "adj_p": float(r["adj_pval"])})
            if len(out) >= max_n:
                break
    return out

pw_items = (
    pick_pw("results/pathways_ly2584702tosylatesalt_ph797804.csv", "LY-2584702→PH-797804", "#dc2626", ["oxidative", "thermogenesis", "respiratory electron"], 3)
    + pick_pw("results/pathways_azd8055_abemaciclib.csv", "AZD-8055→Abemaciclib", "#2563eb", ["interleukin-9", "interleukin-21", "interleukin-2"], 3)
    + pick_pw("results/pathways_palbociclib_ph797804.csv", "Palbociclib→PH-797804", "#7c3aed", ["interferon alpha/beta", "interferon gamma"], 2)
)
pw_df = pd.DataFrame(pw_items).iloc[::-1].reset_index(drop=True)
y_pw = np.arange(len(pw_df))
ax1.barh(y_pw, pw_df["mlog10"], height=0.62, color=pw_df["color"], alpha=0.88, edgecolor="#111827", linewidth=0.5)
ax1.axvline(-np.log10(0.05), color="#0f766e", linestyle="--", linewidth=1.3, label="FDR = 0.05 threshold")
ax1.set_yticks(y_pw)
ax1.set_yticklabels(pw_df["label"], fontsize=7.8)
ax1.set_xlabel("-log10(Adjusted p-value, Enrichr)", fontsize=9.2, fontweight="bold")
ax1.set_title("A. Conserved Escape Pathway Enrichment\n(OXPHOS/Ferroptosis & JAK1/STAT5B & IFN)", fontsize=10.3, fontweight="bold")
for i, r in pw_df.iterrows():
    ax1.text(r["mlog10"] + 0.25, i, f"p={r['adj_p']:.1e} ({r['n_genes']}g)", va="center", fontsize=7.4, fontweight="bold")
ax1.set_xlim(0, float(pw_df["mlog10"].max()) * 1.35)
ax1.legend(loc="lower right", fontsize=8)
ax1.grid(axis="x", linestyle=":", alpha=0.45)

ax2 = fig.add_subplot(gs[0, 1])
MECH_GENES = [
    ("LY-2584702", "PH-797804", "COX7B",   "OXPHOS Complex IV"),
    ("LY-2584702", "PH-797804", "COX4I1",  "OXPHOS Complex IV"),
    ("LY-2584702", "PH-797804", "NDUFA13", "OXPHOS Complex I"),
    ("LY-2584702", "PH-797804", "NDUFB10", "OXPHOS Complex I"),
    ("LY-2584702", "PH-797804", "ATP5PD",  "OXPHOS Complex V"),
    ("LY-2584702", "PH-797804", "UQCRB",   "OXPHOS Complex III"),
    ("LY-2584702", "PH-797804", "GPX4",    "Ferroptosis Shield"),
    ("LY-2584702", "PH-797804", "GPX1",    "ROS Defense"),
    ("LY-2584702", "PH-797804", "ISG15",   "Core Stress Escape"),
    ("AZD-8055",   "Abemaciclib", "OPTN",  "Selective Autophagy"),
    ("AZD-8055",   "Abemaciclib", "JAK1",  "JAK/STAT Survival"),
    ("AZD-8055",   "Abemaciclib", "STAT5B","JAK/STAT Survival"),
    ("AZD-8055",   "Abemaciclib", "BCAS3", "Autophagosome"),
    ("AZD-8055",   "Abemaciclib", "KLHL24","Core Stress Escape"),
]

mat = np.full((len(MECH_GENES), len(avail_cells)), np.nan)
for i, (da, db, g, _) in enumerate(MECH_GENES):
    for j, c in enumerate(avail_cells):
        sa = df_pan[(df_pan["cell"] == c) & (df_pan["drug"] == da) & (df_pan["gene_name"] == g)]
        sb = df_pan[(df_pan["cell"] == c) & (df_pan["drug"] == db) & (df_pan["gene_name"] == g)]
        if not sa.empty and not sb.empty:
            mat[i, j] = -(float(np.clip(sa["lfc"].iloc[0], -6, 6)) * float(np.clip(sb["lfc"].iloc[0], -6, 6)))

vmax = max(2.5, float(np.nanpercentile(mat, 95)))
im = ax2.imshow(np.nan_to_num(mat, nan=0.0), cmap="RdYlBu_r", aspect="auto", vmin=-0.8, vmax=vmax)
ax2.set_xticks(np.arange(len(avail_cells)))
ax2.set_xticklabels(["★ hTERT-HPNE\n(HEALTHY)" if c == "hTERT-HPNE" else c for c in avail_cells], rotation=35, ha="right", fontsize=7.8, fontweight="bold")
for lbl in ax2.get_xticklabels():
    if "HEALTHY" in lbl.get_text():
        lbl.set_color("#0f766e")
ax2.set_yticks(np.arange(len(MECH_GENES)))
ax2.set_yticklabels([f"{g}  [{role}]" for _, _, g, role in MECH_GENES], fontsize=7.9)
ax2.axhline(8.5, color="#111827", linewidth=2.0)
ax2.axvline(len(avail_cells) - 1.5, color="#0f766e", linewidth=2.3, linestyle="--")

for i in range(len(MECH_GENES)):
    for j in range(len(avail_cells)):
        v = mat[i, j]
        txt = "-" if np.isnan(v) else f"{v:+.1f}"
        col = "white" if (not np.isnan(v) and (v > vmax * 0.62 or v < -0.55)) else "#111827"
        ax2.text(j, i, txt, ha="center", va="center", fontsize=6.6, color=col, fontweight="bold" if txt != "-" else "normal")

plt.colorbar(im, ax=ax2, fraction=0.036, pad=0.02, label="Escape Closure Power (-LFC_A × LFC_B)")
ax2.set_title("B. Pan-Cancer vs. Healthy Core Mechanistic Gene Map\n(Top: LY-2584702→PH-797804 | Bottom: AZD-8055→Abemaciclib)", fontsize=10.3, fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/v2_mechanistic_pathways_en.png", bbox_inches="tight", pad_inches=0.2)
plt.close()
print("2) İngilizce mekanistik figür üretildi: results/figures/v2_mechanistic_pathways_en.png")

# --- 3) AÇIK KAYNAKLI SEQTRAP v2.0 CLI ARACI (seqtrap.py) ---
seqtrap_code = '''#!/usr/bin/env python3
"""
SeqTrap v2.0 — Open-Source Asymmetric Sequential Drug Trap Discovery Engine.
Computes zero-noise, ribosome-depleted directional trap scores T(A -> B),
order asymmetry (A -> B vs. B -> A), and healthy-tissue selectivity on
differential expression tables (Parquet/CSV).
"""
import argparse
import math
import re
import numpy as np
import pandas as pd

HK_REGEX = re.compile(
    r"^(RPL|RPS|MRPL|MRPS|MT-|MALAT1|NEAT1|EEF1|EEF2|TPT1|FTL|FTH1|ACTB|ACTG1|GAPDH|TMSB|HSP90|HSPA|UBA52|FAU|B2M)"
)

def load_data(path, min_basemean=15.0):
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    if "log2FoldChange" in df.columns and "lfc" not in df.columns:
        df = df.rename(columns={"log2FoldChange": "lfc"})
    if "Cell_Name_Vevo" in df.columns and "cell" not in df.columns:
        df = df.rename(columns={"Cell_Name_Vevo": "cell"})
    df = df[~df["gene_name"].astype(str).str.match(HK_REGEX)].copy()
    if "baseMean" in df.columns:
        df = df[df["baseMean"] >= min_basemean].copy()
    df["padj"] = df["padj"].fillna(1.0)
    return df

def score_ordered_pair(sub_cell, drug_a, drug_b, lfc_thresh=0.5, padj_thresh=0.05):
    sa = sub_cell[sub_cell["drug"] == drug_a].set_index("gene_name")
    sb = sub_cell[sub_cell["drug"] == drug_b].set_index("gene_name")
    if sa.empty or sb.empty:
        return None
    def _trap(s1, s2):
        op = s1[(s1["padj"] < padj_thresh) & (s1["lfc"] >= lfc_thresh)]
        if len(op) < 5:
            return 0.0, len(op), 0
        l1 = op["lfc"].clip(-6, 6)
        l2 = s2["lfc"].reindex(op.index).fillna(0.0).clip(-6, 6)
        p2 = s2["padj"].reindex(op.index).fillna(1.0)
        n_cl = int(((p2 < padj_thresh) & (l2 <= -0.35)).sum())
        return -float(np.mean(l1.values * l2.values)), len(op), n_cl
    t_ab, op_ab, cl_ab = _trap(sa, sb)
    t_ba, _, _ = _trap(sb, sa)
    return {"trap_AB": t_ab, "trap_BA": t_ba, "asymmetry": t_ab - t_ba, "open_AB": op_ab, "closed_AB": cl_ab}

def sign_test_p(k, n):
    return sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n) if n > 0 else np.nan

def main():
    ap = argparse.ArgumentParser(description="SeqTrap v2.0: Asymmetric Sequential Drug Trap Scorer")
    ap.add_argument("--data", default="data/pan50_4drugs_plate3.parquet", help="Parquet or CSV perturbation file")
    ap.add_argument("--drug-a", required=True, help="Primer drug A name")
    ap.add_argument("--drug-b", required=True, help="Finisher drug B name")
    ap.add_argument("--healthy", default="hTERT-HPNE", help="Non-malignant control cell line name")
    ap.add_argument("--out", default="", help="Optional output CSV path")
    args = ap.parse_args()

    df = load_data(args.data)
    rows = []
    for cell, sub in df.groupby("cell"):
        res = score_ordered_pair(sub, args.drug_a, args.drug_b)
        if res:
            rows.append({"cell": cell, "tissue": "HEALTHY" if args.healthy.lower() in cell.lower() else "CANCER", **res})
    out_df = pd.DataFrame(rows).sort_values("trap_AB", ascending=False)
    if out_df.empty:
        print("No matching drug pair found in dataset.")
        return

    canc = out_df[out_df["tissue"] == "CANCER"]
    hlth = out_df[out_df["tissue"] == "HEALTHY"]
    n_pos = int((canc["trap_AB"] > 0).sum())
    print(f"=== SeqTrap v2.0 | {args.drug_a} -> {args.drug_b} ===")
    print(f"Cancer Positive: {n_pos}/{len(canc)} (Sign-test p = {sign_test_p(n_pos, len(canc)):.2e})")
    print(f"Mean Cancer T(A->B): {canc['trap_AB'].mean():+.3f} | Mean Reverse T(B->A): {canc['trap_BA'].mean():+.3f}")
    if not hlth.empty:
        print(f"Healthy Control ({args.healthy}): {hlth['trap_AB'].iloc[0]:+.3f}")
    print("\n" + out_df.round(4).to_string(index=False))
    if args.out:
        out_df.to_csv(args.out, index=False)
        print(f"\nSaved to {args.out}")

if __name__ == "__main__":
    main()
'''
with open("seqtrap.py", "w", encoding="utf-8") as f:
    f.write(seqtrap_code.strip() + "\n")
print("3) Açık kaynaklı CLI motoru oluşturuldu: seqtrap.py")

# --- 4) FINAL v2.0 İNGİLİZCE MAKALE (PAPER_DRAFT_v2.md) ---
paper_v2 = """# SeqTrap v2.0: Transcriptome-Guided Discovery of Biomarker-Stratified Asymmetric Sequential Drug Traps Targeting OXPHOS/GPX4 and JAK1/STAT5B–Autophagy Axes

**Author:** Mustafa Şahingöz (Department of Software Engineering, Fırat University)  
**Open-Source Platform & Repository:** `https://github.com/250542008-sanat/sanal-hucre` (`SeqTrap v2.0`)  
**Status:** Computational Preprint v2.0 — Ready for Wet-Lab (*In Vitro*) Validation & Zenodo Archival

---

## Abstract

**Background:** Adaptive resistance to targeted cancer therapy frequently operates through reversible transcriptional rewiring rather than immediate de novo mutations. Sequential ("one-two punch") therapy ($A \\to B$) seeks to exploit drug-induced escape states with a second counter-perturbation while sparing non-malignant tissues, yet scalable biomarker-stratified discovery across tumor lineages remains scarce.

**Methods:** We developed **SeqTrap**, a zero-noise, ribosome/housekeeping-depleted discovery engine applied to Tahoe-100M single-cell pseudobulk perturbation profiles (Plate 3, `5.0 µM`; `baseMean >= 15`, `padj < 0.05`, clipped effect-size `log2FoldChange` scoring, directional asymmetry $T(A \\to B) > T(B \\to A)$, DrugComb novelty filtering, and permutation FDR control). Candidates discovered in `PANC-1` and `A549` versus non-malignant human pancreatic ductal cells (`hTERT-HPNE`) were validated across a **13-line pan-cancer atlas** spanning five organs, stratified by **KRAS** and **BRAF V600E** driver genotypes, and projected onto **1,279 sequenced real-world TCGA patients** (`PAAD`, `COADREAD`, `LUAD`).

**Results:** Two DrugComb-novel, mTOR/p70S6K-primed sequential traps achieved pan-cancer replication with complete silencing in healthy `hTERT-HPNE` controls:
1. **`LY-2584702` (p70S6K) $\\to$ `PH-797804` (p38 MAPK):** Replicated in **12/12 cancer lines (100%)** across five organs (sign-test `p = 2.44 × 10⁻⁴`, permutation `p = 3.20 × 10⁻⁴`, peak in `COLO 205` `+0.80` and `NCI-H460` `+0.53`) versus healthy `hTERT-HPNE` (`-0.24`). Conserved escape collapse targeted nuclear-encoded **mitochondrial OXPHOS** subunits (`COX7B`, `COX4I1`, `NDUFA13`, `NDUFB10`, `ATP5PD`, `UQCRB`; KEGG `adj. p = 2.30 × 10⁻¹⁶`) and the **ferroptosis/ROS shield `GPX4`/`GPX1`**.
2. **`AZD-8055` (mTORC1/2) $\\to$ `Abemaciclib` (FDA-approved CDK4/6):** Replicated in **12/13 cancer lines** (permutation `p = 1.60 × 10⁻⁴`, `3/3` pancreatic lines positive) versus organ-matched healthy `hTERT-HPNE` (`-0.12`). Conserved closure centered on **`OPTN`-mediated selective autophagy** and **`JAK1/STAT5B` survival signaling** (Reactome `adj. p = 0.030`).
3. **Precision Oncology Biomarker & Real-World Eligibility:** `AZD-8055 → Abemaciclib` showed a **5-fold enrichment in `KRAS`-mutant tumors** (`+0.150`, `n = 8`) over `BRAF V600E`-mutant tumors (`+0.029`, `n = 4`; one-sided Mann-Whitney `p = 0.0081`), whereas the lone `AZD-8055 → Abemaciclib`-resistant line (`COLO 205`, `BRAF V600E`, `-0.10`) was the #1 responder to `LY-2584702 → PH-797804` (`+0.80`). Across TCGA Pan-Cancer Atlas cohorts, this two-arm decision tree directly addresses **43.6% of real-world patients (`558 / 1,279`)**, including **65.4% in pancreatic (`PAAD`)**, **49.4% in colorectal (`COADREAD`)**, and **31.3% in lung adenocarcinoma (`LUAD`)**. Importantly, baseline untreated TCGA survival analysis (`PAAD n = 176`, `LUAD n = 497`) showed no prognostic separation (`p > 0.28`), confirming that these escape signatures represent **drug-induced conditional vulnerabilities** rather than static baseline prognosis markers.

**Conclusions:** Suppressing mTOR/p70S6K signaling exposes genotype-stratified, cancer-selective sequential vulnerabilities amenable to immediate *in vitro* validation using clinically advanced or FDA-approved finishers.

---

## 1. Introduction

Drug-tolerant persister (DTP) states enable solid tumors to survive targeted pathway inhibition long before acquiring fixed resistance mutations. Blocking anabolic mTOR/p70S6K signaling drives tumors toward compensatory mitochondrial oxidative phosphorylation (OXPHOS), `GPX4`-dependent ferroptosis protection, selective autophagy, and compensatory cytokine/kinase signaling.

Simultaneous drug combinations often fail clinically due to overlapping toxicity in normal tissues. **Asymmetric sequential therapy ($A \\to B$)** instead uses Primer $A$ to funnel cancer cells into a uniform transcriptional escape state and Finisher $B$ to selectively collapse that state. Leveraging the **Tahoe-100M** single-cell perturbation atlas, we developed **SeqTrap v2.0** to systematically isolate order-dependent, genotype-stratified sequential vulnerabilities that remain silent in non-malignant human epithelium.

---

## 2. Methods

### 2.1 Zero-Noise Filtering and Asymmetric Trap Scoring
Tahoe-100M pseudobulk DESeq2 profiles (`Plate 3`, uniform `5.0 µM`) were pre-filtered to eliminate low-count fold-change inflation (`baseMean >= 15`, `padj < 0.05`) and ribosomal/mitochondrial/housekeeping transcripts (`RPL*`, `RPS*`, `MRPL*`, `MRPS*`, `MT-*`, `MALAT1`, `EEF1*`, `ACTB`, `GAPDH`, `HSP90*`, `B2M`, etc.). For an ordered pair $(A \\to B)$, the adaptive escape gene set `E_A` was defined as genes upregulated by Primer $A$ (`padj_A < 0.05`, `LFC_A >= 0.5`). Using clipped effect sizes (`[-6, +6]`) to remove cell-count (`n_cells_trt`) bias, the directed trap score was defined as:

$$T(A \\to B) = -\\frac{1}{|E_A|} \\sum_{g \\in E_A} \\text{LFC}_A(g) \\cdot \\text{LFC}_B(g)$$

Order specificity was quantified via directional asymmetry `Δ_asym = T(A → B) - T(B → A)`. Discovery was restricted to `PANC-1` and `A549` benchmarked against healthy pancreatic `hTERT-HPNE` with `2,000`-iteration permutation FDR control and DrugComb novelty verification.

### 2.2 Pan-Cancer Expansion, Driver Stratification, and TCGA Translation
Lead pairs were evaluated across **13 cancer lines** spanning five organs (`Pancreas`, `Lung`, `Colon`, `Gastric`, `Breast`) and healthy `hTERT-HPNE`. One-sided binomial sign tests and `50,000`-iteration paired sign-flip permutation tests assessed pan-cancer replication, asymmetry, and cancer-over-healthy selectivity. Lines were stratified by CCLE/DepMap driver mutations (`KRAS` vs. `BRAF V600E`) using one-sided Mann-Whitney U tests. Conserved escape signatures were analyzed via Enrichr (KEGG, MSigDB Hallmark, Reactome) and evaluated on **TCGA Pan-Cancer Atlas** patient cohorts via cBioPortal for both real-world mutational eligibility (`PAAD`, `COADREAD`, `LUAD`; `N = 1,279`) and untreated baseline Kaplan-Meier survival (`PAAD n = 176`, `LUAD n = 497`).

---

## 3. Results

### 3.1 Pan-Cancer Replication Across Five Solid Tumor Lineages
Both mTOR/p70S6K-primed traps replicated robustly across the expanded pan-cancer atlas (`Figure 1`) while staying negative in healthy `hTERT-HPNE`:

| Sequential Trap ($A \\to B$) | Clinical Stage | Pan-Cancer Replication | Mean Cancer $T(A \\to B)$ | Healthy `hTERT-HPNE` | Sign-Test $p$ | Paired Perm. $p$ | Core Escape Mechanism |
|---|---|---:|---:|---:|---:|---:|---|
| **`LY-2584702` $\\to$ `PH-797804`** | Phase I $\\to$ Phase II | **12 / 12 (100%)** | `+0.268` | **`-0.237`** | **`2.44 × 10⁻⁴`** | **`3.20 × 10⁻⁴`** | **OXPHOS** (`adj. p = 2.3e-16`) + **`GPX4/GPX1`** ferroptosis shield |
| **`AZD-8055` $\\to$ `Abemaciclib`** | Phase I $\\to$ **FDA Approved** | **12 / 13 (92.3%)** | `+0.105` | **`-0.121`** | **`1.71 × 10⁻³`** | **`1.60 × 10⁻⁴`** | **`OPTN`** selective autophagy + **`JAK1/STAT5B`** (`adj. p = 0.030`) |

### 3.2 Mechanistic Collapse of OXPHOS/GPX4 and JAK1/STAT5B–Autophagy Axes
Enrichr pathway analysis (`Figure 2`) demonstrated that `LY-2584702` induces nuclear-encoded mitochondrial electron transport chain subunits across Complexes I, III, IV, and V (`NDUFA13`, `NDUFB10`, `UQCRB`, `COX7B`, `COX4I1`, `ATP5PD`; KEGG `adj. p = 2.30 × 10⁻¹⁶`) alongside `GPX4`, `GPX1`, and `ISG15`, which `PH-797804` selectively collapses across tumors. Conversely, `AZD-8055 → Abemaciclib` targets `OPTN`-driven selective autophagy, `BCAS3`, `KLHL24`, and `JAK1/STAT5B` cytokine survival (`adj. p = 0.030`), remaining inactive in organ-matched healthy pancreatic `hTERT-HPNE`.

### 3.3 KRAS vs. BRAF V600E Bifurcation & Real-World TCGA Patient Eligibility
Stratifying the atlas by oncogenic driver (`Figure 3`) revealed a sharp complementary bifurcation:
- **`KRAS`-mutant tumors (`n = 8`)** exhibited 5-fold higher sensitivity to `AZD-8055 → Abemaciclib` (`mean = +0.150`) than `BRAF V600E`-mutant tumors (`n = 4`, `mean = +0.029`; **Mann-Whitney `p = 0.0081`**), occupying the top seven ranks (`MIA PaCa-2`, `SHP-77`, `CFPAC-1`, `LoVo`, `PANC-1`, `A549`, `SW480`).
- **`BRAF V600E`-mutant tumors** peaked under `LY-2584702 → PH-797804` (`COLO 205 +0.80`, `RKO +0.44`, `HT-29 +0.26`), rescuing the only line resistant to `AZD-8055 → Abemaciclib` (`COLO 205 -0.10`).
- **TCGA Real-World Coverage (`Figure 4`):** Across `1,279` sequenced TCGA patients, **43.6% (`558 / 1,279`)** directly match this two-arm biomarker split: **65.4% in pancreatic (`PAAD`, `117/179`)**, **49.4% in colorectal (`COADREAD`, `264/534`)**, and **31.3% in lung adenocarcinoma (`LUAD`, `177/566`)**.
- **Induced vs. Baseline Vulnerability (`Supplementary Figure S1`):** Untreated baseline TCGA expression of the `OXPHOS/GPX4` or `OPTN/JAK1/STAT5B` signatures did not stratify overall survival in `TCGA-PAAD` (`p = 0.775`, `p = 0.432`) or `TCGA-LUAD` (`p = 0.381`, `p = 0.283`), supporting the conclusion that these vulnerabilities are **strictly drug-induced** by Primer $A$ rather than pre-existing prognostic confounders.

---

## 4. Discussion and Limitations

By integrating zero-noise transcriptomic trap scoring, pan-cancer external validation, driver-mutation bifurcation, and TCGA cohort sizing, **SeqTrap v2.0** establishes a concrete translational decision tree: `KRAS`-mutant tumors (especially PDAC) prioritize **`AZD-8055 → Abemaciclib`**, whereas `BRAF V600E` and `AZD-8055`-refractory tumors prioritize **`LY-2584702 → PH-797804`**.

**Limitations:** (1) Transcriptomic trap scores are inferred from single-agent perturbations and require physical sequential *in vitro* verification (`A → B` vs. `B → A` vs. `A + B`). (2) Replication was established at `5.0 µM` (`Plate 3`); concentration titration (`0.5–5.0 µM`) is built into our accompanying wet-lab protocol to define the minimal effective stress threshold. (3) Additional primary non-malignant epithelial controls (`BEAS-2B`, `CCD-841`) should complement `hTERT-HPNE` during experimental testing.
"""

with open("PAPER_DRAFT_v2.md", "w", encoding="utf-8") as f:
    f.write(paper_v2.strip() + "\n")

# --- 5) KUSURSUZ 1+1 SAYFALIK ISLAK LABORATUVAR PROTOKOLÜ (WETLAB_PROTOCOL_v2.md) ---
wetlab_v2 = """# Islak Laboratuvar (*In Vitro*) Doğrulama ve İşbirliği Protokolü (v2.0)

**Proje:** `SeqTrap v2.0` ile Tahoe-100M Atlasından Keşfedilen `KRAS`/`BRAF`-Seçici Sıralı ("One-Two Punch") Kanser İlaç Tuzaklarının Hücre Kültüründe Doğrulanması  
**Hazırlayan:** Mustafa Şahingöz (Fırat Üniversitesi, Yazılım Mühendisliği) | **Depo:** `github.com/250542008-sanat/sanal-hucre`

---

## 1. Biyobelirteç-Ayrıştırılmış 2 Öncelikli Aday (DrugComb'da Hiç Denenmemiş, Sıra-Bağımlı)

| Kol & Öncelik | Sıralı Protokol ($A \\to B$) | Klinik Durum | Hedef Genotip & Öncelikli Hatlar | Sağlıklı Kontrol | Hesaplamalı Kanıt & Mekanizma |
|---|---|---|---|---|---|
| **Kol 1 (KRAS)** | **`AZD-8055`** (mTORC1/2) $\\to$ **`Abemaciclib`** (CDK4/6) | Faz 1 + **FDA Onaylı** | **`KRAS`-mutant** (`p = 0.0081`): `MIA PaCa-2`, `PANC-1`, `CFPAC-1` (Pankreas) | `hTERT-HPNE` (Sağlıklı Pankreas) | **12/13 kanser** (`p = 1.6×10⁻⁴`); `OPTN` otofaji + `JAK1/STAT5B` kapanması |
| **Kol 2 (BRAF / Pan)** | **`LY-2584702`** (p70S6K) $\\to$ **`PH-797804`** (p38 MAPK) | Faz 1 + Faz 2 | **`BRAF V600E` & Pan-Kanser**: `COLO 205`, `RKO` (Kolon), `NCI-H460` (Akciğer) | `hTERT-HPNE` (opsiyonel `BEAS-2B`) | **12/12 kanser** (`p = 2.4×10⁻⁴`); Mitokondriyal **OXPHOS** (`adj. p = 2.3×10⁻¹⁶`) + **`GPX4`** |

*Klinik Kapsam (TCGA):* Bu iki kollu karar ağacı gerçek hasta verisinde pankreas kanserinin **%65,4'ünü**, kolorektal kanserin **%49,4'ünü** ve akciğer adenokarsinomunun **%31,3'ünü** (`558 / 1.279` hasta = **%43,6**) doğrudan kapsar.

## 2. Deney Tasarımı (96-Kuyucuklu Plaka — 6 Kol × 3 Biyolojik Tekrar, 1–2 Hafta)

1. **Kontrol (`DMSO`):** 72 saat taşıyıcı kontrolü (`%0.1 DMSO`).
2. **Tekli Primer ($A$):** 24 saat İlaç $A$ $\\to$ yıkama + 48 saat taze besiyeri.
3. **Tekli Finisher ($B$):** 24 saat DMSO $\\to$ 48 saat İlaç $B$.
4. **Eşzamanlı ($A + B$):** 72 saat birlikte uygulama (klasik kombinasyon kıyaslaması).
5. **Ters Sıra ($B \\to A$, Negatif Sıra Kontrolü):** 24 saat İlaç $B$ $\\to$ yıkama $\\to$ 48 saat İlaç $A$.
6. **Hedef Sıralı Tuzak ($A \\to B$, Asıl Hipotez):** 24 saat İlaç $A$ (kaçış programını açma) $\\to$ yıkama $\\to$ 48 saat İlaç $B$.

*Doz Titrasyonu:* Her ilaç için `0.5 µM`, `2.0 µM` ve `5.0 µM` (Tahoe-100M Plate 3 karşılığı) taranarak minimal etkili stres eşiği belirlenir.

## 3. Ölçüm, Başarı Kriterleri ve Ortak Yayın Çıktısı

1. **Birincil Sonlanım (Hücre Canlılığı & Sinerji — 72. Saat):** CellTiter-Glo (veya MTT/CCK-8) ile canlılık ölçülür. Kanser hatlarında **Kol 6 ($A \\to B$)** canlılığının hem tekli kollardan hem de **Ters Sıra ($B \\to A$)** kolundan anlamlı derecede düşük olması (`p < 0.05`, $\\ge %20$ ek öldürme), buna karşın sağlıklı **`hTERT-HPNE`** hattında canlılığın korunması (Terapötik İndeks > 2x) hedeflenir.
2. **Mekanistik Doğrulama (RT-qPCR / Western Blot — 24. ve 48. Saat):** Kol 1 için **`OPTN`**, **`STAT5B`**, **`JAK1`**, `LC3B-II/I`; Kol 2 için **`GPX4`**, **`COX7B`**, **`NDUFA13`**, **`ISG15`** (ve opsiyonel BODIPY-C11 ferroptoz testi) ölçülür.
3. **Beklenen Çıktı:** Pozitif doğrulama halinde hazır durumdaki İngilizce makale (`PAPER_DRAFT_v2.pdf`) ve 5 yayın figürüyle birleştirilerek ortak yazarlı yüksek etkili **Q1 onkoloji / farmakoloji yayını** (veya TÜBİTAK 1001/2209-A projesi) olarak gönderilecektir.
"""

with open("WETLAB_PROTOCOL_v2.md", "w", encoding="utf-8") as f:
    f.write(wetlab_v2.strip() + "\n")

# --- 6) README.md v2.0 VİTRİNİ ---
readme_v2 = """# SeqTrap v2.0 (`sanal-hucre`) — Biomarker-Stratified Asymmetric Sequential Drug Trap Discovery

[![Dataset](https://img.shields.io/badge/Dataset-Tahoe--100M%20%2B%20TCGA-2563eb)](#)
[![Pan-Cancer](https://img.shields.io/badge/Pan--Cancer-12%2F12%20%26%2012%2F13%20Replicated-16a34a)](#)
[![Biomarker](https://img.shields.io/badge/Biomarker-KRAS%20vs%20BRAF%20V600E%20(p%3D0.0081)-7c3aed)](#)
[![TCGA](https://img.shields.io/badge/TCGA%20Coverage-43.6%25%20(558%2F1279%20Patients)-0f766e)](#)

Open-source computational oncology platform for discovering **order-dependent ("one-two punch") sequential cancer therapies** ($A \\to B$) that trap adaptive transcriptional escape states across solid tumors while sparing non-malignant human cells (`hTERT-HPNE`).

---

## Core v2.0 Breakthroughs

| Sequential Trap ($A \\to B$) | Clinical Stage | Pan-Cancer Replication | Healthy `hTERT-HPNE` | Statistical Power | Precision Oncology Biomarker | Conserved Escape Mechanism |
|---|---|---:|---:|---|---|---|
| **`LY-2584702` $\\to$ `PH-797804`** | Phase I $\\to$ Phase II | **12 / 12 (100%)** | **`-0.237`** | Sign `p = 2.44e-04` | **BRAF V600E** & Pan-Genotype (`COLO 205 +0.80`) | **OXPHOS** (`adj. p = 2.3e-16`) + **`GPX4/GPX1`** ferroptosis shield |
| **`AZD-8055` $\\to$ `Abemaciclib`** | Phase I $\\to$ **FDA Approved** | **12 / 13 (92.3%)** | **`-0.121`** | Perm `p = 1.60e-04` | **`KRAS`-mutant** (5x enriched, `p = 0.0081`) | **`OPTN`** selective autophagy + **`JAK1/STAT5B`** (`adj. p = 0.030`) |

- **Real-World Clinical Impact (TCGA Pan-Cancer Atlas):** This two-arm sequential decision tree directly matches **43.6% (`558 / 1,279`)** of sequenced patients across **Pancreatic (`65.4%`)**, **Colorectal (`49.4%`)**, and **Lung Adenocarcinoma (`31.3%`)**.
- **Induced Vulnerability Control:** Baseline untreated TCGA survival (`PAAD n=176`, `LUAD n=497`) shows no separation (`p > 0.28`), confirming drug-induced conditional vulnerability.

---

## Publication Figures (100% English)

### Figure 1 — Pan-Cancer Replication Atlas (13 Cancer Lines vs. Healthy `hTERT-HPNE`)
![Pan-Cancer Atlas](results/figures/v2_pan50_atlas.png)

### Figure 2 — Mechanistic Pathway Enrichment & Core Gene Map
![Mechanistic Pathways](results/figures/v2_mechanistic_pathways_en.png)

### Figure 3 — Precision Oncology Biomarker Bifurcation (`KRAS` vs. `BRAF V600E`, `p = 0.0081`)
![Biomarker Map](results/figures/v2_biomarker_kras_braf.png)

### Figure 4 — Real-World TCGA Patient Eligibility (`558 / 1,279` Patients = `43.6%`)
![TCGA Clinical Coverage](results/figures/v2_tcga_clinical_coverage.png)

---

## Quickstart (`SeqTrap v2.0` CLI)

__BT__bash
# Score any ordered drug pair A -> B on a differential expression table
python seqtrap.py --data data/pan50_4drugs_plate3.parquet --drug-a "AZD-8055" --drug-b "Abemaciclib"
python seqtrap.py --data data/pan50_4drugs_plate3.parquet --drug-a "LY-2584702" --drug-b "PH-797804"
__BT__

## Deliverables
- **Full English Manuscript (v2.0, 5 Figures):** [`PAPER_DRAFT_v2.md`](PAPER_DRAFT_v2.md) | [`deliverables/PAPER_DRAFT_v2.pdf`](deliverables/PAPER_DRAFT_v2.pdf)
- **2-Page Wet-Lab Validation Protocol (Turkish):** [`WETLAB_PROTOCOL_v2.md`](WETLAB_PROTOCOL_v2.md) | [`deliverables/WETLAB_PROTOCOL_v2.pdf`](deliverables/WETLAB_PROTOCOL_v2.pdf)
""".replace("__BT__", BT)

with open("README.md", "w", encoding="utf-8") as f:
    f.write(readme_v2.strip() + "\n")
print("4) README.md v2.0 vitrini güncellendi.")

# --- 7) ALT İNDİS DESTEKLİ TEMİZ HTML -> PDF ÜRETİCİ ---
def inline_fmt(text):
    text = html.escape(text)
    repls = [
        (r"\to", "→"), (r"\ge", "≥"), (r"\le", "≤"), (r"\times", "×"),
        (r"\cdot", "·"), (r"\frac{1}{|E_A|}", "1/|E<sub>A</sub>|"),
        (r"\sum_{g \in E_A}", "Σ<sub>g∈E<sub>A</sub></sub>"),
        (r"\text{LFC}_A(g)", "LFC<sub>A</sub>(g)"), (r"\text{LFC}_B(g)", "LFC<sub>B</sub>(g)"),
        ("E_A", "E<sub>A</sub>"), ("LFC_A", "LFC<sub>A</sub>"), ("LFC_B", "LFC<sub>B</sub>"),
        ("padj_A", "padj<sub>A</sub>"), ("Δ_asym", "Δ<sub>asym</sub>"),
    ]
    for k, v in repls:
        text = text.replace(k, v)
    text = re.sub(r"\$([^$]+)\$", r"<span class='math'>\1</span>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    return text

def md_to_html(md_text):
    lines, out = md_text.splitlines(), []
    in_ul = in_ol = in_table = False
    trows = []

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>"); in_ul = False
        if in_ol:
            out.append("</ol>"); in_ol = False

    def flush_table():
        nonlocal in_table, trows
        if not in_table or not trows:
            return
        out.append("<table>")
        for idx, row in enumerate(trows):
            cells = [c.strip() for c in row.strip().strip("|").split("|")]
            if idx == 1 and all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in cells):
                continue
            tag = "th" if idx == 0 else "td"
            if idx == 0:
                out.append("<thead><tr>" + "".join(f"<{tag}>{inline_fmt(c)}</{tag}>" for c in cells) + "</tr></thead><tbody>")
            else:
                out.append("<tr>" + "".join(f"<{tag}>{inline_fmt(c)}</{tag}>" for c in cells) + "</tr>")
        out.append("</tbody></table>")
        in_table, trows = False, []

    for raw in lines:
        s = raw.strip()
        if s.startswith("|") and s.endswith("|"):
            close_lists(); in_table = True; trows.append(s); continue
        elif in_table:
            flush_table()
        if not s:
            close_lists(); continue
        if s == "---":
            close_lists(); out.append("<hr/>")
        elif s.startswith("$$") and s.endswith("$$"):
            close_lists(); out.append(f"<div class='eq'>{inline_fmt(s.strip('$'))}</div>")
        elif s.startswith("### "):
            close_lists(); out.append(f"<h3>{inline_fmt(s[4:])}</h3>")
        elif s.startswith("## "):
            close_lists(); out.append(f"<h2>{inline_fmt(s[3:])}</h2>")
        elif s.startswith("# "):
            close_lists(); out.append(f"<h1>{inline_fmt(s[2:])}</h1>")
        elif re.match(r"^[-*] ", s):
            if in_ol: out.append("</ol>"); in_ol = False
            if not in_ul: out.append("<ul>"); in_ul = True
            out.append(f"<li>{inline_fmt(s[2:])}</li>")
        elif re.match(r"^\d+\. ", s):
            if in_ul: out.append("</ul>"); in_ul = False
            if not in_ol: out.append("<ol>"); in_ol = True
            out.append(f"<li>{inline_fmt(re.sub(r'^\d+\.\s+', '', s))}</li>")
        else:
            close_lists(); out.append(f"<p>{inline_fmt(s)}</p>")
    close_lists(); flush_table()
    return "\n".join(out)

BASE_CSS = """
@page { size: A4; margin: 14mm 14mm; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; color: #111827; font-size: 9.8pt; line-height: 1.46; max-width: 820px; margin: 0 auto; }
h1 { font-size: 15.2pt; color: #0f172a; border-bottom: 2px solid #0f766e; padding-bottom: 5px; margin: 0 0 8px 0; }
h2 { font-size: 11.8pt; color: #0f766e; margin: 14px 0 5px 0; page-break-after: avoid; }
h3 { font-size: 10.3pt; color: #1e293b; margin: 10px 0 4px 0; page-break-after: avoid; }
p { margin: 5px 0; text-align: justify; }
ul, ol { margin: 5px 0 7px 18px; padding: 0; }
li { margin-bottom: 3.5px; }
code { background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-family: Menlo, monospace; font-size: 8.5pt; color: #0f172a; }
.math { font-style: italic; font-weight: 500; }
.eq { background: #f8fafc; border-left: 3px solid #0f766e; padding: 7px 12px; margin: 8px 0; font-family: Georgia, serif; font-size: 10.4pt; text-align: center; }
table { width: 100%; border-collapse: collapse; margin: 8px 0; font-size: 8.1pt; page-break-inside: avoid; }
th { background: #0f766e; color: white; text-align: left; padding: 4.5px 5.5px; font-weight: 600; }
td { border-bottom: 1px solid #cbd5e1; padding: 4px 5.5px; vertical-align: top; }
tr:nth-child(even) td { background: #f8fafc; }
hr { border: none; border-top: 1px solid #cbd5e1; margin: 9px 0; }
.fig-box { page-break-inside: avoid; margin: 11px 0; text-align: center; border: 1px solid #e2e8f0; border-radius: 6px; padding: 7px; background: #fff; }
.fig-box img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
.fig-cap { font-size: 8.3pt; color: #334155; margin-top: 5px; text-align: left; }
"""

COMPACT_CSS = BASE_CSS + """
@page { size: A4; margin: 12mm 13mm; }
body { font-size: 9.1pt; line-height: 1.38; }
h1 { font-size: 13.8pt; margin-bottom: 6px; }
h2 { font-size: 10.8pt; margin: 10px 0 4px 0; }
table { font-size: 7.9pt; margin: 6px 0; }
li { margin-bottom: 2.5px; }
.fig-box img { max-height: 112mm; width: auto; max-width: 100%; }
"""

def furi(rel):
    return "file://" + os.path.abspath(rel)

PAPER_FIGS = f"""
<div style="page-break-before: always;"></div>
<h2>Main & Supplementary Figures</h2>
<div class="fig-box"><img src="{furi('results/figures/v2_pan50_atlas.png')}"/>
  <div class="fig-cap"><strong>Figure 1.</strong> Pan-cancer replication atlas at 5.0 µM (Plate 3). LY-2584702 → PH-797804 replicates in 12/12 cancer lines (p = 2.44×10⁻⁴) and AZD-8055 → Abemaciclib in 12/13 lines (perm. p = 1.60×10⁻⁴), both silent in healthy hTERT-HPNE.</div></div>
<div class="fig-box"><img src="{furi('results/figures/v2_mechanistic_pathways_en.png')}"/>
  <div class="fig-cap"><strong>Figure 2.</strong> Enrichr pathway enrichment (OXPHOS KEGG adj. p = 2.3×10⁻¹⁶; JAK1/STAT5B Reactome adj. p = 0.030) and conserved mechanistic gene collapse across pan-cancer lines vs. healthy hTERT-HPNE.</div></div>
<div class="fig-box"><img src="{furi('results/figures/v2_biomarker_kras_braf.png')}"/>
  <div class="fig-cap"><strong>Figure 3.</strong> Precision oncology driver stratification showing 5-fold KRAS enrichment for AZD-8055 → Abemaciclib (Mann-Whitney p = 0.0081) and complementary BRAF V600E coverage by LY-2584702 → PH-797804.</div></div>
<div class="fig-box"><img src="{furi('results/figures/v2_tcga_clinical_coverage.png')}"/>
  <div class="fig-cap"><strong>Figure 4.</strong> Real-world TCGA patient eligibility across PAAD (65.4%), COADREAD (49.4%), and LUAD (31.3%), totaling 558 / 1,279 patients (43.6%).</div></div>
<div class="fig-box"><img src="{furi('results/figures/v2_tcga_survival.png')}"/>
  <div class="fig-cap"><strong>Supplementary Figure S1.</strong> Untreated baseline TCGA-PAAD (n=176) and TCGA-LUAD (n=497) Kaplan-Meier survival control (all log-rank p > 0.28), confirming that trap signatures reflect drug-induced conditional vulnerabilities rather than baseline prognosis.</div></div>
"""

WETLAB_FIGS = f"""
<div style="page-break-before: always;"></div>
<h2>Ek: Hesaplamalı Doğrulama ve Klinik Kapsam Kanıtı (Sayfa 2/2)</h2>
<div class="fig-box"><img src="{furi('results/figures/v2_biomarker_kras_braf.png')}"/>
  <div class="fig-cap"><strong>Şekil 1.</strong> KRAS vs. BRAF V600E biyobelirteç ayrışması (p = 0.0081) ve sağlıklı hTERT-HPNE izolasyonu.</div></div>
<div class="fig-box"><img src="{furi('results/figures/v2_tcga_clinical_coverage.png')}"/>
  <div class="fig-cap"><strong>Şekil 2.</strong> Gerçek TCGA hasta verisinde iki kollu sıralı karar ağacının klinik kapsamı (558 / 1.279 hasta = %43,6).</div></div>
"""

CHROME_BIN = next((c for c in ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", shutil.which("google-chrome"), shutil.which("chromium")] if c and os.path.exists(c)), None)

def make_pdf(md_file, out_stem, css, extra_html):
    body = md_to_html(open(md_file, "r", encoding="utf-8").read()) + extra_html
    hpath = os.path.abspath(f"deliverables/{out_stem}.html")
    ppath = os.path.abspath(f"deliverables/{out_stem}.pdf")
    with open(hpath, "w", encoding="utf-8") as f:
        f.write(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{out_stem}</title><style>{css}</style></head><body>{body}</body></html>")
    if CHROME_BIN:
        subprocess.run([CHROME_BIN, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={ppath}", f"file://{hpath}"],
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"5) PDF hazır: deliverables/{out_stem}.pdf ({os.path.getsize(ppath)//1024} KB)")
        return ppath
    return hpath

p1 = make_pdf("PAPER_DRAFT_v2.md", "PAPER_DRAFT_v2", BASE_CSS, PAPER_FIGS)
p2 = make_pdf("WETLAB_PROTOCOL_v2.md", "WETLAB_PROTOCOL_v2", COMPACT_CSS, WETLAB_FIGS)

# CLI aracını 1 saniyelik duman testiyle doğrula
print("\n--- SeqTrap v2.0 CLI Duman Testi ---")
subprocess.run(["python", "seqtrap.py", "--drug-a", "AZD-8055", "--drug-b", "Abemaciclib"], check=False)

subprocess.run(["open", p2], check=False)
subprocess.run(["open", p1], check=False)