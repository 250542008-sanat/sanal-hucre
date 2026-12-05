import os
import subprocess
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

API = "https://www.cbioportal.org/api"
HEADERS = {"Accept": "application/json", "Content-Type": "application/json"}

STUDIES = [
    ("paad_tcga_pan_can_atlas_2018", "TCGA-PAAD\n(Pancreatic)"),
    ("coadread_tcga_pan_can_atlas_2018", "TCGA-COADREAD\n(Colorectal)"),
    ("luad_tcga_pan_can_atlas_2018", "TCGA-LUAD\n(Lung Adeno)"),
]

NON_CODING = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA", "lincRNA"}

print("1) cBioPortal TCGA Pan-Cancer Atlas mutasyon verileri çekiliyor...")
r_genes = requests.post(
    f"{API}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL",
    json=["KRAS", "BRAF"], headers=HEADERS, timeout=30
)
r_genes.raise_for_status()
gene_map = {g["hugoGeneSymbol"]: g["entrezGeneId"] for g in r_genes.json()}
KRAS_ID, BRAF_ID = gene_map["KRAS"], gene_map["BRAF"]

rows = []
for study_id, label in STUDIES:
    # Sekanslanmış örnek listesini ve mutasyon profilini bul
    profs = requests.get(f"{API}/studies/{study_id}/molecular-profiles", headers=HEADERS, timeout=30).json()
    mut_prof = next(p["molecularProfileId"] for p in profs if p.get("molecularAlterationType") == "MUTATION_EXTENDED")

    slists = requests.get(f"{API}/studies/{study_id}/sample-lists", headers=HEADERS, timeout=30).json()
    seq_list = next(
        (s["sampleListId"] for s in slists if s.get("category") == "all_cases_with_mutation_data"),
        f"{study_id}_sequenced"
    )
    sample_ids = requests.get(f"{API}/sample-lists/{seq_list}", headers=HEADERS, timeout=30).json()["sampleIds"]
    all_patients = {sid[:12] for sid in sample_ids}
    n_tot = len(all_patients)

    muts = requests.post(
        f"{API}/molecular-profiles/{mut_prof}/mutations/fetch",
        json={"sampleListId": seq_list, "entrezGeneIds": [KRAS_ID, BRAF_ID]},
        headers=HEADERS, timeout=45
    ).json()

    kras_pts = set()
    braf_v600e_pts = set()
    braf_other_pts = set()

    for m in muts:
        mtype = str(m.get("mutationType", ""))
        if mtype in NON_CODING:
            continue
        pid = str(m.get("patientId") or str(m.get("sampleId", ""))[:12])
        if pid not in all_patients:
            continue
        eid = m.get("entrezGeneId")
        pchange = str(m.get("proteinChange", "")).upper()
        if eid == KRAS_ID:
            kras_pts.add(pid)
        elif eid == BRAF_ID:
            if pchange.startswith("V600E") or pchange == "V600E":
                braf_v600e_pts.add(pid)
            else:
                braf_other_pts.add(pid)

    dual_pts = kras_pts & braf_v600e_pts
    kras_only = kras_pts - dual_pts
    braf_only = braf_v600e_pts - dual_pts
    covered = kras_pts | braf_v600e_pts
    wt_pts = all_patients - covered

    rows.append({
        "study_id": study_id,
        "cohort": label.replace("\n", " "),
        "label": label,
        "n_sequenced": n_tot,
        "kras_n": len(kras_only),
        "kras_pct": 100.0 * len(kras_only) / n_tot,
        "braf_v600e_n": len(braf_only),
        "braf_v600e_pct": 100.0 * len(braf_only) / n_tot,
        "dual_n": len(dual_pts),
        "dual_pct": 100.0 * len(dual_pts) / n_tot,
        "total_biomarker_n": len(covered),
        "total_biomarker_pct": 100.0 * len(covered) / n_tot,
        "wt_n": len(wt_pts),
        "wt_pct": 100.0 * len(wt_pts) / n_tot,
    })

cov_df = pd.DataFrame(rows)
cov_df.to_csv("results/v2_tcga_clinical_coverage.csv", index=False)

tot_pts = int(cov_df["n_sequenced"].sum())
tot_cov = int(cov_df["total_biomarker_n"].sum())
print("\n================ TCGA GERÇEK HASTA KLİNİK KAPSAM ÖZETİ ================")
print(cov_df[["cohort", "n_sequenced", "kras_pct", "braf_v600e_pct", "total_biomarker_pct", "wt_pct"]].round(1).to_string(index=False))
print(f"\nToplam 3 Kohort: {tot_cov}/{tot_pts} hasta (%{100*tot_cov/tot_pts:.1f}) doğrudan KRAS veya BRAF V600E biyobelirteç koluna giriyor.")

# --- YAYIN KALİTESİNDE 2 PANELLİ İNGİLİZCE FİGÜR ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

x = np.arange(len(cov_df))
w = 0.56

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
        ax1.annotate(f"BRAF V600E: {bv:.1f}%", xy=(i + w/2, r["kras_pct"] + bv/2),
                     xytext=(i + w/2 + 0.06, r["kras_pct"] + bv/2 + 4),
                     fontsize=7.3, fontweight="bold", color="#6d28d9",
                     arrowprops=dict(arrowstyle="-", color="#6d28d9", lw=0.9))
    ax1.text(i, 102.5, f"Biomarker Eligible:\n{r['total_biomarker_pct']:.1f}% ({int(r['total_biomarker_n'])}/{int(r['n_sequenced'])})",
             ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0f172a")

ax1.set_xticks(x)
ax1.set_xticklabels([f"{r['label']}\n(N = {int(r['n_sequenced'])})" for _, r in cov_df.iterrows()], fontsize=9.0, fontweight="bold")
ax1.set_ylabel("Percentage of Sequenced TCGA Patients (%)", fontsize=9.5, fontweight="bold")
ax1.set_ylim(0, 118)
ax1.set_title("A. Real-World TCGA Patient Eligibility for Two-Arm Sequential Traps", fontsize=10.6, fontweight="bold")
ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.95)
ax1.grid(axis="y", linestyle=":", alpha=0.45)

# Panel B: Özet Klinik Etki — Toplam Kapsanan Hasta Sayısı (Mutlak Klinik Hacim)
y_pos = np.arange(len(cov_df))
ax2.barh(y_pos, cov_df["kras_n"], height=0.52, color="#dc2626", alpha=0.90, edgecolor="#111827", linewidth=0.5, label="Arm 1: KRAS-mutant")
ax2.barh(y_pos, cov_df["braf_v600e_n"] + cov_df["dual_n"], left=cov_df["kras_n"], height=0.52, color="#7c3aed", alpha=0.90, edgecolor="#111827", linewidth=0.5, label="Arm 2: BRAF V600E-mutant")

for i, r in cov_df.iterrows():
    ax2.text(r["total_biomarker_n"] + 8, i, f"{int(r['total_biomarker_n'])} pts ({r['total_biomarker_pct']:.1f}%)",
             va="center", fontsize=8.6, fontweight="bold", color="#0f172a")

ax2.set_yticks(y_pos)
ax2.set_yticklabels([r["label"] for _, r in cov_df.iterrows()], fontsize=9.0, fontweight="bold")
ax2.invert_yaxis()
ax2.set_xlim(0, float(cov_df["total_biomarker_n"].max()) * 1.38)
ax2.set_xlabel("Biomarker-Matched TCGA Patients (Count)", fontsize=9.5, fontweight="bold")
ax2.set_title(f"B. Total Addressable Cohort Volume\n({tot_cov} / {tot_pts} Patients = {100*tot_cov/tot_pts:.1f}% Across 3 Solid Tumors)", fontsize=10.4, fontweight="bold")
ax2.legend(loc="lower right", fontsize=8.2)
ax2.grid(axis="x", linestyle=":", alpha=0.45)

plt.tight_layout()
fig_path = "results/figures/v2_tcga_clinical_coverage.png"
plt.savefig(fig_path, bbox_inches="tight", pad_inches=0.2)
plt.close()
print(f"\nGrafik kaydedildi: {fig_path}")
subprocess.run(["open", fig_path], check=False)