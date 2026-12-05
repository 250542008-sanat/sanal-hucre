import os
import subprocess
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2

os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

API = "https://www.cbioportal.org/api"
HEADERS = {"Accept": "application/json", "Content-Type": "application/json"}

SIGNATURES = {
    "OXPHOS/GPX4 Escape (LY-2584702→PH-797804)": [
        "COX7B", "COX4I1", "NDUFA13", "NDUFB10", "ATP5PD", "UQCRB", "GPX4", "GPX1", "ISG15"
    ],
    "OPTN/JAK1/STAT5B Escape (AZD-8055→Abemaciclib)": [
        "OPTN", "JAK1", "STAT5B", "BCAS3", "KLHL24"
    ],
}

STUDIES = [
    ("paad_tcga_pan_can_atlas_2018", "TCGA-PAAD (Pancreatic Cancer)"),
    ("luad_tcga_pan_can_atlas_2018", "TCGA-LUAD (Lung Adenocarcinoma)"),
]

def get_entrez_ids(gene_symbols):
    r = requests.post(f"{API}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", json=gene_symbols, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return {g["hugoGeneSymbol"]: g["entrezGeneId"] for g in r.json()}

def fetch_tcga_study(study_id, entrez_map):
    # 1) Klinik sağkalım verisi (OS_MONTHS, OS_STATUS)
    r_clin = requests.get(
        f"{API}/studies/{study_id}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY",
        headers=HEADERS, timeout=30
    )
    r_clin.raise_for_status()
    clin_df = pd.DataFrame(r_clin.json())
    clin_sub = clin_df[clin_df["clinicalAttributeId"].isin(["OS_MONTHS", "OS_STATUS"])]
    clin_piv = clin_sub.pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first").dropna()
    clin_piv["time"] = pd.to_numeric(clin_piv["OS_MONTHS"], errors="coerce")
    clin_piv["event"] = clin_piv["OS_STATUS"].astype(str).str.startswith("1:").astype(int)
    clin_piv = clin_piv[clin_piv["time"] > 0].dropna(subset=["time", "event"])

    # 2) mRNA Z-skoru profili
    profile_id = f"{study_id}_rna_seq_v2_mrna_median_all_sample_Zscores"
    sample_list_id = f"{study_id}_rna_seq_v2_mrna"
    r_expr = requests.post(
        f"{API}/molecular-profiles/{profile_id}/molecular-data/fetch",
        json={"sampleListId": sample_list_id, "entrezGeneIds": list(entrez_map.values())},
        headers=HEADERS, timeout=45
    )
    r_expr.raise_for_status()
    expr_df = pd.DataFrame(r_expr.json())
    inv_map = {v: k for k, v in entrez_map.items()}
    expr_df["gene"] = expr_df["entrezGeneId"].map(inv_map)
    expr_piv = expr_df.pivot_table(index="patientId", columns="gene", values="value", aggfunc="mean")

    merged = clin_piv[["time", "event"]].join(expr_piv, how="inner")
    return merged

def kaplan_meier(times, events):
    order = np.argsort(times)
    t, e = times[order], events[order]
    uniq_t = np.unique(t)
    surv = 1.0
    xs, ys = [0.0], [1.0]
    for ut in uniq_t:
        at_risk = np.sum(t >= ut)
        deaths = np.sum((t == ut) & (e == 1))
        if at_risk > 0 and deaths > 0:
            surv *= (1.0 - deaths / at_risk)
            xs.extend([ut, ut])
            ys.extend([ys[-1], surv])
    xs.append(float(np.max(t)))
    ys.append(surv)
    return np.array(xs), np.array(ys)

def logrank_test(t1, e1, t2, e2):
    all_t = np.unique(np.concatenate([t1[e1 == 1], t2[e2 == 1]]))
    O1 = E1 = V = 0.0
    for ut in all_t:
        n1 = np.sum(t1 >= ut)
        n2 = np.sum(t2 >= ut)
        n = n1 + n2
        if n <= 1:
            continue
        d1 = np.sum((t1 == ut) & (e1 == 1))
        d2 = np.sum((t2 == ut) & (e2 == 1))
        d = d1 + d2
        O1 += d1
        E1 += n1 * d / n
        V += (n1 * n2 * d * (n - d)) / (n * n * (n - 1))
    if V <= 0:
        return 1.0
    stat = ((O1 - E1) ** 2) / V
    return float(chi2.sf(stat, df=1))

print("1) cBioPortal TCGA Pan-Cancer Atlas hasta verileri çekiliyor...")
all_genes = sorted({g for gl in SIGNATURES.values() for g in gl})
entrez_map = get_entrez_ids(all_genes)
print(f"   Eşleşen gen sayısı: {len(entrez_map)}/{len(all_genes)}")

fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.2))
summary_rows = []

for row_i, (study_id, study_label) in enumerate(STUDIES):
    print(f"\n2) {study_label} yükleniyor...")
    df_s = fetch_tcga_study(study_id, entrez_map)
    print(f"   Toplam hasta (sağkalım + RNA-seq): n = {len(df_s)}")

    for col_i, (sig_name, genes) in enumerate(SIGNATURES.items()):
        ax = axes[row_i, col_i]
        avail = [g for g in genes if g in df_s.columns]
        score = df_s[avail].mean(axis=1)
        med = score.median()

        high = df_s[score >= med]
        low = df_s[score < med]

        p_lr = logrank_test(high["time"].values, high["event"].values, low["time"].values, low["event"].values)
        xh, yh = kaplan_meier(high["time"].values, high["event"].values)
        xl, yl = kaplan_meier(low["time"].values, low["event"].values)

        med_h = float(np.median(high["time"]))
        med_l = float(np.median(low["time"]))
        summary_rows.append({
            "study": study_label, "signature": sig_name, "n_patients": len(df_s),
            "high_median_mo": round(med_h, 1), "low_median_mo": round(med_l, 1), "logrank_p": p_lr
        })
        print(f"   [{sig_name}] High (n={len(high)}) vs Low (n={len(low)}) | Log-Rank p = {p_lr:.4f}")

        ax.step(xh, yh, where="post", color="#dc2626", linewidth=2.3, label=f"High Escape Signature (n={len(high)})")
        ax.step(xl, yl, where="post", color="#0f766e", linewidth=2.3, label=f"Low Escape Signature (n={len(low)})")
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0, min(120, float(df_s["time"].quantile(0.96))))
        ax.set_xlabel("Overall Survival (Months)", fontsize=9.2, fontweight="bold")
        ax.set_ylabel("Survival Probability", fontsize=9.2, fontweight="bold")
        ax.set_title(f"{study_label}\n{sig_name}\nLog-Rank p = {p_lr:.4f}", fontsize=9.8, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.0)
        ax.grid(linestyle=":", alpha=0.45)

pd.DataFrame(summary_rows).to_csv("results/v2_tcga_survival.csv", index=False)
plt.tight_layout()
fig_path = "results/figures/v2_tcga_survival.png"
plt.savefig(fig_path, bbox_inches="tight", pad_inches=0.2)
plt.close()
print(f"\nGrafik kaydedildi: {fig_path}")
subprocess.run(["open", fig_path], check=False)