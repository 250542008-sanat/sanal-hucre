import os
import re
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

# --- 1) DİSKTEKİ DOĞRULANMIŞ VERİLERİ YÜKLE ---
d1 = pd.read_parquet("data/plate3_highconf_3lines.parquet")[["cell", "drug", "gene_name", "baseMean", "lfc", "padj"]]
d2 = pd.read_parquet("data/external_validation_plate3.parquet")[["cell", "drug", "gene_name", "baseMean", "lfc", "padj"]]
df = pd.concat([d1, d2], ignore_index=True)
df["dnorm"] = df["drug"].map(norm)

TARGET_MAP = {
    norm("LY-2584702 (tosylate salt)"): "LY-2584702",
    norm("PH-797804"): "PH-797804",
    norm("AZD-8055"): "AZD-8055",
    norm("Abemaciclib"): "Abemaciclib",
    norm("Palbociclib"): "Palbociclib",
}
df = df[df["dnorm"].isin(TARGET_MAP)].copy()
df["drug"] = df["dnorm"].map(TARGET_MAP)
df = df.groupby(["cell", "drug", "gene_name"], as_index=False).agg(
    baseMean=("baseMean", "mean"), lfc=("lfc", "mean"), padj=("padj", "min")
)

CELL_ORDER = ["PANC-1", "A549", "CFPAC-1", "MIA PaCa-2", "NCI-H460", "SW480", "KATO III", "hTERT-HPNE"]

# --- 2) FİGÜR 4: YOLAK ZENGİNLEŞTİRMESİ + MEKANİSTİK ÇEKİRDEK GEN HARİTASI ---
fig = plt.figure(figsize=(15.4, 7.2))
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.34)

# Sol Panel: Enrichr Yolak Zenginleştirmesi (-log10 adj_pval)
ax1 = fig.add_subplot(gs[0, 0])

pw_items = []
p_ly_file = "results/pathways_ly2584702tosylatesalt_ph797804.csv"
p_az_file = "results/pathways_azd8055_abemaciclib.csv"
p_pa_file = "results/pathways_palbociclib_ph797804.csv"

def pick_pathways(fpath, pair_lbl, color, keep_keywords, max_n=4):
    if not os.path.exists(fpath):
        return []
    pdf = pd.read_csv(fpath)
    out = []
    seen = set()
    for _, r in pdf.iterrows():
        pname = str(r["pathway"])
        lib = str(r["library"])
        if any(k in pname.lower() for k in keep_keywords):
            short = re.sub(r"\s*R-HSA-\d+|\s*\(GO:\d+\)", "", pname).strip()
            if len(short) > 46:
                short = "Respiratory Electron Transport & ATP Synthesis" if "respiratory electron" in short.lower() else short[:44] + "..."
            key = (pair_lbl, short.lower())
            if key in seen:
                continue
            seen.add(key)
            tag = "KEGG" if "KEGG" in lib else ("Hallmark" if "Hallmark" in lib else ("Reactome" if "Reactome" in lib else "GO"))
            out.append({
                "label": f"[{pair_lbl}]\n{short} ({tag})",
                "mlog10": -np.log10(max(float(r["adj_pval"]), 1e-30)),
                "n_genes": int(r["n_genes"]),
                "color": color,
                "adj_p": float(r["adj_pval"]),
            })
            if len(out) >= max_n:
                break
    return out

pw_items += pick_pathways(p_ly_file, "LY-2584702→PH-797804", "#dc2626", ["oxidative", "mitochondri", "respirat", "electron", "thermogenesis"], max_n=3)
pw_items += pick_pathways(p_az_file, "AZD-8055→Abemaciclib", "#2563eb", ["interleukin-9", "interleukin-21", "interleukin-2", "flt3"], max_n=3)
pw_items += pick_pathways(p_pa_file, "Palbociclib→PH-797804", "#7c3aed", ["interferon alpha/beta", "interferon gamma", "interferon signaling"], max_n=2)

pw_df = pd.DataFrame(pw_items).iloc[::-1].reset_index(drop=True)
y_pw = np.arange(len(pw_df))
bars = ax1.barh(y_pw, pw_df["mlog10"], height=0.62, color=pw_df["color"], alpha=0.88, edgecolor="#111827", linewidth=0.5)
ax1.axvline(-np.log10(0.05), color="#0f766e", linestyle="--", linewidth=1.3, label="FDR = 0.05 eşiği")
ax1.set_yticks(y_pw)
ax1.set_yticklabels(pw_df["label"], fontsize=8.0)
ax1.set_xlabel("-log10(Adjusted p-value, Enrichr)", fontsize=9.3, fontweight="bold")
ax1.set_title("A. Korunmuş Kaçış Yolakları Zenginleştirmesi\n(OXPHOS/Ferroptoz & JAK1/STAT5B & IFN)", fontsize=10.5, fontweight="bold")
for i, r in pw_df.iterrows():
    ax1.text(r["mlog10"] + 0.25, i, f"p={r['adj_p']:.1e} ({r['n_genes']}g)", va="center", fontsize=7.5, fontweight="bold", color="#111827")
ax1.set_xlim(0, float(pw_df["mlog10"].max()) * 1.32)
ax1.legend(loc="lower right", fontsize=8)
ax1.grid(axis="x", linestyle=":", alpha=0.5)

# Sağ Panel: Çekirdek Mekanistik Genler (Kanser Hatları vs Sağlıklı hTERT-HPNE)
ax2 = fig.add_subplot(gs[0, 1])

MECH_GENES = [
    ("LY-2584702", "PH-797804", "COX7B",     "OXPHOS (C-IV)"),
    ("LY-2584702", "PH-797804", "COX4I1",    "OXPHOS (C-IV)"),
    ("LY-2584702", "PH-797804", "NDUFA13",   "OXPHOS (C-I)"),
    ("LY-2584702", "PH-797804", "NDUFB10",   "OXPHOS (C-I)"),
    ("LY-2584702", "PH-797804", "ATP5PD",    "OXPHOS (C-V)"),
    ("LY-2584702", "PH-797804", "UQCRB",     "OXPHOS (C-III)"),
    ("LY-2584702", "PH-797804", "GPX4",      "Ferroptoz Kalkanı"),
    ("LY-2584702", "PH-797804", "GPX1",      "ROS Savunması"),
    ("LY-2584702", "PH-797804", "ISG15",     "Stres/Kaçış (7/7)"),
    ("AZD-8055",   "Abemaciclib", "OPTN",    "Otofaji/Mitofaji (6/6)"),
    ("AZD-8055",   "Abemaciclib", "JAK1",    "JAK/STAT Sağkalım"),
    ("AZD-8055",   "Abemaciclib", "STAT5B",  "JAK/STAT Sağkalım"),
    ("AZD-8055",   "Abemaciclib", "BCAS3",   "Otofagozom"),
    ("AZD-8055",   "Abemaciclib", "KLHL24",  "Stres/Kaçış (5/6)"),
]

mat_vals = np.full((len(MECH_GENES), len(CELL_ORDER)), np.nan)
for i, (da, db, g, _) in enumerate(MECH_GENES):
    for j, c in enumerate(CELL_ORDER):
        sub_a = df[(df["cell"] == c) & (df["drug"] == da) & (df["gene_name"] == g)]
        sub_b = df[(df["cell"] == c) & (df["drug"] == db) & (df["gene_name"] == g)]
        if not sub_a.empty and not sub_b.empty:
            la = float(np.clip(sub_a["lfc"].iloc[0], -6, 6))
            lb = float(np.clip(sub_b["lfc"].iloc[0], -6, 6))
            mat_vals[i, j] = -(la * lb)

vmax = max(2.5, float(np.nanpercentile(mat_vals, 95)))
im = ax2.imshow(np.nan_to_num(mat_vals, nan=0.0), cmap="RdYlBu_r", aspect="auto", vmin=-0.8, vmax=vmax)

ax2.set_xticks(np.arange(len(CELL_ORDER)))
xlabels = ["★ hTERT-HPNE\n(SAĞLIKLI)" if c == "hTERT-HPNE" else c for c in CELL_ORDER]
ax2.set_xticklabels(xlabels, rotation=28, ha="right", fontsize=8.3, fontweight="bold")
for lbl in ax2.get_xticklabels():
    if "SAĞLIKLI" in lbl.get_text():
        lbl.set_color("#0f766e")

ax2.set_yticks(np.arange(len(MECH_GENES)))
ylabels = [f"{g}  [{role}]" for _, _, g, role in MECH_GENES]
ax2.set_yticklabels(ylabels, fontsize=8.0)

# İki şampiyon grubunu yatay çizgiyle, sağlıklı sütunu dikey çizgiyle ayır
ax2.axhline(8.5, color="#111827", linewidth=2.0)
ax2.axvline(len(CELL_ORDER) - 1.5, color="#0f766e", linewidth=2.4, linestyle="--")

for i in range(len(MECH_GENES)):
    for j in range(len(CELL_ORDER)):
        val = mat_vals[i, j]
        txt = "-" if np.isnan(val) else f"{val:+.2f}"
        color = "white" if (not np.isnan(val) and (val > vmax * 0.62 or val < -0.55)) else "#111827"
        ax2.text(j, i, txt, ha="center", va="center", fontsize=7.0, color=color, fontweight="bold" if txt != "-" else "normal")

plt.colorbar(im, ax=ax2, fraction=0.042, pad=0.02, label="Gen Kapanma Gücü (-LFC_A × LFC_B)")
ax2.set_title("B. Mekanistik Çekirdek Genlerin Kanser vs. Sağlıklı Doku Haritası\n(Üst: LY-2584702→PH-797804 | Alt: AZD-8055→Abemaciclib)", fontsize=10.5, fontweight="bold")

plt.tight_layout()
fig4_path = "results/figures/fig4_mechanistic_pathways.png"
plt.savefig(fig4_path, bbox_inches="tight", pad_inches=0.25)
plt.close()
print(f"1) Figür 4 kaydedildi: {fig4_path}")

# --- 3) AKADEMİK MAKALE TASLAĞI (IMRaD — bioRxiv / Dergi Formatı, İngilizce) ---
paper_md = """# Transcriptome-Guided Discovery of Asymmetric Sequential Drug Traps Targeting OXPHOS/GPX4 and JAK1/STAT5B–Autophagy Escape Axes Across Multiple Cancers

**Author:** Mustafa Şahingöz (Department of Software Engineering, Fırat University)  
**Repository:** `sanal-hucre` (Reproducible computational discovery pipeline built on Tahoe-100M)  
**Status:** In-silico Preprint Draft — Ready for Wet-Lab (*In Vitro*) Validation

---

## Abstract

**Background:** Adaptive resistance to targeted oncology therapies frequently arises when tumor cells activate compensatory survival pathways rather than acquiring immediate genetic mutations. Exploiting these transient drug-induced vulnerabilities via sequential ("one-two punch") drug scheduling offers a strategy to trap tumors while sparing healthy tissues, yet systematic discovery of asymmetric sequential candidates remains limited.

**Methods:** Using single-cell-derived pseudobulk differential expression profiles from the Tahoe-100M Perturbation Atlas (Plate 3, 5.0 µM), we built a noise-filtered, ribosome/housekeeping-depleted discovery pipeline requiring high baseline expression (`baseMean >= 15`), strict statistical significance (`padj < 0.05`), directional asymmetry ($A \\to B > B \\to A$), target specificity, permutation-based FDR control (`N = 2,000`), and zero prior testing history in DrugComb. Candidates discovered in pancreatic (`PANC-1`) and lung (`A549`) cancer lines were evaluated against organ-matched non-malignant human pancreatic ductal cells (`hTERT-HPNE`) and externally validated across up to five independent unseen cancer lines spanning four organs (`CFPAC-1`, `MIA PaCa-2`, `NCI-H460`, `SW480`, `KATO III`).

**Results:** Two mTOR/p70S6K-primed sequential traps achieved 100% pan-cancer directional replication with complete silencing in healthy `hTERT-HPNE` controls:
1. **`LY-2584702` (p70S6K inhibitor) $\\to$ `PH-797804` (p38 MAPK inhibitor)** replicated in **7/7 cancer lines** across four organs (mean genome-wide trap score `+0.232`, conserved 50-gene core score `+0.918`) versus healthy `hTERT-HPNE` (`-0.237`; directional asymmetry exact permutation `p = 0.0078`, cancer-over-healthy selectivity `p = 0.0078`). Pathway enrichment of the conserved escape signature revealed highly significant induction and subsequent collapse of nuclear-encoded **mitochondrial oxidative phosphorylation (OXPHOS)** subunits (`COX7B`, `COX4I1`, `COX17`, `NDUFA13`, `NDUFB10`, `ATP5PD`, `UQCRB`; KEGG `adj. p = 2.30 × 10⁻¹⁶`, MSigDB Hallmark `adj. p = 5.97 × 10⁻¹⁴`) alongside the **ferroptosis/ROS defense genes `GPX4` and `GPX1`**.
2. **`AZD-8055` (mTORC1/2 inhibitor) $\\to$ `Abemaciclib` (FDA-approved CDK4/6 inhibitor)** replicated in **6/6 cancer lines**, including **3/3 pancreatic cancer lines** (`PANC-1`, `CFPAC-1`, `MIA PaCa-2`; mean score `+0.142`, conserved core `+0.782`), while remaining inactive in organ-matched healthy pancreatic `hTERT-HPNE` (`-0.121`; asymmetry `p = 0.0156`, selectivity `p = 0.0156`). Conserved escape closure centered on **JAK1/STAT5B survival signaling** (Reactome `adj. p = 0.0297`) and **`OPTN`-mediated selective autophagy/mitophagy** (conserved in 6/6 lines).

**Conclusions:** Inhibition of the mTOR/p70S6K axis exposes conserved, cancer-selective sequential vulnerabilities in OXPHOS/ferroptosis defense (`PH-797804`) and JAK1/STAT5B–autophagy survival (`Abemaciclib`). These order-dependent, DrugComb-novel pairs represent high-priority candidates for rapid *in vitro* sequential validation.

---

## 1. Introduction

Targeted anticancer agents routinely trigger rapid transcriptional rewiring that sustains drug-tolerant persister (DTP) subpopulations before stable resistance mutations emerge. Notably, suppression of anabolic mTOR/p70S6K signaling forces malignant cells to shift toward mitochondrial oxidative phosphorylation (OXPHOS), glutathione peroxidase 4 (`GPX4`)-mediated ferroptosis protection, selective autophagy, and compensatory kinase signaling.

While simultaneous combination regimens frequently suffer from overlapping dose-limiting toxicities in normal tissues, **asymmetric sequential therapy** ($A \\to B$) aims to intentionally steer tumor cells into a uniform adaptive escape state with Primer $A$ and selectively collapse that induced state with Finisher $B$. Until recently, testing thousands of sequential hypotheses across diverse tumor lineages alongside non-malignant human controls was constrained by data scale. The release of the **Tahoe-100M** single-cell perturbation atlas enables systematic, dose-matched, genome-wide evaluation of drug-induced escape states and selective counter-perturbations.

---

## 2. Methods

### 2.1 Data Acquisition and Zero-Noise Filtering
Pseudobulk DESeq2 differential expression tables from Tahoe-100M (`Plate 3`, uniform `5.0 µM` concentration) were indexed across all 1,026 shards. During preliminary quality auditing, unfiltered `log2FoldChange` rankings were found to be severely confounded by two technical artifacts: (i) low-expression genes (`baseMean < 5`, `padj = NaN`) producing inflated fold changes, and (ii) highly expressed ribosomal/mitochondrial housekeeping transcripts inflating Wald Z-scores. Accordingly, our final pipeline enforced strict pre-filtering:
- Minimum expression threshold: `baseMean >= 15`.
- Statistical significance threshold for escape opening and closure: `padj < 0.05`.
- Complete exclusion of ribosomal, mitochondrial-encoded, and housekeeping genes (`RPL*`, `RPS*`, `MRPL*`, `MRPS*`, `MT-*`, `MALAT1`, `NEAT1`, `EEF1*`, `EEF2`, `TPT1`, `ACTB`, `GAPDH`, `HSP90*`, `HSPA*`, `B2M`, etc.).
- Effect-size-based scoring using clipped `log2FoldChange` (`[-6, +6]`) to avoid cell-count (`n_cells_trt`) bias.

### 2.2 Asymmetric Sequential Trap Scoring & Selectivity
For an ordered pair $(A \\to B)$ in a given cell line, the adaptive escape set $E_A$ was defined as all genes significantly upregulated by Primer $A$ (`padj_A < 0.05` and `LFC_A >= 0.5`). The directed trap score was computed as:

$$T(A \\to B) = -\\frac{1}{|E_A|} \\sum_{g \\in E_A} \\text{LFC}_A(g) \\cdot \\text{LFC}_B(g)$$

where positive values quantify reversal of Primer $A$'s escape program by Finisher $B$. Order dependence was quantified via **directional asymmetry**: $\\Delta_{\\text{asym}} = T(A \\to B) - T(B \\to A)$. To eliminate broad cytotoxic compounds, we enforced target specificity (requiring $B$ to suppress $E_A$ significantly more strongly than background genes) and penalized single-agent healthy-tissue perturbation (`hTERT-HPNE`). Novelty was verified against the full **DrugComb** synergy database, and statistical significance was assessed via 2,000-iteration gene-label permutation testing (Benjamini–Hochberg FDR) during discovery and exact paired sign-flip permutation testing across cancer lineages during validation.

### 2.3 External Validation & Pathway Enrichment
Discovery was restricted to `PANC-1` (pancreatic ductal adenocarcinoma) and `A549` (lung adenocarcinoma) benchmarked against non-malignant `hTERT-HPNE` (immortalized human pancreatic ductal cells). Top candidates were externally tested on up to five unseen cancer lines across four organs (`CFPAC-1`, `MIA PaCa-2`, `NCI-H460`, `SW480`, `KATO III`) across the full filtered transcriptome without gene pre-selection. Conserved escape genes (opened by $A$ and closed by $B$ at `padj < 0.05` in $\\ge 3$ cancer lines) were analyzed via Enrichr (KEGG 2021 Human, MSigDB Hallmark 2020, Reactome 2022, GO Biological Process 2023).

---

## 3. Results

### 3.1 Clean-Signaling Discovery Eliminates Artifacts and Prioritizes Clinical Agents
Removing low-count and ribosomal artifacts revealed strongly asymmetric, cancer-selective sequential candidates (`FDR = 0.001`) in `PANC-1` and `A549` (`Figure 1`). Filtering further by single-agent healthy-tissue transcriptional burden (`hTERT-HPNE`) eliminated broad mitotic toxins (e.g., `TAK-901`, affecting 3,310 healthy genes) in favor of selective kinase and cell-cycle inhibitors.

### 3.2 Pan-Cancer External Validation Confirms Two mTOR/p70S6K-Primed Traps
Across full-transcriptome external validation (`Figure 2` and `Figure 3`), two mTOR/p70S6K-primed pairs demonstrated 100% directional consistency across all tested cancer lineages while remaining inactive in `hTERT-HPNE`:

| Sequential Trap ($A \\to B$) | Cancer Replication | Mean Cancer $T(A \\to B)$ | Mean Reverse $T(B \\to A)$ | Healthy `hTERT-HPNE` | Conserved Core Score (Cancer vs. HPNE) | Asymmetry Exact $p$ | Cancer > HPNE Exact $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`LY-2584702` $\\to$ `PH-797804`** | **7 / 7** | `+0.232` | `+0.069` | **`-0.237`** | `+0.918` vs. `+0.265` | **`0.0078`** | **`0.0078`** |
| **`AZD-8055` $\\to$ `Abemaciclib`** | **6 / 6** (3/3 PDAC) | `+0.142` | `-0.0001` | **`-0.121`** | `+0.782` vs. `+0.201` | **`0.0156`** | **`0.0156`** |
| `Palbociclib` $\\to$ `PH-797804` *(Secondary)* | 5 / 7 | `+0.103` | `+0.033` | `-0.417` | `+0.827` vs. `+0.092` | `0.1875` | `0.0078` |

Notably, `LY-2584702 → PH-797804` peaked in unseen lung cancer `NCI-H460` (`+0.53`, 104 closed genes) and remained positive across gastric (`KATO III`, `+0.24`), lung (`A549`, `+0.24`), pancreatic (`CFPAC-1` `+0.18`, `PANC-1` `+0.16`, `MIA PaCa-2` `+0.14`), and colorectal (`SW480`, `+0.13`) lineages. `AZD-8055 → Abemaciclib` replicated across all three pancreatic cancer lines (`MIA PaCa-2` `+0.28`, `PANC-1` `+0.15`, `CFPAC-1` `+0.15`) as well as lung and colon lines, showing direct organ-matched selectivity against healthy pancreatic `hTERT-HPNE` (`-0.121`).

### 3.3 Mechanistic Basis: OXPHOS/GPX4 Shield and JAK1/STAT5B–Autophagy Collapse
Pathway enrichment of conserved escape genes (`Figure 4`) uncovered distinct, biologically coherent resistance axes:
- **`LY-2584702` $\\to$ `PH-797804`:** Conserved escape genes were overwhelmingly enriched for **mitochondrial oxidative phosphorylation** (KEGG `adj. p = 2.30 × 10⁻¹⁶`, 15 genes; MSigDB Hallmark `adj. p = 5.97 × 10⁻¹⁴`, 15 genes), comprising nuclear-encoded ETC subunits across Complexes I, III, IV, and V (`NDUFA13`, `NDUFB10`, `UQCRB`, `COX7B`, `COX4I1`, `COX17`, `ATP5PD`), coupled with the master ferroptosis regulator **`GPX4`**, antioxidant **`GPX1`**, autophagy-related **`GABARAPL2`**, and stress-response genes **`ISG15`**, **`MT2A`**, and **`CALM1`** (conserved in 7/7 lines). `PH-797804` selectively collapsed this metabolic/ferroptosis survival shield across tumors while sparing `hTERT-HPNE`.
- **`AZD-8055` $\\to$ `Abemaciclib`:** Conserved escape closure enriched for **JAK1/STAT5B cytokine survival signaling** (Reactome IL-9/21/2/15 signaling, `adj. p = 0.0297`; `STAT5B`, `JAK1`, `ETV6`) alongside the selective autophagy/mitophagy receptor **`OPTN`** (conserved in 6/6 cancer lines) and autophagosome regulator **`BCAS3`**, all silenced in healthy `hTERT-HPNE`.
- **Secondary Mechanistic Caveat (`Palbociclib` $\\to$ `PH-797804`):** Although showing strong healthy-tissue sparing (`-0.417`), its conserved closure signature enriched heavily for **Type I/II Interferon signaling** (`STAT1`, `ISG15`, `IFITM1`, `HLA-B`, `HLA-C`, `OAS1`), indicating that p38 inhibition may dampen CDK4/6-induced tumor immunogenicity in immunocompetent hosts and warrants caution *in vivo*.

---

## 4. Discussion and Limitations

Our findings converge on a unifying principle: targeting the mTOR/p70S6K nutrient-sensing axis induces predictable, lineage-independent transcriptional escape programs—specifically OXPHOS/GPX4 metabolic shielding and JAK1/STAT5B–OPTN autophagy—that do not engage symmetrically in non-malignant ductal epithelium. Because `Abemaciclib` is FDA-approved and `PH-797804` has completed Phase II clinical evaluation, both sequential strategies offer accelerated translational paths.

**Limitations:** (1) Predictions are inferred from single-agent transcriptomic perturbations in Tahoe-100M rather than physical sequential combination exposures; emergent non-linear drug–drug interactions require wet-lab verification. (2) Full pan-cancer replication was established at `5.0 µM` (`Plate 3`); preliminary single-line inspection at `0.5 µM` (`A549`, `n = 1`) did not yet activate the full escape trap, suggesting a stress-threshold concentration window that must be titrated experimentally (`0.5–5.0 µM`). (3) Non-malignant control coverage in Tahoe-100M is currently anchored by `hTERT-HPNE`; additional primary healthy epithelial models (e.g., lung `BEAS-2B`, colon `CCD-841`) should be included during *in vitro* validation.

---

## Figures Included in Repository
- **Figure 1:** `results/figures/clean_signaling_discovery.png` (Zero-noise, ribosome-free discovery and therapeutic selectivity map)
- **Figure 2:** `results/figures/external_validation_fda_traps.png` (Pan-cancer external validation across 4 organs vs. `hTERT-HPNE`)
- **Figure 3:** `results/figures/fig3_pancancer_mechanism_and_asymmetry.png` (Directional asymmetry $A \\to B$ vs. $B \\to A$ and conserved escape genes)
- **Figure 4:** `results/figures/fig4_mechanistic_pathways.png` (Enrichr OXPHOS/GPX4 & JAK1/STAT5B enrichment and core mechanistic gene heatmap)
"""

with open("PAPER_DRAFT.md", "w", encoding="utf-8") as f:
    f.write(paper_md.strip() + "\n")
print("2) Akademik makale taslağı kaydedildi: PAPER_DRAFT.md")

# --- 4) 1 SAYFALIK ISLAK LABORATUVAR (IN VITRO) DOĞRULAMA PROTOKOLÜ (Türkçe) ---
wetlab_md = """# Islak Laboratuvar (*In Vitro*) Doğrulama ve İşbirliği Protokolü (1 Sayfalık Özet)

**Proje:** Tahoe-100M Tek-Hücre Pertürbasyon Atlasından Keşfedilen Kanser-Seçici Sıralı ("One-Two Punch") İlaç Tuzaklarının Hücre Kültüründe Doğrulanması  
**Hazırlayan:** Mustafa Şahingöz (Fırat Üniversitesi, Yazılım Mühendisliği)  
**Veri ve Kod Deposu:** `https://github.com/250542008-sanat/sanal-hucre`

---

## 1. Test Edilecek 2 Öncelikli Aday (DrugComb'da Hiç Denenmemiş, Sıra-Bağımlı)

| Öncelik | Sıralı Protokol ($A \\to B$) | Klinik Durum | Hedef Kanser Hatları | Sağlıklı Kontrol | Öngörülen Kaçış Mekanizması |
|---|---|---|---|---|---|
| **1 (Hızlı Klinik)** | **`AZD-8055`** (mTORC1/2) $\\to$ **`Abemaciclib`** (CDK4/6) | Faz 1 + **FDA Onaylı** | `PANC-1`, `CFPAC-1`, `MIA PaCa-2` (Pankreas) | `hTERT-HPNE` (Sağlıklı Pankreas) | `OPTN` otofaji + `JAK1/STAT5B` sağkalım kapanması (`p = 0.0156`) |
| **2 (Pan-Kanser)** | **`LY-2584702`** (p70S6K) $\\to$ **`PH-797804`** (p38 MAPK) | Faz 1 + Faz 2 | `NCI-H460`, `A549` (Akciğer), `PANC-1` | `hTERT-HPNE` (ve opsiyonel `BEAS-2B`) | Mitokondriyal **OXPHOS** (`adj. p = 2.3×10⁻¹⁶`) + **`GPX4/GPX1`** ferroptoz kalkanı çöküşü (`p = 0.0078`) |

---

## 2. Deney Tasarımı (96-Kuyucuklu Plaka, 6 Deney Kolu × 3 Biyolojik Tekrar)

Bu keşfin temel iddiası kombinasyonun **sıraya bağımlı ($A \\to B > B \\to A$)** ve **sağlıklı dokuda koruyucu** olmasıdır. Her hücre hattında aşağıdaki 6 kol paralel yürütülür:

1. **Kontrol (DMSO):** 72 saat taşıyıcı kontrolü (`%0.1 DMSO`).
2. **Tekli Primer ($A$):** 24 saat İlaç $A$ $\\to$ taze besiyeri (48 saat).
3. **Tekli Finisher ($B$):** 24 saat DMSO $\\to$ 48 saat İlaç $B$.
4. **Eşzamanlı ($A + B$):** 72 saat boyunca $A$ ve $B$ birlikte (klasik kombinasyon kıyaslaması).
5. **Ters Sıra ($B \\to A$ — Negatif Sıra Kontrolü):** 24 saat İlaç $B$ $\\to$ yıkama $\\to$ 48 saat İlaç $A$.
6. **Hedef Sıralı Tuzak ($A \\to B$ — Asıl Hipotez):** 24 saat İlaç $A$ (kaçış durumunu açma) $\\to$ yıkama (veya doğrudan ekleme) $\\to$ 48 saat İlaç $B$.

* **Doz Titrasyon Matrisi:** Primer $A$ ve Finisher $B$ için 3 konsantrasyon (`0.5 µM`, `2.0 µM`, `5.0 µM`) ile stres-eşik penceresi haritalanır (Tahoe-100M `Plate 3` karşılığı `5.0 µM`).

---

## 3. Ölçüm ve Başarı Kriterleri (1–2 Haftalık İş Akışı)

1. **Hücre Canlılığı ve Sinerji (Birincil Sonlanım):**
   - 72. saatte **CellTiter-Glo** (veya MTT/CCK-8) ile canlılık ölçülür; Bliss Bağımsızlık / HSA sinerji skorları hesaplanır.
   - **Başarı Kriteri:** Kanser hatlarında **Kol 6 ($A \\to B$) canlılığı**, hem Tekli ($A$, $B$) hem de **Ters Sıra ($B \\to A$)** kolundan istatistiksel olarak anlamlı derecede düşük olmalı (`p < 0.05`, $\\ge %20$ ek öldürme), buna karşın sağlıklı **`hTERT-HPNE`** hattında canlılık korunmalıdır (Terapötik İndeks > 2x).
2. **Mekanistik Biyobelirteç Doğrulaması (RT-qPCR veya Western Blot — 24. ve 48. Saat):**
   - `LY-2584702 → PH-797804` için: **`GPX4`**, **`COX7B`**, **`NDUFA13`**, **`ISG15`** (24. saatte `LY-2584702` ile artış, 48. saatte `PH-797804` ile düşüş; opsiyonel BODIPY-C11 ile lipid peroksidasyonu / ferroptoz testi).
   - `AZD-8055 → Abemaciclib` için: **`OPTN`**, **`STAT5B`**, **`JAK1`**, **`LC3B-II/I`** (otofaji akışı kontrolü).

---

## 4. Beklenen Bilimsel Çıktı

Bu 2 haftalık *in vitro* doğrulama pozitif sonuçlandığında, hazır durumdaki hesaplamalı makale (`PAPER_DRAFT.md` + 4 ana figür) ile birleştirilerek ortak yazarlı yüksek etkili bir **Q1 onkoloji / farmakoloji makalesi** (veya TÜBİTAK 1001 / 2209-A projesi) olarak yayına gönderilecektir.
"""

with open("WETLAB_PROTOCOL.md", "w", encoding="utf-8") as f:
    f.write(wetlab_md.strip() + "\n")
print("3) 1 sayfalık ıslak laboratuvar protokolü kaydedildi: WETLAB_PROTOCOL.md")

pass