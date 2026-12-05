# SeqTrap v2.0: Transcriptome-Guided Discovery of Biomarker-Stratified Asymmetric Sequential Drug Traps Targeting OXPHOS/GPX4 and JAK1/STAT5B–Autophagy Axes

**Author:** Mustafa Şahingöz (Department of Software Engineering, Fırat University)  
**Open-Source Platform & Repository:** `https://github.com/250542008-sanat/sanal-hucre` (`SeqTrap v2.0`)  
**Status:** Computational Preprint v2.0 — Ready for Wet-Lab (*In Vitro*) Validation & Zenodo Archival

---

## Abstract

**Background:** Adaptive resistance to targeted cancer therapy frequently operates through reversible transcriptional rewiring rather than immediate de novo mutations. Sequential ("one-two punch") therapy ($A \to B$) seeks to exploit drug-induced escape states with a second counter-perturbation while sparing non-malignant tissues, yet scalable biomarker-stratified discovery across tumor lineages remains scarce.

**Methods:** We developed **SeqTrap**, a zero-noise, ribosome/housekeeping-depleted discovery engine applied to Tahoe-100M single-cell pseudobulk perturbation profiles (Plate 3, `5.0 µM`; `baseMean >= 15`, `padj < 0.05`, clipped effect-size `log2FoldChange` scoring, directional asymmetry $T(A \to B) > T(B \to A)$, DrugComb novelty filtering, and permutation FDR control). Candidates discovered in `PANC-1` and `A549` versus non-malignant human pancreatic ductal cells (`hTERT-HPNE`) were validated across a **13-line pan-cancer atlas** spanning five organs, stratified by **KRAS** and **BRAF V600E** driver genotypes, and projected onto **1,279 sequenced real-world TCGA patients** (`PAAD`, `COADREAD`, `LUAD`).

**Results:** Two DrugComb-novel, mTOR/p70S6K-primed sequential traps achieved pan-cancer replication with complete silencing in healthy `hTERT-HPNE` controls:
1. **`LY-2584702` (p70S6K) $\to$ `PH-797804` (p38 MAPK):** Replicated in **12/12 cancer lines (100%)** across five organs (sign-test `p = 2.44 × 10⁻⁴`, permutation `p = 3.20 × 10⁻⁴`, peak in `COLO 205` `+0.80` and `NCI-H460` `+0.53`) versus healthy `hTERT-HPNE` (`-0.24`). Conserved escape collapse targeted nuclear-encoded **mitochondrial OXPHOS** subunits (`COX7B`, `COX4I1`, `NDUFA13`, `NDUFB10`, `ATP5PD`, `UQCRB`; KEGG `adj. p = 2.30 × 10⁻¹⁶`) and the **ferroptosis/ROS shield `GPX4`/`GPX1`**.
2. **`AZD-8055` (mTORC1/2) $\to$ `Abemaciclib` (FDA-approved CDK4/6):** Replicated in **12/13 cancer lines** (permutation `p = 1.60 × 10⁻⁴`, `3/3` pancreatic lines positive) versus organ-matched healthy `hTERT-HPNE` (`-0.12`). Conserved closure centered on **`OPTN`-mediated selective autophagy** and **`JAK1/STAT5B` survival signaling** (Reactome `adj. p = 0.030`).
3. **Precision Oncology Biomarker & Real-World Eligibility:** `AZD-8055 → Abemaciclib` showed a **5-fold enrichment in `KRAS`-mutant tumors** (`+0.150`, `n = 8`) over `BRAF V600E`-mutant tumors (`+0.029`, `n = 4`; one-sided Mann-Whitney `p = 0.0081`), whereas the lone `AZD-8055 → Abemaciclib`-resistant line (`COLO 205`, `BRAF V600E`, `-0.10`) was the #1 responder to `LY-2584702 → PH-797804` (`+0.80`). Across TCGA Pan-Cancer Atlas cohorts, this two-arm decision tree directly addresses **43.6% of real-world patients (`558 / 1,279`)**, including **65.4% in pancreatic (`PAAD`)**, **49.4% in colorectal (`COADREAD`)**, and **31.3% in lung adenocarcinoma (`LUAD`)**. Importantly, baseline untreated TCGA survival analysis (`PAAD n = 176`, `LUAD n = 497`) showed no prognostic separation (`p > 0.28`), confirming that these escape signatures represent **drug-induced conditional vulnerabilities** rather than static baseline prognosis markers.

**Conclusions:** Suppressing mTOR/p70S6K signaling exposes genotype-stratified, cancer-selective sequential vulnerabilities amenable to immediate *in vitro* validation using clinically advanced or FDA-approved finishers.

---

## 1. Introduction

Drug-tolerant persister (DTP) states enable solid tumors to survive targeted pathway inhibition long before acquiring fixed resistance mutations. Blocking anabolic mTOR/p70S6K signaling drives tumors toward compensatory mitochondrial oxidative phosphorylation (OXPHOS), `GPX4`-dependent ferroptosis protection, selective autophagy, and compensatory cytokine/kinase signaling.

Simultaneous drug combinations often fail clinically due to overlapping toxicity in normal tissues. **Asymmetric sequential therapy ($A \to B$)** instead uses Primer $A$ to funnel cancer cells into a uniform transcriptional escape state and Finisher $B$ to selectively collapse that state. Leveraging the **Tahoe-100M** single-cell perturbation atlas, we developed **SeqTrap v2.0** to systematically isolate order-dependent, genotype-stratified sequential vulnerabilities that remain silent in non-malignant human epithelium.

---

## 2. Methods

### 2.1 Zero-Noise Filtering and Asymmetric Trap Scoring
Tahoe-100M pseudobulk DESeq2 profiles (`Plate 3`, uniform `5.0 µM`) were pre-filtered to eliminate low-count fold-change inflation (`baseMean >= 15`, `padj < 0.05`) and ribosomal/mitochondrial/housekeeping transcripts (`RPL*`, `RPS*`, `MRPL*`, `MRPS*`, `MT-*`, `MALAT1`, `EEF1*`, `ACTB`, `GAPDH`, `HSP90*`, `B2M`, etc.). For an ordered pair $(A \to B)$, the adaptive escape gene set `E_A` was defined as genes upregulated by Primer $A$ (`padj_A < 0.05`, `LFC_A >= 0.5`). Using clipped effect sizes (`[-6, +6]`) to remove cell-count (`n_cells_trt`) bias, the directed trap score was defined as:

$$T(A \to B) = -\frac{1}{|E_A|} \sum_{g \in E_A} \text{LFC}_A(g) \cdot \text{LFC}_B(g)$$

Order specificity was quantified via directional asymmetry `Δ_asym = T(A → B) - T(B → A)`. Discovery was restricted to `PANC-1` and `A549` benchmarked against healthy pancreatic `hTERT-HPNE` with `2,000`-iteration permutation FDR control and DrugComb novelty verification.

### 2.2 Pan-Cancer Expansion, Driver Stratification, and TCGA Translation
Lead pairs were evaluated across **13 cancer lines** spanning five organs (`Pancreas`, `Lung`, `Colon`, `Gastric`, `Breast`) and healthy `hTERT-HPNE`. One-sided binomial sign tests and `50,000`-iteration paired sign-flip permutation tests assessed pan-cancer replication, asymmetry, and cancer-over-healthy selectivity. Lines were stratified by CCLE/DepMap driver mutations (`KRAS` vs. `BRAF V600E`) using one-sided Mann-Whitney U tests. Conserved escape signatures were analyzed via Enrichr (KEGG, MSigDB Hallmark, Reactome) and evaluated on **TCGA Pan-Cancer Atlas** patient cohorts via cBioPortal for both real-world mutational eligibility (`PAAD`, `COADREAD`, `LUAD`; `N = 1,279`) and untreated baseline Kaplan-Meier survival (`PAAD n = 176`, `LUAD n = 497`).

---

## 3. Results

### 3.1 Pan-Cancer Replication Across Five Solid Tumor Lineages
Both mTOR/p70S6K-primed traps replicated robustly across the expanded pan-cancer atlas (`Figure 1`) while staying negative in healthy `hTERT-HPNE`:

| Sequential Trap ($A \to B$) | Clinical Stage | Pan-Cancer Replication | Mean Cancer $T(A \to B)$ | Healthy `hTERT-HPNE` | Sign-Test $p$ | Paired Perm. $p$ | Core Escape Mechanism |
|---|---|---:|---:|---:|---:|---:|---|
| **`LY-2584702` $\to$ `PH-797804`** | Phase I $\to$ Phase II | **12 / 12 (100%)** | `+0.268` | **`-0.237`** | **`2.44 × 10⁻⁴`** | **`3.20 × 10⁻⁴`** | **OXPHOS** (`adj. p = 2.3e-16`) + **`GPX4/GPX1`** ferroptosis shield |
| **`AZD-8055` $\to$ `Abemaciclib`** | Phase I $\to$ **FDA Approved** | **12 / 13 (92.3%)** | `+0.105` | **`-0.121`** | **`1.71 × 10⁻³`** | **`1.60 × 10⁻⁴`** | **`OPTN`** selective autophagy + **`JAK1/STAT5B`** (`adj. p = 0.030`) |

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
