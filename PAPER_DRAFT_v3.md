# SeqTrap v3.0: Multi-Modal Discovery and Virtual-Cell Prediction of Biomarker-Stratified Asymmetric Sequential Drug Traps in Solid Tumors

**Author:** Mustafa Şahingöz (Department of Software Engineering, Fırat University)  
**Open-Source Platform & Repository:** `https://github.com/250542008-sanat/sanal-hucre` (`SeqTrap v3.0`)  
**Status:** Computational Preprint v3.0 — Ready for Wet-Lab (*In Vitro*) Validation & Zenodo DOI Archival

---

## Abstract

**Background:** Adaptive resistance to targeted cancer therapy frequently arises through reversible transcriptional rewiring rather than fixed de novo mutations. Asymmetric sequential ("one-two punch") therapy ($A \to B$) aims to funnel cancer cells into a uniform escape state with Primer $A$ and selectively collapse it with Finisher $B$ while sparing non-malignant tissues.

**Methods:** We developed **SeqTrap v3.0**, an end-to-end computational oncology pipeline integrating four independent public resources: (1) **Tahoe-100M** single-cell pseudobulk perturbation profiles (`Plate 3`, `5.0 µM`, ribosome/housekeeping-depleted, `baseMean >= 15`, `padj < 0.05`, DrugComb novelty filtering), (2) **TCGA Pan-Cancer Atlas** mutational and survival cohorts (`N = 1,279` sequenced patients across `PAAD`, `COADREAD`, `LUAD`), (3) **Broad Institute DepMap** physical CRISPR-Cas9 essentiality (`N = 1,178` human cancer lines) and **PRISM 24Q2** physical drug-viability screens (`N = 567` lines), and (4) a zero-leakage **Nested-LOOCV Virtual Cell AI** model benchmarked against 2D chemical-structure (SMILES) QSAR and Lipinski/QED druggability audits.

**Results:**
1. **Pan-Cancer Replication & Healthy-Tissue Sparing:** Two DrugComb-novel, mTOR/p70S6K-primed sequential traps replicated across five solid tumor lineages while staying silent in healthy pancreatic ductal cells (`hTERT-HPNE`): **`LY-2584702` $\to$ `PH-797804`** replicated in **12/12 cancer lines (100%)** (sign-test `p = 2.44 × 10⁻⁴`, healthy `-0.24`), collapsing nuclear-encoded **mitochondrial OXPHOS** (`adj. p = 2.30 × 10⁻¹⁶`) and the **`GPX4/GPX1`** ferroptosis shield; **`AZD-8055` $\to$ `Abemaciclib`** (FDA-approved finisher) replicated in **12/13 cancer lines** (perm. `p = 1.60 × 10⁻⁴`, healthy `-0.12`), collapsing **`OPTN`** selective autophagy and **`JAK1/STAT5B`** survival (`adj. p = 0.030`).
2. **Precision Biomarker & Real-World TCGA Coverage:** `AZD-8055 → Abemaciclib` exhibited 5-fold enrichment in **`KRAS`-mutant** tumors (`+0.150`, `n = 8`) over `BRAF V600E` (`+0.029`, `n = 4`; Mann-Whitney `p = 0.0081`), whereas `LY-2584702 → PH-797804` peaked in `BRAF V600E` (`COLO 205 +0.80`). Across TCGA, this two-arm decision tree matches **43.6% (`558 / 1,279`)** of real-world patients (**65.4% `PAAD`**, **49.4% `COADREAD`**, **31.3% `LUAD`**). Untreated TCGA survival (`PAAD n = 176`, `LUAD n = 497`) showed no baseline prognostic split (`p > 0.28`), confirming drug-induced conditional vulnerability.
3. **Orthogonal Physical Validation (DepMap CRISPR + PRISM):** Across `1,178` cancer lines, `LY-2584702 → PH-797804` escape targets (`GPX4`, `COX7B` `69%` strong dep., `NDUFB10` `64%`) are physically lethal upon CRISPR knockout, whereas `OPTN` (`0%`) and `JAK1` (`2%`) are non-essential at baseline yet `JAK1` dependency is enriched in `KRAS`-addicted tumors (`p = 3.0 × 10⁻⁶`). In **PRISM 24Q2**, `LY-2584702` (`n = 398`, `0.8%` strong kill), `PH-797804` (`n = 466`, `6.2%`), and `Abemaciclib` (`n = 462`, `11.0%`) show minimal single-agent cytotoxicity, supporting true conditional synthetic lethality.
4. **Virtual Cell AI vs. 2D Chemistry & Clinic-Ready FDA Backup:** Using only orthogonal DepMap CRISPR pathway dependencies, our zero-leakage **Nested-LOOCV Virtual Cell AI** predicted unseen-line `AZD-8055 → Abemaciclib` trap scores with **`r = +0.84` (`ρ = +0.76`, perm. `p = 0.0006`)** and projected new high-sensitivity lineages across `1,178` tumors (`Pancreas`, `Myeloid`, `Peripheral Nervous System`, `Bowel`, `Uterus`, `Biliary Tract`). Conversely, 2D SMILES-only QSAR failed (`r = -0.24`, `p = 0.989`), proving that sequential trap efficacy is governed by intracellular pathway wiring rather than 2D chemical similarity. All four champions passed Lipinski's Rule of 5 (`Ro5 ✓`), and empirical Plate 3 screening identified **`Alpelisib` (FDA-approved PI3Kα inhibitor, QED `0.75`) $\to$ `Abemaciclib`** (`+0.14`) as a 100% FDA-approved clinic-ready backup.

**Conclusions:** Multi-modal transcriptomic, genomic, physical-viability, and virtual-cell modeling converges on actionable, genotype-stratified sequential drug traps ready for immediate 96-well *in vitro* validation.

---

## 1. Introduction

Drug-tolerant persister (DTP) states enable solid tumors to survive targeted inhibition long before acquiring fixed resistance mutations. Blocking anabolic mTOR/p70S6K signaling forces tumors into compensatory mitochondrial oxidative phosphorylation (OXPHOS), `GPX4`-mediated ferroptosis defense, selective autophagy, and compensatory cytokine/kinase signaling.

Simultaneous drug combinations frequently fail clinically due to overlapping normal-tissue toxicity. **Asymmetric sequential therapy ($A \to B$)** instead exploits Primer $A$ to synchronize cancer cells into a uniform transcriptional escape state and Finisher $B$ to collapse that induced vulnerability. Here, **SeqTrap v3.0** unites Tahoe-100M single-cell perturbation atlases, TCGA patient genomics, Broad DepMap CRISPR/PRISM physical viability screens, and zero-leakage virtual-cell machine learning to deliver a complete pre-clinical discovery package.

---

## 2. Methods

### 2.1 Zero-Noise Asymmetric Trap Scoring (Tahoe-100M)
Tahoe-100M pseudobulk DESeq2 profiles (`Plate 3`, `5.0 µM`) were filtered for `baseMean >= 15`, `padj < 0.05`, and depleted of ribosomal/mitochondrial/housekeeping transcripts (`RPL*`, `RPS*`, `MRPL*`, `MRPS*`, `MT-*`, `MALAT1`, `EEF1*`, `ACTB`, `GAPDH`, `HSP90*`, `B2M`). For an ordered pair $(A \to B)$, the Primer-induced escape set `E_A` (`padj_A < 0.05`, `LFC_A >= 0.5`) was scored with clipped effect sizes (`[-6, +6]`):

$$T(A \to B) = -\frac{1}{|E_A|} \sum_{g \in E_A} \text{LFC}_A(g) \cdot \text{LFC}_B(g)$$

Order asymmetry `Δ_asym = T(A → B) - T(B → A)` and DrugComb novelty filtering isolated strictly order-dependent candidates across `PANC-1` and `A549` versus healthy `hTERT-HPNE`, followed by expansion across **13 cancer lines** spanning five organs.

### 2.2 Multi-Modal Orthogonal Validation (TCGA, DepMap CRISPR & PRISM)
- **TCGA Pan-Cancer Atlas:** Sequenced mutational eligibility (`KRAS`, `BRAF V600E`) was quantified across `PAAD` (`N=179`), `COADREAD` (`N=534`), and `LUAD` (`N=566`). Baseline untreated Kaplan-Meier survival (`PAAD n=176`, `LUAD n=497`) served as a negative control.
- **DepMap CRISPR & PRISM 24Q2:** Physical gene essentiality (`CRISPRGeneEffect.csv`, `N = 1,178` lines) and single-agent physical drug viability (`PRISM Repurposing 24Q2`, `N = 567` lines) were streamed directly from Broad Institute Figshare archives.
- **Zero-Leakage Virtual Cell AI & Medicinal Chemistry:** A Ridge-SVD virtual-cell model with inner-LOO regularization was evaluated via strict **Nested Leave-One-Cell-Line-Out CV** (`5,000`-permutation test) using 9 orthogonal DepMap CRISPR pathway features (`KRAS`, `BRAF`, `MTOR`, `RPS6KB1`, `MAPK14`, `CDK4_6`, `GPX4`, `OXPHOS_Core`, `Autophagy_JAK`) and projected onto all `1,178` tumors. PubChem 2D SMILES descriptors provided Lipinski/QED druggability audits and a 5-fold CV 2D-QSAR negative benchmark.

---

## 3. Results

### 3.1 Integrated Multi-Modal Evidence Summary

| Evidence Layer | Source & Scale | `AZD-8055` $\to$ `Abemaciclib` (Arm 1) | `LY-2584702` $\to$ `PH-797804` (Arm 2) |
|---|---|---|---|
| **Pan-Cancer Replication** | Tahoe-100M (`13` lines, `5` organs) | **12/13** (perm. `p = 1.60 × 10⁻⁴`) | **12/12 (100%)** (sign `p = 2.44 × 10⁻⁴`) |
| **Healthy Tissue Control** | `hTERT-HPNE` (Pancreas) | **Silent (`-0.121`)** | **Silent (`-0.237`)** |
| **Precision Biomarker** | CCLE/DepMap Driver Split | **`KRAS`-mutant** (`5x`, `p = 0.0081`) | **`BRAF V600E` & Pan** (`COLO 205 +0.80`) |
| **Real-World Eligibility** | TCGA (`N = 1,279` patients) | **65.4% `PAAD`**, **40.4% `COADREAD`**, **29.7% `LUAD`** | **9.0% `COADREAD`**, **1.6% `LUAD`** (**Total 43.6%**) |
| **Physical CRISPR Lethality** | DepMap (`N = 1,178` lines) | Induced (`OPTN 0%`, `JAK1` KRAS `p = 3.0 × 10⁻⁶`) | Directly lethal (`GPX4`, `COX7B 69%`, `NDUFB10 64%`) |
| **Single-Agent Viability** | PRISM 24Q2 (`N = 398–466`) | `Abemaciclib` `11.0%` strong kill | `LY-2584702` `0.8%` kill; `PH-797804` `6.2%` kill |
| **Virtual Cell AI (Nested LOOCV)** | DepMap → Tahoe (`5,000` perm.) | **`r = +0.84, ρ = +0.76` (`p = 0.0006`)** | Pan-lineage projection (`Bowel`, `Uterus`, `Biliary`) |
| **MedChem & FDA Backup** | PubChem Ro5 / QED | Both **`Ro5 ✓`** (`Alpelisib → Abema +0.14` FDA) | Both **`Ro5 ✓`** (`QED 0.48 / 0.59`) |

### 3.2 Virtual Cell AI Generalization & 2D-Chemistry Negative Control
The Nested-LOOCV Virtual Cell AI accurately predicted unseen cancer line responses to `AZD-8055 → Abemaciclib` (`r = +0.84`, `p = 0.0006`, `Figure 6B`), placing `MIA PaCa-2` and `SHP-77` at the top and `BRAF V600E` `COLO 205` at the bottom. Projecting this model across `1,178` DepMap tumors (`Figure 6C`) confirmed `Pancreas` among top Arm 1 responders while nominating `Myeloid` and `Peripheral Nervous System` tumors for Arm 1, and `Bowel`, `Uterus`, `Cervix`, and `Biliary Tract` tumors for Arm 2. In contrast, 2D SMILES-only QSAR failed (`r = -0.24`, `p = 0.989`, `Figure 7B`), demonstrating that sequential trap activity is driven by cellular pathway dependencies rather than 2D chemical similarity.

---

## 4. Discussion and Limitations

**SeqTrap v3.0** establishes a reproducible, biomarker-guided translational roadmap: `KRAS`-mutant tumors prioritize **`AZD-8055 → Abemaciclib`** (with **`Alpelisib → Abemaciclib`** as a 100% FDA-approved clinic-ready alternative), while `BRAF V600E` and `AZD-8055`-refractory tumors prioritize **`LY-2584702 → PH-797804`**.

**Limitations:** (1) All sequential trap scores are computationally inferred from single-agent perturbations and require physical *in vitro* verification (`A → B` vs. `B → A` vs. `A + B`). (2) Dose titration (`0.5–5.0 µM`) and additional healthy epithelial controls (`BEAS-2B`, `CCD-841`) are incorporated into our accompanying wet-lab validation protocol (`WETLAB_PROTOCOL_v3.pdf`).
