# Transcriptome-Guided Discovery of Asymmetric Sequential Drug Traps Targeting OXPHOS/GPX4 and JAK1/STAT5B–Autophagy Escape Axes Across Multiple Cancers

**Author:** Mustafa Şahingöz (Department of Software Engineering, Fırat University)  
**Repository:** `sanal-hucre` (Reproducible computational discovery pipeline built on Tahoe-100M)  
**Status:** In-silico Preprint Draft — Ready for Wet-Lab (*In Vitro*) Validation

---

## Abstract

**Background:** Adaptive resistance to targeted oncology therapies frequently arises when tumor cells activate compensatory survival pathways rather than acquiring immediate genetic mutations. Exploiting these transient drug-induced vulnerabilities via sequential ("one-two punch") drug scheduling offers a strategy to trap tumors while sparing healthy tissues, yet systematic discovery of asymmetric sequential candidates remains limited.

**Methods:** Using single-cell-derived pseudobulk differential expression profiles from the Tahoe-100M Perturbation Atlas (Plate 3, 5.0 µM), we built a noise-filtered, ribosome/housekeeping-depleted discovery pipeline requiring high baseline expression (`baseMean >= 15`), strict statistical significance (`padj < 0.05`), directional asymmetry ($A \to B > B \to A$), target specificity, permutation-based FDR control (`N = 2,000`), and zero prior testing history in DrugComb. Candidates discovered in pancreatic (`PANC-1`) and lung (`A549`) cancer lines were evaluated against organ-matched non-malignant human pancreatic ductal cells (`hTERT-HPNE`) and externally validated across up to five independent unseen cancer lines spanning four organs (`CFPAC-1`, `MIA PaCa-2`, `NCI-H460`, `SW480`, `KATO III`).

**Results:** Two mTOR/p70S6K-primed sequential traps achieved 100% pan-cancer directional replication with complete silencing in healthy `hTERT-HPNE` controls:
1. **`LY-2584702` (p70S6K inhibitor) $\to$ `PH-797804` (p38 MAPK inhibitor)** replicated in **7/7 cancer lines** across four organs (mean genome-wide trap score `+0.232`, conserved 50-gene core score `+0.918`) versus healthy `hTERT-HPNE` (`-0.237`; directional asymmetry exact permutation `p = 0.0078`, cancer-over-healthy selectivity `p = 0.0078`). Pathway enrichment of the conserved escape signature revealed highly significant induction and subsequent collapse of nuclear-encoded **mitochondrial oxidative phosphorylation (OXPHOS)** subunits (`COX7B`, `COX4I1`, `COX17`, `NDUFA13`, `NDUFB10`, `ATP5PD`, `UQCRB`; KEGG `adj. p = 2.30 × 10⁻¹⁶`, MSigDB Hallmark `adj. p = 5.97 × 10⁻¹⁴`) alongside the **ferroptosis/ROS defense genes `GPX4` and `GPX1`**.
2. **`AZD-8055` (mTORC1/2 inhibitor) $\to$ `Abemaciclib` (FDA-approved CDK4/6 inhibitor)** replicated in **6/6 cancer lines**, including **3/3 pancreatic cancer lines** (`PANC-1`, `CFPAC-1`, `MIA PaCa-2`; mean score `+0.142`, conserved core `+0.782`), while remaining inactive in organ-matched healthy pancreatic `hTERT-HPNE` (`-0.121`; asymmetry `p = 0.0156`, selectivity `p = 0.0156`). Conserved escape closure centered on **JAK1/STAT5B survival signaling** (Reactome `adj. p = 0.0297`) and **`OPTN`-mediated selective autophagy/mitophagy** (conserved in 6/6 lines).

**Conclusions:** Inhibition of the mTOR/p70S6K axis exposes conserved, cancer-selective sequential vulnerabilities in OXPHOS/ferroptosis defense (`PH-797804`) and JAK1/STAT5B–autophagy survival (`Abemaciclib`). These order-dependent, DrugComb-novel pairs represent high-priority candidates for rapid *in vitro* sequential validation.

---

## 1. Introduction

Targeted anticancer agents routinely trigger rapid transcriptional rewiring that sustains drug-tolerant persister (DTP) subpopulations before stable resistance mutations emerge. Notably, suppression of anabolic mTOR/p70S6K signaling forces malignant cells to shift toward mitochondrial oxidative phosphorylation (OXPHOS), glutathione peroxidase 4 (`GPX4`)-mediated ferroptosis protection, selective autophagy, and compensatory kinase signaling.

While simultaneous combination regimens frequently suffer from overlapping dose-limiting toxicities in normal tissues, **asymmetric sequential therapy** ($A \to B$) aims to intentionally steer tumor cells into a uniform adaptive escape state with Primer $A$ and selectively collapse that induced state with Finisher $B$. Until recently, testing thousands of sequential hypotheses across diverse tumor lineages alongside non-malignant human controls was constrained by data scale. The release of the **Tahoe-100M** single-cell perturbation atlas enables systematic, dose-matched, genome-wide evaluation of drug-induced escape states and selective counter-perturbations.

---

## 2. Methods

### 2.1 Data Acquisition and Zero-Noise Filtering
Pseudobulk DESeq2 differential expression tables from Tahoe-100M (`Plate 3`, uniform `5.0 µM` concentration) were indexed across all 1,026 shards. During preliminary quality auditing, unfiltered `log2FoldChange` rankings were found to be severely confounded by two technical artifacts: (i) low-expression genes (`baseMean < 5`, `padj = NaN`) producing inflated fold changes, and (ii) highly expressed ribosomal/mitochondrial housekeeping transcripts inflating Wald Z-scores. Accordingly, our final pipeline enforced strict pre-filtering:
- Minimum expression threshold: `baseMean >= 15`.
- Statistical significance threshold for escape opening and closure: `padj < 0.05`.
- Complete exclusion of ribosomal, mitochondrial-encoded, and housekeeping genes (`RPL*`, `RPS*`, `MRPL*`, `MRPS*`, `MT-*`, `MALAT1`, `NEAT1`, `EEF1*`, `EEF2`, `TPT1`, `ACTB`, `GAPDH`, `HSP90*`, `HSPA*`, `B2M`, etc.).
- Effect-size-based scoring using clipped `log2FoldChange` (`[-6, +6]`) to avoid cell-count (`n_cells_trt`) bias.

### 2.2 Asymmetric Sequential Trap Scoring & Selectivity
For an ordered pair $(A \to B)$ in a given cell line, the adaptive escape set $E_A$ was defined as all genes significantly upregulated by Primer $A$ (`padj_A < 0.05` and `LFC_A >= 0.5`). The directed trap score was computed as:

$$T(A \to B) = -\frac{1}{|E_A|} \sum_{g \in E_A} \text{LFC}_A(g) \cdot \text{LFC}_B(g)$$

where positive values quantify reversal of Primer $A$'s escape program by Finisher $B$. Order dependence was quantified via **directional asymmetry**: $\Delta_{\text{asym}} = T(A \to B) - T(B \to A)$. To eliminate broad cytotoxic compounds, we enforced target specificity (requiring $B$ to suppress $E_A$ significantly more strongly than background genes) and penalized single-agent healthy-tissue perturbation (`hTERT-HPNE`). Novelty was verified against the full **DrugComb** synergy database, and statistical significance was assessed via 2,000-iteration gene-label permutation testing (Benjamini–Hochberg FDR) during discovery and exact paired sign-flip permutation testing across cancer lineages during validation.

### 2.3 External Validation & Pathway Enrichment
Discovery was restricted to `PANC-1` (pancreatic ductal adenocarcinoma) and `A549` (lung adenocarcinoma) benchmarked against non-malignant `hTERT-HPNE` (immortalized human pancreatic ductal cells). Top candidates were externally tested on up to five unseen cancer lines across four organs (`CFPAC-1`, `MIA PaCa-2`, `NCI-H460`, `SW480`, `KATO III`) across the full filtered transcriptome without gene pre-selection. Conserved escape genes (opened by $A$ and closed by $B$ at `padj < 0.05` in $\ge 3$ cancer lines) were analyzed via Enrichr (KEGG 2021 Human, MSigDB Hallmark 2020, Reactome 2022, GO Biological Process 2023).

---

## 3. Results

### 3.1 Clean-Signaling Discovery Eliminates Artifacts and Prioritizes Clinical Agents
Removing low-count and ribosomal artifacts revealed strongly asymmetric, cancer-selective sequential candidates (`FDR = 0.001`) in `PANC-1` and `A549` (`Figure 1`). Filtering further by single-agent healthy-tissue transcriptional burden (`hTERT-HPNE`) eliminated broad mitotic toxins (e.g., `TAK-901`, affecting 3,310 healthy genes) in favor of selective kinase and cell-cycle inhibitors.

### 3.2 Pan-Cancer External Validation Confirms Two mTOR/p70S6K-Primed Traps
Across full-transcriptome external validation (`Figure 2` and `Figure 3`), two mTOR/p70S6K-primed pairs demonstrated 100% directional consistency across all tested cancer lineages while remaining inactive in `hTERT-HPNE`:

| Sequential Trap ($A \to B$) | Cancer Replication | Mean Cancer $T(A \to B)$ | Mean Reverse $T(B \to A)$ | Healthy `hTERT-HPNE` | Conserved Core Score (Cancer vs. HPNE) | Asymmetry Exact $p$ | Cancer > HPNE Exact $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`LY-2584702` $\to$ `PH-797804`** | **7 / 7** | `+0.232` | `+0.069` | **`-0.237`** | `+0.918` vs. `+0.265` | **`0.0078`** | **`0.0078`** |
| **`AZD-8055` $\to$ `Abemaciclib`** | **6 / 6** (3/3 PDAC) | `+0.142` | `-0.0001` | **`-0.121`** | `+0.782` vs. `+0.201` | **`0.0156`** | **`0.0156`** |
| `Palbociclib` $\to$ `PH-797804` *(Secondary)* | 5 / 7 | `+0.103` | `+0.033` | `-0.417` | `+0.827` vs. `+0.092` | `0.1875` | `0.0078` |

Notably, `LY-2584702 → PH-797804` peaked in unseen lung cancer `NCI-H460` (`+0.53`, 104 closed genes) and remained positive across gastric (`KATO III`, `+0.24`), lung (`A549`, `+0.24`), pancreatic (`CFPAC-1` `+0.18`, `PANC-1` `+0.16`, `MIA PaCa-2` `+0.14`), and colorectal (`SW480`, `+0.13`) lineages. `AZD-8055 → Abemaciclib` replicated across all three pancreatic cancer lines (`MIA PaCa-2` `+0.28`, `PANC-1` `+0.15`, `CFPAC-1` `+0.15`) as well as lung and colon lines, showing direct organ-matched selectivity against healthy pancreatic `hTERT-HPNE` (`-0.121`).

### 3.3 Mechanistic Basis: OXPHOS/GPX4 Shield and JAK1/STAT5B–Autophagy Collapse
Pathway enrichment of conserved escape genes (`Figure 4`) uncovered distinct, biologically coherent resistance axes:
- **`LY-2584702` $\to$ `PH-797804`:** Conserved escape genes were overwhelmingly enriched for **mitochondrial oxidative phosphorylation** (KEGG `adj. p = 2.30 × 10⁻¹⁶`, 15 genes; MSigDB Hallmark `adj. p = 5.97 × 10⁻¹⁴`, 15 genes), comprising nuclear-encoded ETC subunits across Complexes I, III, IV, and V (`NDUFA13`, `NDUFB10`, `UQCRB`, `COX7B`, `COX4I1`, `COX17`, `ATP5PD`), coupled with the master ferroptosis regulator **`GPX4`**, antioxidant **`GPX1`**, autophagy-related **`GABARAPL2`**, and stress-response genes **`ISG15`**, **`MT2A`**, and **`CALM1`** (conserved in 7/7 lines). `PH-797804` selectively collapsed this metabolic/ferroptosis survival shield across tumors while sparing `hTERT-HPNE`.
- **`AZD-8055` $\to$ `Abemaciclib`:** Conserved escape closure enriched for **JAK1/STAT5B cytokine survival signaling** (Reactome IL-9/21/2/15 signaling, `adj. p = 0.0297`; `STAT5B`, `JAK1`, `ETV6`) alongside the selective autophagy/mitophagy receptor **`OPTN`** (conserved in 6/6 cancer lines) and autophagosome regulator **`BCAS3`**, all silenced in healthy `hTERT-HPNE`.
- **Secondary Mechanistic Caveat (`Palbociclib` $\to$ `PH-797804`):** Although showing strong healthy-tissue sparing (`-0.417`), its conserved closure signature enriched heavily for **Type I/II Interferon signaling** (`STAT1`, `ISG15`, `IFITM1`, `HLA-B`, `HLA-C`, `OAS1`), indicating that p38 inhibition may dampen CDK4/6-induced tumor immunogenicity in immunocompetent hosts and warrants caution *in vivo*.

---

## 4. Discussion and Limitations

Our findings converge on a unifying principle: targeting the mTOR/p70S6K nutrient-sensing axis induces predictable, lineage-independent transcriptional escape programs—specifically OXPHOS/GPX4 metabolic shielding and JAK1/STAT5B–OPTN autophagy—that do not engage symmetrically in non-malignant ductal epithelium. Because `Abemaciclib` is FDA-approved and `PH-797804` has completed Phase II clinical evaluation, both sequential strategies offer accelerated translational paths.

**Limitations:** (1) Predictions are inferred from single-agent transcriptomic perturbations in Tahoe-100M rather than physical sequential combination exposures; emergent non-linear drug–drug interactions require wet-lab verification. (2) Full pan-cancer replication was established at `5.0 µM` (`Plate 3`); preliminary single-line inspection at `0.5 µM` (`A549`, `n = 1`) did not yet activate the full escape trap, suggesting a stress-threshold concentration window that must be titrated experimentally (`0.5–5.0 µM`). (3) Non-malignant control coverage in Tahoe-100M is currently anchored by `hTERT-HPNE`; additional primary healthy epithelial models (e.g., lung `BEAS-2B`, colon `CCD-841`) should be included during *in vitro* validation.

---

## Figures Included in Repository
- **Figure 1:** `results/figures/clean_signaling_discovery.png` (Zero-noise, ribosome-free discovery and therapeutic selectivity map)
- **Figure 2:** `results/figures/external_validation_fda_traps.png` (Pan-cancer external validation across 4 organs vs. `hTERT-HPNE`)
- **Figure 3:** `results/figures/fig3_pancancer_mechanism_and_asymmetry.png` (Directional asymmetry $A \to B$ vs. $B \to A$ and conserved escape genes)
- **Figure 4:** `results/figures/fig4_mechanistic_pathways.png` (Enrichr OXPHOS/GPX4 & JAK1/STAT5B enrichment and core mechanistic gene heatmap)
