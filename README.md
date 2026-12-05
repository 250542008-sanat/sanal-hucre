# Sanal Hücre — Transcriptome-Guided Discovery of Asymmetric Sequential Drug Traps

[![Dataset](https://img.shields.io/badge/Dataset-Tahoe--100M-2563eb)](#)
[![Validation](https://img.shields.io/badge/Pan--Cancer-7%2F7%20%26%206%2F6%20Replicated-16a34a)](#)
[![Status](https://img.shields.io/badge/Status-Preprint%20%26%20Wet--Lab%20Ready-0f766e)](#)

Systematic *in-silico* discovery and cross-organ external validation of **order-dependent ("one-two punch") sequential cancer therapies** ($A \to B$) that trap adaptive transcriptional escape programs across multiple solid tumors while sparing non-malignant human cells (`hTERT-HPNE`).

---

## Key Scientific Findings (Plate 3, 5.0 µM — Zero DrugComb Prior History)

Using a zero-noise, ribosome/housekeeping-depleted pipeline (`baseMean >= 15`, `padj < 0.05`, effect-size LFC scoring, `N = 2,000` permutation FDR) trained on `PANC-1` and `A549` and externally validated on up to **5 unseen cancer lines across 4 organs** (`CFPAC-1`, `MIA PaCa-2`, `NCI-H460`, `SW480`, `KATO III`) against healthy human pancreatic ductal cells (`hTERT-HPNE`), two mTOR/p70S6K-primed traps achieved **100% pan-cancer replication**:

| Sequential Trap ($A \to B$) | Clinical Status | Cancer Replication | Mean Cancer $T(A \to B)$ | Reverse $T(B \to A)$ | Healthy `hTERT-HPNE` | Exact Asymmetry $p$ | Cancer > HPNE $p$ | Conserved Escape Mechanism |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`LY-2584702` $\to$ `PH-797804`** | Phase I $\to$ Phase II | **7 / 7** (4 organs) | `+0.232` | `+0.069` | **`-0.237`** | **`0.0078`** | **`0.0078`** | Mitochondrial **OXPHOS** (KEGG `adj. p = 2.3e-16`) + **`GPX4/GPX1`** ferroptosis shield |
| **`AZD-8055` $\to$ `Abemaciclib`** | Phase I $\to$ **FDA Approved** | **6 / 6** (3/3 PDAC) | `+0.142` | `-0.0001` | **`-0.121`** | **`0.0156`** | **`0.0156`** | **`OPTN`** selective autophagy (6/6) + **`JAK1/STAT5B`** survival (Reactome `adj. p = 0.030`) |

---

## Publication Figures

### Figure 1 — Zero-Noise Discovery & Healthy-Tissue Selectivity
![Figure 1](results/figures/clean_signaling_discovery.png)

### Figure 2 — External Validation Across 4 Organs vs. Healthy `hTERT-HPNE`
![Figure 2](results/figures/external_validation_fda_traps.png)

### Figure 3 — Directional Asymmetry ($A \to B > B \to A$) & Conserved Core Escape Genes
![Figure 3](results/figures/fig3_pancancer_mechanism_and_asymmetry.png)

### Figure 4 — Enrichr Pathway Enrichment & Mechanistic Core Gene Map
![Figure 4](results/figures/fig4_mechanistic_pathways.png)

---

## Deliverables & Reproduction

- **Manuscript Draft (IMRaD, English):** [`PAPER_DRAFT.md`](PAPER_DRAFT.md) | `deliverables/PAPER_DRAFT.pdf`
- **Wet-Lab (*In Vitro*) Validation Protocol (1-Page, Turkish):** [`WETLAB_PROTOCOL.md`](WETLAB_PROTOCOL.md) | `deliverables/WETLAB_PROTOCOL.pdf`

```bash
# Re-run full discovery, external validation, mechanistic enrichment, and figure generation
python clean_scan.py
python clean_signaling.py
python external_validate.py
python mechanistic_proof.py
python build_publication_package.py
```

*Note: All findings are computational hypotheses derived from single-agent Tahoe-100M transcriptomic perturbations and require physical sequential in-vitro verification.*
