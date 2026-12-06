# SeqTrap v3.0 (`sanal-hucre`) — Multi-Modal Virtual Cell & Asymmetric Sequential Drug Trap Platform
[[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24873501-blue)](https://doi.org/10.5281/zenodo.24873501)](https://doi.org/10.5281/zenodo.24873501)

[![Tahoe-100M](https://img.shields.io/badge/Tahoe--100M-12%2F12%20%26%2012%2F13%20Replicated-16a34a)](#)
[![DepMap](https://img.shields.io/badge/DepMap-1178%20CRISPR%20%2B%20567%20PRISM-2563eb)](#)
[![VirtualCell](https://img.shields.io/badge/Virtual%20Cell%20AI-Nested%20LOOCV%20r%3D%2B0.84%20(p%3D0.0006)-dc2626)](#)
[![TCGA](https://img.shields.io/badge/TCGA%20Eligibility-43.6%25%20(558%2F1279%20Patients)-0f766e)](#)

Open-source computational oncology platform uniting **Tahoe-100M**, **TCGA Pan-Cancer Atlas**, **Broad DepMap CRISPR & PRISM 24Q2**, and a **zero-leakage Nested-LOOCV Virtual Cell AI** to discover biomarker-stratified, order-dependent ("one-two punch") sequential cancer therapies ($A \to B$) that spare non-malignant human cells (`hTERT-HPNE`).

---

## Core v3.0 Scientific Highlights

| Sequential Trap ($A \to B$) | Clinical Stage & MedChem | Pan-Cancer Replication | Healthy `hTERT-HPNE` | Biomarker & TCGA Coverage | DepMap Physical & Virtual Cell AI |
|---|---|---:|---:|---|---|
| **`AZD-8055` $\to$ `Abemaciclib`** | Phase I $\to$ **FDA Approved** (`Ro5 ✓`) | **12 / 13** (`p = 1.6e-4`) | **Silent (`-0.12`)** | **`KRAS`-mutant** (`5x`, `p = 0.0081`); **65.4% `PAAD`** | **Virtual Cell AI `r = +0.84` (`p = 0.0006`)**; `JAK1` KRAS `p = 3.0e-6` |
| **`LY-2584702` $\to$ `PH-797804`** | Phase I $\to$ Phase II (`Ro5 ✓`) | **12 / 12 (100%)** (`p = 2.4e-4`) | **Silent (`-0.24`)** | **`BRAF V600E` & Pan** (`COLO 205 +0.80`); **Total 43.6% TCGA** | CRISPR lethal (`GPX4`, `COX7B 69%`); PRISM single-agent kill `0.8%` / `6.2%` |
| **`Alpelisib` $\to$ `Abemaciclib`** | **100% FDA Approved** (`QED 0.75`) | Plate 3 Backup | Selective (`+0.14`) | PI3K/mTOR-axis clinic-ready twin | Empirical Tahoe-100M Plate 3 validation |

---

## Publication Figures (v3.0 — 100% English)

### Figure 1 — Pan-Cancer Replication Atlas (13 Cancer Lines vs. Healthy `hTERT-HPNE`)
![Pan-Cancer Atlas](results/figures/v2_pan50_atlas.png)

### Figure 2 — Mechanistic Pathway Enrichment & Core Gene Map
![Mechanistic Pathways](results/figures/v2_mechanistic_pathways_en.png)

### Figure 3 — Precision Oncology Biomarker Bifurcation (`KRAS` vs. `BRAF V600E`, `p = 0.0081`)
![Biomarker Map](results/figures/v2_biomarker_kras_braf.png)

### Figure 4 — Real-World TCGA Patient Eligibility (`558 / 1,279` Patients = `43.6%`)
![TCGA Clinical Coverage](results/figures/v2_tcga_clinical_coverage.png)

### Figure 5 — Independent Physical Essentiality (Broad DepMap CRISPR, `N = 1,178` Cancer Lines)
![DepMap CRISPR](results/figures/v3_depmap_crispr_validation.png)

### Figure 6 — Broad PRISM 24Q2 Viability & Zero-Leakage Virtual Cell AI (`r = +0.84`, `1,178` Tumors)
![PRISM and Virtual Cell AI](results/figures/v3_prism_virtualcell.png)

### Figure 7 — Medicinal Chemistry (`Ro5 ✓`), 2D-QSAR Negative Control & FDA Repurposing
![MedChem and FDA](results/figures/v3_chem_fda_repurposing.png)

---

## Quickstart (`SeqTrap v3.0` CLI)

```bash
python seqtrap.py --data data/pan50_4drugs_plate3.parquet --drug-a "AZD-8055" --drug-b "Abemaciclib"
python seqtrap.py --data data/pan50_4drugs_plate3.parquet --drug-a "LY-2584702" --drug-b "PH-797804"
```

## Deliverables
- **Full English Manuscript (v3.0, 7 Figures + S1):** [`PAPER_DRAFT_v3.md`](PAPER_DRAFT_v3.md) | [`deliverables/PAPER_DRAFT_v3.pdf`](deliverables/PAPER_DRAFT_v3.pdf)
- **2-Page Wet-Lab Validation Protocol (Turkish):** [`WETLAB_PROTOCOL_v3.md`](WETLAB_PROTOCOL_v3.md) | [`deliverables/WETLAB_PROTOCOL_v3.pdf`](deliverables/WETLAB_PROTOCOL_v3.pdf)
