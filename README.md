# SeqTrap v2.0 (`sanal-hucre`) — Biomarker-Stratified Asymmetric Sequential Drug Trap Discovery

[![Dataset](https://img.shields.io/badge/Dataset-Tahoe--100M%20%2B%20TCGA-2563eb)](#)
[![Pan-Cancer](https://img.shields.io/badge/Pan--Cancer-12%2F12%20%26%2012%2F13%20Replicated-16a34a)](#)
[![Biomarker](https://img.shields.io/badge/Biomarker-KRAS%20vs%20BRAF%20V600E%20(p%3D0.0081)-7c3aed)](#)
[![TCGA](https://img.shields.io/badge/TCGA%20Coverage-43.6%25%20(558%2F1279%20Patients)-0f766e)](#)

Open-source computational oncology platform for discovering **order-dependent ("one-two punch") sequential cancer therapies** ($A \to B$) that trap adaptive transcriptional escape states across solid tumors while sparing non-malignant human cells (`hTERT-HPNE`).

---

## Core v2.0 Breakthroughs

| Sequential Trap ($A \to B$) | Clinical Stage | Pan-Cancer Replication | Healthy `hTERT-HPNE` | Statistical Power | Precision Oncology Biomarker | Conserved Escape Mechanism |
|---|---|---:|---:|---|---|---|
| **`LY-2584702` $\to$ `PH-797804`** | Phase I $\to$ Phase II | **12 / 12 (100%)** | **`-0.237`** | Sign `p = 2.44e-04` | **BRAF V600E** & Pan-Genotype (`COLO 205 +0.80`) | **OXPHOS** (`adj. p = 2.3e-16`) + **`GPX4/GPX1`** ferroptosis shield |
| **`AZD-8055` $\to$ `Abemaciclib`** | Phase I $\to$ **FDA Approved** | **12 / 13 (92.3%)** | **`-0.121`** | Perm `p = 1.60e-04` | **`KRAS`-mutant** (5x enriched, `p = 0.0081`) | **`OPTN`** selective autophagy + **`JAK1/STAT5B`** (`adj. p = 0.030`) |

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

```bash
# Score any ordered drug pair A -> B on a differential expression table
python seqtrap.py --data data/pan50_4drugs_plate3.parquet --drug-a "AZD-8055" --drug-b "Abemaciclib"
python seqtrap.py --data data/pan50_4drugs_plate3.parquet --drug-a "LY-2584702" --drug-b "PH-797804"
```

## Deliverables
- **Full English Manuscript (v2.0, 5 Figures):** [`PAPER_DRAFT_v2.md`](PAPER_DRAFT_v2.md) | [`deliverables/PAPER_DRAFT_v2.pdf`](deliverables/PAPER_DRAFT_v2.pdf)
- **2-Page Wet-Lab Validation Protocol (Turkish):** [`WETLAB_PROTOCOL_v2.md`](WETLAB_PROTOCOL_v2.md) | [`deliverables/WETLAB_PROTOCOL_v2.pdf`](deliverables/WETLAB_PROTOCOL_v2.pdf)
