# Aşama 2: Pan-Kanser Mekanistik Kanıt, Asimetri İstatistiği ve Yolak Zenginleştirmesi

## LY-2584702 → PH-797804 (p70S6K → p38 MAPK)

- **Kanser tutarlılığı:** 7/7 hat pozitif | **Kanser Ort ($A\to B$):** `+0.232` | **Ters Sıra ($B\to A$):** `+0.069` | **Sağlıklı (`hTERT-HPNE`):** `-0.237`
- **Yön Asimetrisi Permütasyon p-değeri:** `p = 0.0078` | **Kanser > Sağlıklı p-değeri:** `p = 0.0078`
- **Ortak Pan-Kanser Çekirdek Geni ($\ge 3$ hat):** **79 gen** (`hTERT-HPNE`'de kapanan: `4`)

| Gen | Kanser Hattı | Ort. A LFC | Ort. B LFC | HPNE A | HPNE B |
|---|---:|---:|---:|---:|---:|
| ISG15 | 7/7 | +1.02 | -2.35 | +0.76 | -1.59 |
| MT2A | 7/7 | +1.38 | -1.16 | +1.53 | -1.25 |
| CALM1 | 7/7 | +0.84 | -1.15 | +0.33 | -1.76 |
| SNHG25 | 6/7 | +1.18 | -1.30 | +0.00 | +0.00 |
| ATP5PD | 6/7 | +1.07 | -1.06 | +0.00 | -0.49 |
| ASTN2 | 6/7 | +0.73 | -1.16 | +0.10 | -0.28 |
| TRMT112 | 6/7 | +0.98 | -0.86 | +0.00 | -0.67 |
| UBB | 6/7 | +0.66 | -1.16 | +0.46 | -0.52 |
| MIF | 6/7 | +0.79 | -0.95 | +0.94 | -1.06 |
| GAS5 | 6/7 | +0.90 | -0.77 | +0.57 | -0.93 |
| UBC | 6/7 | +0.73 | -0.80 | +0.74 | -0.72 |
| CRIP1 | 5/7 | +1.11 | -1.51 | +0.00 | +0.00 |

**Zenginleştirilmiş Biyolojik Yolaklar (Enrichr):**

| Veritabanı | Yolak | FDR (adj. p) | Gen Sayısı | Örnek Genler |
|---|---|---:|---:|---|
| KEGG_2021_Human | Parkinson disease | 6.39e-19 | 20 | COX7B, NDUFA13, ATP5PD, NDUFB10, UQCRB, COX4I1 |
| KEGG_2021_Human | Oxidative phosphorylation | 2.30e-16 | 15 | COX7B, NDUFA13, ATP5PD, NDUFB10, UQCRB, COX4I1 |
| KEGG_2021_Human | Pathways of neurodegeneration | 2.66e-16 | 22 | GABARAPL2, COX7B, NDUFA13, GPX1, ATP5PD, NDUFB10 |
| MSigDB_Hallmark_2020 | Oxidative Phosphorylation | 5.97e-14 | 15 | COX7B, ATP5PD, GPX4, UQCRB, COX4I1, COX17 |
| KEGG_2021_Human | Huntington disease | 9.40e-14 | 17 | COX7B, NDUFA13, GPX1, ATP5PD, NDUFB10, UQCRB |
| KEGG_2021_Human | Alzheimer disease | 1.00e-13 | 18 | COX7B, NDUFA13, ATP5PD, NDUFB10, UQCRB, COX4I1 |
| KEGG_2021_Human | Prion disease | 1.95e-13 | 16 | COX7B, NDUFA13, ATP5PD, NDUFB10, UQCRB, COX4I1 |
| KEGG_2021_Human | Thermogenesis | 2.93e-13 | 15 | COX7B, NDUFA13, ATP5PD, NDUFB10, UQCRB, COX4I1 |

## AZD-8055 → Abemaciclib (mTORC1/2 → CDK4/6)

- **Kanser tutarlılığı:** 6/6 hat pozitif | **Kanser Ort ($A\to B$):** `+0.142` | **Ters Sıra ($B\to A$):** `-0.000` | **Sağlıklı (`hTERT-HPNE`):** `-0.121`
- **Yön Asimetrisi Permütasyon p-değeri:** `p = 0.0156` | **Kanser > Sağlıklı p-değeri:** `p = 0.0156`
- **Ortak Pan-Kanser Çekirdek Geni ($\ge 3$ hat):** **53 gen** (`hTERT-HPNE`'de kapanan: `2`)

| Gen | Kanser Hattı | Ort. A LFC | Ort. B LFC | HPNE A | HPNE B |
|---|---:|---:|---:|---:|---:|
| OPTN | 6/6 | +0.97 | -0.97 | +0.56 | +0.16 |
| KLHL24 | 5/6 | +0.67 | -2.93 | +0.18 | -1.92 |
| BBS9 | 5/6 | +1.26 | -1.20 | +0.52 | -0.73 |
| LINC00342 | 5/6 | +0.77 | -0.90 | +0.69 | -0.15 |
| PHF3 | 5/6 | +0.63 | -0.72 | +0.64 | -0.36 |
| NTN4 | 4/6 | +1.48 | -1.47 | +0.00 | +0.00 |
| PELI2 | 4/6 | +0.95 | -1.70 | +0.00 | +0.00 |
| BCAS3 | 4/6 | +0.90 | -1.68 | +0.36 | -1.63 |
| PCMTD1 | 4/6 | +0.71 | -1.65 | +0.69 | -1.36 |
| ZBTB20 | 4/6 | +0.71 | -1.61 | +0.68 | -0.83 |
| MARCHF8 | 4/6 | +0.84 | -1.30 | +0.69 | +0.00 |
| FOXP1 | 4/6 | +0.76 | -1.42 | +0.96 | -0.38 |

**Zenginleştirilmiş Biyolojik Yolaklar (Enrichr):**

| Veritabanı | Yolak | FDR (adj. p) | Gen Sayısı | Örnek Genler |
|---|---|---:|---:|---|
| Reactome_2022 | Interleukin-9 Signaling R-HSA-8985947 | 2.97e-02 | 2 | STAT5B, JAK1 |
| Reactome_2022 | Interleukin-21 Signaling R-HSA-9020958 | 2.97e-02 | 2 | STAT5B, JAK1 |
| Reactome_2022 | Interleukin-2 Signaling R-HSA-9020558 | 2.97e-02 | 2 | STAT5B, JAK1 |
| Reactome_2022 | Interleukin-15 Signaling R-HSA-8983432 | 3.06e-02 | 2 | STAT5B, JAK1 |
| Reactome_2022 | Signaling By FLT3 Fusion Proteins R-HSA-9703465 | 4.08e-02 | 2 | STAT5B, ETV6 |
| Reactome_2022 | Inactivation Of CSF3 (G-CSF) Signaling R-HSA-9705462 | 5.13e-02 | 2 | STAT5B, JAK1 |
| Reactome_2022 | Interleukin-7 Signaling R-HSA-1266695 | 5.13e-02 | 2 | STAT5B, JAK1 |
| Reactome_2022 | Interleukin-20 Family Signaling R-HSA-8854691 | 5.13e-02 | 2 | STAT5B, JAK1 |

## Palbociclib → PH-797804 (CDK4/6 → p38 MAPK)

- **Kanser tutarlılığı:** 5/7 hat pozitif | **Kanser Ort ($A\to B$):** `+0.103` | **Ters Sıra ($B\to A$):** `+0.033` | **Sağlıklı (`hTERT-HPNE`):** `-0.417`
- **Yön Asimetrisi Permütasyon p-değeri:** `p = 0.1875` | **Kanser > Sağlıklı p-değeri:** `p = 0.0078`
- **Ortak Pan-Kanser Çekirdek Geni ($\ge 3$ hat):** **45 gen** (`hTERT-HPNE`'de kapanan: `2`)

| Gen | Kanser Hattı | Ort. A LFC | Ort. B LFC | HPNE A | HPNE B |
|---|---:|---:|---:|---:|---:|
| IFI6 | 6/7 | +0.99 | -3.09 | +0.55 | -1.15 |
| NOL3 | 6/7 | +1.07 | -2.01 | +0.68 | +0.00 |
| IFITM1 | 5/7 | +0.76 | -2.38 | +0.34 | -1.39 |
| HLA-C | 5/7 | +1.31 | -1.13 | +1.38 | +0.05 |
| MACROD2 | 5/7 | +0.86 | -1.33 | +0.00 | +0.00 |
| AHNAK2 | 5/7 | +1.02 | -1.13 | +0.96 | +0.00 |
| RNF213 | 5/7 | +0.76 | -1.34 | +0.23 | -0.92 |
| IFITM3 | 5/7 | +0.66 | -1.08 | +0.65 | -0.39 |
| ALDOA | 5/7 | +0.72 | -0.78 | +0.71 | -0.84 |
| XAF1 | 4/7 | +0.91 | -2.20 | +0.00 | +0.00 |
| DDX60 | 4/7 | +0.83 | -2.20 | +0.35 | -1.64 |
| HLA-E | 4/7 | +0.69 | -2.45 | +0.46 | -1.66 |

**Zenginleştirilmiş Biyolojik Yolaklar (Enrichr):**

| Veritabanı | Yolak | FDR (adj. p) | Gen Sayısı | Örnek Genler |
|---|---|---:|---:|---|
| Reactome_2022 | Interferon Alpha/Beta Signaling R-HSA-909733 | 7.59e-22 | 14 | IFITM3, IFITM1, STAT1, HLA-B, IFI6, HLA-C |
| MSigDB_Hallmark_2020 | Interferon Gamma Response | 4.51e-18 | 15 | IFITM3, STAT1, HLA-B, ISG15, UBE2L6, PARP14 |
| Reactome_2022 | Interferon Signaling R-HSA-913531 | 2.41e-17 | 15 | IFITM3, IFITM1, STAT1, HLA-B, IFI6, HLA-C |
| MSigDB_Hallmark_2020 | Interferon Alpha Response | 3.06e-17 | 12 | IFITM3, IFITM1, OAS1, IFI27, PSME1, HLA-C |
| GO_Biological_Process_2023 | Defense Response To Symbiont (GO:0140546) | 4.59e-15 | 13 | IFITM3, IFITM1, STAT1, BNIP3, IFI6, ISG15 |
| GO_Biological_Process_2023 | Defense Response To Virus (GO:0051607) | 5.85e-14 | 13 | IFITM3, IFITM1, STAT1, BNIP3, IFI6, ISG15 |
| Reactome_2022 | Cytokine Signaling In Immune System R-HSA-1280215 | 3.85e-13 | 18 | IFITM3, IFITM1, CEBPD, STAT1, HLA-B, IFI6 |
| Reactome_2022 | Immune System R-HSA-168256 | 1.74e-10 | 23 | PRKN, IFITM3, IFITM1, DTX3L, CEBPD, STAT1 |

![Figür 3: Pan-Kanser Mekanizma ve Asimetri](figures/fig3_pancancer_mechanism_and_asymmetry.png)

