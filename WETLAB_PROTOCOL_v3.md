# Islak Laboratuvar (*In Vitro*) Doğrulama ve İşbirliği Protokolü (v3.0)

**Proje:** `SeqTrap v3.0` Çok-Modlu Sanal Hücre Platformu ile Keşfedilen `KRAS`/`BRAF`-Seçici Sıralı ("One-Two Punch") Kanser İlaç Tuzaklarının Hücre Kültüründe Doğrulanması  
**Hazırlayan:** Mustafa Şahingöz (Fırat Üniversitesi, Yazılım Mühendisliği) | **Depo:** `github.com/250542008-sanat/sanal-hucre`

---

## 1. Dört Bağımsız Veri Tabanıyla Doğrulanmış 2 Ana Aday + %100 FDA Onaylı Yedek

| Kol | Sıralı Protokol ($A \to B$) | Klinik Durum & Kimya | Hedef Genotip & Öncelikli Hatlar | Çok-Modlu Hesaplamalı Kanıt (Tahoe + TCGA + DepMap + AI) |
|---|---|---|---|---|
| **Kol 1 (KRAS)** | **`AZD-8055`** (mTORC1/2) $\to$ **`Abemaciclib`** (CDK4/6) | Faz 1 + **FDA Onaylı** (`Ro5 ✓`) | **`KRAS`-mutant** (`p = 0.0081`): `MIA PaCa-2`, `PANC-1`, `CFPAC-1` | **12/13 kanser** (`p = 1.6×10⁻⁴`), sağlıklı `hTERT-HPNE` sessiz (`-0.12`); **Sanal Hücre AI `r = +0.84` (`p = 0.0006`)**; `OPTN`/`JAK1` (`KRAS p = 3.0×10⁻⁶`) |
| **Kol 2 (BRAF / Pan)** | **`LY-2584702`** (p70S6K) $\to$ **`PH-797804`** (p38 MAPK) | Faz 1 + Faz 2 (`Ro5 ✓`) | **`BRAF V600E` & Pan**: `COLO 205`, `RKO` (Kolon), `NCI-H460` | **12/12 kanser** (`p = 2.4×10⁻⁴`), `hTERT-HPNE` sessiz (`-0.24`); DepMap CRISPR fiziksel ölüm (`GPX4`, `COX7B %69`); PRISM tekli toksisite çok düşük (`%0.8` / `%6.2`) |
| **Klinik Yedek** | **`Alpelisib`** (PI3Kα) $\to$ **`Abemaciclib`** (CDK4/6) | **%100 FDA Onaylı** (`QED 0.75`) | `KRAS` / `PIK3CA` solid tümörler | Tahoe-100M Plate 3 doğrudan deneysel seçici skor **`+0.14`**; klinik yeniden konumlandırma yedeği |

*TCGA Klinik Kapsamı:* İki kollu karar ağacı gerçek hasta verisinde pankreas kanserinin **%65,4'ünü**, kolorektal kanserin **%49,4'ünü** ve akciğer adenokarsinomunun **%31,3'ünü** (**558 / 1.279 hasta = %43,6**) doğrudan kapsar.

## 2. Deney Tasarımı (96-Kuyucuklu Plaka — 6 Kol × 3 Biyolojik Tekrar, 1–2 Hafta)

1. **Kontrol (`DMSO`):** 72 saat taşıyıcı kontrolü (`%0.1 DMSO`).
2. **Tekli Primer ($A$):** 24 saat İlaç $A$ $\to$ yıkama + 48 saat taze besiyeri.
3. **Tekli Finisher ($B$):** 24 saat DMSO $\to$ 48 saat İlaç $B$.
4. **Eşzamanlı ($A + B$):** 72 saat birlikte uygulama (klasik kombinasyon kıyaslaması).
5. **Ters Sıra ($B \to A$, Negatif Sıra Kontrolü):** 24 saat İlaç $B$ $\to$ yıkama $\to$ 48 saat İlaç $A$.
6. **Hedef Sıralı Tuzak ($A \to B$, Asıl Hipotez):** 24 saat İlaç $A$ (kaçış programını açma) $\to$ yıkama $\to$ 48 saat İlaç $B$.

*Doz Titrasyonu & Kontrol:* Her ilaç için `0.5 µM`, `2.0 µM` ve `5.0 µM` taranır; sağlıklı doku kontrolü olarak organ-eşleşmeli **`hTERT-HPNE`** (opsiyonel `BEAS-2B`) kullanılır.

## 3. Ölçüm, Başarı Kriterleri ve Ortak Yayın Çıktısı

1. **Birincil Sonlanım (72. Saat Canlılık):** CellTiter-Glo / MTT / CCK-8 ile ölçülür. Kanser hatlarında **Kol 6 ($A \to B$)** canlılığının hem tekli kollardan hem de **Ters Sıra ($B \to A$)** kolundan anlamlı derecede düşük olması (`p < 0.05`, $\ge %20$ ek öldürme) ve `hTERT-HPNE`'de canlılığın korunması (Terapötik İndeks > 2x) hedeflenir.
2. **Mekanistik Doğrulama (24. ve 48. Saat RT-qPCR / WB):** Kol 1 için **`OPTN`**, **`JAK1`**, **`STAT5B`**; Kol 2 için **`GPX4`**, **`COX7B`**, **`NDUFB10`**, **`ISG15`** (opsiyonel BODIPY-C11 ferroptoz testi) ölçülür.
3. **Ortak Çıktı:** Pozitif doğrulama halinde hazır durumdaki 7 figürlü İngilizce makale (`PAPER_DRAFT_v3.pdf`) ile birleştirilerek ortak yazarlı yüksek etkili **Q1 onkoloji/farmakoloji yayını** (veya TÜBİTAK projesi) olarak sunulacaktır.
