# Islak Laboratuvar (*In Vitro*) Doğrulama ve İşbirliği Protokolü (v2.0)

**Proje:** `SeqTrap v2.0` ile Tahoe-100M Atlasından Keşfedilen `KRAS`/`BRAF`-Seçici Sıralı ("One-Two Punch") Kanser İlaç Tuzaklarının Hücre Kültüründe Doğrulanması  
**Hazırlayan:** Mustafa Şahingöz (Fırat Üniversitesi, Yazılım Mühendisliği) | **Depo:** `github.com/250542008-sanat/sanal-hucre`

---

## 1. Biyobelirteç-Ayrıştırılmış 2 Öncelikli Aday (DrugComb'da Hiç Denenmemiş, Sıra-Bağımlı)

| Kol & Öncelik | Sıralı Protokol ($A \to B$) | Klinik Durum | Hedef Genotip & Öncelikli Hatlar | Sağlıklı Kontrol | Hesaplamalı Kanıt & Mekanizma |
|---|---|---|---|---|---|
| **Kol 1 (KRAS)** | **`AZD-8055`** (mTORC1/2) $\to$ **`Abemaciclib`** (CDK4/6) | Faz 1 + **FDA Onaylı** | **`KRAS`-mutant** (`p = 0.0081`): `MIA PaCa-2`, `PANC-1`, `CFPAC-1` (Pankreas) | `hTERT-HPNE` (Sağlıklı Pankreas) | **12/13 kanser** (`p = 1.6×10⁻⁴`); `OPTN` otofaji + `JAK1/STAT5B` kapanması |
| **Kol 2 (BRAF / Pan)** | **`LY-2584702`** (p70S6K) $\to$ **`PH-797804`** (p38 MAPK) | Faz 1 + Faz 2 | **`BRAF V600E` & Pan-Kanser**: `COLO 205`, `RKO` (Kolon), `NCI-H460` (Akciğer) | `hTERT-HPNE` (opsiyonel `BEAS-2B`) | **12/12 kanser** (`p = 2.4×10⁻⁴`); Mitokondriyal **OXPHOS** (`adj. p = 2.3×10⁻¹⁶`) + **`GPX4`** |

*Klinik Kapsam (TCGA):* Bu iki kollu karar ağacı gerçek hasta verisinde pankreas kanserinin **%65,4'ünü**, kolorektal kanserin **%49,4'ünü** ve akciğer adenokarsinomunun **%31,3'ünü** (`558 / 1.279` hasta = **%43,6**) doğrudan kapsar.

## 2. Deney Tasarımı (96-Kuyucuklu Plaka — 6 Kol × 3 Biyolojik Tekrar, 1–2 Hafta)

1. **Kontrol (`DMSO`):** 72 saat taşıyıcı kontrolü (`%0.1 DMSO`).
2. **Tekli Primer ($A$):** 24 saat İlaç $A$ $\to$ yıkama + 48 saat taze besiyeri.
3. **Tekli Finisher ($B$):** 24 saat DMSO $\to$ 48 saat İlaç $B$.
4. **Eşzamanlı ($A + B$):** 72 saat birlikte uygulama (klasik kombinasyon kıyaslaması).
5. **Ters Sıra ($B \to A$, Negatif Sıra Kontrolü):** 24 saat İlaç $B$ $\to$ yıkama $\to$ 48 saat İlaç $A$.
6. **Hedef Sıralı Tuzak ($A \to B$, Asıl Hipotez):** 24 saat İlaç $A$ (kaçış programını açma) $\to$ yıkama $\to$ 48 saat İlaç $B$.

*Doz Titrasyonu:* Her ilaç için `0.5 µM`, `2.0 µM` ve `5.0 µM` (Tahoe-100M Plate 3 karşılığı) taranarak minimal etkili stres eşiği belirlenir.

## 3. Ölçüm, Başarı Kriterleri ve Ortak Yayın Çıktısı

1. **Birincil Sonlanım (Hücre Canlılığı & Sinerji — 72. Saat):** CellTiter-Glo (veya MTT/CCK-8) ile canlılık ölçülür. Kanser hatlarında **Kol 6 ($A \to B$)** canlılığının hem tekli kollardan hem de **Ters Sıra ($B \to A$)** kolundan anlamlı derecede düşük olması (`p < 0.05`, $\ge %20$ ek öldürme), buna karşın sağlıklı **`hTERT-HPNE`** hattında canlılığın korunması (Terapötik İndeks > 2x) hedeflenir.
2. **Mekanistik Doğrulama (RT-qPCR / Western Blot — 24. ve 48. Saat):** Kol 1 için **`OPTN`**, **`STAT5B`**, **`JAK1`**, `LC3B-II/I`; Kol 2 için **`GPX4`**, **`COX7B`**, **`NDUFA13`**, **`ISG15`** (ve opsiyonel BODIPY-C11 ferroptoz testi) ölçülür.
3. **Beklenen Çıktı:** Pozitif doğrulama halinde hazır durumdaki İngilizce makale (`PAPER_DRAFT_v2.pdf`) ve 5 yayın figürüyle birleştirilerek ortak yazarlı yüksek etkili **Q1 onkoloji / farmakoloji yayını** (veya TÜBİTAK 1001/2209-A projesi) olarak gönderilecektir.
