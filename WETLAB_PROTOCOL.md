# Islak Laboratuvar (*In Vitro*) Doğrulama ve İşbirliği Protokolü (1 Sayfalık Özet)

**Proje:** Tahoe-100M Tek-Hücre Pertürbasyon Atlasından Keşfedilen Kanser-Seçici Sıralı ("One-Two Punch") İlaç Tuzaklarının Hücre Kültüründe Doğrulanması  
**Hazırlayan:** Mustafa Şahingöz (Fırat Üniversitesi, Yazılım Mühendisliği)  
**Veri ve Kod Deposu:** `https://github.com/250542008-sanat/sanal-hucre`

---

## 1. Test Edilecek 2 Öncelikli Aday (DrugComb'da Hiç Denenmemiş, Sıra-Bağımlı)

| Öncelik | Sıralı Protokol ($A \to B$) | Klinik Durum | Hedef Kanser Hatları | Sağlıklı Kontrol | Öngörülen Kaçış Mekanizması |
|---|---|---|---|---|---|
| **1 (Hızlı Klinik)** | **`AZD-8055`** (mTORC1/2) $\to$ **`Abemaciclib`** (CDK4/6) | Faz 1 + **FDA Onaylı** | `PANC-1`, `CFPAC-1`, `MIA PaCa-2` (Pankreas) | `hTERT-HPNE` (Sağlıklı Pankreas) | `OPTN` otofaji + `JAK1/STAT5B` sağkalım kapanması (`p = 0.0156`) |
| **2 (Pan-Kanser)** | **`LY-2584702`** (p70S6K) $\to$ **`PH-797804`** (p38 MAPK) | Faz 1 + Faz 2 | `NCI-H460`, `A549` (Akciğer), `PANC-1` | `hTERT-HPNE` (ve opsiyonel `BEAS-2B`) | Mitokondriyal **OXPHOS** (`adj. p = 2.3×10⁻¹⁶`) + **`GPX4/GPX1`** ferroptoz kalkanı çöküşü (`p = 0.0078`) |

---

## 2. Deney Tasarımı (96-Kuyucuklu Plaka, 6 Deney Kolu × 3 Biyolojik Tekrar)

Bu keşfin temel iddiası kombinasyonun **sıraya bağımlı ($A \to B > B \to A$)** ve **sağlıklı dokuda koruyucu** olmasıdır. Her hücre hattında aşağıdaki 6 kol paralel yürütülür:

1. **Kontrol (DMSO):** 72 saat taşıyıcı kontrolü (`%0.1 DMSO`).
2. **Tekli Primer ($A$):** 24 saat İlaç $A$ $\to$ taze besiyeri (48 saat).
3. **Tekli Finisher ($B$):** 24 saat DMSO $\to$ 48 saat İlaç $B$.
4. **Eşzamanlı ($A + B$):** 72 saat boyunca $A$ ve $B$ birlikte (klasik kombinasyon kıyaslaması).
5. **Ters Sıra ($B \to A$ — Negatif Sıra Kontrolü):** 24 saat İlaç $B$ $\to$ yıkama $\to$ 48 saat İlaç $A$.
6. **Hedef Sıralı Tuzak ($A \to B$ — Asıl Hipotez):** 24 saat İlaç $A$ (kaçış durumunu açma) $\to$ yıkama (veya doğrudan ekleme) $\to$ 48 saat İlaç $B$.

* **Doz Titrasyon Matrisi:** Primer $A$ ve Finisher $B$ için 3 konsantrasyon (`0.5 µM`, `2.0 µM`, `5.0 µM`) ile stres-eşik penceresi haritalanır (Tahoe-100M `Plate 3` karşılığı `5.0 µM`).

---

## 3. Ölçüm ve Başarı Kriterleri (1–2 Haftalık İş Akışı)

1. **Hücre Canlılığı ve Sinerji (Birincil Sonlanım):**
   - 72. saatte **CellTiter-Glo** (veya MTT/CCK-8) ile canlılık ölçülür; Bliss Bağımsızlık / HSA sinerji skorları hesaplanır.
   - **Başarı Kriteri:** Kanser hatlarında **Kol 6 ($A \to B$) canlılığı**, hem Tekli ($A$, $B$) hem de **Ters Sıra ($B \to A$)** kolundan istatistiksel olarak anlamlı derecede düşük olmalı (`p < 0.05`, $\ge %20$ ek öldürme), buna karşın sağlıklı **`hTERT-HPNE`** hattında canlılık korunmalıdır (Terapötik İndeks > 2x).
2. **Mekanistik Biyobelirteç Doğrulaması (RT-qPCR veya Western Blot — 24. ve 48. Saat):**
   - `LY-2584702 → PH-797804` için: **`GPX4`**, **`COX7B`**, **`NDUFA13`**, **`ISG15`** (24. saatte `LY-2584702` ile artış, 48. saatte `PH-797804` ile düşüş; opsiyonel BODIPY-C11 ile lipid peroksidasyonu / ferroptoz testi).
   - `AZD-8055 → Abemaciclib` için: **`OPTN`**, **`STAT5B`**, **`JAK1`**, **`LC3B-II/I`** (otofaji akışı kontrolü).

---

## 4. Beklenen Bilimsel Çıktı

Bu 2 haftalık *in vitro* doğrulama pozitif sonuçlandığında, hazır durumdaki hesaplamalı makale (`PAPER_DRAFT.md` + 4 ana figür) ile birleştirilerek ortak yazarlı yüksek etkili bir **Q1 onkoloji / farmakoloji makalesi** (veya TÜBİTAK 1001 / 2209-A projesi) olarak yayına gönderilecektir.
