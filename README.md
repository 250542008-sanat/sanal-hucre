# Sanal Hücre ve İlaç Kombinasyonu (Virtual Cell + Drug Synergy)

Bu proje, **Tahoe-100M** tek-hücre pertürbasyon transkriptomiği atlasını ve **RDKit** moleküler yapı temsillerini birleştirerek, **DrugComb** onkoloji kombinasyon taraması üzerinde veri sızıntısı olmadan görülmemiş ilaç çiftleri için duyarlılık (**CSS**) ve sinerji (**Synergy_ZIP**) tahmini yapmayı ve daha önce hiç test edilmemiş yeni ilaç kombinasyonları keşfetmeyi amaçlamaktadır.

---

## 1. Veri Sızıntısız (Strict Cold-Drug) Metodoloji

Literatürdeki birçok ilaç sinerjisi modeli, standart rastgele bölmede veya tek sütunlu (`Drug1`) soğuk bölmede gizli **kısayol öğrenme (shortcut learning)** tuzağına düşer:

1. **Çapraz İlaç Sızıntısı Tespiti (`data_loader.py` → `splits.py`):**
   - PyTDC `DrugComb` (`297,098` satır, `129` ham `Drug_ID`, `59` hücre hattı) üzerinde standart `cold_split(column_name="Drug1")` uygulandığında, test setindeki `25` görülmemiş `Drug1_ID`'den **24 tanesinin eğitim setinde `Drug2_ID` sütununda yer aldığı** saptandı.
   - Ayrıca `ETOPOSIDE`↔`NSC141540` ve `DOXORUBICIN`↔`ADM HYDROCHLORIDE` gibi tuz/marka/kod ikizleri tuzsuz SMILES + kanonik ad eşlemesiyle **122 kanonik ilaç grubunda** birleştirildi.
   - Çift yönlü sızıntısız bölme (`strict_cold_drug_split`) ile test ilaçlarının eğitimde **ne `Drug1_ID` ne de `Drug2_ID`** sütununda bulunmaması garanti altına alındı (`Train ∩ Test = 0`).

2. **Disk Doldurmadan Tahoe-100M İmza Çıkarımı (`tahoe_matcher.py` → `tahoe_context_expander.py`):**
   - `tahoebio/Tahoe-100M` (`pseudobulk_differential_expression`, `1,026` shard, `88.86 GB`) atlası diske indirilmeden RAM içi ve seyrek HTTP Range istekleriyle tarandı (`~19.9 GB` yerine `3.53 GB` ağ aktarımı).
   - DrugComb ile kesişen **44 kanonik ilaç** (`49` DrugComb ID, `50,618` DrugComb satırı) ve `17` ortak hücre hattının **11 tanesi** (`a498`, `a549`, `colo205`, `hct15`, `hop62`, `hs578t`, `ht29`, `loximvi`, `ncih23`, `ncih460`, `skmel2`) için `(drug, cell_line)` bağlam kapsamı **%16.0'dan %64.7'ye** (`484 / 748` çift × `1,000` yüksek varyanslı gen) çıkarıldı.

3. **Sızıntısız Multi-Modal + Permütasyon-Simetrik Öznitelikler:**
   - `{Drug1, Drug2}` sırası keyfi olduğu için tüm çift vektörleri permütasyon-simetrik kuruldu: $u_1 + u_2$, $|u_1 - u_2|$, $u_1 \odot u_2$.
   - `StandardScaler` ve `TruncatedSVD(n_components=16)` her CV katlamasında yalnızca eğitim ilaçları (`D_train`) üzerinde fit edildi.
   - Küçük ilaç örnekleminde ezberlemeyi engellemek için hiperparametreler ve erken durdurma **iç ilaç-grubu doğrulaması** ile seçildi ve düşük derinlikli düzenli LightGBM (`max_depth=3`, `num_leaves∈{7,11}`, `min_child_samples=80`, `reg_alpha=5.0`, `reg_lambda∈{15,50}`) kullanıldı.

---

## 2. Model Gelişim Tablosu (`Baseline` → `Model v3`)

Aşağıdaki sonuçlar **17 ortak hücre hattı (`n = 14,457` satır, `44` kanonik ilaç)** üzerinde **5-Fold Drug-Group CV** (`both_cold`: iki ilaç da eğitimde hiç görülmemiş; `single_cold`: 1 yeni + 1 bilinen ilaç) ile elde edilmiştir:

| Aşama / Model | CSS `both_cold` (RMSE / r / ρ) | CSS `single_cold` (RMSE / r / ρ) | Synergy_ZIP `both_cold` (RMSE / r / ρ) | Synergy_ZIP `single_cold` (RMSE / r / ρ) |
| :--- | :---: | :---: | :---: | :---: |
| **Kontrol:** `One-Hot ID + Ridge` | `21.53 / 0.213 / 0.203` | `18.41 / 0.524 / 0.501` | `5.77 / 0.120 / 0.139` | `4.99 / 0.301 / 0.286` |
| **Tek Modalite (Biyoloji):** `Model v3 Yalnızca Tahoe + LGBM` | `21.45 / 0.278 / 0.249` | `19.04 / 0.482 / 0.447` | `5.83 / 0.089 / 0.092` | `5.09 / 0.222 / 0.218` |
| **Tek Modalite (Kimya):** `Yalnızca RDKit + LGBM` | `21.02 / 0.437 / 0.430` | — | **`5.68`** / `0.201` / `0.181` | — |
| **Model v2:** `%16 Kapsam (Ctx+RDKit) + LGBM` | `20.32 / 0.455 / 0.450` | `17.50` / **`0.606 / 0.605`** | **`5.65 / 0.243 / 0.235`** | **`4.84 / 0.390 / 0.347`** |
| **Model v3:** `%64.7 Kapsam + Mekanistik Etkileşim + RDKit + LGBM` | **`20.06 / 0.484 / 0.482`** | **`17.48`** / `0.605 / 0.601` | `5.73 / 0.191 / 0.168` | `4.85 / 0.385 / 0.338` |

> **Özet Bulgular:**
> - **Tam Katı Çift (`both_cold`) Dönüm Noktası:** Başlangıçta (`model_v1`) kimlik tabanlı kontrolün gerisinde kalan model, simetrik multi-modal temsil ve düzenli LightGBM ile `CSS`'te Pearson korelasyonunu **0.213 → 0.484**'e, `Synergy_ZIP`'te **0.120 → 0.243 (`v2`) / 0.191 (`v3`)** seviyesine yükseltti.
> - **Kimya vs. Biyoloji Tamamlayıcılığı:** `RDKit` kimyasal öznitelikleri `Synergy_ZIP` karar ağacında toplam kazancın **%82.9**'unu oluştururken (`Hücre Bağlamı: %9.9`, `Tahoe-100M SVD: %5.8`, `Mekanistik Etkileşim: %1.4`), Tahoe-100M hücre bağlamı + mekanistik etkileşim özniteliklerinin eklenmesi `CSS both_cold` başarımını en yüksek düzeye taşıdı (`r = 0.484`, `RMSE = 20.06`).

---

## 3. Mekanistik Bulgu: Yolak Ortogonalliği

Out-of-fold test çiftleri (`n = 9,279` doğrudan bağlam imzalı tekil `(Drug1, Drug2, Cell_Line)` üçlüsü) üzerinde yapılan analizde, aynı hücre hattındaki iki ilacın transkriptomik yanıtlarının kosinüs benzerliği (`cos_sim(v1, v2)`) düştükçe yüksek sinerji olasılığının arttığı gözlendi:

- **Zıt Yolak (`cos_sim < 0.0`, `n = 573`):** `Synergy_ZIP > 5.0` oranı **%17.8**, `ZIP > 10.0` oranı **%7.5**.
- **Ortogonal Yolak (`0.0 ≤ cos_sim ≤ 0.15`, `n = 4,294`):** `Synergy_ZIP > 5.0` oranı **%13.2**, `ZIP > 10.0` oranı **%4.6**.
- **Çakışan Yolak (`cos_sim > 0.15`, `n = 4,412`):** `Synergy_ZIP > 5.0` oranı **%12.3**, `ZIP > 10.0` oranı **%4.4**.

Örneğin tam katı `both_cold` test setinde en yüksek sinerji öngörülen ve gerçekte de güçlü sinerjik çıkan çiftler (`Vandetanib + Paclitaxel @ HT29`: gerçek `ZIP = 18.89`, `cos_sim = -0.016`; `Vandetanib + Paclitaxel @ HS 578T`: gerçek `ZIP = 19.28`, `cos_sim = -0.011`; `Vismodegib + Paclitaxel @ NCI-H460`: gerçek `ZIP = 11.46`, `cos_sim = -0.022`) birbirinden ortogonal hücresel yolakları hedeflemektedir.

---

## 4. Sanal Tarama (Virtual Screening) — En İyi 10 Yeni İlaç Kombinasyonu

`virtual_screening.py`, bağlam imzası tam olan `44` ilaç × `11` hücre hattı uzayında DrugComb'da daha önce hiç birlikte test edilmemiş **`1,779` `(Drug1, Drug2, Cell_Line)` üçlüsünü** (`107` çift hiçbir hücre hattında test edilmemiş) 5-fold `model_v3` ensemble'ı ile taradı.

Ortogonal (`|cos_sim| ≤ 0.15`) ve düşük epistemik belirsizlikli (`std_ZIP ≤ 0.599`, medyan altı; çift başına en fazla 2 hücre hattı) **en iyi 10 yeni aday** ([results/novel_candidates.csv](results/novel_candidates.csv)):

| Sıra | Drug1 | Drug2 | Hücre Hattı | `pred_ZIP` | `std_ZIP` | `pred_CSS` | `cos_sim` | `opp_sign_ratio` | Hiçbir Hücrede Test Edilmemiş |
| :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **1** | `PACLITAXEL` | `VINBLASTINE` | `SK-MEL-2` | **2.114** | 0.380 | 20.931 | -0.024 | 0.369 | Hayır |
| **2** | `PACLITAXEL` | `VINCRISTINE SULFATE` | `SK-MEL-2` | **1.572** | 0.343 | 25.524 | 0.021 | 0.396 | Hayır |
| **3** | `PACLITAXEL` | `ANTIBIOTIC AY 22989` *(Rapamycin)* | `SK-MEL-2` | **1.659** | 0.588 | 20.375 | 0.029 | 0.377 | Hayır |
| **4** | `NSC733504` *(Everolimus)* | `VINCRISTINE SULFATE` | `SK-MEL-2` | **1.689** | 0.497 | 19.475 | 0.073 | 0.391 | Hayır |
| **5** | `PACLITAXEL` | `VINCRISTINE SULFATE` | `HT29` | **1.494** | 0.314 | 32.390 | -0.048 | 0.378 | Hayır |
| **6** | `DINACICLIB` | `LAPATINIB` | `COLO 205` | **1.469** | 0.299 | 45.598 | 0.131 | 0.209 | Hayır |
| **7** | `DEXAMETHASONE` | `LAPATINIB` | `SK-MEL-2` | **1.113** | 0.434 | 18.450 | 0.034 | 0.292 | Hayır |
| **8** | `DEXAMETHASONE` | `LAPATINIB` | `HS 578T` | **1.013** | 0.495 | 16.551 | 0.039 | 0.310 | Hayır |
| **9** | `NSC733504` *(Everolimus)* | `ANTIBIOTIC AY 22989` *(Rapamycin)* | `SK-MEL-2` | **0.765** | 0.334 | 12.515 | 0.024 | 0.377 | Hayır |
| **10** | `DINACICLIB` | `GEFITINIB` | `COLO 205` | **0.828** | 0.412 | 43.537 | 0.039 | 0.163 | **Evet** |

*(Not: DrugComb'da `ANTIBIOTIC AY 22989` = Rapamycin, `NSC733504` = Everolimus'tur. 10. sıradaki `DINACICLIB + GEFITINIB` çifti tüm DrugComb veri tabanındaki hiçbir hücre hattında daha önce test edilmemiş tamamen yeni bir CDK + EGFR inhibitörü adayıdır ve `COLO 205` kolon kanseri hattında yüksek duyarlılık [`pred_CSS = 43.54`] öngörmektedir.)*

---

## 5. Grafikler

### Ablation Karşılaştırması (`both_cold`)
![Ablation Karşılaştırması](results/figures/ablation_comparison.png)

### Mekanistik Yolak Ortogonalliği ve Sinerji
![Yolak Ortogonalliği ve Sinerji](results/figures/orthogonality_synergy.png)

### Model v3 Öznitelik Önem Analizi
![Öznitelik Önem Analizi](results/figures/feature_importance.png)

---

## 6. Dosya Yapısı ve Çalıştırma

```text
sanal-hucre/
├── data_loader.py               # DrugComb cold_split ve Tahoe-100M streaming doğrulama
├── baseline_test.py             # Tek yönlü bölmede kısayol öğrenme taban çizgileri
├── splits.py                    # Çift yönlü sızıntısız strict_cold_drug_split
├── tahoe_matcher.py             # Tahoe-100M ↔ DrugComb eşleştirme ve plaka taraması
├── tahoe_context_expander.py    # Seyrek HTTP Range ile %64.7 (drug, cell) bağlam taraması
├── model_v1.py                  # İlk Tahoe-100M SVD + Ridge / LightGBM kıyaslaması
├── model_v2_multimodal.py       # RDKit + Tahoe-100M simetrik 5-Fold CV
├── model_v2_context.py          # Hücre hattı bağlamı deneyi
├── model_v3.py                  # Genişletilmiş bağlam + 19 mekanistik etkileşim + hata analizi
├── virtual_screening.py         # 1,779 test edilmemiş aday için 5-fold ensemble taraması
├── generate_plots.py            # 300 DPI yayın kalitesinde PNG grafik üretimi
├── data/                        # İmzalar, OOF tahminler, CV ve önem tabloları
└── results/
    ├── novel_candidates.csv     # En iyi 10 yeni aday kombinasyon
    ├── all_untested_predictions.csv
    ├── ablation_both_cold_summary.csv
    └── figures/                 # ablation_comparison.png, orthogonality_synergy.png, feature_importance.png
```

```bash
# Tüm analizleri yeniden üretmek için:
./venv/bin/python virtual_screening.py
./venv/bin/python generate_plots.py
```

---

## Sıralı Evrimsel Tuzak Motoru (One-Two Punch Discovery)

Klasik eşzamanlı sinerji modellerinin aksine ($A + B = B + A$), bu motor sıraya bağımlı asimetrik ilaç tuzaklarını ($A \rightarrow B \neq B \rightarrow A$) keşfeder:

- **1. Sıradaki Şampiyon Tuzak:** `PF-06260933` (MAP4K4 inh.) $\rightarrow$ `Alpelisib` (PI3Kα inh.) @ **A549**
- **Asimetri Kanıtı:** Doğru sıra skoru **`+2.940`**, ters sıra skoru **`-0.789`** (Asimetri $\Delta = +3.729$, `FDR = 0.0002`, 5.000 permütasyon)
- **Mekanizma:** 1. hamlede (`PF-06260933`) açılan metastaz/EMT (`TWIST1 +6.51`, `SNAI2 +4.71`) ve ilaç pompası (`ABCB1 +5.10`) kaçış genleri, 2. hamlede (`Alpelisib`) sertçe kapatılır (`TWIST1 -2.77`, `SNAI2 -3.25`, `ABCB1 -1.71`).

![One-Two Punch Gen Mekanizması](results/figures/one_two_punch_genes.png)
![Sıralı Tuzak Asimetrisi](results/figures/sequential_trap_asymmetry.png)
