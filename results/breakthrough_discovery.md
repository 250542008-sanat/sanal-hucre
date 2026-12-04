# Direnç Kaçışını Kilitleme (Escape-Blocking) — Keşif Raporu

> Yeni model eğitilmedi. Yalnızca deterministik lineer cebir + gen-etiketi permütasyon testi (seed=20261204, 5000 permütasyon).

## 1. Filtre hunisi

| Aşama | Çift sayısı |
|---|---:|
| toplam_cift | 946 |
| gecmisi_var | 839 |
| kimya_yok(SMILES eksik) | 0 |
| tanimoto>=0.30 | 3 |
| cosine>0.25 | 13 |
| gecen | 91 |

## 2. Karar

- Skorlanan (hücre, A, B) üçlüsü: **1001** (91 çift × 11 hücre hattı).
- İki yönde de net baskılama (karşılıklı skor > 0) gösteren üçlü: **1 / 1001**. S(A→B)>0: 63, S(B→A)>0: 62 / 1001.
- İlk 50 aday içinde BH-FDR < 0.05: **2**; bunlardan karşılıklı skoru pozitif (gerçek baskılama) olan: **0**.
- **SONUÇ: Hiçbir aday tüm kriterleri geçemedi. Bu veriyle ‘mekanistik olarak kanıtlanmış yeni bir kaçış-kilitleme kombinasyonu’ iddiası YAPILMIYOR.**
  - clofarabine + dexamethasone (A549): FDR(BH)=0.050 ama karşılıklı skor = -0.066 (S_AB=-0.066, S_BA=+0.060) ≤ 0 → B, A'nın kaçış genlerini net olarak baskılamıyor; p-değeri yalnızca ‘rastgele genlerden daha az kötü’ olduğunu söylüyor (null, tüm ilaçlarda ortak pozitif log2FC kaymasıyla negatif tarafa kaymış). Mekanizma tanımına uymadığı için REDDEDİLDİ.
  - dexamethasone + retinoic acid (A498): FDR(BH)=0.030 ama karşılıklı skor = -0.113 (S_AB=-0.113, S_BA=-0.087) ≤ 0 → B, A'nın kaçış genlerini net olarak baskılamıyor; p-değeri yalnızca ‘rastgele genlerden daha az kötü’ olduğunu söylüyor (null, tüm ilaçlarda ortak pozitif log2FC kaymasıyla negatif tarafa kaymış). Mekanizma tanımına uymadığı için REDDEDİLDİ.

## 3. Skora göre ilk 5 çift — HEPSİ REDDEDİLDİ (şeffaflık için listelenmiştir, keşif değildir)

| # | İlaç A | İlaç B | Hücre | S(A→B) | S(B→A) | Karşılıklı (min) | Tanimoto | cos(global) | p (perm) | FDR (BH, top-50) | FDR (tüm 1001 aday) | Durum |
|:-:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | dexamethasone | vemurafenib | LOX IMVI | +0.138 | +0.017 | **+0.017** | 0.076 | -0.037 | 0.0090 | 0.0530 | 0.5652 | RED: FDR(top-50) ≥ 0.05; tüm adaylar FDR ≥ 0.05 |
| 2 | dexamethasone | everolimus | A549 | +0.254 | -0.001 | **-0.001** | 0.119 | -0.063 | 0.0092 | 0.0530 | 0.5652 | RED: karşılıklı skor ≤ 0; FDR(top-50) ≥ 0.05; tüm adaylar FDR ≥ 0.05 |
| 3 | fulvestrant | gemcitabine | HT29 | +0.089 | -0.029 | **-0.029** | 0.109 | 0.002 | 0.0696 | 0.1396 | 0.8994 | RED: karşılıklı skor ≤ 0; FDR(top-50) ≥ 0.05; tüm adaylar FDR ≥ 0.05 |
| 4 | gefitinib | gemcitabine | NCIH23 | +0.039 | -0.033 | **-0.033** | 0.087 | 0.016 | 0.0746 | 0.1396 | 0.9451 | RED: karşılıklı skor ≤ 0; FDR(top-50) ≥ 0.05; tüm adaylar FDR ≥ 0.05 |
| 5 | dexamethasone | gemcitabine | HOP-62 | -0.030 | -0.056 | **-0.056** | 0.146 | 0.021 | 0.0104 | 0.0530 | 0.5652 | RED: karşılıklı skor ≤ 0; FDR(top-50) ≥ 0.05; tüm adaylar FDR ≥ 0.05 |

*Skor birimi: log2FC. S(A→B) = −Σ aᵍ·bᵍ / Σ aᵍ, g∈U_A (A'nın en çok artırdığı 50 gen). Pozitif = B, A'nın kaçış genlerini baskılıyor. Karşılıklı = min(S(A→B), S(B→A)).*

> ‘FDR (BH, top-50)’ yalnızca skora göre önceden seçilmiş 50 adayı düzeltir; 1001 üçlü içinden en iyiyi seçmenin (winner's curse) maliyetini yansıtmaz. Bu yüzden ‘FDR (tüm adaylar)’ da verilmiştir.

## 4. Duyarlılık analizi (post-hoc; birincil analiz DEĞİL)

Neden: ham imzalarda her ilacın en çok ‘artırdığı’ genler büyük ölçüde tüm ilaçlarda ortak yükselen düşük-sayımlı genlerdir (ilaç ortalaması log2FC > 0; yani vehicle/normalizasyon bileşeni). Bu analizde her hücre hattında 44 ilacın gen-bazlı ortalaması çıkarıldı (ilaca-özgü yanıt), aynı 91 çift ve aynı test uygulandı.

- Merkezlenmiş imzada karşılıklı skor > 0 olan üçlü: **500 / 1001**; bunlardan tüm-aday FDR < 0.05 olan: **14**.

| Çift | FDR<0.05 hücre sayısı (merkezlenmiş) | Karşılıklı>0 hücre sayısı (/11) | En iyi hücre | Karşılıklı (en iyi) | FDR (en iyi) | Not |
|---|:-:|:-:|---|---:|---:|---|
| bendamustine + dexamethasone | 1 | 9 | LOX IMVI | +0.502 | 0.0353 |  |
| clofarabine + dexamethasone | 2 | 11 | HT29 | +0.592 | 0.0250 |  |
| clofarabine + gemcitabine | 1 | 11 | HS 578T | +0.589 | 0.0353 | iki ilaç da antimetabolit — Kural 2'nin ruhuna aykırı, elle elendi |
| dexamethasone + doxorubicin | 1 | 10 | HT29 | +0.511 | 0.0250 |  |
| dexamethasone + retinoic acid | 4 | 11 | HCT-15 | +0.704 | 0.0250 |  |
| dexamethasone + vinblastine | 1 | 5 | A498 | +0.348 | 0.0308 |  |
| fulvestrant + gemcitabine | 1 | 11 | NCI-H460 | +0.792 | 0.0308 |  |
| gemcitabine + megestrol | 1 | 11 | A549 | +0.591 | 0.0250 |  |
| gemcitabine + pemetrexed | 1 | 11 | HCT-15 | +0.712 | 0.0250 | iki ilaç da antimetabolit — Kural 2'nin ruhuna aykırı, elle elendi |
| gemcitabine + vandetanib | 1 | 11 | HS 578T | +0.547 | 0.0250 |  |

> Uyarı: 44 ilaçlık ortalama çıkarıldığında her hücrede imzalar sıfıra toplanır; bu yüzden ‘karşılıklı>0’ yapısal olarak ~%50 üçlüde beklenir ve çoğu deksametazon çifti 11/11 hücrede pozitif çıkar (deksametazonun glukokortikoid yanıtı ortalamadan keskin sapar). Bu tablo bağımsız bir doğrulama değil, hipotez listesidir. Post-hoc analizde 1001 test yapıldı ve analiz biçimi sonuçlara bakıldıktan sonra seçildi (forking paths).

### Post-hoc öncü hipotez (kabul DEĞİL): **dexamethasone + retinoic acid** — 4 hücre hattında FDR<0.05 (merkezlenmiş analiz)

En iyi hücre: HCT-15; S(A→B)=+0.723, S(B→A)=+0.704; p=0.0002; FDR=0.0250. Aşağıda MERKEZLENMİŞ imzadaki log2FC değerleri (ilaca-özgü artık) gösterilmiştir.

#### dexamethasone ↑ → retinoic acid ↓ (15 gen listelendi; U_A içinde retinoic acid log2FC<0 olan gen = 38 / 50)

| Gen | log2FC (dexamethasone) | log2FC (retinoic acid) | Katkı −a·b | Yolak / sınıf | dexamethasone global imzayla aynı mı? |
|---|---:|---:|---:|---|:-:|
| ALPP | +2.480 | -3.208 | 7.956 | Sözlükte yok | EVET (dolgu şüphesi) |
| IMPDH1P8 | +3.863 | -2.016 | 7.787 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | EVET (dolgu şüphesi) |
| ENSG00000235158 | +3.368 | -2.297 | 7.737 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ENSG00000283196 | +3.722 | -1.998 | 7.438 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | hayır |
| EEF1A1P35 | +2.919 | -2.455 | 7.166 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | EVET (dolgu şüphesi) |
| ENSG00000286790 | +3.204 | -2.189 | 7.014 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ENSG00000278107 | +3.284 | -2.059 | 6.760 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ENSG00000258090 | +2.810 | -2.310 | 6.492 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ENSG00000224067 | +2.565 | -2.500 | 6.413 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ALG1L13P | +2.570 | -2.414 | 6.202 | Sözlükte yok | hayır |
| RNU6-1154P | +3.950 | -1.507 | 5.953 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | EVET (dolgu şüphesi) |
| ENSG00000287065 | +2.589 | -2.100 | 5.438 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ENSG00000286280 | +2.596 | -1.937 | 5.030 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ENSG00000289615 | +2.749 | -1.735 | 4.770 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ENSG00000228826 | +2.803 | -1.607 | 4.505 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |

#### retinoic acid ↑ → dexamethasone ↓ (15 gen listelendi; U_A içinde dexamethasone log2FC<0 olan gen = 47 / 50)

| Gen | log2FC (retinoic acid) | log2FC (dexamethasone) | Katkı −a·b | Yolak / sınıf | retinoic acid global imzayla aynı mı? |
|---|---:|---:|---:|---|:-:|
| ENSG00000235215 | +3.115 | -3.493 | 10.883 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | hayır |
| RN7SKP255 | +3.901 | -2.454 | 9.574 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | hayır |
| ENSG00000234034 | +2.564 | -2.171 | 5.565 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| HOATZ | +2.694 | -1.822 | 4.910 | Sözlükte yok | EVET (dolgu şüphesi) |
| SLC13A2 | +2.631 | -1.570 | 4.131 | Sözlükte yok | EVET (dolgu şüphesi) |
| MTCO1P31 | +2.723 | -1.456 | 3.964 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | hayır |
| SOST | +2.440 | -1.614 | 3.937 | Sözlükte yok | hayır |
| ENSG00000286160 | +2.879 | -1.239 | 3.567 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | hayır |
| ENSG00000279057 | +2.617 | -1.285 | 3.364 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | hayır |
| CD300LD | +2.800 | -1.200 | 3.359 | Sözlükte yok | EVET (dolgu şüphesi) |
| ENSG00000233542 | +3.149 | -0.959 | 3.021 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| PAFAH1B1P1 | +2.389 | -1.157 | 2.764 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | EVET (dolgu şüphesi) |
| SSBL3P | +3.435 | -0.714 | 2.454 | Sözlükte yok | EVET (dolgu şüphesi) |
| ENSG00000236710 | +3.128 | -0.707 | 2.211 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | hayır |
| ENSG00000237971 | +2.356 | -0.935 | 2.204 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | hayır |

## 5. Derin inceleme: en yüksek skorlu REDDEDİLMİŞ aday — dexamethasone + vemurafenib (LOX IMVI)

> Bu bir şampiyon/keşif değildir; kriterleri geçen aday olmadığı için, skorlama mantığının ve olası artifaktların şeffaf biçimde gösterilmesi amacıyla incelenmiştir.

- DrugComb takma adları: A = ['DEXAMETHASONE'], B = ['VEMURAFENIB']
- SMILES A: `CC1CC2C3CCC4=CC(=O)C=CC4(C3(C(CC2(C1(C(=O)CO)O)C)O)F)C`
- SMILES B: `CCCS(=O)(=O)NC1=C(C(=C(C=C1)F)C(=O)C2=CNC3=C2C=C(C=N3)C4=CC=C(C=C4)Cl)F`
- Tanimoto = 0.076, global kosinüs = -0.037, bağlam kosinüsü = -0.036
- Permütasyon p: A→B = 0.1244, B→A = 0.0292, karşılıklı = 0.0090; FDR(top-50) = 0.0530; FDR(tüm adaylar) = 0.5652
- Partner özgüllüğü (aynı hücrede diğer 42 ilaç içinde, U_A'yı daha iyi baskılayanların oranı): A→B = 0.02, B→A = 0.02 (0 = B en iyi partner)

#### dexamethasone ↑ → vemurafenib ↓ (15 gen listelendi; U_A içinde vemurafenib log2FC<0 olan gen = 28 / 50)

| Gen | log2FC (dexamethasone) | log2FC (vemurafenib) | Katkı −a·b | Yolak / sınıf | dexamethasone global imzayla aynı mı? |
|---|---:|---:|---:|---|:-:|
| NSA2P3 | +4.391 | -2.562 | 11.248 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | hayır |
| ENSG00000288967 | +3.565 | -2.605 | 9.287 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| FAM240B | +3.982 | -2.148 | 8.553 | Sözlükte yok | hayır |
| ENSG00000278107 | +3.483 | -2.337 | 8.139 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| SLC6A10P-1 | +3.388 | -2.278 | 7.717 | Sözlükte yok | hayır |
| ENSG00000273925 | +2.982 | -2.147 | 6.402 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | hayır |
| ENSG00000228957 | +2.982 | -2.017 | 6.014 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | hayır |
| ALPP | +3.054 | -1.963 | 5.995 | Sözlükte yok | EVET (dolgu şüphesi) |
| CTSLP1 | +3.495 | -1.561 | 5.456 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | EVET (dolgu şüphesi) |
| CLC | +3.567 | -1.043 | 3.722 | Sözlükte yok | hayır |
| ENSG00000290335 | +3.564 | -1.043 | 3.718 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ENSG00000289615 | +3.496 | -1.046 | 3.658 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ENSG00000244619 | +3.481 | -1.049 | 3.651 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ENSG00000286790 | +3.496 | -1.001 | 3.499 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ENSG00000237729 | +3.567 | -0.945 | 3.372 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | hayır |

#### vemurafenib ↑ → dexamethasone ↓ (15 gen listelendi; U_A içinde dexamethasone log2FC<0 olan gen = 15 / 50)

| Gen | log2FC (vemurafenib) | log2FC (dexamethasone) | Katkı −a·b | Yolak / sınıf | vemurafenib global imzayla aynı mı? |
|---|---:|---:|---:|---|:-:|
| ENSG00000276454 | +2.568 | -2.360 | 6.060 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| RN7SL619P | +2.868 | -2.035 | 5.837 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | hayır |
| SLC9A7P1 | +2.867 | -1.737 | 4.979 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | hayır |
| ENSG00000244510 | +4.010 | -1.191 | 4.775 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| FTOP1 | +2.362 | -1.733 | 4.093 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | hayır |
| KRT8P14 | +2.646 | -1.542 | 4.081 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | EVET (dolgu şüphesi) |
| ALDOAP1 | +2.739 | -1.014 | 2.776 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | hayır |
| ENSG00000286843 | +2.511 | -1.028 | 2.581 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | hayır |
| ENSG00000279440 | +2.598 | -0.987 | 2.564 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| ENSG00000279851 | +2.868 | -0.852 | 2.444 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | hayır |
| KRT18P16 | +2.738 | -0.817 | 2.238 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | hayır |
| ENSG00000249142 | +4.546 | -0.373 | 1.697 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |
| XIRP1 | +3.432 | -0.323 | 1.108 | Kodlamayan RNA / psödogen (yolak anlamı zayıf) | EVET (dolgu şüphesi) |
| ENSG00000274403 | +2.868 | -0.373 | 1.071 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | hayır |
| ENSG00000213279 | +2.670 | -0.081 | 0.216 | Yorumlanamaz (Ensembl ID, anotasyonsuz) | EVET (dolgu şüphesi) |

### Aynı çiftin 11 hücre hattındaki davranışı (bağımsız tekrar kontrolü)

| Hücre | S(A→B) | S(B→A) | Karşılıklı | p (paylaşılan perm) | FDR (tüm adaylar) |
|---|---:|---:|---:|---:|---:|
| LOX IMVI | +0.138 | +0.017 | +0.017 | 0.0082 | 0.5652 |
| COLO 205 | -0.076 | -0.203 | -0.203 | 0.2396 | 1.0000 |
| A549 | -0.093 | -0.273 | -0.273 | 0.3383 | 1.0000 |
| NCIH23 | -0.285 | -0.262 | -0.285 | 0.1322 | 1.0000 |
| HOP-62 | +0.441 | -0.306 | -0.306 | 0.3453 | 1.0000 |
| A498 | -0.295 | -0.313 | -0.313 | 0.0932 | 1.0000 |
| HCT-15 | -0.350 | -0.290 | -0.350 | 0.4495 | 1.0000 |
| SK-MEL-2 | -0.344 | -0.413 | -0.413 | 0.7307 | 1.0000 |
| HT29 | -0.332 | -0.565 | -0.565 | 0.8120 | 1.0000 |
| NCI-H460 | -0.214 | -0.585 | -0.585 | 0.7311 | 1.0000 |
| HS 578T | +0.054 | -0.648 | -0.648 | 0.7556 | 1.0000 |

Karşılıklı skoru pozitif hücre hattı: **1 / 11**.

### Toksisite / gürültü göstergeleri

- Global yanıt büyüklüğü (L2 norm): dexamethasone = 38.3 (44 ilaç içinde 40. sırada), vemurafenib = 43.0 (21. sırada); medyan = 42.7.
- Ortalama log2FC kayması (1000 gen): dexamethasone = +0.317, vemurafenib = +0.014; tüm ilaçların medyanı = +0.395. Ham skorların ortalaması S(A→B) = -0.656 (güçlü negatif): tipik bir ilaç çifti için B, A'nın kaçış genlerini baskılamak yerine onlarla birlikte yükseliyor.
- 1000 genin %48'i anotasyonsuz Ensembl ID; bağlam imzası girdilerinin ortalama %60'i global imzayla birebir aynı (hücre-özgü ölçüm olmayan dolgu/sıfır olabilir).

### Yolak yorumu

Listelenen 30 gen girdisinden **26** tanesi anotasyonsuz Ensembl ID / psödogen / kodlamayan RNA'dır; bunlar RTK/MAPK, hücre döngüsü, apoptoz veya stres yanıtı gibi bir kanser/direnç yolağına atanamaz. Bilinen yolakları temsil eden genler tabloda yolak etiketiyle gösterilmiştir. Dolayısıyla ‘kaçış yolağı’ biyolojik yorumu bu veride zayıf kalmaktadır.

### Şüpheci Kontrol

1. **Ortak-yükselme artifaktı (en güçlü itiraz):** 44 ilacın hepsinde ortalama log2FC pozitif ve U_A genlerinin büyük
   kısmı her ilaçta yükselen düşük-sayımlı genlerdir. Sonuç: 1001 üçlünün yalnızca 1'inde karşılıklı skor pozitif;
   ortalama S(A→B) = -0.66. ‘Kaçış’ olarak okunan şey ilaca-özgü bir direnç programı değil, pseudobulk
   normalizasyon/vehicle bileşeni olabilir.
2. **Dolgu değerleri:** bağlam imzası girdilerinin ortalama %60'i global imzayla birebir aynı; U_A genlerinin bir kısmı bu
   nedenle LOX IMVI hücresinde hiç ölçülmemiş olabilir. Ayrıca 1000 genin %48'i anotasyonsuz Ensembl ID'dir.
3. **Zayıf istatistiksel dayanak:** Gen-etiketi permütasyonu genler arası korelasyonu (ko-regüle gen blokları, psödogen aileleri)
   korumaz; gerçek serbestlik derecesi 50 değil, çok daha azdır → p-değerleri iyimser. Top-50 BH-FDR seçim yanlılığını
   düzeltmez; tüm adaylar üzerinden FDR hiçbir adayda 0.05'in altında değildir.
4. **Toksisite karışıklığı:** Bir ilacın genel olarak büyük/negatif yanıtı (ölen hücrelerde genel transkripsiyon kapanması),
   herhangi bir ‘yukarı’ gen kümesini kapatıyormuş gibi görünür. Skor, ilacın genel genlik/ölüm durumundan bağımsızlaştırılmamıştır.
5. **Sinerji ≠ kaçış kapatma:** Tahoe-100M tek-ilaç, tek-doz, tek-zaman noktası ölçümüdür; kombinasyonda yukarı/aşağı yanıtın
   aynı hücrede aynı anda gerçekleşeceği, genlerin nedensel olarak direnç sağladığı ve bunun hücre ölümüne dönüştüğü bu veriden
   çıkarılamaz. Fonksiyonel (CRISPR/ilaç-direnci) kanıt yok.
6. **Güç/çoklu test:** 91 çift × 11 hücre = 1001 test; küçük skorlar (|S|<0.2 log2FC) tek tek gürültü düzeyindedir.

### En ucuz tek doğrulama deneyi

**Tek deney (≈ 2–3 gün, tek 96-kuyu plaka + RT-qPCR):** LOX IMVI hücrelerinde 4 kol — DMSO, dexamethasone (IC20 dozu), vemurafenib (IC20 dozu),
dexamethasone+vemurafenib (her ikisi IC20) — 24 saat (belirgin ölüm öncesi), her kol n=3 biyolojik tekrar. Aynı plakada paralel CellTiter-Glo
(canlılık) okuması al. RT-qPCR ile 6–8 *anotasyonlu* U_A geni (tablodaki bilinen-kodlayıcı genler) + 2 housekeeping gen ölç.
**Hipotez desteklenir** eğer dexamethasone tek başına bu genleri ≥2× yükseltir, dexamethasone+vemurafenib kolunda bu yükselme ≥%50 geri alınır ve
canlılık, IC20+IC20 için Bliss beklentisinin altına düşer. **Çürütülür** eğer genler dexamethasone ile yükselmiyorsa (imza dolgu/artifakt
idi) veya dexamethasone+vemurafenib kolundaki düşüş yalnızca toplam RNA/ATP (canlılık) düşüşüyle orantılıysa (toksisite artifaktı). Maliyet: yaklaşık
bir plaka reaktifi + qPCR primerleri; yeni hat/knockout gerektirmez.
