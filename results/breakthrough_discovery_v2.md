# Direnç Kaçışını Kilitleme — v2 (Temiz Protein-Kodlayan Gen + Sıkı Bağlam)

> Yeni model eğitilmedi. Deterministik analiz; seed=20261204, 5000 permütasyon. Gen anotasyonu: HGNC `hgnc_complete_set.txt` (Approved, *gene with protein product*).

## 1. Gen filtresi — kaç gen kaldı?

| Adım | Gen sayısı |
|---|---:|
| başlangıç (Tahoe 1000 yüksek-varyans gen) | 1000 |
| ENSG/LOC/LINC/RP11- kayıtları çıkarıldı | 446 |
| HGNC onaylı 'protein ürünü olan gen' olanlar | 162 |
| ribozomal (RPL/RPS) ve MT- çıkarıldı → TEMİZ gen | 162 |

**Analize giren temiz gen sayısı: 162 / 1000.**

En sık HGNC grupları (temiz genler içinde): (grup yok): 23; CD molecules: 6; Zinc fingers C2H2-type: 4; V-set domain containing: 3; NKL subclass homeoboxes and pseudogenes: 3; Olfactory receptors, family 6: 3; Olfactory receptors, family 51: 3; PRD class homeoboxes and pseudogenes: 3.

**Kanonik direnç/kaçış genlerinin kapsamı** (literatürden küratörlü liste):

| Yolak | Listedeki gen | 1000 gen içinde | Temiz 162 içinde | Temiz içindekiler |
|---|---:|---:|---:|---|
| RTK/Bypass | 11 | 0 | 0 | — |
| MAPK geri-besleme | 10 | 0 | 0 | — |
| PI3K/AKT/mTOR | 7 | 0 | 0 | — |
| Apoptoz/hayatta kalma | 9 | 0 | 0 | — |
| Hücre döngüsü | 9 | 0 | 0 | — |
| Stres/redoks/proteostaz | 9 | 0 | 0 | — |
| DNA onarımı/efluks | 6 | 0 | 0 | — |
| **Toplam** | **61** | **0** | **0** | |

## 2. Sıkı bağlam filtresi

- (ilaç, hücre) düzeyinde: 44 × 11 = 484 çiftin **484**'i gerçek bir Tahoe pseudobulk satırına sahip (oran 100%); yani çift düzeyinde hiçbir satır tamamen ‘genel ortalamaya’ düşmüyor. Fallback **gen girdisi düzeyinde** gerçekleşiyor (`fillna(global)` + `fillna(0)`), bu yüzden filtre orada uygulandı.
- Ölçülmüş sayılma kuralı: bağlam değeri ilacın global imza değerinden farklı olmalı (np.isclose dışı). Temiz 162 genin ortalama ölçülmüş oranı: **%42**.
- Üçlü kabul kuralı: A ve B'de ortak ölçülmüş temiz gen ≥ **60**; U_A en az 20 artan gen içermeli (en çok 50). Eşikler sonuçlara bakmadan sabitlendi.

| Hücre | Ölçülmüş temiz gen / ilaç (ort.) | min | maks | Uygun üçlü (91 çiftten) |
|---|---:|---:|---:|---:|
| A498 | 92.0 | 67 | 127 | 52 |
| A549 | 31.1 | 7 | 89 | 0 |
| COLO 205 | 22.9 | 4 | 53 | 0 |
| HCT-15 | 48.0 | 26 | 83 | 0 |
| HOP-62 | 93.7 | 64 | 137 | 60 |
| HS 578T | 72.8 | 45 | 113 | 2 |
| HT29 | 53.7 | 26 | 96 | 0 |
| LOX IMVI | 78.7 | 55 | 111 | 14 |
| NCIH23 | 75.8 | 46 | 108 | 19 |
| NCI-H460 | 105.1 | 72 | 137 | 76 |
| SK-MEL-2 | 76.8 | 58 | 104 | 7 |

Toplam uygun üçlü: **230 / 968**. A549, COLO 205 ve HCT-15 hücre hatlarında neredeyse hiç ortak ölçülmüş gen yok → bu hatlar analiz dışı kalıyor.

## 3. Çift filtresi (Kural 1–2)

| Aşama | Çift |
|---|---:|
| toplam çift | 946 |
| DrugComb'da geçmişi var | 839 |
| Tanimoto ≥ 0.30 | 3 |
| kosinüs (temiz gen, global) > 0.25 | 16 |
| geçen çift | 88 |

## 4. Sonuçlar (5.000 permütasyon, gen etiketleri yalnızca ortak ölçülmüş temiz genler içinde karıştırıldı)

Not: ‘merkezlenmiş (naif)’ analizde gen ortalamasına A ve B'nin kendi değerleri de katılır; A'nın yükselttiği genlerde ortalama yükselir → B'nin merkezlenmiş değeri yapay olarak düşer → yanlı pozitif skor. Bu yüzden kabul kararı yalnızca ‘ham’ ve ‘merkezlenmiş (A,B hariç)’ analizlerinden verilir; naif sürüm yalnızca yanlılığı göstermek için raporlanır.

| Analiz | Test edilen üçlü | Karşılıklı > 0 | En küçük p | FDR(top-50)<0.05 & karşılıklı>0 (Kademe A) | + tüm-aday FDR<0.05 (Kademe B, sağlam) |
|---|---:|---:|---:|---:|---:|
| ham | 228 | 1 | 0.0032 | 0 | 0 |
| merkezlenmiş (naif) | 186 | 87 | 0.0002 | 22 | 6 |
| merkezlenmiş (A,B hariç) | 189 | 67 | 0.0014 | 3 | 0 |

> Not: 5000 permütasyonda ulaşılabilecek en küçük p = 0.00020. Tüm-aday BH-FDR'si için, m test arasında r adet üçlü bu tabana inerse en iyi q = m·p_min/r olur; küçük m ve düşük güç burada belirleyicidir.

### Kabul edilen en iyi 5 aday (tekil çift × analiz; en iyi hücre)

| # | İlaç A | İlaç B | Hücre | n ortak gen | S(A→B) | S(B→A) | Karşılıklı | null SD | p | FDR top-50 | FDR tüm | Kademe |
|:-:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| 1 | crizotinib | gemcitabine | NCIH23 | 64 | +0.691 | +0.663 | +0.663 | 0.228 | 0.0014 | 0.0433 | 0.1638 | A |
| 2 | gemcitabine | rapamycin | HOP-62 | 80 | +0.483 | +0.605 | +0.483 | 0.180 | 0.0020 | 0.0433 | 0.1638 | A |
| 3 | cytarabine | dexamethasone | NCI-H460 | 86 | +0.406 | +0.765 | +0.406 | 0.192 | 0.0026 | 0.0433 | 0.1638 | A |

### Skora göre ilk 5 üçlü — ham analiz

| # | İlaç A | İlaç B | Hücre | n ortak gen | S(A→B) | S(B→A) | Karşılıklı | null SD | p | FDR top-50 | FDR tüm | Kademe |
|:-:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| 1 | gefitinib | gemcitabine | A498 | 69 | +0.062 | +0.143 | +0.062 | 0.214 | 0.1202 | 0.3219 | 1.0000 | RED |
| 2 | dexamethasone | oxaliplatin | HOP-62 | 69 | +0.370 | -0.016 | -0.016 | 0.203 | 0.0048 | 0.1066 | 0.4863 | RED |
| 3 | gemcitabine | retinoic acid | NCI-H460 | 83 | -0.110 | -0.102 | -0.110 | 0.164 | 0.0610 | 0.2346 | 1.0000 | RED |
| 4 | dexamethasone | everolimus | HOP-62 | 75 | +0.364 | -0.110 | -0.110 | 0.254 | 0.1288 | 0.3219 | 1.0000 | RED |
| 5 | fulvestrant | gemcitabine | NCI-H460 | 85 | +0.021 | -0.143 | -0.143 | 0.173 | 0.0354 | 0.1970 | 0.8981 | RED |

### Skora göre ilk 5 üçlü — merkezlenmiş (naif) analiz [KABUL DIŞI: yanlı]

| # | İlaç A | İlaç B | Hücre | n ortak gen | S(A→B) | S(B→A) | Karşılıklı | null SD | p | FDR top-50 | FDR tüm | Kademe |
|:-:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| 1 | gefitinib | gemcitabine | NCI-H460 | 89 | +0.768 | +1.060 | +0.768 | 0.208 | 0.0106 | 0.0353 | 0.1095 | A |
| 2 | crizotinib | gemcitabine | NCIH23 | 64 | +0.787 | +0.750 | +0.750 | 0.225 | 0.0006 | 0.0120 | 0.0446 | B |
| 3 | gemcitabine | retinoic acid | NCI-H460 | 83 | +0.703 | +0.813 | +0.703 | 0.212 | 0.0084 | 0.0323 | 0.0976 | A |
| 4 | altretamine | gemcitabine | NCI-H460 | 62 | +1.044 | +0.699 | +0.699 | 0.270 | 0.0234 | 0.0509 | 0.1554 | RED |
| 5 | gefitinib | gemcitabine | HOP-62 | 79 | +0.771 | +0.661 | +0.661 | 0.229 | 0.0214 | 0.0495 | 0.1554 | A |

### Skora göre ilk 5 üçlü — merkezlenmiş (A,B hariç) analiz

| # | İlaç A | İlaç B | Hücre | n ortak gen | S(A→B) | S(B→A) | Karşılıklı | null SD | p | FDR top-50 | FDR tüm | Kademe |
|:-:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| 1 | gefitinib | gemcitabine | NCI-H460 | 89 | +0.709 | +1.015 | +0.709 | 0.211 | 0.0298 | 0.1064 | 0.3519 | RED |
| 2 | crizotinib | gemcitabine | NCIH23 | 64 | +0.691 | +0.663 | +0.663 | 0.228 | 0.0014 | 0.0433 | 0.1638 | A |
| 3 | altretamine | gemcitabine | NCI-H460 | 62 | +0.977 | +0.623 | +0.623 | 0.276 | 0.0610 | 0.1605 | 0.5012 | RED |
| 4 | abiraterone | gemcitabine | A498 | 70 | +1.155 | +0.603 | +0.603 | 0.287 | 0.0982 | 0.1818 | 0.5623 | RED |
| 5 | dexamethasone | vemurafenib | HOP-62 | 70 | +1.298 | +0.588 | +0.588 | 0.247 | 0.0224 | 0.0961 | 0.3149 | RED |

> Kademe A yalnızca önceden seçilmiş 50 adayı düzeltir (winner's curse); Kademe B tüm aday havuzunu düzeltir. Kademe A'da kalan adaylar hipotezdir, kanıt değildir.

## 5. #1 aday: **crizotinib + gemcitabine** (NCIH23; merkezlenmiş (A,B hariç) analiz; Kademe A)

p = 0.0014; FDR(top-50) = 0.0433; FDR(tüm) = 0.1638; Tanimoto = 0.111; kosinüs(temiz) = -0.042; ortak ölçülmüş gen = 64.

#### crizotinib ↑ → gemcitabine ↓ (15 gen listelendi; ortak ölçülmüş 64 gen; U_A = 27 gen, bunlardan gemcitabine < 0 olan = 17)

| Gen | Ad / HGNC grubu | log2FC crizotinib (merkezlenmiş (A,B hariç)) | log2FC gemcitabine (merkezlenmiş (A,B hariç)) | ham crizotinib | ham gemcitabine | Katkı −a·b |
|---|---|---:|---:|---:|---:|---:|
| ALPP | alkaline phosphatase, placental / Alkaline phosphatases | +1.733 | -2.507 | +2.865 | -1.374 | 4.343 |
| OR10R2 | olfactory receptor family 10 subfamily R member 2 / Olfactory receptors, family 10 | +1.434 | -2.050 | +2.474 | -1.011 | 2.940 |
| UCP1 | uncoupling protein 1 / Solute carrier family 25 | +2.862 | -0.966 | +3.448 | -0.380 | 2.765 |
| RD3 | RD3 regulator of GUCY2D / — | +1.173 | -2.310 | +1.577 | -1.906 | 2.709 |
| PTH2 | parathyroid hormone 2 / Receptor ligands | +0.850 | -2.494 | +1.469 | -1.874 | 2.118 |
| SOST | sclerostin / DAN family | +1.508 | -1.098 | +2.473 | -0.133 | 1.656 |
| MAGEB3 | MAGE family member B3 / MAGE family | +1.455 | -0.936 | +1.902 | -0.488 | 1.361 |
| CHRNA2 | cholinergic receptor nicotinic alpha 2 subunit / Cholinergic receptors nicotinic subunits | +1.173 | -1.130 | +1.231 | -1.072 | 1.326 |
| APELA | apelin receptor early endogenous ligand / Receptor ligands | +0.819 | -1.378 | +1.125 | -1.072 | 1.128 |
| SLC36A3 | solute carrier family 36 member 3 / Solute carrier family 36 | +0.248 | -2.043 | +1.541 | -0.750 | 0.506 |
| ATP6V1G3 | ATPase H+ transporting V1 subunit G3 / V-type ATPase subunits | +0.267 | -1.847 | +0.626 | -1.488 | 0.493 |
| URAD | ureidoimidazoline (2-oxo-4-hydroxy-4-carboxy-5-) decarboxylase / Decarboxylases | +0.711 | -0.686 | +1.263 | -0.133 | 0.488 |
| TMEM247 | transmembrane protein 247 / — | +0.278 | -1.556 | +2.308 | +0.474 | 0.432 |
| HOATZ | HOATZ cilia and flagella associated protein / — | +0.388 | -0.880 | +0.999 | -0.269 | 0.341 |
| ESX1 | ESX homeobox 1 / PRD class homeoboxes and pseudogenes | +1.371 | -0.231 | +2.943 | +1.341 | 0.317 |

#### gemcitabine ↑ → crizotinib ↓ (15 gen listelendi; ortak ölçülmüş 64 gen; U_A = 31 gen, bunlardan crizotinib < 0 olan = 21)

| Gen | Ad / HGNC grubu | log2FC gemcitabine (merkezlenmiş (A,B hariç)) | log2FC crizotinib (merkezlenmiş (A,B hariç)) | ham gemcitabine | ham crizotinib | Katkı −a·b |
|---|---|---:|---:|---:|---:|---:|
| VGLL2 | vestigial like family member 2 / Vestigial like family | +2.838 | -2.462 | +3.103 | -2.197 | 6.989 |
| RAX | retina and anterior neural fold homeobox / PRD class homeoboxes and pseudogenes | +3.322 | -1.744 | +3.813 | -1.253 | 5.792 |
| OR51E1 | olfactory receptor family 51 subfamily E member 1 / Olfactory receptors, family 51 | +2.710 | -1.550 | +3.811 | -0.449 | 4.201 |
| MAGEA8 | MAGE family member A8 / MAGE family | +3.034 | -0.734 | +3.813 | +0.045 | 2.225 |
| SCRT1 | scratch family transcriptional repressor 1 / Zinc fingers C2H2-type | +1.395 | -1.535 | +2.331 | -0.599 | 2.142 |
| ASCL3 | achaete-scute family bHLH transcription factor 3 / Basic helix-loop-helix proteins | +0.781 | -1.917 | +2.331 | -0.366 | 1.496 |
| ATP4B | ATPase H+/K+ transporting subunit beta / ATPase H+/K+ transporting | +1.668 | -0.891 | +2.331 | -0.228 | 1.486 |
| OR13G1 | olfactory receptor family 13 subfamily G member 1 / Olfactory receptors, family 13 | +1.316 | -0.970 | +2.331 | +0.045 | 1.277 |
| UBL4B | ubiquitin like 4B / — | +1.987 | -0.592 | +2.638 | +0.059 | 1.176 |
| NACAD | NAC alpha domain containing / — | +0.449 | -1.253 | +0.573 | -1.129 | 0.562 |
| LBHD2 | LBH domain containing 2 / — | +0.324 | -1.306 | +0.913 | -0.717 | 0.424 |
| FAM237A | family with sequence similarity 237 member A / — | +0.223 | -1.749 | +1.661 | -0.311 | 0.390 |
| KLF1 | KLF transcription factor 1 / Zinc fingers C2H2-type | +0.093 | -2.178 | +0.913 | -1.358 | 0.203 |
| DLX5 | distal-less homeobox 5 / Distal-less homeobox family | +0.226 | -0.785 | +0.318 | -0.693 | 0.178 |
| SLC13A2 | solute carrier family 13 member 2 / Solute carrier family 13 | +0.246 | -0.365 | +0.913 | +0.302 | 0.090 |

### Yolak yorumu

Listelenen 30 girdinin (30 benzersiz gen) **0**'i kanonik direnç/kaçış listesinde (RTK/MAPK, PI3K/mTOR, apoptoz, hücre döngüsü, stres yanıtı). HGNC grupları: (grup yok): 7; Receptor ligands: 2; MAGE family: 2; PRD class homeoboxes and pseudogenes: 2; Zinc fingers C2H2-type: 2; Alkaline phosphatases: 1; Olfactory receptors, family 10: 1; Solute carrier family 25: 1; DAN family: 1; Cholinergic receptors nicotinic subunits: 1. Genler ağırlıkla koku reseptörü, homeobox/doku-özgü transkripsiyon faktörü, hormon/ligand ve taşıyıcı ailelerinden; bunlar kanser hücre hatlarında normalde ifade edilmez. **Bu nedenle bulgu hiçbir bilinen kanser/direnç yolağına bağlanamaz; yolak düzeyinde mekanistik yorum yapılamaz.**

Aynı çiftin uygun diğer hücre hatlarındaki davranışı:

| Hücre | n gen | S(A→B) | S(B→A) | Karşılıklı | p |
|---|---:|---:|---:|---:|---:|
| NCIH23 | 64 | +0.691 | +0.663 | +0.663 | 0.0014 |
| A498 | 79 | +0.704 | +0.494 | +0.494 | 0.3707 |
| NCI-H460 | 90 | +0.619 | +0.361 | +0.361 | 0.1278 |
| LOX IMVI | 64 | +0.803 | +0.155 | +0.155 | 0.1796 |
| SK-MEL-2 | 61 | +0.266 | -0.096 | -0.096 | 0.5203 |
| HOP-62 | 87 | -0.097 | -0.253 | -0.253 | 0.9164 |

### Şüpheci Kontrol

0. Kademe A, 50 aday arasından seçilmiş en iyi 3'ü düzeltir; tüm-aday FDR = 0.164 (> 0.05). En yüksek skorlu 20 üçlünün %75'inde gemcitabine yer alıyor: tek bir ilacın uç imzası skoru sürüklüyor olabilir, çifte özgü bir etkileşim olmayabilir.
1. Temiz gen sayısı yalnızca 162; çoğu dokuya-özgü, kanser hatlarında düşük sayımlı genlerdir (koku reseptörü, hormon, homeobox) — ‘kaçış’ biyolojik değil, düşük-sayım gürültüsü olabilir. Merkezleme sonrası bile skorlar ortak ölçülmüş yalnızca ~60–90 gen üzerinde.
2. Gen-etiketi permütasyonu genler arası korelasyonu korumaz → p iyimser. Kademe A seçim yanlılığını düzeltmez.
3. crizotinib/gemcitabine için genel toksisite ya da global transkripsiyon baskılanması U_A genlerini kapatmış gibi görünebilir.
4. Tahoe tek doz/tek zaman noktası; kombinasyonda aynı genlerin aynı hücrede birlikte davranacağı varsayımı doğrulanmamıştır.

### En ucuz tek deney

NCIH23 hücrelerinde 4 kol (DMSO, crizotinib, gemcitabine, crizotinib+gemcitabine; IC20 dozları, 24 saat, n=3): RT-qPCR ile tabloda listelenen 6–8 protein-kodlayan U_A geni + 2 housekeeping gen, aynı plakada CellTiter-Glo. Destek: crizotinib genleri ≥2× yükseltir ve kombinasyon yükselişi ≥%50 geri alır, canlılık Bliss beklentisinin altındadır. Çürütme: genler crizotinib ile yükselmez ya da düşüş yalnızca canlılık kaybıyla orantılıdır.

## 6. Neden bu bulgu yine de ‘kanıtlanmış keşif’ sayılmaz: 44 ilacın yetersizliği

Yukarıdaki adaylar yalnızca Kademe A (top-50 FDR) kriterini geçti; tüm-aday FDR'si (Kademe B) hiçbirinde < 0.05 değil; en iyisi (0.164). Bu veriyle ‘kanıtlanmış yeni kaçış-kilitleme kombinasyonu’ iddiası YAPILMIYOR. Yetersizliğin nedenleri (veriden ölçülmüştür):

1. **Gen uzayı yanlış türden.** Tahoe'nun 1000 ‘yüksek-varyanslı’ geninin yalnızca 162'si temiz protein-kodlayan; bunlar da ağırlıkla dokuya-özgü, kanser hücre hatlarında düşük-sayımlı genlerdir (koku/tat reseptörleri, defensinler, pankreas/kas/spermatojenez genleri). Kanonik direnç/kaçış gen listesinin (61 gen) 1000 gen içinde **0**, temiz kümede **0** üyesi var. ‘Kaçış yolağı’ biyolojisi bu matriste temsil edilmiyor; yalnızca varyans-seçimli gürültü/dokuya-özgü genler üzerinde ‘kaçış’ ölçülebiliyor.
2. **Ölçüm kapsamı çöküyor.** Temiz genlerin ortalama yalnızca %42'i hücre-özgü ölçülmüş; A549, COLO 205 ve HCT-15'te ilaç başına ≈34 gen. 968 üçlüden yalnızca **230**'i ≥60 ortak ölçülmüş gene sahip; yani en iyi sinyalin geldiği hücrelerin önemli bölümü dışarıda.
3. **Aday havuzu çok küçük.** 44 ilaçtan 946 çift çıkar; 839'u DrugComb'da zaten test edilmiş. Kalan 107 yeni çiftten 88'si kimya/kosinüs filtresini geçti. 5.000 permütasyonun p-tabanı 0.0002 olduğundan, havuz büyüdükçe tüm-aday FDR'si için çok sayıda tabana-inen üçlü gerekir; küçük havuzda yüksek güç yok.
4. **Sinyal-gürültü.** Temiz gen kümesinde permütasyon null SD (karşılıklı skor) medyanı: ham = 0.203; merkezlenmiş (naif) = 0.237; merkezlenmiş (A,B hariç) = 0.244 log2FC. Gözlenen karşılıklı skorların çoğu bu gürültü bandının içinde.
5. **İlaç portföyü tek mekanizma sınıfına yığılmış.** 44 ilacın büyük kısmı antimetabolit / DNA-hasarı / mikrotübül ajanıdır; 'bir ilacın telafi için yukarı çektiği direnç programını ikinci ilacın kapatması' için gereken hedefli-ajan (RTK/MAPK/PI3K inhibitörü) çiftleri az ve çoğunun transkripsiyonel kaçış imzası bu 1000 gen içinde yok. Ayrıca tek doz / tek zaman noktası, ‘kombinasyonda’ ne olacağını değil yalnızca tek-ilaç yanıtını verir.

**Gereken veri:** (i) gen seçimi varyans yerine protein-kodlayan + kanonik yolak genlerine göre yapılmış tam transkriptom (≥15k gen) pseudobulk; (ii) her (ilaç, hücre) için tam ölçüm; (iii) çok-doz/çok-zaman yanıtı; (iv) hedefli ajan içeren daha geniş ilaç seti.

## 7. Dinaciclib + Gefitinib — protein-kodlayan gen analizi

> Kaynak notu: Bu çift escape-blocking analizinden değil, `virtual_screening.py` (model_v3 sanal taraması, README Tablo §4 #10) çıktısından gelir: pred_CSS = 43.54, COLO 205. Burada aynı çifte escape-blocking mantığı uygulanmıştır.

- DrugComb'da hiçbir hücre hattında test edilmemiş: **evet** (v1 ile tutarlı). Tanimoto = 0.115; kosinüs: temiz gen = 0.117, 1000 gen = 0.038 → Kural 2 filtresini GEÇER.
- COLO 205: dinaciclib için ölçülmüş temiz gen = 8, gefitinib için = 16; **ortak ölçülmüş gen = 0** (eşik 60). COLO 205'te bu çift için hücre-özgü escape-blocking hesaplanamaz.

Tanımlayıcı analiz (eşikler gevşetilmiş: ortak gen ≥ 15, U_A ≥ 5 gen; **kabul kriteri değildir**):

| Hücre | Analiz | n ortak gen | k(U_A) A→B / B→A | S(A→B) | S(B→A) | Karşılıklı | p (perm) |
|---|---|---:|---|---:|---:|---:|---:|
| A498 | ham | 52 | 50 / 23 | -0.248 | -2.192 | -2.192 | 0.6881 |
| A498 | merkezlenmiş (naif) | 52 | 44 / 15 | +0.758 | -0.933 | -0.933 | 0.1948 |
| A498 | merkezlenmiş (A,B hariç) | 51 | 43 / 17 | +0.672 | -1.111 | -1.111 | 0.3365 |
| HOP-62 | ham | 54 | 49 / 25 | -0.150 | -1.876 | -1.876 | 0.5113 |
| HOP-62 | merkezlenmiş (naif) | 54 | 46 / 18 | +0.619 | -0.874 | -0.874 | 0.1068 |
| HOP-62 | merkezlenmiş (A,B hariç) | 54 | 46 / 19 | +0.508 | -1.118 | -1.118 | 0.2711 |
| HS 578T | ham | 40 | 38 / 20 | +0.092 | -2.949 | -2.949 | 0.7534 |
| HS 578T | merkezlenmiş (naif) | 40 | 38 / 15 | +0.789 | -2.048 | -2.048 | 0.3925 |
| HS 578T | merkezlenmiş (A,B hariç) | 40 | 38 / 16 | +0.631 | -2.390 | -2.390 | 0.6309 |
| HT29 | ham | 16 | 16 / 10 | -0.597 | -3.270 | -3.270 | 0.6311 |
| HT29 | merkezlenmiş (naif) | 16 | 16 / 7 | +0.113 | -1.948 | -1.948 | 0.1842 |
| HT29 | merkezlenmiş (A,B hariç) | 16 | 16 / 8 | -0.105 | -2.233 | -2.233 | 0.2509 |
| LOX IMVI | ham | 42 | 42 / 18 | -0.112 | -3.437 | -3.437 | 0.9522 |
| LOX IMVI | merkezlenmiş (naif) | 41 | 40 / 16 | +0.619 | -2.443 | -2.443 | 0.6461 |
| LOX IMVI | merkezlenmiş (A,B hariç) | 41 | 40 / 16 | +0.505 | -2.719 | -2.719 | 0.8172 |
| NCIH23 | ham | 32 | 32 / 15 | -0.181 | -4.388 | -4.388 | 0.8518 |
| NCIH23 | merkezlenmiş (naif) | 32 | 32 / 6 | +0.500 | -3.389 | -3.389 | 0.4261 |
| NCIH23 | merkezlenmiş (A,B hariç) | 32 | 32 / 7 | +0.390 | -3.528 | -3.528 | 0.4685 |
| NCI-H460 | ham | 65 | 50 / 33 | -0.541 | -3.682 | -3.682 | 0.9256 |
| NCI-H460 | merkezlenmiş (naif) | 65 | 50 / 22 | +0.289 | -2.761 | -2.761 | 0.5695 |
| NCI-H460 | merkezlenmiş (A,B hariç) | 65 | 50 / 24 | +0.175 | -2.928 | -2.928 | 0.7055 |
| SK-MEL-2 | ham | 42 | 42 / 18 | -0.045 | -3.622 | -3.622 | 0.6471 |
| SK-MEL-2 | merkezlenmiş (naif) | 42 | 41 / 15 | +0.435 | -2.973 | -2.973 | 0.3271 |
| SK-MEL-2 | merkezlenmiş (A,B hariç) | 42 | 41 / 18 | +0.324 | -3.149 | -3.149 | 0.4425 |

**Özet:** ham ve merkezlenmiş (A,B hariç) analizlerde toplam 16 (hücre × analiz) hesabın **0**'inde karşılıklı skor > 0, **0**'inde ayrıca p < 0.05. Gefitinib→dinaciclib yönünde (gefitinibin artırdığı genleri dinaciclibin baskılaması) skor negatiftir: dinaciclib, gefitinibin yukarı çektiği ortak ölçülmüş genleri baskılamıyor. Bu nedenle çift için escape-blocking desteği YOKTUR.

En çok ortak ölçülmüş gene sahip hücre: **NCI-H460** (ham, n = 65). Aşağıda bu hücrede protein-kodlayan kaçış-kilitleme genleri (log2FC<0 olanlar) verilmiştir.

#### dinaciclib ↑ → gefitinib ↓ (15 gen listelendi; ortak ölçülmüş 65 gen; U_A = 50 gen, bunlardan gefitinib < 0 olan = 21)

| Gen | Ad / HGNC grubu | log2FC dinaciclib (ham) | log2FC gefitinib (ham) | ham dinaciclib | ham gefitinib | Katkı −a·b |
|---|---|---:|---:|---:|---:|---:|
| ADH1A | alcohol dehydrogenase 1A (class I), alpha polypeptide / Alcohol dehydrogenases | +4.447 | -2.276 | +4.447 | -2.276 | 10.121 |
| ACSM2B | acyl-CoA synthetase medium chain family member 2B / Acyl-CoA synthetase family | +3.650 | -1.715 | +3.650 | -1.715 | 6.261 |
| LCE1E | late cornified envelope 1E / Late cornified envelope proteins | +3.650 | -1.637 | +3.650 | -1.637 | 5.975 |
| DLK1 | delta like non-canonical Notch ligand 1 / — | +5.302 | -0.976 | +5.302 | -0.976 | 5.173 |
| OR1M1 | olfactory receptor family 1 subfamily M member 1 / Olfactory receptors, family 1 | +4.447 | -1.131 | +4.447 | -1.131 | 5.028 |
| RNF225 | ring finger protein 225 / Ring finger proteins | +2.800 | -1.380 | +2.800 | -1.380 | 3.864 |
| LKAAEAR1 | LKAAEAR motif containing 1 / — | +4.534 | -0.807 | +4.534 | -0.807 | 3.660 |
| PRL | prolactin / Growth hormone family | +2.754 | -1.288 | +2.754 | -1.288 | 3.546 |
| OR2C3 | olfactory receptor family 2 subfamily C member 3 / Olfactory receptors, family 2 | +2.966 | -1.130 | +2.966 | -1.130 | 3.352 |
| APELA | apelin receptor early endogenous ligand / Receptor ligands | +3.650 | -0.807 | +3.650 | -0.807 | 2.946 |
| IRS4 | insulin receptor substrate 4 / Insulin receptor substrate family | +2.846 | -1.028 | +2.846 | -1.028 | 2.925 |
| NPIPA7 | nuclear pore complex interacting protein family member A7 / — | +4.447 | -0.443 | +4.447 | -0.443 | 1.970 |
| DEFB119 | defensin beta 119 / Defensins, beta | +5.877 | -0.255 | +5.877 | -0.255 | 1.496 |
| AADACL4 | arylacetamide deacetylase like 4 / Arylacetamide deacetylase family | +3.551 | -0.419 | +3.551 | -0.419 | 1.486 |
| OTOP1 | otopetrin 1 / Otopetrins | +4.562 | -0.293 | +4.562 | -0.293 | 1.339 |

#### gefitinib ↑ → dinaciclib ↓ (0 gen listelendi; ortak ölçülmüş 65 gen; U_A = 33 gen, bunlardan dinaciclib < 0 olan = 0)

| Gen | Ad / HGNC grubu | log2FC gefitinib (ham) | log2FC dinaciclib (ham) | ham gefitinib | ham dinaciclib | Katkı −a·b |
|---|---|---:|---:|---:|---:|---:|

**Yorum:** Dinaciclib (CDK9/CDK1/2/5 inhibitörü) ve gefitinib (EGFR) için mekanistik hipotez (CDK9 inhibisyonu → MCL1/BCL2L1 gibi kısa-ömürlü hayatta kalma transkriptlerinin kaybı; EGFR blokajı → RTK/MAPK sinyali) biyolojik olarak makul, ancak bu hipotezin test edilebileceği genler (MCL1, BCL2L1, EGFR, ERBB3, DUSP6…) bu 1000-gen matrisinde yoktur ve COLO 205'te ölçülmüş gen kalmamıştır. Bu çift için model_v3'ün CSS tahmini (43.5) tek başına mekanistik kanıt değildir; COLO 205'te ıslak lab doğrulaması gerekir.
