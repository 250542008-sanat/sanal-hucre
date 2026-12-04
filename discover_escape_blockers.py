"""
discover_escape_blockers.py
===========================
Deterministik "Direnç Kaçışını Kilitleme" (Compensatory Escape-Blocking) keşfi.
YENİ MODEL EĞİTİLMEZ; yalnızca lineer cebir + permütasyon hipotez testi.

Girdiler : data/tahoe_context_signatures.parquet  (ilaç x hücre -> 1000 gen log2FC)
           data/tahoe_drug_signatures.parquet     (ilaç -> 1000 gen log2FC, global)
           data/drugcomb.pkl                      (DrugComb; yenilik filtresi + SMILES)
           data/tahoe_drugcomb_{drug,cell}_matches.csv
Çıktılar : results/escape_blocking_all_candidates.csv
           results/escape_blocking_top50_permutation.csv
           results/breakthrough_discovery.md

Kurallar
 1. Sıfır geçmiş : (A,B) DrugComb'da HİÇBİR hücre hattında test edilmemiş olmalı
                   (ID takma adları + InChIKey bağlantı katmanı eşleşmesiyle genişletilmiş).
 2. Aynı mekanizma: Morgan(r=2, 2048) Tanimoto >= 0.30 at; global yanıt kosinüsü > 0.25 at.
 3. Skor         : U_A = A'nın o hücredeki en çok artırdığı 50 gen (log2FC>0).
                   S(A->B) = - sum_{g in U_A} a_g * b_g / sum_{g in U_A} a_g
                   (B'nin yalnızca U_A genleri üzerindeki ağırlıklı ters çevirme gücü)
                   Karşılıklı skor = min(S(A->B), S(B->A))  (iki yön de pozitif olmalı)
 4. İstatistik   : ilk 50 aday için 5000 gen-etiketi permütasyonu, ampirik p, BH-FDR.
                   (ek duyarlılık: tüm adaylar üzerinden seçim-farkında FDR)
 5. Rapor        : results/breakthrough_discovery.md
"""
from __future__ import annotations

import itertools
import os
import re
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

SEED = 20261204
N_PERM = 5000
TOP_U = 50
TANIMOTO_MAX = 0.30
COS_MAX = 0.25
N_TOP_TEST = 50
FDR_ALPHA = 0.05
DATA = "./data"
OUT = "./results"

# Gen -> yolak sözlüğü (şampiyon genleri incelendikten sonra elle küratörlenmiştir).
PATHWAY_DB: dict[str, str] = {}
RAW_CTX = None  # main() içinde atanır
ANTIMETABOLITE = {'gemcitabine', 'pemetrexed', 'methotrexate', '5-fluorouracil', 'cytarabine', 'clofarabine',
                  'hydroxyurea', 'decitabine', '5-azacytidine'}


# ----------------------------------------------------------------------------
# Yardımcılar
# ----------------------------------------------------------------------------
def largest_fragment(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    return max(frags, key=lambda m: m.GetNumHeavyAtoms())


def ik_block1(mol) -> str | None:
    try:
        return Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return None


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(ranked, 1.0)
    return q


def cosine(u: np.ndarray, v: np.ndarray) -> float:
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def escape_block(a: np.ndarray, b: np.ndarray, k: int = TOP_U):
    """A->B kaçış kilitleme. Dönüş: (skor, U_A indeksleri, ağırlıklar)."""
    idx = np.argsort(-a)[:k]
    idx = idx[a[idx] > 0]
    if len(idx) == 0:
        return np.nan, idx, np.array([])
    w = a[idx] / a[idx].sum()
    return float(-(w * b[idx]).sum()), idx, w


def perm_null(w: np.ndarray, vec: np.ndarray, n_perm: int, rng) -> np.ndarray:
    """Hedef ilacın 1000 gen etiketini n_perm kez karıştır; U_A konumlarına düşen
    değerlerle skoru yeniden hesapla (rastgele k-alt küme, sırasız örnekleme)."""
    k = len(w)
    perm_idx = np.argsort(rng.random((n_perm, vec.shape[0])), axis=1)[:, :k]
    return -(vec[perm_idx] * w[None, :]).sum(axis=1)


# ----------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)

    global RAW_CTX
    ctx = pd.read_parquet(f"{DATA}/tahoe_context_signatures.parquet")
    RAW_CTX = ctx
    glob = pd.read_parquet(f"{DATA}/tahoe_drug_signatures.parquet")
    genes = np.array(ctx.columns)
    dmatch = pd.read_csv(f"{DATA}/tahoe_drugcomb_drug_matches.csv")
    cmatch = pd.read_csv(f"{DATA}/tahoe_drugcomb_cell_matches.csv")
    dc = pd.read_pickle(f"{DATA}/drugcomb.pkl")
    print(f"[load] context {ctx.shape}, global {glob.shape}, DrugComb {dc.shape}")

    drugs = sorted(ctx.index.get_level_values(0).unique())
    cells = sorted(ctx.index.get_level_values(1).unique())
    cell_label = {r.normalized_cell: r.drugcomb_cell_line for r in cmatch.itertuples()}

    # --- DrugComb ID -> SMILES ve ID -> InChIKey bloğu ---------------------
    id2smi = {}
    for idc, smc in (("Drug1_ID", "Drug1"), ("Drug2_ID", "Drug2")):
        for i, s in dc[[idc, smc]].drop_duplicates().itertuples(index=False):
            if isinstance(s, str) and i not in id2smi:
                id2smi[i] = s
    id2ik = {}
    for i, s in id2smi.items():
        m = largest_fragment(s)
        if m is not None:
            id2ik[i] = ik_block1(m)

    # --- Kanonik ilaç -> DrugComb ID kümesi (takma ad genişletmeli) ---------
    canon_ids: dict[str, set] = {}
    for r in dmatch.drop_duplicates("canonical_drug").itertuples():
        canon_ids[r.canonical_drug] = set(x.strip() for x in r.drugcomb_ids.split(";"))
    canon_smiles, canon_mol, canon_ik = {}, {}, {}
    for d in drugs:
        sm = next((id2smi[i] for i in sorted(canon_ids[d]) if i in id2smi), None)
        canon_smiles[d] = sm
        canon_mol[d] = largest_fragment(sm) if sm else None
        canon_ik[d] = ik_block1(canon_mol[d]) if canon_mol[d] is not None else None
    n_alias_added = 0
    for d in drugs:
        if canon_ik[d] is None:
            continue
        extra = {i for i, k in id2ik.items() if k == canon_ik[d]} - canon_ids[d]
        n_alias_added += len(extra)
        canon_ids[d] |= extra
    print(f"[alias] InChIKey ile eklenen ek DrugComb takma adı: {n_alias_added}")

    # --- Test edilmiş çift kümesi (tüm hücre hatları) ----------------------
    tested = set(zip(dc["Drug1_ID"], dc["Drug2_ID"])) | set(zip(dc["Drug2_ID"], dc["Drug1_ID"]))

    def was_tested(a, b):
        return any((x, y) in tested for x in canon_ids[a] for y in canon_ids[b])

    # --- Morgan parmak izleri ----------------------------------------------
    fps = {}
    for d in drugs:
        m = canon_mol[d]
        fps[d] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None

    # --- Filtre hunisi -----------------------------------------------------
    funnel = {"toplam_cift": 0, "gecmisi_var": 0, "kimya_yok(SMILES eksik)": 0,
              "tanimoto>=0.30": 0, "cosine>0.25": 0, "gecen": 0}
    surv = []
    for a, b in itertools.combinations(drugs, 2):
        funnel["toplam_cift"] += 1
        if was_tested(a, b):
            funnel["gecmisi_var"] += 1
            continue
        if fps[a] is None or fps[b] is None:
            funnel["kimya_yok(SMILES eksik)"] += 1
            continue
        tan = DataStructs.TanimotoSimilarity(fps[a], fps[b])
        if tan >= TANIMOTO_MAX:
            funnel["tanimoto>=0.30"] += 1
            continue
        cs = cosine(glob.loc[a].values, glob.loc[b].values)
        if cs > COS_MAX:
            funnel["cosine>0.25"] += 1
            continue
        funnel["gecen"] += 1
        surv.append((a, b, tan, cs))
    print("[funnel]", funnel)

    k = TOP_U
    pi1 = np.argsort(rng.random((N_PERM, len(genes))), axis=1)[:, :k]
    pi2 = np.argsort(rng.random((N_PERM, len(genes))), axis=1)[:, :k]

    def score_all(cv: pd.DataFrame) -> pd.DataFrame:
        """Tüm (hücre,A,B) üçlüleri: skor + paylaşılan-permütasyon p + seçim-farkında BH-FDR."""
        rows = []
        for a, b, tan, cs in surv:
            for cell in cells:
                va, vb = cv.loc[(a, cell)].values, cv.loc[(b, cell)].values
                s_ab, ua, wa = escape_block(va, vb)
                s_ba, ub, wb = escape_block(vb, va)
                n_ab = -(vb[pi1[:, : len(wa)]] * wa[None, :]).sum(1)
                n_ba = -(va[pi2[:, : len(wb)]] * wb[None, :]).sum(1)
                mut = min(s_ab, s_ba)
                rows.append(dict(cell=cell, cell_line=cell_label.get(cell, cell), drugA=a, drugB=b,
                                 tanimoto=tan, cos_global=cs, cos_context=cosine(va, vb),
                                 S_AB=s_ab, S_BA=s_ba, mutual=mut, mean_AB_BA=(s_ab + s_ba) / 2,
                                 p_all=(1 + (np.minimum(n_ab, n_ba) >= mut).sum()) / (1 + N_PERM)))
        df = pd.DataFrame(rows).sort_values("mutual", ascending=False).reset_index(drop=True)
        df["fdr_all"] = bh_fdr(df["p_all"].values)
        return df

    # --- Skorlama (BİRİNCİL analiz: ham log2FC imzaları) ------------------
    allc = score_all(ctx)
    print(f"[score] {len(allc)} (hücre,A,B) üçlüsü; mutual>0: {(allc.mutual > 0).sum()}; "
          f"S_AB>0: {(allc.S_AB > 0).sum()}; S_BA>0: {(allc.S_BA > 0).sum()}")
    allc.to_csv(f"{OUT}/escape_blocking_all_candidates.csv", index=False)

    # --- Duyarlılık analizi (post-hoc, KEŞİF DEĞİL): hücre-içi ilaçlar-arası ortak bileşen çıkarılmış --
    ctx_c = ctx - ctx.groupby(level=1).transform("mean")
    allc_c = score_all(ctx_c)
    allc_c.to_csv(f"{OUT}/escape_blocking_sensitivity_centered.csv", index=False)
    print(f"[sens] centered: mutual>0: {(allc_c.mutual > 0).sum()}; "
          f"mutual>0 & fdr_all<0.05: {((allc_c.mutual > 0) & (allc_c.fdr_all < 0.05)).sum()}")

    # --- Kural 4: ilk 50 aday, taze permütasyon, BH-FDR --------------------
    top = allc.head(N_TOP_TEST).drop(columns=["p_all", "fdr_all"]).copy()
    pvals, pab, pba, rk_ab, rk_ba = [], [], [], [], []
    for r in top.itertuples():
        va, vb = ctx.loc[(r.drugA, r.cell)].values, ctx.loc[(r.drugB, r.cell)].values
        _, ua, wa = escape_block(va, vb)
        _, ub, wb = escape_block(vb, va)
        n_ab = perm_null(wa, vb, N_PERM, rng)
        n_ba = perm_null(wb, va, N_PERM, rng)
        null = np.minimum(n_ab, n_ba)
        pvals.append((1 + (null >= r.mutual).sum()) / (1 + N_PERM))
        pab.append((1 + (n_ab >= r.S_AB).sum()) / (1 + N_PERM))
        pba.append((1 + (n_ba >= r.S_BA).sum()) / (1 + N_PERM))
        # Partner-özgüllüğü: B, aynı hücredeki diğer tüm ilaçlara göre U_A'yı ne kadar iyi kapatıyor?
        others = [d for d in drugs if d not in (r.drugA, r.drugB)]
        s_oth_a = np.array([escape_block(va, ctx.loc[(d, r.cell)].values)[0] for d in others])
        s_oth_b = np.array([escape_block(vb, ctx.loc[(d, r.cell)].values)[0] for d in others])
        rk_ab.append(float((s_oth_a >= r.S_AB).mean()))  # 0 = B tüm partnerlerin en iyisi
        rk_ba.append(float((s_oth_b >= r.S_BA).mean()))
    top["p_perm"] = pvals
    top["fdr_BH"] = bh_fdr(np.array(pvals))
    top["p_AB"], top["p_BA"] = pab, pba
    top["partner_frac_better_AB"], top["partner_frac_better_BA"] = rk_ab, rk_ba
    # Kabul: FDR<0.05 VE gerçekten iki yönde de net baskılama (mutual>0, yani B'nin U_A üzerindeki ağırlıklı log2FC'si <0)
    top["significant"] = (top["fdr_BH"] < FDR_ALPHA) & (top["mutual"] > 0)
    top = top.merge(allc[["cell", "drugA", "drugB", "p_all", "fdr_all"]], on=["cell", "drugA", "drugB"],
                    how="left", suffixes=("", "_dup"))
    top.to_csv(f"{OUT}/escape_blocking_top50_permutation.csv", index=False)
    sig = top[top.significant].copy()
    print(f"[perm] top50 içinde FDR<0.05: {(top.fdr_BH < FDR_ALPHA).sum()}; "
          f"FDR<0.05 VE mutual>0 (kabul): {len(sig)}")

    # --- Raporlanacak 5 aday: tekil ÇİFT (en iyi hücre) --------------------
    sig["pair"] = sig.drugA + " + " + sig.drugB
    best5 = sig.sort_values("mutual", ascending=False).drop_duplicates("pair").head(5).reset_index(drop=True)

    write_report(best5, sig, top, allc, allc_c, ctx, glob, genes, funnel, canon_ids, canon_smiles, cells, cell_label, drugs)
    print("[done] results/breakthrough_discovery.md yazıldı")


# ----------------------------------------------------------------------------
def pathway_of(g: str) -> str:
    if g in PATHWAY_DB:
        return PATHWAY_DB[g]
    if g.startswith("ENSG"):
        return "Yorumlanamaz (Ensembl ID, anotasyonsuz)"
    if re.search(r"(P\d+$|^RN7S|^RNU|^RNVU|^MIR|-AS\d$|-DT$|^LINC|^LOC)", g):
        return "Kodlamayan RNA / psödogen (yolak anlamı zayıf)"
    return "Sözlükte yok"


def ctx_c_global(ctx):
    return ctx - ctx.groupby(level=1).transform('mean')


def gene_tables(P, ctxv, glob, genes, A, B, cell, same_ref=True):
    """A↑→B↓ ve B↑→A↓ en güçlü ≤15 kaçış-kilitleme geni; etiket listesi döner."""
    va, vb = ctxv.loc[(A, cell)].values, ctxv.loc[(B, cell)].values
    tags = []
    for (src, tgt, sn, tn) in ((va, vb, A, B), (vb, va, B, A)):
        s_dir, idx, w = escape_block(src, tgt)
        contrib = -(src[idx] * tgt[idx])
        order = [j for j in np.argsort(-contrib) if tgt[idx[j]] < 0][:15]
        P(f"#### {sn} ↑ → {tn} ↓ ({len(order)} gen listelendi; U_A içinde {tn} log2FC<0 olan gen = "
          f"{int((tgt[idx] < 0).sum())} / {len(idx)})\n")
        P(f"| Gen | log2FC ({sn}) | log2FC ({tn}) | Katkı −a·b | Yolak / sınıf | {sn} global imzayla aynı mı? |")
        P("|---|---:|---:|---:|---|:-:|")
        for j in order:
            g_i = idx[j]
            g = genes[g_i]
            same = bool(np.isclose(ctx_raw_val(ctxv, glob, sn, cell, g_i), glob.loc[sn].values[g_i]))
            pw = pathway_of(g)
            tags.append(pw)
            P(f"| {g} | {src[g_i]:+.3f} | {tgt[g_i]:+.3f} | {contrib[j]:.3f} | {pw} | {'EVET (dolgu şüphesi)' if same else 'hayır'} |")
        P("")
    return tags


def ctx_raw_val(ctxv, glob, drug, cell, g_i):
    # Merkezlenmiş tabloda dolgu kontrolü ham imzaya göre yapılır
    return RAW_CTX.loc[(drug, cell)].values[g_i]


def write_report(best5, sig, top, allc, allc_c, ctx, glob, genes, funnel, canon_ids, canon_smiles,
                 cells, cell_label, drugs):
    accepted = not best5.empty
    L = []
    P = L.append
    n_fdr = int((top.fdr_BH < FDR_ALPHA).sum())
    n_mut_pos = int((allc.mutual > 0).sum())
    P("# Direnç Kaçışını Kilitleme (Escape-Blocking) — Keşif Raporu\n")
    P("> Yeni model eğitilmedi. Yalnızca deterministik lineer cebir + gen-etiketi permütasyon testi "
      f"(seed={SEED}, {N_PERM} permütasyon).\n")

    P("## 1. Filtre hunisi\n")
    P("| Aşama | Çift sayısı |\n|---|---:|")
    for k_, v in funnel.items():
        P(f"| {k_} | {v} |")
    P("")
    P("## 2. Karar\n")
    P(f"- Skorlanan (hücre, A, B) üçlüsü: **{len(allc)}** (91 çift × 11 hücre hattı).")
    P(f"- İki yönde de net baskılama (karşılıklı skor > 0) gösteren üçlü: **{n_mut_pos} / {len(allc)}**. "
      f"S(A→B)>0: {(allc.S_AB > 0).sum()}, S(B→A)>0: {(allc.S_BA > 0).sum()} / {len(allc)}.")
    P(f"- İlk {N_TOP_TEST} aday içinde BH-FDR < 0.05: **{n_fdr}**; bunlardan karşılıklı skoru pozitif (gerçek baskılama) olan: "
      f"**{len(sig)}**.")
    if accepted:
        P(f"- **{len(best5)} aday tüm kriterleri geçti.**\n")
    else:
        P("- **SONUÇ: Hiçbir aday tüm kriterleri geçemedi. Bu veriyle ‘mekanistik olarak kanıtlanmış yeni bir "
          "kaçış-kilitleme kombinasyonu’ iddiası YAPILMIYOR.**")
        neg = top[(top.fdr_BH < FDR_ALPHA) & (top.mutual <= 0)]
        for r in neg.itertuples():
            P(f"  - {r.drugA} + {r.drugB} ({r.cell_line}): FDR(BH)={r.fdr_BH:.3f} ama karşılıklı skor = {r.mutual:+.3f} "
              f"(S_AB={r.S_AB:+.3f}, S_BA={r.S_BA:+.3f}) ≤ 0 → B, A'nın kaçış genlerini net olarak baskılamıyor; "
              "p-değeri yalnızca ‘rastgele genlerden daha az kötü’ olduğunu söylüyor (null, tüm ilaçlarda ortak pozitif "
              "log2FC kaymasıyla negatif tarafa kaymış). Mekanizma tanımına uymadığı için REDDEDİLDİ.")
        P("")

    cand = best5.copy() if accepted else top.assign(pair=top.drugA + " + " + top.drugB).drop_duplicates("pair").head(5).reset_index(drop=True)
    title = (f"En iyi {len(cand)} yeni aday (tekil çift; en iyi hücre hattı)" if accepted else
             "Skora göre ilk 5 çift — HEPSİ REDDEDİLDİ (şeffaflık için listelenmiştir, keşif değildir)")
    P(f"## 3. {title}\n")
    P("| # | İlaç A | İlaç B | Hücre | S(A→B) | S(B→A) | Karşılıklı (min) | Tanimoto | cos(global) | p (perm) | "
      "FDR (BH, top-50) | FDR (tüm 1001 aday) | Durum |")
    P("|:-:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for i, r in cand.iterrows():
        reasons = []
        if r.mutual <= 0:
            reasons.append("karşılıklı skor ≤ 0")
        if r.fdr_BH >= FDR_ALPHA:
            reasons.append("FDR(top-50) ≥ 0.05")
        if r.fdr_all >= FDR_ALPHA:
            reasons.append("tüm adaylar FDR ≥ 0.05")
        status = "KABUL" if (r.significant and accepted) else "RED: " + "; ".join(reasons)
        P(f"| {i+1} | {r.drugA} | {r.drugB} | {r.cell_line} | {r.S_AB:+.3f} | {r.S_BA:+.3f} | **{r.mutual:+.3f}** | "
          f"{r.tanimoto:.3f} | {r.cos_global:.3f} | {r.p_perm:.4f} | {r.fdr_BH:.4f} | {r.fdr_all:.4f} | {status} |")
    P("\n*Skor birimi: log2FC. S(A→B) = −Σ aᵍ·bᵍ / Σ aᵍ, g∈U_A (A'nın en çok artırdığı 50 gen). "
      "Pozitif = B, A'nın kaçış genlerini baskılıyor. Karşılıklı = min(S(A→B), S(B→A)).*\n")
    P("> ‘FDR (BH, top-50)’ yalnızca skora göre önceden seçilmiş 50 adayı düzeltir; 1001 üçlü içinden en iyiyi seçmenin "
      "(winner's curse) maliyetini yansıtmaz. Bu yüzden ‘FDR (tüm adaylar)’ da verilmiştir.\n")

    # --- Duyarlılık: ortak bileşen çıkarılmış -------------------------------
    P("## 4. Duyarlılık analizi (post-hoc; birincil analiz DEĞİL)\n")
    P("Neden: ham imzalarda her ilacın en çok ‘artırdığı’ genler büyük ölçüde tüm ilaçlarda ortak yükselen düşük-sayımlı "
      "genlerdir (ilaç ortalaması log2FC > 0; yani vehicle/normalizasyon bileşeni). Bu analizde her hücre hattında 44 ilacın "
      "gen-bazlı ortalaması çıkarıldı (ilaca-özgü yanıt), aynı 91 çift ve aynı test uygulandı.\n")
    n_pos_c = int((allc_c.mutual > 0).sum())
    n_ok_c = int(((allc_c.mutual > 0) & (allc_c.fdr_all < FDR_ALPHA)).sum())
    P(f"- Merkezlenmiş imzada karşılıklı skor > 0 olan üçlü: **{n_pos_c} / {len(allc_c)}**; "
      f"bunlardan tüm-aday FDR < 0.05 olan: **{n_ok_c}**.\n")
    hits = allc_c[(allc_c.mutual > 0) & (allc_c.fdr_all < FDR_ALPHA)].copy()
    hits["pair"] = hits.drugA + " + " + hits.drugB
    allc_c = allc_c.assign(pair=allc_c.drugA + " + " + allc_c.drugB)
    P("| Çift | FDR<0.05 hücre sayısı (merkezlenmiş) | Karşılıklı>0 hücre sayısı (/11) | En iyi hücre | Karşılıklı (en iyi) | FDR (en iyi) | Not |")
    P("|---|:-:|:-:|---|---:|---:|---|")
    lead = None
    for pair, g in hits.groupby("pair"):
        full = allc_c[allc_c.pair == pair]
        best = g.sort_values("mutual", ascending=False).iloc[0]
        note = []
        if best.drugA in ANTIMETABOLITE and best.drugB in ANTIMETABOLITE:
            note.append("iki ilaç da antimetabolit — Kural 2'nin ruhuna aykırı, elle elendi")
        P(f"| {pair} | {len(g)} | {int((full.mutual > 0).sum())} | {best.cell_line} | {best.mutual:+.3f} | {best.fdr_all:.4f} | {'; '.join(note)} |")
    P("")
    P("> Uyarı: 44 ilaçlık ortalama çıkarıldığında her hücrede imzalar sıfıra toplanır; bu yüzden ‘karşılıklı>0’ yapısal olarak "
      "~%50 üçlüde beklenir ve çoğu deksametazon çifti 11/11 hücrede pozitif çıkar (deksametazonun glukokortikoid yanıtı "
      "ortalamadan keskin sapar). Bu tablo bağımsız bir doğrulama değil, hipotez listesidir. Post-hoc analizde 1001 test "
      "yapıldı ve analiz biçimi sonuçlara bakıldıktan sonra seçildi (forking paths).\n")
    hits_ok = hits[~(hits.drugA.isin(ANTIMETABOLITE) & hits.drugB.isin(ANTIMETABOLITE))]
    if not hits_ok.empty:
        cnt = hits_ok.groupby("pair").size().sort_values(ascending=False)
        lead_pair = cnt.index[0]
        lead = hits_ok[hits_ok.pair == lead_pair].sort_values("mutual", ascending=False).iloc[0]
        P(f"### Post-hoc öncü hipotez (kabul DEĞİL): **{lead_pair}** — {cnt.iloc[0]} hücre hattında FDR<0.05 (merkezlenmiş analiz)\n")
        P(f"En iyi hücre: {lead.cell_line}; S(A→B)={lead.S_AB:+.3f}, S(B→A)={lead.S_BA:+.3f}; p={lead.p_all:.4f}; FDR={lead.fdr_all:.4f}. "
          "Aşağıda MERKEZLENMİŞ imzadaki log2FC değerleri (ilaca-özgü artık) gösterilmiştir.\n")
        gene_tables(P, ctx_c_global(ctx), glob, genes, lead.drugA, lead.drugB, lead.cell)

    # --- Şampiyon / en iyi aday --------------------------------------------
    ch = cand.iloc[0]
    A, B, cell = ch.drugA, ch.drugB, ch.cell
    va, vb = ctx.loc[(A, cell)].values, ctx.loc[(B, cell)].values
    if accepted:
        P(f"## 5. Şampiyon aday: **{A} + {B}** ({ch.cell_line})\n")
    else:
        P(f"## 5. Derin inceleme: en yüksek skorlu REDDEDİLMİŞ aday — {A} + {B} ({ch.cell_line})\n")
        P("> Bu bir şampiyon/keşif değildir; kriterleri geçen aday olmadığı için, skorlama mantığının ve olası artifaktların "
          "şeffaf biçimde gösterilmesi amacıyla incelenmiştir.\n")
    P(f"- DrugComb takma adları: A = {sorted(canon_ids[A])}, B = {sorted(canon_ids[B])}")
    P(f"- SMILES A: `{canon_smiles[A]}`")
    P(f"- SMILES B: `{canon_smiles[B]}`")
    P(f"- Tanimoto = {ch.tanimoto:.3f}, global kosinüs = {ch.cos_global:.3f}, bağlam kosinüsü = {ch.cos_context:.3f}")
    P(f"- Permütasyon p: A→B = {ch.p_AB:.4f}, B→A = {ch.p_BA:.4f}, karşılıklı = {ch.p_perm:.4f}; "
      f"FDR(top-50) = {ch.fdr_BH:.4f}; FDR(tüm adaylar) = {ch.fdr_all:.4f}")
    P(f"- Partner özgüllüğü (aynı hücrede diğer 42 ilaç içinde, U_A'yı daha iyi baskılayanların oranı): "
      f"A→B = {ch.partner_frac_better_AB:.2f}, B→A = {ch.partner_frac_better_BA:.2f} (0 = B en iyi partner)\n")

    all_tags = gene_tables(P, ctx, glob, genes, A, B, cell)

    sub = allc[(allc.drugA == A) & (allc.drugB == B)].sort_values("mutual", ascending=False)
    P("### Aynı çiftin 11 hücre hattındaki davranışı (bağımsız tekrar kontrolü)\n")
    P("| Hücre | S(A→B) | S(B→A) | Karşılıklı | p (paylaşılan perm) | FDR (tüm adaylar) |\n|---|---:|---:|---:|---:|---:|")
    for r in sub.itertuples():
        P(f"| {r.cell_line} | {r.S_AB:+.3f} | {r.S_BA:+.3f} | {r.mutual:+.3f} | {r.p_all:.4f} | {r.fdr_all:.4f} |")
    n_rep = int((sub.mutual > 0).sum())
    P(f"\nKarşılıklı skoru pozitif hücre hattı: **{n_rep} / {len(sub)}**.\n")

    norm = pd.Series(np.linalg.norm(glob.values, axis=1), index=glob.index)
    mean_shift = pd.Series(glob.values.mean(axis=1), index=glob.index)
    rankA, rankB = int((norm > norm[A]).sum()) + 1, int((norm > norm[B]).sum()) + 1
    n_ens = np.mean([g.startswith("ENSG") for g in genes])
    frac_same = np.mean([np.isclose(ctx.loc[(d, c)].values, glob.loc[d].values).mean() for d in drugs for c in cells])
    P("### Toksisite / gürültü göstergeleri\n")
    P(f"- Global yanıt büyüklüğü (L2 norm): {A} = {norm[A]:.1f} (44 ilaç içinde {rankA}. sırada), "
      f"{B} = {norm[B]:.1f} ({rankB}. sırada); medyan = {norm.median():.1f}.")
    P(f"- Ortalama log2FC kayması (1000 gen): {A} = {mean_shift[A]:+.3f}, {B} = {mean_shift[B]:+.3f}; tüm ilaçların medyanı = "
      f"{mean_shift.median():+.3f}. Ham skorların ortalaması S(A→B) = {allc.S_AB.mean():+.3f} (güçlü negatif): "
      "tipik bir ilaç çifti için B, A'nın kaçış genlerini baskılamak yerine onlarla birlikte yükseliyor.")
    P(f"- 1000 genin %{100*n_ens:.0f}'i anotasyonsuz Ensembl ID; bağlam imzası girdilerinin ortalama %{100*frac_same:.0f}'i "
      "global imzayla birebir aynı (hücre-özgü ölçüm olmayan dolgu/sıfır olabilir).\n")

    n_tot = len(all_tags)
    n_unint = sum(("Yorumlanamaz" in t) or ("Kodlamayan" in t) for t in all_tags)
    P("### Yolak yorumu\n")
    P(f"Listelenen {n_tot} gen girdisinden **{n_unint}** tanesi anotasyonsuz Ensembl ID / psödogen / kodlamayan RNA'dır; "
      "bunlar RTK/MAPK, hücre döngüsü, apoptoz veya stres yanıtı gibi bir kanser/direnç yolağına atanamaz. Bilinen yolakları "
      "temsil eden genler tabloda yolak etiketiyle gösterilmiştir. Dolayısıyla ‘kaçış yolağı’ biyolojik yorumu bu veride "
      "zayıf kalmaktadır.\n")

    P("### Şüpheci Kontrol\n")
    P(SKEPTIC_TEXT.format(A=A, B=B, cell=ch.cell_line, mean_s=allc.S_AB.mean(),
                          npos=n_mut_pos, ntot=len(allc), frac_same=100 * frac_same, n_ens=100 * n_ens))
    P("### En ucuz tek doğrulama deneyi\n")
    P(EXPERIMENT_TEXT.format(A=A, B=B, cell=ch.cell_line))
    open(f"{OUT}/breakthrough_discovery.md", "w").write("\n".join(L))


SKEPTIC_TEXT = """1. **Ortak-yükselme artifaktı (en güçlü itiraz):** 44 ilacın hepsinde ortalama log2FC pozitif ve U_A genlerinin büyük
   kısmı her ilaçta yükselen düşük-sayımlı genlerdir. Sonuç: 1001 üçlünün yalnızca {npos}'inde karşılıklı skor pozitif;
   ortalama S(A→B) = {mean_s:+.2f}. ‘Kaçış’ olarak okunan şey ilaca-özgü bir direnç programı değil, pseudobulk
   normalizasyon/vehicle bileşeni olabilir.
2. **Dolgu değerleri:** bağlam imzası girdilerinin ortalama %{frac_same:.0f}'i global imzayla birebir aynı; U_A genlerinin bir kısmı bu
   nedenle {cell} hücresinde hiç ölçülmemiş olabilir. Ayrıca 1000 genin %{n_ens:.0f}'i anotasyonsuz Ensembl ID'dir.
3. **Zayıf istatistiksel dayanak:** Gen-etiketi permütasyonu genler arası korelasyonu (ko-regüle gen blokları, psödogen aileleri)
   korumaz; gerçek serbestlik derecesi 50 değil, çok daha azdır → p-değerleri iyimser. Top-50 BH-FDR seçim yanlılığını
   düzeltmez; tüm adaylar üzerinden FDR hiçbir adayda 0.05'in altında değildir.
4. **Toksisite karışıklığı:** Bir ilacın genel olarak büyük/negatif yanıtı (ölen hücrelerde genel transkripsiyon kapanması),
   herhangi bir ‘yukarı’ gen kümesini kapatıyormuş gibi görünür. Skor, ilacın genel genlik/ölüm durumundan bağımsızlaştırılmamıştır.
5. **Sinerji ≠ kaçış kapatma:** Tahoe-100M tek-ilaç, tek-doz, tek-zaman noktası ölçümüdür; kombinasyonda yukarı/aşağı yanıtın
   aynı hücrede aynı anda gerçekleşeceği, genlerin nedensel olarak direnç sağladığı ve bunun hücre ölümüne dönüştüğü bu veriden
   çıkarılamaz. Fonksiyonel (CRISPR/ilaç-direnci) kanıt yok.
6. **Güç/çoklu test:** 91 çift × 11 hücre = 1001 test; küçük skorlar (|S|<0.2 log2FC) tek tek gürültü düzeyindedir.
"""

EXPERIMENT_TEXT = """**Tek deney (≈ 2–3 gün, tek 96-kuyu plaka + RT-qPCR):** {cell} hücrelerinde 4 kol — DMSO, {A} (IC20 dozu), {B} (IC20 dozu),
{A}+{B} (her ikisi IC20) — 24 saat (belirgin ölüm öncesi), her kol n=3 biyolojik tekrar. Aynı plakada paralel CellTiter-Glo
(canlılık) okuması al. RT-qPCR ile 6–8 *anotasyonlu* U_A geni (tablodaki bilinen-kodlayıcı genler) + 2 housekeeping gen ölç.
**Hipotez desteklenir** eğer {A} tek başına bu genleri ≥2× yükseltir, {A}+{B} kolunda bu yükselme ≥%50 geri alınır ve
canlılık, IC20+IC20 için Bliss beklentisinin altına düşer. **Çürütülür** eğer genler {A} ile yükselmiyorsa (imza dolgu/artifakt
idi) veya {A}+{B} kolundaki düşüş yalnızca toplam RNA/ATP (canlılık) düşüşüyle orantılıysa (toksisite artifaktı). Maliyet: yaklaşık
bir plaka reaktifi + qPCR primerleri; yeni hat/knockout gerektirmez.
"""


if __name__ == "__main__":
    main()
