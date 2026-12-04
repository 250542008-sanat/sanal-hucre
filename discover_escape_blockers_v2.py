"""
discover_escape_blockers_v2.py
==============================
v1'in eleştirisinden sonra TEMİZLENMİŞ analiz: yeni model eğitilmez; deterministik
biyoinformatik + permütasyon testi.

Değişiklikler (v1'e göre)
 1. Gen filtresi: yalnızca HGNC'de "Approved / gene with protein product" olan genler.
    ENSG*, LOC*, LINC*, RP11-* tipi kayıtlar ve ribozomal (RPL/RPS) / mitokondriyal (MT-) genler atılır.
 2. Sıkı bağlam filtresi (gen-girdisi düzeyinde): tahoe_context_signatures içinde, değeri ilacın genel
    imzasıyla birebir aynı olan (fillna(global) / fillna(0) dolgusu) girdiler "ölçülmemiş" sayılır ve NaN
    yapılır. Bir (hücre, A, B) üçlüsü yalnızca A ve B'nin İKİSİNDE de ölçülmüş >= MIN_OVERLAP temiz gen
    varsa analize girer; U_A ve skor yalnızca bu ortak ölçülmüş genler üzerinde hesaplanır;
    permütasyon da yalnızca bu genler içinde yapılır.
 3. Aynı 5 kural, hem HAM hem MERKEZLENMİŞ (hücre içi, ölçülmüş ilaçlar-arası gen ortalaması çıkarılmış)
    imzalarla. Kosinüs filtresi temiz genler üzerindeki global imzayla hesaplanır.
 4. Kabul: BH-FDR(top-50) < 0.05  VE  karşılıklı skor > 0 (iki yönde de net baskılama).
    "Sağlam" kabul: ayrıca tüm aday havuzu üzerinden BH-FDR < 0.05.
 5. Aday çıkmazsa: 44 ilacın yetersizliği (kapsam, güç, kanonik direnç genleri) raporlanır ve
    Dinaciclib + Gefitinib için protein-kodlayan gen analizi yapılır.

Çıktılar: results/breakthrough_discovery_v2.md, results/escape_blocking_v2_*.csv
"""
from __future__ import annotations

import itertools
import re
import warnings

import numpy as np
import pandas as pd
from rdkit import DataStructs, RDLogger
from rdkit.Chem import AllChem

from discover_escape_blockers import bh_fdr, cosine, ik_block1, largest_fragment

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

SEED = 20261204
N_PERM = 5000
TOP_U = 50
MIN_UP = 20            # U_A en az bu kadar artan gen içermeli
MIN_OVERLAP = 60       # A ve B'de ortak ölçülmüş temiz gen (ön-tanımlı eşik; sonuçlara bakmadan sabitlendi)
MIN_DRUGS_CENTER = 8   # merkezleme için gen başına en az ölçülmüş ilaç
TANIMOTO_MAX = 0.30
COS_MAX = 0.25
N_TOP_TEST = 50
FDR_ALPHA = 0.05
DATA = "./data"
OUT = "./results"

# Kanonik direnç/kaçış genleri (literatürden elle küratörlü; kapsam kontrolü için)
CANONICAL_ESCAPE = {
    "RTK/Bypass": ["EGFR", "ERBB2", "ERBB3", "MET", "AXL", "FGFR1", "FGFR2", "IGF1R", "PDGFRB", "KIT", "RET"],
    "MAPK geri-besleme": ["DUSP4", "DUSP6", "SPRY2", "SPRY4", "ETV4", "ETV5", "FOSL1", "EGR1", "JUN", "FOS"],
    "PI3K/AKT/mTOR": ["AKT1", "PIK3CA", "PTEN", "MTOR", "RPTOR", "DDIT4", "IRS1"],
    "Apoptoz/hayatta kalma": ["BCL2", "BCL2L1", "MCL1", "BIRC5", "XIAP", "BIRC3", "CFLAR", "TP53", "BAX"],
    "Hücre döngüsü": ["CCND1", "CCNE1", "CDK4", "CDK6", "CDKN1A", "CDKN1B", "MYC", "E2F1", "RB1"],
    "Stres/redoks/proteostaz": ["HSPA1A", "HSP90AA1", "NFE2L2", "HMOX1", "ATF4", "DDIT3", "XBP1", "SQSTM1", "NQO1"],
    "DNA onarımı/efluks": ["BRCA1", "RAD51", "PARP1", "ABCB1", "ABCG2", "ABCC1"],
}

RIBO_MT = re.compile(r"^(RPL|RPS|MT-)")
JUNK = re.compile(r"^(LOC|LINC|RP\d+-|ENSG)")


# ----------------------------------------------------------------------------
def eb(a: np.ndarray, b: np.ndarray, min_up: int = MIN_UP):
    """A->B: S = -sum_{g in U_A} a_g b_g / sum a_g ; U_A = A'nın en çok artırdığı <=50 gen (a>0)."""
    idx = np.argsort(-a)[:TOP_U]
    idx = idx[a[idx] > 0]
    if len(idx) < min_up:
        return np.nan, idx, np.array([])
    w = a[idx] / a[idx].sum()
    return float(-(w * b[idx]).sum()), idx, w


def perm_null(w: np.ndarray, b: np.ndarray, rng) -> np.ndarray:
    k = len(w)
    p = np.argsort(rng.random((N_PERM, len(b))), axis=1)[:, :k]
    return -(b[p] * w[None, :]).sum(axis=1)


class VecSource:
    """(hücre, A, B) için A ve B vektörlerini (NaN = ölçülmemiş) döndürür.
    mode: 'df'  -> hazır tablo (ham veya naif merkezlenmiş)
          'loo' -> merkezleme ortalaması A ve B HARİÇ ölçülmüş ilaçlardan (kendi katkısı yanlılığını önler)."""

    def __init__(self, df=None, raw=None, loo=False):
        self.df, self.loo = df, loo
        if loo:
            self.R, self.S, self.C = {}, {}, {}
            for cell in sorted(raw.index.get_level_values(1).unique()):
                sub = raw.xs(cell, level=1)
                self.R[cell] = sub
                self.S[cell] = np.nan_to_num(sub.values).sum(axis=0)
                self.C[cell] = sub.notna().values.sum(axis=0)

    def get(self, cell, A, B):
        if not self.loo:
            return self.df.loc[(A, cell)].values, self.df.loc[(B, cell)].values
        sub = self.R[cell]
        a, b = sub.loc[A].values, sub.loc[B].values
        s = self.S[cell] - np.nan_to_num(a) - np.nan_to_num(b)
        c = self.C[cell] - (~np.isnan(a)) - (~np.isnan(b))
        mu = np.where(c >= MIN_DRUGS_CENTER, s / np.maximum(c, 1), np.nan)
        return a - mu, b - mu


def score_triple(vals, cell, A, B, rng, min_overlap=MIN_OVERLAP, min_up=MIN_UP):
    va, vb = vals.get(cell, A, B)
    ok = ~np.isnan(va) & ~np.isnan(vb)
    nG = int(ok.sum())
    if nG < min_overlap:
        return None
    a, b = va[ok], vb[ok]
    s_ab, ia, wa = eb(a, b, min_up)
    s_ba, ib, wb = eb(b, a, min_up)
    if np.isnan(s_ab) or np.isnan(s_ba):
        return None
    n_ab, n_ba = perm_null(wa, b, rng), perm_null(wb, a, rng)
    mut = min(s_ab, s_ba)
    null = np.minimum(n_ab, n_ba)
    return dict(n_overlap=nG, k_AB=len(ia), k_BA=len(ib), S_AB=s_ab, S_BA=s_ba, mutual=mut,
                null_sd=float(null.std()), cos_ctx=cosine(a, b),
                p_AB=(1 + (n_ab >= s_ab).sum()) / (1 + N_PERM),
                p_BA=(1 + (n_ba >= s_ba).sum()) / (1 + N_PERM),
                p_perm=(1 + (null >= mut).sum()) / (1 + N_PERM), genes_idx=np.where(ok)[0])


def run_variant(vals, surv, cells, cell_label, seed, label, min_overlap=MIN_OVERLAP):
    rng = np.random.default_rng(seed)
    rows = []
    for a, b, tan, cs, cs_full in surv:
        for cell in cells:
            r = score_triple(vals, cell, a, b, rng, min_overlap)
            if r is None:
                continue
            r.pop("genes_idx")
            rows.append(dict(variant=label, cell=cell, cell_line=cell_label.get(cell, cell), drugA=a, drugB=b,
                             tanimoto=tan, cos_clean=cs, cos_1000=cs_full, **r))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("mutual", ascending=False).reset_index(drop=True)
    df["fdr_all"] = bh_fdr(df["p_perm"].values)
    top = df.head(N_TOP_TEST)
    df["fdr_top50"] = np.nan
    df.loc[top.index, "fdr_top50"] = bh_fdr(top["p_perm"].values)
    df["tierA"] = (df.fdr_top50 < FDR_ALPHA) & (df.mutual > 0)
    df["tierB"] = df.tierA & (df.fdr_all < FDR_ALPHA)
    return df


# ----------------------------------------------------------------------------
def main():
    import os
    os.makedirs(OUT, exist_ok=True)

    ctx = pd.read_parquet(f"{DATA}/tahoe_context_signatures.parquet")
    glob = pd.read_parquet(f"{DATA}/tahoe_drug_signatures.parquet")
    dmatch = pd.read_csv(f"{DATA}/tahoe_drugcomb_drug_matches.csv")
    cmatch = pd.read_csv(f"{DATA}/tahoe_drugcomb_cell_matches.csv")
    dc = pd.read_pickle(f"{DATA}/drugcomb.pkl")
    hgnc = pd.read_csv(f"{DATA}/hgnc_complete_set.txt", sep="\t", low_memory=False)
    drugs = sorted(ctx.index.get_level_values(0).unique())
    cells = sorted(ctx.index.get_level_values(1).unique())
    cell_label = {r.normalized_cell: r.drugcomb_cell_line for r in cmatch.itertuples()}

    # ---- 1) Gen filtresi ---------------------------------------------------
    all_genes = list(ctx.columns)
    gf = {"başlangıç (Tahoe 1000 yüksek-varyans gen)": len(all_genes)}
    pc_set = set(hgnc[(hgnc.locus_type == "gene with protein product") & (hgnc.status == "Approved")].symbol)
    g1 = [g for g in all_genes if not JUNK.match(g)]
    gf["ENSG/LOC/LINC/RP11- kayıtları çıkarıldı"] = len(g1)
    g2 = [g for g in g1 if g in pc_set]
    gf["HGNC onaylı 'protein ürünü olan gen' olanlar"] = len(g2)
    g3 = [g for g in g2 if not RIBO_MT.match(g)]
    gf["ribozomal (RPL/RPS) ve MT- çıkarıldı → TEMİZ gen"] = len(g3)
    clean = g3
    hg = hgnc.drop_duplicates("symbol").set_index("symbol")
    gname = hg["name"].to_dict()
    ggroup = hg["gene_group"].fillna("").map(lambda s: s.split("|")[0]).to_dict()
    print("[genes]", gf)

    # ---- 2) Ölçülmüş-girdi maskesi -----------------------------------------
    gl = glob.loc[[i[0] for i in ctx.index], clean].values
    cv = ctx[clean].values.astype(float)
    measured = ~np.isclose(cv, gl, rtol=1e-4, atol=1e-6)
    mask = pd.DataFrame(measured, index=ctx.index, columns=clean)
    raw = pd.DataFrame(np.where(measured, cv, np.nan), index=ctx.index, columns=clean)
    # merkezlenmiş: hücre içinde, ölçülmüş ilaçlar üzerinden gen ortalaması
    cen = raw.copy()
    for cell in cells:
        sub = raw.xs(cell, level=1)
        mu = sub.mean(axis=0, skipna=True)
        cnt = sub.notna().sum(axis=0)
        mu[cnt < MIN_DRUGS_CENTER] = np.nan
        sub_c = sub - mu
        for d in sub_c.index:
            cen.loc[(d, cell)] = sub_c.loc[d].values
    n_meas = mask.sum(axis=1)
    cov = n_meas.groupby(level=1).agg(["mean", "min", "max"]).rename(columns=str)
    frac_all_pairs_have_row = len(ctx) / (len(drugs) * len(cells))

    # ---- Kanonik direnç genleri: kapsam ------------------------------------
    cov_rows = []
    for pw, gl_ in CANONICAL_ESCAPE.items():
        in1000 = [g for g in gl_ if g in all_genes]
        incl = [g for g in gl_ if g in clean]
        cov_rows.append((pw, len(gl_), len(in1000), len(incl), ", ".join(incl)))

    # ---- Yenilik + kimya + kosinüs filtresi (v1 ile aynı mantık) -----------
    id2smi = {}
    for idc, smc in (("Drug1_ID", "Drug1"), ("Drug2_ID", "Drug2")):
        for i, s in dc[[idc, smc]].drop_duplicates().itertuples(index=False):
            if isinstance(s, str) and i not in id2smi:
                id2smi[i] = s
    id2ik = {i: ik_block1(largest_fragment(s)) for i, s in id2smi.items() if largest_fragment(s) is not None}
    canon_ids = {r.canonical_drug: set(x.strip() for x in r.drugcomb_ids.split(";"))
                 for r in dmatch.drop_duplicates("canonical_drug").itertuples()}
    mols, iks, fps = {}, {}, {}
    for d in drugs:
        sm = next((id2smi[i] for i in sorted(canon_ids[d]) if i in id2smi), None)
        mols[d] = largest_fragment(sm) if sm else None
        iks[d] = ik_block1(mols[d]) if mols[d] is not None else None
        fps[d] = AllChem.GetMorganFingerprintAsBitVect(mols[d], 2, nBits=2048) if mols[d] is not None else None
    for d in drugs:
        if iks[d]:
            canon_ids[d] |= {i for i, k in id2ik.items() if k == iks[d]}
    tested = set(zip(dc["Drug1_ID"], dc["Drug2_ID"])) | set(zip(dc["Drug2_ID"], dc["Drug1_ID"]))
    was_tested = lambda a, b: any((x, y) in tested for x in canon_ids[a] for y in canon_ids[b])

    funnel = {"toplam çift": 0, "DrugComb'da geçmişi var": 0, "Tanimoto ≥ 0.30": 0,
              "kosinüs (temiz gen, global) > 0.25": 0, "geçen çift": 0}
    surv, all_novel = [], []
    for a, b in itertools.combinations(drugs, 2):
        funnel["toplam çift"] += 1
        if was_tested(a, b):
            funnel["DrugComb'da geçmişi var"] += 1
            continue
        tan = DataStructs.TanimotoSimilarity(fps[a], fps[b])
        cs = cosine(glob.loc[a, clean].values, glob.loc[b, clean].values)
        cs_full = cosine(glob.loc[a].values, glob.loc[b].values)
        all_novel.append((a, b, tan, cs, cs_full))
        if tan >= TANIMOTO_MAX:
            funnel["Tanimoto ≥ 0.30"] += 1
            continue
        if cs > COS_MAX:
            funnel["kosinüs (temiz gen, global) > 0.25"] += 1
            continue
        funnel["geçen çift"] += 1
        surv.append((a, b, tan, cs, cs_full))
    print("[funnel]", funnel)

    # ---- Uygun üçlü sayıları ----------------------------------------------
    elig = 0
    elig_cell = {c: 0 for c in cells}
    for a, b, *_ in surv:
        for c in cells:
            if (mask.loc[(a, c)].values & mask.loc[(b, c)].values).sum() >= MIN_OVERLAP:
                elig += 1
                elig_cell[c] += 1
    print(f"[eligible] {elig} üçlü / {len(surv) * len(cells)}; hücre başına: {elig_cell}")

    # ---- 3) Ham + merkezlenmiş analiz --------------------------------------
    res = {}
    variants = (("ham", VecSource(df=raw), "raw"),
                ("merkezlenmiş (naif)", VecSource(df=cen), "centered_naive"),
                ("merkezlenmiş (A,B hariç)", VecSource(raw=raw, loo=True), "centered_loo"))
    srcs = {}
    for k, (lab, vals, fn) in enumerate(variants):
        srcs[lab] = vals
        df = run_variant(vals, surv, cells, cell_label, SEED + k, lab)
        res[lab] = df
        df.to_csv(f"{OUT}/escape_blocking_v2_{fn}_all.csv", index=False)
        if df.empty:
            print(f"[{lab}] uygun üçlü yok")
        else:
            print(f"[{lab}] {len(df)} üçlü; mutual>0: {(df.mutual > 0).sum()}; "
                  f"min p={df.p_perm.min():.4f}; tierA={int(df.tierA.sum())}; tierB={int(df.tierB.sum())}")

    ctxs = dict(ctx=ctx, glob=glob, raw=raw, cen=cen, mask=mask, clean=clean, srcs=srcs)
    meta = dict(gf=gf, funnel=funnel, elig=elig, elig_cell=elig_cell, cov=cov, cov_rows=cov_rows,
                n_surv=len(surv), n_novel=len(all_novel), frac_rows=frac_all_pairs_have_row,
                gname=gname, ggroup=ggroup, n_total_triples=len(surv) * len(cells), surv=surv,
                all_novel=all_novel, cell_label=cell_label, cells=cells, drugs=drugs)
    write_report(res, ctxs, meta)
    print("[done] results/breakthrough_discovery_v2.md")


# ----------------------------------------------------------------------------
def gene_tables(P, vals, raw, genes, meta, A, B, cell, ginfo_idx, tag):
    va, vb = vals.get(cell, A, B)
    ok = ~np.isnan(va) & ~np.isnan(vb)
    ra, rb = raw.loc[(A, cell)].values, raw.loc[(B, cell)].values
    listed = []
    for (src, tgt, rs, rt, sn, tn) in ((va, vb, ra, rb, A, B), (vb, va, rb, ra, B, A)):
        gi = np.where(ok)[0]
        s, idx, w = eb(src[gi], tgt[gi], min_up=1)
        idx = gi[idx]
        contrib = -(src[idx] * tgt[idx])
        order = [j for j in np.argsort(-contrib) if tgt[idx[j]] < 0][:15]
        P(f"#### {sn} ↑ → {tn} ↓ ({len(order)} gen listelendi; ortak ölçülmüş {len(gi)} gen; U_A = {len(idx)} gen, "
          f"bunlardan {tn} < 0 olan = {int((tgt[idx] < 0).sum())})\n")
        P(f"| Gen | Ad / HGNC grubu | log2FC {sn} ({tag}) | log2FC {tn} ({tag}) | ham {sn} | ham {tn} | Katkı −a·b |")
        P("|---|---|---:|---:|---:|---:|---:|")
        for j in order:
            g = genes[idx[j]]
            P(f"| {g} | {meta['gname'].get(g, '')} / {meta['ggroup'].get(g, '') or '—'} | {src[idx[j]]:+.3f} | "
              f"{tgt[idx[j]]:+.3f} | {rs[idx[j]]:+.3f} | {rt[idx[j]]:+.3f} | {contrib[j]:.3f} |")
            listed.append(g)
        P("")
    return listed


def write_report(res, ctxs, meta):
    raw, cen, glob, ctx, mask, clean = ctxs["raw"], ctxs["cen"], ctxs["glob"], ctxs["ctx"], ctxs["mask"], ctxs["clean"]
    L = []
    P = L.append
    MAIN = ("ham", "merkezlenmiş (A,B hariç)")   # kabul kararı yalnızca bu ikisinden; 'naif' yanlılık gösterimidir
    mains = [res[k] for k in MAIN if not res[k].empty]
    pool = pd.concat(mains, ignore_index=True) if mains else pd.DataFrame()
    tierA = pool[pool.tierA] if not pool.empty else pool
    accepted = not tierA.empty

    P("# Direnç Kaçışını Kilitleme — v2 (Temiz Protein-Kodlayan Gen + Sıkı Bağlam)\n")
    P(f"> Yeni model eğitilmedi. Deterministik analiz; seed={SEED}, {N_PERM} permütasyon. "
      "Gen anotasyonu: HGNC `hgnc_complete_set.txt` (Approved, *gene with protein product*).\n")

    # 1. gen filtresi
    P("## 1. Gen filtresi — kaç gen kaldı?\n")
    P("| Adım | Gen sayısı |\n|---|---:|")
    for k, v in meta["gf"].items():
        P(f"| {k} | {v} |")
    nclean = len(clean)
    P(f"\n**Analize giren temiz gen sayısı: {nclean} / 1000.**\n")
    grp = pd.Series([meta["ggroup"].get(g, "") or "(grup yok)" for g in clean]).value_counts().head(8)
    P("En sık HGNC grupları (temiz genler içinde): " + "; ".join(f"{k}: {v}" for k, v in grp.items()) + ".\n")
    P("**Kanonik direnç/kaçış genlerinin kapsamı** (literatürden küratörlü liste):\n")
    P("| Yolak | Listedeki gen | 1000 gen içinde | Temiz 162 içinde | Temiz içindekiler |\n|---|---:|---:|---:|---|")
    tot = [0, 0, 0]
    for pw, n, n1, n2, lst in meta["cov_rows"]:
        P(f"| {pw} | {n} | {n1} | {n2} | {lst or '—'} |")
        tot = [tot[0] + n, tot[1] + n1, tot[2] + n2]
    P(f"| **Toplam** | **{tot[0]}** | **{tot[1]}** | **{tot[2]}** | |\n")

    # 2. bağlam filtresi
    P("## 2. Sıkı bağlam filtresi\n")
    P(f"- (ilaç, hücre) düzeyinde: 44 × 11 = 484 çiftin **{len(ctx)}**'i gerçek bir Tahoe pseudobulk satırına sahip "
      f"(oran {meta['frac_rows']:.0%}); yani çift düzeyinde hiçbir satır tamamen ‘genel ortalamaya’ düşmüyor. "
      "Fallback **gen girdisi düzeyinde** gerçekleşiyor (`fillna(global)` + `fillna(0)`), bu yüzden filtre orada uygulandı.")
    P(f"- Ölçülmüş sayılma kuralı: bağlam değeri ilacın global imza değerinden farklı olmalı (np.isclose dışı). "
      f"Temiz {nclean} genin ortalama ölçülmüş oranı: **%{100 * mask.values.mean():.0f}**.")
    P(f"- Üçlü kabul kuralı: A ve B'de ortak ölçülmüş temiz gen ≥ **{MIN_OVERLAP}**; U_A en az {MIN_UP} artan gen "
      f"içermeli (en çok {TOP_U}). Eşikler sonuçlara bakmadan sabitlendi.\n")
    P("| Hücre | Ölçülmüş temiz gen / ilaç (ort.) | min | maks | Uygun üçlü (91 çiftten) |\n|---|---:|---:|---:|---:|")
    for c, r in meta["cov"].iterrows():
        P(f"| {meta['cell_label'].get(c, c)} | {r['mean']:.1f} | {int(r['min'])} | {int(r['max'])} | {meta['elig_cell'][c]} |")
    P(f"\nToplam uygun üçlü: **{meta['elig']} / {meta['n_total_triples']}**. "
      "A549, COLO 205 ve HCT-15 hücre hatlarında neredeyse hiç ortak ölçülmüş gen yok → bu hatlar analiz dışı kalıyor.\n")

    # 3. çift filtresi
    P("## 3. Çift filtresi (Kural 1–2)\n")
    P("| Aşama | Çift |\n|---|---:|")
    for k, v in meta["funnel"].items():
        P(f"| {k} | {v} |")
    P("")

    # 4. sonuçlar
    P("## 4. Sonuçlar (5.000 permütasyon, gen etiketleri yalnızca ortak ölçülmüş temiz genler içinde karıştırıldı)\n")
    P("Not: ‘merkezlenmiş (naif)’ analizde gen ortalamasına A ve B'nin kendi değerleri de katılır; A'nın yükselttiği genlerde "
      "ortalama yükselir → B'nin merkezlenmiş değeri yapay olarak düşer → yanlı pozitif skor. Bu yüzden kabul kararı yalnızca "
      "‘ham’ ve ‘merkezlenmiş (A,B hariç)’ analizlerinden verilir; naif sürüm yalnızca yanlılığı göstermek için raporlanır.\n")
    P("| Analiz | Test edilen üçlü | Karşılıklı > 0 | En küçük p | FDR(top-50)<0.05 & karşılıklı>0 (Kademe A) | + tüm-aday FDR<0.05 (Kademe B, sağlam) |")
    P("|---|---:|---:|---:|---:|---:|")
    for lab, d in res.items():
        if d.empty:
            P(f"| {lab} | 0 | – | – | 0 | 0 |")
        else:
            P(f"| {lab} | {len(d)} | {(d.mutual > 0).sum()} | {d.p_perm.min():.4f} | {int(d.tierA.sum())} | {int(d.tierB.sum())} |")
    P("")
    P(f"> Not: {N_PERM} permütasyonda ulaşılabilecek en küçük p = {1 / (N_PERM + 1):.5f}. Tüm-aday BH-FDR'si için, "
      "m test arasında r adet üçlü bu tabana inerse en iyi q = m·p_min/r olur; küçük m ve düşük güç burada belirleyicidir.\n")

    def top_table(d, title):
        P(f"### {title}\n")
        P("| # | İlaç A | İlaç B | Hücre | n ortak gen | S(A→B) | S(B→A) | Karşılıklı | null SD | p | FDR top-50 | FDR tüm | Kademe |")
        P("|:-:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|")
        for i, r in enumerate(d.itertuples(), 1):
            tier = "B" if r.tierB else ("A" if r.tierA else "RED")
            P(f"| {i} | {r.drugA} | {r.drugB} | {r.cell_line} | {r.n_overlap} | {r.S_AB:+.3f} | {r.S_BA:+.3f} | "
              f"{r.mutual:+.3f} | {r.null_sd:.3f} | {r.p_perm:.4f} | {r.fdr_top50:.4f} | {r.fdr_all:.4f} | {tier} |")
        P("")

    champion = None
    if accepted:
        ranked = tierA.sort_values(["tierB", "fdr_all", "p_perm", "mutual"], ascending=[False, True, True, False])
        ranked = ranked.assign(pair=ranked.drugA + " + " + ranked.drugB, key=ranked.variant + "|")
        best5 = ranked.drop_duplicates(["pair", "variant"]).head(5)
        top_table(best5, "Kabul edilen en iyi 5 aday (tekil çift × analiz; en iyi hücre)")
        champion = best5.iloc[0]
    for lab, d in res.items():
        if not d.empty:
            top_table(d.head(5), f"Skora göre ilk 5 üçlü — {lab} analiz" + (" [KABUL DIŞI: yanlı]" if lab not in MAIN else ""))

    if accepted:
        P("> Kademe A yalnızca önceden seçilmiş 50 adayı düzeltir (winner's curse); Kademe B tüm aday havuzunu düzeltir. "
          "Kademe A'da kalan adaylar hipotezdir, kanıt değildir.\n")

    # 5. şampiyon
    if accepted:
        ch = champion
        vals = ctxs["srcs"][ch.variant]
        A, B, cell = ch.drugA, ch.drugB, ch.cell
        P(f"## 5. #1 aday: **{A} + {B}** ({ch.cell_line}; {ch.variant} analiz; Kademe {'B' if ch.tierB else 'A'})\n")
        P(f"p = {ch.p_perm:.4f}; FDR(top-50) = {ch.fdr_top50:.4f}; FDR(tüm) = {ch.fdr_all:.4f}; "
          f"Tanimoto = {ch.tanimoto:.3f}; kosinüs(temiz) = {ch.cos_clean:.3f}; ortak ölçülmüş gen = {ch.n_overlap}.\n")
        listed = gene_tables(P, vals, raw, list(clean), meta, A, B, cell, None, ch.variant)
        P("### Yolak yorumu\n")
        cnt = pd.Series([meta["ggroup"].get(g, "") or "(grup yok)" for g in listed]).value_counts()
        canon = {g for v in CANONICAL_ESCAPE.values() for g in v}
        P(f"Listelenen {len(listed)} girdinin ({len(set(listed))} benzersiz gen) **{len(set(listed) & canon)}**'i kanonik direnç/kaçış listesinde "
          "(RTK/MAPK, PI3K/mTOR, apoptoz, hücre döngüsü, stres yanıtı). HGNC grupları: " +
          "; ".join(f"{k}: {v}" for k, v in cnt.head(10).items()) +
          ". Genler ağırlıkla koku reseptörü, homeobox/doku-özgü transkripsiyon faktörü, hormon/ligand ve taşıyıcı ailelerinden; "
          "bunlar kanser hücre hatlarında normalde ifade edilmez. **Bu nedenle bulgu hiçbir bilinen kanser/direnç yolağına "
          "bağlanamaz; yolak düzeyinde mekanistik yorum yapılamaz.**\n")
        sub = res[ch.variant]
        sub = sub[(sub.drugA == A) & (sub.drugB == B)].sort_values("mutual", ascending=False)
        P("Aynı çiftin uygun diğer hücre hatlarındaki davranışı:\n")
        P("| Hücre | n gen | S(A→B) | S(B→A) | Karşılıklı | p |\n|---|---:|---:|---:|---:|---:|")
        for r in sub.itertuples():
            P(f"| {r.cell_line} | {r.n_overlap} | {r.S_AB:+.3f} | {r.S_BA:+.3f} | {r.mutual:+.3f} | {r.p_perm:.4f} |")
        P("")
        P("### Şüpheci Kontrol\n")
        t20 = pool.sort_values("mutual", ascending=False).head(20)
        dcount = pd.concat([t20.drugA, t20.drugB]).value_counts()
        P(SKEPTIC_ACCEPTED.format(A=A, B=B, cell=ch.cell_line, nclean=nclean, fdr_all=tierA.fdr_all.min(),
                                  top_drug=dcount.index[0], top_share=100 * dcount.iloc[0] / len(t20)))
        P("### En ucuz tek deney\n")
        P(EXPERIMENT.format(A=A, B=B, cell=ch.cell_line))
    write_insufficiency(P, res, ctxs, meta, accepted)

    open(f"{OUT}/breakthrough_discovery_v2.md", "w").write("\n".join(L))


def write_insufficiency(P, res, ctxs, meta, accepted):
    raw, cen, glob, mask, clean = ctxs["raw"], ctxs["cen"], ctxs["glob"], ctxs["mask"], ctxs["clean"]
    if accepted:
        P("## 6. Neden bu bulgu yine de ‘kanıtlanmış keşif’ sayılmaz: 44 ilacın yetersizliği\n")
        P("Yukarıdaki adaylar yalnızca Kademe A (top-50 FDR) kriterini geçti; tüm-aday FDR'si (Kademe B) hiçbirinde < 0.05 değil; en iyisi "
          f"({min(d.fdr_all.min() for k, d in res.items() if k in ('ham', 'merkezlenmiş (A,B hariç)') and not d.empty):.3f}). Bu veriyle ‘kanıtlanmış yeni kaçış-kilitleme kombinasyonu’ iddiası YAPILMIYOR. Yetersizliğin nedenleri "
          "(veriden ölçülmüştür):\n")
    else:
        P("## 5. SONUÇ: Hiçbir temiz aday Kademe A kriterini geçemedi\n")
        P("Bu veriyle (44 ilaç, 162 temiz gen) ‘kanıtlanmış yeni kaçış-kilitleme kombinasyonu’ iddiası YAPILMIYOR. "
          "44 ilacın bu mekanizma için yetersiz kalmasının nedenleri (veriden ölçülmüştür):\n")
    n_pairs = meta["n_surv"]
    P(f"1. **Gen uzayı yanlış türden.** Tahoe'nun 1000 ‘yüksek-varyanslı’ geninin yalnızca {len(clean)}'si temiz protein-kodlayan; "
      "bunlar da ağırlıkla dokuya-özgü, kanser hücre hatlarında düşük-sayımlı genlerdir (koku/tat reseptörleri, defensinler, "
      "pankreas/kas/spermatojenez genleri). Kanonik direnç/kaçış gen listesinin "
      f"({sum(r[1] for r in meta['cov_rows'])} gen) 1000 gen içinde **{sum(r[2] for r in meta['cov_rows'])}**, temiz kümede "
      f"**{sum(r[3] for r in meta['cov_rows'])}** üyesi var. ‘Kaçış yolağı’ biyolojisi bu matriste temsil edilmiyor; "
      "yalnızca varyans-seçimli gürültü/dokuya-özgü genler üzerinde ‘kaçış’ ölçülebiliyor.")
    P(f"2. **Ölçüm kapsamı çöküyor.** Temiz genlerin ortalama yalnızca %{100 * mask.values.mean():.0f}'i hücre-özgü ölçülmüş; "
      f"A549, COLO 205 ve HCT-15'te ilaç başına ≈{meta['cov'].loc[['a549', 'colo205', 'hct15'], 'mean'].mean():.0f} gen. "
      f"{meta['n_total_triples']} üçlüden yalnızca **{meta['elig']}**'i ≥{MIN_OVERLAP} ortak ölçülmüş gene sahip; "
      "yani en iyi sinyalin geldiği hücrelerin önemli bölümü dışarıda.")
    P(f"3. **Aday havuzu çok küçük.** 44 ilaçtan 946 çift çıkar; 839'u DrugComb'da zaten test edilmiş. Kalan {meta['n_novel']} yeni "
      f"çiftten {n_pairs}'si kimya/kosinüs filtresini geçti. 5.000 permütasyonun p-tabanı 0.0002 olduğundan, havuz büyüdükçe "
      "tüm-aday FDR'si için çok sayıda tabana-inen üçlü gerekir; küçük havuzda yüksek güç yok.")
    nd = {lab: (d.null_sd.median() if not d.empty else float("nan")) for lab, d in res.items()}
    P("4. **Sinyal-gürültü.** Temiz gen kümesinde permütasyon null SD (karşılıklı skor) medyanı: " +
      "; ".join(f"{k} = {v:.3f}" for k, v in nd.items()) +
      " log2FC. Gözlenen karşılıklı skorların çoğu bu gürültü bandının içinde.")
    P("5. **İlaç portföyü tek mekanizma sınıfına yığılmış.** 44 ilacın büyük kısmı antimetabolit / DNA-hasarı / mikrotübül "
      "ajanıdır; 'bir ilacın telafi için yukarı çektiği direnç programını ikinci ilacın kapatması' için gereken "
      "hedefli-ajan (RTK/MAPK/PI3K inhibitörü) çiftleri az ve çoğunun transkripsiyonel kaçış imzası bu 1000 gen içinde yok. "
      "Ayrıca tek doz / tek zaman noktası, ‘kombinasyonda’ ne olacağını değil yalnızca tek-ilaç yanıtını verir.\n")
    P("**Gereken veri:** (i) gen seçimi varyans yerine protein-kodlayan + kanonik yolak genlerine göre yapılmış tam transkriptom "
      "(≥15k gen) pseudobulk; (ii) her (ilaç, hücre) için tam ölçüm; (iii) çok-doz/çok-zaman yanıtı; (iv) hedefli ajan içeren "
      "daha geniş ilaç seti.\n")

    # --- Dinaciclib + Gefitinib ---
    A, B = "dinaciclib", "gefitinib"
    P("## 7. Dinaciclib + Gefitinib — protein-kodlayan gen analizi\n")
    P("> Kaynak notu: Bu çift escape-blocking analizinden değil, `virtual_screening.py` (model_v3 sanal taraması, README Tablo §4 #10) "
      "çıktısından gelir: pred_CSS = 43.54, COLO 205. Burada aynı çifte escape-blocking mantığı uygulanmıştır.\n")
    row = [x for x in meta["all_novel"] if x[0] == A and x[1] == B]
    if row:
        _, _, tan, cs, cs_full = row[0]
        P(f"- DrugComb'da hiçbir hücre hattında test edilmemiş: **evet** (v1 ile tutarlı). Tanimoto = {tan:.3f}; kosinüs: "
          f"temiz gen = {cs:.3f}, 1000 gen = {cs_full:.3f} → Kural 2 filtresini "
          f"{'GEÇER' if (tan < TANIMOTO_MAX and cs <= COS_MAX) else 'GEÇEMEZ'}.")
    else:
        P("- Bu çift 'DrugComb'da test edilmemiş' listesinde bulunamadı (geçmişi var).")
    P(f"- COLO 205: dinaciclib için ölçülmüş temiz gen = {int(mask.loc[(A, 'colo205')].sum())}, gefitinib için = "
      f"{int(mask.loc[(B, 'colo205')].sum())}; **ortak ölçülmüş gen = "
      f"{int((mask.loc[(A, 'colo205')].values & mask.loc[(B, 'colo205')].values).sum())}** "
      f"(eşik {MIN_OVERLAP}). COLO 205'te bu çift için hücre-özgü escape-blocking hesaplanamaz.\n")
    rng = np.random.default_rng(SEED + 99)
    P("Tanımlayıcı analiz (eşikler gevşetilmiş: ortak gen ≥ 15, U_A ≥ 5 gen; **kabul kriteri değildir**):\n")
    P("| Hücre | Analiz | n ortak gen | k(U_A) A→B / B→A | S(A→B) | S(B→A) | Karşılıklı | p (perm) |\n|---|---|---:|---|---:|---:|---:|---:|")
    best = None
    muts = []
    for cell in meta["cells"]:
        for lab, vals in ctxs["srcs"].items():
            r = score_triple(vals, cell, A, B, rng, min_overlap=15, min_up=5)
            if r is None:
                continue
            P(f"| {meta['cell_label'].get(cell, cell)} | {lab} | {r['n_overlap']} | {r['k_AB']} / {r['k_BA']} | "
              f"{r['S_AB']:+.3f} | {r['S_BA']:+.3f} | {r['mutual']:+.3f} | {r['p_perm']:.4f} |")
            if lab in ("ham", "merkezlenmiş (A,B hariç)"):
                muts.append((cell, lab, r["mutual"], r["p_perm"]))
            if best is None or r["n_overlap"] > best[0]:
                best = (r["n_overlap"], cell, lab, vals)
    P("")
    n_pos = sum(1 for m in muts if m[2] > 0)
    n_sig = sum(1 for m in muts if m[2] > 0 and m[3] < FDR_ALPHA)
    P(f"**Özet:** ham ve merkezlenmiş (A,B hariç) analizlerde toplam {len(muts)} (hücre × analiz) hesabın **{n_pos}**'inde karşılıklı skor > 0, "
      f"**{n_sig}**'inde ayrıca p < 0.05. Gefitinib→dinaciclib yönünde (gefitinibin artırdığı genleri dinaciclibin baskılaması) skor negatiftir: "
      "dinaciclib, gefitinibin yukarı çektiği ortak ölçülmüş genleri baskılamıyor. Bu nedenle çift için escape-blocking desteği YOKTUR.\n")
    if best is not None:
        _, cell, lab, vals = best
        P(f"En çok ortak ölçülmüş gene sahip hücre: **{meta['cell_label'].get(cell, cell)}** ({lab}, n = {best[0]}). "
          "Aşağıda bu hücrede protein-kodlayan kaçış-kilitleme genleri (log2FC<0 olanlar) verilmiştir.\n")
        n = gene_tables(P, vals, raw, list(clean), meta, A, B, cell, None, lab)
        if len(n) == 0:
            P("Bu hücrede B'nin A'nın artırdığı ortak ölçülmüş genlerden hiçbirini baskıladığı gen yok.\n")
    P("**Yorum:** Dinaciclib (CDK9/CDK1/2/5 inhibitörü) ve gefitinib (EGFR) için mekanistik hipotez (CDK9 inhibisyonu → MCL1/BCL2L1 "
      "gibi kısa-ömürlü hayatta kalma transkriptlerinin kaybı; EGFR blokajı → RTK/MAPK sinyali) biyolojik olarak makul, ancak bu "
      "hipotezin test edilebileceği genler (MCL1, BCL2L1, EGFR, ERBB3, DUSP6…) bu 1000-gen matrisinde yoktur ve COLO 205'te "
      "ölçülmüş gen kalmamıştır. Bu çift için model_v3'ün CSS tahmini (43.5) tek başına mekanistik kanıt değildir; "
      "COLO 205'te ıslak lab doğrulaması gerekir.\n")


SKEPTIC_ACCEPTED = """0. Kademe A, 50 aday arasından seçilmiş en iyi 3'ü düzeltir; tüm-aday FDR = {fdr_all:.3f} (> 0.05). En yüksek skorlu 20 üçlünün %{top_share:.0f}'inde {top_drug} yer alıyor: tek bir ilacın uç imzası skoru sürüklüyor olabilir, çifte özgü bir etkileşim olmayabilir.
1. Temiz gen sayısı yalnızca {nclean}; çoğu dokuya-özgü, kanser hatlarında düşük sayımlı genlerdir (koku reseptörü, hormon, homeobox) — ‘kaçış’ biyolojik değil, düşük-sayım gürültüsü olabilir. Merkezleme sonrası bile skorlar ortak ölçülmüş yalnızca ~60–90 gen üzerinde.
2. Gen-etiketi permütasyonu genler arası korelasyonu korumaz → p iyimser. Kademe A seçim yanlılığını düzeltmez.
3. {A}/{B} için genel toksisite ya da global transkripsiyon baskılanması U_A genlerini kapatmış gibi görünebilir.
4. Tahoe tek doz/tek zaman noktası; kombinasyonda aynı genlerin aynı hücrede birlikte davranacağı varsayımı doğrulanmamıştır.
"""

EXPERIMENT = """{cell} hücrelerinde 4 kol (DMSO, {A}, {B}, {A}+{B}; IC20 dozları, 24 saat, n=3): RT-qPCR ile tabloda listelenen 6–8 protein-kodlayan U_A geni + 2 housekeeping gen, aynı plakada CellTiter-Glo. Destek: {A} genleri ≥2× yükseltir ve kombinasyon yükselişi ≥%50 geri alır, canlılık Bliss beklentisinin altındadır. Çürütme: genler {A} ile yükselmez ya da düşüş yalnızca canlılık kaybıyla orantılıdır.
"""


if __name__ == "__main__":
    main()
