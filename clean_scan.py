import os
import re
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from huggingface_hub import HfFileSystem
from tdc.multi_pred import DrugSyn

os.makedirs("data", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
dec = lambda v: v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else ("" if v is None else str(v))
clean_plate = lambda s: str(s).replace(".0", "").strip()

TARGET_CELLS_MAP = {
    "a549": "A549",
    "panc-1": "PANC-1",
    "htert-hpne": "hTERT-HPNE",
}
CACHE_PATH = "data/plate3_highconf_3lines.parquet"
INDEX_PATH = "data/tahoe_shard_index.csv"

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    ranked = p[order]
    fdr = np.empty(n, dtype=float)
    mv = 1.0
    for i in range(n - 1, -1, -1):
        mv = min(mv, ranked[i] * n / (i + 1))
        fdr[i] = mv
    out = np.empty(n, dtype=float)
    out[order] = np.clip(fdr, 0.0, 1.0)
    return out

# --- AŞAMA 1: 3 HAT İÇİN TÜM PLATE 3 İLAÇLARININ YÜKSEK GÜVENLİ (baseMean>=15) GENLERİNİ ÇEK ---
if os.path.exists(CACHE_PATH):
    print(f"1) Önbellekten yükleniyor: {CACHE_PATH}")
    df_hc = pd.read_parquet(CACHE_PATH)
else:
    idx = pd.read_csv(INDEX_PATH)
    idx_p3 = idx[idx["has_p3"].astype(str).str.lower() == "true"].copy()

    def matches_target(cell_str):
        parts = [x.strip().lower() for x in str(cell_str).split("|")]
        return any(p in TARGET_CELLS_MAP for p in parts)

    sel = idx_p3[idx_p3["cells"].apply(matches_target)].copy()
    shard_paths = sel["path"].drop_duplicates().tolist()
    print(f"1) A549, PANC-1 ve hTERT-HPNE için Plate 3 dosya sayısı: {len(shard_paths)}")

    fs = HfFileSystem()
    COLS = ["Cell_Name_Vevo", "plate", "drug", "gene_name", "baseMean", "log2FoldChange", "stat", "padj"]

    def read_shard(fp):
        for attempt in range(3):
            try:
                with fs.open(fp, "rb") as f:
                    pf = pq.ParquetFile(f)
                    names = pf.schema_arrow.names
                    p_i = names.index("plate")
                    c_i = names.index("Cell_Name_Vevo")
                    parts = []
                    for rg in range(pf.num_row_groups):
                        m = pf.metadata.row_group(rg)
                        ps = m.column(p_i).statistics
                        if ps and ps.has_min_max:
                            pmin, pmax = clean_plate(dec(ps.min)), clean_plate(dec(ps.max))
                            if pmin == pmax and pmin != "3":
                                continue
                        cs = m.column(c_i).statistics
                        if cs and cs.has_min_max:
                            cmin, cmax = dec(cs.min).strip().lower(), dec(cs.max).strip().lower()
                            if cmin == cmax and cmin not in TARGET_CELLS_MAP:
                                continue

                        d = pf.read_row_group(rg, columns=COLS).to_pandas()
                        d["plate_s"] = d["plate"].map(clean_plate)
                        d["cell_l"] = d["Cell_Name_Vevo"].astype(str).str.strip().str.lower()
                        d = d[(d["plate_s"] == "3") & (d["cell_l"].isin(TARGET_CELLS_MAP))].copy()
                        if d.empty:
                            continue
                        for col in ["baseMean", "log2FoldChange", "stat", "padj"]:
                            d[col] = pd.to_numeric(d[col], errors="coerce")
                        d = d[(d["baseMean"] >= 15.0) & d["stat"].notna() & d["log2FoldChange"].notna()].copy()
                        if d.empty:
                            continue
                        d["padj"] = d["padj"].fillna(1.0)
                        d["cell"] = d["cell_l"].map(TARGET_CELLS_MAP)
                        parts.append(d[["cell", "drug", "gene_name", "baseMean", "log2FoldChange", "stat", "padj"]])
                    if not parts:
                        return fp, None
                    return fp, pd.concat(parts, ignore_index=True)
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return fp, None

    t0 = time.time()
    all_parts = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(read_shard, fp) for fp in shard_paths]
        done = 0
        for fut in as_completed(futs):
            done += 1
            fp, res = fut.result()
            el = time.time() - t0
            if res is not None and not res.empty:
                all_parts.append(res)
                cs = ",".join(sorted(res["cell"].unique()))
                nd = res["drug"].nunique()
                nsig = int((res["padj"] < 0.05).sum())
                print(f"   [{el:5.1f}s] ({done:2d}/{len(shard_paths)}) ✓ {cs:12s} | İlaç: {nd:3d} | Anlamlı (padj<0.05) kayıt: {nsig}", flush=True)
            else:
                print(f"   [{el:5.1f}s] ({done:2d}/{len(shard_paths)}) - Eşleşme yok", flush=True)

    if not all_parts:
        raise RuntimeError("Plate 3 yüksek güvenli veri çekilemedi.")

    df_hc = pd.concat(all_parts, ignore_index=True)
    df_hc = df_hc.groupby(["cell", "drug", "gene_name"], as_index=False).agg(
        baseMean=("baseMean", "mean"),
        lfc=("log2FoldChange", "mean"),
        stat=("stat", "mean"),
        padj=("padj", "min"),
    )
    df_hc.to_parquet(CACHE_PATH, index=False)
    print(f"   Kalıcı önbellek kaydedildi: {CACHE_PATH} ({len(df_hc):,} yüksek güvenli kayıt)")

print("\n2) Hücre hattı özetleri (Plate 3 — 5.0 µM, baseMean >= 15):")
for c in ["PANC-1", "A549", "hTERT-HPNE"]:
    sub = df_hc[df_hc["cell"] == c]
    if sub.empty:
        print(f"   {c:12s}: VERİ YOK")
    else:
        nsig_g = sub[sub["padj"] < 0.05]["gene_name"].nunique()
        print(f"   {c:12s}: {sub['drug'].nunique():3d} ilaç | {sub['gene_name'].nunique():5d} yüksek ifadeli gen | padj<0.05 olan: {nsig_g:5d} gen")

# --- AŞAMA 2: DRUGCOMB SIFIR GEÇMİŞ FİLTRESİ ---
print("\n3) DrugComb geçmişi yükleniyor...")
dc = DrugSyn(name="DrugComb").get_data()
tested_pairs = {tuple(sorted((norm(d1), norm(d2)))) for d1, d2 in zip(dc["Drug1_ID"], dc["Drug2_ID"])}

# --- AŞAMA 3: YÜKSEK GÜVENLİ (padj<0.05, Wald stat) SIRALI TUZAK MOTORU ---
def build_cell_matrices(cell_name, gene_universe=None):
    sub = df_hc[df_hc["cell"] == cell_name]
    if sub.empty:
        return None
    if gene_universe is None:
        # En az 2 ilaçta padj < 0.05 ve |lfc| >= 0.5 veren tüm gerçek sinyal genleri
        sig_counts = sub[(sub["padj"] < 0.05) & (sub["lfc"].abs() >= 0.5)].groupby("gene_name")["drug"].nunique()
        gene_universe = sig_counts[sig_counts >= 2].index.tolist()
        if len(gene_universe) > 2500:
            # En yüksek sinyal varyansına sahip 2500 gen
            top_g = sub[sub["gene_name"].isin(gene_universe)].groupby("gene_name")["stat"].std().nlargest(2500).index.tolist()
            gene_universe = top_g
    sub_u = sub[sub["gene_name"].isin(gene_universe)]
    stat_m = sub_u.pivot(index="drug", columns="gene_name", values="stat").reindex(columns=gene_universe).fillna(0.0).clip(-15.0, 15.0)
    lfc_m = sub_u.pivot(index="drug", columns="gene_name", values="lfc").reindex(columns=gene_universe).fillna(0.0)
    padj_m = sub_u.pivot(index="drug", columns="gene_name", values="padj").reindex(columns=gene_universe).fillna(1.0)
    bm_m = sub_u.pivot(index="drug", columns="gene_name", values="baseMean").reindex(columns=gene_universe).fillna(0.0)
    return stat_m, lfc_m, padj_m, bm_m, gene_universe

def eval_directed(sa, la, pa, sb, lb, pb):
    """Gerçek kaçış genleri (padj<0.05, lfc>=0.5, stat>=2.5) üzerinde B'nin seçici kapatma gücü."""
    opened = (pa < 0.05) & (la >= 0.5) & (sa >= 2.5)
    n_open = int(np.sum(opened))
    if n_open < 5:
        return 0.0, 0, 0, 0.0, 0.0
    closed = opened & (pb < 0.05) & (lb <= -0.35) & (sb <= -2.0)
    n_closed = int(np.sum(closed))
    # Kapatma gücü (Wald Z çarpımı, sadece açılan genlerde)
    trap_z = -float(np.mean(sa[opened] * sb[opened]))
    # Özgüllük: B, A'nın açtığı genleri diğer genlerden ne kadar daha sert bastırıyor?
    other = ~opened
    spec = (-float(np.mean(sb[opened]))) - (-float(np.mean(sb[other])))
    closure_pct = 100.0 * n_closed / n_open
    return trap_z, n_open, n_closed, closure_pct, spec

def scan_cancer_vs_healthy(cancer_cell, healthy_cell="hTERT-HPNE"):
    c_pack = build_cell_matrices(cancer_cell)
    if c_pack is None:
        return pd.DataFrame(), None, None
    c_stat, c_lfc, c_padj, c_bm, g_univ = c_pack
    h_pack = build_cell_matrices(healthy_cell, gene_universe=g_univ)
    h_stat, h_lfc, h_padj, h_bm = (h_pack[0], h_pack[1], h_pack[2], h_pack[3]) if h_pack else (None, None, None, None)

    drugs = sorted(c_stat.index.tolist())
    # Hız için numpy dizilerine çevir
    S = {d: c_stat.loc[d].values for d in drugs}
    L = {d: c_lfc.loc[d].values for d in drugs}
    P = {d: c_padj.loc[d].values for d in drugs}

    # Önceden açılan gen maskelerini hesapla
    valid_primers = [d for d in drugs if int(np.sum((P[d] < 0.05) & (L[d] >= 0.5) & (S[d] >= 2.5))) >= 8]
    print(f"\n4) [{cancer_cell}] taranıyor: {len(drugs)} ilaç ({len(valid_primers)} güçlü primer) x {len(g_univ)} doğrulanmış gen (padj<0.05)...")

    rows = []
    for da in valid_primers:
        na = norm(da)
        sa, la, pa = S[da], L[da], P[da]
        for db in drugs:
            nb = norm(db)
            if na == nb or tuple(sorted((na, nb))) in tested_pairs:
                continue
            sb, lb, pb = S[db], L[db], P[db]

            # İki yönlü ölçüm
            t_ab, n_op_ab, n_cl_ab, cl_pct, spec_ab = eval_directed(sa, la, pa, sb, lb, pb)
            if n_cl_ab < 5 or t_ab < 5.0 or spec_ab < 1.0:
                continue
            t_ba, _, n_cl_ba, _, _ = eval_directed(sb, lb, pb, sa, la, pa)
            asym = t_ab - t_ba

            # Sağlıklı dokuda (hTERT-HPNE) aynı 5.0 uM dozda ne oluyor?
            h_trap, h_op, h_cl, h_spec = np.nan, 0, 0, np.nan
            if h_stat is not None and da in h_stat.index and db in h_stat.index:
                h_trap, h_op, h_cl, _, h_spec = eval_directed(
                    h_stat.loc[da].values, h_lfc.loc[da].values, h_padj.loc[da].values,
                    h_stat.loc[db].values, h_lfc.loc[db].values, h_padj.loc[db].values,
                )

            # Genel zehir cezası (B tek başına sağlıklı dokuda aşırı yıkım yapıyorsa düşür)
            h_disrupt_b = float(np.mean(np.abs(h_stat.loc[db].values))) if (h_stat is not None and db in h_stat.index) else 0.0
            sel_gap = (t_ab - max(0.0, h_trap)) if not np.isnan(h_trap) else t_ab
            # Bileşik keşif skoru: güç x özgüllük x kanser-sağlıklı seçicilik
            ti_score = (sel_gap * np.log1p(n_cl_ab) * min(spec_ab, 6.0)) / (1.0 + 0.5 * h_disrupt_b)

            rows.append({
                "cell": cancer_cell,
                "primer_A": da,
                "finisher_B": db,
                "trap_Z_cancer": t_ab,
                "trap_Z_rev": t_ba,
                "asymmetry": asym,
                "specificity": spec_ab,
                "open_genes": n_op_ab,
                "closed_sig_genes": n_cl_ab,
                "closure_pct": cl_pct,
                "trap_Z_healthy": h_trap,
                "healthy_closed": h_cl,
                "healthy_disrupt_B": h_disrupt_b,
                "selectivity_gap": sel_gap,
                "discovery_score": ti_score,
            })

    res_df = pd.DataFrame(rows)
    if res_df.empty:
        return res_df, c_pack, h_pack

    res_df = res_df.sort_values("discovery_score", ascending=False).reset_index(drop=True)
    # İlk 25 aday için 2.000 permütasyon FDR testi
    rng = np.random.default_rng(42)
    N_PERM = 2000
    top = res_df.head(25).copy()
    pvals = []
    for _, r in top.iterrows():
        sa, la, pa = S[r["primer_A"]], L[r["primer_A"]], P[r["primer_A"]]
        sb = S[r["finisher_B"]]
        opened = (pa < 0.05) & (la >= 0.5) & (sa >= 2.5)
        obs = r["trap_Z_cancer"]
        hits = 0
        for _ in range(N_PERM):
            perm_b = rng.permutation(sb)
            if -float(np.mean(sa[opened] * perm_b[opened])) >= obs:
                hits += 1
        pvals.append((hits + 1) / (N_PERM + 1))
    top["fdr"] = bh_fdr(pvals)
    return top, c_pack, h_pack

top_panc, pack_panc, pack_hpne_p = scan_cancer_vs_healthy("PANC-1", "hTERT-HPNE")
top_a549, pack_a549, pack_hpne_a = scan_cancer_vs_healthy("A549", "hTERT-HPNE")

all_top = pd.concat([d for d in [top_panc, top_a549] if not d.empty], ignore_index=True)
if all_top.empty:
    raise RuntimeError("Sıkı istatistiksel eşikten (padj<0.05, baseMean>=15) geçen aday bulunamadı.")

all_top.to_csv("results/highconf_plate3_traps.csv", index=False)

# --- EKRAN ÇIKTISI VE KANIT TABLOLARI ---
show_cols = [
    "primer_A", "finisher_B", "trap_Z_cancer", "asymmetry", "specificity",
    "closed_sig_genes", "open_genes", "trap_Z_healthy", "healthy_closed", "fdr"
]

md = ["# Sıfır-Gürültülü (padj < 0.05, baseMean >= 15) Plate 3 Sıralı Tuzak Keşif Raporu\n"]
md.append("- **Metrik:** DESeq2 Wald `stat` (Z-skoru) | **Doz:** Eşit `5.0 µM` (`Plate 3`) | **Sağlıklı Kontrol:** `hTERT-HPNE` | **DrugComb Geçmişi:** Sıfır\n")

for label, tdf, cpack, hpack in [
    ("PANC-1 (Pankreas Kanseri) vs hTERT-HPNE (Sağlıklı Pankreas)", top_panc, pack_panc, pack_hpne_p),
    ("A549 (Akciğer Kanseri) vs hTERT-HPNE (Sağlıklı Doku)", top_a549, pack_a549, pack_hpne_a),
]:
    print(f"\n================ {label} ================")
    if tdf.empty:
        print("Aday bulunamadı.")
        continue
    print(tdf[show_cols].head(10).round(3).to_string(index=False))

    champ = tdf.iloc[0]
    da, db = champ["primer_A"], champ["finisher_B"]
    c_stat, c_lfc, c_padj, c_bm, _ = cpack
    h_stat, h_lfc, h_padj, h_bm = (hpack[0], hpack[1], hpack[2], hpack[3]) if hpack else (None, None, None, None)

    # Şampiyonun DOĞRULANMIŞ (padj<0.05, baseMean>=15) gen dökümü
    gdf = pd.DataFrame({
        "baseMean": c_bm.loc[da],
        "A_lfc": c_lfc.loc[da], "A_stat": c_stat.loc[da], "A_padj": c_padj.loc[da],
        "B_lfc": c_lfc.loc[db], "B_stat": c_stat.loc[db], "B_padj": c_padj.loc[db],
    })
    if h_stat is not None and da in h_stat.index and db in h_stat.index:
        gdf["HPNE_A_stat"] = h_stat.loc[da]
        gdf["HPNE_B_stat"] = h_stat.loc[db]
    gdf["impact"] = -gdf["A_stat"] * gdf["B_stat"]
    gdf = gdf[(gdf["A_padj"] < 0.05) & (gdf["A_lfc"] >= 0.5) & (gdf["B_padj"] < 0.05) & (gdf["B_lfc"] <= -0.35)].sort_values("impact", ascending=False)

    print(f"\n>>> ŞAMPİYON ({champ['cell']}): [{da}] -> [{db}] | Kanser TrapZ={champ['trap_Z_cancer']:.2f} vs Sağlıklı TrapZ={champ['trap_Z_healthy']:.2f} | Kapanan Kesin Gen: {int(champ['closed_sig_genes'])}/{int(champ['open_genes'])} | FDR={champ['fdr']:.4f}")
    print("    Doğrulanmış Top 10 Kaçış Geni (Hepsi baseMean>=15 & padj<0.05):")
    disp = gdf.head(10).copy()
    disp["A_padj"] = disp["A_padj"].map(lambda x: f"{x:.1e}")
    disp["B_padj"] = disp["B_padj"].map(lambda x: f"{x:.1e}")
    cols_g = [c for c in ["baseMean", "A_lfc", "A_stat", "A_padj", "B_lfc", "B_stat", "B_padj", "HPNE_A_stat", "HPNE_B_stat"] if c in disp.columns]
    print(disp[cols_g].round(2).to_string())

    md.append(f"## {label}\n")
    md.append("| Primer (A) | Finisher (B) | Kanser Z-Skor | Asimetri | Özgüllük | Kapanan Kesin Gen | Sağlıklı (HPNE) Z | Sağlıklı Kapanan | FDR |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in tdf.head(10).iterrows():
        md.append(f"| {r['primer_A']} | {r['finisher_B']} | {r['trap_Z_cancer']:.2f} | {r['asymmetry']:+.2f} | +{r['specificity']:.2f} | {int(r['closed_sig_genes'])}/{int(r['open_genes'])} | {r['trap_Z_healthy']:.2f} | {int(r['healthy_closed'])} | {r['fdr']:.4f} |")
    md.append("")

# Ortak (hem PANC-1 hem A549) çalışan yüksek güvenli çift var mı?
if not top_panc.empty and not top_a549.empty:
    common = pd.merge(
        top_panc[["primer_A", "finisher_B", "trap_Z_cancer", "closed_sig_genes", "trap_Z_healthy"]],
        top_a549[["primer_A", "finisher_B", "trap_Z_cancer", "closed_sig_genes"]],
        on=["primer_A", "finisher_B"], suffixes=("_PANC1", "_A549")
    )
    print(f"\n>>> HEM PANC-1 HEM A549'DA DOĞRULANAN EVRENSEL ÇİFT SAYISI: {len(common)}")
    if not common.empty:
        print(common.round(2).to_string(index=False))

# --- AŞAMA 4: YAYIN KALİTESİNDE SEÇİCİLİK VE GEN KANIT GRAFİĞİ ---
fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8))

# Sol panel: Kanser Z-Tuzak vs Sağlıklı hTERT-HPNE Z-Tuzak
ax1 = axes[0]
for cname, color, marker in [("PANC-1", "#dc2626", "o"), ("A549", "#2563eb", "^")]:
    sub = all_top[all_top["cell"] == cname].dropna(subset=["trap_Z_healthy"])
    if not sub.empty:
        ax1.scatter(sub["trap_Z_healthy"], sub["trap_Z_cancer"], s=25 + 4 * sub["closed_sig_genes"],
                    c=color, alpha=0.82, marker=marker, edgecolors="#111827", linewidths=0.6, label=f"{cname} (Top 25)")
        for _, r in sub.head(3).iterrows():
            ax1.annotate(f"{r['primer_A']} → {r['finisher_B']}", (r["trap_Z_healthy"], r["trap_Z_cancer"]),
                         xytext=(6, 4), textcoords="offset points", fontsize=7.5, fontweight="bold", color=color)

lim_max = max(float(all_top["trap_Z_cancer"].max()), float(all_top["trap_Z_healthy"].fillna(0).max())) * 1.1
ax1.plot([0, lim_max], [0, lim_max], linestyle="--", color="#6b7280", linewidth=1.1, label="Eşit Etki (Seçicilik Yok)")
ax1.fill_between([0, lim_max], [0, lim_max], [lim_max, lim_max], color="#dcfce7", alpha=0.35, label="Kanser-Seçici Güvenli Bölge")
ax1.set_xlim(-2, lim_max * 0.85)
ax1.set_ylim(0, lim_max)
ax1.set_xlabel("Sağlıklı İnsan Dokusu (hTERT-HPNE, 5.0 µM) Tuzak Z-Skoru", fontsize=9.5)
ax1.set_ylabel("Kanser Hücresi (PANC-1 / A549, 5.0 µM) Tuzak Z-Skoru", fontsize=9.5)
ax1.set_title("Sıfır-Gürültülü (padj<0.05) Terapötik Seçicilik Haritası", fontsize=10.8, fontweight="bold")
ax1.legend(loc="lower right", fontsize=8)
ax1.grid(linestyle=":", alpha=0.5)

# Sağ panel: PANC-1 (organ-eşli) şampiyonunun gen bazında Kanser vs Sağlıklı karşılaştırması
ax2 = axes[1]
plot_src = top_panc if not top_panc.empty else top_a549
plot_cpack = pack_panc if not top_panc.empty else pack_a549
plot_hpack = pack_hpne_p if not top_panc.empty else pack_hpne_a
ch = plot_src.iloc[0]
da, db = ch["primer_A"], ch["finisher_B"]
c_stat, c_lfc, c_padj, c_bm, _ = plot_cpack
gdf2 = pd.DataFrame({
    "A_stat": c_stat.loc[da], "B_stat": c_stat.loc[db],
    "A_lfc": c_lfc.loc[da], "B_lfc": c_lfc.loc[db],
    "A_padj": c_padj.loc[da], "B_padj": c_padj.loc[db],
    "bm": c_bm.loc[da],
})
gdf2["impact"] = -gdf2["A_stat"] * gdf2["B_stat"]
gdf2 = gdf2[(gdf2["A_padj"] < 0.05) & (gdf2["A_lfc"] >= 0.5) & (gdf2["B_padj"] < 0.05) & (gdf2["B_lfc"] <= -0.35)].sort_values("impact", ascending=False).head(10).iloc[::-1]

y = np.arange(len(gdf2))
ax2.barh(y, gdf2["A_stat"], height=0.62, color="#dc2626", alpha=0.88, label=f"{ch['cell']}: {da} açıyor (padj<0.05)")
ax2.barh(y, gdf2["B_stat"], height=0.62, color="#2563eb", alpha=0.88, label=f"{ch['cell']}: {db} kapatıyor (padj<0.05)")
if plot_hpack is not None and da in plot_hpack[0].index and db in plot_hpack[0].index:
    hs_a = plot_hpack[0].loc[da].reindex(gdf2.index).fillna(0.0)
    hs_b = plot_hpack[0].loc[db].reindex(gdf2.index).fillna(0.0)
    ax2.scatter(hs_a, y + 0.14, color="#0f766e", marker="D", s=28, zorder=5, label="Sağlıklı HPNE (A etkisi)")
    ax2.scatter(hs_b, y - 0.14, color="#14b8a6", marker="s", s=28, zorder=5, label="Sağlıklı HPNE (B etkisi)")

ax2.axvline(0, color="#111827", linewidth=1.0)
ax2.set_yticks(y)
ax2.set_yticklabels([f"{g} (bm={int(bm)})" for g, bm in zip(gdf2.index, gdf2["bm"])], fontsize=8.3)
ax2.set_xlabel("DESeq2 Wald Z-Skoru (stat = log2FC / lfcSE)", fontsize=9.5)
ax2.set_title(f"Organ-Eşli Şampiyon ({ch['cell']}): {da} → {db}", fontsize=10.8, fontweight="bold")
ax2.legend(loc="lower right", fontsize=7.5)
ax2.grid(axis="x", linestyle=":", alpha=0.5)

plt.tight_layout()
fig_path = "results/figures/highconf_selectivity_discovery.png"
plt.savefig(fig_path)
plt.close()

md.append(f"![Yüksek Güvenli Seçicilik Keşfi](figures/highconf_selectivity_discovery.png)\n")
with open("results/highconf_plate3_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")

print(f"\nRapor ve grafik kaydedildi: {fig_path}")
subprocess.run(["open", fig_path], check=False)