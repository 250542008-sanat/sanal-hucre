import os
import re
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tdc.multi_pred import DrugSyn

os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

# 1) Önce bir önceki grafikteki "hTERT-HPNE ≈ 0" (sol kenar) şampiyonlarını göster
if os.path.exists("results/highconf_plate3_traps.csv"):
    prev = pd.read_csv("results/highconf_plate3_traps.csv")
    clean_hpne = prev[prev["trap_Z_healthy"] <= 10.0].sort_values("trap_Z_cancer", ascending=False)
    print("================ ÖNCEKİ GRAFİKTEKİ SOL KENAR (HPNE <= 10) ADAYLARI ================")
    print(clean_hpne[["cell", "primer_A", "finisher_B", "trap_Z_cancer", "trap_Z_healthy", "closed_sig_genes", "fdr"]].head(10).round(2).to_string(index=False))

# 2) Ribozomal, mitokondriyal ve housekeeping gen filtresi
HK_REGEX = re.compile(r"^(RPL|RPS|MRPL|MRPS|MT-|MALAT1|NEAT1|EEF1|EEF2|TPT1|FTL|FTH1|ACTB|ACTG1|GAPDH|TMSB|HSP90|HSPA|UBA52|FAU|B2M)")

print("\n1) Diskteki yüksek güvenli Plate 3 verisi yükleniyor ve ribozom/housekeeping temizleniyor...")
df_hc = pd.read_parquet("data/plate3_highconf_3lines.parquet")
n_before = df_hc["gene_name"].nunique()
df_sig = df_hc[~df_hc["gene_name"].astype(str).str.match(HK_REGEX)].copy()
n_after = df_sig["gene_name"].nunique()
print(f"   Gen evreni: {n_before:,} -> {n_after:,} ({n_before - n_after} ribozom/mitokondri/housekeeping geni elendi)")

print("2) DrugComb sıfır-geçmiş filtresi yükleniyor...")
dc = DrugSyn(name="DrugComb").get_data()
tested_pairs = {tuple(sorted((norm(d1), norm(d2)))) for d1, d2 in zip(dc["Drug1_ID"], dc["Drug2_ID"])}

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

def build_matrices(cell_name, gene_universe=None):
    sub = df_sig[df_sig["cell"] == cell_name]
    if sub.empty:
        return None
    if gene_universe is None:
        # En az 2 ilaçta padj < 0.05 ve |lfc| >= 0.5 veren gerçek sinyal genleri
        sig_c = sub[(sub["padj"] < 0.05) & (sub["lfc"].abs() >= 0.5)].groupby("gene_name")["drug"].nunique()
        gene_universe = sig_c[sig_c >= 2].index.tolist()
        if len(gene_universe) > 2500:
            gene_universe = sub[sub["gene_name"].isin(gene_universe)].groupby("gene_name")["lfc"].std().nlargest(2500).index.tolist()
    sub_u = sub[sub["gene_name"].isin(gene_universe)]
    lfc_m = sub_u.pivot(index="drug", columns="gene_name", values="lfc").reindex(columns=gene_universe).fillna(0.0).clip(-6.0, 6.0)
    padj_m = sub_u.pivot(index="drug", columns="gene_name", values="padj").reindex(columns=gene_universe).fillna(1.0)
    bm_m = sub_u.pivot(index="drug", columns="gene_name", values="baseMean").reindex(columns=gene_universe).fillna(0.0)
    return lfc_m, padj_m, bm_m, gene_universe

def eval_lfc_trap(la, pa, lb, pb):
    """Gerçek sinyal genleri (padj<0.05, lfc>=0.5) üzerinde hücre-sayısından bağımsız LFC tuzak gücü."""
    opened = (pa < 0.05) & (la >= 0.5)
    n_open = int(np.sum(opened))
    if n_open < 6:
        return 0.0, 0, 0, 0.0, 0.0
    closed = opened & (pb < 0.05) & (lb <= -0.35)
    n_closed = int(np.sum(closed))
    trap_lfc = -float(np.mean(la[opened] * lb[opened]))
    other = ~opened
    spec_lfc = (-float(np.mean(lb[opened]))) - (-float(np.mean(lb[other])))
    cl_pct = 100.0 * n_closed / n_open
    return trap_lfc, n_open, n_closed, cl_pct, spec_lfc

def scan_cell(cancer_cell, healthy_cell="hTERT-HPNE"):
    c_pack = build_matrices(cancer_cell)
    if c_pack is None:
        return pd.DataFrame(), None, None
    c_lfc, c_padj, c_bm, g_univ = c_pack
    h_pack = build_matrices(healthy_cell, gene_universe=g_univ)
    h_lfc, h_padj = (h_pack[0], h_pack[1]) if h_pack else (None, None)

    drugs = sorted(c_lfc.index.tolist())
    L = {d: c_lfc.loc[d].values for d in drugs}
    P = {d: c_padj.loc[d].values for d in drugs}
    valid_primers = [d for d in drugs if int(np.sum((P[d] < 0.05) & (L[d] >= 0.5))) >= 8]
    print(f"3) [{cancer_cell}] ribozomsuz sinyal taraması: {len(drugs)} ilaç ({len(valid_primers)} primer) x {len(g_univ)} sinyal geni...")

    rows = []
    for da in valid_primers:
        na = norm(da)
        la, pa = L[da], P[da]
        opened_c = (pa < 0.05) & (la >= 0.5)
        for db in drugs:
            nb = norm(db)
            if na == nb or tuple(sorted((na, nb))) in tested_pairs:
                continue
            lb, pb = L[db], P[db]
            t_ab, n_op, n_cl, cl_pct, spec = eval_lfc_trap(la, pa, lb, pb)
            if n_cl < 5 or t_ab < 0.35 or spec < 0.20:
                continue
            t_ba, _, _, _, _ = eval_lfc_trap(lb, pb, la, pa)
            asym = t_ab - t_ba

            # Sağlıklı hTERT-HPNE üzerinde hem kendi tuzağı hem kanser genlerindeki etkisi
            h_own, h_same_genes, h_cl = np.nan, np.nan, 0
            if h_lfc is not None and da in h_lfc.index and db in h_lfc.index:
                hla, hpa = h_lfc.loc[da].values, h_padj.loc[da].values
                hlb, hpb = h_lfc.loc[db].values, h_padj.loc[db].values
                h_own, _, h_cl, _, _ = eval_lfc_trap(hla, hpa, hlb, hpb)
                h_same_genes = -float(np.mean(hla[opened_c] * hlb[opened_c]))

            h_pen = max(0.0, h_own if not np.isnan(h_own) else 0.0, h_same_genes if not np.isnan(h_same_genes) else 0.0)
            sel_ratio = t_ab / (h_pen + 0.10)
            # Gerçek seçici keşif skoru: güçlü etki x özgüllük x yüksek sağlıklı koruma
            score = (t_ab * spec * np.log1p(n_cl)) / (1.0 + 3.0 * h_pen)

            rows.append({
                "cell": cancer_cell,
                "primer_A": da,
                "finisher_B": db,
                "trap_LFC_cancer": t_ab,
                "trap_LFC_rev": t_ba,
                "asymmetry": asym,
                "specificity": spec,
                "closed_sig": n_cl,
                "open_sig": n_op,
                "closure_pct": cl_pct,
                "hpne_own_trap": h_own,
                "hpne_same_genes": h_same_genes,
                "hpne_closed": h_cl,
                "sel_ratio": sel_ratio,
                "clean_score": score,
            })

    res = pd.DataFrame(rows)
    if res.empty:
        return res, c_pack, h_pack
    res = res.sort_values("clean_score", ascending=False).reset_index(drop=True)

    # Top 25 için 2.000 permütasyon FDR
    rng = np.random.default_rng(42)
    N_PERM = 2000
    top = res.head(25).copy()
    pvals = []
    for _, r in top.iterrows():
        la, pa = L[r["primer_A"]], P[r["primer_A"]]
        lb = L[r["finisher_B"]]
        opened = (pa < 0.05) & (la >= 0.5)
        obs = r["trap_LFC_cancer"]
        hits = 0
        for _ in range(N_PERM):
            perm_b = rng.permutation(lb)
            if -float(np.mean(la[opened] * perm_b[opened])) >= obs:
                hits += 1
        pvals.append((hits + 1) / (N_PERM + 1))
    top["fdr"] = bh_fdr(pvals)
    return top, c_pack, h_pack

top_panc, pack_panc, pack_hpne_p = scan_cell("PANC-1")
top_a549, pack_a549, pack_hpne_a = scan_cell("A549")

all_top = pd.concat([d for d in [top_panc, top_a549] if not d.empty], ignore_index=True)
if all_top.empty:
    raise RuntimeError("Ribozomsuz sinyal eşiğinden geçen aday bulunamadı.")
all_top.to_csv("results/clean_signaling_traps.csv", index=False)

cols = ["primer_A", "finisher_B", "trap_LFC_cancer", "asymmetry", "specificity", "closed_sig", "open_sig", "hpne_own_trap", "hpne_same_genes", "sel_ratio", "fdr"]
md = ["# Ribozomsuz & Etki-Büyüklüğü (LFC) Bazlı Kanser-Seçici Sinyal Tuzağı Raporu (Plate 3, 5.0 µM)\n"]

for title, tdf, cpack, hpack in [
    ("PANC-1 (Pankreas Kanseri) vs hTERT-HPNE (Sağlıklı Pankreas)", top_panc, pack_panc, pack_hpne_p),
    ("A549 (Akciğer Kanseri) vs hTERT-HPNE (Sağlıklı Doku)", top_a549, pack_a549, pack_hpne_a),
]:
    print(f"\n================ {title} (RİBOZOMSUZ SİNYAL) ================")
    if tdf.empty:
        print("Aday bulunamadı.")
        continue
    print(tdf[cols].head(10).round(3).to_string(index=False))

    ch = tdf.iloc[0]
    da, db = ch["primer_A"], ch["finisher_B"]
    c_lfc, c_padj, c_bm, _ = cpack
    h_lfc = hpack[0] if hpack else None

    gdf = pd.DataFrame({
        "baseMean": c_bm.loc[da],
        "A_lfc": c_lfc.loc[da], "A_padj": c_padj.loc[da],
        "B_lfc": c_lfc.loc[db], "B_padj": c_padj.loc[db],
    })
    if h_lfc is not None and da in h_lfc.index and db in h_lfc.index:
        gdf["HPNE_A_lfc"] = h_lfc.loc[da]
        gdf["HPNE_B_lfc"] = h_lfc.loc[db]
    gdf["impact"] = -gdf["A_lfc"] * gdf["B_lfc"]
    gdf = gdf[(gdf["A_padj"] < 0.05) & (gdf["A_lfc"] >= 0.5) & (gdf["B_padj"] < 0.05) & (gdf["B_lfc"] <= -0.35)].sort_values("impact", ascending=False)

    print(f"\n>>> RİBOZOMSUZ ŞAMPİYON ({ch['cell']}): [{da}] -> [{db}] | Kanser LFC-Tuzak={ch['trap_LFC_cancer']:.2f} vs Sağlıklı HPNE={ch['hpne_own_trap']:.2f} (Aynı genlerde HPNE={ch['hpne_same_genes']:.2f}) | Seçicilik: {ch['sel_ratio']:.1f}x | FDR={ch['fdr']:.4f}")
    disp = gdf.head(12).copy()
    disp["A_padj"] = disp["A_padj"].map(lambda x: f"{x:.1e}")
    disp["B_padj"] = disp["B_padj"].map(lambda x: f"{x:.1e}")
    print(disp.drop(columns=["impact"]).round(2).to_string())

    md.append(f"## {title}\n")
    md.append("| Primer (A) | Finisher (B) | Kanser LFC-Tuzak | Asimetri | Özgüllük | Kapanan Kesin Gen | HPNE Tuzak | HPNE Aynı Gen | Seçicilik | FDR |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in tdf.head(10).iterrows():
        md.append(f"| {r['primer_A']} | {r['finisher_B']} | {r['trap_LFC_cancer']:.2f} | {r['asymmetry']:+.2f} | +{r['specificity']:.2f} | {int(r['closed_sig'])}/{int(r['open_sig'])} | {r['hpne_own_trap']:.2f} | {r['hpne_same_genes']:.2f} | {r['sel_ratio']:.1f}x | {r['fdr']:.4f} |")
    md.append("")

# Çapraz-kanser ortak şampiyon kontrolü
if not top_panc.empty and not top_a549.empty:
    common = pd.merge(
        top_panc[["primer_A", "finisher_B", "trap_LFC_cancer", "closed_sig", "hpne_own_trap", "sel_ratio"]],
        top_a549[["primer_A", "finisher_B", "trap_LFC_cancer", "closed_sig"]],
        on=["primer_A", "finisher_B"], suffixes=("_PANC1", "_A549")
    )
    print(f"\n>>> RİBOZOMSUZ HEM PANC-1 HEM A549 ORTAK ŞAMPİYON SAYISI: {len(common)}")
    if not common.empty:
        print(common.round(2).to_string(index=False))

# Yayın Kalitesinde Temiz Sinyal Grafiği
fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.8))

ax1 = axes[0]
for cname, color, marker in [("PANC-1", "#dc2626", "o"), ("A549", "#2563eb", "^")]:
    sub = all_top[all_top["cell"] == cname].dropna(subset=["hpne_own_trap"])
    if not sub.empty:
        x_val = np.maximum(sub["hpne_own_trap"], sub["hpne_same_genes"].fillna(0.0))
        ax1.scatter(x_val, sub["trap_LFC_cancer"], s=35 + 4 * sub["closed_sig"],
                    c=color, alpha=0.82, marker=marker, edgecolors="#111827", linewidths=0.6, label=f"{cname} (Top 25)")
        for _, r in sub.head(3).iterrows():
            xv = max(r["hpne_own_trap"], r["hpne_same_genes"] if pd.notna(r["hpne_same_genes"]) else 0.0)
            ax1.annotate(f"{r['primer_A']} → {r['finisher_B']}", (xv, r["trap_LFC_cancer"]),
                         xytext=(6, 4), textcoords="offset points", fontsize=7.6, fontweight="bold", color=color)

lim = max(float(all_top["trap_LFC_cancer"].max()), 1.5) * 1.15
ax1.plot([-0.2, lim], [-0.2, lim], linestyle="--", color="#6b7280", linewidth=1.1, label="Eşit Etki (Seçicilik Yok)")
ax1.axvline(0.25, color="#0f766e", linestyle=":", linewidth=1.3, label="Sağlıklı Güvenli Sınır (<0.25)")
ax1.fill_between([-0.2, 0.25], [0, 0.25], [lim, lim], color="#dcfce7", alpha=0.45, label="Altın Bölge (HPNE Sessiz)")
ax1.set_xlim(-0.2, lim * 0.85)
ax1.set_ylim(0, lim)
ax1.set_xlabel("Sağlıklı İnsan Dokusu (hTERT-HPNE, 5.0 µM) Maks. LFC Tuzak Etkisi", fontsize=9.2)
ax1.set_ylabel("Kanser Hücresi (PANC-1 / A549, 5.0 µM) LFC Tuzak Etkisi", fontsize=9.2)
ax1.set_title("Ribozomsuz Gerçek Sinyal Seçicilik Haritası (padj<0.05)", fontsize=10.8, fontweight="bold")
ax1.legend(loc="lower right", fontsize=7.8)
ax1.grid(linestyle=":", alpha=0.5)

ax2 = axes[1]
plot_src = top_panc if not top_panc.empty else top_a549
plot_cpack = pack_panc if not top_panc.empty else pack_a549
plot_hpack = pack_hpne_p if not top_panc.empty else pack_hpne_a
ch = plot_src.iloc[0]
da, db = ch["primer_A"], ch["finisher_B"]
c_lfc, c_padj, c_bm, _ = plot_cpack
gdf2 = pd.DataFrame({
    "A_lfc": c_lfc.loc[da], "B_lfc": c_lfc.loc[db],
    "A_padj": c_padj.loc[da], "B_padj": c_padj.loc[db], "bm": c_bm.loc[da],
})
gdf2["impact"] = -gdf2["A_lfc"] * gdf2["B_lfc"]
gdf2 = gdf2[(gdf2["A_padj"] < 0.05) & (gdf2["A_lfc"] >= 0.5) & (gdf2["B_padj"] < 0.05) & (gdf2["B_lfc"] <= -0.35)].sort_values("impact", ascending=False).head(12).iloc[::-1]

y = np.arange(len(gdf2))
ax2.barh(y, gdf2["A_lfc"], height=0.62, color="#dc2626", alpha=0.88, label=f"{ch['cell']}: {da} açıyor (padj<0.05)")
ax2.barh(y, gdf2["B_lfc"], height=0.62, color="#2563eb", alpha=0.88, label=f"{ch['cell']}: {db} kapatıyor (padj<0.05)")
if plot_hpack is not None and da in plot_hpack[0].index and db in plot_hpack[0].index:
    ha = plot_hpack[0].loc[da].reindex(gdf2.index).fillna(0.0)
    hb = plot_hpack[0].loc[db].reindex(gdf2.index).fillna(0.0)
    ax2.scatter(ha, y + 0.14, color="#0f766e", marker="D", s=30, zorder=5, label="Sağlıklı HPNE (A LFC)")
    ax2.scatter(hb, y - 0.14, color="#14b8a6", marker="s", s=30, zorder=5, label="Sağlıklı HPNE (B LFC)")

ax2.axvline(0, color="#111827", linewidth=1.0)
ax2.set_yticks(y)
ax2.set_yticklabels([f"{g} (bm={int(bm)})" for g, bm in zip(gdf2.index, gdf2["bm"])], fontsize=8.3)
ax2.set_xlabel("log2FoldChange (Hücre Sayısından Bağımsız Gerçek Etki)", fontsize=9.2)
ax2.set_title(f"Ribozomsuz Organ-Eşli Şampiyon ({ch['cell']}): {da} → {db}", fontsize=10.6, fontweight="bold")
ax2.legend(loc="lower right", fontsize=7.5)
ax2.grid(axis="x", linestyle=":", alpha=0.5)

plt.tight_layout()
fig_path = "results/figures/clean_signaling_discovery.png"
plt.savefig(fig_path)
plt.close()

md.append("![Ribozomsuz Sinyal Keşfi](figures/clean_signaling_discovery.png)\n")
with open("results/clean_signaling_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")

print(f"\nGrafik ve rapor kaydedildi: {fig_path}")
subprocess.run(["open", fig_path], check=False)