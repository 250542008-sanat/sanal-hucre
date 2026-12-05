import os
import io
import re
import time
import subprocess
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

os.makedirs("data", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

HDR = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

OXPHOS_FERRO = ["GPX4", "GPX1", "COX7B", "COX4I1", "NDUFA13", "NDUFB10", "ATP5PD", "UQCRB", "ISG15"]
AUTO_JAK = ["OPTN", "JAK1", "STAT5B", "BCAS3", "KLHL24"]
DRUG_TARGETS = ["KRAS", "BRAF", "MTOR", "RPS6KB1", "MAPK14", "CDK4", "CDK6"]
TARGET_GENES = OXPHOS_FERRO + AUTO_JAK + DRUG_TARGETS

TAHOE_LINES = [
    "COLO 205", "RKO", "HT-29", "SW1417",
    "NCI-H460", "A549", "MIA PaCa-2", "PANC-1", "CFPAC-1", "SW480", "LoVo", "SHP-77", "HS-578T", "KATO III"
]

CACHE_CRISPR = "data/depmap_crispr_core.csv"
CACHE_MODEL = "data/depmap_model.csv"

def fetch_depmap_release():
    # Yol 1: Resmi Broad Institute DepMap Portal İndirme İndeksi
    print("1) Resmi Broad Institute DepMap portal indeksine bağlanılıyor...", flush=True)
    try:
        r = requests.get("https://depmap.org/portal/api/download/files", headers=HDR, timeout=30)
        if r.status_code == 200 and "url" in r.text[:300].lower():
            idx_df = pd.read_csv(io.StringIO(r.text))
            cols = {c.lower().strip(): c for c in idx_df.columns}
            rel_c = cols.get("release")
            fn_c = cols.get("filename") or cols.get("file_name")
            url_c = cols.get("url") or cols.get("download_url")
            if rel_c and fn_c and url_c:
                # En yeni Public sürümde hem CRISPRGeneEffect.csv hem Model.csv olanı bul
                pub = idx_df[idx_df[rel_c].astype(str).str.contains("Public", case=False, na=False)]
                for rel_name, grp in pub.groupby(rel_c, sort=False):
                    fmap = dict(zip(grp[fn_c].astype(str).str.strip(), grp[url_c].astype(str).str.strip()))
                    c_url = fmap.get("CRISPRGeneEffect.csv") or fmap.get("CRISPR_gene_effect.csv")
                    m_url = fmap.get("Model.csv") or fmap.get("sample_info.csv")
                    if c_url and m_url:
                        print(f"   ✓ DepMap Portal üzerinden bulundu: {rel_name}", flush=True)
                        return str(rel_name), m_url, c_url, 0
    except Exception as e:
        print(f"   (Portal indeksi atlandı: {e})", flush=True)

    # Yol 2: Doğrulanmış Broad DepMap Public Figshare Arşiv Kimlikleri (En yeniden eskiye)
    print("   Figshare doğrulanmış DepMap Public arşivleri kontrol ediliyor...", flush=True)
    known_ids = [27993248, 25880521, 24667905, 22765112, 21637199]
    for aid in known_ids:
        try:
            ra = requests.get(f"https://api.figshare.com/v2/articles/{aid}", headers=HDR, timeout=25)
            if ra.status_code != 200:
                continue
            art = ra.json()
            files_list = art.get("files") or []
            if len(files_list) < 5:
                rf = requests.get(f"https://api.figshare.com/v2/articles/{aid}/files?page_size=200", headers=HDR, timeout=25)
                if rf.status_code == 200:
                    files_list = rf.json()
            files = {f["name"]: f for f in files_list}
            crispr_f = files.get("CRISPRGeneEffect.csv") or files.get("CRISPR_gene_effect.csv")
            model_f = files.get("Model.csv") or files.get("sample_info.csv")
            if crispr_f and model_f:
                title = art.get("title", f"DepMap Figshare {aid}")
                print(f"   ✓ Figshare arşivi bulundu: {title} (ID: {aid})", flush=True)
                return title, model_f["download_url"], crispr_f["download_url"], crispr_f.get("size", 0)
        except Exception:
            continue

    raise RuntimeError("DepMap sunucularına ulaşılamadı. İnternet bağlantısını kontrol edip tekrar dene.")

if os.path.exists(CACHE_CRISPR) and os.path.exists(CACHE_MODEL):
    print("1) Yerel DepMap önbelleği bulundu, anında yükleniyor...", flush=True)
    df_model = pd.read_csv(CACHE_MODEL)
    df_crispr = pd.read_csv(CACHE_CRISPR)
else:
    rel_title, model_url, crispr_url, crispr_size = fetch_depmap_release()

    print("2) Hücre hattı metaverisi indiriliyor (Model.csv)...", flush=True)
    rm = requests.get(model_url, headers=HDR, timeout=60)
    rm.raise_for_status()
    df_model = pd.read_csv(io.StringIO(rm.text))
    df_model.to_csv(CACHE_MODEL, index=False)

    mb = crispr_size / (1024 * 1024) if crispr_size else 400
    print(f"3) CRISPRGeneEffect.csv (~{mb:.0f} MB) akışla taranıyor (sadece {len(TARGET_GENES)} hedef gen çekiliyor)...", flush=True)
    t0 = time.time()
    rows = []
    with requests.get(crispr_url, headers=HDR, stream=True, timeout=(25, 180)) as resp:
        resp.raise_for_status()
        line_iter = resp.iter_lines(chunk_size=65536, decode_unicode=True)
        header_line = next(line_iter)
        if "<html" in header_line.lower():
            raise RuntimeError("CRISPR indirme linki CSV yerine HTML döndürdü.")
        cols = [c.strip().strip('"') for c in header_line.lstrip("\ufeff").split(",")]

        gene_idx = {}
        for idx, col in enumerate(cols[1:], start=1):
            sym = col.split(" ")[0].strip()
            if sym in TARGET_GENES and sym not in gene_idx:
                gene_idx[sym] = idx

        found_genes = [g for g in TARGET_GENES if g in gene_idx]
        keep_indices = [gene_idx[g] for g in found_genes]
        print(f"   Eşleşen CRISPR genleri: {len(found_genes)}/{len(TARGET_GENES)}", flush=True)

        cnt = 0
        for line in line_iter:
            if not line:
                continue
            parts = line.split(",")
            if len(parts) <= max(keep_indices):
                continue
            rec = {"ModelID": parts[0].strip().strip('"')}
            for g, ix in zip(found_genes, keep_indices):
                v = parts[ix].strip()
                rec[g] = float(v) if v != "" else np.nan
            rows.append(rec)
            cnt += 1
            if cnt % 200 == 0:
                print(f"   [{time.time()-t0:5.1f}s] {cnt} kanser hücre hattı okundu...", flush=True)

    df_crispr = pd.DataFrame(rows)
    df_crispr.to_csv(CACHE_CRISPR, index=False)
    print(f"   Tamamlandı ({time.time()-t0:.1f}s): {len(df_crispr)} insan kanser hattı kaydedildi -> {CACHE_CRISPR}", flush=True)

# ModelID + Hücre Adı + Organ eşleştirmesi
col_lower = {c.lower(): c for c in df_model.columns}
id_col = col_lower.get("modelid") or col_lower.get("depmap_id")
name_col = col_lower.get("celllinename") or col_lower.get("ccle_name")
strip_col = col_lower.get("strippedcelllinename") or col_lower.get("stripped_cell_line_name") or name_col
lin_col = col_lower.get("oncotreelineage") or col_lower.get("lineage")

meta = df_model[[id_col, name_col, strip_col]].copy()
meta.columns = ["ModelID", "CellName", "Stripped"]
meta["Lineage"] = df_model[lin_col] if lin_col else "Unknown"
meta["norm_name"] = meta["Stripped"].map(norm)

df = df_crispr.merge(meta, on="ModelID", how="left")
n_tot = len(df)

# --- 4) PAN-KANSER FİZİKSEL ÖLÜM İSTATİSTİKLERİ (1.100+ KANSER HATTI) ---
print(f"\n================ v3.0 DEPMAP CRISPR FİZİKSEL ÖLÜM ANALİZİ (N = {n_tot} KANSER HATTI) ================")
summary = []
for grp_name, glist in [("Arm2_OXPHOS_GPX4", OXPHOS_FERRO), ("Arm1_OPTN_JAK_STAT", AUTO_JAK), ("DrugTarget_Driver", DRUG_TARGETS)]:
    for g in glist:
        if g not in df.columns:
            continue
        vals = df[g].dropna().values
        med = float(np.median(vals))
        pct_strong = 100.0 * float(np.mean(vals <= -0.5))
        pct_lethal = 100.0 * float(np.mean(vals <= -1.0))
        summary.append({
            "group": grp_name, "gene": g, "n_lines": len(vals),
            "median_chronos": round(med, 3), "pct_strong_dep_lt_m05": round(pct_strong, 1),
            "pct_lethal_lt_m10": round(pct_lethal, 1)
        })
sum_df = pd.DataFrame(summary)
sum_df.to_csv("results/v3_depmap_crispr_summary.csv", index=False)
print(sum_df.to_string(index=False))

# --- 5) 1.100+ HATTA KRAS-BAĞIMLI vs BRAF-BAĞIMLI ORTOGONAL BİYOBELİRTEÇ TESTİ ---
ox_cols = [g for g in ["COX7B", "COX4I1", "NDUFA13", "NDUFB10", "ATP5PD", "UQCRB"] if g in df.columns]
df["OXPHOS_Core"] = df[ox_cols].mean(axis=1)
kras_add = df[df["KRAS"] <= -0.5]
braf_add = df[df["BRAF"] <= -0.5]
other_ln = df[(df["KRAS"] > -0.5) & (df["BRAF"] > -0.5)]

print(f"\n--- 1.100+ Hatta Fonksiyonel Onkogen Bağımlılığı: KRAS-bağımlı (n={len(kras_add)}) vs BRAF-bağımlı (n={len(braf_add)}) ---")
bio_rows = []
for feat in ["GPX4", "OXPHOS_Core", "MTOR", "CDK4", "CDK6", "OPTN", "JAK1", "STAT5B", "MAPK14"]:
    if feat not in df.columns:
        continue
    vk = kras_add[feat].dropna().values
    vb = braf_add[feat].dropna().values
    vo = other_ln[feat].dropna().values
    if len(vk) < 3 or len(vb) < 3:
        continue
    _, p_kb = mannwhitneyu(vk, vb, alternative="two-sided")
    _, p_ko = mannwhitneyu(vk, vo, alternative="less")
    _, p_bo = mannwhitneyu(vb, vo, alternative="less")
    bio_rows.append({
        "target": feat, "KRAS_med": round(float(np.median(vk)), 3),
        "BRAF_med": round(float(np.median(vb)), 3), "Other_med": round(float(np.median(vo)), 3),
        "p_KRAS_vs_BRAF": p_kb, "p_KRAS_more_lethal": p_ko, "p_BRAF_more_lethal": p_bo
    })
bio_df = pd.DataFrame(bio_rows)
bio_df.to_csv("results/v3_depmap_kras_braf_crispr.csv", index=False)
print(bio_df[["target", "KRAS_med", "BRAF_med", "Other_med", "p_KRAS_vs_BRAF", "p_KRAS_more_lethal", "p_BRAF_more_lethal"]].to_string(index=False))

# --- 6) BİZİM 13 TAHOE-100M HATTININ FİZİKSEL CRISPR HARİTASI ---
matched_rows = []
for c in TAHOE_LINES:
    sub = df[df["norm_name"] == norm(c)]
    if not sub.empty:
        r = sub.iloc[0].to_dict()
        r["Tahoe_Cell"] = c
        matched_rows.append(r)
tahoe_crispr = pd.DataFrame(matched_rows)
tahoe_crispr.to_csv("results/v3_tahoe13_depmap_crispr.csv", index=False)
print(f"\nEşleşen Tahoe-100M kanser hattı sayısı: {len(tahoe_crispr)}/{len(TAHOE_LINES)}")

# --- 7) YAYIN KALİTESİNDE 3 PANELLİ İNGİLİZCE FİGÜR ---
fig = plt.figure(figsize=(17.2, 6.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.35, 1.15], wspace=0.34)

# Panel A: 1.100+ Hatta Fiziksel Ölüm (Chronos) Sıralaması
ax1 = fig.add_subplot(gs[0, 0])
escape_genes = [g for g in (OXPHOS_FERRO + AUTO_JAK) if g in df.columns]
esc_stats = sum_df[sum_df["gene"].isin(escape_genes)].sort_values("median_chronos", ascending=True).reset_index(drop=True)
y1 = np.arange(len(esc_stats))
bar_cols = ["#dc2626" if g in OXPHOS_FERRO else "#2563eb" for g in esc_stats["gene"]]
ax1.barh(y1, esc_stats["median_chronos"], height=0.66, color=bar_cols, alpha=0.88, edgecolor="#111827", linewidth=0.5)
ax1.axvline(0.0, color="#111827", linewidth=0.9)
ax1.axvline(-0.5, color="#f59e0b", linestyle="--", linewidth=1.3, label="Strong Dependency (-0.5)")
ax1.axvline(-1.0, color="#991b1b", linestyle=":", linewidth=1.4, label="Common Essential (-1.0)")
ax1.set_yticks(y1)
ax1.set_yticklabels(esc_stats["gene"], fontsize=8.4, fontweight="bold")
for i, r in esc_stats.iterrows():
    offset = -0.04 if r["median_chronos"] < 0 else 0.03
    ha = "right" if r["median_chronos"] < 0 else "left"
    ax1.text(r["median_chronos"] + offset, i, f"{r['median_chronos']:.2f} ({r['pct_strong_dep_lt_m05']:.0f}%)",
             va="center", ha=ha, fontsize=7.2, fontweight="bold", color="#0f172a")
ax1.set_xlim(min(-1.55, float(esc_stats["median_chronos"].min()) - 0.42), 0.35)
ax1.set_xlabel("DepMap CRISPR Chronos Score\n(More Negative = Stronger Physical Cell Death)", fontsize=8.6, fontweight="bold")
ax1.set_title(f"A. Pan-Cancer Physical Essentiality\n(DepMap CRISPR, N = {n_tot} Human Cancer Lines)", fontsize=10.0, fontweight="bold")
ax1.legend(loc="lower left", fontsize=7.4)
ax1.grid(axis="x", linestyle=":", alpha=0.45)

# Panel B: Bizim 13 Tahoe-100M Hattımızda Fiziksel CRISPR Ölüm Haritası
ax2 = fig.add_subplot(gs[0, 1])
hm_genes = [g for g in (["GPX4", "ATP5PD", "NDUFA13", "NDUFB10", "COX7B", "COX4I1", "UQCRB", "GPX1", "ISG15",
                         "OPTN", "JAK1", "STAT5B", "BCAS3", "KLHL24"]) if g in tahoe_crispr.columns]
mat = tahoe_crispr[hm_genes].values.T
im = ax2.imshow(mat, cmap="RdYlBu", aspect="auto", vmin=-1.4, vmax=0.3)
ax2.set_xticks(np.arange(len(tahoe_crispr)))
ax2.set_xticklabels(tahoe_crispr["Tahoe_Cell"], rotation=42, ha="right", fontsize=7.8, fontweight="bold")
ax2.set_yticks(np.arange(len(hm_genes)))
ax2.set_yticklabels(hm_genes, fontsize=8.1, fontweight="bold")
ax2.axhline(8.5, color="#111827", linewidth=1.8)
for i in range(len(hm_genes)):
    for j in range(len(tahoe_crispr)):
        v = mat[i, j]
        txt = "-" if np.isnan(v) else f"{v:.2f}"
        col = "white" if (not np.isnan(v) and v < -0.95) else "#111827"
        ax2.text(j, i, txt, ha="center", va="center", fontsize=6.4, color=col, fontweight="bold" if (not np.isnan(v) and v <= -0.5) else "normal")
plt.colorbar(im, ax=ax2, fraction=0.042, pad=0.02, label="CRISPR Chronos Score (Red = Physical Death)")
ax2.set_title("B. Physical CRISPR Knockout Lethality in Exact\nTahoe-100M Discovery & Validation Lines", fontsize=10.0, fontweight="bold")

# Panel C: 1.100+ Hatta KRAS-Bağımlı vs BRAF-Bağımlı Fiziksel Hedef Duyarlılığı
ax3 = fig.add_subplot(gs[0, 2])
feats_plot = [f for f in ["GPX4", "OXPHOS_Core", "MTOR", "CDK4", "CDK6"] if f in bio_df["target"].values]
x_p = np.arange(len(feats_plot))
w = 0.26
med_k = [float(kras_add[f].median()) for f in feats_plot]
med_b = [float(braf_add[f].median()) for f in feats_plot]
med_o = [float(other_ln[f].median()) for f in feats_plot]

ax3.bar(x_p - w, med_k, width=w, color="#dc2626", alpha=0.90, edgecolor="#111827", linewidth=0.5, label=f"KRAS-addicted (n={len(kras_add)})")
ax3.bar(x_p,     med_b, width=w, color="#7c3aed", alpha=0.90, edgecolor="#111827", linewidth=0.5, label=f"BRAF-addicted (n={len(braf_add)})")
ax3.bar(x_p + w, med_o, width=w, color="#94a3b8", alpha=0.85, edgecolor="#111827", linewidth=0.5, label=f"Other cancers (n={len(other_ln)})")

for i, f in enumerate(feats_plot):
    p_kb = float(bio_df.loc[bio_df["target"] == f, "p_KRAS_vs_BRAF"].iloc[0])
    if p_kb < 0.05:
        ymin = min(med_k[i], med_b[i], med_o[i])
        star = "***" if p_kb < 0.001 else ("**" if p_kb < 0.01 else "*")
        ax3.text(i, ymin - 0.06, f"{star}\np={p_kb:.1e}", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#0f172a")

ax3.axhline(0, color="#111827", linewidth=0.9)
ax3.axhline(-0.5, color="#f59e0b", linestyle="--", linewidth=1.2)
ax3.set_xticks(x_p)
ax3.set_xticklabels(["GPX4\n(Ferroptosis)", "OXPHOS\nCore", "MTOR\n(Primer)", "CDK4\n(Abema)", "CDK6\n(Abema)"][:len(feats_plot)], fontsize=7.8, fontweight="bold")
ax3.set_ylim(min(med_k + med_b + med_o) - 0.30, 0.15)
ax3.set_ylabel("Median CRISPR Chronos Score", fontsize=8.6, fontweight="bold")
ax3.set_title("C. Orthogonal 1,100-Line Driver Dependency\n(KRAS vs. BRAF Physical Vulnerability)", fontsize=10.0, fontweight="bold")
ax3.legend(loc="lower right", fontsize=7.3)
ax3.grid(axis="y", linestyle=":", alpha=0.45)

plt.tight_layout()
fig_path = "results/figures/v3_depmap_crispr_validation.png"
plt.savefig(fig_path, bbox_inches="tight", pad_inches=0.22)
plt.close()
print(f"\nGrafik kaydedildi: {fig_path}")
subprocess.run(["open", fig_path], check=False)