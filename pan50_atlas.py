import os
import re
import time
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc
import matplotlib.pyplot as plt
from huggingface_hub import HfFileSystem

os.makedirs("data", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
dec = lambda v: v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else ("" if v is None else str(v))
clean_plate = lambda s: str(s).replace(".0", "").strip()

HK_REGEX = re.compile(r"^(RPL|RPS|MRPL|MRPS|MT-|MALAT1|NEAT1|EEF1|EEF2|TPT1|FTL|FTH1|ACTB|ACTG1|GAPDH|TMSB|HSP90|HSPA|UBA52|FAU|B2M)")

CHAMPIONS = [
    ("LY-2584702", "PH-797804", "LY-2584702 -> PH-797804 (p70S6K -> p38 MAPK)"),
    ("AZD-8055", "Abemaciclib", "AZD-8055 -> Abemaciclib (mTORC1/2 -> CDK4/6)"),
]

TARGET_NORM = {
    norm("LY-2584702 (tosylate salt)"): "LY-2584702",
    norm("LY-2584702"): "LY-2584702",
    norm("PH-797804"): "PH-797804",
    norm("AZD-8055"): "AZD-8055",
    norm("Abemaciclib"): "Abemaciclib",
}

CACHE_PATH = "data/pan50_4drugs_plate3.parquet"
DONE_LOG = "data/pan50_done_shards.txt"
INDEX_PATH = "data/tahoe_shard_index.csv"

# 1) Önbellek ve tamamlanan shard listesini yükle (kaldığı yerden devam desteği)
done_shards = set()
if os.path.exists(DONE_LOG):
    with open(DONE_LOG, "r", encoding="utf-8") as f:
        done_shards = {line.strip() for line in f if line.strip()}

existing_parts = []
if os.path.exists(CACHE_PATH):
    existing_parts.append(pd.read_parquet(CACHE_PATH))
else:
    # Önceki adımlardaki 8 hattı başlangıç olarak içeri al
    for prev_p in ["data/plate3_highconf_3lines.parquet", "data/external_validation_plate3.parquet"]:
        if os.path.exists(prev_p):
            d0 = pd.read_parquet(prev_p)[["cell", "drug", "gene_name", "baseMean", "lfc", "padj"]].copy()
            d0["dn"] = d0["drug"].map(norm)
            d0 = d0[d0["dn"].isin(TARGET_NORM)].copy()
            d0["drug"] = d0["dn"].map(TARGET_NORM)
            d0 = d0[~d0["gene_name"].astype(str).str.match(HK_REGEX)].copy()
            existing_parts.append(d0[["cell", "drug", "gene_name", "baseMean", "lfc", "padj"]])

df_base = pd.concat(existing_parts, ignore_index=True) if existing_parts else pd.DataFrame(columns=["cell", "drug", "gene_name", "baseMean", "lfc", "padj"])
print(f"1) Başlangıç önbelleği: {df_base['cell'].nunique()} hücre hattı | Tamamlanan shard: {len(done_shards)}")

# 2) Haritadan TÜM Plate 3 shardlarını seç
idx = pd.read_csv(INDEX_PATH)
p3_shards = idx[idx["has_p3"].astype(str).str.lower() == "true"]["path"].drop_duplicates().tolist()
remaining = [fp for fp in p3_shards if fp not in done_shards]
print(f"2) Toplam Plate 3 shard: {len(p3_shards)} | Taranacak kalan shard: {len(remaining)}", flush=True)

fs = HfFileSystem()
COLS = ["Cell_Name_Vevo", "plate", "drug", "gene_name", "baseMean", "log2FoldChange", "padj"]

def fetch_shard(fp):
    for attempt in range(3):
        try:
            with fs.open(fp, "rb") as f:
                pf = pq.ParquetFile(f)
                names = pf.schema_arrow.names
                p_i = names.index("plate")
                parts = []
                for rg in range(pf.num_row_groups):
                    m = pf.metadata.row_group(rg)
                    ps = m.column(p_i).statistics
                    if ps and ps.has_min_max:
                        pmin, pmax = clean_plate(dec(ps.min)), clean_plate(dec(ps.max))
                        if pmin == pmax and pmin != "3":
                            continue

                    # Sadece drug sütununu oku (çok hızlı)
                    d_col = pf.read_row_group(rg, columns=["drug"]).column(0)
                    uniq_d = pc.unique(d_col).to_pylist()
                    hit_raw = [d for d in uniq_d if d is not None and norm(d) in TARGET_NORM]
                    if not hit_raw:
                        continue

                    d = pf.read_row_group(rg, columns=COLS).to_pandas()
                    d["plate_s"] = d["plate"].map(clean_plate)
                    d = d[(d["plate_s"] == "3") & d["drug"].isin(hit_raw)].copy()
                    if d.empty:
                        continue
                    d = d[~d["gene_name"].astype(str).str.match(HK_REGEX)].copy()
                    for col in ["baseMean", "log2FoldChange", "padj"]:
                        d[col] = pd.to_numeric(d[col], errors="coerce")
                    d = d[(d["baseMean"] >= 15.0) & d["log2FoldChange"].notna() & d["Cell_Name_Vevo"].notna()].copy()
                    if d.empty:
                        continue
                    d["padj"] = d["padj"].fillna(1.0)
                    d["cell"] = d["Cell_Name_Vevo"].astype(str).str.strip().map(lambda c: "A549" if c.lower() == "a549" else c)
                    d["drug"] = d["drug"].map(lambda x: TARGET_NORM[norm(x)])
                    out = d[["cell", "drug", "gene_name", "baseMean", "log2FoldChange", "padj"]]
                    out.columns = ["cell", "drug", "gene_name", "baseMean", "lfc", "padj"]
                    parts.append(out)
                if not parts:
                    return fp, None
                return fp, pd.concat(parts, ignore_index=True)
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return fp, None

new_parts = []
if remaining:
    t0 = time.time()
    MAX_SEC = 540  # 9 dakika; bitmezse tekrar çalıştırınca kaldığı yerden devam eder
    ex = ThreadPoolExecutor(max_workers=6)
    futs = [ex.submit(fetch_shard, fp) for fp in remaining]
    done_cnt = 0
    try:
        for fut in as_completed(futs):
            done_cnt += 1
            fp, res = fut.result()
            el = time.time() - t0
            with open(DONE_LOG, "a", encoding="utf-8") as f:
                f.write(fp + "\n")
            if res is not None and not res.empty:
                new_parts.append(res)
                cs = ",".join(sorted(res["cell"].unique())[:3])
                nd = res["drug"].nunique()
                print(f"   [{el:5.1f}s] ({done_cnt:3d}/{len(remaining)}) ✓ {cs:24s} | +{nd} ilaç", flush=True)
            elif done_cnt % 10 == 0 or done_cnt == len(remaining):
                print(f"   [{el:5.1f}s] ({done_cnt:3d}/{len(remaining)}) ... taranıyor", flush=True)

            # Her 20 dosyada bir ara kayıt
            if done_cnt % 20 == 0 and new_parts:
                tmp = pd.concat([df_base] + new_parts, ignore_index=True)
                tmp = tmp.groupby(["cell", "drug", "gene_name"], as_index=False).agg(
                    baseMean=("baseMean", "mean"), lfc=("lfc", "mean"), padj=("padj", "min")
                )
                tmp.to_parquet(CACHE_PATH, index=False)
                df_base = tmp
                new_parts = []
                print(f"   [Ara Kayıt] Toplam {df_base['cell'].nunique()} hücre hattı diske yazıldı.", flush=True)

            if el >= MAX_SEC:
                print("   Zaman sınırına ulaşıldı; şimdiye kadar inenler kaydediliyor (tekrar çalıştırırsan kaldığı yerden devam eder).", flush=True)
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

# 3) Final birleştirme ve kayıt
df_all = pd.concat([df_base] + new_parts, ignore_index=True) if new_parts else df_base.copy()
df_all = df_all.groupby(["cell", "drug", "gene_name"], as_index=False).agg(
    baseMean=("baseMean", "mean"), lfc=("lfc", "mean"), padj=("padj", "min")
)
df_all.to_parquet(CACHE_PATH, index=False)
all_cells = sorted(df_all["cell"].unique().tolist())
print(f"\n3) TOPLAM HAZIR HÜCRE HATTI: {len(all_cells)} (Kayıt: {CACHE_PATH})")

# 4) Pan-Kanser Skorlama & İstatistik
def one_sided_sign_p(k, n):
    if n == 0:
        return np.nan
    return sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)

def mc_paired_perm_p(diffs, n_perm=50000):
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    if n == 0:
        return np.nan
    obs = np.mean(diffs)
    rng = np.random.default_rng(42)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    means = (signs * diffs).mean(axis=1)
    return float((np.sum(means >= obs - 1e-12) + 1) / (n_perm + 1))

def eval_pair_cell(sub_cell, da, db):
    sa = sub_cell[sub_cell["drug"] == da].set_index("gene_name")
    sb = sub_cell[sub_cell["drug"] == db].set_index("gene_name")
    if sa.empty or sb.empty:
        return None
    def calc(s1, s2):
        op = s1[(s1["padj"] < 0.05) & (s1["lfc"] >= 0.5)]
        if len(op) < 5:
            return 0.0, len(op), 0
        l1 = op["lfc"].clip(-6, 6)
        l2 = s2["lfc"].reindex(op.index).fillna(0.0).clip(-6, 6)
        p2 = s2["padj"].reindex(op.index).fillna(1.0)
        n_cl = int(((p2 < 0.05) & (l2 <= -0.35)).sum())
        return -float(np.mean(l1.values * l2.values)), len(op), n_cl

    t_ab, op_ab, cl_ab = calc(sa, sb)
    t_ba, _, _ = calc(sb, sa)
    return {"trap_AB": t_ab, "trap_BA": t_ba, "asymmetry": t_ab - t_ba, "open_AB": op_ab, "closed_AB": cl_ab}

rows = []
for c in all_cells:
    sc = df_all[df_all["cell"] == c]
    is_h = ("hpne" in c.lower())
    for da, db, label in CHAMPIONS:
        res = eval_pair_cell(sc, da, db)
        if res is None:
            continue
        rows.append({
            "pair": f"{da} -> {db}",
            "label": label,
            "cell": c,
            "tissue": "HEALTHY" if is_h else "CANCER",
            **res,
        })

atlas = pd.DataFrame(rows)
atlas.to_csv("results/v2_pan50_atlas.csv", index=False)

print("\n================ v2.0 PAN-KANSER ATLAS ÖZETİ (PLATE 3, 5.0 µM) ================")
for da, db, label in CHAMPIONS:
    sub = atlas[atlas["pair"] == f"{da} -> {db}"].copy()
    canc = sub[sub["tissue"] == "CANCER"].sort_values("trap_AB", ascending=False)
    hlth = sub[sub["tissue"] == "HEALTHY"]
    n_c = len(canc)
    n_pos = int((canc["trap_AB"] > 0).sum())
    n_asym = int((canc["asymmetry"] > 0).sum())
    hpne_v = float(hlth["trap_AB"].iloc[0]) if not hlth.empty else np.nan
    n_beat_hpne = int((canc["trap_AB"] > hpne_v).sum()) if not np.isnan(hpne_v) else 0
    p_sign = one_sided_sign_p(n_pos, n_c)
    p_asym = mc_paired_perm_p(canc["asymmetry"].values)
    p_hpne = mc_paired_perm_p(canc["trap_AB"].values - hpne_v) if not np.isnan(hpne_v) else np.nan

    print(f"\n>>> {label}")
    print(f"    Kanser Pozitif (T > 0)       : {n_pos}/{n_c} (%{100*n_pos/max(n_c,1):.1f}) | Sign Test p = {p_sign:.2e}")
    print(f"    Yön Asimetrisi (A->B > B->A) : {n_asym}/{n_c} (%{100*n_asym/max(n_c,1):.1f}) | Permütasyon p = {p_asym:.2e}")
    print(f"    Kanser > Sağlıklı HPNE ({hpne_v:+.3f}): {n_beat_hpne}/{n_c} (%{100*n_beat_hpne/max(n_c,1):.1f}) | Permütasyon p = {p_hpne:.2e}")
    print(f"    Kanser Ort A->B: {canc['trap_AB'].mean():+.3f} | Ters Sıra B->A: {canc['trap_BA'].mean():+.3f}")
    print("    En Duyarlı 8 Kanser Hattı:", ", ".join(f"{r['cell']} ({r['trap_AB']:+.2f})" for _, r in canc.head(8).iterrows()))
    print("    En Dirençli 5 Kanser Hattı:", ", ".join(f"{r['cell']} ({r['trap_AB']:+.2f})" for _, r in canc.tail(5).iterrows()))

# 5) Yayın Kalitesinde İngilizce Pan-Kanser Waterfall Grafiği
fig, axes = plt.subplots(2, 1, figsize=(15.5, 9.6))

for idx_p, (da, db, label) in enumerate(CHAMPIONS):
    ax = axes[idx_p]
    sub = atlas[atlas["pair"] == f"{da} -> {db}"].copy()
    sub = sub.sort_values("trap_AB", ascending=False).reset_index(drop=True)
    canc = sub[sub["tissue"] == "CANCER"]
    hlth = sub[sub["tissue"] == "HEALTHY"]
    hpne_v = float(hlth["trap_AB"].iloc[0]) if not hlth.empty else np.nan
    n_c = len(canc)
    n_pos = int((canc["trap_AB"] > 0).sum())
    p_sign = one_sided_sign_p(n_pos, n_c)

    x = np.arange(len(sub))
    colors = []
    for _, r in sub.iterrows():
        if r["tissue"] == "HEALTHY":
            colors.append("#0f766e")
        elif r["trap_AB"] > 0:
            colors.append("#dc2626")
        else:
            colors.append("#64748b")

    ax.bar(x, sub["trap_AB"], color=colors, alpha=0.88, edgecolor="#111827", linewidth=0.35, width=0.72)
    ax.axhline(0, color="#111827", linewidth=0.9)
    if not np.isnan(hpne_v):
        ax.axhline(hpne_v, color="#0f766e", linestyle="--", linewidth=1.4, label=f"Healthy hTERT-HPNE baseline ({hpne_v:+.2f})")

    ax.set_xticks(x)
    xlabels = [f"★ {c} (HEALTHY)" if t == "HEALTHY" else c for c, t in zip(sub["cell"], sub["tissue"])]
    ax.set_xticklabels(xlabels, rotation=52, ha="right", fontsize=7.6)
    for lbl in ax.get_xticklabels():
        if "HEALTHY" in lbl.get_text():
            lbl.set_color("#0f766e")
            lbl.set_fontweight("bold")

    ax.set_ylabel("Genome-Wide LFC Trap Score", fontsize=9.2, fontweight="bold")
    ax.set_title(
        f"{label} — Pan-Cancer Atlas ({n_pos}/{n_c} Cancer Lines Positive, Sign-Test p = {p_sign:.2e})",
        fontsize=11.0, fontweight="bold"
    )
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

plt.tight_layout()
fig_path = "results/figures/v2_pan50_atlas.png"
plt.savefig(fig_path, bbox_inches="tight", pad_inches=0.2)
plt.close()
print(f"\nGrafik kaydedildi: {fig_path}")
subprocess.run(["open", fig_path], check=False)