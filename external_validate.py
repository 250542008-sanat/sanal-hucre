import os
import re
import time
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

CHAMPION_PAIRS = [
    ("Futibatinib", "Lonafarnib", "FDA+FDA | En Temiz HPNE"),
    ("Belzutifan", "Afatinib", "FDA+FDA | Pankreas"),
    ("Belzutifan", "Trametinib", "FDA+FDA | Pankreas"),
    ("AZD-8055", "Abemaciclib", "Faz+FDA | Dusuk HPNE"),
    ("Binimetinib", "PH-797804", "FDA+Faz2 | 8.4x Secici"),
    ("Palbociclib", "PH-797804", "FDA+Faz2 | 7.4x Secici"),
    ("LY-2584702 (tosylate salt)", "PH-797804", "Capraz-Kanser Ortak"),
]

TARGET_DRUGS = sorted({d for a, b, _ in CHAMPION_PAIRS for d in (a, b)})
TARGET_NORM = {norm(d): d for d in TARGET_DRUGS}

# --- BÖLÜM 1: DİSKTEKİ VERİDEN 3 FDA ŞAMPİYONUNUN GERÇEK KAÇIŞ GENLERİ (ANINDA) ---
print("1) Diskteki yüksek güvenli veriden FDA şampiyonlarının biyolojik gen mekanizması çıkarılıyor...")
df_disc = pd.read_parquet("data/plate3_highconf_3lines.parquet")
df_disc = df_disc[~df_disc["gene_name"].astype(str).str.match(HK_REGEX)].copy()
df_disc["drug_norm"] = df_disc["drug"].map(norm)
df_disc = df_disc[df_disc["drug_norm"].isin(TARGET_NORM)].copy()
df_disc["drug"] = df_disc["drug_norm"].map(TARGET_NORM)

def show_mechanism(cell_name, da, db, top_n=10):
    sub = df_disc[df_disc["cell"] == cell_name]
    hp = df_disc[df_disc["cell"] == "hTERT-HPNE"]
    sa = sub[sub["drug"] == da].set_index("gene_name")
    sb = sub[sub["drug"] == db].set_index("gene_name")
    ha = hp[hp["drug"] == da].set_index("gene_name")
    hb = hp[hp["drug"] == db].set_index("gene_name")
    common = sa.index.intersection(sb.index)
    g = pd.DataFrame({
        "baseMean": sa.loc[common, "baseMean"],
        "A_lfc": sa.loc[common, "lfc"], "A_padj": sa.loc[common, "padj"],
        "B_lfc": sb.loc[common, "lfc"], "B_padj": sb.loc[common, "padj"],
    })
    g["HPNE_A"] = ha["lfc"].reindex(common).fillna(0.0)
    g["HPNE_B"] = hb["lfc"].reindex(common).fillna(0.0)
    g["impact"] = -g["A_lfc"].clip(-6, 6) * g["B_lfc"].clip(-6, 6)
    g = g[(g["A_padj"] < 0.05) & (g["A_lfc"] >= 0.5) & (g["B_padj"] < 0.05) & (g["B_lfc"] <= -0.35)].sort_values("impact", ascending=False)
    print(f"\n>>> MEKANİZMA [{cell_name}]: {da} -> {db} (Kapanan kesin gen: {len(g)})")
    if not g.empty:
        disp = g.head(top_n).copy()
        disp["A_padj"] = disp["A_padj"].map(lambda x: f"{x:.1e}")
        disp["B_padj"] = disp["B_padj"].map(lambda x: f"{x:.1e}")
        print(disp.drop(columns=["impact"]).round(2).to_string())

show_mechanism("A549", "Futibatinib", "Lonafarnib", top_n=10)
show_mechanism("PANC-1", "Belzutifan", "Afatinib", top_n=10)
show_mechanism("A549", "Binimetinib", "PH-797804", top_n=10)

# --- BÖLÜM 2: 6 BAĞIMSIZ (GÖRÜLMEMİŞ) KANSER HATTINDA DIŞ DOĞRULAMA ---
EXT_CACHE = "data/external_validation_plate3.parquet"
UNSEEN_MAP = {
    "cfpac-1": "CFPAC-1",
    "mia paca-2": "MIA PaCa-2",
    "nci-h460": "NCI-H460",
    "nci-h2122": "NCI-H2122",
    "sw480": "SW480",
    "kato iii": "KATO III",
}

if os.path.exists(EXT_CACHE):
    print(f"\n2) Kayıtlı dış doğrulama önbelleği yükleniyor: {EXT_CACHE}")
    df_ext = pd.read_parquet(EXT_CACHE)
else:
    idx = pd.read_csv("data/tahoe_shard_index.csv")
    idx_p3 = idx[idx["has_p3"].astype(str).str.lower() == "true"].copy()

    def is_unseen(cell_str):
        parts = [x.strip().lower() for x in str(cell_str).split("|")]
        return any(p in UNSEEN_MAP for p in parts)

    sel = idx_p3[idx_p3["cells"].apply(is_unseen)].copy()
    shard_paths = sel["path"].drop_duplicates().tolist()
    print(f"\n2) 6 bağımsız kanser hattı için Plate 3 dosya sayısı: {len(shard_paths)} (yalnızca 11 hedef ilaç okunacak)", flush=True)

    fs = HfFileSystem()
    COLS = ["Cell_Name_Vevo", "plate", "drug", "gene_name", "baseMean", "log2FoldChange", "padj"]

    def fetch_unseen_shard(fp):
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
                            if cmin == cmax and cmin not in UNSEEN_MAP:
                                continue

                        # Sadece drug sütununa bak (birkaç KB); 11 ilacımız yoksa geç
                        d_col = pf.read_row_group(rg, columns=["drug"]).column(0)
                        uniq_d = pc.unique(d_col).to_pylist()
                        hit_raw = [d for d in uniq_d if d is not None and norm(d) in TARGET_NORM]
                        if not hit_raw:
                            continue

                        d = pf.read_row_group(rg, columns=COLS).to_pandas()
                        d["plate_s"] = d["plate"].map(clean_plate)
                        d["cell_l"] = d["Cell_Name_Vevo"].astype(str).str.strip().str.lower()
                        d = d[
                            (d["plate_s"] == "3")
                            & d["cell_l"].isin(UNSEEN_MAP)
                            & d["drug"].isin(hit_raw)
                        ].copy()
                        if d.empty:
                            continue
                        d = d[~d["gene_name"].astype(str).str.match(HK_REGEX)].copy()
                        for col in ["baseMean", "log2FoldChange", "padj"]:
                            d[col] = pd.to_numeric(d[col], errors="coerce")
                        d = d[(d["baseMean"] >= 15.0) & d["log2FoldChange"].notna()].copy()
                        if d.empty:
                            continue
                        d["padj"] = d["padj"].fillna(1.0)
                        d["cell"] = d["cell_l"].map(UNSEEN_MAP)
                        d["drug"] = d["drug"].map(lambda x: TARGET_NORM[norm(x)])
                        parts.append(d[["cell", "drug", "gene_name", "baseMean", "log2FoldChange", "padj"]])
                    if not parts:
                        return fp, None
                    return fp, pd.concat(parts, ignore_index=True)
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return fp, None

    t0 = time.time()
    MAX_SEC = 360
    ext_parts = []
    ex = ThreadPoolExecutor(max_workers=4)
    futs = [ex.submit(fetch_unseen_shard, fp) for fp in shard_paths]
    done = 0
    try:
        for fut in as_completed(futs):
            done += 1
            fp, res = fut.result()
            el = time.time() - t0
            if res is not None and not res.empty:
                ext_parts.append(res)
                cs = ",".join(sorted(res["cell"].unique()))
                nd = res["drug"].nunique()
                print(f"   [{el:5.1f}s] ({done:2d}/{len(shard_paths)}) ✓ {cs:12s} | +{nd} hedef ilaç", flush=True)
            else:
                print(f"   [{el:5.1f}s] ({done:2d}/{len(shard_paths)}) - Hedef ilaç yok", flush=True)
            if el >= MAX_SEC:
                print("   Zaman sınırına ulaşıldı, toplanan verilerle analize geçiliyor...", flush=True)
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    if ext_parts:
        df_ext = pd.concat(ext_parts, ignore_index=True)
        df_ext = df_ext.groupby(["cell", "drug", "gene_name"], as_index=False).agg(
            baseMean=("baseMean", "mean"),
            lfc=("log2FoldChange", "mean"),
            padj=("padj", "min"),
        )
        df_ext.to_parquet(EXT_CACHE, index=False)
        print(f"   Dış doğrulama verisi kaydedildi: {EXT_CACHE} ({df_ext['cell'].nunique()} bağımsız hat)")
    else:
        df_ext = pd.DataFrame(columns=["cell", "drug", "gene_name", "baseMean", "lfc", "padj"])

# --- BÖLÜM 3: KEŞİF + BAĞIMSIZ DIŞ DOĞRULAMA + SAĞLIKLI DOKU DEĞERLENDİRMESİ ---
df_all = pd.concat([
    df_disc[["cell", "drug", "gene_name", "baseMean", "lfc", "padj"]],
    df_ext[["cell", "drug", "gene_name", "baseMean", "lfc", "padj"]],
], ignore_index=True)
df_all = df_all.groupby(["cell", "drug", "gene_name"], as_index=False).agg(
    baseMean=("baseMean", "mean"), lfc=("lfc", "mean"), padj=("padj", "min")
)

ORGAN_MAP = {
    "PANC-1": "Pankreas [Kesif]",
    "A549": "Akciger [Kesif]",
    "CFPAC-1": "Pankreas [Dis Dogrulama]",
    "MIA PaCa-2": "Pankreas [Dis Dogrulama]",
    "NCI-H460": "Akciger [Dis Dogrulama]",
    "NCI-H2122": "Akciger [Dis Dogrulama]",
    "SW480": "Kolon [Dis Dogrulama]",
    "KATO III": "Mide [Dis Dogrulama]",
    "hTERT-HPNE": "SAGLIKLI PANKREAS",
}

def eval_pair(sub_cell, da, db):
    sa = sub_cell[sub_cell["drug"] == da].set_index("gene_name")
    sb = sub_cell[sub_cell["drug"] == db].set_index("gene_name")
    if sa.empty or sb.empty:
        return None
    def dir_score(s1, s2):
        op = s1[(s1["padj"] < 0.05) & (s1["lfc"] >= 0.5)]
        n_op = len(op)
        if n_op < 5:
            return 0.0, n_op, 0, 0.0
        l1 = op["lfc"].clip(-6, 6)
        l2 = s2["lfc"].reindex(op.index).fillna(0.0).clip(-6, 6)
        p2 = s2["padj"].reindex(op.index).fillna(1.0)
        trap = -float(np.mean(l1.values * l2.values))
        n_cl = int(np.sum((p2.values < 0.05) & (l2.values <= -0.35)))
        return trap, n_op, n_cl, 100.0 * n_cl / n_op

    t_ab, n_op, n_cl, cl_pct = dir_score(sa, sb)
    t_ba, _, _, _ = dir_score(sb, sa)
    return {
        "trap_AB": t_ab,
        "trap_BA": t_ba,
        "asymmetry": t_ab - t_ba,
        "open_sig": n_op,
        "closed_sig": n_cl,
        "closure_pct": cl_pct,
        "replicated": (t_ab >= 0.35 and (t_ab - t_ba) >= 0.25 and n_cl >= 5),
    }

rows = []
cells_avail = [c for c in ["PANC-1", "A549", "CFPAC-1", "MIA PaCa-2", "NCI-H460", "NCI-H2122", "SW480", "KATO III", "hTERT-HPNE"] if c in set(df_all["cell"])]
for c in cells_avail:
    sc = df_all[df_all["cell"] == c]
    cohort = "SAGLIKLI" if c == "hTERT-HPNE" else ("KESIF" if c in ("PANC-1", "A549") else "DIS_DOGRULAMA")
    for da, db, tag in CHAMPION_PAIRS:
        res = eval_pair(sc, da, db)
        if res is None:
            continue
        rows.append({
            "pair": f"{da} -> {db}",
            "tag": tag,
            "cell": c,
            "organ": ORGAN_MAP.get(c, c),
            "cohort": cohort,
            **res,
        })

vdf = pd.DataFrame(rows)
vdf.to_csv("results/external_validation_fda_traps.csv", index=False)

print("\n================ BAĞIMSIZ DIŞ DOĞRULAMA ÖZETİ (RİBOZOMSUZ, padj<0.05, 5.0 µM) ================")
md = ["# Bağımsız Dış Doğrulama Raporu: FDA/Klinik Sıralı İlaç Tuzakları (Plate 3, 5.0 µM)\n"]
md.append("- Filtre: `baseMean >= 15`, `padj < 0.05`, ribozomal/mitokondriyal/housekeeping genler hariç.\n")

for pair_name, grp in vdf.groupby("pair", sort=False):
    ext_g = grp[grp["cohort"] == "DIS_DOGRULAMA"]
    hp_g = grp[grp["cohort"] == "SAGLIKLI"]
    n_ext = len(ext_g)
    n_rep = int(ext_g["replicated"].sum())
    hp_val = float(hp_g.iloc[0]["trap_AB"]) if not hp_g.empty else np.nan
    ext_mean = float(ext_g["trap_AB"].mean()) if n_ext else np.nan
    print(f"\n>>> [{pair_name}] | Bağımsız Doğrulama: {n_rep}/{n_ext} hat (Ort: {ext_mean:+.2f}) | Sağlıklı HPNE: {hp_val:+.2f}")
    print(grp[["cell", "cohort", "trap_AB", "asymmetry", "closed_sig", "open_sig", "closure_pct", "replicated"]].round(2).to_string(index=False))

    md.append(f"## {pair_name}\n")
    md.append(f"- **Bağımsız dış doğrulama:** {n_rep}/{n_ext} görülmemiş kanser hattı (Ort: `{ext_mean:+.2f}`) | **Sağlıklı (`hTERT-HPNE`):** `{hp_val:+.2f}`\n")
    md.append("| Hücre Hattı | Grup | Tuzak (LFC) | Asimetri | Kapanan Kesin Gen | Kapanma % | Doğrulandı |")
    md.append("|---|---|---:|---:|---:|---:|---|")
    for _, r in grp.iterrows():
        md.append(f"| {r['cell']} | {r['organ']} | {r['trap_AB']:+.2f} | {r['asymmetry']:+.2f} | {int(r['closed_sig'])}/{int(r['open_sig'])} | %{r['closure_pct']:.1f} | {'EVET' if r['replicated'] else '-'} |")
    md.append("")

# --- BÖLÜM 4: YAYIN KALİTESİNDE DIŞ DOĞRULAMA ISI HARİTASI ---
piv = vdf.pivot_table(index="cell", columns="pair", values="trap_AB", aggfunc="mean")
piv_cl = vdf.pivot_table(index="cell", columns="pair", values="closed_sig", aggfunc="mean")
row_order = [c for c in ["PANC-1", "A549", "CFPAC-1", "MIA PaCa-2", "NCI-H460", "NCI-H2122", "SW480", "KATO III", "hTERT-HPNE"] if c in piv.index]
col_order = [f"{a} -> {b}" for a, b, _ in CHAMPION_PAIRS if f"{a} -> {b}" in piv.columns]
piv = piv.loc[row_order, col_order]
piv_cl = piv_cl.loc[row_order, col_order]

fig, ax = plt.subplots(figsize=(13.2, max(5.8, 0.58 * len(piv) + 2.4)))
mat = piv.values
vmax = max(1.0, float(np.nanmax(mat)))
im = ax.imshow(np.nan_to_num(mat, nan=0.0), cmap="RdYlBu_r", aspect="auto", vmin=-0.6, vmax=vmax)

ax.set_xticks(np.arange(len(col_order)))
ax.set_xticklabels(col_order, rotation=24, ha="right", fontsize=8.8, fontweight="bold")
ax.set_yticks(np.arange(len(row_order)))
ylabels = [f"★ {c} ({ORGAN_MAP[c]})" if c == "hTERT-HPNE" else f"{c} ({ORGAN_MAP.get(c, c)})" for c in row_order]
ax.set_yticklabels(ylabels, fontsize=8.8)

for lbl in ax.get_yticklabels():
    t = lbl.get_text()
    if "SAGLIKLI" in t:
        lbl.set_color("#0f766e")
        lbl.set_fontweight("bold")
    elif "Dis Dogrulama" in t:
        lbl.set_color("#1d4ed8")
        lbl.set_fontweight("bold")

# Keşif / Dış Doğrulama / Sağlıklı ayırıcı çizgileri
n_disc = sum(c in ("PANC-1", "A549") for c in row_order)
if 0 < n_disc < len(row_order):
    ax.axhline(n_disc - 0.5, color="#111827", linewidth=1.8, linestyle="-")
if "hTERT-HPNE" in row_order:
    ax.axhline(len(row_order) - 1.5, color="#0f766e", linewidth=2.4, linestyle="--")

for i in range(len(row_order)):
    for j in range(len(col_order)):
        val = mat[i, j]
        cl = piv_cl.values[i, j]
        if np.isnan(val):
            txt = "-"
            color = "#6b7280"
        else:
            txt = f"{val:+.2f}\n({int(cl)} gen)"
            color = "white" if (val > vmax * 0.62 or val < -0.45) else "#111827"
        ax.text(j, i, txt, ha="center", va="center", fontsize=7.6, color=color, fontweight="bold" if txt != "-" else "normal")

plt.colorbar(im, ax=ax, label="Ribozomsuz LFC Tuzak Skoru (+ Kırmızı = Güçlü Tuzak | - Mavi = Kapalı)")
ax.set_title("FDA & Klinik Sıralı İlaç Tuzaklarının Bağımsız Dış Doğrulama ve Sağlıklı Doku Haritası (Plate 3, 5.0 µM)", fontsize=11.2, fontweight="bold")
plt.tight_layout()
fig_path = "results/figures/external_validation_fda_traps.png"
plt.savefig(fig_path)
plt.close()

md.append("![Bağımsız Dış Doğrulama Haritası](figures/external_validation_fda_traps.png)\n")
with open("results/external_validation_fda_traps.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")

print(f"\nGrafik ve rapor kaydedildi: {fig_path}")
subprocess.run(["open", fig_path], check=False)