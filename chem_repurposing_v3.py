import os
import re
import time
import json
import subprocess
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

# Opsiyonel RDKit ve LightGBM otomatik algılama (Python 3.14 uyumlu)
try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, Descriptors, QED
    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except Exception:
    HAS_RDKIT = False

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

os.makedirs("data", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
HK_REGEX = re.compile(r"^(RPL|RPS|MRPL|MRPS|MT-|MALAT1|NEAT1|EEF1|EEF2|TPT1|FTL|FTH1|ACTB|ACTG1|GAPDH|TMSB|HSP90|HSPA|UBA52|FAU|B2M)")

print(f"Motor Durumu -> RDKit: {'AKTİF' if HAS_RDKIT else 'SMILES-FP Yedeği'} | LightGBM: {'AKTİF' if HAS_LGBM else 'Ridge-SVD Yedeği'}", flush=True)

# ==============================================================================
# 1) PLATE 3 VERİSİNDE TÜM İLAÇLARIN KANSER-SEÇİCİ PRIMER & FINISHER SKORLARI
# ==============================================================================
p3_path = "data/plate3_highconf_3lines.parquet"
if not os.path.exists(p3_path):
    raise FileNotFoundError(f"{p3_path} bulunamadı.")

df = pd.read_parquet(p3_path)[["cell", "drug", "gene_name", "baseMean", "lfc", "padj"]].copy()
df = df[~df["gene_name"].astype(str).str.match(HK_REGEX)].copy()
df = df[df["baseMean"] >= 15.0].copy()
df["padj"] = df["padj"].fillna(1.0)
df["cell_clean"] = df["cell"].astype(str).str.strip().map(lambda c: "A549" if c.lower() == "a549" else c)

# Hızlı sözlük önbelleği: cell -> drug -> Series/DataFrame
by_cell = {}
for c, sub in df.groupby("cell_clean"):
    dmap = {}
    for d, g in sub.groupby("drug"):
        g2 = g.groupby("gene_name", as_index=True).agg(lfc=("lfc", "mean"), padj=("padj", "min"))
        dmap[d] = g2
    by_cell[c] = dmap

cells_canc = [c for c in ["PANC-1", "A549"] if c in by_cell]
cell_hlth = next((c for c in by_cell if "hpne" in c.lower()), None)

def find_drug_key(dmap, target_norm):
    for k in dmap:
        if norm(k) == target_norm or target_norm in norm(k):
            return k
    return None

def trap_score(s1, s2):
    op = s1[(s1["padj"] < 0.05) & (s1["lfc"] >= 0.5)]
    if len(op) < 5:
        return 0.0
    l1 = op["lfc"].clip(-6, 6).values
    l2 = s2["lfc"].reindex(op.index).fillna(0.0).clip(-6, 6).values
    return -float(np.mean(l1 * l2))

all_p3_drugs = sorted(set.intersection(*(set(by_cell[c].keys()) for c in cells_canc + ([cell_hlth] if cell_hlth else []))))
print(f"1) Plate 3 ortak ilaç sayısı (PANC-1, A549, hTERT-HPNE): {len(all_p3_drugs)}", flush=True)

abema_key = find_drug_key(by_cell[cells_canc[0]], "abemaciclib")
ly_key = find_drug_key(by_cell[cells_canc[0]], "ly2584702")
azd_key = find_drug_key(by_cell[cells_canc[0]], "azd8055")
ph_key = find_drug_key(by_cell[cells_canc[0]], "ph797804")

p3_rows = []
for d in all_p3_drugs:
    # Görev A: X -> Abemaciclib (Primer adayı)
    if d != abema_key:
        c_scores = [trap_score(by_cell[c][d], by_cell[c][abema_key]) for c in cells_canc]
        h_score = trap_score(by_cell[cell_hlth][d], by_cell[cell_hlth][abema_key]) if cell_hlth else 0.0
        sel_p1 = float(np.mean(c_scores) - max(h_score, 0.0))
        raw_p1 = float(np.mean(c_scores))
    else:
        sel_p1 = raw_p1 = h_score = np.nan

    # Görev B: LY-2584702 -> X (Finisher adayı)
    if d != ly_key:
        c_scores2 = [trap_score(by_cell[c][ly_key], by_cell[c][d]) for c in cells_canc]
        h_score2 = trap_score(by_cell[cell_hlth][ly_key], by_cell[cell_hlth][d]) if cell_hlth else 0.0
        sel_f2 = float(np.mean(c_scores2) - max(h_score2, 0.0))
        raw_f2 = float(np.mean(c_scores2))
    else:
        sel_f2 = raw_f2 = h_score2 = np.nan

    p3_rows.append({
        "drug": d,
        "clean_name": re.sub(r"\s*\([^)]*\)", "", d).strip(),
        "primer_to_Abema_cancer": raw_p1,
        "primer_to_Abema_hpne": h_score,
        "primer_to_Abema_sel": sel_p1,
        "finisher_after_LY_cancer": raw_f2,
        "finisher_after_LY_hpne": h_score2,
        "finisher_after_LY_sel": sel_f2,
    })

df_p3 = pd.DataFrame(p3_rows)

# ==============================================================================
# 2) 32 FDA-ONAYLI KLİNİK ONKOLOJİ İLACI + PUBCHEM 2D SMILES / ÖZELLİK ÇEKİMİ
# ==============================================================================
FDA_PANEL = [
    ("Everolimus", "mTORC1 (FDA)"), ("Temsirolimus", "mTORC1 (FDA)"), ("Sirolimus", "mTORC1 (FDA)"),
    ("Palbociclib", "CDK4/6 (FDA)"), ("Ribociclib", "CDK4/6 (FDA)"), ("Abemaciclib", "CDK4/6 (FDA)"),
    ("Trametinib", "MEK1/2 (FDA)"), ("Cobimetinib", "MEK1/2 (FDA)"), ("Binimetinib", "MEK1/2 (FDA)"),
    ("Alpelisib", "PI3Kα (FDA)"), ("Capivasertib", "AKT (FDA)"), ("Idelalisib", "PI3Kδ (FDA)"),
    ("Dabrafenib", "BRAF (FDA)"), ("Vemurafenib", "BRAF (FDA)"), ("Encorafenib", "BRAF (FDA)"),
    ("Sotorasib", "KRAS G12C (FDA)"), ("Adagrasib", "KRAS G12C (FDA)"),
    ("Ruxolitinib", "JAK1/2 (FDA)"), ("Baricitinib", "JAK1/2 (FDA)"), ("Tofacitinib", "JAK1/3 (FDA)"),
    ("Sorafenib", "Multi-kinase (FDA)"), ("Regorafenib", "Multi-kinase (FDA)"), ("Lenvatinib", "Multi-kinase (FDA)"),
    ("Sunitinib", "Multi-kinase (FDA)"), ("Cabozantinib", "MET/VEGFR (FDA)"), ("Dasatinib", "SRC/ABL (FDA)"),
    ("Osimertinib", "EGFR (FDA)"), ("Erlotinib", "EGFR (FDA)"), ("Lapatinib", "HER2/EGFR (FDA)"),
    ("Venetoclax", "BCL-2 (FDA)"), ("Olaparib", "PARP (FDA)"), ("Vorinostat", "HDAC (FDA)"),
    ("Metformin", "OXPHOS/AMPK (FDA)"), ("Bortezomib", "Proteasome (FDA)"),
]
FDA_MAP = {norm(name): (name, cls) for name, cls in FDA_PANEL}

CACHE_CHEM = "data/pubchem_chem_cache.csv"
chem_cache = {}
if os.path.exists(CACHE_CHEM):
    cdf = pd.read_csv(CACHE_CHEM)
    for _, r in cdf.iterrows():
        chem_cache[str(r["query_name"])] = r.to_dict()

all_queries = sorted(set(df_p3["clean_name"].tolist()) | {n for n, _ in FDA_PANEL})
missing_q = [q for q in all_queries if q not in chem_cache]

def fetch_pubchem_one(name):
    props = "CanonicalSMILES,IsomericSMILES,ConnectivitySMILES,MolecularWeight,XLogP,TPSA,HBondDonorCount,HBondAcceptorCount,RotatableBondCount"
    for attempt in range(3):
        try:
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{quote(name)}/property/{props}/JSON"
            r = requests.get(url, timeout=18)
            if r.status_code == 200:
                p = r.json()["PropertyTable"]["Properties"][0]
                smi = p.get("CanonicalSMILES") or p.get("IsomericSMILES") or p.get("ConnectivitySMILES") or ""
                return {
                    "query_name": name, "cid": p.get("CID"), "smiles": smi,
                    "MW": p.get("MolecularWeight"), "LogP": p.get("XLogP"), "TPSA": p.get("TPSA"),
                    "HBD": p.get("HBondDonorCount"), "HBA": p.get("HBondAcceptorCount"),
                    "RotB": p.get("RotatableBondCount"),
                }
            if r.status_code == 404:
                return {"query_name": name, "cid": np.nan, "smiles": ""}
            time.sleep(0.8 * (attempt + 1))
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return {"query_name": name, "cid": np.nan, "smiles": ""}

if missing_q:
    print(f"2) PubChem 2D kimyasal yapıları çekiliyor ({len(missing_q)} molekül)...", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_pubchem_one, q) for q in missing_q]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            chem_cache[rec["query_name"]] = rec
            if i % 25 == 0 or i == len(missing_q):
                print(f"   [{time.time()-t0:4.1f}s] {i}/{len(missing_q)} molekül tamamlandı...", flush=True)
    pd.DataFrame(list(chem_cache.values())).to_csv(CACHE_CHEM, index=False)
else:
    print(f"2) Yerel PubChem kimya önbelleği yüklendi ({len(chem_cache)} molekül).", flush=True)

# ==============================================================================
# 3) MOLEKÜLER PARMAK İZİ (RDKIT MORGAN VEYA SMILES N-GRAM) + İLAÇ-BENZERLİĞİ
# ==============================================================================
def featurize_molecule(rec):
    smi = str(rec.get("smiles") or "").strip()
    if not smi or smi.lower() == "nan":
        return None
    mw = float(rec.get("MW") or 0.0)
    logp = float(rec.get("LogP") if pd.notna(rec.get("LogP")) else 2.5)
    tpsa = float(rec.get("TPSA") or 0.0)
    hbd = float(rec.get("HBD") or 0.0)
    hba = float(rec.get("HBA") or 0.0)
    rotb = float(rec.get("RotB") or 0.0)

    if HAS_RDKIT:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        fp_obj = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=512)
        fp = np.zeros((512,), dtype=float)
        DataStructs.ConvertToNumpyArray(fp_obj, fp)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        hbd = float(Descriptors.NumHDonors(mol))
        hba = float(Descriptors.NumHAcceptors(mol))
        rotb = float(Descriptors.NumRotatableBonds(mol))
        qed_val = float(QED.qed(mol))
    else:
        # SMILES 2/3/4-gram tabanlı 512-bit deterministik alt-yapı parmak izi
        fp = np.zeros((512,), dtype=float)
        s_pad = f"^{smi}$"
        for n_g in (2, 3, 4):
            for i in range(len(s_pad) - n_g + 1):
                tok = s_pad[i:i+n_g]
                h = 2166136261
                for ch in tok.encode("utf-8"):
                    h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
                fp[h % 512] = 1.0
        # Bickerton QED yaklaşımı (oral ilaç-benzerliği 0..1)
        s_mw = np.exp(-0.5 * ((mw - 380.0) / 140.0) ** 2)
        s_lp = np.exp(-0.5 * ((logp - 2.8) / 2.2) ** 2)
        s_tp = np.exp(-0.5 * ((tpsa - 75.0) / 48.0) ** 2)
        s_hb = np.exp(-0.5 * ((hbd - 1.5) / 2.2) ** 2) * np.exp(-0.5 * ((hba - 5.0) / 3.5) ** 2)
        qed_val = float(np.clip((s_mw * s_lp * s_tp * s_hb) ** 0.25, 0.05, 0.98))

    ro5_viol = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    return {
        "fp": fp, "MW": mw, "LogP": logp, "TPSA": tpsa,
        "HBD": hbd, "HBA": hba, "RotB": rotb, "QED": qed_val, "Ro5_Viol": ro5_viol, "smiles": smi
    }

def tanimoto(a, b):
    inter = float(np.sum((a > 0) & (b > 0)))
    union = float(np.sum((a > 0) | (b > 0)))
    return inter / union if union > 0 else 0.0

mol_feats = {}
for q, rec in chem_cache.items():
    mf = featurize_molecule(rec)
    if mf is not None:
        mol_feats[q] = mf

print(f"3) Moleküler parmak izi çıkarılan bileşik sayısı: {len(mol_feats)}/{len(all_queries)}", flush=True)

# 4 Şampiyon İlacın Tıbbi Kimya Denetimi
champ_names = ["AZD-8055", "Abemaciclib", "LY-2584702", "PH-797804"]
champ_rows = []
for cn in champ_names:
    mf = mol_feats.get(cn)
    if mf:
        champ_rows.append({
            "Drug": cn, "MW": round(mf["MW"], 1), "LogP": round(mf["LogP"], 2),
            "TPSA": round(mf["TPSA"], 1), "HBD": int(mf["HBD"]), "HBA": int(mf["HBA"]),
            "Ro5_Violations": mf["Ro5_Viol"], "QED": round(mf["QED"], 3)
        })
df_champ_chem = pd.DataFrame(champ_rows)
df_champ_chem.to_csv("results/v3_champions_medchem.csv", index=False)
print("\n================ BÖLÜM 1: 4 ŞAMPİYON İLACIN TIBBİ KİMYA (DRUGGABILITY) DENETİMİ ================")
print(df_champ_chem.to_string(index=False))

# ==============================================================================
# 4) SIFIR-SIZINTILI 5-KATLI CV KİMYA-AI (QSAR: SMILES -> TUZAK SKORU)
# ==============================================================================
def build_X(names):
    rows = []
    for nm in names:
        mf = mol_feats[nm]
        phys = np.array([mf["MW"]/500.0, mf["LogP"]/5.0, mf["TPSA"]/140.0, mf["HBD"]/5.0, mf["HBA"]/10.0, mf["RotB"]/10.0, mf["QED"]])
        rows.append(np.concatenate([mf["fp"], phys]))
    return np.asarray(rows, dtype=float)

def fit_predict_cv(X, y, n_splits=5):
    n = len(y)
    rng = np.random.default_rng(42)
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_splits)

    oof_ridge = np.zeros(n)
    oof_lgb = np.zeros(n) if HAS_LGBM else None

    for k in range(n_splits):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(n_splits) if j != k])
        X_tr, y_tr, X_te = X[tr], y[tr], X[te]

        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0) + 1e-6
        Z_tr, Z_te = (X_tr - mu) / sd, (X_te - mu) / sd
        ym = float(y_tr.mean())
        U, s, Vt = np.linalg.svd(Z_tr, full_matrices=False)
        w = Vt.T @ ((s / (s * s + 150.0)) * (U.T @ (y_tr - ym)))
        oof_ridge[te] = ym + (Z_te @ w)

        if HAS_LGBM:
            mdl = lgb.LGBMRegressor(
                n_estimators=80, learning_rate=0.05, num_leaves=7,
                min_child_samples=6, subsample=0.8, colsample_bytree=0.5,
                reg_alpha=1.0, reg_lambda=5.0, random_state=42 + k, verbose=-1
            )
            mdl.fit(X_tr, y_tr)
            oof_lgb[te] = mdl.predict(X_te)

    # Ensemble veya en iyi CV modeli
    if HAS_LGBM:
        oof = 0.5 * oof_ridge + 0.5 * oof_lgb
        model_tag = "LightGBM+Ridge Ensemble"
    else:
        oof = oof_ridge
        model_tag = "Ridge-SVD QSAR"

    r_obs = float(pearsonr(y, oof)[0])
    rho_obs = float(spearmanr(y, oof)[0])
    r_perm = np.array([pearsonr(rng.permutation(y), oof)[0] for _ in range(5000)])
    p_perm = float((np.sum(r_perm >= r_obs - 1e-12) + 1) / 5001)

    # Final tam eğitim
    mu_a, sd_a = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z_a = (X - mu_a) / sd_a
    ym_a = float(y.mean())
    U, s, Vt = np.linalg.svd(Z_a, full_matrices=False)
    w_a = Vt.T @ ((s / (s * s + 150.0)) * (U.T @ (y - ym_a)))
    lgb_a = None
    if HAS_LGBM:
        lgb_a = lgb.LGBMRegressor(
            n_estimators=80, learning_rate=0.05, num_leaves=7,
            min_child_samples=6, subsample=0.8, colsample_bytree=0.5,
            reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1
        )
        lgb_a.fit(X, y)

    def predict_fn(X_new):
        pr = ym_a + (((X_new - mu_a) / sd_a) @ w_a)
        if lgb_a is not None:
            return 0.5 * pr + 0.5 * lgb_a.predict(X_new)
        return pr

    return {"oof": oof, "r": r_obs, "rho": rho_obs, "p_perm": p_perm, "predict": predict_fn, "tag": model_tag}

# Eğitim setlerini hazırla
df_p3["has_chem"] = df_p3["clean_name"].isin(mol_feats)
df_p3["is_fda"] = df_p3["clean_name"].map(lambda s: norm(s) in FDA_MAP)

tr_p1 = df_p3[df_p3["has_chem"] & df_p3["primer_to_Abema_sel"].notna()].reset_index(drop=True)
X_p1, y_p1 = build_X(tr_p1["clean_name"]), tr_p1["primer_to_Abema_sel"].values
res_p1 = fit_predict_cv(X_p1, y_p1)

tr_f2 = df_p3[df_p3["has_chem"] & df_p3["finisher_after_LY_sel"].notna()].reset_index(drop=True)
X_f2, y_f2 = build_X(tr_f2["clean_name"]), tr_f2["finisher_after_LY_sel"].values
res_f2 = fit_predict_cv(X_f2, y_f2)

print(f"\n================ BÖLÜM 2: SIFIR-SIZINTILI 5-FOLD CV KİMYA-AI ({res_p1['tag']}) ================")
print(f">>> Görev 1 — Primer -> Abemaciclib (n={len(y_p1)} bileşik): CV Pearson r = {res_p1['r']:+.3f} | Spearman rho = {res_p1['rho']:+.3f} | Perm. p = {res_p1['p_perm']:.4f}")
print(f">>> Görev 2 — LY-2584702 -> Finisher (n={len(y_f2)} bileşik): CV Pearson r = {res_f2['r']:+.3f} | Spearman rho = {res_f2['rho']:+.3f} | Perm. p = {res_f2['p_perm']:.4f}")

# 5) 34 FDA-ONAYLI İLACIN TAM TARAMASI (AI TAHMİNİ + DOĞRUDAN TAHOE ÖLÇÜMÜ + TANIMOTO)
p3_lookup = {norm(r["clean_name"]): r for _, r in df_p3.iterrows()}
fp_azd = mol_feats["AZD-8055"]["fp"] if "AZD-8055" in mol_feats else None
fp_ph = mol_feats["PH-797804"]["fp"] if "PH-797804" in mol_feats else None

fda_names = [n for n, _ in FDA_PANEL if n in mol_feats]
X_fda = build_X(fda_names)
pred_p1_fda = res_p1["predict"](X_fda)
pred_f2_fda = res_f2["predict"](X_fda)

fda_rows = []
for i, nm in enumerate(fda_names):
    cls = FDA_MAP[norm(nm)][1]
    mf = mol_feats[nm]
    emp = p3_lookup.get(norm(nm))
    emp_p1 = float(emp["primer_to_Abema_sel"]) if (emp is not None and pd.notna(emp["primer_to_Abema_sel"])) else np.nan
    emp_f2 = float(emp["finisher_after_LY_sel"]) if (emp is not None and pd.notna(emp["finisher_after_LY_sel"])) else np.nan
    fda_rows.append({
        "FDA_Drug": nm, "Class": cls, "QED": round(mf["QED"], 3), "Ro5_Viol": mf["Ro5_Viol"],
        "Sim_to_AZD8055": round(tanimoto(mf["fp"], fp_azd), 3) if fp_azd is not None else np.nan,
        "Sim_to_PH797804": round(tanimoto(mf["fp"], fp_ph), 3) if fp_ph is not None else np.nan,
        "AI_Pred_Primer_to_Abema": round(float(pred_p1_fda[i]), 4),
        "Tahoe_Measured_Primer_to_Abema": round(emp_p1, 4) if pd.notna(emp_p1) else np.nan,
        "AI_Pred_Finisher_after_LY": round(float(pred_f2_fda[i]), 4),
        "Tahoe_Measured_Finisher_after_LY": round(emp_f2, 4) if pd.notna(emp_f2) else np.nan,
    })

df_fda = pd.DataFrame(fda_rows)
df_fda.to_csv("results/v3_fda_repurposing_screen.csv", index=False)

# Doğrudan Tahoe Plate 3'te en yüksek skorlu FDA onaylı ilaçları da yazdır
print("\n================ BÖLÜM 3: EN GÜÇLÜ %100 FDA-ONAYLI PRIMER ADAYLARI (X -> Abemaciclib) ================")
top_fda_p1 = df_fda[df_fda["FDA_Drug"] != "Abemaciclib"].sort_values("AI_Pred_Primer_to_Abema", ascending=False)
print(top_fda_p1[["FDA_Drug", "Class", "QED", "Sim_to_AZD8055", "AI_Pred_Primer_to_Abema", "Tahoe_Measured_Primer_to_Abema"]].head(10).to_string(index=False))

print("\n================ BÖLÜM 4: EN GÜÇLÜ %100 FDA-ONAYLI FINISHER ADAYLARI (LY-2584702 -> X) ================")
top_fda_f2 = df_fda.sort_values("AI_Pred_Finisher_after_LY", ascending=False)
print(top_fda_f2[["FDA_Drug", "Class", "QED", "Sim_to_PH797804", "AI_Pred_Finisher_after_LY", "Tahoe_Measured_Finisher_after_LY"]].head(10).to_string(index=False))

# ==============================================================================
# 6) YAYIN KALİTESİNDE 3 PANELLİ KİMYA & FDA YENİDEN KONUMLANDIRMA FİGÜRÜ
# ==============================================================================
fig = plt.figure(figsize=(18.0, 6.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.35], wspace=0.36)

# Panel A: 4 Şampiyon + En İyi 4 FDA Adayı İlaç-Benzerliği (QED & Lipinski)
ax1 = fig.add_subplot(gs[0, 0])
best_fda_4 = top_fda_p1["FDA_Drug"].head(4).tolist()
med_list = champ_names + [d for d in best_fda_4 if d not in champ_names][:4]
qeds = [mol_feats[d]["QED"] for d in med_list if d in mol_feats]
ro5s = [mol_feats[d]["Ro5_Viol"] for d in med_list if d in mol_feats]
m_labels = [d for d in med_list if d in mol_feats]
cols_a = ["#dc2626" if d in champ_names else "#0f766e" for d in m_labels]
ya = np.arange(len(m_labels))[::-1]
ax1.barh(ya, qeds, height=0.62, color=cols_a, alpha=0.88, edgecolor="#111827", linewidth=0.5)
ax1.axvline(0.5, color="#f59e0b", linestyle="--", linewidth=1.2, label="Oral Drug-Likeness (QED = 0.5)")
ax1.set_yticks(ya)
ax1.set_yticklabels(m_labels, fontsize=8.3, fontweight="bold")
for yv, qv, rv in zip(ya, qeds, ro5s):
    tag = "Ro5 ✓" if rv <= 1 else f"Ro5 ({rv}v)"
    ax1.text(qv + 0.02, yv, f"{qv:.2f} | {tag}", va="center", fontsize=7.4, fontweight="bold", color="#0f172a")
ax1.set_xlim(0, 1.18)
ax1.set_xlabel("Quantitative Estimate of Drug-Likeness (QED)", fontsize=8.6, fontweight="bold")
ax1.set_title("A. Medicinal Chemistry & Oral Druggability\n(Red: Champions | Teal: Top FDA Twins)", fontsize=9.8, fontweight="bold")
ax1.legend(loc="lower right", fontsize=7.4)
ax1.grid(axis="x", linestyle=":", alpha=0.45)

# Panel B: Sıfır-Sızıntılı 5-Katlı CV Kimya-AI Doğrulaması (En yüksek r olan görev)
ax2 = fig.add_subplot(gs[0, 1])
if res_p1["r"] >= res_f2["r"]:
    yt, yp, names_b, r_b, rho_b, p_b = y_p1, res_p1["oof"], tr_p1["clean_name"].values, res_p1["r"], res_p1["rho"], res_p1["p_perm"]
    title_b = "B. Structure-to-Trap AI (Primer → Abemaciclib)"
    hl_set = {"AZD-8055", "LY-2584702", "Everolimus", "Trametinib", "Sirolimus", "Alpelisib"}
else:
    yt, yp, names_b, r_b, rho_b, p_b = y_f2, res_f2["oof"], tr_f2["clean_name"].values, res_f2["r"], res_f2["rho"], res_f2["p_perm"]
    title_b = "B. Structure-to-Trap AI (LY-2584702 → Finisher)"
    hl_set = {"PH-797804", "Abemaciclib", "Trametinib", "Everolimus", "Palbociclib"}

ax2.scatter(yt, yp, s=36, color="#64748b", alpha=0.72, edgecolors="#111827", linewidths=0.4, label=f"Plate 3 Drugs (n={len(yt)})")
hi_idx = [i for i, nm in enumerate(names_b) if nm in hl_set or yt[i] >= np.percentile(yt, 94)]
ax2.scatter(yt[hi_idx], yp[hi_idx], s=68, color="#dc2626", edgecolors="#111827", linewidths=0.7, zorder=5, label="Top / Benchmark Drugs")
for i in hi_idx[:7]:
    ax2.annotate(names_b[i], (yt[i], yp[i]), xytext=(4, 3), textcoords="offset points", fontsize=7.0, fontweight="bold", color="#991b1b")
sl, ic = np.polyfit(yt, yp, 1)
xs = np.linspace(float(yt.min()), float(yt.max()), 50)
ax2.plot(xs, sl * xs + ic, color="#0f766e", linewidth=1.8)
ax2.set_xlabel("Actual Tahoe-100M Selective Trap Score", fontsize=8.6, fontweight="bold")
ax2.set_ylabel("5-Fold Out-of-Fold Predicted Score (SMILES)", fontsize=8.6, fontweight="bold")
ax2.set_title(f"{title_b}\n5-Fold CV r = {r_b:+.2f}, ρ = {rho_b:+.2f} (Perm. p = {p_b:.4f})", fontsize=9.6, fontweight="bold")
ax2.legend(loc="lower right", fontsize=7.4)
ax2.grid(linestyle=":", alpha=0.45)

# Panel C: %100 FDA-Onaylı Klinik Yeniden Konumlandırma Sıralaması (Top 12)
ax3 = fig.add_subplot(gs[0, 2])
top12 = top_fda_p1.head(12).iloc[::-1].reset_index(drop=True)
yc = np.arange(len(top12))
c_bars = ["#0f766e" if pd.notna(v) else "#2563eb" for v in top12["Tahoe_Measured_Primer_to_Abema"]]
ax3.barh(yc, top12["AI_Pred_Primer_to_Abema"], height=0.64, color=c_bars, alpha=0.88, edgecolor="#111827", linewidth=0.5)
ax3.set_yticks(yc)
ax3.set_yticklabels([f"{r['FDA_Drug']} [{r['Class'].replace(' (FDA)', '')}]" for _, r in top12.iterrows()], fontsize=7.7, fontweight="bold")
for i, r in top12.iterrows():
    emp_txt = f" | Tahoe: {r['Tahoe_Measured_Primer_to_Abema']:+.2f}" if pd.notna(r["Tahoe_Measured_Primer_to_Abema"]) else " | AI New"
    ax3.text(r["AI_Pred_Primer_to_Abema"] + 0.002, i, f"{r['AI_Pred_Primer_to_Abema']:+.3f}{emp_txt}",
             va="center", fontsize=6.9, fontweight="bold", color="#0f172a")
ax3.set_xlim(min(0.0, float(top12["AI_Pred_Primer_to_Abema"].min()) - 0.01),
             float(top12["AI_Pred_Primer_to_Abema"].max()) * 1.48)
ax3.axvline(0, color="#111827", linewidth=0.8)
ax3.set_xlabel("Predicted Selective Primer Score (→ FDA Abemaciclib)", fontsize=8.6, fontweight="bold")
ax3.set_title("C. 100% FDA-Approved Clinic-Ready Primer Candidates\n(Teal: Measured in Tahoe | Blue: Novel AI Predictions)", fontsize=9.6, fontweight="bold")
ax3.grid(axis="x", linestyle=":", alpha=0.45)

fig.subplots_adjust(left=0.10, right=0.97, top=0.87, bottom=0.13, wspace=0.40)
fig_path = "results/figures/v3_chem_fda_repurposing.png"
plt.savefig(fig_path, bbox_inches="tight", pad_inches=0.22)
plt.close()
print(f"\nGrafik kaydedildi: {fig_path}")
subprocess.run(["open", fig_path], check=False)