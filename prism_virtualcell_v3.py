import os
import re
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

os.makedirs("results/figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 180
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

# 1) Diskteki önbellekleri anında yükle (indirme yok)
df_prism = pd.read_csv("data/depmap_prism_4drugs.csv")
df_crispr = pd.read_csv("data/depmap_crispr_core.csv")
df_model = pd.read_csv("data/depmap_model.csv")
atlas = pd.read_csv("results/v2_pan50_atlas.csv")

col_lower = {c.lower(): c for c in df_model.columns}
id_c = col_lower.get("modelid") or col_lower.get("depmap_id")
name_c = col_lower.get("celllinename") or col_lower.get("ccle_name")
strip_c = col_lower.get("strippedcelllinename") or col_lower.get("stripped_cell_line_name") or name_c
lin_c = col_lower.get("oncotreelineage") or col_lower.get("lineage")

meta = df_model[[id_c, name_c, strip_c]].copy()
meta.columns = ["ModelID", "CellName", "Stripped"]
meta["Lineage"] = df_model[lin_c] if lin_c else "Unknown"
meta["norm_strip"] = meta["Stripped"].map(norm)
meta["norm_name"] = meta["CellName"].map(norm)

ox_cols = [g for g in ["COX7B", "COX4I1", "NDUFA13", "NDUFB10", "ATP5PD", "UQCRB"] if g in df_crispr.columns]
auto_cols = [g for g in ["OPTN", "JAK1", "STAT5B", "BCAS3"] if g in df_crispr.columns]
cdk_cols = [g for g in ["CDK4", "CDK6"] if g in df_crispr.columns]

feat_df = df_crispr.merge(meta, on="ModelID", how="left").copy()
feat_df["OXPHOS_Core"] = feat_df[ox_cols].mean(axis=1)
feat_df["Autophagy_JAK"] = feat_df[auto_cols].mean(axis=1)
feat_df["CDK4_6"] = feat_df[cdk_cols].mean(axis=1)

FEAT_COLS = [c for c in ["KRAS", "BRAF", "MTOR", "RPS6KB1", "MAPK14", "CDK4_6", "GPX4", "OXPHOS_Core", "Autophagy_JAK"] if c in feat_df.columns]
for c in FEAT_COLS:
    feat_df[c] = feat_df[c].fillna(feat_df[c].median())

# 2) PRISM Fiziksel İlaç Öldürme Özeti
prism_merged = df_prism.merge(feat_df[["ModelID", "CellName", "Lineage", "KRAS", "BRAF", "GPX4"]], on="ModelID", how="inner")
prism_merged["driver"] = np.where(prism_merged["KRAS"] <= -0.5, "KRAS-addicted",
                         np.where(prism_merged["BRAF"] <= -0.5, "BRAF-addicted", "Other"))

print("================ BÖLÜM 1: DEPMAP PRISM FİZİKSEL İLAÇ ÖLDÜRME ÖZETİ ================")
prism_summary = []
for dname in ["AZD-8055", "Abemaciclib", "LY-2584702", "PH-797804"]:
    sub = prism_merged[prism_merged["drug"] == dname]
    if sub.empty:
        continue
    med_all = float(sub["prism_lfc"].median())
    pct_kill = 100.0 * float((sub["prism_lfc"] <= -1.0).mean())
    vk = sub[sub["driver"] == "KRAS-addicted"]["prism_lfc"].values
    vb = sub[sub["driver"] == "BRAF-addicted"]["prism_lfc"].values
    p_kb = float(mannwhitneyu(vk, vb, alternative="two-sided")[1]) if (len(vk) >= 3 and len(vb) >= 3) else np.nan
    prism_summary.append({
        "drug": dname, "n_lines": len(sub), "median_viab_lfc": round(med_all, 3),
        "pct_strong_kill_lt_m1": round(pct_kill, 1),
        "KRAS_med": round(float(np.median(vk)), 3) if len(vk) else np.nan,
        "BRAF_med": round(float(np.median(vb)), 3) if len(vb) else np.nan,
        "p_KRAS_vs_BRAF": p_kb
    })
prism_sum_df = pd.DataFrame(prism_summary)
prism_sum_df.to_csv("results/v3_prism_physical_summary.csv", index=False)
print(prism_sum_df.to_string(index=False))

# 3) Sıfır-Sızıntılı Nested-LOOCV Sanal Hücre AI Modeli
def fit_ridge_svd(Z_tr, yc, alpha):
    U, s, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    return Vt.T @ ((s / (s * s + alpha)) * (U.T @ yc))

def select_alpha_inner_loo(Z_tr, yc, alphas=(0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0)):
    U, s, _ = np.linalg.svd(Z_tr, full_matrices=False)
    n = len(yc)
    uty = U.T @ yc
    best_a, best_mse = alphas[0], np.inf
    for a in alphas:
        d = (s * s) / (s * s + a)
        y_hat = U @ (d * uty)
        h_diag = np.sum((U * U) * d[None, :], axis=1) + (1.0 / n)
        denom = np.clip(1.0 - h_diag, 1e-4, None)
        mse = float(np.mean(((yc - y_hat) / denom) ** 2))
        if mse < best_mse:
            best_mse, best_a = mse, a
    return best_a, best_mse

def nested_loocv_ridge(X, y):
    n = len(y)
    oof = np.zeros(n)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        X_tr, y_tr = X[mask], y[mask]
        X_te = X[i:i+1]

        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0) + 1e-8
        Z_tr = (X_tr - mu) / sd
        Z_te = (X_te - mu) / sd

        y_mean = float(y_tr.mean())
        yc = y_tr - y_mean
        best_a, _ = select_alpha_inner_loo(Z_tr, yc)
        w = fit_ridge_svd(Z_tr, yc, best_a)
        oof[i] = y_mean + float(np.asarray(Z_te @ w).item())

    r_obs = float(pearsonr(y, oof)[0])
    rho_obs = float(spearmanr(y, oof)[0])
    rng = np.random.default_rng(42)
    r_perm = np.array([pearsonr(rng.permutation(y), oof)[0] for _ in range(5000)])
    p_perm = float((np.sum(r_perm >= r_obs - 1e-12) + 1) / 5001)
    mae = float(np.mean(np.abs(y - oof)))

    mu_all = X.mean(axis=0)
    sd_all = X.std(axis=0) + 1e-8
    Z_all = (X - mu_all) / sd_all
    y_mean_all = float(y.mean())
    best_a_all, _ = select_alpha_inner_loo(Z_all, y - y_mean_all)
    w_all = fit_ridge_svd(Z_all, y - y_mean_all, best_a_all)
    return {
        "oof": oof, "r": r_obs, "rho": rho_obs, "p_perm": p_perm, "mae": mae,
        "mu": mu_all, "sd": sd_all, "y_mean": y_mean_all, "w": w_all, "alpha": best_a_all
    }

atlas_canc = atlas[atlas["tissue"] == "CANCER"].copy()
atlas_canc["ncell"] = atlas_canc["cell"].map(norm)

def match_depmap_row(nc):
    m = feat_df[(feat_df["norm_strip"] == nc) | (feat_df["norm_name"] == nc)]
    return m.iloc[0] if not m.empty else None

print("\n================ BÖLÜM 2: SIFIR-SIZINTILI NESTED-LOOCV SANAL HÜCRE AI ================")
ai_models = {}
all_X = feat_df[FEAT_COLS].values

for pair_name in ["AZD-8055 -> Abemaciclib", "LY-2584702 -> PH-797804"]:
    sub = atlas_canc[atlas_canc["pair"] == pair_name].copy()
    matched_X, matched_y, matched_cells = [], [], []
    for _, r in sub.iterrows():
        dm = match_depmap_row(r["ncell"])
        if dm is not None:
            matched_X.append(dm[FEAT_COLS].values.astype(float))
            matched_y.append(float(r["trap_AB"]))
            matched_cells.append(r["cell"])
    X_arr = np.asarray(matched_X, dtype=float)
    y_arr = np.asarray(matched_y, dtype=float)
    res = nested_loocv_ridge(X_arr, y_arr)
    res["cells"] = matched_cells
    res["y_true"] = y_arr
    ai_models[pair_name] = res

    Z_1178 = (all_X - res["mu"]) / res["sd"]
    col_pred = "pred_Arm1_AZD_Abema" if "AZD" in pair_name else "pred_Arm2_LY_PH"
    feat_df[col_pred] = res["y_mean"] + (Z_1178 @ res["w"])

    top_w = sorted(zip(FEAT_COLS, res["w"]), key=lambda t: abs(t[1]), reverse=True)[:4]
    print(f"\n>>> [{pair_name}] (n = {len(y_arr)} eğitim/LOOCV hattı)")
    print(f"    Nested-LOOCV Pearson r = {res['r']:+.3f} | Spearman rho = {res['rho']:+.3f} | Permütasyon p = {res['p_perm']:.4f} | MAE = {res['mae']:.4f}")
    print("    En Baskın Biyolojik Ağırlıklar:", ", ".join(f"{k}: {v:+.3f}" for k, v in top_w))

pred_out = feat_df[["ModelID", "CellName", "Lineage", "KRAS", "BRAF", "GPX4", "OXPHOS_Core",
                    "pred_Arm1_AZD_Abema", "pred_Arm2_LY_PH"]].copy()
pred_out.to_csv("results/v3_virtualcell_1178_predictions.csv", index=False)

lin_stats = pred_out.groupby("Lineage").agg(
    n_lines=("ModelID", "count"),
    arm1_mean=("pred_Arm1_AZD_Abema", "mean"),
    arm2_mean=("pred_Arm2_LY_PH", "mean"),
    kras_pct=("KRAS", lambda s: 100.0 * (s <= -0.5).mean()),
    braf_pct=("BRAF", lambda s: 100.0 * (s <= -0.5).mean()),
).reset_index()
lin_stats = lin_stats[(lin_stats["n_lines"] >= 15) & (lin_stats["Lineage"].notna()) & (~lin_stats["Lineage"].isin(["Unknown", "Normal", "Fibroblast"]))]
lin_stats = lin_stats.sort_values("arm1_mean", ascending=False).reset_index(drop=True)
lin_stats.to_csv("results/v3_virtualcell_lineage_ranking.csv", index=False)

print("\n================ BÖLÜM 3: 1.178 KANSER HATTINDA ORGAN BAZLI SANAL TARAMA ================")
print(lin_stats.round(3).head(12).to_string(index=False))

# 4) Yayın Kalitesinde 3 Panelli v3.0 Figürü
fig = plt.figure(figsize=(17.6, 6.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.05, 1.32], wspace=0.33)

ax1 = fig.add_subplot(gs[0, 0])
avail_drugs = [d for d in ["AZD-8055", "Abemaciclib", "LY-2584702", "PH-797804"] if d in set(prism_merged["drug"])]
x_d = np.arange(len(avail_drugs))
w = 0.25
for j, (drv, col) in enumerate([("KRAS-addicted", "#dc2626"), ("BRAF-addicted", "#7c3aed"), ("Other", "#94a3b8")]):
    meds = [float(prism_merged[(prism_merged["drug"] == d) & (prism_merged["driver"] == drv)]["prism_lfc"].median()) for d in avail_drugs]
    ax1.bar(x_d + (j - 1) * w, meds, width=w, color=col, alpha=0.90, edgecolor="#111827", linewidth=0.5, label=drv)
for i, d in enumerate(avail_drugs):
    n_d = int((prism_merged["drug"] == d).sum())
    ax1.text(i, 0.30, f"n={n_d}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#334155")
ax1.axhline(0, color="#111827", linewidth=0.9)
ax1.axhline(-1.0, color="#991b1b", linestyle="--", linewidth=1.2, label="Strong Single-Agent Kill (-1.0)")
ax1.set_xticks(x_d)
ax1.set_xticklabels([d.replace("-", "-\n") if len(d) > 9 else d for d in avail_drugs], fontsize=8.3, fontweight="bold")
ax1.set_ylim(-4.1, 0.65)
ax1.set_ylabel("PRISM Physical Viability (log2FC)\n(More Negative = Stronger Killing)", fontsize=8.6, fontweight="bold")
ax1.set_title("A. Independent Physical Drug Viability\n(Broad DepMap PRISM 24Q2 Screen)", fontsize=10.0, fontweight="bold")
ax1.legend(loc="lower right", fontsize=7.3)
ax1.grid(axis="y", linestyle=":", alpha=0.45)

ax2 = fig.add_subplot(gs[0, 1])
best_pair = max(ai_models.keys(), key=lambda k: ai_models[k]["r"])
m = ai_models[best_pair]
yt, yp = m["y_true"], m["oof"]
ax2.scatter(yt, yp, s=75, color="#0f766e", edgecolors="#111827", linewidths=0.8, zorder=5)
lo = min(float(yt.min()), float(yp.min())) - 0.04
hi = max(float(yt.max()), float(yp.max())) + 0.04
ax2.plot([lo, hi], [lo, hi], color="#64748b", linestyle="--", linewidth=1.2, label="Ideal Prediction (y = x)")
slope, intercept = np.polyfit(yt, yp, 1)
xs_fit = np.linspace(float(yt.min()), float(yt.max()), 50)
ax2.plot(xs_fit, slope * xs_fit + intercept, color="#dc2626", linewidth=1.8, alpha=0.85)
for x0, y0, cname in zip(yt, yp, m["cells"]):
    ax2.annotate(cname, (x0, y0), xytext=(4, 3), textcoords="offset points", fontsize=7.2, fontweight="bold", color="#1e293b")
ax2.set_xlabel("Actual Tahoe-100M Trap Score", fontsize=8.8, fontweight="bold")
ax2.set_ylabel("Out-of-Fold Predicted Score (Nested LOOCV)", fontsize=8.8, fontweight="bold")
ax2.set_title(
    f"B. Zero-Leakage Virtual Cell AI ({best_pair.split(' ')[0]}→{best_pair.split(' ')[-1]})\n"
    f"Nested-LOOCV r = {m['r']:+.2f}, ρ = {m['rho']:+.2f} (Perm. p = {m['p_perm']:.4f})",
    fontsize=9.6, fontweight="bold"
)
ax2.legend(loc="lower right", fontsize=7.6)
ax2.grid(linestyle=":", alpha=0.45)

ax3 = fig.add_subplot(gs[0, 2])
top_lin = lin_stats.head(14).iloc[::-1].reset_index(drop=True)
y_l = np.arange(len(top_lin))
ax3.barh(y_l + 0.18, top_lin["arm1_mean"], height=0.34, color="#dc2626", alpha=0.90, edgecolor="#111827", linewidth=0.4,
         label="Arm 1: AZD-8055 → Abemaciclib (Pred.)")
ax3.barh(y_l - 0.18, top_lin["arm2_mean"], height=0.34, color="#7c3aed", alpha=0.88, edgecolor="#111827", linewidth=0.4,
         label="Arm 2: LY-2584702 → PH-797804 (Pred.)")
ax3.set_yticks(y_l)
ax3.set_yticklabels([f"{r['Lineage']} (n={int(r['n_lines'])})" for _, r in top_lin.iterrows()], fontsize=7.8, fontweight="bold")
ax3.axvline(0, color="#111827", linewidth=0.8)
ax3.set_xlabel("Virtual Cell Predicted Sequential Trap Score", fontsize=8.8, fontweight="bold")
ax3.set_title(f"C. Pan-Cancer Virtual Screening Across {len(feat_df)} Human Tumors\n(Top 14 Solid & Hematologic Lineages)", fontsize=9.8, fontweight="bold")
ax3.legend(loc="lower right", fontsize=7.4)
ax3.grid(axis="x", linestyle=":", alpha=0.45)

plt.tight_layout()
fig_path = "results/figures/v3_prism_virtualcell.png"
plt.savefig(fig_path, bbox_inches="tight", pad_inches=0.22)
plt.close()
print(f"\nGrafik kaydedildi: {fig_path}")
subprocess.run(["open", fig_path], check=False)