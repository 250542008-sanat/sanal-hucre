#!/usr/bin/env python3
"""
SeqTrap v2.0 — Open-Source Asymmetric Sequential Drug Trap Discovery Engine.
Computes zero-noise, ribosome-depleted directional trap scores T(A -> B),
order asymmetry (A -> B vs. B -> A), and healthy-tissue selectivity on
differential expression tables (Parquet/CSV).
"""
import argparse
import math
import re
import numpy as np
import pandas as pd

HK_REGEX = re.compile(
    r"^(RPL|RPS|MRPL|MRPS|MT-|MALAT1|NEAT1|EEF1|EEF2|TPT1|FTL|FTH1|ACTB|ACTG1|GAPDH|TMSB|HSP90|HSPA|UBA52|FAU|B2M)"
)

def load_data(path, min_basemean=15.0):
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    if "log2FoldChange" in df.columns and "lfc" not in df.columns:
        df = df.rename(columns={"log2FoldChange": "lfc"})
    if "Cell_Name_Vevo" in df.columns and "cell" not in df.columns:
        df = df.rename(columns={"Cell_Name_Vevo": "cell"})
    df = df[~df["gene_name"].astype(str).str.match(HK_REGEX)].copy()
    if "baseMean" in df.columns:
        df = df[df["baseMean"] >= min_basemean].copy()
    df["padj"] = df["padj"].fillna(1.0)
    return df

def score_ordered_pair(sub_cell, drug_a, drug_b, lfc_thresh=0.5, padj_thresh=0.05):
    sa = sub_cell[sub_cell["drug"] == drug_a].set_index("gene_name")
    sb = sub_cell[sub_cell["drug"] == drug_b].set_index("gene_name")
    if sa.empty or sb.empty:
        return None
    def _trap(s1, s2):
        op = s1[(s1["padj"] < padj_thresh) & (s1["lfc"] >= lfc_thresh)]
        if len(op) < 5:
            return 0.0, len(op), 0
        l1 = op["lfc"].clip(-6, 6)
        l2 = s2["lfc"].reindex(op.index).fillna(0.0).clip(-6, 6)
        p2 = s2["padj"].reindex(op.index).fillna(1.0)
        n_cl = int(((p2 < padj_thresh) & (l2 <= -0.35)).sum())
        return -float(np.mean(l1.values * l2.values)), len(op), n_cl
    t_ab, op_ab, cl_ab = _trap(sa, sb)
    t_ba, _, _ = _trap(sb, sa)
    return {"trap_AB": t_ab, "trap_BA": t_ba, "asymmetry": t_ab - t_ba, "open_AB": op_ab, "closed_AB": cl_ab}

def sign_test_p(k, n):
    return sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n) if n > 0 else np.nan

def main():
    ap = argparse.ArgumentParser(description="SeqTrap v2.0: Asymmetric Sequential Drug Trap Scorer")
    ap.add_argument("--data", default="data/pan50_4drugs_plate3.parquet", help="Parquet or CSV perturbation file")
    ap.add_argument("--drug-a", required=True, help="Primer drug A name")
    ap.add_argument("--drug-b", required=True, help="Finisher drug B name")
    ap.add_argument("--healthy", default="hTERT-HPNE", help="Non-malignant control cell line name")
    ap.add_argument("--out", default="", help="Optional output CSV path")
    args = ap.parse_args()

    df = load_data(args.data)
    rows = []
    for cell, sub in df.groupby("cell"):
        res = score_ordered_pair(sub, args.drug_a, args.drug_b)
        if res:
            rows.append({"cell": cell, "tissue": "HEALTHY" if args.healthy.lower() in cell.lower() else "CANCER", **res})
    out_df = pd.DataFrame(rows).sort_values("trap_AB", ascending=False)
    if out_df.empty:
        print("No matching drug pair found in dataset.")
        return

    canc = out_df[out_df["tissue"] == "CANCER"]
    hlth = out_df[out_df["tissue"] == "HEALTHY"]
    n_pos = int((canc["trap_AB"] > 0).sum())
    print(f"=== SeqTrap v2.0 | {args.drug_a} -> {args.drug_b} ===")
    print(f"Cancer Positive: {n_pos}/{len(canc)} (Sign-test p = {sign_test_p(n_pos, len(canc)):.2e})")
    print(f"Mean Cancer T(A->B): {canc['trap_AB'].mean():+.3f} | Mean Reverse T(B->A): {canc['trap_BA'].mean():+.3f}")
    if not hlth.empty:
        print(f"Healthy Control ({args.healthy}): {hlth['trap_AB'].iloc[0]:+.3f}")
    print("
" + out_df.round(4).to_string(index=False))
    if args.out:
        out_df.to_csv(args.out, index=False)
        print(f"
Saved to {args.out}")

if __name__ == "__main__":
    main()
