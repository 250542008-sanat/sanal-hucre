"""
virtual_screening.py
====================
4. Aşama — Sanal Tarama (Virtual Screening), Belirsizlik Tahmini,
Ablation Özeti ve Öznitelik Önem Çıkarımı.

Bu modül:
1. Genişletilmiş Tahoe-100M bağlam imzasına sahip 44 kanonik ilaç × 11 ortak
   hücre hattı uzayında DrugComb'da daha önce hiç birlikte test edilmemiş
   tüm (Drug1, Drug2, Cell_Line) üçlülerini çıkarır (1,779 yeni aday).
2. 5-Fold Drug-Group CV ile eğitilen 5 ayrı model_v3 (Tahoe-100M + Mekanistik
   Etkileşim + RDKit + Düzenli LightGBM) modelinden oluşan ensemble ile:
   - Synergy_ZIP ortalama tahmini (pred_ZIP) ve belirsizlik skoru (std_ZIP),
   - CSS ortalama tahmini (pred_CSS) ve belirsizlik skoru (std_CSS) hesaplar.
3. Aynı 5-fold ensemble eğitiminden:
   - Out-of-fold test tahminlerini (data/model_v3_oof_predictions.parquet),
   - 5-fold ortalama öznitelik gain/split önemlerini (data/model_v3_feature_importance.csv),
   - Yalnızca RDKit both_cold ablation sonucunu birleştirerek
     results/ablation_both_cold_summary.csv tablosunu kaydeder.
4. Yüksek sinerji öngörülen, belirsizliği düşük ve cos_sim ≈ 0 (ortogonal) olan
   en iyi 10 yeni kombinasyonu results/novel_candidates.csv dosyasına yazar.
"""

from __future__ import annotations

import itertools
import os
from typing import Dict, List, Sequence, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from tdc.multi_pred import DrugSyn

from baseline_test import compute_metrics
from model_v2_multimodal import (
    PHYSCHEM_NAMES,
    SymmetricChemPairFeaturizer,
    _encode_cell_context_for_tree,
    _split_inner_drug_val,
    compute_rdkit_drug_features,
)
from model_v3 import MechanisticContextBioFeaturizer
from splits import canonicalize_drug_name
from tahoe_matcher import normalize_cell_line


def build_feature_metadata(n_bio_svd: int = 16, n_chem_svd: int = 16) -> Tuple[List[str], List[str]]:
    """
    Model v3 öznitelik vektöründeki 152 sütunun her biri için okunabilir isim ve
    öznitelik ailesi ('Mekanistik Etkileşim', 'Tahoe-100M SVD', 'RDKit Kimya',
    'Hücre Bağlamı') döndürür.
    """
    names: List[str] = []
    families: List[str] = []

    # 1. Biyoloji SVD Toplam, Mutlak Fark, Çarpım (3 * n_bio_svd)
    for prefix in ("Tahoe_SVD_Toplam", "Tahoe_SVD_Fark", "Tahoe_SVD_Carpim"):
        for i in range(1, n_bio_svd + 1):
            names.append(f"{prefix}_{i:02d}")
            families.append("Tahoe-100M SVD")

    # 2. Mekanistik Pertürbasyon Etkileşim Skalerleri (17) + Bağlam Bayrakları (2)
    mech_scalars = [
        "Mekanistik: cos_sim",
        "Mekanistik: pearson_r",
        "Mekanistik: l2_dist",
        "Mekanistik: rel_l2_dist",
        "Mekanistik: norm_diff",
        "Mekanistik: dot_scaled",
        "Mekanistik: min_norm",
        "Mekanistik: max_norm",
        "Mekanistik: sum_norm",
        "Mekanistik: same_up_ratio",
        "Mekanistik: same_down_ratio",
        "Mekanistik: same_sign_ratio",
        "Mekanistik: opp_sign_ratio",
        "Mekanistik: active_co_ratio",
        "Mekanistik: active_same_sign",
        "Mekanistik: active_opp_sign",
        "Mekanistik: jaccard_top_genes",
        "Tahoe: both_has_ctx",
        "Tahoe: any_has_ctx",
    ]
    for s_name in mech_scalars:
        names.append(s_name)
        families.append("Tahoe-100M SVD" if s_name.startswith("Tahoe:") else "Mekanistik Etkileşim")

    # 3. RDKit Kimya (Morgan SVD 16 + 10 Fizikokimyasal = 26 -> Toplam, Fark, Çarpım = 78 + 4 skaler)
    chem_u_names = [f"MorganSVD_{i:02d}" for i in range(1, n_chem_svd + 1)] + list(PHYSCHEM_NAMES)
    for prefix in ("RDKit_Toplam", "RDKit_Fark", "RDKit_Carpim"):
        for u_name in chem_u_names:
            names.append(f"{prefix}_{u_name}")
            families.append("RDKit Kimya")

    for s_name in (
        "RDKit: Morgan_Tanimoto",
        "RDKit: Min_Bit_Sayisi",
        "RDKit: Max_Bit_Sayisi",
        "RDKit: Fizikokimya_CosSim",
    ):
        names.append(s_name)
        families.append("RDKit Kimya")

    # 4. Hücre Hattı Bağlamı (3)
    for c_name in ("Hücre: Bazal_Hedef_Ort", "Hücre: Bazal_Hedef_Std", "Hücre: Kimlik_Kodu"):
        names.append(c_name)
        families.append("Hücre Bağlamı")

    return names, families


def _select_representative_drug_names(dc_df: pd.DataFrame) -> Dict[str, str]:
    """
    Her kanonik ilaç için DrugComb'daki en temiz/kısa gösterim adını seçer
    (örn. 'ADM HYDROCHLORIDE' yerine 'DOXORUBICIN').
    """
    pairs = pd.concat(
        [
            dc_df[["Drug1_ID"]].rename(columns={"Drug1_ID": "raw_id"}),
            dc_df[["Drug2_ID"]].rename(columns={"Drug2_ID": "raw_id"}),
        ],
        ignore_index=True,
    ).dropna()
    pairs["canon"] = pairs["raw_id"].astype(str).map(canonicalize_drug_name)
    counts = pairs.groupby(["canon", "raw_id"]).size().reset_index(name="n")

    rep_map: Dict[str, str] = {}
    for canon, grp in counts.groupby("canon"):
        # En kısa adı (ve eşitlikte en yüksek frekansı) tercih et
        grp_sorted = grp.assign(name_len=grp["raw_id"].astype(str).str.len()).sort_values(
            ["name_len", "n"], ascending=[True, False]
        )
        rep_map[str(canon)] = str(grp_sorted.iloc[0]["raw_id"])
    return rep_map


def build_untested_candidates(
    dc_df: pd.DataFrame,
    sig_ctx: pd.DataFrame,
    cell_matches_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Genişletilmiş Tahoe-100M bağlam matrisindeki 44 kanonik ilaç × 11 hücre hattı
    kombinasyonları arasından DrugComb'da daha önce hiç birlikte test edilmemiş
    (Drug1, Drug2, Cell_Line) üçlülerini oluşturur.
    """
    ctx_drugs = sorted({str(i[0]) for i in sig_ctx.index})
    ctx_norm_cells = sorted({str(i[1]) for i in sig_ctx.index})

    norm_to_dc_cell = dict(
        zip(
            cell_matches_df["normalized_cell"].astype(str),
            cell_matches_df["drugcomb_cell_line"].astype(str),
        )
    )
    covered_dc_cells = sorted([norm_to_dc_cell[nc] for nc in ctx_norm_cells if nc in norm_to_dc_cell])

    c1_all = dc_df["Drug1_ID"].astype(str).map(canonicalize_drug_name)
    c2_all = dc_df["Drug2_ID"].astype(str).map(canonicalize_drug_name)
    cells_all = dc_df["Cell_Line_ID"].astype(str)

    tested_triplets: Set[Tuple[str, str, str]] = set()
    tested_pairs_any_cell: Set[Tuple[str, str]] = set()
    for a, b, cell in zip(c1_all, c2_all, cells_all):
        u, v = (a, b) if a <= b else (b, a)
        tested_triplets.add((u, v, cell))
        tested_pairs_any_cell.add((u, v))

    rep_names = _select_representative_drug_names(dc_df)

    rows: List[Dict[str, object]] = []
    for d1, d2 in itertools.combinations(ctx_drugs, 2):
        u, v = (d1, d2) if d1 <= d2 else (d2, d1)
        never_any = (u, v) not in tested_pairs_any_cell
        for dc_cell in covered_dc_cells:
            if (u, v, dc_cell) not in tested_triplets:
                rows.append(
                    {
                        "Drug1_ID": rep_names.get(u, u.upper()),
                        "Drug2_ID": rep_names.get(v, v.upper()),
                        "Cell_Line_ID": dc_cell,
                        "canon_1": u,
                        "canon_2": v,
                        "norm_cell": normalize_cell_line(dc_cell),
                        "never_tested_any_cell": bool(never_any),
                    }
                )

    cand_df = pd.DataFrame(rows).reset_index(drop=True)
    return cand_df


def _fit_fold_v3_lgbm(
    train_canons: Sequence[str],
    train_df: pd.DataFrame,
    test_single_df: pd.DataFrame,
    test_both_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    sig_global: pd.DataFrame,
    sig_ctx: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    target_col: str,
    fold_seed: int,
    n_components: int = 16,
) -> Tuple[
    lgb.LGBMRegressor,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Tek bir CV katlaması için iç ilaç doğrulamalı Düzenli LightGBM model_v3 eğitir
    ve test_single, test_both ile cand_df üzerinde tahmin + meta verileri döndürür.
    """
    in_canons, in_tr, in_val_both, in_val_all = _split_inner_drug_val(
        train_canons, train_df, seed=fold_seed + 200
    )
    C_in_tr, [C_in_vb, C_in_va] = _encode_cell_context_for_tree(
        in_tr, [in_val_both, in_val_all], target_col
    )
    y_in_tr = in_tr[target_col].to_numpy(dtype=float)
    y_in_vb = in_val_both[target_col].to_numpy(dtype=float)
    y_in_va = in_val_all[target_col].to_numpy(dtype=float)

    best_score = float("inf")
    best_cfg = {"w": 0.85, "num_leaves": 7, "reg_lambda": 50.0, "n_estimators": 100}

    for w in (0.7, 1.0):
        fe_b_in = MechanisticContextBioFeaturizer(n_components=n_components, blend_w=w).fit(
            in_canons, in_tr, sig_global, sig_ctx
        )
        fe_c_in = SymmetricChemPairFeaturizer(n_components=n_components).fit(
            in_canons, in_tr, fp_df, phys_df
        )
        Xb_tr, _ = fe_b_in.transform(in_tr)
        Xb_vb, _ = fe_b_in.transform(in_val_both)
        Xb_va, _ = fe_b_in.transform(in_val_all)

        X_in_tr = np.hstack([Xb_tr, fe_c_in.transform(in_tr), C_in_tr])
        X_in_vb = np.hstack([Xb_vb, fe_c_in.transform(in_val_both), C_in_vb])
        X_in_va = np.hstack([Xb_va, fe_c_in.transform(in_val_all), C_in_va])
        cat_idx = X_in_tr.shape[1] - 1

        for num_leaves in (7, 11):
            for reg_lambda in (15.0, 50.0):
                m = lgb.LGBMRegressor(
                    n_estimators=320,
                    learning_rate=0.03,
                    max_depth=3,
                    num_leaves=num_leaves,
                    min_child_samples=80,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.6,
                    reg_alpha=5.0,
                    reg_lambda=reg_lambda,
                    random_state=42,
                    n_jobs=4,
                    verbose=-1,
                )
                m.fit(
                    X_in_tr,
                    y_in_tr,
                    eval_set=[(X_in_va, y_in_va)],
                    categorical_feature=[cat_idx],
                    callbacks=[lgb.early_stopping(25, verbose=False)],
                )
                best_iter = max(35, int(m.best_iteration_ or 90))
                rmse_vb = float(np.sqrt(mean_squared_error(y_in_vb, m.predict(X_in_vb))))
                rmse_va = float(np.sqrt(mean_squared_error(y_in_va, m.predict(X_in_va))))
                score = 0.5 * rmse_vb + 0.5 * rmse_va
                if score < best_score:
                    best_score = score
                    best_cfg = {
                        "w": w,
                        "num_leaves": num_leaves,
                        "reg_lambda": reg_lambda,
                        "n_estimators": best_iter,
                    }

    fe_b = MechanisticContextBioFeaturizer(
        n_components=n_components, blend_w=float(best_cfg["w"])
    ).fit(train_canons, train_df, sig_global, sig_ctx)
    fe_c = SymmetricChemPairFeaturizer(n_components=n_components).fit(
        train_canons, train_df, fp_df, phys_df
    )

    Xb_tr, _ = fe_b.transform(train_df)
    Xb_ts, meta_ts = fe_b.transform(test_single_df)
    Xb_tb, meta_tb = fe_b.transform(test_both_df)
    Xb_ca, meta_ca = fe_b.transform(cand_df)

    C_tr, [C_ts, C_tb, C_ca] = _encode_cell_context_for_tree(
        train_df, [test_single_df, test_both_df, cand_df], target_col
    )

    X_tr = np.hstack([Xb_tr, fe_c.transform(train_df), C_tr])
    X_ts = np.hstack([Xb_ts, fe_c.transform(test_single_df), C_ts])
    X_tb = np.hstack([Xb_tb, fe_c.transform(test_both_df), C_tb])
    X_ca = np.hstack([Xb_ca, fe_c.transform(cand_df), C_ca])

    final_model = lgb.LGBMRegressor(
        n_estimators=int(best_cfg["n_estimators"]),
        learning_rate=0.03,
        max_depth=3,
        num_leaves=int(best_cfg["num_leaves"]),
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=5.0,
        reg_lambda=float(best_cfg["reg_lambda"]),
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    final_model.fit(
        X_tr,
        train_df[target_col].to_numpy(dtype=float),
        categorical_feature=[X_tr.shape[1] - 1],
    )

    return (
        final_model,
        final_model.predict(X_ts),
        final_model.predict(X_tb),
        final_model.predict(X_ca),
        meta_ts,
        meta_tb,
        meta_ca,
    )


def _compute_rdkit_only_both_cold_ablation(
    sub_17: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    unique_canons: np.ndarray,
    n_splits: int = 5,
    n_components: int = 16,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Aynı 17 ortak hücre hattı 5-Fold CV bölmesi üzerinde 'Yalnızca RDKit + Düzenli LGBM'
    both_cold ablation skorlarını hesaplar (ablation_comparison.png için tam eşdeğer kıyaslama).
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows: List[Dict[str, object]] = []

    for target_col in ("CSS", "Synergy_ZIP"):
        df_t = sub_17.dropna(subset=[target_col]).reset_index(drop=True)
        for fold_idx, (tr_idx, te_idx) in enumerate(kf.split(unique_canons), start=1):
            d_tr = set(unique_canons[tr_idx])
            d_te = set(unique_canons[te_idx])
            c1_tr = df_t["canon_1"].isin(d_tr)
            c2_tr = df_t["canon_2"].isin(d_tr)
            c1_te = df_t["canon_1"].isin(d_te)
            c2_te = df_t["canon_2"].isin(d_te)

            train_df = df_t[c1_tr & c2_tr].reset_index(drop=True)
            test_both = df_t[c1_te & c2_te].reset_index(drop=True)
            in_canons, in_tr, in_val_both, in_val_all = _split_inner_drug_val(
                sorted(d_tr), train_df, seed=seed + fold_idx * 10 + 200
            )

            fe_in = SymmetricChemPairFeaturizer(n_components=n_components).fit(
                in_canons, in_tr, fp_df, phys_df
            )
            C_in_tr, [C_in_vb, C_in_va] = _encode_cell_context_for_tree(
                in_tr, [in_val_both, in_val_all], target_col
            )
            X_in_tr = np.hstack([fe_in.transform(in_tr), C_in_tr])
            X_in_vb = np.hstack([fe_in.transform(in_val_both), C_in_vb])
            X_in_va = np.hstack([fe_in.transform(in_val_all), C_in_va])

            best_score = float("inf")
            best_cfg = {"num_leaves": 7, "reg_lambda": 50.0, "n_estimators": 100}
            for num_leaves in (7, 11):
                for reg_lambda in (15.0, 50.0):
                    m = lgb.LGBMRegressor(
                        n_estimators=320,
                        learning_rate=0.03,
                        max_depth=3,
                        num_leaves=num_leaves,
                        min_child_samples=80,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.6,
                        reg_alpha=5.0,
                        reg_lambda=reg_lambda,
                        random_state=42,
                        n_jobs=4,
                        verbose=-1,
                    )
                    m.fit(
                        X_in_tr,
                        in_tr[target_col].to_numpy(dtype=float),
                        eval_set=[(X_in_va, in_val_all[target_col].to_numpy(dtype=float))],
                        categorical_feature=[X_in_tr.shape[1] - 1],
                        callbacks=[lgb.early_stopping(25, verbose=False)],
                    )
                    best_iter = max(35, int(m.best_iteration_ or 90))
                    r_vb = float(
                        np.sqrt(
                            mean_squared_error(
                                in_val_both[target_col].to_numpy(dtype=float),
                                m.predict(X_in_vb),
                            )
                        )
                    )
                    r_va = float(
                        np.sqrt(
                            mean_squared_error(
                                in_val_all[target_col].to_numpy(dtype=float),
                                m.predict(X_in_va),
                            )
                        )
                    )
                    sc = 0.5 * r_vb + 0.5 * r_va
                    if sc < best_score:
                        best_score = sc
                        best_cfg = {
                            "num_leaves": num_leaves,
                            "reg_lambda": reg_lambda,
                            "n_estimators": best_iter,
                        }

            fe_tr = SymmetricChemPairFeaturizer(n_components=n_components).fit(
                sorted(d_tr), train_df, fp_df, phys_df
            )
            C_tr, [C_tb] = _encode_cell_context_for_tree(train_df, [test_both], target_col)
            X_tr = np.hstack([fe_tr.transform(train_df), C_tr])
            X_tb = np.hstack([fe_tr.transform(test_both), C_tb])

            final_m = lgb.LGBMRegressor(
                n_estimators=int(best_cfg["n_estimators"]),
                learning_rate=0.03,
                max_depth=3,
                num_leaves=int(best_cfg["num_leaves"]),
                min_child_samples=80,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.6,
                reg_alpha=5.0,
                reg_lambda=float(best_cfg["reg_lambda"]),
                random_state=42,
                n_jobs=4,
                verbose=-1,
            )
            final_m.fit(
                X_tr,
                train_df[target_col].to_numpy(dtype=float),
                categorical_feature=[X_tr.shape[1] - 1],
            )
            met = compute_metrics(
                test_both[target_col].to_numpy(dtype=float), final_m.predict(X_tb)
            )
            rows.append(
                {
                    "target": target_col,
                    "fold": fold_idx,
                    "rmse": met["rmse"],
                    "pearson": met["pearson"],
                    "spearman": met["spearman"],
                }
            )

    df_rd = pd.DataFrame(rows)
    agg = (
        df_rd.groupby("target")
        .agg(
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            pearson_mean=("pearson", "mean"),
            pearson_std=("pearson", "std"),
            spearman_mean=("spearman", "mean"),
            spearman_std=("spearman", "std"),
        )
        .reset_index()
    )
    agg["model_short"] = "Yalnızca RDKit\n(Kimya)"
    return agg


def run_virtual_screening(
    data_dir: str = "./data",
    results_dir: str = "./results",
    global_sig_path: str = "./data/tahoe_drug_signatures.parquet",
    v3_ctx_path: str = "./data/tahoe_context_signatures.parquet",
    n_splits: int = 5,
    n_components: int = 16,
    seed: int = 42,
) -> pd.DataFrame:
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, "figures"), exist_ok=True)

    sig_global = pd.read_parquet(global_sig_path)
    sig_global.index = sig_global.index.astype(str)
    sig_ctx = pd.read_parquet(v3_ctx_path)

    cell_matches = pd.read_csv(os.path.join(data_dir, "tahoe_drugcomb_cell_matches.csv"))
    matched_dc_cells = set(cell_matches["drugcomb_cell_line"].astype(str))
    available_drugs = set(sig_global.index)

    dc_df = DrugSyn(name="DrugComb", path=data_dir).get_data().copy()
    dc_df["canon_1"] = dc_df["Drug1_ID"].astype(str).map(canonicalize_drug_name)
    dc_df["canon_2"] = dc_df["Drug2_ID"].astype(str).map(canonicalize_drug_name)
    dc_df["norm_cell"] = dc_df["Cell_Line_ID"].astype(str).map(normalize_cell_line)

    sub_17 = dc_df[
        dc_df["canon_1"].isin(available_drugs)
        & dc_df["canon_2"].isin(available_drugs)
        & dc_df["Cell_Line_ID"].isin(matched_dc_cells)
    ].reset_index(drop=True)

    fp_df, phys_df = compute_rdkit_drug_features(sub_17, radius=2, n_bits=1024)
    cand_df = build_untested_candidates(dc_df, sig_ctx, cell_matches)

    print("\n=== Sanal Tarama (Virtual Screening) Uzayı ===")
    print(f"Eşleşen ortak hücreler     : {cand_df['Cell_Line_ID'].nunique()} hücre hattı")
    print(f"Test edilmemiş aday üçlü   : {len(cand_df):,} (Drug1, Drug2, Cell_Line)")
    print(
        f"Hiçbir hücrede test edilmeyen çift: "
        f"{cand_df[cand_df['never_tested_any_cell']][['canon_1', 'canon_2']].drop_duplicates().shape[0]} çift "
        f"({int(cand_df['never_tested_any_cell'].sum()):,} üçlü)"
    )

    feat_names, feat_families = build_feature_metadata(n_bio_svd=n_components, n_chem_svd=n_components)
    unique_canons = np.array(sorted(set(sub_17["canon_1"]) | set(sub_17["canon_2"])))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # 1) Synergy_ZIP 5-Fold Ensemble + OOF + Öznitelik Önemi
    zip_cand_preds: List[np.ndarray] = []
    css_cand_preds: List[np.ndarray] = []
    oof_rows: List[pd.DataFrame] = []
    imp_rows: List[Dict[str, object]] = []
    cand_meta_last = None

    for target_col in ("Synergy_ZIP", "CSS"):
        df_t = sub_17.dropna(subset=[target_col]).reset_index(drop=True)
        for fold_idx, (tr_idx, te_idx) in enumerate(kf.split(unique_canons), start=1):
            d_tr = set(unique_canons[tr_idx])
            d_te = set(unique_canons[te_idx])
            c1_tr = df_t["canon_1"].isin(d_tr)
            c2_tr = df_t["canon_2"].isin(d_tr)
            c1_te = df_t["canon_1"].isin(d_te)
            c2_te = df_t["canon_2"].isin(d_te)

            train_df = df_t[c1_tr & c2_tr].reset_index(drop=True)
            test_single = df_t[(c1_te & c2_tr) | (c1_tr & c2_te)].reset_index(drop=True)
            test_both = df_t[c1_te & c2_te].reset_index(drop=True)

            model, p_ts, p_tb, p_ca, m_ts, m_tb, m_ca = _fit_fold_v3_lgbm(
                sorted(d_tr),
                train_df,
                test_single,
                test_both,
                cand_df,
                sig_global,
                sig_ctx,
                fp_df,
                phys_df,
                target_col,
                fold_seed=seed + fold_idx * 10,
                n_components=n_components,
            )

            if target_col == "Synergy_ZIP":
                zip_cand_preds.append(p_ca)
                cand_meta_last = m_ca

                gain_vals = model.booster_.feature_importance(importance_type="gain")
                split_vals = model.booster_.feature_importance(importance_type="split")
                assert len(gain_vals) == len(feat_names), (
                    f"Öznitelik sayısı uyuşmuyor: {len(gain_vals)} != {len(feat_names)}"
                )
                for f_name, f_fam, g_v, s_v in zip(feat_names, feat_families, gain_vals, split_vals):
                    imp_rows.append(
                        {
                            "fold": fold_idx,
                            "feature": f_name,
                            "family": f_fam,
                            "gain": float(g_v),
                            "split": float(s_v),
                        }
                    )

                for reg_name, t_df, preds, m_df in (
                    ("single_cold", test_single, p_ts, m_ts),
                    ("both_cold", test_both, p_tb, m_tb),
                ):
                    part = t_df[
                        ["Drug1_ID", "Drug2_ID", "Cell_Line_ID", "canon_1", "canon_2", "Synergy_ZIP"]
                    ].copy()
                    part["pred_Synergy_ZIP"] = preds
                    part["regime"] = reg_name
                    part["fold"] = fold_idx
                    for col in (
                        "cos_sim",
                        "l2_dist",
                        "dot_scaled",
                        "same_sign_ratio",
                        "opp_sign_ratio",
                        "both_has_ctx",
                    ):
                        part[col] = m_df[col].to_numpy()
                    oof_rows.append(part)
            else:
                css_cand_preds.append(p_ca)

    # Aday tahminleri + belirsizlik (5-fold std)
    zip_mat = np.vstack(zip_cand_preds)  # (5, N_cand)
    css_mat = np.vstack(css_cand_preds)  # (5, N_cand)

    cand_out = cand_df.copy()
    cand_out["pred_ZIP"] = np.mean(zip_mat, axis=0)
    cand_out["std_ZIP"] = np.std(zip_mat, axis=0, ddof=1)
    cand_out["pred_CSS"] = np.mean(css_mat, axis=0)
    cand_out["std_CSS"] = np.std(css_mat, axis=0, ddof=1)

    assert cand_meta_last is not None
    for col in ("cos_sim", "l2_dist", "dot_scaled", "same_sign_ratio", "opp_sign_ratio"):
        cand_out[col] = cand_meta_last[col].to_numpy()

    cand_out["discovery_score"] = (
        cand_out["pred_ZIP"] - 0.5 * cand_out["std_ZIP"] - 2.0 * np.abs(cand_out["cos_sim"])
    )

    all_out_path = os.path.join(results_dir, "all_untested_predictions.csv")
    cand_out.sort_values("discovery_score", ascending=False).to_csv(all_out_path, index=False)

    # Ortogonal (|cos_sim| <= 0.15) ve düşük belirsizlikli adayları filtrele
    std_q50 = float(cand_out["std_ZIP"].quantile(0.50))
    filtered = cand_out[
        (np.abs(cand_out["cos_sim"]) <= 0.15) & (cand_out["std_ZIP"] <= std_q50)
    ].sort_values("discovery_score", ascending=False)

    # Çeşitlilik kuralı: Aynı (canon_1, canon_2) çiftinden en fazla 2 hücre hattı
    selected_rows = []
    pair_counts: Dict[Tuple[str, str], int] = {}
    for _, row in filtered.iterrows():
        pair_key = (str(row["canon_1"]), str(row["canon_2"]))
        if pair_counts.get(pair_key, 0) >= 2:
            continue
        pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1
        selected_rows.append(row)
        if len(selected_rows) == 10:
            break

    if len(selected_rows) < 10:
        std_q75 = float(cand_out["std_ZIP"].quantile(0.75))
        filtered = cand_out[
            (np.abs(cand_out["cos_sim"]) <= 0.15) & (cand_out["std_ZIP"] <= std_q75)
        ].sort_values("discovery_score", ascending=False)
        selected_rows = []
        pair_counts = {}
        for _, row in filtered.iterrows():
            pair_key = (str(row["canon_1"]), str(row["canon_2"]))
            if pair_counts.get(pair_key, 0) >= 2:
                continue
            pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1
            selected_rows.append(row)
            if len(selected_rows) == 10:
                break

    top10_df = pd.DataFrame(selected_rows).reset_index(drop=True)
    top10_df.insert(0, "rank", np.arange(1, len(top10_df) + 1))

    novel_path = os.path.join(results_dir, "novel_candidates.csv")
    top10_cols = [
        "rank",
        "Drug1_ID",
        "Drug2_ID",
        "Cell_Line_ID",
        "pred_ZIP",
        "std_ZIP",
        "pred_CSS",
        "cos_sim",
        "opp_sign_ratio",
        "l2_dist",
        "discovery_score",
        "never_tested_any_cell",
    ]
    top10_df[top10_cols].to_csv(novel_path, index=False)

    # OOF ve Öznitelik Önem dosyalarını kaydet
    oof_df = pd.concat(oof_rows, ignore_index=True)
    oof_path = os.path.join(data_dir, "model_v3_oof_predictions.parquet")
    oof_df.to_parquet(oof_path, index=False)

    imp_raw = pd.DataFrame(imp_rows)
    imp_sum = (
        imp_raw.groupby(["feature", "family"], as_index=False)
        .agg(
            gain_mean=("gain", "mean"),
            gain_std=("gain", "std"),
            split_mean=("split", "mean"),
            split_std=("split", "std"),
        )
        .sort_values("gain_mean", ascending=False)
        .reset_index(drop=True)
    )
    imp_path = os.path.join(data_dir, "model_v3_feature_importance.csv")
    imp_sum.to_csv(imp_path, index=False)

    # Ablation özeti (both_cold @ 17 ortak hücre hattı)
    rdkit_ablation = _compute_rdkit_only_both_cold_ablation(
        sub_17, fp_df, phys_df, unique_canons, n_splits=n_splits, n_components=n_components, seed=seed
    )
    v3_cv = pd.read_csv(os.path.join(data_dir, "model_v3_cv.csv"))
    v3_sub = v3_cv[(v3_cv["subset"] == "17_common_cells") & (v3_cv["regime"] == "both_cold")].copy()
    name_map = {
        "One-Hot ID + Ridge (Kontrol)": "One-Hot ID\n(Kontrol)",
        "Model v3 Yalnızca Biyoloji (Geniş+Etkileşim) + LGBM": "Yalnızca Tahoe-100M\n(Biyoloji)",
        "Model v3 Multi-Modal (Geniş+Etkileşim+RDKit) + LGBM": "Model v3 Multi-Modal\n(+ Etkileşim)",
    }
    v3_sub = v3_sub[v3_sub["model"].isin(name_map.keys())].copy()
    v3_sub["model_short"] = v3_sub["model"].map(name_map)
    ablation_df = pd.concat(
        [
            v3_sub[
                ["target", "model_short", "rmse_mean", "rmse_std", "pearson_mean", "pearson_std", "spearman_mean", "spearman_std"]
            ],
            rdkit_ablation[
                ["target", "model_short", "rmse_mean", "rmse_std", "pearson_mean", "pearson_std", "spearman_mean", "spearman_std"]
            ],
        ],
        ignore_index=True,
    )
    ablation_path = os.path.join(results_dir, "ablation_both_cold_summary.csv")
    ablation_df.to_csv(ablation_path, index=False)

    print(
        f"\n=== Sanal Tarama: En İyi 10 Yeni (Test Edilmemiş) Ortogonal Kombinasyon "
        f"(|cos_sim|<=0.15, std_ZIP<={std_q50:.3f}) ==="
    )
    disp_cols = [
        "rank",
        "Drug1_ID",
        "Drug2_ID",
        "Cell_Line_ID",
        "pred_ZIP",
        "std_ZIP",
        "pred_CSS",
        "cos_sim",
        "opp_sign_ratio",
        "never_tested_any_cell",
    ]
    print(top10_df[disp_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n[Kayıt] En iyi 10 yeni aday        : {os.path.abspath(novel_path)}")
    print(f"[Kayıt] Tüm 1,779 aday tahmini     : {os.path.abspath(all_out_path)}")
    print(f"[Kayıt] OOF tahminler (grafik için): {os.path.abspath(oof_path)}")
    print(f"[Kayıt] Öznitelik önemi            : {os.path.abspath(imp_path)}")
    print(f"[Kayıt] Both-Cold Ablation özeti   : {os.path.abspath(ablation_path)}")

    return top10_df


if __name__ == "__main__":
    run_virtual_screening()
