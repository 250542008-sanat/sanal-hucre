"""
model_v3.py
===========
Model v3: Genişletilmiş Hücre Hattı Bağlamı (%65+ Kapsam) + Mekanistik
Pertürbasyon Etkileşim Öznitelikleri + Multi-Modal (Tahoe-100M + RDKit) Analizi.

Bu modül:
1. İki ilacın aynı hücre hattındaki 1,000 genlik pertürbasyon vektörleri
   arasında mekanistik etkileşim öznitelikleri üretir:
   - cos_sim(v1, v2), pearson_r(v1, v2)
   - l2_dist(v1, v2), rel_l2_dist, norm_diff, dot(v1, v2)
   - sign_agreement (same_up, same_down, same_sign, opp_sign,
     active_co_ratio, active_same_sign, active_opp_sign, jaccard_top_genes)
2. 5-Fold Drug-Group CV (seed=42) üzerinde aynı katlamalarda şunları kıyaslar:
   - One-Hot ID + Ridge (Kontrol)
   - Model v2 (%16 Kapsam, Ctx+RDKit) + Düzenli LGBM
   - Model v3 Yalnızca Biyoloji (Geniş Kapsam + Mekanistik) + Düzenli LGBM
   - Model v3 Multi-Modal (Geniş Kapsam + Mekanistik + RDKit) + Ridge
   - Model v3 Multi-Modal (Geniş Kapsam + Mekanistik + RDKit) + Düzenli LGBM
3. Out-of-fold tahminler üzerinden hata analizi (bağlam var vs fallback) ve
   test setinde en yüksek Synergy_ZIP öngörülen + gerçekte sinerjik çıkan
   ilk 5 (Drug1, Drug2, Cell_Line) üçlüsünü listeler.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tdc.multi_pred import DrugSyn

from baseline_test import compute_metrics, evaluate_onehot_ridge_baseline
from model_v2_context import SymmetricContextBioPairFeaturizer
from model_v2_multimodal import (
    SymmetricChemPairFeaturizer,
    _encode_cell_context_for_tree,
    _split_inner_drug_val,
    compute_rdkit_drug_features,
    summarize_and_print_cv,
)
from splits import canonicalize_drug_name
from tahoe_matcher import normalize_cell_line


class MechanisticContextBioFeaturizer:
    """
    Genişletilmiş hücre bağlamı + mekanistik pertürbasyon etkileşim öznitelik çıkarıcı.

    TruncatedSVD ve StandardScaler yalnızca eğitim ilaçlarının (D_train_fold)
    hem genel hem de bağlama özgü vektörleri üzerinde fit edilir (sıfır test sızıntısı).
    Çiftler için 16-boyutlu SVD simetrik birleşimi (48 öznitelik) +
    16 mekanistik skaler + 2 bağlam kapsam bayrağı = 66 öznitelik üretir.
    """

    def __init__(
        self,
        n_components: int = 16,
        blend_w: float = 0.85,
        random_state: int = 42,
    ) -> None:
        self.requested_components = n_components
        self.blend_w = blend_w
        self.random_state = random_state
        self.gene_scaler: Optional[StandardScaler] = None
        self.svd: Optional[TruncatedSVD] = None
        self.emb_scaler: Optional[StandardScaler] = None
        self.pair_scaler: Optional[StandardScaler] = None
        self.global_raw: Dict[str, np.ndarray] = {}
        self.global_z: Dict[str, np.ndarray] = {}
        self.ctx_raw: Dict[Tuple[str, str], np.ndarray] = {}
        self.ctx_z: Dict[Tuple[str, str], np.ndarray] = {}

    def fit(
        self,
        train_canons: Sequence[str],
        train_df: pd.DataFrame,
        sig_global: pd.DataFrame,
        sig_ctx: pd.DataFrame,
    ) -> "MechanisticContextBioFeaturizer":
        tr_set = set(train_canons)
        tr_list = sorted(tr_set)
        n_comp = min(self.requested_components, max(2, len(tr_list) - 2), sig_global.shape[1] - 1)

        # SVD yalnızca eğitim ilaçlarının (hem genel hem bağlam) profilleri üzerinde fit edilir
        S_global_tr = sig_global.loc[tr_list].to_numpy(dtype=np.float64)
        ctx_tr_rows: List[np.ndarray] = []
        for i, idx_tuple in enumerate(sig_ctx.index):
            if str(idx_tuple[0]) in tr_set:
                ctx_tr_rows.append(sig_ctx.iloc[i].to_numpy(dtype=np.float64))

        S_fit = np.vstack([S_global_tr] + ctx_tr_rows) if ctx_tr_rows else S_global_tr
        self.gene_scaler = StandardScaler().fit(S_fit)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        Z_fit = self.svd.fit_transform(self.gene_scaler.transform(S_fit))
        self.emb_scaler = StandardScaler().fit(Z_fit)

        # Tüm genel imzaları önbelleğe al
        S_all = sig_global.to_numpy(dtype=np.float64)
        Z_all = self.emb_scaler.transform(self.svd.transform(self.gene_scaler.transform(S_all)))
        for i, d_name in enumerate(sig_global.index):
            key = str(d_name)
            self.global_raw[key] = S_all[i]
            self.global_z[key] = Z_all[i]

        # Tüm bağlam imzalarını aynı uzaya projekte et
        ctx_vals = sig_ctx.to_numpy(dtype=np.float64)
        blended_list: List[np.ndarray] = []
        valid_keys: List[Tuple[str, str]] = []
        for i, idx_tuple in enumerate(sig_ctx.index):
            d_key = str(idx_tuple[0])
            c_key = str(idx_tuple[1])
            if d_key not in self.global_raw:
                continue
            v_ctx = self.blend_w * ctx_vals[i] + (1.0 - self.blend_w) * self.global_raw[d_key]
            blended_list.append(v_ctx)
            valid_keys.append((d_key, c_key))

        if blended_list:
            B_arr = np.vstack(blended_list)
            Z_ctx = self.emb_scaler.transform(self.svd.transform(self.gene_scaler.transform(B_arr)))
            for i, key in enumerate(valid_keys):
                self.ctx_raw[key] = B_arr[i]
                self.ctx_z[key] = Z_ctx[i]

        raw_train, _ = self.build_pair_matrix_and_meta(train_df)
        self.pair_scaler = StandardScaler().fit(raw_train)
        return self

    def _lookup_vecs(
        self, canons: Sequence[str], norm_cells: Sequence[str]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z_list = []
        v_list = []
        has_ctx = []
        for d, c in zip(canons, norm_cells):
            key = (d, c)
            if key in self.ctx_z:
                z_list.append(self.ctx_z[key])
                v_list.append(self.ctx_raw[key])
                has_ctx.append(1.0)
            else:
                z_list.append(self.global_z[d])
                v_list.append(self.global_raw[d])
                has_ctx.append(0.0)
        return np.vstack(z_list), np.vstack(v_list), np.asarray(has_ctx, dtype=np.float32)

    def build_pair_matrix_and_meta(self, df: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
        c1 = df["canon_1"].tolist()
        c2 = df["canon_2"].tolist()
        nc = df["norm_cell"].tolist()

        Z1, V1, h1 = self._lookup_vecs(c1, nc)
        Z2, V2, h2 = self._lookup_vecs(c2, nc)
        n_genes = float(V1.shape[1])

        # a) Yön benzerliği
        n1 = np.linalg.norm(V1, axis=1)
        n2 = np.linalg.norm(V2, axis=1)
        dot_raw = np.sum(V1 * V2, axis=1)
        cos_sim = dot_raw / ((n1 + 1e-8) * (n2 + 1e-8))

        v1_c = V1 - V1.mean(axis=1, keepdims=True)
        v2_c = V2 - V2.mean(axis=1, keepdims=True)
        pearson_12 = np.sum(v1_c * v2_c, axis=1) / (
            (np.linalg.norm(v1_c, axis=1) + 1e-8) * (np.linalg.norm(v2_c, axis=1) + 1e-8)
        )

        # b) L2 mesafesi, bağıl mesafe, büyüklük farkı ve ölçekli iç çarpım
        l2_dist = np.linalg.norm(V1 - V2, axis=1)
        rel_l2_dist = l2_dist / (n1 + n2 + 1e-8)
        norm_diff = np.abs(n1 - n2)
        dot_scaled = dot_raw / n_genes
        min_norm = np.minimum(n1, n2)
        max_norm = np.maximum(n1, n2)
        sum_norm = np.linalg.norm(V1 + V2, axis=1)

        # c) Sign agreement (aynı yön / zıt yön / aktif gen kesişimi)
        same_up = np.mean((V1 > 0.0) & (V2 > 0.0), axis=1)
        same_down = np.mean((V1 < 0.0) & (V2 < 0.0), axis=1)
        same_sign = same_up + same_down
        opp_sign = np.mean((V1 * V2) < 0.0, axis=1)

        act1 = np.abs(V1) > 0.1
        act2 = np.abs(V2) > 0.1
        act_both = act1 & act2
        act_co_ratio = np.mean(act_both, axis=1)
        act_both_cnt = np.maximum(np.sum(act_both, axis=1), 1.0)
        act_same = np.sum(act_both & ((V1 * V2) > 0.0), axis=1) / act_both_cnt
        act_opp = np.sum(act_both & ((V1 * V2) < 0.0), axis=1) / act_both_cnt

        top1 = np.abs(V1) > 0.15
        top2 = np.abs(V2) > 0.15
        jaccard_top = np.sum(top1 & top2, axis=1) / np.maximum(np.sum(top1 | top2, axis=1), 1.0)

        both_has_ctx = (h1 * h2).astype(np.float32)
        any_has_ctx = np.maximum(h1, h2).astype(np.float32)

        scalars = np.column_stack(
            [
                cos_sim,
                pearson_12,
                l2_dist,
                rel_l2_dist,
                norm_diff,
                dot_scaled,
                min_norm,
                max_norm,
                sum_norm,
                same_up,
                same_down,
                same_sign,
                opp_sign,
                act_co_ratio,
                act_same,
                act_opp,
                jaccard_top,
                both_has_ctx,
                any_has_ctx,
            ]
        )

        feats = np.hstack([Z1 + Z2, np.abs(Z1 - Z2), Z1 * Z2, scalars]).astype(np.float32)
        meta_df = pd.DataFrame(
            {
                "cos_sim": cos_sim,
                "l2_dist": l2_dist,
                "dot_scaled": dot_scaled,
                "same_sign_ratio": same_sign,
                "opp_sign_ratio": opp_sign,
                "both_has_ctx": both_has_ctx.astype(bool),
                "any_has_ctx": any_has_ctx.astype(bool),
            }
        )
        return feats, meta_df

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
        assert self.pair_scaler is not None
        raw, meta_df = self.build_pair_matrix_and_meta(df)
        return self.pair_scaler.transform(raw).astype(np.float32), meta_df


def _build_features_for_spec(
    spec_key: str,
    fit_canons: Sequence[str],
    fit_df: pd.DataFrame,
    eval_dfs: Sequence[pd.DataFrame],
    sig_global: pd.DataFrame,
    sig_ctx_v2: pd.DataFrame,
    sig_ctx_v3: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    blend_w: float = 0.85,
    n_components: int = 16,
) -> Tuple[np.ndarray, List[np.ndarray], List[pd.DataFrame]]:
    """
    spec_key:
      - 'v2_multimodal': Eski %16 kapsam (tahoe_drug_cell_signatures) + RDKit
      - 'v3_bio': Yeni %65+ kapsam (tahoe_context_signatures) + 19 mekanistik skaler
      - 'v3_multimodal': Yeni %65+ kapsam + 19 mekanistik skaler + RDKit
    """
    if spec_key == "v2_multimodal":
        fe_b = SymmetricContextBioPairFeaturizer(n_components=n_components, blend_w=blend_w).fit(
            fit_canons, fit_df, sig_global, sig_ctx_v2
        )
        fe_c = SymmetricChemPairFeaturizer(n_components=n_components).fit(
            fit_canons, fit_df, fp_df, phys_df
        )
        X_fit = np.hstack([fe_b.transform(fit_df), fe_c.transform(fit_df)])
        X_evals = [np.hstack([fe_b.transform(d), fe_c.transform(d)]) for d in eval_dfs]
        empty_meta = [pd.DataFrame(index=range(len(d))) for d in eval_dfs]
        return X_fit, X_evals, empty_meta

    if spec_key == "v3_bio":
        fe_b = MechanisticContextBioFeaturizer(n_components=n_components, blend_w=blend_w).fit(
            fit_canons, fit_df, sig_global, sig_ctx_v3
        )
        X_fit, _ = fe_b.transform(fit_df)
        eval_out = [fe_b.transform(d) for d in eval_dfs]
        return X_fit, [x for x, _ in eval_out], [m for _, m in eval_out]

    if spec_key == "v3_multimodal":
        fe_b = MechanisticContextBioFeaturizer(n_components=n_components, blend_w=blend_w).fit(
            fit_canons, fit_df, sig_global, sig_ctx_v3
        )
        fe_c = SymmetricChemPairFeaturizer(n_components=n_components).fit(
            fit_canons, fit_df, fp_df, phys_df
        )
        Xb_fit, _ = fe_b.transform(fit_df)
        X_fit = np.hstack([Xb_fit, fe_c.transform(fit_df)])
        X_evals: List[np.ndarray] = []
        metas: List[pd.DataFrame] = []
        for d in eval_dfs:
            xb, m = fe_b.transform(d)
            xc = fe_c.transform(d)
            X_evals.append(np.hstack([xb, xc]))
            metas.append(m)
        return X_fit, X_evals, metas

    raise ValueError(f"Geçersiz spec_key: {spec_key}")


def _run_v3_ridge(
    spec_key: str,
    train_canons: Sequence[str],
    train_df: pd.DataFrame,
    test_single_df: pd.DataFrame,
    test_both_df: pd.DataFrame,
    sig_global: pd.DataFrame,
    sig_ctx_v2: pd.DataFrame,
    sig_ctx_v3: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    target_col: str,
    fold_seed: int,
    n_components: int = 16,
) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[float]]]:
    in_canons, in_tr, in_val_both, in_val_all = _split_inner_drug_val(
        train_canons, train_df, seed=fold_seed + 100
    )
    cell_enc_in = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    C_in_tr = cell_enc_in.fit_transform(in_tr[["Cell_Line_ID"]].astype(str))
    C_in_vb = cell_enc_in.transform(in_val_both[["Cell_Line_ID"]].astype(str))
    C_in_va = cell_enc_in.transform(in_val_all[["Cell_Line_ID"]].astype(str))

    y_in_tr = in_tr[target_col].to_numpy(dtype=float)
    y_in_vb = in_val_both[target_col].to_numpy(dtype=float)
    y_in_va = in_val_all[target_col].to_numpy(dtype=float)

    best_alpha = 500.0
    best_w = 0.85
    best_score = float("inf")

    for w in (0.7, 1.0):
        P_in_tr, [P_in_vb, P_in_va], _ = _build_features_for_spec(
            spec_key, in_canons, in_tr, [in_val_both, in_val_all],
            sig_global, sig_ctx_v2, sig_ctx_v3, fp_df, phys_df, blend_w=w, n_components=n_components
        )
        X_in_tr = sparse.hstack([sparse.csr_matrix(P_in_tr), C_in_tr], format="csr")
        X_in_vb = sparse.hstack([sparse.csr_matrix(P_in_vb), C_in_vb], format="csr")
        X_in_va = sparse.hstack([sparse.csr_matrix(P_in_va), C_in_va], format="csr")
        for alpha in (10.0, 100.0, 500.0, 2000.0, 10000.0):
            m = Ridge(alpha=alpha, random_state=42).fit(X_in_tr, y_in_tr)
            rmse_vb = float(np.sqrt(mean_squared_error(y_in_vb, m.predict(X_in_vb))))
            rmse_va = float(np.sqrt(mean_squared_error(y_in_va, m.predict(X_in_va))))
            score = 0.5 * rmse_vb + 0.5 * rmse_va
            if score < best_score:
                best_score = score
                best_alpha = alpha
                best_w = w

    cell_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    C_tr = cell_enc.fit_transform(train_df[["Cell_Line_ID"]].astype(str))
    C_ts = cell_enc.transform(test_single_df[["Cell_Line_ID"]].astype(str))
    C_tb = cell_enc.transform(test_both_df[["Cell_Line_ID"]].astype(str))

    P_tr, [P_ts, P_tb], _ = _build_features_for_spec(
        spec_key, train_canons, train_df, [test_single_df, test_both_df],
        sig_global, sig_ctx_v2, sig_ctx_v3, fp_df, phys_df, blend_w=best_w, n_components=n_components
    )
    X_tr = sparse.hstack([sparse.csr_matrix(P_tr), C_tr], format="csr")
    X_ts = sparse.hstack([sparse.csr_matrix(P_ts), C_ts], format="csr")
    X_tb = sparse.hstack([sparse.csr_matrix(P_tb), C_tb], format="csr")

    model = Ridge(alpha=best_alpha, random_state=42).fit(X_tr, train_df[target_col].to_numpy(dtype=float))
    return (
        compute_metrics(test_single_df[target_col].to_numpy(dtype=float), model.predict(X_ts)),
        compute_metrics(test_both_df[target_col].to_numpy(dtype=float), model.predict(X_tb)),
    )


def _run_v3_lgbm(
    spec_key: str,
    train_canons: Sequence[str],
    train_df: pd.DataFrame,
    test_single_df: pd.DataFrame,
    test_both_df: pd.DataFrame,
    sig_global: pd.DataFrame,
    sig_ctx_v2: pd.DataFrame,
    sig_ctx_v3: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    target_col: str,
    fold_seed: int,
    n_components: int = 16,
) -> Tuple[
    Dict[str, Optional[float]],
    Dict[str, Optional[float]],
    np.ndarray,
    np.ndarray,
    pd.DataFrame,
    pd.DataFrame,
]:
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
        P_in_tr, [P_in_vb, P_in_va], _ = _build_features_for_spec(
            spec_key, in_canons, in_tr, [in_val_both, in_val_all],
            sig_global, sig_ctx_v2, sig_ctx_v3, fp_df, phys_df, blend_w=w, n_components=n_components
        )
        X_in_tr = np.hstack([P_in_tr, C_in_tr])
        X_in_vb = np.hstack([P_in_vb, C_in_vb])
        X_in_va = np.hstack([P_in_va, C_in_va])
        cat_idx = X_in_tr.shape[1] - 1

        for num_leaves in (7, 11):
            for reg_lambda in (15.0, 50.0):
                m = lgb.LGBMRegressor(
                    n_estimators=320,
                    learning_rate=0.03,
                    max_depth=3,
                    num_leaves=num_leaves,
                    min_child_samples=40 if len(in_tr) < 3000 else 80,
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

    P_tr, [P_ts, P_tb], [meta_ts, meta_tb] = _build_features_for_spec(
        spec_key, train_canons, train_df, [test_single_df, test_both_df],
        sig_global, sig_ctx_v2, sig_ctx_v3, fp_df, phys_df,
        blend_w=float(best_cfg["w"]), n_components=n_components
    )
    C_tr, [C_ts, C_tb] = _encode_cell_context_for_tree(
        train_df, [test_single_df, test_both_df], target_col
    )
    X_tr = np.hstack([P_tr, C_tr])
    X_ts = np.hstack([P_ts, C_ts])
    X_tb = np.hstack([P_tb, C_tb])

    final_model = lgb.LGBMRegressor(
        n_estimators=int(best_cfg["n_estimators"]),
        learning_rate=0.03,
        max_depth=3,
        num_leaves=int(best_cfg["num_leaves"]),
        min_child_samples=40 if len(train_df) < 3000 else 80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=5.0,
        reg_lambda=float(best_cfg["reg_lambda"]),
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    final_model.fit(X_tr, train_df[target_col].to_numpy(dtype=float), categorical_feature=[X_tr.shape[1] - 1])

    pred_ts = final_model.predict(X_ts)
    pred_tb = final_model.predict(X_tb)
    return (
        compute_metrics(test_single_df[target_col].to_numpy(dtype=float), pred_ts),
        compute_metrics(test_both_df[target_col].to_numpy(dtype=float), pred_tb),
        pred_ts,
        pred_tb,
        meta_ts,
        meta_tb,
    )


def _evaluate_v3_subset(
    sub_df: pd.DataFrame,
    subset_tag: str,
    subset_title: str,
    sig_global: pd.DataFrame,
    sig_ctx_v2: pd.DataFrame,
    sig_ctx_v3: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    targets: Tuple[str, ...] = ("CSS", "Synergy_ZIP"),
    n_splits: int = 5,
    n_components: int = 16,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    unique_canons = np.array(sorted(set(sub_df["canon_1"]) | set(sub_df["canon_2"])))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    model_specs = [
        ("One-Hot ID + Ridge (Kontrol)", "onehot", "ridge"),
        ("Model v2 (%16 Kapsam, Ctx+RDKit) + LGBM", "v2_multimodal", "lgbm"),
        ("Model v3 Yalnızca Biyoloji (Geniş+Etkileşim) + LGBM", "v3_bio", "lgbm"),
        ("Model v3 Multi-Modal (Geniş+Etkileşim+RDKit) + Ridge", "v3_multimodal", "ridge"),
        ("Model v3 Multi-Modal (Geniş+Etkileşim+RDKit) + LGBM", "v3_multimodal", "lgbm"),
    ]

    records: List[Dict[str, object]] = []
    oof_zip_rows: List[pd.DataFrame] = []

    for target_col in targets:
        df_t = sub_df.dropna(subset=[target_col]).reset_index(drop=True)
        for fold_idx, (tr_idx, te_idx) in enumerate(kf.split(unique_canons), start=1):
            d_tr = set(unique_canons[tr_idx])
            d_te = set(unique_canons[te_idx])
            assert len(d_tr & d_te) == 0

            c1_tr = df_t["canon_1"].isin(d_tr)
            c2_tr = df_t["canon_2"].isin(d_tr)
            c1_te = df_t["canon_1"].isin(d_te)
            c2_te = df_t["canon_2"].isin(d_te)

            train_df = df_t[c1_tr & c2_tr].reset_index(drop=True)
            test_single = df_t[(c1_te & c2_tr) | (c1_tr & c2_te)].reset_index(drop=True)
            test_both = df_t[c1_te & c2_te].reset_index(drop=True)

            assert len(test_both) > 0 and len(test_single) > 0
            _, in_tr_oh, in_val_both_oh, in_val_all_oh = _split_inner_drug_val(
                sorted(d_tr), train_df, seed=seed + fold_idx
            )

            for label, spec_key, algo in model_specs:
                if spec_key == "onehot":
                    _, alpha_s = evaluate_onehot_ridge_baseline(
                        in_tr_oh, in_val_all_oh, test_single, target_col, alphas=(1.0, 10.0, 100.0, 500.0)
                    )
                    _, alpha_b = evaluate_onehot_ridge_baseline(
                        in_tr_oh, in_val_both_oh, test_both, target_col, alphas=(1.0, 10.0, 100.0, 500.0)
                    )
                    m_single, _ = evaluate_onehot_ridge_baseline(
                        train_df, in_val_all_oh, test_single, target_col, alphas=(alpha_s,)
                    )
                    m_both, _ = evaluate_onehot_ridge_baseline(
                        train_df, in_val_both_oh, test_both, target_col, alphas=(alpha_b,)
                    )
                elif algo == "ridge":
                    m_single, m_both = _run_v3_ridge(
                        spec_key, sorted(d_tr), train_df, test_single, test_both,
                        sig_global, sig_ctx_v2, sig_ctx_v3, fp_df, phys_df, target_col,
                        fold_seed=seed + fold_idx * 10, n_components=n_components
                    )
                else:
                    m_single, m_both, pred_ts, pred_tb, meta_ts, meta_tb = _run_v3_lgbm(
                        spec_key, sorted(d_tr), train_df, test_single, test_both,
                        sig_global, sig_ctx_v2, sig_ctx_v3, fp_df, phys_df, target_col,
                        fold_seed=seed + fold_idx * 10, n_components=n_components
                    )
                    if subset_tag == "17_common_cells" and target_col == "Synergy_ZIP" and spec_key == "v3_multimodal":
                        for reg_name, t_df, preds, m_df in (
                            ("single_cold", test_single, pred_ts, meta_ts),
                            ("both_cold", test_both, pred_tb, meta_tb),
                        ):
                            part = t_df[["Drug1_ID", "Drug2_ID", "Cell_Line_ID", "canon_1", "canon_2", "Synergy_ZIP"]].copy()
                            part["pred_Synergy_ZIP"] = preds
                            part["regime"] = reg_name
                            part["fold"] = fold_idx
                            for col in ["cos_sim", "l2_dist", "dot_scaled", "same_sign_ratio", "opp_sign_ratio", "both_has_ctx", "any_has_ctx"]:
                                part[col] = m_df[col].to_numpy()
                            oof_zip_rows.append(part)

                for regime, m_dict, n_te in (
                    ("single_cold", m_single, len(test_single)),
                    ("both_cold", m_both, len(test_both)),
                ):
                    records.append(
                        {
                            "subset": subset_tag,
                            "target": target_col,
                            "regime": regime,
                            "fold": fold_idx,
                            "model": label,
                            "n_train": len(train_df),
                            "n_test": n_te,
                            "rmse": m_dict["rmse"],
                            "pearson": m_dict["pearson"],
                            "spearman": m_dict["spearman"],
                        }
                    )

    raw_df = pd.DataFrame(records)
    model_order = [spec[0] for spec in model_specs]
    summary_rows: List[pd.DataFrame] = []

    for target_col in targets:
        for regime, reg_label in (
            ("both_cold", "Tam Katı Çift (both_cold)"),
            ("single_cold", "Tek İlaç Görülmemiş (single_cold)"),
        ):
            sub = raw_df[(raw_df["target"] == target_col) & (raw_df["regime"] == regime)]
            agg = (
                sub.groupby("model")
                .agg(
                    rmse_mean=("rmse", "mean"),
                    rmse_std=("rmse", "std"),
                    pearson_mean=("pearson", "mean"),
                    pearson_std=("pearson", "std"),
                    spearman_mean=("spearman", "mean"),
                    spearman_std=("spearman", "std"),
                )
                .reindex(model_order)
                .reset_index()
            )
            summarize_and_print_cv(agg, f"{subset_title} | {target_col} | {reg_label}")
            agg.insert(0, "regime", regime)
            agg.insert(0, "target", target_col)
            agg.insert(0, "subset", subset_tag)
            summary_rows.append(agg)

    oof_df = pd.concat(oof_zip_rows, ignore_index=True) if oof_zip_rows else pd.DataFrame()
    return pd.concat(summary_rows, ignore_index=True), oof_df


def analyze_errors_and_top_synergies(
    oof_df: pd.DataFrame,
    data_dir: str = "./data",
) -> pd.DataFrame:
    """
    Model v3 Multi-Modal + LGBM out-of-fold Synergy_ZIP tahminleri üzerinde:
    1) Bağlam imzası var/yok hata analizini (MAE, RMSE) hesaplar,
    2) Gerçekte de sinerjik çıkan ve modelin en yüksek Synergy_ZIP öngördüğü
       ilk 5 benzersiz (Drug1, Drug2, Cell_Line) üçlüsünü listeler.
    """
    if oof_df.empty:
        return pd.DataFrame()

    print("\n=== Model v3 Hata Analizi (Out-of-Fold Synergy_ZIP | 17 Ortak Hücre Hattı) ===")
    for regime in ("both_cold", "single_cold"):
        sub = oof_df[oof_df["regime"] == regime]
        mae_all = mean_absolute_error(sub["Synergy_ZIP"], sub["pred_Synergy_ZIP"])
        rmse_all = float(np.sqrt(mean_squared_error(sub["Synergy_ZIP"], sub["pred_Synergy_ZIP"])))
        print(f"Rejim [{regime}] (n={len(sub):,}): Genel MAE={mae_all:.4f}, RMSE={rmse_all:.4f}")

        for flag, lbl in ((True, "Her iki ilaç bağlam imzalı"), (False, "Fallback (en az 1 ilaç genel)")):
            part = sub[sub["both_has_ctx"] == flag]
            if not part.empty:
                p_mae = mean_absolute_error(part["Synergy_ZIP"], part["pred_Synergy_ZIP"])
                p_rmse = float(np.sqrt(mean_squared_error(part["Synergy_ZIP"], part["pred_Synergy_ZIP"])))
                print(f"  - {lbl} (n={len(part):,}): MAE={p_mae:.4f}, RMSE={p_rmse:.4f}")

    # Tekrarlı kuyucuk ölçümlerini (Drug1_ID, Drug2_ID, Cell_Line_ID, regime) bazında tekilleştir
    top_rows: List[pd.DataFrame] = []
    for regime, reg_title in (
        ("both_cold", "Tam Katı Çift (both_cold — İki İlaç da Görülmemiş)"),
        ("single_cold", "Tek İlaç Görülmemiş (single_cold — 1 Yeni + 1 Bilinen)"),
    ):
        sub = oof_df[oof_df["regime"] == regime]
        grouped = (
            sub.groupby(["Drug1_ID", "Drug2_ID", "Cell_Line_ID"], as_index=False)
            .agg(
                actual_ZIP=("Synergy_ZIP", "mean"),
                pred_ZIP=("pred_Synergy_ZIP", "mean"),
                cos_sim=("cos_sim", "mean"),
                opp_sign_ratio=("opp_sign_ratio", "mean"),
                both_has_ctx=("both_has_ctx", "all"),
                n_obs=("Synergy_ZIP", "count"),
            )
        )
        # Gerçekte güçlü sinerjik olanları (actual_ZIP > 5.0; yetersizse > 2.0) filtrele
        thresh = 5.0
        synergistic = grouped[grouped["actual_ZIP"] > thresh]
        if len(synergistic) < 5:
            thresh = 2.0
            synergistic = grouped[grouped["actual_ZIP"] > thresh]

        top5 = synergistic.sort_values("pred_ZIP", ascending=False).head(5).copy()
        top5.insert(0, "regime", regime)
        top5.insert(1, "actual_threshold", thresh)
        top_rows.append(top5)

        print(f"\n=== En Yüksek Synergy_ZIP Öngörülen & Gerçekte Sinerjik İlk 5 ({reg_title}, eşik > {thresh}) ===")
        cols_disp = ["Drug1_ID", "Drug2_ID", "Cell_Line_ID", "pred_ZIP", "actual_ZIP", "cos_sim", "opp_sign_ratio", "both_has_ctx"]
        print(top5[cols_disp].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    top_all = pd.concat(top_rows, ignore_index=True)
    out_top = os.path.join(data_dir, "model_v3_top_synergy_predictions.csv")
    top_all.to_csv(out_top, index=False)
    print(f"\n[Kayıt] En iyi 5 sinerji tahminleri kaydedildi: {os.path.abspath(out_top)}")
    return top_all


def run_model_v3(
    data_dir: str = "./data",
    global_sig_path: str = "./data/tahoe_drug_signatures.parquet",
    v2_ctx_path: str = "./data/tahoe_drug_cell_signatures.parquet",
    v3_ctx_path: str = "./data/tahoe_context_signatures.parquet",
    targets: Tuple[str, ...] = ("CSS", "Synergy_ZIP"),
    n_splits: int = 5,
    n_components: int = 16,
    seed: int = 42,
) -> pd.DataFrame:
    if not os.path.exists(v3_ctx_path):
        raise FileNotFoundError(
            f"Genişletilmiş bağlam dosyası bulunamadı: {v3_ctx_path}. "
            "Önce tahoe_context_expander.py çalıştırılmalıdır."
        )

    sig_global = pd.read_parquet(global_sig_path)
    sig_global.index = sig_global.index.astype(str)
    sig_ctx_v2 = pd.read_parquet(v2_ctx_path)
    sig_ctx_v3 = pd.read_parquet(v3_ctx_path)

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

    v2_keys = {(str(i[0]), str(i[1])) for i in sig_ctx_v2.index}
    v3_keys = {(str(i[0]), str(i[1])) for i in sig_ctx_v3.index}
    covered_v3_cells = sorted({k[1] for k in v3_keys})

    print("\n=== Model v3 Bağlam Kapsamı Özeti ===")
    print(f"Eski v2 bağlam çifti : {len(v2_keys)} / {len(available_drugs) * len(matched_dc_cells)} ({len(v2_keys) / (len(available_drugs) * len(matched_dc_cells)):.1%})")
    print(f"Yeni v3 bağlam çifti : {len(v3_keys)} / {len(available_drugs) * len(matched_dc_cells)} ({len(v3_keys) / (len(available_drugs) * len(matched_dc_cells)):.1%})")
    print(f"Kapsanan hücre hatları ({len(covered_v3_cells)}): {covered_v3_cells}")

    sum_17, oof_17 = _evaluate_v3_subset(
        sub_17,
        subset_tag="17_common_cells",
        subset_title=f"Ana Küme: 17 Ortak Hücre Hattı (n={len(sub_17):,})",
        sig_global=sig_global,
        sig_ctx_v2=sig_ctx_v2,
        sig_ctx_v3=sig_ctx_v3,
        fp_df=fp_df,
        phys_df=phys_df,
        targets=targets,
        n_splits=n_splits,
        n_components=n_components,
        seed=seed,
    )

    sub_cov = sub_17[sub_17["norm_cell"].isin(set(covered_v3_cells))].reset_index(drop=True)
    sum_cov, _ = _evaluate_v3_subset(
        sub_cov,
        subset_tag="11_covered_cells",
        subset_title=f"Doğrudan Kapsanan {len(covered_v3_cells)} Hücre Hattı (n={len(sub_cov):,})",
        sig_global=sig_global,
        sig_ctx_v2=sig_ctx_v2,
        sig_ctx_v3=sig_ctx_v3,
        fp_df=fp_df,
        phys_df=phys_df,
        targets=targets,
        n_splits=n_splits,
        n_components=n_components,
        seed=seed,
    )

    analyze_errors_and_top_synergies(oof_17, data_dir=data_dir)

    all_sum = pd.concat([sum_17, sum_cov], ignore_index=True)
    out_csv = os.path.join(data_dir, "model_v3_cv.csv")
    all_sum.to_csv(out_csv, index=False)
    print(f"\n[Kayıt] Model v3 5-Fold CV sonuçları: {os.path.abspath(out_csv)}")
    return all_sum


if __name__ == "__main__":
    run_model_v3(data_dir="./data")
