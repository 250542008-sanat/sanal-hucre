"""
model_v2_context.py
===================
Model v2 — 2. Deney: Hücre Hattı Bağlamı ((drug, cell_line) Pertürbasyon İmzaları).

Tahoe-100M ile eşleşen 17 ortak hücre hattı (14,457 DrugComb satırı) üzerinde:
1. 52-shard taramasından elde edilen (canonical_drug, normalized_cell) imzalarının
   kapsam oranını raporlar; eksik (drug, cell_line) çiftlerinde ilacın genel
   ortalamasına (tahoe_drug_signatures.parquet) fallback yapar.
2. Hücre-bağımsız ortalama Tahoe imzası ile hücreye özgü (drug, cell_line)
   Tahoe imzasını (ve Multi-Modal RDKit+Context birleşimini) 5-Fold Drug-Group CV
   üzerinde hem single_cold hem both_cold rejimlerinde kıyaslar:
   - Deney 2A: Tüm 17 ortak hücre hattı (14,457 satır, fallback dahil)
   - Deney 2B: Doğrudan 52-shard içinde kapsanan hücre hatları alt kümesi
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
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tdc.multi_pred import DrugSyn

from baseline_test import compute_metrics, evaluate_onehot_ridge_baseline
from model_v2_multimodal import (
    SymmetricBioPairFeaturizer,
    SymmetricChemPairFeaturizer,
    _encode_cell_context_for_tree,
    _split_inner_drug_val,
    compute_rdkit_drug_features,
    summarize_and_print_cv,
)
from splits import canonicalize_drug_name
from tahoe_matcher import normalize_cell_line


class SymmetricContextBioPairFeaturizer:
    """
    Hücre hattı bağlamlı ((drug, normalized_cell)) simetrik Tahoe-100M çift
    öznitelik çıkarıcı. Eksik (drug, cell_line) çiftlerinde o ilacın genel
    ortalamasına (sig_global) fallback yapar; mevcut çiftlerde blend_w oranında
    bağlam + genel imza karışımı üretir.

    StandardScaler ve TruncatedSVD yalnızca eğitim ilaçlarının (D_train) genel
    imzaları üzerinde fit edilerek sıfır test sızıntısı garanti edilir.
    """

    def __init__(
        self,
        n_components: int = 16,
        blend_w: float = 0.7,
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
    ) -> "SymmetricContextBioPairFeaturizer":
        tr_list = sorted(set(train_canons))
        n_comp = min(self.requested_components, max(2, len(tr_list) - 2), sig_global.shape[1] - 1)

        S_tr = sig_global.loc[tr_list].to_numpy(dtype=np.float64)
        self.gene_scaler = StandardScaler().fit(S_tr)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        Z_tr = self.svd.fit_transform(self.gene_scaler.transform(S_tr))
        self.emb_scaler = StandardScaler().fit(Z_tr)

        # Genel ilaç vektörlerini önbelleğe al
        S_all = sig_global.to_numpy(dtype=np.float64)
        Z_all = self.emb_scaler.transform(self.svd.transform(self.gene_scaler.transform(S_all)))
        for i, d_name in enumerate(sig_global.index):
            key = str(d_name)
            self.global_raw[key] = S_all[i]
            self.global_z[key] = Z_all[i]

        # Bağlama özgü (drug, norm_cell) vektörlerini aynı uzaya projekte et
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

        raw_train = self._build_pair_matrix(train_df)
        self.pair_scaler = StandardScaler().fit(raw_train)
        return self

    def _lookup_vecs(self, canons: Sequence[str], norm_cells: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        z_list = []
        v_list = []
        for d, c in zip(canons, norm_cells):
            key = (d, c)
            if key in self.ctx_z:
                z_list.append(self.ctx_z[key])
                v_list.append(self.ctx_raw[key])
            else:
                z_list.append(self.global_z[d])
                v_list.append(self.global_raw[d])
        return np.vstack(z_list), np.vstack(v_list)

    def _build_pair_matrix(self, df: pd.DataFrame) -> np.ndarray:
        c1 = df["canon_1"].tolist()
        c2 = df["canon_2"].tolist()
        nc = df["norm_cell"].tolist()

        Z1, V1 = self._lookup_vecs(c1, nc)
        Z2, V2 = self._lookup_vecs(c2, nc)

        n1 = np.linalg.norm(V1, axis=1)
        n2 = np.linalg.norm(V2, axis=1)
        n_sum = np.linalg.norm(V1 + V2, axis=1)
        cos_sim = np.sum(V1 * V2, axis=1) / ((n1 + 1e-8) * (n2 + 1e-8))

        v1_c = V1 - V1.mean(axis=1, keepdims=True)
        v2_c = V2 - V2.mean(axis=1, keepdims=True)
        pearson_12 = np.sum(v1_c * v2_c, axis=1) / (
            (np.linalg.norm(v1_c, axis=1) + 1e-8) * (np.linalg.norm(v2_c, axis=1) + 1e-8)
        )
        concordance = np.mean(np.sign(V1) * np.sign(V2), axis=1)

        scalars = np.column_stack(
            [cos_sim, pearson_12, np.minimum(n1, n2), np.maximum(n1, n2), n_sum, concordance]
        )
        feats = np.hstack([Z1 + Z2, np.abs(Z1 - Z2), Z1 * Z2, scalars])
        return feats.astype(np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self.pair_scaler is not None
        return self.pair_scaler.transform(self._build_pair_matrix(df)).astype(np.float32)


def _make_context_pair_features(
    kind: str,
    fit_canons: Sequence[str],
    fit_df: pd.DataFrame,
    eval_dfs: Sequence[pd.DataFrame],
    sig_global: pd.DataFrame,
    sig_ctx: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    blend_w: float = 0.7,
    n_components: int = 16,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    'global_bio', 'context_bio' veya 'multimodal_context' türüne göre
    sızıntısız çift öznitelikleri üretir.
    """
    if kind == "global_bio":
        fe = SymmetricBioPairFeaturizer(n_components=n_components).fit(fit_canons, fit_df, sig_global)
        return fe.transform(fit_df), [fe.transform(d) for d in eval_dfs]

    if kind == "context_bio":
        fe = SymmetricContextBioPairFeaturizer(
            n_components=n_components, blend_w=blend_w
        ).fit(fit_canons, fit_df, sig_global, sig_ctx)
        return fe.transform(fit_df), [fe.transform(d) for d in eval_dfs]

    if kind == "multimodal_context":
        fe_ctx = SymmetricContextBioPairFeaturizer(
            n_components=n_components, blend_w=blend_w
        ).fit(fit_canons, fit_df, sig_global, sig_ctx)
        fe_chem = SymmetricChemPairFeaturizer(n_components=n_components).fit(
            fit_canons, fit_df, fp_df, phys_df
        )
        X_fit = np.hstack([fe_ctx.transform(fit_df), fe_chem.transform(fit_df)])
        X_evals = [np.hstack([fe_ctx.transform(d), fe_chem.transform(d)]) for d in eval_dfs]
        return X_fit, X_evals

    raise ValueError(f"Geçersiz kind='{kind}'")


def _run_context_ridge(
    kind: str,
    train_canons: Sequence[str],
    train_df: pd.DataFrame,
    test_single_df: pd.DataFrame,
    test_both_df: pd.DataFrame,
    sig_global: pd.DataFrame,
    sig_ctx: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    target_col: str,
    fold_seed: int,
    n_components: int = 16,
) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[float]]]:
    """İç doğrulama ile (blend_w, alpha) seçen Ridge değerlendiricisi."""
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

    blend_grid = (1.0,) if kind == "global_bio" else (0.7, 1.0)
    best_alpha = 500.0
    best_w = blend_grid[0]
    best_score = float("inf")

    for w in blend_grid:
        P_in_tr, [P_in_vb, P_in_va] = _make_context_pair_features(
            kind, in_canons, in_tr, [in_val_both, in_val_all],
            sig_global, sig_ctx, fp_df, phys_df, blend_w=w, n_components=n_components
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

    P_tr, [P_ts, P_tb] = _make_context_pair_features(
        kind, train_canons, train_df, [test_single_df, test_both_df],
        sig_global, sig_ctx, fp_df, phys_df, blend_w=best_w, n_components=n_components
    )
    X_tr = sparse.hstack([sparse.csr_matrix(P_tr), C_tr], format="csr")
    X_ts = sparse.hstack([sparse.csr_matrix(P_ts), C_ts], format="csr")
    X_tb = sparse.hstack([sparse.csr_matrix(P_tb), C_tb], format="csr")

    model = Ridge(alpha=best_alpha, random_state=42).fit(X_tr, train_df[target_col].to_numpy(dtype=float))
    return (
        compute_metrics(test_single_df[target_col].to_numpy(dtype=float), model.predict(X_ts)),
        compute_metrics(test_both_df[target_col].to_numpy(dtype=float), model.predict(X_tb)),
    )


def _run_context_lgbm(
    kind: str,
    train_canons: Sequence[str],
    train_df: pd.DataFrame,
    test_single_df: pd.DataFrame,
    test_both_df: pd.DataFrame,
    sig_global: pd.DataFrame,
    sig_ctx: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    target_col: str,
    fold_seed: int,
    n_components: int = 16,
) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[float]]]:
    """İç doğrulama ile (blend_w, num_leaves, reg_lambda, n_estimators) seçen düzenli LGBM."""
    in_canons, in_tr, in_val_both, in_val_all = _split_inner_drug_val(
        train_canons, train_df, seed=fold_seed + 200
    )
    C_in_tr, [C_in_vb, C_in_va] = _encode_cell_context_for_tree(
        in_tr, [in_val_both, in_val_all], target_col
    )
    y_in_tr = in_tr[target_col].to_numpy(dtype=float)
    y_in_vb = in_val_both[target_col].to_numpy(dtype=float)
    y_in_va = in_val_all[target_col].to_numpy(dtype=float)

    blend_grid = (1.0,) if kind == "global_bio" else (0.7, 1.0)
    best_score = float("inf")
    best_cfg = {"w": blend_grid[0], "num_leaves": 7, "reg_lambda": 50.0, "n_estimators": 100}

    for w in blend_grid:
        P_in_tr, [P_in_vb, P_in_va] = _make_context_pair_features(
            kind, in_canons, in_tr, [in_val_both, in_val_all],
            sig_global, sig_ctx, fp_df, phys_df, blend_w=w, n_components=n_components
        )
        X_in_tr = np.hstack([P_in_tr, C_in_tr])
        X_in_vb = np.hstack([P_in_vb, C_in_vb])
        X_in_va = np.hstack([P_in_va, C_in_va])
        cat_idx = X_in_tr.shape[1] - 1

        for num_leaves in (7, 11):
            for reg_lambda in (15.0, 50.0):
                m = lgb.LGBMRegressor(
                    n_estimators=300,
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
                best_iter = max(35, int(m.best_iteration_ or 80))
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

    P_tr, [P_ts, P_tb] = _make_context_pair_features(
        kind, train_canons, train_df, [test_single_df, test_both_df],
        sig_global, sig_ctx, fp_df, phys_df, blend_w=float(best_cfg["w"]), n_components=n_components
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

    return (
        compute_metrics(test_single_df[target_col].to_numpy(dtype=float), final_model.predict(X_ts)),
        compute_metrics(test_both_df[target_col].to_numpy(dtype=float), final_model.predict(X_tb)),
    )


def _evaluate_subset_cv(
    sub_df: pd.DataFrame,
    subset_tag: str,
    subset_title: str,
    sig_global: pd.DataFrame,
    sig_ctx: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    targets: Tuple[str, ...] = ("CSS", "Synergy_ZIP"),
    n_splits: int = 5,
    n_components: int = 16,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Verilen alt küme üzerinde 5-Fold Drug-Group CV koşar ve özet döndürür."""
    unique_canons = np.array(sorted(set(sub_df["canon_1"]) | set(sub_df["canon_2"])))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    model_specs = [
        ("One-Hot ID + Ridge (Kontrol)", "onehot", "ridge"),
        ("Hücre-Bağımsız Ortalama Tahoe + Ridge", "global_bio", "ridge"),
        ("Hücre-Bağımsız Ortalama Tahoe + LGBM", "global_bio", "lgbm"),
        ("Hücreye Özgü (drug,cell) Tahoe + Ridge", "context_bio", "ridge"),
        ("Hücreye Özgü (drug,cell) Tahoe + LGBM", "context_bio", "lgbm"),
        ("Multi-Modal Bağlama Özgü (Ctx+RDKit) + Ridge", "multimodal_context", "ridge"),
        ("Multi-Modal Bağlama Özgü (Ctx+RDKit) + LGBM", "multimodal_context", "lgbm"),
    ]

    records: List[Dict[str, object]] = []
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

            for label, kind, algo in model_specs:
                if kind == "onehot":
                    _, alpha_single = evaluate_onehot_ridge_baseline(
                        in_tr_oh, in_val_all_oh, test_single, target_col, alphas=(1.0, 10.0, 100.0, 500.0)
                    )
                    _, alpha_both = evaluate_onehot_ridge_baseline(
                        in_tr_oh, in_val_both_oh, test_both, target_col, alphas=(1.0, 10.0, 100.0, 500.0)
                    )
                    m_single, _ = evaluate_onehot_ridge_baseline(
                        train_df, in_val_all_oh, test_single, target_col, alphas=(alpha_single,)
                    )
                    m_both, _ = evaluate_onehot_ridge_baseline(
                        train_df, in_val_both_oh, test_both, target_col, alphas=(alpha_both,)
                    )
                elif algo == "ridge":
                    m_single, m_both = _run_context_ridge(
                        kind, sorted(d_tr), train_df, test_single, test_both,
                        sig_global, sig_ctx, fp_df, phys_df, target_col,
                        fold_seed=seed + fold_idx * 10, n_components=n_components
                    )
                else:
                    m_single, m_both = _run_context_lgbm(
                        kind, sorted(d_tr), train_df, test_single, test_both,
                        sig_global, sig_ctx, fp_df, phys_df, target_col,
                        fold_seed=seed + fold_idx * 10, n_components=n_components
                    )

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

    return raw_df, pd.concat(summary_rows, ignore_index=True)


def run_context_experiment(
    data_dir: str = "./data",
    global_sig_path: str = "./data/tahoe_drug_signatures.parquet",
    context_sig_path: str = "./data/tahoe_drug_cell_signatures.parquet",
    targets: Tuple[str, ...] = ("CSS", "Synergy_ZIP"),
    n_splits: int = 5,
    n_components: int = 16,
    seed: int = 42,
) -> pd.DataFrame:
    """
    17 ortak hücre hattı alt kümesi ve doğrudan 52-shard içinde kapsanan
    hücre hatları üzerinde bağlama özgü vs hücre-bağımsız CV kıyaslaması yapar.
    """
    if not os.path.exists(context_sig_path):
        raise FileNotFoundError(
            f"Bağlam imza matrisi bulunamadı: {context_sig_path}. "
            "Önce tahoe_matcher.py --mode context-sample çalıştırılmalıdır."
        )

    sig_global = pd.read_parquet(global_sig_path)
    sig_global.index = sig_global.index.astype(str)
    sig_ctx = pd.read_parquet(context_sig_path)

    cell_matches_path = os.path.join(data_dir, "tahoe_drugcomb_cell_matches.csv")
    cell_matches = pd.read_csv(cell_matches_path)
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

    # Kapsam (Coverage) Analizi
    ctx_keys: Set[Tuple[str, str]] = {(str(idx[0]), str(idx[1])) for idx in sig_ctx.index}
    covered_cells = sorted({k[1] for k in ctx_keys})

    h1 = [((c1, nc) in ctx_keys) for c1, nc in zip(sub_17["canon_1"], sub_17["norm_cell"])]
    h2 = [((c2, nc) in ctx_keys) for c2, nc in zip(sub_17["canon_2"], sub_17["norm_cell"])]
    either_ctx = np.logical_or(h1, h2)
    both_ctx = np.logical_and(h1, h2)

    print("\n=== Hücre Hattı Bağlamı Kapsam (Coverage) Raporu ===")
    print(f"Olası (drug, cell) çifti       : {len(available_drugs)} × {len(matched_dc_cells)} = {len(available_drugs) * len(matched_dc_cells)}")
    print(f"Doğrudan (drug, cell) imzası   : {len(ctx_keys)} ({len(ctx_keys) / (len(available_drugs) * len(matched_dc_cells)):.1%})")
    print(f"52-shard'da kapsanan hücreler  : {len(covered_cells)} / {len(matched_dc_cells)} -> {covered_cells}")
    print(f"17-Hücre DrugComb satırı       : {len(sub_17):,}")
    print(f"  - En az 1 ilaç bağlam imzalı : {int(either_ctx.sum()):,} ({either_ctx.mean():.1%})")
    print(f"  - Her iki ilaç bağlam imzalı : {int(both_ctx.sum()):,} ({both_ctx.mean():.1%}) [kalan satırlar ilacın genel ortalamasına fallback yapar]")

    # Deney 2A: Tüm 17 Ortak Hücre Hattı (fallback dahil)
    raw_2a, sum_2a = _evaluate_subset_cv(
        sub_17,
        subset_tag="17_common_cells",
        subset_title=f"Deney 2A: 17 Ortak Hücre Hattı (n={len(sub_17):,}, Fallback Dahil)",
        sig_global=sig_global,
        sig_ctx=sig_ctx,
        fp_df=fp_df,
        phys_df=phys_df,
        targets=targets,
        n_splits=n_splits,
        n_components=n_components,
        seed=seed,
    )

    # Deney 2B: Doğrudan 52-shard içinde kapsanan hücre hatları alt kümesi
    sub_covered = sub_17[sub_17["norm_cell"].isin(set(covered_cells))].reset_index(drop=True)
    raw_2b, sum_2b = _evaluate_subset_cv(
        sub_covered,
        subset_tag="covered_cells_only",
        subset_title=f"Deney 2B: Doğrudan Kapsanan Hücreler {covered_cells} (n={len(sub_covered):,})",
        sig_global=sig_global,
        sig_ctx=sig_ctx,
        fp_df=fp_df,
        phys_df=phys_df,
        targets=targets,
        n_splits=n_splits,
        n_components=n_components,
        seed=seed,
    )

    all_raw = pd.concat([raw_2a, raw_2b], ignore_index=True)
    all_sum = pd.concat([sum_2a, sum_2b], ignore_index=True)

    out_raw = os.path.join(data_dir, "model_v2_context_folds.csv")
    out_sum = os.path.join(data_dir, "model_v2_context_cv.csv")
    all_raw.to_csv(out_raw, index=False)
    all_sum.to_csv(out_sum, index=False)
    print(f"\n[Kayıt] 5-Fold Bağlam Deneyi sonuçları: {os.path.abspath(out_sum)}")
    return all_sum


if __name__ == "__main__":
    run_context_experiment(data_dir="./data")
