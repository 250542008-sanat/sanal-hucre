"""
model_v1.py
===========
3. Aşama: Tahoe-100M Pertürbasyon İmzaları ile İlaç Sinerjisi / Duyarlılık Tahmini
ve Katı Bölme (Strict Cold-Drug Split) Üzerinde Kısayol Öğrenme Kontrolü.

Amaç:
Yalnızca Tahoe-100M pertürbasyon imzası bulunan ilaç çiftleri üzerinde,
eğitim/doğrulama/test ilaçları kesinlikle ayrık olacak şekilde (strict cold-drug)
iki yaklaşımı birebir aynı test kümelerinde kıyaslamak:
  1) One-Hot ID + Ridge Regression (biyolojisiz kontrol taban çizgisi)
  2) Tahoe-100M Pertürbasyon İmzası (SVD + çift etkileşim öznitelikleri) + Ridge
  3) Tahoe-100M Pertürbasyon İmzası (SVD + çift etkileşim öznitelikleri) + LightGBM / HistGBDT

Not: Tahoe modellerinde Drug1_ID ve Drug2_ID kesinlikle öznitelik olarak
kullanılmaz; yalnızca Tahoe-100M biyolojik gen imzaları ve Cell_Line_ID bağlamı
kullanılır. PCA/TruncatedSVD ve tüm ölçekleyiciler yalnızca eğitim ilaçları
üzerinde fit edilerek veri sızıntısı sıfıra indirilir.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tdc.multi_pred import DrugSyn

from baseline_test import compute_metrics, evaluate_onehot_ridge_baseline, format_metric
from splits import canonicalize_drug_name

try:
    import lightgbm as lgb  # type: ignore

    HAS_LIGHTGBM = True
except Exception:
    lgb = None
    HAS_LIGHTGBM = False


def prepare_matched_strict_splits(
    data_dir: str = "./data",
    sig_path: str = "./data/tahoe_drug_signatures.parquet",
    frac: Tuple[float, float, float] = (0.68, 0.14, 0.18),
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Tahoe-100M imza matrisini yükler, DrugComb veri setini yalnızca her iki ilacının
    da Tahoe imzası bulunduğu satırlara filtreler ve kanonik ilaçlar üzerinden
    çift yönlü katı (strict cold-drug) bölme oluşturur.
    """
    if not os.path.exists(sig_path):
        raise FileNotFoundError(
            f"Tahoe imza matrisi bulunamadı: {sig_path}. Önce tahoe_matcher.py çalıştırılmalıdır."
        )

    sig_df = pd.read_parquet(sig_path)
    sig_df.index = sig_df.index.astype(str)
    available_drugs = set(sig_df.index)

    dc_df = DrugSyn(name="DrugComb", path=data_dir).get_data().copy()
    dc_df["canon_1"] = dc_df["Drug1_ID"].astype(str).map(canonicalize_drug_name)
    dc_df["canon_2"] = dc_df["Drug2_ID"].astype(str).map(canonicalize_drug_name)

    matched_df = dc_df[
        dc_df["canon_1"].isin(available_drugs) & dc_df["canon_2"].isin(available_drugs)
    ].reset_index(drop=True)

    unique_canons = sorted(set(matched_df["canon_1"]) | set(matched_df["canon_2"]))
    n_drugs = len(unique_canons)
    if n_drugs < 15:
        raise RuntimeError(
            f"Katı bölme için yeterli eşleşmiş kanonik ilaç yok ({n_drugs} ilaç bulundu)."
        )

    rng = np.random.RandomState(seed)
    shuffled = list(unique_canons)
    rng.shuffle(shuffled)

    n_valid = max(5, int(round(n_drugs * frac[1])))
    n_test = max(6, int(round(n_drugs * frac[2])))
    n_train = n_drugs - n_valid - n_test
    if n_train < 10:
        raise RuntimeError(f"Eğitim için yeterli ilaç kalmadı (n_train={n_train}).")

    d_train = set(shuffled[:n_train])
    d_valid = set(shuffled[n_train : n_train + n_valid])
    d_test = set(shuffled[n_train + n_valid :])

    assert len(d_train & d_valid) == 0
    assert len(d_train & d_test) == 0
    assert len(d_valid & d_test) == 0

    c1_tr = matched_df["canon_1"].isin(d_train)
    c2_tr = matched_df["canon_2"].isin(d_train)
    c1_va = matched_df["canon_1"].isin(d_valid)
    c2_va = matched_df["canon_2"].isin(d_valid)
    c1_te = matched_df["canon_1"].isin(d_test)
    c2_te = matched_df["canon_2"].isin(d_test)

    train_df = matched_df[c1_tr & c2_tr].reset_index(drop=True)
    valid_df = matched_df[(c1_tr | c1_va) & (c2_tr | c2_va) & (c1_va | c2_va)].reset_index(drop=True)
    valid_both_df = matched_df[c1_va & c2_va].reset_index(drop=True)

    test_df = matched_df[(c1_tr | c1_te) & (c2_tr | c2_te) & (c1_te | c2_te)].reset_index(drop=True)
    test_single_df = matched_df[(c1_te & c2_tr) | (c1_tr & c2_te)].reset_index(drop=True)
    test_both_df = matched_df[c1_te & c2_te].reset_index(drop=True)

    # Veri sızıntısı doğrulaması (hem ham Drug_ID hem kanonik ad bazında)
    train_canons = set(train_df["canon_1"]) | set(train_df["canon_2"])
    train_ids = set(train_df["Drug1_ID"]) | set(train_df["Drug2_ID"])
    test_ids = set(test_df["Drug1_ID"]) | set(test_df["Drug2_ID"])
    test_only_ids = {
        d for d in test_ids if canonicalize_drug_name(str(d)) in d_test
    }
    valid_only_ids = {
        d
        for d in (set(valid_df["Drug1_ID"]) | set(valid_df["Drug2_ID"]))
        if canonicalize_drug_name(str(d)) in d_valid
    }

    assert len(train_canons & d_test) == 0, "Sızıntı: Test kanonik ilacı train içinde!"
    assert len(train_canons & d_valid) == 0, "Sızıntı: Valid kanonik ilacı train içinde!"
    assert len(train_ids & test_only_ids) == 0, "Sızıntı: Test Drug_ID train içinde!"
    assert len(train_ids & valid_only_ids) == 0, "Sızıntı: Valid Drug_ID train içinde!"

    if verbose:
        print("\n=== Eşleşmeli Alt Küme Katı Bölme (Strict Cold-Drug) Özeti ===")
        print(f"Tahoe imza matrisi        : {sig_df.shape[0]} kanonik ilaç × {sig_df.shape[1]} gen")
        print(f"Eşleşmeli DrugComb satırı : {len(matched_df):,} ({n_drugs} kanonik ilaç)")
        print(
            f"İlaç bölmesi              : Train={len(d_train)}, Valid={len(d_valid)}, Test={len(d_test)}"
        )
        print(f"  - train                 : {len(train_df):,}")
        print(f"  - valid                 : {len(valid_df):,} (valid_both_cold={len(valid_both_df):,})")
        print(f"  - test (birleşik)       : {len(test_df):,}")
        print(f"      * test_single_cold  : {len(test_single_df):,}")
        print(f"      * test_both_cold    : {len(test_both_df):,}")
        print(
            f"Veri sızıntısı kontrolü   : Train∩Test(canon)={len(train_canons & d_test)}, "
            f"Train∩Valid(canon)={len(train_canons & d_valid)}, "
            f"Train∩Test(ID)={len(train_ids & test_only_ids)}"
        )

    splits = {
        "train": train_df,
        "valid": valid_df,
        "valid_both_cold": valid_both_df,
        "test": test_df,
        "test_single_cold": test_single_df,
        "test_both_cold": test_both_df,
    }
    return splits, sig_df


class TahoePairFeaturizer:
    """
    Sızıntısız Tahoe-100M pertürbasyon çifti öznitelik çıkarıcı.

    StandardScaler ve TruncatedSVD yalnızca eğitim ilaçları (D_train) üzerinde
    fit edilir. Her (Drug1, Drug2) çifti için:
      - z1, z2, z1 + z2, z1 - z2, |z1 - z2|, z1 * z2 (SVD uzayı)
      - tam gen uzayında 6 skaler etkileşim özeti (kosinüs benzerliği, Pearson r,
        ||v1||, ||v2||, ||v1 + v2||, işaret uyumu / konkordans)
    üretir ve çıktı vektörlerini yalnızca eğitim satırları üzerinde ölçekler.
    """

    def __init__(self, n_components: int = 16, random_state: int = 42) -> None:
        self.requested_components = n_components
        self.random_state = random_state
        self.gene_scaler: Optional[StandardScaler] = None
        self.svd: Optional[TruncatedSVD] = None
        self.emb_scaler: Optional[StandardScaler] = None
        self.pair_scaler: Optional[StandardScaler] = None
        self.drug_to_raw: Dict[str, np.ndarray] = {}
        self.drug_to_emb: Dict[str, np.ndarray] = {}
        self.actual_components: int = 0

    def fit(self, train_df: pd.DataFrame, sig_df: pd.DataFrame) -> "TahoePairFeaturizer":
        train_canons = sorted(set(train_df["canon_1"]) | set(train_df["canon_2"]))
        max_allowed = max(2, len(train_canons) - 2)
        self.actual_components = min(self.requested_components, max_allowed, sig_df.shape[1] - 1)

        S_train = sig_df.loc[train_canons].to_numpy(dtype=np.float64)
        self.gene_scaler = StandardScaler()
        S_train_scaled = self.gene_scaler.fit_transform(S_train)

        self.svd = TruncatedSVD(
            n_components=self.actual_components,
            random_state=self.random_state,
        )
        Z_train = self.svd.fit_transform(S_train_scaled)

        self.emb_scaler = StandardScaler()
        self.emb_scaler.fit(Z_train)

        # Tüm ilaçlar için dönüşümü önceden önbelleğe al (yalnızca train istatistikleriyle)
        S_all = sig_df.to_numpy(dtype=np.float64)
        Z_all = self.emb_scaler.transform(self.svd.transform(self.gene_scaler.transform(S_all)))
        for idx, drug_name in enumerate(sig_df.index):
            self.drug_to_raw[str(drug_name)] = S_all[idx]
            self.drug_to_emb[str(drug_name)] = Z_all[idx]

        raw_train_pairs = self._build_pair_matrix(train_df)
        self.pair_scaler = StandardScaler()
        self.pair_scaler.fit(raw_train_pairs)
        return self

    def _build_pair_matrix(self, df: pd.DataFrame) -> np.ndarray:
        c1_list = df["canon_1"].tolist()
        c2_list = df["canon_2"].tolist()

        Z1 = np.vstack([self.drug_to_emb[c] for c in c1_list])
        Z2 = np.vstack([self.drug_to_emb[c] for c in c2_list])

        V1 = np.vstack([self.drug_to_raw[c] for c in c1_list])
        V2 = np.vstack([self.drug_to_raw[c] for c in c2_list])

        # Tam gen uzayı etkileşim özetleri (6 skaler)
        norm1 = np.linalg.norm(V1, axis=1)
        norm2 = np.linalg.norm(V2, axis=1)
        norm_sum = np.linalg.norm(V1 + V2, axis=1)
        dot_12 = np.sum(V1 * V2, axis=1)
        cos_sim = dot_12 / ((norm1 + 1e-8) * (norm2 + 1e-8))

        v1_c = V1 - V1.mean(axis=1, keepdims=True)
        v2_c = V2 - V2.mean(axis=1, keepdims=True)
        pearson_12 = np.sum(v1_c * v2_c, axis=1) / (
            (np.linalg.norm(v1_c, axis=1) + 1e-8) * (np.linalg.norm(v2_c, axis=1) + 1e-8)
        )
        sign_concordance = np.mean(np.sign(V1) * np.sign(V2), axis=1)

        scalars = np.column_stack([cos_sim, pearson_12, norm1, norm2, norm_sum, sign_concordance])

        pair_feats = np.hstack(
            [
                Z1,
                Z2,
                Z1 + Z2,
                Z1 - Z2,
                np.abs(Z1 - Z2),
                Z1 * Z2,
                scalars,
            ]
        )
        return pair_feats.astype(np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self.pair_scaler is not None, "Önce fit() çağrılmalıdır."
        raw_pairs = self._build_pair_matrix(df)
        return self.pair_scaler.transform(raw_pairs).astype(np.float32)


def evaluate_tahoe_ridge(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    target_col: str,
    components_grid: Tuple[int, ...] = (8, 16),
    alphas: Tuple[float, ...] = (1.0, 10.0, 100.0, 500.0, 2000.0),
) -> Tuple[Dict[str, Optional[float]], str]:
    """
    Tahoe-100M pertürbasyon çifti öznitelikleri + yalnızca Cell_Line_ID One-Hot
    ile Ridge Regression modelini valid seti üzerinde seçer ve test setinde ölçer.
    """
    cell_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    C_train = cell_enc.fit_transform(train_df[["Cell_Line_ID"]].astype(str))
    C_valid = cell_enc.transform(valid_df[["Cell_Line_ID"]].astype(str))
    C_test = cell_enc.transform(test_df[["Cell_Line_ID"]].astype(str))

    y_train = train_df[target_col].to_numpy(dtype=float)
    y_valid = valid_df[target_col].to_numpy(dtype=float)
    y_test = test_df[target_col].to_numpy(dtype=float)

    best_rmse = float("inf")
    best_model: Optional[Ridge] = None
    best_X_test = None
    best_desc = ""

    for n_comp in components_grid:
        featurizer = TahoePairFeaturizer(n_components=n_comp, random_state=42).fit(train_df, sig_df)
        X_train = sparse.hstack([sparse.csr_matrix(featurizer.transform(train_df)), C_train], format="csr")
        X_valid = sparse.hstack([sparse.csr_matrix(featurizer.transform(valid_df)), C_valid], format="csr")
        X_test = sparse.hstack([sparse.csr_matrix(featurizer.transform(test_df)), C_test], format="csr")

        for alpha in alphas:
            model = Ridge(alpha=alpha, random_state=42)
            model.fit(X_train, y_train)
            pred_val = model.predict(X_valid)
            val_rmse = float(np.sqrt(mean_squared_error(y_valid, pred_val)))
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_model = model
                best_X_test = X_test
                best_desc = f"SVD={featurizer.actual_components}, alpha={alpha}"

    assert best_model is not None and best_X_test is not None
    pred_test = best_model.predict(best_X_test)
    return compute_metrics(y_test, pred_test), best_desc


def _build_tree_features(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    target_col: str,
    n_components: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Ağaç tabanlı model için Tahoe çift öznitelikleri + yalnızca train'den öğrenilmiş
    hücre hattı istatistikleri ve kategorik Cell_Line_ID kodu üretir (Drug_ID yok).
    """
    featurizer = TahoePairFeaturizer(n_components=n_components, random_state=42).fit(train_df, sig_df)
    P_train = featurizer.transform(train_df)
    P_valid = featurizer.transform(valid_df)
    P_test = featurizer.transform(test_df)

    # Hücre hattı hedef özeti (yalnızca train'den; sıfır ilaç sızıntısı)
    global_mean = float(train_df[target_col].mean())
    global_std = float(train_df[target_col].std())
    cell_stats = train_df.groupby("Cell_Line_ID")[target_col].agg(["mean", "std"]).fillna(global_std)

    unique_cells = sorted(train_df["Cell_Line_ID"].astype(str).unique())
    cell_to_idx = {c: i for i, c in enumerate(unique_cells)}
    unknown_idx = len(unique_cells)

    def encode_cells(df: pd.DataFrame) -> np.ndarray:
        c_str = df["Cell_Line_ID"].astype(str)
        c_code = c_str.map(cell_to_idx).fillna(unknown_idx).to_numpy(dtype=np.float32)
        c_mean = c_str.map(cell_stats["mean"]).fillna(global_mean).to_numpy(dtype=np.float32)
        c_std = c_str.map(cell_stats["std"]).fillna(global_std).to_numpy(dtype=np.float32)
        return np.column_stack([c_mean, c_std, c_code])

    X_train = np.hstack([P_train, encode_cells(train_df)])
    X_valid = np.hstack([P_valid, encode_cells(valid_df)])
    X_test = np.hstack([P_test, encode_cells(test_df)])
    cell_cat_col_idx = X_train.shape[1] - 1
    return X_train, X_valid, X_test, cell_cat_col_idx


def evaluate_tahoe_gbdt(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    target_col: str,
    components_grid: Tuple[int, ...] = (8, 16),
) -> Tuple[Dict[str, Optional[float]], str, str]:
    """
    Tahoe-100M pertürbasyon çifti öznitelikleri + Cell_Line_ID bağlamı ile
    LightGBM (mevcutsa) veya scikit-learn HistGradientBoostingRegressor eğitir.
    """
    y_train = train_df[target_col].to_numpy(dtype=float)
    y_valid = valid_df[target_col].to_numpy(dtype=float)
    y_test = test_df[target_col].to_numpy(dtype=float)

    best_rmse = float("inf")
    best_model = None
    best_X_test = None
    best_desc = ""
    backend_name = "LightGBM" if HAS_LIGHTGBM else "HistGBDT"

    for n_comp in components_grid:
        X_train, X_valid, X_test, cat_idx = _build_tree_features(
            train_df, valid_df, test_df, sig_df, target_col, n_comp
        )
        for num_leaves in (15, 31):
            for reg_lambda in (1.0, 10.0):
                if HAS_LIGHTGBM:
                    model = lgb.LGBMRegressor(
                        n_estimators=500,
                        learning_rate=0.05,
                        num_leaves=num_leaves,
                        min_child_samples=30,
                        subsample_for_bin=50000,
                        colsample_bytree=0.8,
                        reg_lambda=reg_lambda,
                        random_state=42,
                        n_jobs=4,
                        verbose=-1,
                    )
                    model.fit(
                        X_train,
                        y_train,
                        eval_set=[(X_valid, y_valid)],
                        categorical_feature=[cat_idx],
                        callbacks=[lgb.early_stopping(30, verbose=False)],
                    )
                else:
                    model = HistGradientBoostingRegressor(
                        max_iter=300,
                        learning_rate=0.05,
                        max_leaf_nodes=num_leaves,
                        min_samples_leaf=30,
                        l2_regularization=reg_lambda,
                        categorical_features=[cat_idx],
                        early_stopping=True,
                        validation_fraction=None,
                        random_state=42,
                    )
                    model.fit(X_train, y_train)

                pred_val = model.predict(X_valid)
                val_rmse = float(np.sqrt(mean_squared_error(y_valid, pred_val)))
                if val_rmse < best_rmse:
                    best_rmse = val_rmse
                    best_model = model
                    best_X_test = X_test
                    best_desc = f"SVD={min(n_comp, len(set(train_df['canon_1']) | set(train_df['canon_2'])) - 2)}, leaves={num_leaves}, l2={reg_lambda}"

    assert best_model is not None and best_X_test is not None
    pred_test = best_model.predict(best_X_test)
    return compute_metrics(y_test, pred_test), backend_name, best_desc


def print_comparison_table(
    target_col: str,
    regime_label: str,
    n_test: int,
    rows: List[Tuple[str, Dict[str, Optional[float]]]],
) -> None:
    """Kıyaslama sonuçlarını yan yana okunabilir tablo halinde yazdırır."""
    col_widths = (52, 11, 13, 13)
    header = (
        f"| {'Model':<{col_widths[0]}} "
        f"| {'RMSE':>{col_widths[1]}} "
        f"| {'Pearson r':>{col_widths[2]}} "
        f"| {'Spearman ρ':>{col_widths[3]}} |"
    )
    sep = (
        f"+-{'-' * col_widths[0]}-"
        f"+-{'-' * col_widths[1]}-"
        f"+-{'-' * col_widths[2]}-"
        f"+-{'-' * col_widths[3]}-+"
    )
    print(f"\n=== {target_col} | {regime_label} (n_test={n_test:,}) ===")
    print(sep)
    print(header)
    print(sep)
    for name, m in rows:
        print(
            f"| {name:<{col_widths[0]}} "
            f"| {format_metric(m['rmse']):>{col_widths[1]}} "
            f"| {format_metric(m['pearson']):>{col_widths[2]}} "
            f"| {format_metric(m['spearman']):>{col_widths[3]}} |"
        )
    print(sep)


def run_model_v1(
    data_dir: str = "./data",
    sig_path: str = "./data/tahoe_drug_signatures.parquet",
    targets: Tuple[str, ...] = ("CSS", "Synergy_ZIP"),
    seed: int = 42,
) -> pd.DataFrame:
    """
    Katı bölme üzerinde One-Hot ID + Ridge ile Tahoe-100M Pertürbasyon
    modellerini (Ridge ve LightGBM/HistGBDT) kıyaslar ve CSV olarak kaydeder.
    """
    print(f"[Ortam] Ağaç modeli arka ucu: {'LightGBM' if HAS_LIGHTGBM else 'HistGradientBoostingRegressor (sklearn)'}")
    splits, sig_df = prepare_matched_strict_splits(data_dir=data_dir, sig_path=sig_path, seed=seed, verbose=True)

    regimes: List[Tuple[str, str, str]] = [
        ("test_both_cold", "valid_both_cold", "Tam Katı Çift (İki İlaç da Görülmemiş)"),
        ("test_single_cold", "valid", "Tek İlaç Görülmemiş (1 Yeni + 1 Bilinen)"),
        ("test", "valid", "Birleşik Cold-Drug (En Az 1 Yeni İlaç)"),
    ]

    records: List[Dict[str, object]] = []

    for target_col in targets:
        train_df = splits["train"].dropna(subset=[target_col]).reset_index(drop=True)

        for test_key, valid_key, regime_label in regimes:
            valid_df = splits[valid_key].dropna(subset=[target_col]).reset_index(drop=True)
            test_df = splits[test_key].dropna(subset=[target_col]).reset_index(drop=True)

            # A) Biyolojisiz Kontrol: One-Hot ID + Ridge
            oh_metrics, oh_alpha = evaluate_onehot_ridge_baseline(
                train_df,
                valid_df,
                test_df,
                target_col,
                alphas=(0.1, 1.0, 10.0, 100.0, 500.0),
            )

            # B1) Tahoe-100M Pertürbasyon İmzası + Ridge
            tr_metrics, tr_desc = evaluate_tahoe_ridge(
                train_df, valid_df, test_df, sig_df, target_col
            )

            # B2) Tahoe-100M Pertürbasyon İmzası + LightGBM / HistGBDT
            gb_metrics, gb_backend, gb_desc = evaluate_tahoe_gbdt(
                train_df, valid_df, test_df, sig_df, target_col
            )

            rows = [
                (f"One-Hot ID + Ridge (alpha={oh_alpha})", oh_metrics),
                (f"Tahoe-100M + Ridge ({tr_desc})", tr_metrics),
                (f"Tahoe-100M + {gb_backend} ({gb_desc})", gb_metrics),
            ]
            print_comparison_table(target_col, regime_label, len(test_df), rows)

            for label, m in rows:
                records.append(
                    {
                        "target": target_col,
                        "regime": test_key,
                        "regime_label": regime_label,
                        "n_train": len(train_df),
                        "n_valid": len(valid_df),
                        "n_test": len(test_df),
                        "model": label,
                        "rmse": m["rmse"],
                        "pearson_r": m["pearson"],
                        "spearman_rho": m["spearman"],
                    }
                )

    results_df = pd.DataFrame(records)
    out_csv = os.path.join(data_dir, "model_v1_results.csv")
    results_df.to_csv(out_csv, index=False)
    print(f"\n[Kayıt] 3. Aşama model kıyaslama sonuçları kaydedildi: {os.path.abspath(out_csv)}")
    return results_df


if __name__ == "__main__":
    run_model_v1(data_dir="./data", sig_path="./data/tahoe_drug_signatures.parquet")
