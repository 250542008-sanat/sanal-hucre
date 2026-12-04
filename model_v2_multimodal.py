"""
model_v2_multimodal.py
======================
Model v2 — 1. Deney: Multi-Modal (RDKit Kimya + Tahoe-100M Biyoloji) ve
Aşırı Öğrenme (Overfitting) Kontrolü için 5-Fold Drug-Group Çapraz Doğrulama.

Temel İyileştirmeler (model_v1 -> model_v2):
1. Permütasyon-Simetrik (Sıradan Bağımsız) Çift Öznitelikleri:
   {Drug1, Drug2} sırasına ezberlemeyi önlemek için z1, z2, z1-z2 yerine
   (u1 + u2), |u1 - u2|, (u1 * u2) ve simetrik skaler etkileşimler kullanılır.
2. Multi-Modal Temsil:
   - Kimya: RDKit Morgan Fingerprint (radius=2, nBits=1024 -> fold-içi SVD=16)
     + 10 temel fizikokimyasal tanımlayıcı + Morgan Tanimoto benzerliği.
   - Biyoloji: Tahoe-100M 1,000 gen pertürbasyon imzası (-> fold-içi SVD=16)
     + tam gen uzayında 6 simetrik etkileşim skaler özeti.
3. İç İlaç-Grubu Doğrulaması (Nested Drug-Group Validation) + Düzenlileştirme:
   Düşük derinlikli düzenli LightGBM (max_depth=3, num_leaves∈{7,11},
   min_child_samples=80, reg_alpha=5.0, reg_lambda∈{15,50}) ve Ridge
   hiperparametreleri yalnızca o katlamanın eğitim ilaçlarından ayrılan
   iç doğrulama ilaçlarının 'both_cold' çiftleri üzerinde seçilir.
4. 5-Fold Drug-Group CV:
   Hem single_cold hem both_cold rejimlerinde CSS ve Synergy_ZIP için
   5 katlamanın Ortalama ± Std (RMSE, Pearson r, Spearman ρ) skorları raporlanır.
"""

from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tdc.multi_pred import DrugSyn

from baseline_test import compute_metrics, evaluate_onehot_ridge_baseline
from splits import canonicalize_drug_name

# RDKit parse uyarılarını sustur
RDLogger.DisableLog("rdApp.*")


PHYSCHEM_NAMES: Tuple[str, ...] = (
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "NumAromaticRings",
    "FractionCSP3",
    "QED",
)


def _select_main_fragment(mol: Chem.Mol) -> Chem.Mol:
    """Tuz/çözücü parçalarından ağır atom sayısı en büyük ana molekülü seçer."""
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return mol
    return max(frags, key=lambda m: m.GetNumHeavyAtoms())


def compute_rdkit_drug_features(
    matched_df: pd.DataFrame,
    radius: int = 2,
    n_bits: int = 1024,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    DrugComb alt kümesindeki her kanonik ilaç için SMILES dizisinden
    (1024-bit Morgan fingerprint + 10 fizikokimyasal tanımlayıcı) üretir.
    """
    d1 = matched_df[["canon_1", "Drug1"]].rename(columns={"canon_1": "canon", "Drug1": "smiles"})
    d2 = matched_df[["canon_2", "Drug2"]].rename(columns={"canon_2": "canon", "Drug2": "smiles"})
    drug_smiles = (
        pd.concat([d1, d2], ignore_index=True)
        .dropna(subset=["canon", "smiles"])
        .drop_duplicates(subset=["canon"])
        .sort_values("canon")
        .reset_index(drop=True)
    )

    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fp_rows: List[np.ndarray] = []
    phys_rows: List[np.ndarray] = []
    canon_names: List[str] = []

    for row in drug_smiles.itertuples(index=False):
        canon = str(row.canon)
        smiles = str(row.smiles)
        canon_names.append(canon)

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            fp_rows.append(np.zeros(n_bits, dtype=np.float32))
            phys_rows.append(np.zeros(len(PHYSCHEM_NAMES), dtype=np.float32))
            continue

        main_mol = _select_main_fragment(mol)
        fp = morgan_gen.GetFingerprintAsNumPy(main_mol).astype(np.float32)
        fp_rows.append(fp)

        vals: List[float] = []
        funcs: Sequence[Callable[[Chem.Mol], float]] = (
            Descriptors.MolWt,
            Descriptors.MolLogP,
            Descriptors.TPSA,
            Descriptors.NumHDonors,
            Descriptors.NumHAcceptors,
            Descriptors.NumRotatableBonds,
            Descriptors.RingCount,
            Descriptors.NumAromaticRings,
            Descriptors.FractionCSP3,
            QED.qed,
        )
        for fn in funcs:
            try:
                v = float(fn(main_mol))
            except Exception:
                v = 0.0
            vals.append(0.0 if not np.isfinite(v) else v)
        phys_rows.append(np.array(vals, dtype=np.float32))

    fp_df = pd.DataFrame(np.vstack(fp_rows), index=canon_names)
    phys_df = pd.DataFrame(np.vstack(phys_rows), index=canon_names, columns=list(PHYSCHEM_NAMES))
    return fp_df, phys_df


class SymmetricChemPairFeaturizer:
    """
    Sızıntısız ve permütasyon-simetrik RDKit Kimyasal Çift Öznitelik Çıkarıcı.
    Morgan FP SVD + fizikokimyasal ölçekleyici yalnızca eğitim ilaçları (D_train)
    üzerinde fit edilir; çift için (u1+u2, |u1-u2|, u1*u2) + 4 simetrik skaler üretir.
    """

    def __init__(self, n_components: int = 16, random_state: int = 42) -> None:
        self.requested_components = n_components
        self.random_state = random_state
        self.svd: Optional[TruncatedSVD] = None
        self.fp_emb_scaler: Optional[StandardScaler] = None
        self.phys_scaler: Optional[StandardScaler] = None
        self.pair_scaler: Optional[StandardScaler] = None
        self.drug_to_u: Dict[str, np.ndarray] = {}
        self.drug_to_fp: Dict[str, np.ndarray] = {}
        self.drug_to_phys: Dict[str, np.ndarray] = {}

    def fit(self, train_canons: Sequence[str], train_df: pd.DataFrame, fp_df: pd.DataFrame, phys_df: pd.DataFrame) -> "SymmetricChemPairFeaturizer":
        tr_list = sorted(set(train_canons))
        n_comp = min(self.requested_components, max(2, len(tr_list) - 2), fp_df.shape[1] - 1)

        fp_tr = fp_df.loc[tr_list].to_numpy(dtype=np.float64)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        z_fp_tr = self.svd.fit_transform(fp_tr)
        self.fp_emb_scaler = StandardScaler().fit(z_fp_tr)

        phys_tr = phys_df.loc[tr_list].to_numpy(dtype=np.float64)
        self.phys_scaler = StandardScaler().fit(phys_tr)

        fp_all = fp_df.to_numpy(dtype=np.float64)
        z_fp_all = self.fp_emb_scaler.transform(self.svd.transform(fp_all))
        phys_all_scaled = self.phys_scaler.transform(phys_df.to_numpy(dtype=np.float64))

        for i, d_name in enumerate(fp_df.index):
            key = str(d_name)
            self.drug_to_fp[key] = fp_all[i]
            self.drug_to_phys[key] = phys_all_scaled[i]
            self.drug_to_u[key] = np.concatenate([z_fp_all[i], phys_all_scaled[i]])

        raw_train = self._build_pair_matrix(train_df)
        self.pair_scaler = StandardScaler().fit(raw_train)
        return self

    def _build_pair_matrix(self, df: pd.DataFrame) -> np.ndarray:
        c1 = df["canon_1"].tolist()
        c2 = df["canon_2"].tolist()

        U1 = np.vstack([self.drug_to_u[c] for c in c1])
        U2 = np.vstack([self.drug_to_u[c] for c in c2])

        FP1 = np.vstack([self.drug_to_fp[c] for c in c1])
        FP2 = np.vstack([self.drug_to_fp[c] for c in c2])
        inter = np.sum(FP1 * FP2, axis=1)
        b1 = np.sum(FP1, axis=1)
        b2 = np.sum(FP2, axis=1)
        union = b1 + b2 - inter
        tanimoto = inter / np.maximum(union, 1e-8)
        min_bits = np.minimum(b1, b2)
        max_bits = np.maximum(b1, b2)

        P1 = np.vstack([self.drug_to_phys[c] for c in c1])
        P2 = np.vstack([self.drug_to_phys[c] for c in c2])
        phys_cos = np.sum(P1 * P2, axis=1) / (
            (np.linalg.norm(P1, axis=1) + 1e-8) * (np.linalg.norm(P2, axis=1) + 1e-8)
        )

        scalars = np.column_stack([tanimoto, min_bits, max_bits, phys_cos])
        feats = np.hstack([U1 + U2, np.abs(U1 - U2), U1 * U2, scalars])
        return feats.astype(np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self.pair_scaler is not None
        return self.pair_scaler.transform(self._build_pair_matrix(df)).astype(np.float32)


class SymmetricBioPairFeaturizer:
    """
    Sızıntısız ve permütasyon-simetrik Tahoe-100M Biyolojik Çift Öznitelik Çıkarıcı.
    gen ölçekleyici ve TruncatedSVD yalnızca eğitim ilaçları (D_train) üzerinde
    fit edilir; çift için (z1+z2, |z1-z2|, z1*z2) + 6 simetrik gen-uzayı skaler üretir.
    """

    def __init__(self, n_components: int = 16, random_state: int = 42) -> None:
        self.requested_components = n_components
        self.random_state = random_state
        self.gene_scaler: Optional[StandardScaler] = None
        self.svd: Optional[TruncatedSVD] = None
        self.emb_scaler: Optional[StandardScaler] = None
        self.pair_scaler: Optional[StandardScaler] = None
        self.drug_to_raw: Dict[str, np.ndarray] = {}
        self.drug_to_z: Dict[str, np.ndarray] = {}

    def fit(self, train_canons: Sequence[str], train_df: pd.DataFrame, sig_df: pd.DataFrame) -> "SymmetricBioPairFeaturizer":
        tr_list = sorted(set(train_canons))
        n_comp = min(self.requested_components, max(2, len(tr_list) - 2), sig_df.shape[1] - 1)

        S_tr = sig_df.loc[tr_list].to_numpy(dtype=np.float64)
        self.gene_scaler = StandardScaler().fit(S_tr)
        S_tr_s = self.gene_scaler.transform(S_tr)

        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        Z_tr = self.svd.fit_transform(S_tr_s)
        self.emb_scaler = StandardScaler().fit(Z_tr)

        S_all = sig_df.to_numpy(dtype=np.float64)
        Z_all = self.emb_scaler.transform(self.svd.transform(self.gene_scaler.transform(S_all)))
        for i, d_name in enumerate(sig_df.index):
            key = str(d_name)
            self.drug_to_raw[key] = S_all[i]
            self.drug_to_z[key] = Z_all[i]

        raw_train = self._build_pair_matrix(train_df)
        self.pair_scaler = StandardScaler().fit(raw_train)
        return self

    def _build_pair_matrix(self, df: pd.DataFrame) -> np.ndarray:
        c1 = df["canon_1"].tolist()
        c2 = df["canon_2"].tolist()

        Z1 = np.vstack([self.drug_to_z[c] for c in c1])
        Z2 = np.vstack([self.drug_to_z[c] for c in c2])

        V1 = np.vstack([self.drug_to_raw[c] for c in c1])
        V2 = np.vstack([self.drug_to_raw[c] for c in c2])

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


def _split_inner_drug_val(
    train_canons: Sequence[str],
    train_df: pd.DataFrame,
    seed: int,
) -> Tuple[List[str], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Dış eğitim ilaçlarını iç eğitim (~%78) ve iç doğrulama (~%22) ilaçlarına ayırır;
    hiperparametre seçiminde aşırı öğrenmeyi önlemek için iç both_cold / birleşik valid üretir.
    """
    canons = sorted(set(train_canons))
    rng = np.random.RandomState(seed)
    rng.shuffle(canons)
    n_val = max(5, int(round(len(canons) * 0.22)))
    val_set = set(canons[:n_val])
    in_tr_list = sorted(canons[n_val:])
    tr_set = set(in_tr_list)

    c1_tr = train_df["canon_1"].isin(tr_set)
    c2_tr = train_df["canon_2"].isin(tr_set)
    c1_va = train_df["canon_1"].isin(val_set)
    c2_va = train_df["canon_2"].isin(val_set)

    inner_tr = train_df[c1_tr & c2_tr].reset_index(drop=True)
    inner_val_both = train_df[c1_va & c2_va].reset_index(drop=True)
    inner_val_all = train_df[(c1_va | c2_va)].reset_index(drop=True)
    if len(inner_val_both) < 50:
        inner_val_both = inner_val_all
    return in_tr_list, inner_tr, inner_val_both, inner_val_all


def _encode_cell_context_for_tree(
    train_df: pd.DataFrame,
    other_dfs: Sequence[pd.DataFrame],
    target_col: str,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Yalnızca train_df üzerinde hücre hattı hedef istatistikleri + kategorik kod üretir."""
    g_mean = float(train_df[target_col].mean())
    g_std = float(train_df[target_col].std())
    stats = train_df.groupby("Cell_Line_ID")[target_col].agg(["mean", "std"]).fillna(g_std)

    cells = sorted(train_df["Cell_Line_ID"].astype(str).unique())
    c_map = {c: i for i, c in enumerate(cells)}
    unk = len(cells)

    def enc(df: pd.DataFrame) -> np.ndarray:
        s = df["Cell_Line_ID"].astype(str)
        return np.column_stack(
            [
                s.map(stats["mean"]).fillna(g_mean).to_numpy(dtype=np.float32),
                s.map(stats["std"]).fillna(g_std).to_numpy(dtype=np.float32),
                s.map(c_map).fillna(unk).to_numpy(dtype=np.float32),
            ]
        )

    return enc(train_df), [enc(d) for d in other_dfs]


def _make_pair_features(
    modality: str,
    fit_canons: Sequence[str],
    fit_df: pd.DataFrame,
    eval_dfs: Sequence[pd.DataFrame],
    sig_df: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    n_components: int = 16,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """İstenen modaliteye ('chem', 'bio', 'multimodal') göre sızıntısız çift öznitelikleri üretir."""
    if modality == "chem":
        fe = SymmetricChemPairFeaturizer(n_components=n_components).fit(fit_canons, fit_df, fp_df, phys_df)
        return fe.transform(fit_df), [fe.transform(d) for d in eval_dfs]

    if modality == "bio":
        fe = SymmetricBioPairFeaturizer(n_components=n_components).fit(fit_canons, fit_df, sig_df)
        return fe.transform(fit_df), [fe.transform(d) for d in eval_dfs]

    if modality == "multimodal":
        fe_c = SymmetricChemPairFeaturizer(n_components=n_components).fit(fit_canons, fit_df, fp_df, phys_df)
        fe_b = SymmetricBioPairFeaturizer(n_components=n_components).fit(fit_canons, fit_df, sig_df)
        X_fit = np.hstack([fe_c.transform(fit_df), fe_b.transform(fit_df)])
        X_evals = [np.hstack([fe_c.transform(d), fe_b.transform(d)]) for d in eval_dfs]
        return X_fit, X_evals

    raise ValueError(f"Bilinmeyen modalite: {modality}")


def run_ridge_with_nested_val(
    modality: str,
    train_canons: Sequence[str],
    train_df: pd.DataFrame,
    test_single_df: pd.DataFrame,
    test_both_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    target_col: str,
    fold_seed: int,
    n_components: int = 16,
) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[float]]]:
    """
    İç ilaç-grubu doğrulaması ile en iyi Ridge alpha değerini seçer,
    ardından tam train_df üzerinde eğitip dış test_single ve test_both üzerinde ölçer.
    """
    in_canons, in_tr, in_val_both, in_val_all = _split_inner_drug_val(
        train_canons, train_df, seed=fold_seed + 100
    )

    cell_enc_in = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    C_in_tr = cell_enc_in.fit_transform(in_tr[["Cell_Line_ID"]].astype(str))
    C_in_vb = cell_enc_in.transform(in_val_both[["Cell_Line_ID"]].astype(str))
    C_in_va = cell_enc_in.transform(in_val_all[["Cell_Line_ID"]].astype(str))

    P_in_tr, [P_in_vb, P_in_va] = _make_pair_features(
        modality, in_canons, in_tr, [in_val_both, in_val_all], sig_df, fp_df, phys_df, n_components
    )
    X_in_tr = sparse.hstack([sparse.csr_matrix(P_in_tr), C_in_tr], format="csr")
    X_in_vb = sparse.hstack([sparse.csr_matrix(P_in_vb), C_in_vb], format="csr")
    X_in_va = sparse.hstack([sparse.csr_matrix(P_in_va), C_in_va], format="csr")

    y_in_tr = in_tr[target_col].to_numpy(dtype=float)
    y_in_vb = in_val_both[target_col].to_numpy(dtype=float)
    y_in_va = in_val_all[target_col].to_numpy(dtype=float)

    best_alpha = 500.0
    best_score = float("inf")
    for alpha in (10.0, 100.0, 500.0, 2000.0, 10000.0):
        m = Ridge(alpha=alpha, random_state=42).fit(X_in_tr, y_in_tr)
        rmse_vb = float(np.sqrt(mean_squared_error(y_in_vb, m.predict(X_in_vb))))
        rmse_va = float(np.sqrt(mean_squared_error(y_in_va, m.predict(X_in_va))))
        score = 0.5 * rmse_vb + 0.5 * rmse_va
        if score < best_score:
            best_score = score
            best_alpha = alpha

    # Seçilen alpha ile dış eğitim ilaçlarının tamamında yeniden eğit
    cell_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    C_tr = cell_enc.fit_transform(train_df[["Cell_Line_ID"]].astype(str))
    C_ts = cell_enc.transform(test_single_df[["Cell_Line_ID"]].astype(str))
    C_tb = cell_enc.transform(test_both_df[["Cell_Line_ID"]].astype(str))

    P_tr, [P_ts, P_tb] = _make_pair_features(
        modality, train_canons, train_df, [test_single_df, test_both_df], sig_df, fp_df, phys_df, n_components
    )
    X_tr = sparse.hstack([sparse.csr_matrix(P_tr), C_tr], format="csr")
    X_ts = sparse.hstack([sparse.csr_matrix(P_ts), C_ts], format="csr")
    X_tb = sparse.hstack([sparse.csr_matrix(P_tb), C_tb], format="csr")

    model = Ridge(alpha=best_alpha, random_state=42).fit(X_tr, train_df[target_col].to_numpy(dtype=float))
    m_single = compute_metrics(test_single_df[target_col].to_numpy(dtype=float), model.predict(X_ts))
    m_both = compute_metrics(test_both_df[target_col].to_numpy(dtype=float), model.predict(X_tb))
    return m_single, m_both


def run_lgbm_with_nested_val(
    modality: str,
    train_canons: Sequence[str],
    train_df: pd.DataFrame,
    test_single_df: pd.DataFrame,
    test_both_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    fp_df: pd.DataFrame,
    phys_df: pd.DataFrame,
    target_col: str,
    fold_seed: int,
    n_components: int = 16,
) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[float]]]:
    """
    Düşük derinlikli düzenli LightGBM hiperparametrelerini (num_leaves, reg_lambda,
    optimal n_estimators) iç ilaç-grubu doğrulaması üzerinde seçer ve tüm eğitim
    ilaçlarıyla yeniden eğitip dış test katlamasında değerlendirir.
    """
    in_canons, in_tr, in_val_both, in_val_all = _split_inner_drug_val(
        train_canons, train_df, seed=fold_seed + 200
    )

    P_in_tr, [P_in_vb, P_in_va] = _make_pair_features(
        modality, in_canons, in_tr, [in_val_both, in_val_all], sig_df, fp_df, phys_df, n_components
    )
    C_in_tr, [C_in_vb, C_in_va] = _encode_cell_context_for_tree(
        in_tr, [in_val_both, in_val_all], target_col
    )
    X_in_tr = np.hstack([P_in_tr, C_in_tr])
    X_in_vb = np.hstack([P_in_vb, C_in_vb])
    X_in_va = np.hstack([P_in_va, C_in_va])
    cat_idx = X_in_tr.shape[1] - 1

    y_in_tr = in_tr[target_col].to_numpy(dtype=float)
    y_in_vb = in_val_both[target_col].to_numpy(dtype=float)
    y_in_va = in_val_all[target_col].to_numpy(dtype=float)

    best_score = float("inf")
    best_params = {"num_leaves": 7, "reg_lambda": 50.0, "n_estimators": 120}

    for num_leaves in (7, 11):
        for reg_lambda in (15.0, 50.0):
            m = lgb.LGBMRegressor(
                n_estimators=350,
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
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            best_iter = max(40, int(m.best_iteration_ or 100))
            rmse_vb = float(np.sqrt(mean_squared_error(y_in_vb, m.predict(X_in_vb))))
            rmse_va = float(np.sqrt(mean_squared_error(y_in_va, m.predict(X_in_va))))
            score = 0.5 * rmse_vb + 0.5 * rmse_va
            if score < best_score:
                best_score = score
                best_params = {
                    "num_leaves": num_leaves,
                    "reg_lambda": reg_lambda,
                    "n_estimators": best_iter,
                }

    # Dış eğitim ilaçlarının tamamında yeniden eğit
    P_tr, [P_ts, P_tb] = _make_pair_features(
        modality, train_canons, train_df, [test_single_df, test_both_df], sig_df, fp_df, phys_df, n_components
    )
    C_tr, [C_ts, C_tb] = _encode_cell_context_for_tree(
        train_df, [test_single_df, test_both_df], target_col
    )
    X_tr = np.hstack([P_tr, C_tr])
    X_ts = np.hstack([P_ts, C_ts])
    X_tb = np.hstack([P_tb, C_tb])

    final_model = lgb.LGBMRegressor(
        n_estimators=int(best_params["n_estimators"]),
        learning_rate=0.03,
        max_depth=3,
        num_leaves=int(best_params["num_leaves"]),
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=5.0,
        reg_lambda=float(best_params["reg_lambda"]),
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    final_model.fit(X_tr, train_df[target_col].to_numpy(dtype=float), categorical_feature=[X_tr.shape[1] - 1])

    m_single = compute_metrics(test_single_df[target_col].to_numpy(dtype=float), final_model.predict(X_ts))
    m_both = compute_metrics(test_both_df[target_col].to_numpy(dtype=float), final_model.predict(X_tb))
    return m_single, m_both


def summarize_and_print_cv(summary_df: pd.DataFrame, title: str) -> None:
    """5-fold CV sonuçlarını Ortalama ± Std biçiminde temiz tablo olarak yazdırır."""
    col_w = (44, 17, 17, 17)
    sep = f"+-{'-'*col_w[0]}-+-{'-'*col_w[1]}-+-{'-'*col_w[2]}-+-{'-'*col_w[3]}-+"
    hdr = (
        f"| {'Model':<{col_w[0]}} "
        f"| {'RMSE (Ort±Std)':>{col_w[1]}} "
        f"| {'Pearson r':>{col_w[2]}} "
        f"| {'Spearman ρ':>{col_w[3]}} |"
    )
    print(f"\n=== {title} ===")
    print(sep)
    print(hdr)
    print(sep)
    for row in summary_df.itertuples(index=False):
        rmse_s = f"{row.rmse_mean:.4f}±{row.rmse_std:.3f}"
        p_s = f"{row.pearson_mean:.4f}±{row.pearson_std:.3f}"
        sp_s = f"{row.spearman_mean:.4f}±{row.spearman_std:.3f}"
        print(f"| {row.model:<{col_w[0]}} | {rmse_s:>{col_w[1]}} | {p_s:>{col_w[2]}} | {sp_s:>{col_w[3]}} |")
    print(sep)


def run_multimodal_cv(
    data_dir: str = "./data",
    sig_path: str = "./data/tahoe_drug_signatures.parquet",
    targets: Tuple[str, ...] = ("CSS", "Synergy_ZIP"),
    n_splits: int = 5,
    n_components: int = 16,
    seed: int = 42,
) -> pd.DataFrame:
    """
    44 kanonik ilaç üzerinde 5-Fold Drug-Group CV çalıştırarak Yalnızca Kimya,
    Yalnızca Biyoloji ve Multi-Modal modellerini One-Hot ID kontrolüyle kıyaslar.
    """
    sig_df = pd.read_parquet(sig_path)
    sig_df.index = sig_df.index.astype(str)
    available_drugs = set(sig_df.index)

    dc_df = DrugSyn(name="DrugComb", path=data_dir).get_data().copy()
    dc_df["canon_1"] = dc_df["Drug1_ID"].astype(str).map(canonicalize_drug_name)
    dc_df["canon_2"] = dc_df["Drug2_ID"].astype(str).map(canonicalize_drug_name)
    matched_df = dc_df[
        dc_df["canon_1"].isin(available_drugs) & dc_df["canon_2"].isin(available_drugs)
    ].reset_index(drop=True)

    fp_df, phys_df = compute_rdkit_drug_features(matched_df, radius=2, n_bits=1024)
    unique_canons = np.array(sorted(available_drugs))

    print(f"\n=== Model v2 Multi-Modal 5-Fold Drug-Group CV ===")
    print(f"Eşleşmeli satır : {len(matched_df):,} | Kanonik ilaç : {len(unique_canons)}")
    print(f"RDKit öznitelik : Morgan FP {fp_df.shape[1]}-bit -> SVD={n_components} + {phys_df.shape[1]} fizikokimyasal")
    print(f"Tahoe öznitelik : {sig_df.shape[1]} gen -> SVD={n_components} + 6 simetrik etkileşim")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    all_records: List[Dict[str, object]] = []

    model_specs = [
        ("One-Hot ID + Ridge (Kontrol)", "onehot", "ridge"),
        ("Yalnızca Kimya (RDKit) + Ridge", "chem", "ridge"),
        ("Yalnızca Kimya (RDKit) + Düzenli LGBM", "chem", "lgbm"),
        ("Yalnızca Biyoloji (Tahoe) + Ridge", "bio", "ridge"),
        ("Yalnızca Biyoloji (Tahoe) + Düzenli LGBM", "bio", "lgbm"),
        ("Multi-Modal (Tahoe+RDKit) + Ridge", "multimodal", "ridge"),
        ("Multi-Modal (Tahoe+RDKit) + Düzenli LGBM", "multimodal", "lgbm"),
    ]

    for target_col in targets:
        df_t = matched_df.dropna(subset=[target_col]).reset_index(drop=True)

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

            # Sızıntı kontrolü
            tr_set_check = set(train_df["canon_1"]) | set(train_df["canon_2"])
            assert len(tr_set_check & d_te) == 0
            assert len(test_both) > 0 and len(test_single) > 0

            # İç validasyon ayrımı One-Hot kontrol için (sızıntısız alpha seçimi)
            _, in_tr_oh, in_val_both_oh, in_val_all_oh = _split_inner_drug_val(
                sorted(d_tr), train_df, seed=seed + fold_idx
            )

            for label, modality, algo in model_specs:
                if modality == "onehot":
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
                    m_single, m_both = run_ridge_with_nested_val(
                        modality,
                        sorted(d_tr),
                        train_df,
                        test_single,
                        test_both,
                        sig_df,
                        fp_df,
                        phys_df,
                        target_col,
                        fold_seed=seed + fold_idx * 10,
                        n_components=n_components,
                    )
                else:
                    m_single, m_both = run_lgbm_with_nested_val(
                        modality,
                        sorted(d_tr),
                        train_df,
                        test_single,
                        test_both,
                        sig_df,
                        fp_df,
                        phys_df,
                        target_col,
                        fold_seed=seed + fold_idx * 10,
                        n_components=n_components,
                    )

                for regime, m_dict, n_te in (
                    ("single_cold", m_single, len(test_single)),
                    ("both_cold", m_both, len(test_both)),
                ):
                    all_records.append(
                        {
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

    raw_df = pd.DataFrame(all_records)
    model_order = [spec[0] for spec in model_specs]

    summary_rows: List[Dict[str, object]] = []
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
            summarize_and_print_cv(agg, f"{target_col} | {reg_label} | 5-Fold Drug-Group CV")
            agg.insert(0, "regime", regime)
            agg.insert(0, "target", target_col)
            summary_rows.append(agg)

    summary_all = pd.concat(summary_rows, ignore_index=True)
    out_raw = os.path.join(data_dir, "model_v2_multimodal_folds.csv")
    out_sum = os.path.join(data_dir, "model_v2_multimodal_cv.csv")
    raw_df.to_csv(out_raw, index=False)
    summary_all.to_csv(out_sum, index=False)
    print(f"\n[Kayıt] 5-Fold Multi-Modal özet sonuçları: {os.path.abspath(out_sum)}")
    return summary_all


if __name__ == "__main__":
    run_multimodal_cv(data_dir="./data", sig_path="./data/tahoe_drug_signatures.parquet")
