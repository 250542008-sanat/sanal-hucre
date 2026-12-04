"""
baseline_test.py
================
DrugComb 'cold_split' (görülmemiş Drug1) bölmesi üzerinde literatürdeki
"kısayol öğrenme (shortcut learning)" tuzağını ölçmek için taban çizgisi
(baseline) modellerini eğiten ve değerlendiren modül.

Karşılaştırılan Taban Çizgileri:
1. Genel Ortalama (Global Mean)
2. Hücre Hattı Ortalaması (Cell Line Mean)
3. One-Hot ID + Ridge Regression (yalnızca Drug1_ID, Drug2_ID, Cell_Line_ID)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OneHotEncoder

from data_loader import load_drugcomb_cold_split


ID_COLUMNS = ["Drug1_ID", "Drug2_ID", "Cell_Line_ID"]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Optional[float]]:
    """
    Test seti üzerinde RMSE, Pearson r ve Spearman rho metriklerini hesaplar.
    Sabit tahminlerde (standart sapma = 0) korelasyon tanımsız olduğu için None döner.
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    if np.std(y_pred) == 0 or np.std(y_true) == 0:
        pearson_r = None
        spearman_rho = None
    else:
        pearson_r = float(pearsonr(y_true, y_pred).statistic)
        spearman_rho = float(spearmanr(y_true, y_pred).statistic)

    return {
        "rmse": rmse,
        "pearson": pearson_r,
        "spearman": spearman_rho,
    }


def evaluate_global_mean_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> Dict[str, Optional[float]]:
    """
    Eğitim setindeki genel hedef ortalamasını tüm test örnekleri için tahmin eder.
    """
    global_mean = float(train_df[target_col].mean())
    y_test = test_df[target_col].to_numpy(dtype=float)
    y_pred = np.full_like(y_test, fill_value=global_mean, dtype=float)
    return compute_metrics(y_test, y_pred)


def evaluate_cell_line_mean_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> Dict[str, Optional[float]]:
    """
    Eğitim setinde her hücre hattı (Cell_Line_ID) için ortalama hedef skoru hesaplar.
    Test setinde eğitimde görülmemiş bir hücre hattı varsa genel ortalamaya düşer.
    """
    global_mean = float(train_df[target_col].mean())
    cell_means = train_df.groupby("Cell_Line_ID")[target_col].mean()

    y_test = test_df[target_col].to_numpy(dtype=float)
    y_pred = test_df["Cell_Line_ID"].map(cell_means).fillna(global_mean).to_numpy(dtype=float)
    return compute_metrics(y_test, y_pred)


def evaluate_onehot_ridge_baseline(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    alphas: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
) -> Tuple[Dict[str, Optional[float]], float]:
    """
    Yalnızca kategorik kimlik sütunlarını (Drug1_ID, Drug2_ID, Cell_Line_ID)
    One-Hot kodlayarak Ridge Regression eğitir.

    En iyi alpha hiperparametresi doğrulama (valid) setinde RMSE'ye göre seçilir,
    ardından final değerlendirme görülmemiş ilaçları içeren test setinde yapılır.
    """
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)

    X_train = encoder.fit_transform(train_df[ID_COLUMNS].astype(str))
    X_valid = encoder.transform(valid_df[ID_COLUMNS].astype(str))
    X_test = encoder.transform(test_df[ID_COLUMNS].astype(str))

    y_train = train_df[target_col].to_numpy(dtype=float)
    y_valid = valid_df[target_col].to_numpy(dtype=float)
    y_test = test_df[target_col].to_numpy(dtype=float)

    best_alpha = alphas[0]
    best_valid_rmse = float("inf")
    best_model: Optional[Ridge] = None

    for alpha in alphas:
        model = Ridge(alpha=alpha, random_state=42)
        model.fit(X_train, y_train)
        valid_pred = model.predict(X_valid)
        valid_rmse = float(np.sqrt(mean_squared_error(y_valid, valid_pred)))
        if valid_rmse < best_valid_rmse:
            best_valid_rmse = valid_rmse
            best_alpha = alpha
            best_model = model

    assert best_model is not None
    test_pred = best_model.predict(X_test)
    metrics = compute_metrics(y_test, test_pred)
    return metrics, best_alpha


def format_metric(value: Optional[float]) -> str:
    """Metrik değerini tablo için okunabilir biçime dönüştürür."""
    if value is None or np.isnan(value):
        return "N/A (sabit)"
    return f"{value:.4f}"


def print_results_table(target_col: str, rows: List[Tuple[str, Dict[str, Optional[float]]]]) -> None:
    """Sonuçları terminalde hizalı ve okunaklı bir tablo halinde yazdırır."""
    col_widths = (42, 12, 14, 14)
    header = (
        f"| {'Model / Taban Çizgisi':<{col_widths[0]}} "
        f"| {'RMSE':>{col_widths[1]}} "
        f"| {'Pearson r':>{col_widths[2]}} "
        f"| {'Spearman ρ':>{col_widths[3]}} |"
    )
    separator = (
        f"+-{'-' * col_widths[0]}-"
        f"+-{'-' * col_widths[1]}-"
        f"+-{'-' * col_widths[2]}-"
        f"+-{'-' * col_widths[3]}-+"
    )

    print(f"\n=== Test Seti Sonuçları (Hedef: {target_col} | Cold Split: Drug1) ===")
    print(separator)
    print(header)
    print(separator)
    for model_name, metrics in rows:
        print(
            f"| {model_name:<{col_widths[0]}} "
            f"| {format_metric(metrics['rmse']):>{col_widths[1]}} "
            f"| {format_metric(metrics['pearson']):>{col_widths[2]}} "
            f"| {format_metric(metrics['spearman']):>{col_widths[3]}} |"
        )
    print(separator)


def run_baselines(
    data_dir: str = "./data",
    targets: Tuple[str, ...] = ("CSS", "Synergy_ZIP"),
    seed: int = 42,
) -> None:
    """
    DrugComb cold_split verisini yükler ve belirtilen hedef sütunları için
    tüm taban çizgisi modellerini çalıştırıp sonuç tablosunu yazdırır.
    """
    split = load_drugcomb_cold_split(
        data_dir=data_dir,
        column_name="Drug1",
        seed=seed,
        verbose=True,
    )

    # Kısayol öğrenme analizi için ek bilgi: Test'teki Drug1'lerin kaçı Train'de Drug2 olarak geçiyor?
    train_drug2 = set(split["train"]["Drug2_ID"].dropna().unique())
    test_drug1 = set(split["test"]["Drug1_ID"].dropna().unique())
    cross_overlap = test_drug1.intersection(train_drug2)
    print(
        f"\n[Kısayol Analizi] Test'teki {len(test_drug1)} benzersiz Drug1_ID'den "
        f"{len(cross_overlap)} tanesi eğitim setinde Drug2_ID olarak yer alıyor."
    )

    for target_col in targets:
        train_df = split["train"].dropna(subset=[target_col])
        valid_df = split["valid"].dropna(subset=[target_col])
        test_df = split["test"].dropna(subset=[target_col])

        global_metrics = evaluate_global_mean_baseline(train_df, test_df, target_col)
        cell_metrics = evaluate_cell_line_mean_baseline(train_df, test_df, target_col)
        ridge_metrics, best_alpha = evaluate_onehot_ridge_baseline(
            train_df, valid_df, test_df, target_col
        )

        rows = [
            ("Genel Ortalama (Global Mean)", global_metrics),
            ("Hücre Hattı Ortalaması (Cell Line Mean)", cell_metrics),
            (f"One-Hot ID + Ridge (alpha={best_alpha})", ridge_metrics),
        ]
        print_results_table(target_col, rows)


if __name__ == "__main__":
    run_baselines(data_dir="./data", targets=("CSS", "Synergy_ZIP"), seed=42)
