"""
data_loader.py
==============
Sanal Hücre ve İlaç Kombinasyonu (Virtual Cell + Drug Synergy) projesi için
veri yükleme, veri sızıntısız (cold-split) bölme ve Tahoe-100M akış (streaming)
doğrulama modülü.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import pandas as pd
from datasets import load_dataset
from tdc.multi_pred import DrugSyn


def load_drugcomb_cold_split(
    data_dir: str = "./data",
    column_name: str = "Drug1",
    seed: int = 42,
    frac: Optional[List[float]] = None,
    verbose: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    PyTDC üzerinden DrugComb veri setini indirir ve veri sızıntısını (data leakage)
    önlemek için 'cold_split' yöntemiyle eğitim/doğrulama/test kümelerine böler.

    Parametreler
    ------------
    data_dir : str
        DrugComb ham verisinin indirileceği/okunacağı klasör yolu.
    column_name : str
        Görülmemiş (unseen) bölmenin yapılacağı sütun adı (varsayılan: "Drug1").
    seed : int
        Tekrarlanabilirlik için rastgelelik tohumu.
    frac : list of float, optional
        [train, valid, test] oranları (varsayılan: PyTDC standardı [0.7, 0.1, 0.2]).
    verbose : bool
        Bölme boyutları ve sızıntı kontrolü özetini terminale yazdırır.

    Dönüş
    -----
    dict[str, pd.DataFrame]
        'train', 'valid' ve 'test' anahtarlarını içeren sözlük.
    """
    os.makedirs(data_dir, exist_ok=True)

    if verbose:
        print(f"[DrugComb] Veri seti yükleniyor (dizin: {os.path.abspath(data_dir)})...")

    data = DrugSyn(name="DrugComb", path=data_dir)

    split_kwargs: Dict[str, Any] = {
        "method": "cold_split",
        "column_name": column_name,
        "seed": seed,
    }
    if frac is not None:
        split_kwargs["frac"] = frac

    split: Dict[str, pd.DataFrame] = data.get_split(**split_kwargs)

    if verbose:
        train_df = split["train"]
        valid_df = split["valid"]
        test_df = split["test"]
        total = len(train_df) + len(valid_df) + len(test_df)

        print("\n=== DrugComb Cold Split Özeti ===")
        print(f"Bölme sütunu : {column_name} (seed={seed})")
        print(f"Toplam örnek : {total:,}")
        print(f"  - Train    : {len(train_df):,} ({len(train_df) / total:.1%})")
        print(f"  - Valid    : {len(valid_df):,} ({len(valid_df) / total:.1%})")
        print(f"  - Test     : {len(test_df):,} ({len(test_df) / total:.1%})")
        print(f"Sütunlar     : {list(train_df.columns)}")

        # Veri sızıntısı (data leakage) kontrolü: Train ve Test arasında ortak Drug1 olmamalı
        check_col = f"{column_name}_ID" if f"{column_name}_ID" in train_df.columns else column_name
        if check_col in train_df.columns:
            train_entities = set(train_df[check_col].dropna().unique())
            valid_entities = set(valid_df[check_col].dropna().unique())
            test_entities = set(test_df[check_col].dropna().unique())
            overlap_train_test = train_entities.intersection(test_entities)
            overlap_train_valid = train_entities.intersection(valid_entities)

            print(
                f"Benzersiz {check_col} sayısı -> "
                f"Train: {len(train_entities)}, Valid: {len(valid_entities)}, Test: {len(test_entities)}"
            )
            print(
                f"Veri sızıntısı kontrolü ({check_col} kesişimi) -> "
                f"Train∩Test: {len(overlap_train_test)}, Train∩Valid: {len(overlap_train_valid)}"
            )

    return split


def verify_tahoe_pseudobulk_stream(
    dataset_name: str = "tahoebio/Tahoe-100M",
    subset_name: str = "pseudobulk_differential_expression",
    verbose: bool = True,
) -> List[str]:
    """
    HuggingFace üzerindeki tahoebio/Tahoe-100M veri setinin
    'pseudobulk_differential_expression' alt setine streaming=True ile bağlanır,
    yalnızca ilk 1 örneği okuyarak sütunları doğrular ve akışı kapatır.
    Tam veri seti kesinlikle diske indirilmez.

    Dönüş
    -----
    list[str]
        İlk örnekte doğrulanan sütun (alan) adlarının listesi.
    """
    if verbose:
        print(
            f"\n[Tahoe-100M] '{dataset_name}' ({subset_name}) alt setine "
            "streaming=True ile bağlanılıyor..."
        )

    stream_dict = load_dataset(
        dataset_name,
        name=subset_name,
        streaming=True,
    )

    available_splits = list(stream_dict.keys())
    target_split = "train" if "train" in available_splits else available_splits[0]
    stream = stream_dict[target_split]

    iterator = iter(stream)
    try:
        first_example = next(iterator)
    finally:
        # Akış nesnelerini serbest bırakarak bağlantıyı temiz şekilde kapat
        del iterator
        del stream
        del stream_dict

    columns = list(first_example.keys())

    if verbose:
        print("\n=== Tahoe-100M Streaming Doğrulama Özeti ===")
        print(f"Alt set          : {subset_name}")
        print(f"Kullanılan split : {target_split} (mevcut: {available_splits})")
        print(f"Sütun sayısı     : {len(columns)}")
        print(f"Sütunlar         : {columns}")
        print("İlk örnek önizlemesi (kısaltılmış):")
        for col, val in first_example.items():
            val_repr = repr(val)
            if len(val_repr) > 80:
                val_repr = val_repr[:77] + "..."
            print(f"  - {col} ({type(val).__name__}): {val_repr}")
        print("[Tahoe-100M] Akış doğrulandı ve kapatıldı (diske indirme yapılmadı).")

    return columns


if __name__ == "__main__":
    # 1. DrugComb veri setini cold_split ile yükle ve doğrula
    drugcomb_splits = load_drugcomb_cold_split(
        data_dir="./data",
        column_name="Drug1",
        seed=42,
        verbose=True,
    )

    # 2. Tahoe-100M pseudobulk_differential_expression alt setini streaming ile doğrula
    tahoe_columns = verify_tahoe_pseudobulk_stream(
        dataset_name="tahoebio/Tahoe-100M",
        subset_name="pseudobulk_differential_expression",
        verbose=True,
    )
