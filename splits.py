"""
splits.py
=========
DrugComb veri seti için çift yönlü veri sızıntısız (Strict Cold-Drug Split)
bölme ve bu katı bölme üzerinde taban çizgisi (baseline) değerlendirme modülü.

Amaç:
- Test setine ayrılan ilaçların eğitim setinde NE Drug1_ID NE DE Drug2_ID
  sütununda yer almasını sağlamak,
- Tuz/marka/kod ikizlerini (örn. ETOPOSIDE & NSC141540, DOXORUBICIN & ADM HYDROCHLORIDE)
  tuzsuz SMILES + kanonik ad ile aynı grupta tutarak kimyasal sızıntıyı önlemek,
- Bu gerçekçi bölme üzerinde One-Hot ID + Ridge ve Ortalama taban çizgilerinin
  gerçek genelleme performansını ölçmek.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from tdc.multi_pred import DrugSyn

from baseline_test import (
    evaluate_cell_line_mean_baseline,
    evaluate_global_mean_baseline,
    evaluate_onehot_ridge_baseline,
    print_results_table,
)


SALT_WORDS: Set[str] = {
    "hydrochloride",
    "hcl",
    "dihydrochloride",
    "monohydrochloride",
    "sulfate",
    "hemisulfate",
    "bisulfate",
    "citrate",
    "ditartrate",
    "tartrate",
    "acetate",
    "phosphate",
    "mesylate",
    "dimesylate",
    "tosylate",
    "ditosylate",
    "maleate",
    "fumarate",
    "hemifumarate",
    "succinate",
    "hydrate",
    "monohydrate",
    "trihydrate",
    "hemihydrate",
    "hexahydrate",
    "pentahydrate",
    "octahydrate",
    "tetrahydrate",
    "sodium",
    "potassium",
    "calcium",
    "disodium",
    "base",
    "s-malate",
    "malate",
    "hydrobromide",
    "chloride",
    "diacetate",
    "propionate",
    "dipropionate",
    "olamine",
    "erbumine",
    "isethionate",
    "salt",
    "dmso_tf",
    "solvate",
    "tn",
    "sanofi",
    "synthelab",
    "pharmacia",
}

SYNONYM_MAP: Dict[str, str] = {
    "5-fu": "5-fluorouracil",
    "azacytidine": "5-azacytidine",
    "adm": "doxorubicin",
    "antibiotic ay 22989": "rapamycin",
    "chembl277800": "clofarabine",
    "eloxatin": "oxaliplatin",
    "navelbine": "vinorelbine",
    "nsc-127716": "decitabine",
    "nsc141540": "etoposide",
    "nsc256439": "idarubicin",
    "nsc733504": "everolimus",
    "tretinoin": "retinoic acid",
    "cisplatino": "cisplatin",
    "mitomycine": "mitomycin",
    "zolinza": "vorinostat",
    "zolinsa": "vorinostat",
    "abt-263 navitoclax": "navitoclax",
    "carfilzomib pr-171": "carfilzomib",
}


def canonicalize_drug_name(name: str) -> str:
    """
    İlaç adını küçük harfe indirger, stereokimya önekini ((r)-, (s)-) korur,
    tuz/çözücü/marka eklerini temizler ve bilinen NCI-60 eşanlamlılarını
    tek bir kanonik ada eşler.
    """
    if not isinstance(name, str):
        return ""

    s = name.lower().strip()

    # Başlangıçtaki (r)- / (s)- stereokimya önekini ayır ve koru
    stereo_prefix = ""
    stereo_match = re.match(r"^(\([rs]\)-)\s*", s)
    if stereo_match:
        stereo_prefix = stereo_match.group(1)
        s = s[stereo_match.end() :]

    # Parantezleri boşluğa çevirip tuz/marka/çözücü kelimelerini ayıkla
    s = re.sub(r"[()]", " ", s)
    s = re.sub(r"[^a-z0-9\-_]+", " ", s)
    tokens = [t for t in s.split() if t and t not in SALT_WORDS]
    base = " ".join(tokens).strip()
    base = SYNONYM_MAP.get(base, base)

    return f"{stereo_prefix}{base}" if stereo_prefix else base


def _desalted_smiles(smiles: Optional[str]) -> str:
    """Nokta ile ayrılmış tuz bileşenlerinden en uzun ana iskelet SMILES'ını döndürür."""
    if not isinstance(smiles, str) or not smiles.strip():
        return ""
    parts = [p.strip() for p in smiles.split(".") if p.strip()]
    return max(parts, key=len) if parts else ""


def _build_drug_groups(df: pd.DataFrame) -> Dict[str, str]:
    """
    DrugComb'daki her ham Drug_ID için hem kanonik ad hem de tuzsuz SMILES
    üzerinden bağlı bileşen (Union-Find) kurarak kimyasal ikizleri aynı gruba atar.
    """
    pairs_1 = df[["Drug1_ID", "Drug1"]].rename(columns={"Drug1_ID": "id", "Drug1": "smiles"})
    pairs_2 = df[["Drug2_ID", "Drug2"]].rename(columns={"Drug2_ID": "id", "Drug2": "smiles"})
    drug_table = pd.concat([pairs_1, pairs_2], ignore_index=True).dropna(subset=["id"])
    drug_table = drug_table.drop_duplicates(subset=["id"]).reset_index(drop=True)

    parent: Dict[str, str] = {d_id: d_id for d_id in drug_table["id"]}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Deterministik sıra için alfabetik küçük olan kök olur
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    canon_buckets: Dict[str, List[str]] = {}
    smiles_buckets: Dict[str, List[str]] = {}

    for row in drug_table.itertuples(index=False):
        d_id = str(row.id)
        c_name = canonicalize_drug_name(d_id)
        if c_name:
            canon_buckets.setdefault(c_name, []).append(d_id)
        core_sm = _desalted_smiles(row.smiles)
        if core_sm:
            smiles_buckets.setdefault(core_sm, []).append(d_id)

    for bucket in list(canon_buckets.values()) + list(smiles_buckets.values()):
        if len(bucket) > 1:
            first = bucket[0]
            for other in bucket[1:]:
                union(first, other)

    # Her grup kökünü kanonik ada bağla
    root_to_label: Dict[str, str] = {}
    for d_id in sorted(parent.keys()):
        r = find(d_id)
        if r not in root_to_label:
            root_to_label[r] = canonicalize_drug_name(r) or r

    return {d_id: root_to_label[find(d_id)] for d_id in parent.keys()}


def strict_cold_drug_split(
    data_dir: str = "./data",
    frac: Tuple[float, float, float] = (0.70, 0.10, 0.20),
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    DrugComb için çift yönlü veri sızıntısız (Strict Cold-Drug Split) bölme üretir.

    Kanonik ilaç grupları üç ayrık kümeye ayrılır: D_train, D_valid, D_test.
    - 'train'          : Drug1 ∈ D_train VE Drug2 ∈ D_train
    - 'valid'          : Her iki ilaç ∈ (D_train ∪ D_valid) VE en az biri ∈ D_valid
    - 'valid_both_cold': Drug1 ∈ D_valid VE Drug2 ∈ D_valid
    - 'test'           : Her iki ilaç ∈ (D_train ∪ D_test) VE en az biri ∈ D_test
    - 'test_single_cold': Tam olarak 1 ilaç ∈ D_test, diğeri ∈ D_train
    - 'test_both_cold' : Drug1 ∈ D_test VE Drug2 ∈ D_test (tam katı çift)
    """
    if not np.isclose(sum(frac), 1.0):
        raise ValueError(f"frac toplamı 1.0 olmalıdır, gelen: {frac}")

    data = DrugSyn(name="DrugComb", path=data_dir)
    df = data.get_data().copy()

    id_to_group = _build_drug_groups(df)
    unique_groups = sorted(set(id_to_group.values()))

    rng = np.random.RandomState(seed)
    shuffled_groups = list(unique_groups)
    rng.shuffle(shuffled_groups)

    n_total = len(shuffled_groups)
    n_train = int(round(n_total * frac[0]))
    n_valid = max(2, int(round(n_total * frac[1])))
    if n_train + n_valid >= n_total:
        n_train = n_total - n_valid - 2

    d_train_groups = set(shuffled_groups[:n_train])
    d_valid_groups = set(shuffled_groups[n_train : n_train + n_valid])
    d_test_groups = set(shuffled_groups[n_train + n_valid :])

    id_train = {d_id for d_id, g in id_to_group.items() if g in d_train_groups}
    id_valid = {d_id for d_id, g in id_to_group.items() if g in d_valid_groups}
    id_test = {d_id for d_id, g in id_to_group.items() if g in d_test_groups}

    # İlaç kümelerinin kesinlikle ayrık olduğunu doğrula
    assert len(id_train & id_valid) == 0, "id_train ve id_valid kesişiyor!"
    assert len(id_train & id_test) == 0, "id_train ve id_test kesişiyor!"
    assert len(id_valid & id_test) == 0, "id_valid ve id_test kesişiyor!"

    d1_train = df["Drug1_ID"].isin(id_train)
    d2_train = df["Drug2_ID"].isin(id_train)
    d1_valid = df["Drug1_ID"].isin(id_valid)
    d2_valid = df["Drug2_ID"].isin(id_valid)
    d1_test = df["Drug1_ID"].isin(id_test)
    d2_test = df["Drug2_ID"].isin(id_test)

    train_df = df[d1_train & d2_train].reset_index(drop=True)
    valid_df = df[(d1_train | d1_valid) & (d2_train | d2_valid) & (d1_valid | d2_valid)].reset_index(drop=True)
    valid_both_cold_df = df[d1_valid & d2_valid].reset_index(drop=True)

    test_df = df[(d1_train | d1_test) & (d2_train | d2_test) & (d1_test | d2_test)].reset_index(drop=True)
    test_single_cold_df = df[(d1_test & d2_train) | (d1_train & d2_test)].reset_index(drop=True)
    test_both_cold_df = df[d1_test & d2_test].reset_index(drop=True)

    # Zorunlu veri sızıntısı kontrolleri
    train_all_drugs = set(train_df["Drug1_ID"].dropna()) | set(train_df["Drug2_ID"].dropna())
    assert len(train_all_drugs & id_test) == 0, "Sızıntı: Test ilacı train içinde bulundu!"
    assert len(train_all_drugs & id_valid) == 0, "Sızıntı: Valid ilacı train içinde bulundu!"

    test_both_drugs = set(test_both_cold_df["Drug1_ID"].dropna()) | set(test_both_cold_df["Drug2_ID"].dropna())
    assert len(train_all_drugs & test_both_drugs) == 0, "Sızıntı: test_both_cold ilacı train içinde bulundu!"
    assert len(valid_both_cold_df) > 0, "valid_both_cold boş kaldı!"
    assert len(test_both_cold_df) > 0, "test_both_cold boş kaldı!"

    if verbose:
        raw_total = len(df)
        used_rows = len(train_df) + len(valid_df) + len(test_df)
        dropped_cross = raw_total - used_rows
        print("\n=== Katı Çift Yönlü Bölme (Strict Cold-Drug Split) Özeti ===")
        print(f"Ham Drug_ID sayısı        : {len(id_to_group)} -> Kanonik grup sayısı: {n_total}")
        print(
            f"İlaç grupları             : Train={len(d_train_groups)} ({len(id_train)} ID), "
            f"Valid={len(d_valid_groups)} ({len(id_valid)} ID), "
            f"Test={len(d_test_groups)} ({len(id_test)} ID)"
        )
        print(f"Toplam DrugComb satırı    : {raw_total:,}")
        print(f"  - train                 : {len(train_df):,} ({len(train_df) / raw_total:.1%}) [Drug1∈Train & Drug2∈Train]")
        print(f"  - valid                 : {len(valid_df):,} ({len(valid_df) / raw_total:.1%}) [valid_both_cold={len(valid_both_cold_df):,}]")
        print(f"  - test (birleşik)       : {len(test_df):,} ({len(test_df) / raw_total:.1%})")
        print(f"      * test_single_cold  : {len(test_single_cold_df):,} (1 yeni + 1 bilinen ilaç)")
        print(f"      * test_both_cold    : {len(test_both_cold_df):,} (2 yeni ilaç — tam katı)")
        print(f"  - dışlanan (Valid×Test) : {dropped_cross:,} (çapraz sızıntıyı önlemek için hariç)")
        print(
            "Veri sızıntısı doğrulaması (Train(Drug1∪Drug2) ∩ Test_ID / Valid_ID): "
            f"Train∩Test={len(train_all_drugs & id_test)}, "
            f"Train∩Valid={len(train_all_drugs & id_valid)}, "
            f"Train∩TestBoth={len(train_all_drugs & test_both_drugs)}"
        )

    return {
        "train": train_df,
        "valid": valid_df,
        "valid_both_cold": valid_both_cold_df,
        "test": test_df,
        "test_single_cold": test_single_cold_df,
        "test_both_cold": test_both_cold_df,
    }


def evaluate_strict_baselines(
    data_dir: str = "./data",
    targets: Tuple[str, ...] = ("CSS", "Synergy_ZIP"),
    seed: int = 42,
    save_csv: bool = True,
) -> pd.DataFrame:
    """
    Katı bölme üzerinde hem CSS hem Synergy_ZIP için üç değerlendirme rejiminde
    (test_both_cold, test_single_cold, birleşik test) taban çizgilerini çalıştırır.
    """
    splits = strict_cold_drug_split(data_dir=data_dir, seed=seed, verbose=True)

    regimes: List[Tuple[str, str, str]] = [
        ("test_both_cold", "valid_both_cold", "Tam Katı Çift (İki İlaç da Görülmemiş)"),
        ("test_single_cold", "valid", "Tek İlaç Görülmemiş (1 Yeni + 1 Bilinen)"),
        ("test", "valid", "Birleşik Cold-Drug (En Az 1 Yeni İlaç)"),
    ]

    records: List[Dict[str, object]] = []

    for target_col in targets:
        train_df = splits["train"].dropna(subset=[target_col])

        for test_key, valid_key, regime_label in regimes:
            valid_df = splits[valid_key].dropna(subset=[target_col])
            test_df = splits[test_key].dropna(subset=[target_col])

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
            print(f"\n--- Rejim: {regime_label} (n_test={len(test_df):,}) ---")
            print_results_table(target_col, rows)

            for model_name, m in rows:
                records.append(
                    {
                        "target": target_col,
                        "regime": test_key,
                        "regime_label": regime_label,
                        "n_train": len(train_df),
                        "n_valid": len(valid_df),
                        "n_test": len(test_df),
                        "model": model_name,
                        "rmse": m["rmse"],
                        "pearson_r": m["pearson"],
                        "spearman_rho": m["spearman"],
                    }
                )

    results_df = pd.DataFrame(records)
    if save_csv:
        os.makedirs(data_dir, exist_ok=True)
        out_path = os.path.join(data_dir, "strict_baseline_results.csv")
        results_df.to_csv(out_path, index=False)
        print(f"\n[Kayıt] Katı bölme taban skorları kaydedildi: {os.path.abspath(out_path)}")

    return results_df


if __name__ == "__main__":
    evaluate_strict_baselines(data_dir="./data", targets=("CSS", "Synergy_ZIP"), seed=42)
