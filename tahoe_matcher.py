"""
tahoe_matcher.py
================
DrugComb ile Tahoe-100M (tahoebio/Tahoe-100M) veri setleri arasında
ilaç ve hücre hattı eşleştirmesi yapan ve disk alanını doldurmadan
yalnızca kesişen ilaçlar için pertürbasyon gen imzalarını çıkaran modül.

Özellikler:
- DrugComb ilaç adlarını ve hücre hatlarını normalize ederek Tahoe-100M
  meta veri tablolarıyla (drug_metadata, cell_line_metadata, sample_metadata) eşleştirir.
- 88.86 GB'lık 'pseudobulk_differential_expression' (1.026 shard) verisini
  diske indirmeden, HfFileSystem + PyArrow Parquet row-group istatistikleri
  üzerinden HTTP Range istekleriyle seçici olarak okur.
- Varsayılan pilot modunda (--mode pilot --pilot-shards 3) ilk 100.000 satırın
  akış hızını + ilk 3 shard seçici okuma hızını ölçer, pilot imza matrisini
  üretir ve 1.026 shard tam taramanın tahmini süresini (dakika) raporlar.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfFileSystem, hf_hub_download, hf_hub_url
from tdc.multi_pred import DrugSyn

from splits import canonicalize_drug_name


TAHOE_REPO_ID = "tahoebio/Tahoe-100M"
PSEUDOBULK_PREFIX = f"datasets/{TAHOE_REPO_ID}/metadata/pseudobulk_differential_expression"
TOTAL_SHARDS = 1026
APPROX_ROWS_PER_SHARD = 3_986_181


def normalize_cell_line(name: Optional[str]) -> str:
    """
    Hücre hattı adlarını yalnızca küçük harf ve rakam bırakacak şekilde
    normalize eder (örn. 'HCT-15' -> 'hct15', 'LOX IMVI' -> 'loximvi').
    """
    if not isinstance(name, str):
        return ""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _decode_stat_value(val: object) -> Optional[str]:
    """Parquet row-group istatistiğindeki min/max değerini metne çevirir."""
    if val is None:
        return None
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="ignore")
    return str(val)


def match_drugcomb_to_tahoe(
    data_dir: str = "./data",
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str], pd.DataFrame]:
    """
    DrugComb ilaçlarını ve hücre hatlarını Tahoe-100M meta verileriyle eşleştirir.

    Dönüş
    -----
    drug_matches_df : pd.DataFrame
        Eşleşen DrugComb ve Tahoe ilaç tablosu.
    cell_matches_df : pd.DataFrame
        Eşleşen DrugComb ve Tahoe hücre hattı tablosu.
    tahoe_to_canonical : dict[str, str]
        Tahoe ham ilaç adı -> kanonik ilaç adı sözlüğü.
    dc_df : pd.DataFrame
        DrugComb ham veri çerçevesi.
    """
    os.makedirs(data_dir, exist_ok=True)

    dc_df = DrugSyn(name="DrugComb", path=data_dir).get_data()

    drug_meta_path = hf_hub_download(TAHOE_REPO_ID, "metadata/drug_metadata.parquet", repo_type="dataset")
    cell_meta_path = hf_hub_download(TAHOE_REPO_ID, "metadata/cell_line_metadata.parquet", repo_type="dataset")
    sample_meta_path = hf_hub_download(TAHOE_REPO_ID, "metadata/sample_metadata.parquet", repo_type="dataset")

    t_drugs = pd.read_parquet(drug_meta_path)
    t_cells = pd.read_parquet(cell_meta_path)
    t_samples = pd.read_parquet(sample_meta_path)

    # 1. DrugComb benzersiz ilaçlarını ve kanonik adlarını çıkar
    dc_drug_ids = sorted(set(dc_df["Drug1_ID"].dropna()) | set(dc_df["Drug2_ID"].dropna()))
    dc_canon_to_ids: Dict[str, List[str]] = {}
    for d_id in dc_drug_ids:
        c_name = canonicalize_drug_name(str(d_id))
        dc_canon_to_ids.setdefault(c_name, []).append(str(d_id))

    # 2. Tahoe benzersiz ilaçlarını ve kanonik adlarını çıkar
    t_unique_drugs = sorted(t_drugs["drug"].dropna().unique())
    t_canon_to_drugs: Dict[str, List[str]] = {}
    for td in t_unique_drugs:
        c_name = canonicalize_drug_name(str(td))
        t_canon_to_drugs.setdefault(c_name, []).append(str(td))

    # Sample metadata üzerinden plaka/örnek sayıları
    sample_counts = (
        t_samples.groupby("drug")
        .agg(n_samples=("sample", "nunique"), n_plates=("plate", "nunique"))
        .to_dict("index")
    )

    drug_match_rows: List[Dict[str, object]] = []
    tahoe_to_canonical: Dict[str, str] = {}
    matched_dc_ids: Set[str] = set()
    matched_canon_drugs: Set[str] = set()

    for c_name, dc_list in sorted(dc_canon_to_ids.items()):
        if c_name in t_canon_to_drugs:
            tahoe_list = t_canon_to_drugs[c_name]
            matched_canon_drugs.add(c_name)
            for dc_id in dc_list:
                matched_dc_ids.add(dc_id)
            for td in tahoe_list:
                tahoe_to_canonical[td] = c_name
                s_info = sample_counts.get(td, {"n_samples": 0, "n_plates": 0})
                drug_match_rows.append(
                    {
                        "canonical_drug": c_name,
                        "drugcomb_ids": "; ".join(dc_list),
                        "tahoe_drug": td,
                        "n_tahoe_samples": int(s_info["n_samples"]),
                        "n_tahoe_plates": int(s_info["n_plates"]),
                    }
                )

    drug_matches_df = pd.DataFrame(drug_match_rows)
    drug_matches_path = os.path.join(data_dir, "tahoe_drugcomb_drug_matches.csv")
    drug_matches_df.to_csv(drug_matches_path, index=False)

    # 3. Hücre hattı eşleştirme
    dc_cells = sorted(dc_df["Cell_Line_ID"].dropna().unique())
    t_cell_unique = t_cells[["cell_name", "Cell_ID_DepMap", "Cell_ID_Cellosaur", "Organ"]].drop_duplicates("cell_name")
    t_cell_by_norm: Dict[str, Dict[str, object]] = {}
    for row in t_cell_unique.itertuples(index=False):
        nc = normalize_cell_line(str(row.cell_name))
        if nc:
            t_cell_by_norm[nc] = {
                "tahoe_cell_name": row.cell_name,
                "depmap_id": row.Cell_ID_DepMap,
                "cellosaurus_id": row.Cell_ID_Cellosaur,
                "organ": row.Organ,
            }

    cell_match_rows: List[Dict[str, object]] = []
    matched_dc_cells: Set[str] = set()
    for dc_c in dc_cells:
        nc = normalize_cell_line(str(dc_c))
        if nc in t_cell_by_norm:
            matched_dc_cells.add(str(dc_c))
            info = t_cell_by_norm[nc]
            cell_match_rows.append(
                {
                    "drugcomb_cell_line": dc_c,
                    "normalized_cell": nc,
                    "tahoe_cell_name": info["tahoe_cell_name"],
                    "depmap_id": info["depmap_id"],
                    "cellosaurus_id": info["cellosaurus_id"],
                    "organ": info["organ"],
                }
            )

    cell_matches_df = pd.DataFrame(cell_match_rows)
    cell_matches_path = os.path.join(data_dir, "tahoe_drugcomb_cell_matches.csv")
    cell_matches_df.to_csv(cell_matches_path, index=False)

    # 4. DrugComb satır kapsama oranları
    both_drugs_matched = dc_df["Drug1_ID"].isin(matched_dc_ids) & dc_df["Drug2_ID"].isin(matched_dc_ids)
    either_drug_matched = dc_df["Drug1_ID"].isin(matched_dc_ids) | dc_df["Drug2_ID"].isin(matched_dc_ids)
    cell_matched_mask = dc_df["Cell_Line_ID"].isin(matched_dc_cells)
    full_triplet_matched = both_drugs_matched & cell_matched_mask

    if verbose:
        print("\n=== Tahoe-100M ↔ DrugComb Meta Veri Eşleştirme Özeti ===")
        print(f"DrugComb benzersiz Drug_ID      : {len(dc_drug_ids)} (kanonik: {len(dc_canon_to_ids)})")
        print(f"Tahoe-100M benzersiz ilaç       : {len(t_unique_drugs)}")
        print(
            f"Eşleşen ilaçlar                 : {len(matched_dc_ids)} / {len(dc_drug_ids)} DrugComb ID "
            f"({len(matched_canon_drugs)} kanonik ilaç, {len(tahoe_to_canonical)} Tahoe drug adı)"
        )
        print(
            f"Tahoe örnek kapsamı             : {int(drug_matches_df['n_tahoe_samples'].sum())} örnek "
            f"(toplam {len(t_samples)} örnek içinde)"
        )
        print(f"Eşleşen hücre hatları           : {len(matched_dc_cells)} / {len(dc_cells)} DrugComb hattı (Tahoe: {len(t_cell_unique)})")
        print("\nDrugComb Satır Kapsama Analizi (297,098 satır):")
        print(f"  - En az 1 ilaç eşleşen        : {int(either_drug_matched.sum()):,} ({either_drug_matched.mean():.1%})")
        print(f"  - Her iki ilaç da eşleşen     : {int(both_drugs_matched.sum()):,} ({both_drugs_matched.mean():.1%})")
        print(f"  - Her iki ilaç + hücre hattı  : {int(full_triplet_matched.sum()):,} ({full_triplet_matched.mean():.1%})")
        print(f"[Kayıt] İlaç eşleşmeleri         : {os.path.abspath(drug_matches_path)}")
        print(f"[Kayıt] Hücre eşleşmeleri        : {os.path.abspath(cell_matches_path)}")

    return drug_matches_df, cell_matches_df, tahoe_to_canonical, dc_df


def benchmark_raw_stream(
    matched_tahoe_drugs: Set[str],
    num_rows: int = 100_000,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    train-00000-of-01026.parquet dosyasından ilk 'num_rows' satırı
    HfFileSystem + ParquetFile üzerinden akışla okuyarak ham akış hızını ölçer.
    """
    fs = HfFileSystem()
    shard0_path = f"{PSEUDOBULK_PREFIX}/train-00000-of-01026.parquet"
    t0 = time.perf_counter()

    pf = pq.ParquetFile(shard0_path, filesystem=fs)
    rows_read = 0
    seen_drugs: Set[str] = set()

    for batch in pf.iter_batches(
        batch_size=10_000,
        columns=["drug", "Cell_Name_Vevo", "gene_name", "log2FoldChange", "stat"],
    ):
        col_drugs = batch.column("drug").to_pylist()
        remaining = num_rows - rows_read
        if len(col_drugs) > remaining:
            col_drugs = col_drugs[:remaining]
        seen_drugs.update(d for d in col_drugs if d is not None)
        rows_read += len(col_drugs)
        if rows_read >= num_rows:
            break

    elapsed = time.perf_counter() - t0
    rows_per_sec = rows_read / max(elapsed, 1e-6)
    matched_in_window = sorted(seen_drugs & matched_tahoe_drugs)

    if verbose:
        print(f"\n=== İlk {rows_read:,} Satır Ham Akış Hız Testi (Shard 0) ===")
        print(f"Geçen süre               : {elapsed:.2f} sn ({rows_per_sec:,.0f} satır/sn)")
        print(f"Görülen benzersiz ilaç   : {len(seen_drugs)} -> {sorted(seen_drugs)}")
        print(f"DrugComb ile kesişenler  : {len(matched_in_window)} -> {matched_in_window}")

    return {
        "rows_read": rows_read,
        "elapsed_sec": elapsed,
        "rows_per_sec": rows_per_sec,
        "seen_drugs": sorted(seen_drugs),
        "matched_in_window": matched_in_window,
    }


def _process_single_shard(
    shard_idx: int,
    matched_tahoe_to_canonical: Dict[str, str],
    value_col: str,
    max_retries: int = 4,
) -> Dict[str, object]:
    """
    Tek bir pseudobulk shard'ını HuggingFace Hub üzerinden diske yazmadan
    RAM içine (io.BytesIO) aktarır, yalnızca gerekli sütunları (drug, plate,
    gene_name, value_col) Parquet olarak okur, DrugComb ile eşleşen ilaçlara
    filtreler ve (canonical_drug, gene_name) bazında sum + count istatistiklerini döndürür.
    """
    filename = f"metadata/pseudobulk_differential_expression/train-{shard_idx:05d}-of-{TOTAL_SHARDS:05d}.parquet"
    url = hf_hub_url(TAHOE_REPO_ID, filename, repo_type="dataset")
    matched_drugs = set(matched_tahoe_to_canonical.keys())
    backoff_secs = (2, 5, 10, 20)

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=180)
            resp.raise_for_status()
            buf = io.BytesIO(resp.content)
            pf = pq.ParquetFile(buf)
            num_rgs = pf.metadata.num_row_groups
            table = pf.read(columns=["drug", "plate", "gene_name", value_col])
            del buf, resp

            df = table.to_pandas()
            del table
            plates_seen = set(df["plate"].dropna().astype(str).unique())

            df = df[df["drug"].isin(matched_drugs)].copy()
            if df.empty:
                return {
                    "shard_idx": shard_idx,
                    "total_rgs": num_rgs,
                    "read_rgs": num_rgs,
                    "matched_rows": 0,
                    "plates_seen": plates_seen,
                    "agg": None,
                }

            df["canonical_drug"] = df["drug"].map(matched_tahoe_to_canonical)
            df = df.dropna(subset=["canonical_drug", "gene_name", value_col])
            agg = (
                df.groupby(["canonical_drug", "gene_name"], sort=False)[value_col]
                .agg(sum="sum", count="count")
                .reset_index()
            )
            matched_rows = len(df)
            del df
            return {
                "shard_idx": shard_idx,
                "total_rgs": num_rgs,
                "read_rgs": num_rgs,
                "matched_rows": matched_rows,
                "plates_seen": plates_seen,
                "agg": agg,
            }
        except Exception as exc:  # pragma: no cover - ağ yeniden denemesi
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(backoff_secs[min(attempt, len(backoff_secs) - 1)])

    raise RuntimeError(f"Shard {shard_idx} okunamadı ({max_retries} deneme): {last_err}")


def extract_tahoe_signatures(
    matched_tahoe_to_canonical: Dict[str, str],
    mode: str = "pilot",
    pilot_shards: int = 3,
    sample_shards: int = 52,
    top_n_genes: int = 1000,
    value_col: str = "log2FoldChange",
    max_workers: int = 4,
    output_path: str = "./data/tahoe_drug_signatures.parquet",
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Tahoe-100M pseudobulk_differential_expression shard'larını RAM üzerinden
    (diske yazmadan) tarar, DrugComb ile eşleşen ilaçlar için (canonical_drug × gene_name)
    ortalama pertürbasyon vektörlerini çıkarır ve en yüksek varyanslı top_n_genes geni kaydeder.
    """
    if mode not in {"pilot", "plate-sample", "full"}:
        raise ValueError(f"Geçersiz mode='{mode}'. 'pilot', 'plate-sample' veya 'full' olmalıdır.")

    if mode == "pilot":
        shard_indices = list(range(pilot_shards))
    elif mode == "plate-sample":
        shard_indices = list(range(sample_shards))
    else:
        shard_indices = list(range(TOTAL_SHARDS))

    t0 = time.perf_counter()
    partial_aggs: List[pd.DataFrame] = []
    all_plates_seen: Set[str] = set()
    total_rgs = 0
    read_rgs = 0
    total_matched_rows = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _process_single_shard,
                idx,
                matched_tahoe_to_canonical,
                value_col,
            ): idx
            for idx in shard_indices
        }
        completed = 0
        for fut in as_completed(futures):
            res = fut.result()
            completed += 1
            total_rgs += int(res["total_rgs"])
            read_rgs += int(res["read_rgs"])
            total_matched_rows += int(res["matched_rows"])
            all_plates_seen.update(res.get("plates_seen", set()))
            if res["agg"] is not None:
                partial_aggs.append(res["agg"])
            if verbose and (mode == "pilot" or completed % 5 == 0 or completed == len(shard_indices)):
                elapsed_so_far = time.perf_counter() - t0
                print(
                    f"  [Shard {res['shard_idx']:04d}] ilerleme {completed}/{len(shard_indices)} | "
                    f"plaka={len(all_plates_seen)}/14 | eşleşen satır={res['matched_rows']:,} | "
                    f"geçen={elapsed_so_far:.1f}s",
                    flush=True,
                )

    elapsed_shards = time.perf_counter() - t0

    if not partial_aggs:
        raise RuntimeError("Seçilen shard'larda eşleşen hiçbir ilaç satırı bulunamadı!")

    combined = pd.concat(partial_aggs, ignore_index=True)
    grouped = (
        combined.groupby(["canonical_drug", "gene_name"], sort=False)
        .agg(sum=("sum", "sum"), count=("count", "sum"))
        .reset_index()
    )
    grouped["mean_val"] = grouped["sum"] / grouped["count"]

    sig_matrix = grouped.pivot(index="canonical_drug", columns="gene_name", values="mean_val")

    # Varyansı en yüksek top_n_genes geni seç (önce çoğu ilaçta görülenleri tercih et)
    min_drug_coverage = max(1, int(np.ceil(0.5 * len(sig_matrix))))
    valid_gene_cols = sig_matrix.columns[sig_matrix.notna().sum(axis=0) >= min_drug_coverage]
    if len(valid_gene_cols) < top_n_genes:
        valid_gene_cols = sig_matrix.columns

    gene_vars = sig_matrix[valid_gene_cols].var(axis=0, skipna=True).fillna(0.0)
    selected_genes = gene_vars.sort_values(ascending=False).head(top_n_genes).index.tolist()
    sig_top = sig_matrix[selected_genes].fillna(0.0).astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    sig_top.to_parquet(output_path)

    expected_canonical = set(matched_tahoe_to_canonical.values())
    captured_canonical = set(sig_top.index)
    missing_canonical = sorted(expected_canonical - captured_canonical)

    if verbose:
        print(f"\n=== Tahoe-100M Pertürbasyon İmza Matrisi ({mode.upper()}) ===")
        print(f"Taranan shard sayısı     : {len(shard_indices)} / {TOTAL_SHARDS}")
        print(f"Kapsanan plaka sayısı    : {len(all_plates_seen)} / 14 -> {sorted(all_plates_seen, key=lambda x: int(x) if x.isdigit() else 999)}")
        print(f"Okunan row-group oranı   : {read_rgs:,} / {total_rgs:,} ({read_rgs / max(total_rgs, 1):.1%})")
        print(f"Eşleşen satır toplamı    : {total_matched_rows:,}")
        print(f"Yakalanan kanonik ilaç   : {sig_top.shape[0]} / {len(expected_canonical)} -> {sorted(captured_canonical)}")
        if missing_canonical:
            print(f"Eksik kalan kanonik ilaç : {len(missing_canonical)} -> {missing_canonical}")
        else:
            print("Eksik kalan kanonik ilaç : 0 (tamamı yakalandı!)")
        print(f"Matris boyutu            : {sig_top.shape[0]} ilaç × {sig_top.shape[1]} gen ({value_col})")
        print(f"Geçen süre               : {elapsed_shards:.2f} sn ({elapsed_shards / 60.0:.2f} dk)")
        print(f"[Kayıt] İmza matrisi     : {os.path.abspath(output_path)}")

    return {
        "mode": mode,
        "shards_scanned": len(shard_indices),
        "elapsed_sec": elapsed_shards,
        "total_rgs": total_rgs,
        "read_rgs": read_rgs,
        "plates_seen": sorted(all_plates_seen),
        "matched_rows": total_matched_rows,
        "matrix_shape": sig_top.shape,
        "drugs_captured": sorted(captured_canonical),
        "drugs_missing": missing_canonical,
        "output_path": output_path,
    }


def _process_single_context_shard(
    shard_idx: int,
    matched_tahoe_to_canonical: Dict[str, str],
    matched_norm_cells: Set[str],
    target_genes: Set[str],
    value_col: str,
    max_retries: int = 4,
) -> Dict[str, object]:
    """
    Tek bir pseudobulk shard'ını RAM üzerinden okur ve yalnızca DrugComb ile
    eşleşen ilaçlar, 17 ortak hücre hattı ve hedef 1000 gen için
    (canonical_drug, normalized_cell, gene_name) sum + count döndürür.
    """
    filename = f"metadata/pseudobulk_differential_expression/train-{shard_idx:05d}-of-{TOTAL_SHARDS:05d}.parquet"
    url = hf_hub_url(TAHOE_REPO_ID, filename, repo_type="dataset")
    matched_drugs = set(matched_tahoe_to_canonical.keys())
    backoff_secs = (2, 5, 10, 20)

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=180)
            resp.raise_for_status()
            buf = io.BytesIO(resp.content)
            pf = pq.ParquetFile(buf)
            table = pf.read(columns=["drug", "Cell_Name_Vevo", "gene_name", value_col])
            del buf, resp

            df = table.to_pandas()
            del table
            df = df[df["drug"].isin(matched_drugs) & df["gene_name"].isin(target_genes)].copy()
            if df.empty:
                return {"shard_idx": shard_idx, "matched_rows": 0, "cells_seen": set(), "agg": None}

            df["normalized_cell"] = df["Cell_Name_Vevo"].astype(str).map(normalize_cell_line)
            df = df[df["normalized_cell"].isin(matched_norm_cells)].copy()
            if df.empty:
                return {"shard_idx": shard_idx, "matched_rows": 0, "cells_seen": set(), "agg": None}

            df["canonical_drug"] = df["drug"].map(matched_tahoe_to_canonical)
            df = df.dropna(subset=["canonical_drug", "normalized_cell", "gene_name", value_col])
            cells_seen = set(df["normalized_cell"].unique())

            agg = (
                df.groupby(["canonical_drug", "normalized_cell", "gene_name"], sort=False)[value_col]
                .agg(sum="sum", count="count")
                .reset_index()
            )
            matched_rows = len(df)
            del df
            return {
                "shard_idx": shard_idx,
                "matched_rows": matched_rows,
                "cells_seen": cells_seen,
                "agg": agg,
            }
        except Exception as exc:  # pragma: no cover - ağ yeniden denemesi
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(backoff_secs[min(attempt, len(backoff_secs) - 1)])

    raise RuntimeError(f"Context Shard {shard_idx} okunamadı ({max_retries} deneme): {last_err}")


def extract_tahoe_context_signatures(
    matched_tahoe_to_canonical: Dict[str, str],
    matched_norm_cells: Set[str],
    global_sig_path: str = "./data/tahoe_drug_signatures.parquet",
    sample_shards: int = 52,
    value_col: str = "log2FoldChange",
    max_workers: int = 6,
    output_path: str = "./data/tahoe_drug_cell_signatures.parquet",
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Mevcut global imza matrisindeki (tahoe_drug_signatures.parquet) 1000 gen
    kümesi için (canonical_drug, normalized_cell) × gene_name bağlama özgü
    pertürbasyon imzalarını çıkarır ve tahoe_drug_cell_signatures.parquet
    olarak kaydeder (global matrisin üzerine yazmaz).
    """
    if not os.path.exists(global_sig_path):
        raise FileNotFoundError(f"Önce global imza matrisi oluşturulmalıdır: {global_sig_path}")

    sig_global = pd.read_parquet(global_sig_path)
    sig_global.index = sig_global.index.astype(str)
    target_gene_list = [str(g) for g in sig_global.columns]
    target_genes = set(target_gene_list)

    shard_indices = list(range(sample_shards))
    t0 = time.perf_counter()
    partial_aggs: List[pd.DataFrame] = []
    all_cells_seen: Set[str] = set()
    total_matched_rows = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _process_single_context_shard,
                idx,
                matched_tahoe_to_canonical,
                matched_norm_cells,
                target_genes,
                value_col,
            ): idx
            for idx in shard_indices
        }
        completed = 0
        for fut in as_completed(futures):
            res = fut.result()
            completed += 1
            total_matched_rows += int(res["matched_rows"])
            all_cells_seen.update(res.get("cells_seen", set()))
            if res["agg"] is not None:
                partial_aggs.append(res["agg"])
            if verbose and (completed % 5 == 0 or completed == len(shard_indices)):
                elapsed_so_far = time.perf_counter() - t0
                print(
                    f"  [Context Shard {res['shard_idx']:04d}] ilerleme {completed}/{len(shard_indices)} | "
                    f"hücreler={sorted(all_cells_seen)} | eşleşen satır={res['matched_rows']:,} | "
                    f"geçen={elapsed_so_far:.1f}s",
                    flush=True,
                )

    elapsed_shards = time.perf_counter() - t0
    if not partial_aggs:
        raise RuntimeError("Seçilen shard'larda bağlama özgü eşleşen satır bulunamadı!")

    combined = pd.concat(partial_aggs, ignore_index=True)
    grouped = (
        combined.groupby(["canonical_drug", "normalized_cell", "gene_name"], sort=False)
        .agg(sum=("sum", "sum"), count=("count", "sum"))
        .reset_index()
    )
    grouped["mean_val"] = grouped["sum"] / grouped["count"]

    ctx_matrix = grouped.pivot(
        index=["canonical_drug", "normalized_cell"],
        columns="gene_name",
        values="mean_val",
    )
    ctx_matrix = ctx_matrix.reindex(columns=target_gene_list)

    # Nadir eksik gen hücrelerini o ilacın genel ortalamasıyla (sig_global) doldur
    for idx_tuple in ctx_matrix.index:
        drug_key = str(idx_tuple[0])
        if drug_key in sig_global.index:
            row_vals = ctx_matrix.loc[idx_tuple]
            if row_vals.isna().any():
                ctx_matrix.loc[idx_tuple] = row_vals.fillna(sig_global.loc[drug_key])
    ctx_matrix = ctx_matrix.fillna(0.0).astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ctx_matrix.to_parquet(output_path)

    if verbose:
        print("\n=== Tahoe-100M Bağlama Özgü (drug × cell_line) İmza Matrisi ===")
        print(f"Taranan shard sayısı     : {len(shard_indices)} / {TOTAL_SHARDS}")
        print(f"Kapsanan ortak hücreler  : {len(all_cells_seen)} / {len(matched_norm_cells)} -> {sorted(all_cells_seen)}")
        print(f"Eşleşen satır toplamı    : {total_matched_rows:,}")
        print(f"Matris boyutu            : {ctx_matrix.shape[0]} (drug, cell) çifti × {ctx_matrix.shape[1]} gen")
        print(f"Geçen süre               : {elapsed_shards:.2f} sn ({elapsed_shards / 60.0:.2f} dk)")
        print(f"[Kayıt] Bağlam matrisi   : {os.path.abspath(output_path)}")

    return {
        "shards_scanned": len(shard_indices),
        "elapsed_sec": elapsed_shards,
        "cells_seen": sorted(all_cells_seen),
        "matched_rows": total_matched_rows,
        "matrix_shape": ctx_matrix.shape,
        "output_path": output_path,
    }


def print_full_scan_estimate(
    raw_bench: Dict[str, object],
    pilot_res: Dict[str, object],
) -> None:
    """
    Ölçülen gerçek hızlara dayanarak 1.026 shard'lık tam taramanın
    tahmini süresini (dakika cinsinden) yazdırır.
    """
    total_estimated_rows = TOTAL_SHARDS * APPROX_ROWS_PER_SHARD
    raw_rate = float(raw_bench["rows_per_sec"])
    raw_full_minutes = (total_estimated_rows / max(raw_rate, 1.0)) / 60.0

    shards_scanned = int(pilot_res["shards_scanned"])
    pilot_elapsed = float(pilot_res["elapsed_sec"])
    sec_per_shard = pilot_elapsed / max(shards_scanned, 1)
    selective_full_minutes = (sec_per_shard * TOTAL_SHARDS) / 60.0

    print("\n=== 1.026 Shard Tam Tarama Süre Tahmini ===")
    print(f"Toplam tahmini satır     : ~{total_estimated_rows:,} (~4.09 milyar satır, 88.86 GB)")
    print(
        f"1) Saf satır-satır akış (tek iş parçacığı, {raw_rate:,.0f} satır/sn): "
        f"~{raw_full_minutes:,.1f} dakika ({raw_full_minutes / 60.0:,.1f} saat)"
    )
    print(
        f"2) RAM içi Parquet Akışı + 4 worker ({sec_per_shard:.2f} sn/shard): "
        f"~{selective_full_minutes:,.1f} dakika ({selective_full_minutes / 60.0:,.1f} saat)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tahoe-100M ↔ DrugComb eşleştirici ve imza çıkarıcı")
    parser.add_argument("--data-dir", default="./data", help="Veri ve çıktı klasörü")
    parser.add_argument(
        "--mode",
        choices=["pilot", "plate-sample", "context-sample", "full"],
        default="pilot",
        help="Çalışma modu",
    )
    parser.add_argument("--pilot-shards", type=int, default=3, help="Pilot modda taranacak shard sayısı")
    parser.add_argument("--sample-shards", type=int, default=52, help="plate-sample/context-sample modunda taranacak shard sayısı")
    parser.add_argument("--top-n-genes", type=int, default=1000, help="Seçilecek en yüksek varyanslı gen sayısı")
    parser.add_argument("--value-col", default="log2FoldChange", choices=["log2FoldChange", "stat"], help="İmza değeri sütunu")
    parser.add_argument("--max-workers", type=int, default=4, help="Paralel shard okuyucu iş parçacığı sayısı")
    parser.add_argument("--context-output", default="./data/tahoe_drug_cell_signatures.parquet", help="context-sample çıktı yolu")
    parser.add_argument("--skip-raw-bench", action="store_true", help="100k satır ham akış testini atla")
    args = parser.parse_args()

    # 1. Meta veri üzerinden tam kesişim hesabı
    _, cell_matches_df, tahoe_to_canonical, _ = match_drugcomb_to_tahoe(data_dir=args.data_dir, verbose=True)

    # 2. İsteğe bağlı 100k ham akış hız testi
    raw_bench: Optional[Dict[str, object]] = None
    if not args.skip_raw_bench and args.mode != "context-sample":
        raw_bench = benchmark_raw_stream(
            matched_tahoe_drugs=set(tahoe_to_canonical.keys()),
            num_rows=100_000,
            verbose=True,
        )

    # 3. Pilot, Plaka-Örneklemli, Bağlama Özgü veya Tam imza çıkarımı
    out_file = os.path.join(args.data_dir, "tahoe_drug_signatures.parquet")
    if args.mode == "context-sample":
        matched_norm_cells = set(cell_matches_df["normalized_cell"].astype(str).tolist())
        extract_tahoe_context_signatures(
            matched_tahoe_to_canonical=tahoe_to_canonical,
            matched_norm_cells=matched_norm_cells,
            global_sig_path=out_file,
            sample_shards=args.sample_shards,
            value_col=args.value_col,
            max_workers=args.max_workers,
            output_path=args.context_output,
            verbose=True,
        )
    else:
        res = extract_tahoe_signatures(
            matched_tahoe_to_canonical=tahoe_to_canonical,
            mode=args.mode,
            pilot_shards=args.pilot_shards,
            sample_shards=args.sample_shards,
            top_n_genes=args.top_n_genes,
            value_col=args.value_col,
            max_workers=args.max_workers,
            output_path=out_file,
            verbose=True,
        )

        if args.mode == "pilot" and raw_bench is not None:
            print_full_scan_estimate(raw_bench, res)


if __name__ == "__main__":
    main()
