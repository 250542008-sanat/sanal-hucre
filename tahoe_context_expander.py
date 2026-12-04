"""
tahoe_context_expander.py
=========================
Tahoe-100M pseudobulk_differential_expression atlasından kalan ortak hücre
hatlarının (ht29 tam blok, hs578t, hct15, hop62, skmel2, ncih460, a498,
ncih23, loximvi) bulunduğu spesifik shard pencerelerini seyrek (sparse)
HTTP Range istekleriyle tarayarak (drug, cell_line) bağlam kapsamını genişleten modül.

Özellikler:
- Tam 91.4 MB'lık shard dosyalarını diske veya RAM'e tamamen indirmek yerine,
  Parquet son 8 baytından footer uzunluğunu okur ve yalnızca hedef hücre hattı
  + DrugComb ilacı içeren row-group aralıklarını (512 KB boşlukla birleştirerek) çeker.
- Mevcut data/tahoe_drug_cell_signatures.parquet (eski %16 kapsam) dosyasına
  dokunmaz; yeni genişletilmiş matrisi data/tahoe_context_signatures.parquet
  olarak kaydeder.
"""

from __future__ import annotations

import argparse
import io
import os
import struct
import time
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_url

from tahoe_matcher import (
    TAHOE_REPO_ID,
    TOTAL_SHARDS,
    match_drugcomb_to_tahoe,
    normalize_cell_line,
)


# 11 ortak pseudobulk hücresinin Tahoe-100M shard pencereleri
# (a549 ve colo205 mevcut matristen alınır; kalan 9 blok aşağıdadır)
CANDIDATE_WINDOWS: Tuple[Tuple[int, int], ...] = (
    (41, 61),     # ht29 (tam 14 plaka)
    (80, 103),    # hs578t
    (223, 248),   # hct15
    (366, 391),   # hop62
    (550, 596),   # skmel2 + ncih460
    (694, 719),   # a498
    (921, 945),   # ncih23
    (1003, 1025), # loximvi
)


def build_candidate_shard_indices(
    windows: Tuple[Tuple[int, int], ...] = CANDIDATE_WINDOWS,
) -> List[int]:
    """Aday pencerelerdeki tüm benzersiz shard indekslerini sıralı döndürür."""
    indices: Set[int] = set()
    for start, end in windows:
        for idx in range(start, end + 1):
            if 0 <= idx < TOTAL_SHARDS:
                indices.add(idx)
    return sorted(indices)


class SparseRangeFile(io.RawIOBase):
    """
    Yalnızca HTTP Range ile indirilen bayt bloklarını bellekte tutan
    salt-okunur seekable sanal dosya nesnesi.
    """

    def __init__(self, total_size: int) -> None:
        self.total_size = total_size
        self.chunks: List[Tuple[int, int, bytes]] = []
        self.pos = 0

    def add_chunk(self, start: int, data: bytes) -> None:
        if not data:
            return
        self.chunks.append((start, start + len(data), data))
        self.chunks.sort(key=lambda x: x[0])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, pos: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = pos
        elif whence == 1:
            self.pos += pos
        elif whence == 2:
            self.pos = self.total_size + pos
        else:
            raise ValueError(f"Geçersiz whence: {whence}")
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.total_size:
            return b""
        want_end = self.total_size if (n is None or n < 0) else min(self.total_size, self.pos + n)
        if want_end <= self.pos:
            return b""
        out = bytearray()
        cur = self.pos
        for s, e, d in self.chunks:
            if e <= cur:
                continue
            if s > cur:
                raise IOError(f"Eksik bayt aralığı: {cur}..{s}")
            take_end = min(e, want_end)
            out.extend(d[cur - s : take_end - s])
            cur = take_end
            if cur >= want_end:
                break
        if cur < want_end:
            raise IOError(f"Eksik bayt aralığı: {cur}..{want_end}")
        self.pos = cur
        return bytes(out)

    def readinto(self, b: bytearray) -> int:  # type: ignore[override]
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def _decode_stat(val: object) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="ignore")
    return str(val)


def _has_drug_in_range(sorted_drugs: List[str], mn: Optional[str], mx: Optional[str]) -> bool:
    """Sıralı ilaç listesinde [mn, mx] aralığına düşen herhangi bir ilaç olup olmadığını kontrol eder."""
    if mn is None or mx is None:
        return True
    pos = bisect_left(sorted_drugs, mn)
    return pos < len(sorted_drugs) and sorted_drugs[pos] <= mx


def _scan_context_shard(
    shard_idx: int,
    matched_tahoe_to_canonical: Dict[str, str],
    matched_drugs_sorted: List[str],
    scan_cells: Set[str],
    target_genes: Set[str],
    value_col: str = "log2FoldChange",
    max_retries: int = 4,
) -> Dict[str, object]:
    """
    Tek bir shard'ı seyrek HTTP Range istekleriyle okur.
    Yalnızca (Cell_Name_Vevo ∈ scan_cells) ve (drug ∈ matched_drugs) row-group'larını indirir.
    Herhangi bir sparse okuma uyuşmazlığında tam shard RAM fallback uygular.
    """
    filename = f"metadata/pseudobulk_differential_expression/train-{shard_idx:05d}-of-{TOTAL_SHARDS:05d}.parquet"
    hub_url = hf_hub_url(TAHOE_REPO_ID, filename, repo_type="dataset")
    matched_drugs = set(matched_tahoe_to_canonical.keys())
    target_cols = ["drug", "Cell_Name_Vevo", "gene_name", value_col]
    backoff_secs = (2, 5, 10, 20)

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        session = requests.Session()
        try:
            # 1) Redirect sonrası CDN URL'sini, toplam boyutu ve PAR1 başlığını al
            r_head = session.get(hub_url, headers={"Range": "bytes=0-15"}, allow_redirects=True, timeout=60)
            r_head.raise_for_status()
            cdn_url = r_head.url
            cr = r_head.headers.get("Content-Range", "")
            total_size = int(cr.split("/")[-1])

            # 2) Son 8 bayttan Parquet footer boyutunu öğren
            r_sig = session.get(
                cdn_url,
                headers={"Range": f"bytes={total_size - 8}-{total_size - 1}"},
                timeout=60,
            )
            r_sig.raise_for_status()
            footer_len = struct.unpack("<I", r_sig.content[:4])[0]
            footer_start = max(0, total_size - 8 - footer_len - 64)

            r_footer = session.get(
                cdn_url,
                headers={"Range": f"bytes={footer_start}-{total_size - 1}"},
                timeout=90,
            )
            r_footer.raise_for_status()

            sf = SparseRangeFile(total_size)
            sf.add_chunk(0, r_head.content)
            sf.add_chunk(footer_start, r_footer.content)
            bytes_downloaded = len(r_head.content) + len(r_sig.content) + len(r_footer.content)

            try:
                pf = pq.ParquetFile(pa.PythonFile(sf, mode="r"))
                meta = pf.metadata
                schema_names = pf.schema.names
                c_idx = schema_names.index("Cell_Name_Vevo")
                d_idx = schema_names.index("drug")
                col_indices = [schema_names.index(col) for col in target_cols]

                selected_rgs: List[int] = []
                raw_spans: List[Tuple[int, int]] = []

                for rg_idx in range(meta.num_row_groups):
                    rg_meta = meta.row_group(rg_idx)

                    c_stats = rg_meta.column(c_idx).statistics
                    if c_stats is not None and c_stats.has_min_max:
                        c_min = _decode_stat(c_stats.min)
                        c_max = _decode_stat(c_stats.max)
                        if c_min == c_max and c_min is not None:
                            if normalize_cell_line(c_min) not in scan_cells:
                                continue

                    d_stats = rg_meta.column(d_idx).statistics
                    if d_stats is not None and d_stats.has_min_max:
                        d_min = _decode_stat(d_stats.min)
                        d_max = _decode_stat(d_stats.max)
                        if not _has_drug_in_range(matched_drugs_sorted, d_min, d_max):
                            continue

                    selected_rgs.append(rg_idx)
                    for ci in col_indices:
                        col_meta = rg_meta.column(ci)
                        off = (
                            col_meta.dictionary_page_offset
                            if col_meta.has_dictionary_page and col_meta.dictionary_page_offset
                            else col_meta.data_page_offset
                        )
                        raw_spans.append((off, min(total_size, off + col_meta.total_compressed_size + 128)))

                if not selected_rgs:
                    return {
                        "shard_idx": shard_idx,
                        "skipped_boundary": True,
                        "bytes_mb": bytes_downloaded / 1e6,
                        "matched_rows": 0,
                        "cells_seen": set(),
                        "agg": None,
                    }

                raw_spans.sort()
                merged: List[Tuple[int, int]] = []
                for a, b in raw_spans:
                    if merged and a <= merged[-1][1] + 524288:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                    else:
                        merged.append((a, b))

                for a, b in merged:
                    rr = session.get(cdn_url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=120)
                    rr.raise_for_status()
                    sf.add_chunk(a, rr.content)
                    bytes_downloaded += len(rr.content)

                pf2 = pq.ParquetFile(pa.PythonFile(sf, mode="r"))
                table = pf2.read_row_groups(selected_rgs, columns=target_cols)
            except Exception:
                # Sparse okuma uyuşmazlığında güvenli tam RAM yedeği
                full_r = session.get(cdn_url, timeout=180)
                full_r.raise_for_status()
                bytes_downloaded = len(full_r.content)
                table = pq.read_table(io.BytesIO(full_r.content), columns=target_cols)

            df = table.to_pandas()
            del table

            df = df[df["drug"].isin(matched_drugs) & df["gene_name"].isin(target_genes)].copy()
            if df.empty:
                return {
                    "shard_idx": shard_idx,
                    "skipped_boundary": False,
                    "bytes_mb": bytes_downloaded / 1e6,
                    "matched_rows": 0,
                    "cells_seen": set(),
                    "agg": None,
                }

            df["normalized_cell"] = df["Cell_Name_Vevo"].astype(str).map(normalize_cell_line)
            df = df[df["normalized_cell"].isin(scan_cells)].copy()
            if df.empty:
                return {
                    "shard_idx": shard_idx,
                    "skipped_boundary": False,
                    "bytes_mb": bytes_downloaded / 1e6,
                    "matched_rows": 0,
                    "cells_seen": set(),
                    "agg": None,
                }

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
                "skipped_boundary": False,
                "bytes_mb": bytes_downloaded / 1e6,
                "matched_rows": matched_rows,
                "cells_seen": cells_seen,
                "agg": agg,
            }
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(backoff_secs[min(attempt, len(backoff_secs) - 1)])
        finally:
            session.close()

    raise RuntimeError(f"Shard {shard_idx} okunamadı ({max_retries} deneme): {last_err}")


def expand_tahoe_context_signatures(
    data_dir: str = "./data",
    global_sig_path: str = "./data/tahoe_drug_signatures.parquet",
    prev_ctx_path: str = "./data/tahoe_drug_cell_signatures.parquet",
    output_path: str = "./data/tahoe_context_signatures.parquet",
    value_col: str = "log2FoldChange",
    max_workers: int = 8,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Aday shard pencerelerinden kalan ortak hücre hatlarının bağlama özgü
    pertürbasyon imzalarını seçici HTTP Range okumasıyla çıkarır, mevcut
    a549/colo205 verisiyle birleştirir ve tahoe_context_signatures.parquet
    olarak kaydeder.
    """
    if not os.path.exists(global_sig_path):
        raise FileNotFoundError(f"Global imza dosyası bulunamadı: {global_sig_path}")

    sig_global = pd.read_parquet(global_sig_path)
    sig_global.index = sig_global.index.astype(str)
    target_gene_list = [str(g) for g in sig_global.columns]
    target_genes = set(target_gene_list)

    _, cell_matches_df, tahoe_to_canonical, dc_df = match_drugcomb_to_tahoe(
        data_dir=data_dir, verbose=False
    )
    matched_norm_cells = set(cell_matches_df["normalized_cell"].astype(str).tolist())
    matched_drugs_sorted = sorted(tahoe_to_canonical.keys())

    # Mevcut matristen tam olan a549 ve colo205 satırlarını koru
    preserved_cells = {"a549", "colo205"}
    preserved_df = None
    prev_pair_count = 0
    if os.path.exists(prev_ctx_path):
        prev_ctx = pd.read_parquet(prev_ctx_path)
        prev_pair_count = len(prev_ctx)
        keep_mask = prev_ctx.index.get_level_values(1).astype(str).isin(preserved_cells)
        preserved_df = prev_ctx[keep_mask].reindex(columns=target_gene_list)
        scan_cells = matched_norm_cells - preserved_cells
    else:
        scan_cells = set(matched_norm_cells)

    shard_indices = build_candidate_shard_indices()
    if verbose:
        print("\n=== Seçici Hücre Hattı Tarama Başlıyor (tahoe_context_expander) ===")
        print(f"Hedeflenen hücre hatları : {len(scan_cells)} -> {sorted(scan_cells)}")
        print(f"Korunan tam hücreler     : {sorted(preserved_cells)} (mevcut={prev_pair_count} çift)")
        print(f"Taranacak aday shard     : {len(shard_indices)} / {TOTAL_SHARDS} (max_workers={max_workers})")

    t0 = time.perf_counter()
    partial_aggs: List[pd.DataFrame] = []
    all_cells_seen: Set[str] = set()
    total_mb = 0.0
    total_matched_rows = 0
    skipped_cnt = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _scan_context_shard,
                idx,
                tahoe_to_canonical,
                matched_drugs_sorted,
                scan_cells,
                target_genes,
                value_col,
            ): idx
            for idx in shard_indices
        }
        completed = 0
        for fut in as_completed(futures):
            res = fut.result()
            completed += 1
            total_mb += float(res["bytes_mb"])
            total_matched_rows += int(res["matched_rows"])
            if res["skipped_boundary"]:
                skipped_cnt += 1
            all_cells_seen.update(res.get("cells_seen", set()))
            if res["agg"] is not None:
                partial_aggs.append(res["agg"])
            if verbose and (completed % 15 == 0 or completed == len(shard_indices)):
                elapsed = time.perf_counter() - t0
                print(
                    f"  [İlerleme {completed:3d}/{len(shard_indices)}] indirilen={total_mb:,.1f} MB | "
                    f"atlanan sınır={skipped_cnt} | bulunan yeni hücreler={len(all_cells_seen)} -> {sorted(all_cells_seen)} | "
                    f"geçen={elapsed:.1f}s",
                    flush=True,
                )

    elapsed_total = time.perf_counter() - t0
    if not partial_aggs:
        raise RuntimeError("Aday shard'larda hiçbir eşleşen satır bulunamadı!")

    combined = pd.concat(partial_aggs, ignore_index=True)
    grouped = (
        combined.groupby(["canonical_drug", "normalized_cell", "gene_name"], sort=False)
        .agg(sum=("sum", "sum"), count=("count", "sum"))
        .reset_index()
    )
    grouped["mean_val"] = grouped["sum"] / grouped["count"]

    new_ctx = grouped.pivot(
        index=["canonical_drug", "normalized_cell"],
        columns="gene_name",
        values="mean_val",
    ).reindex(columns=target_gene_list)

    if preserved_df is not None and not preserved_df.empty:
        merged_ctx = pd.concat([preserved_df, new_ctx], axis=0)
        merged_ctx = merged_ctx[~merged_ctx.index.duplicated(keep="last")]
    else:
        merged_ctx = new_ctx

    # Nadir eksik gen sütunlarını o ilacın genel ortalamasıyla doldur
    for idx_tuple in merged_ctx.index:
        drug_key = str(idx_tuple[0])
        if drug_key in sig_global.index:
            row_vals = merged_ctx.loc[idx_tuple]
            if row_vals.isna().any():
                merged_ctx.loc[idx_tuple] = row_vals.fillna(sig_global.loc[drug_key])
    merged_ctx = merged_ctx.fillna(0.0).astype(np.float32).sort_index()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    merged_ctx.to_parquet(output_path)

    # Kapsam Raporu (17 ortak hücre hattı ve 14,457 DrugComb satırı üzerinde)
    from splits import canonicalize_drug_name

    available_drugs = set(sig_global.index)
    matched_dc_cells = set(cell_matches_df["drugcomb_cell_line"].astype(str))
    dc_sub = dc_df[
        dc_df["Drug1_ID"].astype(str).map(canonicalize_drug_name).isin(available_drugs)
        & dc_df["Drug2_ID"].astype(str).map(canonicalize_drug_name).isin(available_drugs)
        & dc_df["Cell_Line_ID"].astype(str).isin(matched_dc_cells)
    ].copy()
    dc_sub["c1"] = dc_sub["Drug1_ID"].astype(str).map(canonicalize_drug_name)
    dc_sub["c2"] = dc_sub["Drug2_ID"].astype(str).map(canonicalize_drug_name)
    dc_sub["nc"] = dc_sub["Cell_Line_ID"].astype(str).map(normalize_cell_line)

    new_keys = {(str(i[0]), str(i[1])) for i in merged_ctx.index}
    final_cells = sorted({k[1] for k in new_keys})
    total_possible_pairs = len(available_drugs) * len(matched_dc_cells)

    h1 = [((c1, nc) in new_keys) for c1, nc in zip(dc_sub["c1"], dc_sub["nc"])]
    h2 = [((c2, nc) in new_keys) for c2, nc in zip(dc_sub["c2"], dc_sub["nc"])]
    both_cov = float(np.mean(np.logical_and(h1, h2)))
    either_cov = float(np.mean(np.logical_or(h1, h2)))

    if verbose:
        print("\n=== Genişletilmiş Tahoe Bağlam İmza Özeti ===")
        print(f"Toplam indirilen veri    : {total_mb:,.1f} MB (tam 218 shard ~19,925 MB yerine)")
        print(f"Geçen süre               : {elapsed_total:.1f} sn ({elapsed_total / 60.0:.2f} dk)")
        print(f"Kapsanan ortak hücre     : {len(final_cells)} / {len(matched_dc_cells)} -> {final_cells}")
        print(
            f"(drug, cell) çift kapsamı: {prev_pair_count}/{total_possible_pairs} ({prev_pair_count/total_possible_pairs:.1%}) "
            f"-> {len(new_keys)}/{total_possible_pairs} ({len(new_keys)/total_possible_pairs:.1%})"
        )
        print(
            f"DrugComb 17-hücre ({len(dc_sub):,} satır) satır kapsamı: "
            f"en az 1 ilaç={either_cov:.1%}, her iki ilaç={both_cov:.1%}"
        )
        print(f"Matris boyutu            : {merged_ctx.shape[0]} çift × {merged_ctx.shape[1]} gen")
        print(f"[Kayıt] Geniş bağlam     : {os.path.abspath(output_path)}")

    return {
        "elapsed_sec": elapsed_total,
        "total_mb": total_mb,
        "pair_count": len(new_keys),
        "total_possible_pairs": total_possible_pairs,
        "cells_covered": final_cells,
        "row_both_coverage": both_cov,
        "output_path": output_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tahoe-100M seçici hücre hattı bağlam genişletici")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--global-sig", default="./data/tahoe_drug_signatures.parquet")
    parser.add_argument("--prev-ctx", default="./data/tahoe_drug_cell_signatures.parquet")
    parser.add_argument("--output", default="./data/tahoe_context_signatures.parquet")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    expand_tahoe_context_signatures(
        data_dir=args.data_dir,
        global_sig_path=args.global_sig,
        prev_ctx_path=args.prev_ctx,
        output_path=args.output,
        max_workers=args.max_workers,
        verbose=True,
    )


if __name__ == "__main__":
    main()
