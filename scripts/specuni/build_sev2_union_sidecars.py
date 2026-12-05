"""Build strictly V4-clean `SpecEmbed-ANN v2` (`406k library_open_v2`) Union-RAG `LibrarySidecar`s.

Produces drop-in `iso-rag-sidecar-v3` directories (`width=25, peak_width=4`) for:
  - `s3_fit` (`20,658` bags bound to `S3_STRICT_DIR` + `KMINE2_SPECTRA` + `KMINE2_PACKED`)
  - `w1`     (`2,750` bags bound to `wide-donors/w1-input` + `w1-packed`)
  - `np500`  (`975` bags bound to `wide-donors/np500-k128-input` + `read-table`)
  - `h1`     (`308` bags bound to `wide-donors/h1-k128-input` + `read-table`)

Two-stage compute discipline (never hold GPU during CPU packing):
  1. `ann`:  GPU (~25s, ~1.5 GiB VRAM) — encode unique query bags once with `SpecEmbed-ANN v2`
             and retrieve top-128 exact FP16 cosine neighbors from `data/cache/specembed_ann_v2_library_open_v2/`.
  2. `pack`: CPU (`scripts/host/cpujob --mem 14G --threads 8`) — merge `SpecEmbed-v2` (top-32) +
             V4-clean `FlashHybrid` (top-16) via exact live serving RRF (`rrf_k=10.0, sim=min(0.999, 2*sc)`),
             enforce strict V4 zero-exposure (`v4_blocked`, `truth_keys`, `exclude_same_lib`, `quarantine_donors`),
             verify `v4_leak_check == 0`, pack sharded `iso-rag-sidecar-v3` arrays in parallel, validate via
             `LibrarySidecar.open(..., donor_readout=True, flash_analog=True)`, and audit pure-analog
             `mean_max_tan` / `T70` / `T85` gain vs old `108k` Flash sidecars.

Strict compliance: ZERO NIST, ZERO `pc_sids`, NEVER touches sealed `H2`.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path

_HERE = Path(__file__).resolve().parents[2]
_REPO_ROOT = (
    _HERE
    if (_HERE / "data/library").exists()
    else (_HERE.parents[1] if len(_HERE.parents) > 1 and (_HERE.parents[1] / "data/library").exists() else _HERE)
)
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from numba import njit  # noqa: E402

from casmi import compile_cache, receipt, usage  # noqa: E402
from casmi.analogs import _clean  # noqa: E402
from casmi.chem import (  # noqa: E402
    formula_vector,
    morgan_cache,
    pack_morgan,
    parse_adduct,
    parse_formula,
    tanimoto,
)
from casmi.data.mirrors import PROCESSED_MIN_PEAKS, subset_copy  # noqa: E402
from casmi.e2s.kpack import PackedSpectra  # noqa: E402
from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES  # noqa: E402
from casmi.isoformer.library_copy import (  # noqa: E402
    _anchor,
    _equal_peaks,
    _retain,
    _root,
    _rows,
    quarantine_donors,
)
from casmi.isoformer.library_data import SPECTRA_INPUTS, LibrarySidecar  # noqa: E402
from casmi.isoformer.library_live import _same_ion  # noqa: E402
from casmi.isoformer.library_pack import _check_spectra, _scan_peaks, _scan_to_ion  # noqa: E402
from casmi.isoformer.library_peaks import (  # noqa: E402
    align_prepared_reference,
    prepare_reference,
    reference_cosines,
)
from casmi.spectra import LIB_ALIASES, SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402


@njit(cache=True)
def _copy_components_numba(offsets, mz, intensity, sorted_mz, posting_rows):
    n = len(offsets) - 1
    parent = np.arange(n, dtype=np.int64)
    seen = np.full(n, -1, dtype=np.int64)
    for here in range(n):
        a, b = offsets[here], offsets[here + 1]
        size = b - a
        if not size:
            continue
        small = mz[a:b]
        lo, hi = _anchor(small, sorted_mz)
        for j in range(lo, hi):
            other = posting_rows[j]
            if seen[other] == here:
                continue
            seen[other] = here
            c, d = offsets[other], offsets[other + 1]
            larger = d - c
            if other == here or larger < size or (size < PROCESSED_MIN_PEAKS and (larger != size or other < here)):
                continue
            root, other_root = _root(parent, here), _root(parent, other)
            if root == other_root:
                continue
            big = mz[c:d]
            is_copy = (
                subset_copy(small, big)
                if size >= PROCESSED_MIN_PEAKS
                else _equal_peaks(small, big, intensity[a:b], intensity[c:d])
            )
            if is_copy:
                parent[max(root, other_root)] = min(root, other_root)
    roots = np.empty(n, dtype=np.int64)
    for i in range(n):
        roots[i] = _root(parent, i)
    return roots


def copy_component_maps(
    query_store: SpectrumStore,
    reference_store: SpectrumStore,
    query_rows: np.ndarray,
    ref_rows: np.ndarray,
) -> tuple[dict[int, int], dict[int, int]]:
    """Return `(q_row -> comp_id, r_row -> comp_id)` under the exact `quarantine_donors` copy predicate."""
    query = _rows(query_rows, len(query_store))
    ref = _rows(ref_rows, len(reference_store))
    if not len(query) or not len(ref):
        return {}, {}
    lengths = np.concatenate(
        (
            query_store.peak_off[query + 1] - query_store.peak_off[query],
            reference_store.peak_off[ref + 1] - reference_store.peak_off[ref],
        )
    )
    offsets = np.empty(len(lengths) + 1, np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    mz = np.empty(offsets[-1], np.float64)
    intensity = np.empty(offsets[-1], np.float32)
    split = len(query)
    _retain(query, query_store.peak_off, query_store.mz, query_store.intensity, offsets[: split + 1], mz, intensity)
    _retain(ref, reference_store.peak_off, reference_store.mz, reference_store.intensity, offsets[split:], mz, intensity)
    order = np.argsort(mz)
    posting_rows = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)[order]
    roots = _copy_components_numba(offsets, mz, intensity, mz[order], posting_rows)
    q_map = {int(r): int(roots[i]) for i, r in enumerate(query.tolist())}
    r_map = {int(r): int(roots[split + i]) for i, r in enumerate(ref.tolist())}
    return q_map, r_map


DONOR_WIDTH = 25
PEAK_WIDTH = 4
SE_TOP = 32
FL_TOP = 16
UNION_PRE_QUARANTINE_TOP = 48
RRF_K = 10.0


@dataclass(frozen=True)
class PanelSpec:
    name: str
    bags_dir: Path
    drawings_path: Path
    flash_donors_path: Path
    query_store_dir: Path
    spectra_dir: Path
    graph_dir: Path
    truth_bags_path: Path
    exclude_same_lib: bool
    exclude_truth_globally: bool
    exclude_truth_from_se: bool


def panel_specs(data_root: Path) -> dict[str, PanelSpec]:
    wide = data_root / "tmp/iso_rag_20261125/wide-donors"
    uni = data_root / "tmp/iso_unified_20261124"
    return {
        "s3_fit": PanelSpec(
            name="s3_fit",
            bags_dir=uni / "lists-s3-strict",
            drawings_path=wide / "fit-input/drawings.parquet",
            flash_donors_path=wide / "fit-input/donors.parquet",
            query_store_dir=data_root / "corpus/spectra_store",
            spectra_dir=data_root / "e2s/kmine2/spectra",
            graph_dir=uni / "switch-pack/packed",
            truth_bags_path=uni / "lists-s3-strict/bags.parquet",
            exclude_same_lib=True,
            exclude_truth_globally=False,
            exclude_truth_from_se=True,
        ),
        "w1": PanelSpec(
            name="w1",
            bags_dir=wide / "w1-input",
            drawings_path=wide / "w1-input/drawings.parquet",
            flash_donors_path=wide / "w1-input/donors.parquet",
            query_store_dir=data_root / "corpus/spectra_store",
            spectra_dir=uni / "w1-packed/spectra",
            graph_dir=uni / "w1-packed/packed",
            truth_bags_path=uni / "eval/w1/bags.parquet",
            exclude_same_lib=True,
            exclude_truth_globally=True,
            exclude_truth_from_se=True,
        ),
        "np500": PanelSpec(
            name="np500",
            bags_dir=wide / "np500-k128-input",
            drawings_path=wide / "np500-k128-input/drawings.parquet",
            flash_donors_path=wide / "np500-k128-input/donors.parquet",
            query_store_dir=data_root / "bench/np-series/input-v1/input/spectra_store",
            spectra_dir=wide / "np500-k128-input/read-table/spectra",
            graph_dir=wide / "np500-k128-input/read-table/packed",
            truth_bags_path=uni / "eval/np500-k128/bags.parquet",
            exclude_same_lib=False,
            exclude_truth_globally=True,
            exclude_truth_from_se=True,
        ),
        "h1": PanelSpec(
            name="h1",
            bags_dir=wide / "h1-k128-input",
            drawings_path=wide / "h1-k128-input/drawings.parquet",
            flash_donors_path=wide / "h1-k128-input/donors.parquet",
            query_store_dir=data_root / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
            spectra_dir=wide / "h1-k128-input/read-table/spectra",
            graph_dir=wide / "h1-k128-input/read-table/packed",
            truth_bags_path=uni / "eval/h1-k128/bags.parquet",
            exclude_same_lib=False,
            exclude_truth_globally=True,
            exclude_truth_from_se=True,
        ),
    }


def build_valid_adduct_mask(store: SpectrumStore) -> np.ndarray:
    """Boolean mask over `adduct_id` values that pass `_scan_to_ion`."""
    n = len(store.adducts.names)
    ok = np.zeros(n, dtype=bool)
    for i, name in enumerate(store.adducts.names):
        ad = parse_adduct(str(name or ""))
        if ad is not None and int(store.adducts.charge[i]) != 0:
            ok[i] = True
    return ok


def build_lib_key_row_index(
    ref_store: SpectrumStore,
    ref_struct: pl.DataFrame,
    keys_df: pl.DataFrame,
    valid_smiles: set[str],
) -> tuple[dict[str, tuple[int, str, str, str]], dict[str, list[tuple[str, int, int, int]]], np.ndarray]:
    """Build compact per-key lookup of HR valid rows grouped by canonical library.

    Returns:
      - `key_meta`: `key -> (mol_id, smiles, formula, key)` for every valid cached key
      - `key_lib_rows`: `key -> list[(canon_lib, pos_row, neg_row, any_row)]` (rows >= 0 or -1)
      - `row_canon_lib`: 1D object array of canonical library name per physical row in `ref_store`
    """
    adduct_ok = build_valid_adduct_mask(ref_store)
    aids = ref_store.adduct_id
    pmz = ref_store.precursor_mz
    valid_row = (
        ref_store.high_res
        & (aids >= 0)
        & np.where(aids >= 0, adduct_ok[np.clip(aids, 0, len(adduct_ok) - 1)], False)
        & np.isfinite(pmz)
        & (pmz > 0.0)
    )
    row_canon_lib = ref_store.meta["lib"].replace(LIB_ALIASES).fill_null("").to_numpy()
    modes = ref_store.meta["mode"].fill_null("").to_numpy()

    st_clean = ref_struct.select(
        pl.col("mol_id").cast(pl.Int64),
        pl.col("key").cast(pl.String),
        pl.col("smiles").cast(pl.String),
        pl.col("formula").cast(pl.String),
    ).filter(
        (pl.col("key").str.len_bytes() == 14)
        & (pl.col("formula").str.len_bytes() > 0)
        & pl.col("smiles").is_in(pl.Series(sorted(valid_smiles), dtype=pl.String).implode())
    )
    k_join = keys_df.select(pl.col("key").cast(pl.String), pl.col("mol_id").cast(pl.Int64)).join(
        st_clean.select("mol_id", "smiles", "formula"), on="mol_id", how="inner"
    )
    key_meta: dict[str, tuple[int, str, str, str]] = {}
    mol_to_key: dict[int, str] = {}
    for k, mid, smi, fml in k_join.iter_rows():
        key_meta[k] = (int(mid), str(smi), str(fml), str(k))
        mol_to_key[int(mid)] = k

    # Filter HR valid physical rows belonging to cached valid mol_ids and group by (key, canon_lib)
    v_idx = np.flatnonzero(valid_row)
    v_mols = ref_store.mol_id[v_idx].astype(np.int64)
    v_df = pl.DataFrame(
        {
            "lib_row": v_idx.astype(np.int64),
            "mol_id": v_mols,
            "clib": row_canon_lib[v_idx],
            "is_pos": modes[v_idx] == "positive",
            "is_neg": modes[v_idx] == "negative",
        }
    ).join(k_join.select("mol_id", "key"), on="mol_id", how="inner")

    agg = v_df.group_by(["key", "clib"], maintain_order=False).agg(
        pos_row=pl.col("lib_row").filter(pl.col("is_pos")).min().fill_null(-1),
        neg_row=pl.col("lib_row").filter(pl.col("is_neg")).min().fill_null(-1),
        any_row=pl.col("lib_row").min().fill_null(-1),
    ).sort(["key", "any_row"])

    key_lib_rows: dict[str, list[tuple[str, int, int, int]]] = {}
    for k, clib, prow, nrow, arow in agg.iter_rows():
        key_lib_rows.setdefault(k, []).append((str(clib), int(prow), int(nrow), int(arow)))
    return key_meta, key_lib_rows, row_canon_lib


def pick_lib_row(
    key: str,
    *,
    neg_only: bool,
    forbidden_libs: set[str] | None,
    default_pos: int,
    default_neg: int,
    default_rep: int,
    row_canon_lib: np.ndarray,
    valid_row_mask: np.ndarray,
    key_lib_rows: dict[str, list[tuple[str, int, int, int]]],
) -> int:
    """Pick a valid HR `lib_row` for `key`, strictly avoiding `forbidden_libs` when provided."""
    pref = default_neg if (neg_only and default_neg >= 0) else (default_pos if (not neg_only and default_pos >= 0) else default_rep)
    if pref >= 0 and valid_row_mask[pref] and (not forbidden_libs or (str(row_canon_lib[pref]) not in forbidden_libs)):
        return int(pref)

    entries = key_lib_rows.get(key)
    if not entries:
        return -1
    # Pass 1: polarity-matched row outside forbidden_libs
    for clib, prow, nrow, _arow in entries:
        if forbidden_libs and clib in forbidden_libs:
            continue
        cand = nrow if neg_only else prow
        if cand >= 0 and valid_row_mask[cand]:
            return int(cand)
    # Pass 2: any HR row outside forbidden_libs
    for clib, _prow, _nrow, arow in entries:
        if forbidden_libs and clib in forbidden_libs:
            continue
        if arow >= 0 and valid_row_mask[arow]:
            return int(arow)
    return -1


def merge_bag_union_donors(
    se_key_indices: np.ndarray,
    se_sims: np.ndarray,
    lib_keys: list[str],
    fl_keys: list[str],
    fl_sims: list[float],
    *,
    global_excl: set[str],
    se_bag_excl_key: str | None,
    neg_only: bool,
    forbidden_libs: set[str] | None,
    key_to_idx: dict[str, int],
    lib_pos_rows: np.ndarray,
    lib_neg_rows: np.ndarray,
    lib_rep_rows: np.ndarray,
    row_canon_lib: np.ndarray,
    valid_row_mask: np.ndarray,
    key_lib_rows: dict[str, list[tuple[str, int, int, int]]],
    se_top: int = SE_TOP,
    fl_top: int = FL_TOP,
    out_top: int = UNION_PRE_QUARANTINE_TOP,
    rrf_k: float = RRF_K,
) -> tuple[list[tuple[str, int, float, str]], dict[str, int]]:
    """Merge SpecEmbed-v2 + FlashHybrid hits via exact serving RRF with strict V4 + same-lib gating.

    Returns `(ranked_list, counts)` where each item is `(key, lib_row, sim, source)` with
    `source in {"se_only", "fl_only", "both"}`.
    """
    # Note on `exclude_same_lib`:
    # - Different-molecule analog donors (`key != truth_key`) are allowed from ANY library (matching
    #   both V4 `fit-r25`/`w1-r25` and live `v10-Native` `live_donors`), strictly gated by `global_excl`
    #   + `quarantine_donors` / per-bag copy-component quarantine.
    # - Same-molecule donors (`key == truth_key`, possible only on `s3_fit` Flash donors) STRICTLY
    #   enforce `forbidden_libs` (`exclude_same_lib`) so exact-key training never uses a same-lib scan,
    #   and `_same_ion` enforces `qlib != rlib` for all `exact_eligible` prefix slots.
    se_k: list[str] = []
    se_s: list[float] = []
    se_row_map: dict[str, int] = {}
    for idx_l, sv in zip(se_key_indices.tolist(), se_sims.tolist(), strict=True):
        lk = lib_keys[int(idx_l)]
        if lk in global_excl or (se_bag_excl_key is not None and lk == se_bag_excl_key):
            continue
        if lk in se_row_map:
            continue
        li = int(idx_l)
        lrow = pick_lib_row(
            lk,
            neg_only=neg_only,
            forbidden_libs=None,
            default_pos=int(lib_pos_rows[li]),
            default_neg=int(lib_neg_rows[li]),
            default_rep=int(lib_rep_rows[li]),
            row_canon_lib=row_canon_lib,
            valid_row_mask=valid_row_mask,
            key_lib_rows=key_lib_rows,
        )
        if lrow < 0:
            continue
        se_k.append(lk)
        se_s.append(float(sv))
        se_row_map[lk] = lrow
        if len(se_k) >= se_top:
            break

    fl_k: list[str] = []
    fl_s: list[float] = []
    fl_row_map: dict[str, int] = {}
    for fk, fs in zip(fl_keys, fl_sims, strict=True):
        if fk in global_excl or fk in fl_row_map or fk not in key_to_idx:
            continue
        li = key_to_idx[fk]
        is_same_mol = se_bag_excl_key is not None and fk == se_bag_excl_key
        lrow = se_row_map.get(fk, -1) if not is_same_mol else -1
        if lrow < 0:
            lrow = pick_lib_row(
                fk,
                neg_only=neg_only,
                forbidden_libs=forbidden_libs if is_same_mol else None,
                default_pos=int(lib_pos_rows[li]),
                default_neg=int(lib_neg_rows[li]),
                default_rep=int(lib_rep_rows[li]),
                row_canon_lib=row_canon_lib,
                valid_row_mask=valid_row_mask,
                key_lib_rows=key_lib_rows,
            )
        if lrow < 0:
            continue
        fl_k.append(fk)
        fl_s.append(float(fs))
        fl_row_map[fk] = lrow
        if len(fl_k) >= fl_top:
            break

    scores: dict[str, float] = {}
    for r, (k, s) in enumerate(zip(se_k, se_s, strict=True)):
        scores[k] = scores.get(k, 0.0) + 1.0 / (rrf_k + r + 1.0) + 0.15 * max(0.0, s)
    for r, (k, s) in enumerate(zip(fl_k, fl_s, strict=True)):
        scores[k] = scores.get(k, 0.0) + 1.0 / (rrf_k + r + 1.0) + 0.15 * max(0.0, s)

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:out_top]
    se_set = set(se_k)
    fl_set = set(fl_k)
    out: list[tuple[str, int, float, str]] = []
    counts = {"se_only": 0, "fl_only": 0, "both": 0}
    for k, sc in ranked:
        lrow = se_row_map[k] if k in se_row_map else fl_row_map[k]
        sim_val = float(min(0.999, max(1e-4, sc * 2.0)))
        in_se = k in se_set
        in_fl = k in fl_set
        src = "both" if (in_se and in_fl) else ("se_only" if in_se else "fl_only")
        counts[src] += 1
        out.append((k, lrow, sim_val, src))
    return out, counts


# ---------------------------------------------------------------------------
# Parallel sharded iso-rag-sidecar-v3 worker (bit-exact with library_pack.py)
# ---------------------------------------------------------------------------

_W_CTX: dict = {}


def _init_pack_worker(
    query_store_dir: str,
    ref_store_dir: str,
    spectra_dir: str,
    width: int,
    peak_width: int,
) -> None:
    _W_CTX["q_store"] = SpectrumStore(Path(query_store_dir))
    _W_CTX["r_store"] = SpectrumStore(Path(ref_store_dir))
    _W_CTX["packed"] = PackedSpectra.load(Path(spectra_dir))
    _W_CTX["width"] = int(width)
    _W_CTX["peak_width"] = int(peak_width)

    r_store = _W_CTX["r_store"]

    @lru_cache(maxsize=65536)
    def _donor_scan(row: int):
        name, ion = _scan_to_ion(r_store, row)
        peak = _clean(*r_store.peaks(row), ion.mz)
        return name, prepare_reference(peak[:, 0], np.sqrt(peak[:, 1]), ion)

    _W_CTX["donor_scan"] = _donor_scan


@lru_cache(maxsize=65536)
def _cached_formula(text: str) -> np.ndarray:
    counts = parse_formula(text)
    if not counts or not 0 < sum(counts.values()) < (1 << 15) or any(n <= 0 for n in counts.values()):
        raise ValueError(f"unsupported elemental counts: {text!r}")
    return formula_vector(counts)


def _pack_chunk(task: tuple) -> dict:
    """Pack one contiguous chunk of bags into native LibrarySidecar v3 arrays."""
    (
        bag_ids_chunk,
        bag_spectra_chunk,
        cand_bag_offsets,
        cand_rows_chunk,
        cand_keys_chunk,
        cand_smiles_idx_chunk,
        cand_formula_chunk,
        donor_bag_offsets,
        donor_lib_rows,
        donor_keys,
        donor_smiles_idx,
        donor_formulas,
        donor_exact,
        donor_sims,
        fp_table,
    ) = task

    q_store: SpectrumStore = _W_CTX["q_store"]
    packed: PackedSpectra = _W_CTX["packed"]
    donor_scan = _W_CTX["donor_scan"]
    width: int = _W_CTX["width"]
    peak_width: int = _W_CTX["peak_width"]

    B = len(bag_ids_chunk)
    C = len(cand_rows_chunk)
    donor_a = np.zeros((B, width, DONOR_FEATURES), np.float32)
    donor_present = np.zeros((B, width), bool)
    flash_entropy = np.zeros((B, width), np.float32)
    pair_a = np.zeros((C, width, PAIR_FEATURES), np.float32)
    same_key = np.zeros((C, width), bool)
    same_metric_key = np.zeros((C, width), bool)

    scan_keys: list[tuple[int, int]] = []
    scan_sizes: list[int] = []
    peak_keys: list[np.ndarray] = []
    peak_a: list[np.ndarray] = []
    peak_valid: list[np.ndarray] = []
    direct_a: list[np.ndarray] = []

    for b in range(B):
        bag = int(bag_ids_chunk[b])
        c0, c1 = int(cand_bag_offsets[b]), int(cand_bag_offsets[b + 1])
        if c0 == c1:
            continue
        d0, d1 = int(donor_bag_offsets[b]), int(donor_bag_offsets[b + 1])
        rc = d1 - d0
        if rc > 0:
            fp_c = fp_table[cand_smiles_idx_chunk[c0:c1]]
            fp_d = fp_table[donor_smiles_idx[d0:d1]]
            c_counts = np.stack([_cached_formula(f) for f in cand_formula_chunk[c0:c1]])
            d_counts = np.stack([_cached_formula(f) for f in donor_formulas[d0:d1]])
            pair_a[c0:c1, :rc, 0] = tanimoto(fp_c, fp_d)
            pair_a[c0:c1, :rc, 1:] = c_counts[:, None] - d_counts[None, :]
            d_keys_b = donor_keys[d0:d1]
            d_ex_b = donor_exact[d0:d1]
            eq_mk = cand_keys_chunk[c0:c1, None] == d_keys_b[None, :]
            same_metric_key[c0:c1, :rc] = eq_mk
            same_key[c0:c1, :rc] = eq_mk & d_ex_b[None, :]

        best = [(-1.0, -1.0, -1)] * rc
        q_rows = sorted(bag_spectra_chunk[b])
        d_lrows = donor_lib_rows[d0:d1]
        for q in q_rows:
            qm, qw = _scan_peaks(packed, int(q))
            scan_keys.append((bag, int(q)))
            scan_sizes.append(len(qm))
            if rc == 0 or len(qm) == 0:
                continue
            q_name, q_ion = _scan_to_ion(q_store, int(q))
            query = prepare_reference(qm, qw, q_ion)
            p = np.zeros((len(qm), peak_width, PEAK_FEATURES), np.float16)
            v = np.zeros((len(qm), peak_width), bool)
            dmasks = np.zeros_like(v)
            for r in range(rc):
                d_name, donor = donor_scan(int(d_lrows[r]))
                if r < peak_width:
                    alignment = align_prepared_reference(query, donor)
                    p[:, r], v[:, r], dmasks[:, r] = alignment.peak, alignment.valid, alignment.direct
                    cosine, modified, matching = alignment.cosine, alignment.modified_cosine, alignment.matched_ions
                    present = bool(v[:, r].any())
                else:
                    cosine, modified, matching = reference_cosines(query, donor)
                    present = bool(matching > 0)
                anchor = (modified, cosine, matching)
                if present and anchor > best[r]:
                    best[r] = anchor
                    donor_present[b, r] = True
                    donor_a[b, r] = (
                        cosine,
                        modified,
                        np.log1p(matching) / 5.0,
                        (q_ion.mz - donor.ion.mz) / 100.0,
                        q_name == d_name,
                        0.0,
                    )
            keep = np.flatnonzero(v.any(axis=1))
            if len(keep):
                peak_keys.append(np.column_stack((np.full(len(keep), bag, dtype=np.int64), np.full(len(keep), int(q), dtype=np.int64), keep.astype(np.int64))))
                peak_a.append(p[keep])
                peak_valid.append(v[keep])
                direct_a.append(dmasks[keep])

        if rc > 0:
            sims_b = np.clip(donor_sims[d0:d1], 0.0, 1.0)
            flash_entropy[b, :rc] = np.where(donor_present[b, :rc], sims_b, 0.0)

    def _cat(vals, shape, dtype):
        return np.concatenate(vals, axis=0) if vals else np.zeros(shape, dtype=dtype)

    return {
        "donor": donor_a,
        "donor_present": donor_present,
        "flash_entropy": flash_entropy,
        "pair": pair_a,
        "same_key": same_key,
        "same_metric_key": same_metric_key,
        "scan_keys": np.asarray(scan_keys, dtype=np.int64).reshape(-1, 2),
        "scan_sizes": np.asarray(scan_sizes, dtype=np.int32),
        "peak_keys": _cat(peak_keys, (0, 3), np.int64),
        "peak": _cat(peak_a, (0, peak_width, PEAK_FEATURES), np.float16),
        "peak_valid": _cat(peak_valid, (0, peak_width), bool),
        "direct": _cat(direct_a, (0, peak_width), bool),
    }


def build_sidecar_v3_parallel(
    bags: pl.DataFrame,
    candidates: pl.DataFrame,
    drawings: pl.DataFrame,
    donors: pl.DataFrame,
    ref_struct: pl.DataFrame,
    query_store_dir: Path,
    ref_store_dir: Path,
    spectra_dir: Path,
    *,
    width: int = DONOR_WIDTH,
    peak_width: int = PEAK_WIDTH,
    workers: int = 8,
) -> LibrarySidecar:
    """Parallel sharded `iso-rag-sidecar-v3` packer producing bit-exact `LibrarySidecar` arrays."""
    bags_s = bags.select(pl.col("bag_id").cast(pl.Int64), pl.col("spectra").cast(pl.List(pl.Int64))).sort("bag_id")
    cands_s = (
        candidates.select(
            pl.col("bag_id").cast(pl.Int64),
            pl.col("row").cast(pl.Int64),
            pl.col("key").cast(pl.String),
            pl.col("formula").cast(pl.String),
        )
        .unique(["bag_id", "row"], keep="first")
        .sort("bag_id", "row")
        .join(drawings.select(pl.col("row").cast(pl.Int64), pl.col("smiles").cast(pl.String)), on="row", how="left", validate="m:1", maintain_order="left")
    )
    if cands_s["smiles"].null_count():
        raise ValueError("Missing candidate SMILES in drawings.parquet")

    # Verify PackedSpectra binding once in parent
    q_store = SpectrumStore(query_store_dir)
    packed = PackedSpectra.load(spectra_dir)
    bearing = pl.col("bag_id").is_in(cands_s["bag_id"].unique().implode())
    readable = bags_s.filter(bearing)["spectra"].explode(empty_as_null=False).unique().sort()
    _check_spectra(packed, q_store, readable.to_numpy())
    del q_store, packed

    donors_s = (
        donors.select(
            pl.col("bag_id").cast(pl.Int64),
            pl.col("lib_row").cast(pl.Int64),
            pl.col("key").cast(pl.String),
            pl.col("formula").cast(pl.String),
            pl.col("rank").cast(pl.Int64),
            pl.col("exact_eligible").cast(pl.Boolean),
            pl.col("sim").cast(pl.Float32),
            pl.col("smiles").cast(pl.String),
        )
        .sort("bag_id", "rank", "lib_row")
    )
    if donors_s.filter((pl.col("rank") >= peak_width) & pl.col("exact_eligible")).height:
        raise ValueError("donor-only tail slots cannot authorize exact-key evidence")

    # Precompute packed Morgan fingerprints ONCE across all unique candidate + donor SMILES
    uniq_smis_s = pl.concat([cands_s["smiles"], donors_s["smiles"]]).unique().sort()
    uniq_smis = uniq_smis_s.to_list()
    smi_to_idx = {s: i for i, s in enumerate(uniq_smis)}
    mc = morgan_cache()
    m_rows = mc.rows(uniq_smis_s, workers=workers)
    if (m_rows < 0).any():
        bad = int((m_rows < 0).sum())
        raise ValueError(f"{bad} SMILES missing from Morgan cache")
    m_index, _, m_offsets = mc.arrays()
    fp_table = pack_morgan(m_index, m_offsets, m_rows)

    bag_ids_np = bags_s["bag_id"].to_numpy().astype(np.int64)
    bag_spectra_list = bags_s["spectra"].to_list()
    B = len(bag_ids_np)

    # CSR offsets for candidates and donors aligned with sorted `bag_ids_np`
    c_bids = cands_s["bag_id"].to_numpy().astype(np.int64)
    c_bpos = np.searchsorted(bag_ids_np, c_bids)
    c_counts = np.bincount(c_bpos, minlength=B)
    c_off = np.r_[0, np.cumsum(c_counts)].astype(np.int64)

    d_bids = donors_s["bag_id"].to_numpy().astype(np.int64)
    d_bpos = np.searchsorted(bag_ids_np, d_bids) if len(d_bids) else np.zeros(0, dtype=np.int64)
    d_counts = np.bincount(d_bpos, minlength=B)
    d_off = np.r_[0, np.cumsum(d_counts)].astype(np.int64)

    c_rows_np = cands_s["row"].to_numpy().astype(np.int64)
    c_keys_np = np.asarray(cands_s["key"].to_list(), dtype=object)
    c_sidx_np = np.asarray([smi_to_idx[s] for s in cands_s["smiles"].to_list()], dtype=np.int32)
    c_fmls_list = cands_s["formula"].to_list()

    d_lrows_np = donors_s["lib_row"].to_numpy().astype(np.int64)
    d_keys_np = np.asarray(donors_s["key"].to_list(), dtype=object)
    d_sidx_np = np.asarray([smi_to_idx[s] for s in donors_s["smiles"].to_list()], dtype=np.int32)
    d_fmls_list = donors_s["formula"].to_list()
    d_ex_np = donors_s["exact_eligible"].to_numpy().astype(bool)
    d_sims_np = donors_s["sim"].to_numpy().astype(np.float32)

    n_workers = max(1, min(workers, B))
    n_chunks = min(B, max(n_workers * 4, 1)) if B >= 64 else 1
    edges = np.linspace(0, B, n_chunks + 1, dtype=np.int64)
    tasks = []
    for k in range(n_chunks):
        b0, b1 = int(edges[k]), int(edges[k + 1])
        if b0 == b1:
            continue
        cs0, cs1 = int(c_off[b0]), int(c_off[b1])
        ds0, ds1 = int(d_off[b0]), int(d_off[b1])
        # Slice only fingerprints referenced in this chunk to minimize IPC size
        used_fp_idx = np.unique(np.concatenate([c_sidx_np[cs0:cs1], d_sidx_np[ds0:ds1]]))
        remap = np.empty(len(uniq_smis), dtype=np.int32)
        remap[used_fp_idx] = np.arange(len(used_fp_idx), dtype=np.int32)
        tasks.append(
            (
                bag_ids_np[b0:b1],
                bag_spectra_list[b0:b1],
                c_off[b0 : b1 + 1] - cs0,
                c_rows_np[cs0:cs1],
                c_keys_np[cs0:cs1],
                remap[c_sidx_np[cs0:cs1]],
                c_fmls_list[cs0:cs1],
                d_off[b0 : b1 + 1] - ds0,
                d_lrows_np[ds0:ds1],
                d_keys_np[ds0:ds1],
                remap[d_sidx_np[ds0:ds1]],
                d_fmls_list[ds0:ds1],
                d_ex_np[ds0:ds1],
                d_sims_np[ds0:ds1],
                fp_table[used_fp_idx],
            )
        )

    if n_workers == 1 or len(tasks) == 1:
        _init_pack_worker(str(query_store_dir), str(ref_store_dir), str(spectra_dir), width, peak_width)
        parts = [_pack_chunk(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_pack_worker,
            initargs=(str(query_store_dir), str(ref_store_dir), str(spectra_dir), width, peak_width),
        ) as ex:
            parts = list(ex.map(_pack_chunk, tasks))

    def _concat(name: str, empty_shape: tuple[int, ...], dtype) -> np.ndarray:
        arrs = [p[name] for p in parts if len(p[name]) > 0]
        return np.ascontiguousarray(np.concatenate(arrs, axis=0), dtype=dtype) if arrs else np.zeros(empty_shape, dtype=dtype)

    cand_keys = np.ascontiguousarray(np.column_stack((c_bids, c_rows_np)), dtype=np.int64)
    return LibrarySidecar(
        bag_ids=np.ascontiguousarray(bag_ids_np, dtype=np.int64),
        donor=_concat("donor", (0, width, DONOR_FEATURES), np.float32),
        candidate_keys=cand_keys,
        pair=_concat("pair", (0, width, PAIR_FEATURES), np.float32),
        same_key=_concat("same_key", (0, width), bool),
        scan_keys=_concat("scan_keys", (0, 2), np.int64),
        scan_sizes=_concat("scan_sizes", (0,), np.int32),
        peak_keys=_concat("peak_keys", (0, 3), np.int64),
        peak=_concat("peak", (0, peak_width, PEAK_FEATURES), np.float16),
        peak_valid=_concat("peak_valid", (0, peak_width), bool),
        direct=_concat("direct", (0, peak_width), bool),
        donor_present=_concat("donor_present", (0, width), bool),
        flash_entropy=_concat("flash_entropy", (0, width), np.float32),
        same_metric_key=_concat("same_metric_key", (0, width), bool),
    )


def write_sidecar_v3(
    out_dir: Path,
    sidecar: LibrarySidecar,
    bags_dir: Path,
    spectra_dir: Path,
    graph_dir: Path,
    extra_meta: dict,
) -> dict:
    """Persist `iso-rag-sidecar-v3` with exact input digests matching `LibrarySidecar.open`."""
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        raise FileExistsError(out_dir)

    binding: dict = {
        "bags.parquet": receipt.file_digest(bags_dir / "bags.parquet"),
        "lists_s3.parquet": receipt.file_digest(bags_dir / "lists_s3.parquet"),
        "graph/packed.json": receipt.file_digest(graph_dir / "packed.json"),
    }
    for name in SPECTRA_INPUTS:
        binding[f"spectra/{name}"] = receipt.file_digest(spectra_dir / name)
    if (spectra_dir / "packed.json").is_file():
        binding["spectra/packed.json"] = receipt.file_digest(spectra_dir / "packed.json")
    binding["sev2_union"] = extra_meta

    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=".stage-sev2-") as tmp:
        stage = Path(tmp) / "sidecar"
        stage.mkdir()
        outputs: dict = {}
        for f in fields(LibrarySidecar):
            arr = getattr(sidecar, f.name)
            if arr is None:
                continue
            fp = stage / f"{f.name}.npy"
            np.save(fp, arr, allow_pickle=False)
            outputs[fp.name] = receipt.file_digest(fp)
        manifest = {
            "format": "iso-rag-sidecar-v3",
            "width": int(sidecar.donor.shape[1]),
            "peak_width": int(sidecar.peak.shape[1]),
            "inputs": binding,
            "outputs": outputs,
            "source": receipt.source_digests(),
            "versions": receipt.versions(),
        }
        receipt.write(stage / "manifest.json", manifest)
        stage.rename(out_dir)
    return manifest


def pure_analog_donor_quality(
    donors_df: pl.DataFrame,
    truth_bags: pl.DataFrame,
    key_to_smiles: dict[str, str],
    workers: int,
) -> dict:
    """Compute pure-analog (`donor_key != truth_key`) `mean_max_tan`, `T70`, `T85` over top-25 donors."""
    tb = truth_bags.select(pl.col("bag_id").cast(pl.Int64), pl.col("truth_key").cast(pl.String)).filter(
        pl.col("truth_key").is_not_null() & (pl.col("truth_key").str.len_bytes() == 14)
    )
    t_rows = [(int(b), str(tk), key_to_smiles.get(str(tk), "")) for b, tk in tb.iter_rows()]
    t_rows = [(b, tk, smi) for b, tk, smi in t_rows if smi]
    if not t_rows:
        return {"n_bags": 0, "mean_max_tan": 0.0, "t70_pct": 0.0, "t85_pct": 0.0}

    d_by_bag: dict[int, list[tuple[str, str]]] = {}
    for b, dk, dsmi in donors_df.select(
        pl.col("bag_id").cast(pl.Int64), pl.col("key").cast(pl.String), pl.col("smiles").cast(pl.String)
    ).iter_rows():
        d_by_bag.setdefault(int(b), []).append((str(dk), str(dsmi)))

    all_smis = sorted({smi for _, _, smi in t_rows} | {dsmi for lst in d_by_bag.values() for _, dsmi in lst if dsmi})
    mc = morgan_cache()
    m_rows = mc.rows(pl.Series("smiles", all_smis, dtype=pl.String), workers=workers)
    valid_mask = m_rows >= 0
    valid_smis = [s for s, ok in zip(all_smis, valid_mask, strict=True) if ok]
    m_index, _, m_offsets = mc.arrays()
    fps = pack_morgan(m_index, m_offsets, m_rows[valid_mask])
    smi_fp = {s: fps[i] for i, s in enumerate(valid_smis)}

    max_tans: list[float] = []
    t70 = 0
    t85 = 0
    for b, tk, tsmi in t_rows:
        tfp = smi_fp.get(tsmi)
        if tfp is None:
            continue
        dlst = [smi_fp[dsmi] for dk, dsmi in d_by_bag.get(b, []) if dk != tk and dsmi in smi_fp]
        if not dlst:
            max_tans.append(0.0)
            continue
        mt = float(tanimoto(tfp[None, :], np.stack(dlst, axis=0))[0].max())
        max_tans.append(mt)
        if mt >= 0.70:
            t70 += 1
        if mt >= 0.85:
            t85 += 1
    n = max(1, len(max_tans))
    return {
        "n_bags": len(max_tans),
        "mean_max_tan": round(float(np.mean(max_tans)), 4),
        "t70_pct": round(100.0 * t70 / n, 2),
        "t85_pct": round(100.0 * t85 / n, 2),
    }


def cmd_ann(args: argparse.Namespace) -> None:
    """GPU stage (~25s): encode unique query bags and save top-`overfetch` SpecEmbed-v2 ANN hits."""
    import torch

    from casmi.analogs_embed import (
        encode_query_bags_specembed,
        load_specembed_checkpoint,
        search_specembed_ann,
    )

    t0 = time.monotonic()
    data_root = check_unsealed(args.data_root.resolve())
    se_ckpt = check_unsealed(args.specembed_ckpt.resolve())
    se_idx_dir = check_unsealed(args.specembed_index_dir.resolve())
    out_dir = args.ann_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model, model_meta = load_specembed_checkpoint(se_ckpt, device)
    emb_mm = np.load(se_idx_dir / "embeddings.npy", mmap_mode="r")
    search_dtype = torch.float16 if device.type == "cuda" else torch.float32
    z_lib = torch.from_numpy(np.array(emb_mm, dtype=np.float16, copy=True)).to(device=device, dtype=search_dtype)

    specs = panel_specs(data_root)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    summary: dict = {"device": str(device), "model": model_meta, "overfetch": int(args.overfetch), "splits": {}}

    with usage.Scope() as scope:
        for name in splits:
            t1 = time.monotonic()
            sp = specs[name]
            q_store = SpectrumStore(check_unsealed(sp.query_store_dir))
            bags = pl.read_parquet(check_unsealed(sp.bags_dir / "bags.parquet"), columns=["bag_id", "spectra"]).sort("bag_id")
            bag_ids = bags["bag_id"].cast(pl.Int64).to_numpy()
            spectra_lists = [sorted(int(x) for x in s if x is not None) for s in bags["spectra"].to_list()]

            # Deduplicate identical spectra bags so duplicate variants get bit-exact identical ANN rows
            uniq_map: dict[tuple[int, ...], int] = {}
            uniq_spectra: list[list[int]] = []
            bag_to_uniq = np.empty(len(bag_ids), dtype=np.int32)
            for i, sl in enumerate(spectra_lists):
                key_t = tuple(sl)
                uid = uniq_map.get(key_t)
                if uid is None:
                    uid = len(uniq_spectra)
                    uniq_map[key_t] = uid
                    uniq_spectra.append(sl)
                bag_to_uniq[i] = uid

            uniq_df = pl.DataFrame(
                {
                    "qid": pl.Series(np.arange(len(uniq_spectra), dtype=np.int64), dtype=pl.Int64),
                    "spectra": pl.Series(uniq_spectra, dtype=pl.List(pl.Int64)),
                }
            )
            z_q, _, q_is_neg_only = encode_query_bags_specembed(
                model, uniq_df, q_store, device, use_fp16=(device.type == "cuda")
            )
            se_idx, se_sims = search_specembed_ann(
                z_q.to(device=device, dtype=search_dtype), z_lib, top_k=int(args.overfetch)
            )
            np.savez_compressed(
                out_dir / f"{name}.npz",
                bag_ids=bag_ids,
                bag_to_uniq=bag_to_uniq,
                q_is_neg_only=q_is_neg_only.astype(np.bool_),
                se_idx=se_idx.astype(np.int32),
                se_sims=se_sims.astype(np.float16),
            )
            dt = round(time.monotonic() - t1, 2)
            summary["splits"][name] = {
                "bags": int(len(bag_ids)),
                "unique_spectra_bags": int(len(uniq_spectra)),
                "wall_s": dt,
            }
            print(f"[ann] {name}: bags={len(bag_ids):,} (uniq={len(uniq_spectra):,}) in {dt}s", flush=True)
            del z_q, se_idx, se_sims, q_store

    peak_vram_gib = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    summary["peak_vram_gib"] = peak_vram_gib
    summary["wall_s"] = round(time.monotonic() - t0, 2)
    summary["usage"] = scope.report()
    (out_dir / "ann_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[ann] done in {summary['wall_s']}s, peak VRAM {peak_vram_gib} GiB, usage={summary['usage']}", flush=True)


def cmd_pack(args: argparse.Namespace) -> None:
    """CPU stage: V4-clean RRF merge, `quarantine_donors`, parallel `iso-rag-sidecar-v3` pack & quality audit."""
    t0 = time.monotonic()
    workers = compile_cache.pool_size(args.workers)
    data_root = check_unsealed(args.data_root.resolve())
    lib_dir = check_unsealed(args.library_dir.resolve())
    se_idx_dir = check_unsealed(args.specembed_index_dir.resolve())
    ann_dir = args.ann_dir.resolve()
    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    v4_blocked = set(
        pl.read_parquet(
            check_unsealed(data_root / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"),
            columns=["metric_key"],
        )["metric_key"].to_list()
    )
    h2_drop_keys: set[str] = set()
    h2_embargo_rec: dict | None = None
    if bool(getattr(args, "h2_embargo_filter", False)):
        from casmi.specuni.expanded_data import load_h2_embargo_keys

        h2_fs, h2_embargo_rec = load_h2_embargo_keys(data_root.parent)
        h2_drop_keys = set(h2_fs)
        print(
            f"[pack] opaque-H2 donor embargo ACTIVE: {len(h2_drop_keys):,} blocked keys "
            f"(mask_sha={h2_embargo_rec['h2_embargo_mask_sha256'][:16]})",
            flush=True,
        )
    ref_store = SpectrumStore(lib_dir / "spectra_store")
    ref_struct = pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "key", "smiles", "formula"])
    keys_df = pl.read_parquet(se_idx_dir / "keys.parquet")

    # Pre-verify Morgan cache parseability for all library_open_v2 cached keys ONCE
    all_lib_smis_s = ref_struct.join(keys_df.select("mol_id"), on="mol_id", how="semi")["smiles"].unique()
    all_lib_smis = all_lib_smis_s.to_list()
    mc = morgan_cache()
    m_rows = mc.rows(all_lib_smis_s, workers=workers)
    valid_smiles = {s for s, r in zip(all_lib_smis, m_rows, strict=True) if r >= 0}
    n_bad_smi = len(all_lib_smis) - len(valid_smiles)
    print(f"[pack] library_open_v2 valid Morgan SMILES: {len(valid_smiles):,}/{len(all_lib_smis):,} (filtered {n_bad_smi})", flush=True)

    adduct_ok = build_valid_adduct_mask(ref_store)
    aids = ref_store.adduct_id
    pmz = ref_store.precursor_mz
    valid_row_mask = (
        ref_store.high_res
        & (aids >= 0)
        & np.where(aids >= 0, adduct_ok[np.clip(aids, 0, len(adduct_ok) - 1)], False)
        & np.isfinite(pmz)
        & (pmz > 0.0)
    )
    key_meta, key_lib_rows, row_canon_lib = build_lib_key_row_index(ref_store, ref_struct, keys_df, valid_smiles)
    lib_keys = keys_df["key"].to_list()
    lib_pos_rows = keys_df["pos_lib_row"].to_numpy().astype(np.int64)
    lib_neg_rows = keys_df["neg_lib_row"].to_numpy().astype(np.int64)
    lib_rep_rows = keys_df["rep_lib_row"].to_numpy().astype(np.int64)
    key_to_idx = {k: i for i, k in enumerate(lib_keys) if k in key_meta}

    # Build key -> smiles lookup (library_open_v2 + corpus + old library + H1/NP500 owners for truth/flash quality audit)
    key_to_smiles: dict[str, str] = {k: meta[1] for k, meta in key_meta.items()}
    for extra_st in (data_root / "library/structures.parquet", data_root / "corpus/structures.parquet"):
        if extra_st.is_file():
            edf = pl.read_parquet(extra_st, columns=["key", "smiles"]).unique("key")
            for k, smi in edf.iter_rows():
                if k and smi and k not in key_to_smiles:
                    key_to_smiles[str(k)] = str(smi)
    # Include H1 & NP500 truth_smiles from eval bags so pure-analog quality audit covers 100% of H1 (154q) & NP500 (500q)
    for ev_bags_p in (
        data_root / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet",
        data_root / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet",
    ):
        if ev_bags_p.is_file():
            sch = pl.read_parquet_schema(ev_bags_p)
            if "truth_key" in sch and "truth_smiles" in sch:
                for k, smi in pl.read_parquet(ev_bags_p, columns=["truth_key", "truth_smiles"]).unique("truth_key").iter_rows():
                    if k and smi and str(k) not in key_to_smiles:
                        key_to_smiles[str(k)] = str(smi)

    specs = panel_specs(data_root)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    report: dict = {
        "workers": workers,
        "v4_blocked_keys": len(v4_blocked),
        "library_dir": str(lib_dir),
        "specembed_index_dir": str(se_idx_dir),
        "splits": {},
    }

    with usage.Scope() as scope:
        for name in splits:
            t_sp = time.monotonic()
            sp = specs[name]
            out_dir = out_root / name
            if out_dir.exists() and not args.overwrite:
                print(f"[pack] {name}: already exists at {out_dir}, skipping", flush=True)
                continue

            q_store = SpectrumStore(check_unsealed(sp.query_store_dir))
            q_canon_lib = q_store.meta["lib"].replace(LIB_ALIASES).fill_null("").to_numpy()
            bags_df = pl.read_parquet(check_unsealed(sp.bags_dir / "bags.parquet"), columns=["bag_id", "spectra"]).sort("bag_id")
            cands_df = pl.read_parquet(check_unsealed(sp.bags_dir / "lists_s3.parquet"), columns=["bag_id", "row", "key", "formula"])
            drawings_df = pl.read_parquet(check_unsealed(sp.drawings_path), columns=["row", "smiles"])

            # Load truth_key mapping for V4 embargo + pure-analog donor quality audit
            truth_df = pl.read_parquet(check_unsealed(sp.truth_bags_path))
            if "variant" in truth_df.columns:
                truth_primary = truth_df.filter(pl.col("variant") == "primary")
            else:
                truth_primary = truth_df
            if name == "s3_fit":
                truth_primary = truth_primary.filter(pl.col("split") == "fit")
                blk_p = data_root / "tmp/iso_rag_20261125/v4-flash-sidecars/blocked-fit-bags.parquet"
                if blk_p.is_file():
                    blk = pl.read_parquet(blk_p)["bag_id"].implode()
                    truth_primary = truth_primary.filter(~pl.col("bag_id").is_in(blk))
            bag_truth_map = {
                int(b): str(tk)
                for b, tk in truth_df.select(pl.col("bag_id").cast(pl.Int64), pl.col("truth_key").cast(pl.String)).iter_rows()
                if tk is not None and len(str(tk)) == 14
            }
            panel_truth_keys = set(truth_primary["truth_key"].drop_nulls().to_list())
            base_excl = v4_blocked | h2_drop_keys
            global_excl = (base_excl | panel_truth_keys) if sp.exclude_truth_globally else set(base_excl)

            # Load existing V4-clean FlashHybrid donors grouped by bag_id
            old_flash = pl.read_parquet(check_unsealed(sp.flash_donors_path), columns=["bag_id", "key", "sim"]).with_columns(
                pl.col("bag_id").cast(pl.Int64), pl.col("key").cast(pl.String), pl.col("sim").cast(pl.Float64)
            )
            fl_by_bag: dict[int, tuple[list[str], list[float]]] = {}
            for bt, grp in old_flash.sort(["bag_id", "sim"], descending=[False, True]).group_by("bag_id", maintain_order=True):
                fl_by_bag[int(bt[0])] = (grp["key"].to_list(), [float(x) for x in grp["sim"].to_list()])

            # Load GPU ANN top-128 results
            ann_npz = np.load(ann_dir / f"{name}.npz")
            ann_bids = ann_npz["bag_ids"].astype(np.int64)
            bag_to_uniq = ann_npz["bag_to_uniq"].astype(np.int32)
            q_is_neg_only = ann_npz["q_is_neg_only"].astype(bool)
            se_idx_all = ann_npz["se_idx"]
            se_sims_all = ann_npz["se_sims"].astype(np.float32)
            if not np.array_equal(ann_bids, bags_df["bag_id"].cast(pl.Int64).to_numpy()):
                raise RuntimeError(f"{name}: ANN bag_ids misaligned with bags.parquet")

            spectra_lists = bags_df["spectra"].to_list()
            # Merge per unique spectra bag so duplicate variant bags receive bit-exact identical donors
            uniq_donors: dict[int, list[tuple[str, int, float, str]]] = {}
            src_counts = {"se_only": 0, "fl_only": 0, "both": 0}
            bag_forb_libs: dict[int, set[str]] = {}
            for i, bid in enumerate(ann_bids.tolist()):
                uid = int(bag_to_uniq[i])
                sl = [int(x) for x in spectra_lists[i] if x is not None]
                if sp.exclude_same_lib:
                    flibs = {str(q_canon_lib[r]) for r in sl if 0 <= r < len(q_canon_lib) and str(q_canon_lib[r])}
                    bag_forb_libs[bid] = flibs
                else:
                    flibs = None
                if uid in uniq_donors:
                    continue
                fk, fs = fl_by_bag.get(bid, ([], []))
                se_excl = bag_truth_map.get(bid) if sp.exclude_truth_from_se else None
                merged, cnt = merge_bag_union_donors(
                    se_idx_all[uid],
                    se_sims_all[uid],
                    lib_keys,
                    fk,
                    fs,
                    global_excl=global_excl,
                    se_bag_excl_key=se_excl,
                    neg_only=bool(q_is_neg_only[uid]),
                    forbidden_libs=flibs,
                    key_to_idx=key_to_idx,
                    lib_pos_rows=lib_pos_rows,
                    lib_neg_rows=lib_neg_rows,
                    lib_rep_rows=lib_rep_rows,
                    row_canon_lib=row_canon_lib,
                    valid_row_mask=valid_row_mask,
                    key_lib_rows=key_lib_rows,
                )
                uniq_donors[uid] = merged

            # Strict raw spectral copy quarantine:
            # - Eval splits (w1, np500, h1): global `quarantine_donors` across ALL query scans vs ALL proposed lib_rows.
            # - Training split (s3_fit): per-bag copy-component quarantine using the exact same copy predicate,
            #   so molecule B (bag 2) can still serve as an analog donor for molecule A (bag 1) while bag 1 NEVER
            #   receives any exact/subset/transitive copy of its own query scans!
            t_q = time.monotonic()
            all_q_scans = bags_df["spectra"].explode(empty_as_null=False).drop_nulls().unique().to_numpy().astype(np.int64)
            all_prop_rows = sorted({lrow for lst in uniq_donors.values() for _, lrow, _, _ in lst})
            veto_rows: set[int] = set()
            q_comp_map: dict[int, int] = {}
            r_comp_map: dict[int, int] = {}
            bag_veto_count = 0
            if sp.exclude_truth_globally:
                veto_rows = set(
                    quarantine_donors(q_store, ref_store, all_q_scans, np.asarray(all_prop_rows, dtype=np.int64)).tolist()
                )
            else:
                q_comp_map, r_comp_map = copy_component_maps(
                    q_store, ref_store, all_q_scans, np.asarray(all_prop_rows, dtype=np.int64)
                )
            q_wall_s = round(time.monotonic() - t_q, 2)
            print(
                f"[pack] {name}: merged {len(uniq_donors):,} uniq bags, quarantine done in {q_wall_s}s "
                f"(prospective={len(all_prop_rows):,}, veto={len(veto_rows) if sp.exclude_truth_globally else 'per-bag'})",
                flush=True,
            )

            # Finalize top-25 unique keys per bag after quarantine veto
            d_bids_l: list[int] = []
            d_lrows_l: list[int] = []
            d_keys_l: list[str] = []
            d_fmls_l: list[str] = []
            d_smis_l: list[str] = []
            d_ranks_l: list[int] = []
            d_sims_l: list[float] = []
            d_srcs_l: list[str] = []
            bag_comps_by_bid: dict[int, set[int]] = {}
            for i, bid in enumerate(ann_bids.tolist()):
                uid = int(bag_to_uniq[i])
                if sp.exclude_truth_globally:
                    kept = [item for item in uniq_donors[uid] if item[1] not in veto_rows][:DONOR_WIDTH]
                else:
                    sl = [int(x) for x in spectra_lists[i] if x is not None]
                    b_comps = {q_comp_map[s] for s in sl if s in q_comp_map}
                    bag_comps_by_bid[bid] = b_comps
                    kept = []
                    for item in uniq_donors[uid]:
                        if r_comp_map.get(item[1], -1) in b_comps:
                            bag_veto_count += 1
                            continue
                        kept.append(item)
                        if len(kept) >= DONOR_WIDTH:
                            break
                for rk, (k, lrow, sim_v, src) in enumerate(kept):
                    _mid, smi, fml, _k = key_meta[k]
                    d_bids_l.append(bid)
                    d_lrows_l.append(lrow)
                    d_keys_l.append(k)
                    d_fmls_l.append(fml)
                    d_smis_l.append(smi)
                    d_ranks_l.append(rk)
                    d_sims_l.append(sim_v)
                    d_srcs_l.append(src)
                    src_counts[src] += 1

            donors_df = pl.DataFrame(
                {
                    "bag_id": pl.Series(d_bids_l, dtype=pl.Int64),
                    "lib_row": pl.Series(d_lrows_l, dtype=pl.Int64),
                    "key": pl.Series(d_keys_l, dtype=pl.String),
                    "formula": pl.Series(d_fmls_l, dtype=pl.String),
                    "smiles": pl.Series(d_smis_l, dtype=pl.String),
                    "rank": pl.Series(d_ranks_l, dtype=pl.Int64),
                    "sim": pl.Series(d_sims_l, dtype=pl.Float32),
                    "src": pl.Series(d_srcs_l, dtype=pl.String),
                }
            )

            # Authorize `exact_eligible` ONLY on rank < 4 using `_same_ion` (identical to live_donors)
            exact_arr = np.zeros(donors_df.height, dtype=bool)
            if donors_df.height:
                aligned_mask = (donors_df["rank"] < PEAK_WIDTH).to_numpy()
                aligned_df = (
                    donors_df.filter(pl.col("rank") < PEAK_WIDTH)
                    .rename({"bag_id": "qid"})
                    .join(bags_df.select(pl.col("bag_id").cast(pl.Int64).alias("qid"), "spectra"), on="qid", how="left")
                )
                exact_arr[aligned_mask] = _same_ion(aligned_df, q_store, ref_store)
                if sp.exclude_same_lib:
                    # Enforce full-bag independent canonical library for every exact_eligible slot
                    full_bag_indep = np.fromiter(
                        (
                            str(row_canon_lib[int(lr)]) not in bag_forb_libs.get(int(b), set())
                            for b, lr in donors_df.select("bag_id", "lib_row").iter_rows()
                        ),
                        dtype=bool,
                        count=donors_df.height,
                    )
                    exact_arr &= full_bag_indep
            donors_df = donors_df.with_columns(pl.Series("exact_eligible", exact_arr, dtype=pl.Boolean))

            # HARD V4 ZERO-EXPOSURE INVARIANT VERIFICATION
            n_leak_global = int(donors_df.filter(pl.col("key").is_in(pl.Series(sorted(global_excl), dtype=pl.String).implode())).height)
            if sp.exclude_truth_globally:
                n_leak_veto = int(donors_df.filter(pl.col("lib_row").is_in(pl.Series(sorted(veto_rows), dtype=pl.Int64).implode())).height) if veto_rows else 0
            else:
                n_leak_veto = sum(
                    1
                    for b, lr in donors_df.select("bag_id", "lib_row").iter_rows()
                    if r_comp_map.get(int(lr), -1) in bag_comps_by_bid.get(int(b), set())
                )
            n_leak_samelib = 0
            if sp.exclude_same_lib and donors_df.height:
                # Same-molecule / exact-eligible donors MUST strictly come from an independent canonical library
                for b, k, lr, ex in donors_df.select("bag_id", "key", "lib_row", "exact_eligible").iter_rows():
                    if (ex or bag_truth_map.get(int(b)) == str(k)) and str(row_canon_lib[int(lr)]) in bag_forb_libs.get(int(b), set()):
                        n_leak_samelib += 1
            n_leak_se_self = 0
            if sp.exclude_truth_from_se and donors_df.height:
                for b, k, _src in donors_df.filter(pl.col("src") == "se_only").select("bag_id", "key", "src").iter_rows():
                    if bag_truth_map.get(int(b)) == str(k):
                        n_leak_se_self += 1
            v4_leak_check = n_leak_global + n_leak_veto + n_leak_samelib + n_leak_se_self
            h2_mask_leak_check = (
                int(donors_df.filter(pl.col("key").is_in(pl.Series(sorted(h2_drop_keys), dtype=pl.String).implode())).height)
                if h2_drop_keys
                else None
            )
            if v4_leak_check != 0:
                raise RuntimeError(
                    f"V4 LEAK VIOLATION on {name}: global={n_leak_global}, veto={n_leak_veto}, "
                    f"same_lib={n_leak_samelib}, se_self={n_leak_se_self}"
                )
            if h2_mask_leak_check is not None and h2_mask_leak_check != 0:
                raise RuntimeError(f"H2 EMBARGO LEAK VIOLATION on {name}: h2_mask_leak_check={h2_mask_leak_check}")

            # Pack iso-rag-sidecar-v3 arrays in parallel
            t_pk = time.monotonic()
            sidecar = build_sidecar_v3_parallel(
                bags_df,
                cands_df,
                drawings_df,
                donors_df,
                ref_struct,
                check_unsealed(sp.query_store_dir),
                lib_dir / "spectra_store",
                check_unsealed(sp.spectra_dir),
                width=DONOR_WIDTH,
                peak_width=PEAK_WIDTH,
                workers=workers,
            )
            pack_s = round(time.monotonic() - t_pk, 2)

            if out_dir.exists() and args.overwrite:
                import shutil

                shutil.rmtree(out_dir)

            extra_meta = {
                "split": name,
                "library_dir": str(lib_dir),
                "specembed_index_dir": str(se_idx_dir),
                "v4_leak_check": v4_leak_check,
                "vetoed_rows": len(veto_rows),
                "donor_sources": src_counts,
            }
            if h2_embargo_rec is not None:
                extra_meta["h2_mask_leak_check"] = int(h2_mask_leak_check or 0)
                extra_meta["h2_embargo_mask_sha256"] = h2_embargo_rec["h2_embargo_mask_sha256"]
            write_sidecar_v3(
                out_dir,
                sidecar,
                check_unsealed(sp.bags_dir),
                check_unsealed(sp.spectra_dir),
                check_unsealed(sp.graph_dir),
                extra_meta,
            )
            # Round-trip verification through LibrarySidecar.open
            opened = LibrarySidecar.open(
                out_dir,
                check_unsealed(sp.bags_dir),
                check_unsealed(sp.spectra_dir),
                check_unsealed(sp.graph_dir),
                donor_readout=True,
                flash_analog=True,
            )
            dp = opened.donor_present
            fe = opened.flash_entropy
            fe_pres = fe[dp] if (dp is not None and fe is not None and dp.any()) else np.zeros(1, dtype=np.float32)

            # Pure-analog donor quality vs old 108k Flash donors
            new_qual = pure_analog_donor_quality(donors_df, truth_primary, key_to_smiles, workers)
            old_flash_aug = old_flash.filter(pl.col("bag_id").is_in(truth_primary["bag_id"].cast(pl.Int64).implode())).with_columns(
                pl.col("key").replace_strict(key_to_smiles, default="", return_dtype=pl.String).alias("smiles")
            )
            old_qual = pure_analog_donor_quality(old_flash_aug, truth_primary, key_to_smiles, workers)

            sp_rep = {
                "bags": int(len(opened.bag_ids)),
                "candidates": int(len(opened.candidate_keys)),
                "donor_slots": int(donors_df.height),
                "exact_eligible_slots": int(donors_df["exact_eligible"].sum()),
                "same_key_pairs": int(opened.same_key.sum()),
                "same_metric_key_pairs": int(opened.same_metric_key.sum()) if opened.same_metric_key is not None else 0,
                "donor_present_mean": round(float(dp.sum(axis=1).mean()), 2) if dp is not None else 0.0,
                "flash_entropy_p10_p50_p90": [
                    round(float(np.percentile(fe_pres, 10)), 4),
                    round(float(np.percentile(fe_pres, 50)), 4),
                    round(float(np.percentile(fe_pres, 90)), 4),
                ],
                "donor_sources": src_counts,
                "prospective_lib_rows": len(all_prop_rows),
                "quarantine_vetoed_rows": len(veto_rows) if sp.exclude_truth_globally else bag_veto_count,
                "quarantine_mode": "global" if sp.exclude_truth_globally else "per_bag_component",
                "quarantine_s": q_wall_s,
                "pack_s": pack_s,
                "wall_s": round(time.monotonic() - t_sp, 2),
                "v4_leak_check": v4_leak_check,
                "new_sev2_union_pure_analog": new_qual,
                "old_108k_flash_pure_analog": old_qual,
                "delta_mean_max_tan": round(new_qual["mean_max_tan"] - old_qual["mean_max_tan"], 4),
                "delta_t70_pp": round(new_qual["t70_pct"] - old_qual["t70_pct"], 2),
                "delta_t85_pp": round(new_qual["t85_pct"] - old_qual["t85_pct"], 2),
            }
            report["splits"][name] = sp_rep
            print(
                f"[pack] {name}: v4_leak={v4_leak_check}, veto={len(veto_rows)}, dp={sp_rep['donor_present_mean']}/25, "
                f"mean_max_tan={new_qual['mean_max_tan']:.4f} vs old {old_qual['mean_max_tan']:.4f} ({sp_rep['delta_mean_max_tan']:+.4f}), "
                f"T70={new_qual['t70_pct']:.2f}% vs {old_qual['t70_pct']:.2f}% ({sp_rep['delta_t70_pp']:+.2f}pp), "
                f"src={src_counts}, wall={sp_rep['wall_s']}s",
                flush=True,
            )
            del opened, sidecar, donors_df, q_store
            gc.collect()

    report["total_wall_s"] = round(time.monotonic() - t0, 2)
    report["usage"] = scope.report()
    (out_root / "build_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[pack] ALL DONE in {report['total_wall_s']}s, usage={report['usage']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ann = sub.add_parser("ann")
    p_ann.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data")
    p_ann.add_argument("--specembed-ckpt", type=Path, default=_REPO_ROOT / "runs/analogs/specembed_ann_v2/best.pt")
    p_ann.add_argument("--specembed-index-dir", type=Path, default=_REPO_ROOT / "data/cache/specembed_ann_v2_library_open_v2")
    p_ann.add_argument("--ann-dir", type=Path, required=True)
    p_ann.add_argument("--splits", type=str, default="s3_fit,w1,np500,h1")
    p_ann.add_argument("--overfetch", type=int, default=128)

    p_pk = sub.add_parser("pack")
    p_pk.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data")
    p_pk.add_argument("--library-dir", type=Path, default=_REPO_ROOT / "data/library_open_v2")
    p_pk.add_argument("--specembed-index-dir", type=Path, default=_REPO_ROOT / "data/cache/specembed_ann_v2_library_open_v2")
    p_pk.add_argument("--ann-dir", type=Path, required=True)
    p_pk.add_argument("--out-dir", type=Path, required=True)
    p_pk.add_argument("--splits", type=str, default="s3_fit,w1,np500,h1")
    p_pk.add_argument("--workers", type=int, default=8)
    p_pk.add_argument("--h2-embargo-filter", action="store_true")
    p_pk.add_argument("--overwrite", action="store_true")

    args = ap.parse_args()
    if args.cmd == "ann":
        cmd_ann(args)
    elif args.cmd == "pack":
        cmd_pack(args)


if __name__ == "__main__":
    main()
