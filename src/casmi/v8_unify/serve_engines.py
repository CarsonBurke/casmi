"""Production FP16/BF16-safe live serving engines for the `v8-release` Kaggle 2xT4 stage.

Runs strictly AFTER `v7-fix`'s proven `c2 + A' + F0 + slot_fill` stage on the top-64 union
(`release` U `s2`, ~85 rows/query, preserving BOTH `member=True` and written/generated listed
hypotheses), with zero `pc_sids`, zero library-ID shortcuts, and clean GPU memory reclamation
between engines:
  1. `score_forward_tta_live`: exact shared-trunk `Forward-TTA v1_fast` (`score_bag_unified_tta`,
     mode="fast") + optional zero-FLOP 15ppm `unmatched_sum` (`bilat_log`) on `Forward-v4.0` / `v4.5`.
  2. `score_e2e_tta_live`: `E2E v10.2` with shared-structure `E2E-TTA` (`prod_v1` or `fast_v1`).
  3. `score_treecross_tta_live`: `TreeCross-v7b` with shared-molecule `TreeCross-TTA` + full-bag RAG.
  4. `score_forward_v5_live`: optional `Forward-v5-Physics` (`bilateral_ll`, domain-blind).
  5. `score_ionize_bayes_live`: optional `IonizeBayesNet` (<5s T4 FP16).
"""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES
from casmi.cuda_graph import StaticBatch
from casmi.data.domains import DOMAIN_INDEX
from casmi.e2s.gpumatch import item_table
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP, ForwardConfig, scatter_lse
from casmi.forward.tta import (
    DELTA_PPM_GRID,
    NAN_CE_GRID,
    TTA_DOMAIN_IDS,
    _peak_ll_from_signal,
    _peak_noise_from_cond,
    extract_stepped_components,
    grass_reweight_peak_w,
    peak_level_superposition,
    score_bag_unified_tta,
    single_ce_tensor,
)
from casmi.kernels.match_lik import _edge_op
from casmi.v8_unify import assert_no_forbidden_features

DOM_TO_TTA: dict[int, int] = {
    DOMAIN_INDEX["timstof"]: 0,
    DOMAIN_INDEX["qtof"]: 1,
    DOMAIN_INDEX["orbitrap"]: 2,
    DOMAIN_INDEX["itft"]: 2,
}

FAST_COLS: tuple[str, ...] = (
    "stock",
    "grass_soft_01",
    *(f"ppm_{'m' if p < 0 else 'p'}{abs(int(p))}" for p in DELTA_PPM_GRID if p != 0.0),
    *(f"d{d}_c{c}" for d in range(3) for c in range(7)),
    *(f"step_unif_d{d}" for d in range(3)),
)
FAST_IDX = {name: i for i, name in enumerate(FAST_COLS)}


def select_top64_union(slots: pl.DataFrame, *, k: int = 64) -> pl.DataFrame:
    """Select exact top-`k` union (`release` U `s2`) on listed rows, preserving members & listed hypotheses.

    Returns unique `(qid, ik14)` sorted deterministically.
    """
    assert_no_forbidden_features(slots.columns, context="select-top64-union")
    listed = slots.filter(~pl.col("written")).with_columns(
        pl.col("release").cast(pl.Float64).fill_nan(None),
        pl.col("s2").cast(pl.Float64).fill_nan(None),
    )
    by_rel = (
        listed.sort(["qid", "release", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(k)
        .select("qid", "ik14")
    )
    by_s2 = (
        listed.sort(["qid", "s2", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(k)
        .select("qid", "ik14")
    )
    return pl.concat([by_rel, by_s2]).unique(["qid", "ik14"]).sort("qid", "ik14")


def chunk_e2e_slate(
    cands_df: pl.DataFrame,
    *,
    max_chunk: int = 64,
    anchor: int = 16,
) -> list[pl.DataFrame]:
    """Split a candidate slate into anchored chunks of at most ``max_chunk`` candidates per query.

    Guarantees `E2E-TTA` never receives more than ``max_chunk`` candidates in any comparative unit
    (bounding 15 GiB T4 VRAM safely below 12 GiB even on heavy multi-scan bags):
      - Within each query, candidates are ordered deterministically by ``release`` desc, ``s2`` desc,
        ``ik14`` asc (when present) so chunk 0 contains the exact top-``max_chunk`` incumbent roster.
      - Queries with ``K <= max_chunk`` appear only in chunk 0 (exact zero-diff unchunked path).
      - Queries with ``K > max_chunk`` emit overflow chunks ``[0:anchor] + [start:start+step]``
        (``step = max_chunk - anchor``) sharing the top ``anchor`` candidates with chunk 0 so
        per-query logit gauge offsets can be aligned cleanly in :func:`merge_chunked_e2e_scores`.
    """
    if max_chunk < 2:
        raise ValueError(f"max_chunk must be >= 2, got {max_chunk}")
    if not (0 <= anchor < max_chunk):
        raise ValueError(f"anchor must satisfy 0 <= anchor < max_chunk, got anchor={anchor}, max_chunk={max_chunk}")
    if cands_df.is_empty():
        return [cands_df.select("qid", "ik14")]
    if cands_df.select("qid", "ik14").is_duplicated().any():
        raise ValueError("chunk_e2e_slate requires unique (qid, ik14) rows")

    sort_cols: list[str] = ["qid"]
    sort_desc: list[bool] = [False]
    work = cands_df
    if "release" in work.columns:
        work = work.with_columns(pl.col("release").cast(pl.Float64).fill_nan(None).alias("__rel"))
        sort_cols.append("__rel")
        sort_desc.append(True)
    if "s2" in work.columns:
        work = work.with_columns(pl.col("s2").cast(pl.Float64).fill_nan(None).alias("__s2"))
        sort_cols.append("__s2")
        sort_desc.append(True)
    sort_cols.append("ik14")
    sort_desc.append(False)
    ordered = work.sort(sort_cols, descending=sort_desc, nulls_last=True).select("qid", "ik14")

    step = max_chunk - anchor
    buckets: list[list[tuple[object, str]]] = []
    for part in ordered.partition_by("qid", maintain_order=True):
        rows = list(part.iter_rows())
        n = len(rows)
        if not buckets:
            buckets.append([])
        buckets[0].extend(rows[:max_chunk])
        if n > max_chunk:
            anchors = rows[:anchor]
            chunk_idx = 1
            for start in range(max_chunk, n, step):
                while len(buckets) <= chunk_idx:
                    buckets.append([])
                buckets[chunk_idx].extend(anchors)
                buckets[chunk_idx].extend(rows[start : start + step])
                chunk_idx += 1

    schema = ordered.schema
    return [pl.DataFrame(b, schema=schema, orient="row") for b in buckets if b]


def merge_chunked_e2e_scores(
    chunk_dfs: list[pl.DataFrame],
    *,
    score_col: str = "score",
    absent_col: str | None = "p_absent",
) -> pl.DataFrame:
    """Merge anchored ``E2E-TTA`` chunk score tables onto chunk 0's per-query logit gauge.

    - Chunk 0 scores (top-``max_chunk`` per query) are kept bit-for-bit untouched.
    - For chunk ``j >= 1``, each query's overflow candidates are shifted by
      ``median(chunk0_score[anchors] - chunkj_score[anchors])`` over shared finite anchor keys,
      and inherit chunk 0's ``absent_col`` probability when present.
    """
    if not chunk_dfs:
        raise ValueError("merge_chunked_e2e_scores requires at least one chunk DataFrame")
    if len(chunk_dfs) == 1:
        return chunk_dfs[0]

    has_absent = absent_col is not None and absent_col in chunk_dfs[0].columns
    keep_cols = ["qid", "ik14", score_col] + ([absent_col] if has_absent else [])
    base = chunk_dfs[0].select(keep_cols).with_columns(pl.col(score_col).cast(pl.Float64))
    if has_absent and absent_col is not None:
        base = base.with_columns(pl.col(absent_col).cast(pl.Float64))
    if base.select("qid", "ik14").is_duplicated().any():
        raise ValueError("chunk 0 has duplicate (qid, ik14) rows")

    q_absent: dict[object, float] = {}
    if has_absent and absent_col is not None:
        for q, pa in base.group_by("qid").agg(pl.col(absent_col).first()).iter_rows():
            q_absent[q] = float(pa) if pa is not None else float("nan")

    # Lookup map of chunk-0 anchor scores per (qid, ik14)
    base_scores: dict[tuple[object, str], float] = {
        (q, ik): (float(sc) if sc is not None else float("nan"))
        for q, ik, sc in base.select("qid", "ik14", score_col).iter_rows()
    }
    seen_keys: set[tuple[object, str]] = set(base_scores.keys())

    extra_rows: list[tuple] = []
    for cdf in chunk_dfs[1:]:
        sub = cdf.select("qid", "ik14", pl.col(score_col).cast(pl.Float64))
        for part in sub.partition_by("qid", maintain_order=True):
            q = part["qid"][0]
            diffs: list[float] = []
            overflow: list[tuple[str, float]] = []
            for _, ik, sc in part.iter_rows():
                key = (q, ik)
                sc_f = float(sc) if sc is not None else float("nan")
                if key in base_scores:
                    b_sc = base_scores[key]
                    if math.isfinite(b_sc) and math.isfinite(sc_f):
                        diffs.append(b_sc - sc_f)
                elif key not in seen_keys:
                    overflow.append((ik, sc_f))
                    seen_keys.add(key)
            shift = float(np.median(diffs)) if diffs else 0.0
            for ik, sc_f in overflow:
                aligned = sc_f + shift
                if has_absent:
                    extra_rows.append((q, ik, aligned, q_absent.get(q, float("nan"))))
                else:
                    extra_rows.append((q, ik, aligned))

    if not extra_rows:
        return base
    extra_df = pl.DataFrame(extra_rows, schema=base.schema, orient="row")
    merged = pl.concat([base, extra_df], how="vertical")
    if merged.select("qid", "ik14").is_duplicated().any():
        raise ValueError("merge_chunked_e2e_scores produced duplicate (qid, ik14) rows")
    return merged


def cap_query_spectra_for_pack(
    queries_df: pl.DataFrame,
    spectra_store,
    *,
    max_scans: int = 32,
) -> pl.DataFrame:
    """Deterministically cap extreme multi-scan query bags for compact ``iso_pack`` E2E/TreeCross serving.

    Queries with ``<= max_scans`` spectra are returned untouched. Queries with ``> max_scans`` scans
    are stratified using the exact same ``(polarity, adduct_id, mean_finite_ce, -n_peaks, scan_id)``
    order as ``casmi.isoformer.data.precompute_peak_bag_cpu`` so E2E's ``s_max=12`` and TreeCross's
    ``S_MAX=16`` preserve full polarity/adduct/CE diversity while bounding peak T4 VRAM safely.
    """
    if max_scans < 1:
        raise ValueError(f"max_scans must be >= 1, got {max_scans}")
    add_arr = np.asarray(spectra_store.adduct_id)
    if hasattr(spectra_store, "adducts") and hasattr(spectra_store.adducts, "charge"):
        charges = np.asarray(spectra_store.adducts.charge, dtype=np.int8)
        safe_idx = np.clip(add_arr, 0, max(0, len(charges) - 1))
        pol_arr = np.where((add_arr >= 0) & (add_arr < len(charges)), np.sign(charges[safe_idx]), 0)
    elif hasattr(spectra_store, "meta") and "mode" in spectra_store.meta.columns:
        pol_arr = np.where(spectra_store.meta["mode"].to_numpy() == "positive", 1, -1)
    else:
        pol_arr = np.zeros(len(add_arr), dtype=np.int8)
    ce_arr = spectra_store.ce
    npk_arr = np.diff(spectra_store.peak_off)

    capped: list[list[int]] = []
    for sp in queries_df["spectra"].to_list():
        uniq = list(dict.fromkeys(int(s) for s in (sp or ())))
        if len(uniq) <= max_scans:
            capped.append(uniq)
            continue
        keys = []
        for s in uniq:
            ce_row = np.atleast_1d(ce_arr[s])
            fin = ce_row[np.isfinite(ce_row) & (ce_row > 0.0)]
            mce = float(fin.mean()) if len(fin) else -1.0
            keys.append((int(pol_arr[s]), int(add_arr[s]), mce, -int(npk_arr[s]), s))
        keys.sort()
        idx = np.linspace(0, len(keys) - 1, max_scans).round().astype(int)
        chosen = list(dict.fromkeys(keys[i][-1] for i in idx.tolist()))
        capped.append(chosen)
    return queries_df.with_columns(pl.Series("spectra", capped, dtype=queries_df.schema["spectra"]))


def _write_live_topology_companion(sidecar_dir: Path) -> str:
    """Create a valid signed ``iso-rag-topology-v2`` companion binding a live v3 ``LibrarySidecar``."""
    from casmi import receipt

    base_manifest = sidecar_dir / "manifest.json"
    base_sha = receipt.file_digest(base_manifest)["sha256"]
    cand_keys = np.load(sidecar_dir / "candidate_keys.npy", mmap_mode="r")
    count = int(len(cand_keys))
    topo_dir = sidecar_dir / "topology"
    topo_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "site_keys": np.zeros((0, 2), dtype=np.int64),
        "mcs_core": np.zeros((0, 2), dtype=np.int64),
        "mcs_modified": np.zeros((0, 2), dtype=np.int64),
        "ion_keys": np.zeros((0, 4), dtype=np.int64),
        "ion": np.zeros((0, 3), dtype=np.float32),
        "exact_scan_score": np.zeros((count,), dtype=np.float32),
        "exact_scan_valid": np.zeros((count,), dtype=bool),
    }
    outputs = {}
    for name, arr in arrays.items():
        p = topo_dir / f"{name}.npy"
        np.save(p, arr, allow_pickle=False)
        outputs[p.name] = receipt.file_digest(p)
    manifest = {
        "format": "iso-rag-topology-v2",
        "purpose": "evaluation",
        "base_sha256": base_sha,
        "outputs": outputs,
        "config": {"live_minimal": True, "candidates": count},
    }
    mpath = topo_dir / "manifest.json"
    receipt.write(mpath, manifest)
    return receipt.file_digest(mpath)["sha256"]


def upgrade_live_library_to_v3(sidecar_dir: Path, inputs_dir: Path, workers: int) -> tuple[str, str]:
    """Upgrade a live v2 ``LibrarySidecar`` into signed ``iso-rag-sidecar-v3`` + ``iso-rag-topology-v2``.

    Preserves exact ``candidate_keys.npy`` row order via ``maintain_order="left"`` and verifies
    literal alignment before writing ``same_metric_key.npy``.
    """
    import json

    from casmi import receipt
    from casmi.chem import keys_sharing

    manifest_path = sidecar_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    bag_ids = np.load(sidecar_dir / "bag_ids.npy", mmap_mode="r")
    cand_keys = np.load(sidecar_dir / "candidate_keys.npy", mmap_mode="r")
    pres_path = sidecar_dir / "donor_present.npy"
    presence = np.load(pres_path, mmap_mode="r") if pres_path.is_file() else None
    width = int(manifest["width"])
    shape = (len(bag_ids), width)

    raw_donors = pl.read_parquet(inputs_dir / "donors.parquet")
    sort_cols = ["bag_id", "rank", "lib_row"] if "lib_row" in raw_donors.columns else ["bag_id", "rank"]
    bag_set_df = pl.DataFrame({"bag_id": pl.Series(bag_ids, dtype=raw_donors.schema["bag_id"])})
    donors = (
        raw_donors.join(bag_set_df, on="bag_id", how="semi")
        .sort(sort_cols)
        .with_columns(pl.int_range(pl.len()).over("bag_id").cast(pl.Int64).alias("__slot"))
        .filter(pl.col("__slot") < width)
    )
    lists = pl.read_parquet(inputs_dir / "lists_s3.parquet").unique(["bag_id", "row"], keep="first").sort("bag_id", "row")
    drawings = pl.read_parquet(inputs_dir / "drawings.parquet")
    refs = pl.read_parquet(inputs_dir / "reference_structures.parquet", columns=["mol_id", "smiles", "metric_key"])

    donor_bags = np.searchsorted(bag_ids, donors["bag_id"].to_numpy())
    slots = donors["__slot"].to_numpy().astype(np.int64)
    donor_keys = np.full(shape, b"", dtype="S14")
    if len(donor_bags):
        donor_keys[donor_bags, slots] = donors["key"].to_numpy().astype("S14")

    flash = np.zeros(shape, dtype=np.float32)
    if len(donor_bags):
        sim = np.clip(donors["sim"].cast(pl.Float32).to_numpy(), 0.0, 1.0)
        flash[donor_bags, slots] = sim
    if presence is not None:
        flash[~presence] = 0.0

    # Strict order-preserving join aligned 1-to-1 with candidate_keys.npy
    c_draw = lists.select("bag_id", "row").join(drawings, on="row", how="left", validate="m:1", maintain_order="left")
    if len(c_draw) != len(cand_keys) or (
        len(c_draw) > 0 and not np.array_equal(c_draw.select("bag_id", "row").to_numpy(), cand_keys)
    ):
        raise ValueError("upgrade_live_library_to_v3: candidate drawing rows misaligned with candidate_keys.npy")

    d_draw = donors.select("bag_id", "key").join(
        refs.select(pl.col("metric_key").alias("key"), "smiles").unique("key"),
        on="key",
        how="inner",
        maintain_order="left",
    )
    if d_draw.height and c_draw.height:
        ck = keys_sharing(
            c_draw["smiles"].to_list(),
            d_draw["smiles"].to_list(),
            workers,
            groups=c_draw["bag_id"].to_numpy(),
            target_groups=d_draw["bag_id"].to_numpy(),
        )
    else:
        ck = np.full(len(c_draw), b"", dtype="S14")
    cand_bags = np.searchsorted(bag_ids, cand_keys[:, 0])
    same_mk = (donor_keys[cand_bags] == ck[:, None]) & (ck[:, None] != b"")

    for name, arr in (("flash_entropy.npy", flash), ("same_metric_key.npy", same_mk)):
        p = sidecar_dir / name
        np.save(p, arr, allow_pickle=False)
        manifest["outputs"][name] = receipt.file_digest(p)
    manifest["format"] = "iso-rag-sidecar-v3"
    manifest["peak_width"] = manifest.get("peak_width", width)
    receipt.write(manifest_path, manifest)
    v3_sha = receipt.file_digest(manifest_path)["sha256"]
    topo_sha = _write_live_topology_companion(sidecar_dir)
    return v3_sha, topo_sha


def _sum_peak_ll(
    peak_ll: torch.Tensor,
    peak_w: torch.Tensor,
    peak_spec: torch.Tensor,
    spec_valid: torch.Tensor,
) -> torch.Tensor:
    S = spec_valid.shape[0]
    ps = peak_spec.long()
    real = spec_valid[ps] & (ps < S - 1)
    return torch.zeros(S, dtype=torch.float32, device=peak_ll.device).index_add_(
        0, ps, torch.where(real, peak_w.float() * peak_ll.float(), torch.zeros_like(peak_ll, dtype=torch.float32))
    )


def _load_raw_centroids_from_store(spectra_store, used_scans: np.ndarray, device: torch.device):
    """Extract sorted unique finite raw centroids for ``used_scans`` directly from a ``SpectrumStore``."""
    raw_off = spectra_store.peak_off
    raw_mz = spectra_store.mz
    raw_int = spectra_store.intensity
    chunks = []
    for s in used_scans.tolist():
        a, b = int(raw_off[s]), int(raw_off[s + 1])
        mz = np.asarray(raw_mz[a:b], dtype=np.float64)
        inten = np.asarray(raw_int[a:b], dtype=np.float64)
        mz = np.unique(mz[np.isfinite(mz) & (mz > 0.0) & (inten > 0.0)])
        chunks.append(mz)
    concat = np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.float64)
    offsets = np.r_[0, np.cumsum([len(z) for z in chunks])].astype(np.int32)
    return (
        torch.as_tensor(offsets, device=device, dtype=torch.int32),
        torch.as_tensor(concat, device=device, dtype=torch.float64),
    )


_ABSENT_15PPM_TRITON = None


def _get_absent_15ppm_triton():
    global _ABSENT_15PPM_TRITON
    if _ABSENT_15PPM_TRITON is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _kernel(mz, valid, rs, scan, off, observed, result, n: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
            i = tl.program_id(0) * block + tl.arange(0, block)
            active = tl.load(valid + i, i < n, other=False)
            mass = tl.load(mz + i, active, other=1.0)
            inst = tl.load(rs + i // width, active, other=0)
            s = tl.load(scan + inst, active, other=0)
            first = tl.load(off + s, active, other=0)
            end = tl.load(off + s + 1, active, other=0)
            lo, hi = first, end
            while tl.sum((lo < hi).to(tl.int32), axis=0) > 0:
                mid = (lo + hi) // 2
                value = tl.load(observed + mid, lo < hi, other=float("inf"))
                right = (lo < hi) & (value < mass)
                lo = tl.where(right, mid + 1, lo)
                hi = tl.where(right, hi, mid)
            above = tl.load(observed + lo, lo < end, other=0.0)
            below = tl.load(observed + lo - 1, lo > first, other=0.0)
            match = ((lo < end) & (tl.abs(above - mass) <= 15e-6 * above)) | (
                (lo > first) & (tl.abs(below - mass) <= 15e-6 * below)
            )
            tl.store(result + i, active & ~match, i < n)

        def _run(mz, valid, row_spec, scan, off, observed):
            out = torch.empty_like(valid)
            grid = (triton.cdiv(mz.numel(), 256),)
            _kernel[grid](
                mz.contiguous(),
                valid.contiguous(),
                row_spec.int().contiguous(),
                scan.int().contiguous(),
                off.int().contiguous(),
                observed.contiguous(),
                out,
                mz.numel(),
                mz.shape[1],
                256,
            )
            return out

        _ABSENT_15PPM_TRITON = _run
    return _ABSENT_15PPM_TRITON


def _absent_15ppm_gpu(
    masses: torch.Tensor,
    valid: torch.Tensor,
    row_spec: torch.Tensor,
    raw_scan: torch.Tensor,
    obs_off: torch.Tensor,
    obs_mz: torch.Tensor,
) -> torch.Tensor:
    """Exact 15ppm raw-centroid absence test via in-package Triton kernel (CPU fallback for tests)."""
    if masses.device.type == "cuda":
        return _get_absent_15ppm_triton()(masses, valid, row_spec, raw_scan, obs_off, obs_mz)
    # Vectorized CPU fallback (used only in small CPU unit tests)
    off_np = obs_off.cpu().numpy()
    mz_np = obs_mz.cpu().numpy()
    m_np = masses.cpu().numpy()
    v_np = valid.cpu().numpy()
    rs_np = row_spec.cpu().numpy()
    sc_np = raw_scan.cpu().numpy()
    res_np = np.zeros_like(v_np)
    for r in range(m_np.shape[0]):
        s = int(sc_np[int(rs_np[r])])
        seg = mz_np[off_np[s] : off_np[s + 1]]
        for c in range(m_np.shape[1]):
            if not v_np[r, c]:
                continue
            if len(seg) == 0:
                res_np[r, c] = True
                continue
            val = m_np[r, c]
            loc = int(np.searchsorted(seg, val))
            hit = False
            if loc < len(seg) and abs(seg[loc] - val) <= 15e-6 * seg[loc]:
                hit = True
            if loc > 0 and abs(seg[loc - 1] - val) <= 15e-6 * seg[loc - 1]:
                hit = True
            res_np[r, c] = not hit
    return torch.from_numpy(res_np).to(valid.device)


class _PackedTrunkModule(torch.nn.Module):
    """Compiled condition-independent trunk on static `PackedItems` buffers."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch: dict[str, torch.Tensor]):
        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
        frag, glob = self.model.fragment_states(indexed)
        row_spec = indexed["row_spec"]
        pair_row = indexed["pair_row"]
        pair_spec = row_spec[pair_row]
        projected = self.model.frag_proj(frag)
        if self.model.cfg.frag_layers:
            projected = self.model.fragment_context(projected, indexed, glob)
        if self.model.cfg.frag_cascade_modes:
            aid = indexed["adduct_id"][pair_spec]
            n_add = self.model.adduct_ion_mode.shape[0]
            fallback = torch.where(indexed["mode"][pair_spec] > 0, 0, self.model.cfg.frag_cascade_modes - 1)
            pair_mode = torch.where(
                (aid >= 0) & (aid < n_add),
                self.model.adduct_ion_mode[aid.clamp(0, n_add - 1)],
                fallback,
            )
            pair_x = projected.reshape(-1, projected.shape[-1])[
                indexed["pair_frag"] * self.model.cfg.frag_cascade_modes + pair_mode
            ]
        else:
            pair_x = projected[indexed["pair_frag"]]
        return pair_x, glob


class _PackedHeadModule(torch.nn.Module):
    """Compiled FiLM + item decoder + scatter_lse + _edge_op reused across all TTA views."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(
        self,
        pair_x: torch.Tensor,
        pair_spec: torch.Tensor,
        pair_row: torch.Tensor,
        row_spec: torch.Tensor,
        peak_spec: torch.Tensor,
        peak_w: torch.Tensor,
        meas_dom: torch.Tensor,
        mode: torch.Tensor,
        log_range: torch.Tensor,
        spec_valid: torch.Tensor,
        cond: torch.Tensor,
        t: torch.Tensor,
        iv: torch.Tensor,
        ep: torch.Tensor,
        ei: torch.Tensor,
        dm: torch.Tensor,
        mz: torch.Tensor,
    ):
        with torch.autocast(pair_x.device.type, enabled=False):
            gamma, beta = self.model.film(cond.float()).chunk(2, -1)
        h = pair_x * (1.0 + torch.tanh(gamma[pair_spec])) + beta[pair_spec]
        hidden = self.model.item_hidden(h)
        with torch.autocast(pair_x.device.type, enabled=False):
            raw_logits = self.model.item_out(hidden.float())
            logits = LOGIT_CAP * torch.tanh(raw_logits / LOGIT_CAP)
            row_logits = scatter_lse(logits, pair_row, row_spec.shape[0])
        out_sum, _, u, *_ = _edge_op(
            row_logits.contiguous(),
            t.float().contiguous(),
            iv,
            row_spec.contiguous(),
            peak_spec.contiguous(),
            peak_w.float().contiguous(),
            meas_dom.contiguous(),
            mode.contiguous(),
            log_range.float().contiguous(),
            ep,
            ei,
            dm,
            mz,
            self.model.offset_ppm.float().contiguous(),
            self.model.log_sigma_ppm.float().contiguous(),
            self.model.log_sigma_abs.float().contiguous(),
            spec_valid.contiguous(),
            None,
            bool(self.model.per_peak_noise),
            False,
            True,
        )
        return out_sum[:, 0], u, row_logits


def _eval_packed_fast_tta_batch(
    model,
    trunk_fn,
    head_fn,
    inputs: dict[str, torch.Tensor],
    *,
    with_bilat: bool = False,
    raw_scan: torch.Tensor | None = None,
    obs_off: torch.Tensor | None = None,
    obs_mz: torch.Tensor | None = None,
    elem_masses: torch.Tensor | None = None,
    ad_charge: torch.Tensor | None = None,
    ad_cmass: torch.Tensor | None = None,
    ad_ch: torch.Tensor | None = None,
    spec_pmz_f64: torch.Tensor | None = None,
    allow_orb_only_shortcut: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run exact compiled shared-trunk minimal fast-mode Forward-TTA on one static ``PackedItems`` batch."""
    dev = inputs["peak_w"].device
    S = int(inputs["spec_valid"].shape[0])
    pair_x, glob = trunk_fn(inputs)
    row_spec = inputs["row_spec"].long()
    pair_row = inputs["pair_row"].long()
    pair_spec = row_spec[pair_row]
    peak_spec = inputs["peak_spec"]
    peak_w = inputs["peak_w"]
    meas_dom = inputs["domain_id"]
    pol_mode = inputs["mode"]
    log_range = inputs["log_range"]
    spec_valid = inputs["spec_valid"]
    iv = inputs["item_valid"]
    ep = inputs["e_peak"]
    ei = inputs["e_item"]
    dm = inputs["e_dmz"].float()
    mz = inputs["e_mz"].float()
    ce = inputs["ce"].float()

    adduct_id = inputs["adduct_id"].long()
    lib_id = inputs["lib_id"].long()
    mode_l = pol_mode.long()
    pmz_f = inputs["precursor_mz"].float()

    with torch.autocast(dev.type, enabled=False):
        cond_stock = model.cond(adduct_id, lib_id, meas_dom.long(), mode_l, ce, pmz_f)
        t_stock = _peak_noise_from_cond(model, inputs, glob, cond_stock)

    ll_stock, u_stock, row_logits_stock = head_fn(
        pair_x, pair_spec, pair_row, inputs["row_spec"], peak_spec, peak_w,
        meas_dom, pol_mode, log_range, spec_valid, cond_stock, t_stock,
        iv, ep, ei, dm, mz,
    )
    ll_stock = ll_stock.float()
    u_stock = u_stock.float()
    t_stock = t_stock.float()
    row_logits_stock = row_logits_stock.float()

    unm_sum = None
    if with_bilat:
        assert raw_scan is not None and obs_off is not None and obs_mz is not None
        with torch.autocast(dev.type, enabled=False):
            rs = row_spec
            if "row_mass" in inputs:
                row_mass = inputs["row_mass"]
                row_h = inputs["row_h"]
                row_o = inputs["row_o"]
                s_charge = inputs["spec_charge"]
                s_cmass = inputs["spec_carrier_mass"]
                s_ch = inputs["spec_carrier_h"]
                s_pmz = inputs["spec_pmz"]
            else:
                assert elem_masses is not None and ad_charge is not None and ad_cmass is not None and ad_ch is not None
                R = int(inputs["row_spec"].shape[0])
                fvec = inputs["formula_vec"]
                f_mass = fvec.double() @ elem_masses
                f_h = fvec[:, ELEMENT_INDEX["H"]].to(torch.int32)
                f_o = fvec[:, ELEMENT_INDEX["O"]].to(torch.int32)
                pf = inputs["pair_frag"].long()
                pr = pair_row
                fid = inputs["frag_formula"][pf].long()
                row_mass = torch.zeros(R, dtype=torch.float64, device=dev)
                row_h = torch.zeros(R, dtype=torch.int32, device=dev)
                row_o = torch.zeros(R, dtype=torch.int32, device=dev)
                row_mass[pr] = f_mass[fid]
                row_h[pr] = f_h[fid]
                row_o[pr] = f_o[fid]
                aid = inputs["adduct_id"].long().clamp(min=0, max=ad_charge.shape[0] - 1)
                s_charge = ad_charge[aid]
                s_cmass = ad_cmass[aid]
                s_ch = ad_ch[aid]
                s_pmz = spec_pmz_f64 if spec_pmz_f64 is not None else inputs["precursor_mz"].double()
            masses, mass_valid = item_table(
                row_mass,
                row_h,
                row_o,
                s_charge[rs],
                s_cmass[rs],
                s_ch[rs],
                s_pmz[rs],
            )
            valid_m = mass_valid & spec_valid[rs, None] & row_logits_stock.isfinite()
            logits_m = row_logits_stock.masked_fill(~valid_m, -torch.inf)
            z = scatter_lse(logits_m.logsumexp(1), rs, S)
            p = (logits_m - torch.where(z.isfinite(), z, 0.0)[rs, None]).exp()
            miss = _absent_15ppm_gpu(masses, valid_m, inputs["row_spec"], raw_scan, obs_off, obs_mz)
            unm_sum = torch.zeros(S, dtype=torch.float32, device=dev).index_add_(
                0, rs, torch.where(miss, p, 0.0).sum(1)
            )

    out = torch.empty((S, len(FAST_COLS)), dtype=torch.float32, device=dev)
    out[:, FAST_IDX["stock"]] = ll_stock

    # Free soft grass reweighting on stock peak likelihoods
    with torch.autocast(dev.type, enabled=False):
        pk_ll_stock = _peak_ll_from_signal(u_stock, t_stock, log_range, peak_spec, per_peak=model.per_peak_noise)
        w_soft = grass_reweight_peak_w(peak_w, peak_spec, S, mode="soft", threshold=0.01)
        out[:, FAST_IDX["grass_soft_01"]] = _sum_peak_ll(pk_ll_stock, w_soft, peak_spec, spec_valid)

        # Free 8 delta_ppm offsets on cached edges & row_logits_stock via _edge_op
        rl_c = row_logits_stock.contiguous()
        t_c = t_stock.contiguous()
        rs_c = inputs["row_spec"].contiguous()
        ps_c = peak_spec.contiguous()
        pw_c = peak_w.float().contiguous()
        md_c = meas_dom.contiguous()
        pm_c = pol_mode.contiguous()
        lr_c = log_range.float().contiguous()
        sv_c = spec_valid.contiguous()
        off_c = model.offset_ppm.float().contiguous()
        lsp_c = model.log_sigma_ppm.float().contiguous()
        lsa_c = model.log_sigma_abs.float().contiguous()
        for dppm in DELTA_PPM_GRID:
            if dppm == 0.0:
                continue
            cname = f"ppm_{'m' if dppm < 0 else 'p'}{abs(int(dppm))}"
            dm_shift = (dm - float(dppm) * 1e-6 * mz).contiguous()
            o_p, *_ = _edge_op(
                rl_c, t_c, iv, rs_c, ps_c, pw_c, md_c, pm_c, lr_c,
                ep, ei, dm_shift, mz, off_c, lsp_c, lsa_c, sv_c, None, bool(model.per_peak_noise), False, False,
            )
            out[:, FAST_IDX[cname]] = o_p[:, 0].float()

    # Initialize unused slots to ll_stock
    for d_idx in range(3):
        for c_idx in range(7):
            out[:, FAST_IDX[f"d{d_idx}_c{c_idx}"]] = ll_stock
        out[:, FAST_IDX[f"step_unif_d{d_idx}"]] = ll_stock

    spec_valid_b = spec_valid.bool()
    dom = meas_dom.long()
    comp_ce, comp_valid, max_m = extract_stepped_components(ce)
    n_ce = comp_valid.sum(dim=1)  # (S,)
    has_nan = bool(((n_ce == 0) & spec_valid_b).any().item())
    has_stepped = bool(((n_ce >= 2) & spec_valid_b).any().item())
    is_stepped = (n_ce >= 2) & spec_valid_b
    orb_id = TTA_DOMAIN_IDS[2]
    itft_id = DOMAIN_INDEX["itft"]
    all_orb = allow_orb_only_shortcut and bool((((dom == orb_id) | (dom == itft_id)) | (~spec_valid_b)).all().item())
    active_doms = (2,) if all_orb else (0, 1, 2)

    nan_grid = torch.tensor(NAN_CE_GRID, dtype=torch.float32, device=dev)
    ce_slot_tensors: list[torch.Tensor] = [ce]
    for j in range(6):
        val_nan = nan_grid[j].expand(S)
        val_step = comp_ce[:, j] if j < comp_ce.shape[1] else torch.full((S,), math.nan, dtype=torch.float32, device=dev)
        val_step = torch.where(
            (comp_valid[:, j] if j < comp_valid.shape[1] else torch.zeros(S, dtype=torch.bool, device=dev)),
            val_step,
            torch.full((S,), math.nan, dtype=torch.float32, device=dev),
        )
        scalar = torch.where(n_ce == 0, val_nan, val_step)
        ce_slot_tensors.append(single_ce_tensor(scalar, max_ce=ce.shape[1]))

    def _cond_for(dom_vec: torch.Tensor, ce_t: torch.Tensor) -> torch.Tensor:
        with torch.autocast(dev.type, enabled=False):
            return model.cond(adduct_id, lib_id, dom_vec.long(), mode_l, ce_t.float(), pmz_f)

    for d_idx in active_doms:
        dom_val = TTA_DOMAIN_IDS[d_idx]
        dom_vec = torch.full((S,), dom_val, dtype=meas_dom.dtype, device=dev)
        if bool(((dom == dom_val) | (~spec_valid_b)).all().item()):
            ll_d0, u_d0 = ll_stock, u_stock
        else:
            c_d0 = _cond_for(dom_vec, ce)
            ll_d0, u_d0, _ = head_fn(
                pair_x, pair_spec, pair_row, inputs["row_spec"], peak_spec, peak_w,
                meas_dom, pol_mode, log_range, spec_valid, c_d0, t_stock,
                iv, ep, ei, dm, mz,
            )
            ll_d0, u_d0 = ll_d0.float(), u_d0.float()
        out[:, FAST_IDX[f"d{d_idx}_c0"]] = ll_d0

        need_c_max = 6 if has_nan else (min(max_m, 6) if has_stepped else 0)
        u_slots = [u_d0]
        for c_idx in range(1, need_c_max + 1):
            c_dc = _cond_for(dom_vec, ce_slot_tensors[c_idx])
            ll_dc, u_dc, _ = head_fn(
                pair_x, pair_spec, pair_row, inputs["row_spec"], peak_spec, peak_w,
                meas_dom, pol_mode, log_range, spec_valid, c_dc, t_stock,
                iv, ep, ei, dm, mz,
            )
            out[:, FAST_IDX[f"d{d_idx}_c{c_idx}"]] = ll_dc.float()
            if has_stepped:
                u_slots.append(u_dc.float())

        if has_stepped:
            m_use = len(u_slots) - 1
            w_list = [torch.where(is_stepped, torch.zeros(S, device=dev), torch.ones(S, device=dev))]
            for j in range(m_use):
                act_j = is_stepped & (comp_valid[:, j] if j < comp_valid.shape[1] else torch.zeros(S, dtype=torch.bool, device=dev))
                w_list.append(torch.where(act_j, 1.0 / n_ce.float().clamp(min=1.0), torch.zeros(S, device=dev)))
            u_stack = torch.stack(u_slots, dim=0)
            w_stack = torch.stack(w_list, dim=0)
            t_dummy = t_stock[None, :].expand(len(u_slots), -1)
            ll_step, _ = peak_level_superposition(
                u_stack, t_dummy, log_range, peak_spec, peak_w,
                spec_valid_b, w_stack, per_peak=model.per_peak_noise, t_override=t_stock, mix_mode="signal",
            )
            out[:, FAST_IDX[f"step_unif_d{d_idx}"]] = ll_step
        else:
            out[:, FAST_IDX[f"step_unif_d{d_idx}"]] = ll_d0

    return out, unm_sum


def _filter_valid_forward_scans(
    q_to_spectra: Mapping[int, list[int]],
    spectra_store,
) -> dict[int, list[int]]:
    """Filter per-query scans to Collator-safe |charge|==1, known-adduct, non-empty, positive-intensity spectra."""
    n_scans = len(spectra_store.adduct_id)
    add_arr = np.asarray(spectra_store.adduct_id)
    charges = np.asarray(spectra_store.adducts.charge)
    pmz_arr = np.asarray(spectra_store.precursor_mz, dtype=np.float64)
    peak_off = np.asarray(spectra_store.peak_off, dtype=np.int64)
    inten = spectra_store.intensity

    cache_ok: dict[int, bool] = {}

    def _is_ok(s: int) -> bool:
        if s in cache_ok:
            return cache_ok[s]
        ok = False
        if 0 <= s < n_scans:
            a = int(add_arr[s])
            if 0 <= a < len(charges) and abs(int(charges[a])) == 1:
                pmz = float(pmz_arr[s])
                p0, p1 = int(peak_off[s]), int(peak_off[s + 1])
                if np.isfinite(pmz) and pmz > 0.0 and p1 > p0:
                    w = np.asarray(inten[p0:p1], dtype=np.float64)
                    if np.isfinite(w).any() and float(np.nansum(np.maximum(w, 0.0))) > 0.0:
                        ok = True
        cache_ok[s] = ok
        return ok

    return {
        int(q): [s for s in dict.fromkeys(int(x) for x in (sp or ())) if _is_ok(s)]
        for q, sp in q_to_spectra.items()
    }


def score_forward_tta_live(
    fwd_ckpt: Path,
    cands_df: pl.DataFrame,
    q_to_spectra: Mapping[int, list[int]],
    spectra_store,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    workers: int,
    *,
    with_bilat: bool = False,
    pair_budget: int = 512_000,
    preloaded_state: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict]:
    """Live FP16/BF16-safe shared-trunk `Forward-TTA v1_fast` (+ optional zero-FLOP `unmatched_sum`).

    Returns `(tta_ll, stock_ll, unmatched_sum_or_None, report_dict)` aligned 1-to-1 with `cands_df`.
    """
    from concurrent.futures import ThreadPoolExecutor

    from casmi.batchbuf import views
    from casmi.config import apply_overrides
    from casmi.device import cuda_autocast
    from casmi.forward.data import item_costs
    from casmi.forward.score import PackedItems, candidate_store
    from casmi.forward.train import TrainConfig, build_model, fit_batch_shape, make_collator

    t0 = time.monotonic()
    if cands_df.is_empty():
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), (empty.copy() if with_bilat else None), {
            "wall_s": 0.0,
            "load_s": 0.0,
            "cand_store_cpu_s": 0.0,
            "gpu_infer_s": 0.0,
            "peak_vram_gib": 0.0,
            "rows_scored": 0,
            "rows_total": 0,
            "with_bilat": bool(with_bilat),
            "nan_count": 0,
        }
    if device.type == "cuda":
        torch.empty(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)
    state = preloaded_state if preloaded_state is not None else torch.load(fwd_ckpt, map_location="cpu", weights_only=False)
    config = state["config"]
    train_cfg = TrainConfig()
    apply_overrides(train_cfg, config, ignore_unknown=True)
    train_cfg.model = ForwardConfig(**config["model"])
    if train_cfg.model.library:
        raise ValueError(f"Refusing Forward checkpoint with library=True ({fwd_ckpt}); must be library-free")
    model = build_model(train_cfg, pair_lse_backend="scatter")
    weights = state.get("weights") if "weights" in state else state["model"]
    model.load_state_dict(weights, strict=True)
    del state, weights
    model = model.to(device).eval()
    load_s = time.monotonic() - t0

    from casmi import compile_cache

    workers = compile_cache.pool_size(workers)
    t_cs = time.monotonic()
    store, mol_idx = candidate_store(cands_df["smiles"].to_list(), workers)
    cand_store_cpu_s = time.monotonic() - t_cs

    t_gpu = time.monotonic()
    qids = [int(q) for q in cands_df["qid"].to_list()]
    # Deduplicate & filter scan IDs to Collator-safe |charge|==1, known-adduct, positive-intensity spectra
    q_scans_clean = _filter_valid_forward_scans(q_to_spectra, spectra_store)
    ok = (store.status[mol_idx] != 2) & np.fromiter((len(q_scans_clean.get(q, ())) > 0 for q in qids), bool, len(qids))
    ok_indices = np.flatnonzero(ok)

    tta_full = np.full(len(cands_df), np.nan, dtype=np.float64)
    stock_full = np.full(len(cands_df), np.nan, dtype=np.float64)
    unm_full = np.full(len(cands_df), np.nan, dtype=np.float64) if with_bilat else None

    if len(ok_indices):
        items = [(int(mol_idx[i]), q_scans_clean[qids[i]]) for i in ok_indices.tolist()]
        first = np.cumsum([0, *(len(specs) for _, specs in items)], dtype=np.int64)
        total_inst = int(first[-1])
        inst_scan_id = np.empty(total_inst, dtype=np.int64)
        for item_i, (_, specs) in enumerate(items):
            inst_scan_id[first[item_i] : first[item_i + 1]] = specs

        obs_off = obs_mz = inst_phys_scan = None
        if with_bilat:
            used_scans, inv = np.unique(inst_scan_id, return_inverse=True)
            obs_off, obs_mz = _load_raw_centroids_from_store(spectra_store, used_scans, device)
            inst_phys_scan = inv.astype(np.int32)

        R = train_cfg.spectra_per_mol
        units = [
            (first[i] + np.arange(j, min(j + R, len(specs)), dtype=np.int64), m, specs[j : j + R])
            for i, (m, specs) in enumerate(items)
            for j in range(0, len(specs), R)
        ]
        # Regime-group units by (all_orbitrap, any_nan_ce, any_stepped_ce) so homogeneous
        # single-CE / Orbitrap batches run 1-3 decoder calls instead of 21!
        orb_ids = {DOMAIN_INDEX["orbitrap"], DOMAIN_INDEX["itft"]}
        dom_arr = spectra_store.domain_id
        ce_arr = spectra_store.ce

        # Compute query-level majority-orbitrap flag so Orbitrap-only chunks of majority-QTOF/timsTOF
        # queries NEVER take the active_doms=(2,) shortcut and leave d0/d1 stale at ll_stock.
        q_maj_orb: dict[int, bool] = {}
        for q_id, sp_list in q_scans_clean.items():
            if not sp_list:
                q_maj_orb[q_id] = False
                continue
            d_vals = [DOM_TO_TTA.get(int(dom_arr[s]), 1) for s in sp_list]
            maj_d = int(np.bincount(np.asarray(d_vals, dtype=np.int64), minlength=3).argmax())
            q_maj_orb[q_id] = (maj_d == 2)

        inst_maj_orb = np.empty(total_inst, dtype=bool)
        for item_i, orig_i in enumerate(ok_indices.tolist()):
            inst_maj_orb[first[item_i] : first[item_i + 1]] = q_maj_orb[qids[orig_i]]

        def _unit_regime(u) -> tuple[int, int, int]:
            sp = u[2]
            all_o = 0 if (bool(inst_maj_orb[u[0]].all()) and all(int(dom_arr[s]) in orb_ids for s in sp)) else 1
            n_fin = [int((np.isfinite(ce_arr[s]) & (ce_arr[s] > 0.0)).sum()) for s in sp]
            has_n = 1 if any(c == 0 for c in n_fin) else 0
            has_s = 1 if any(c >= 2 for c in n_fin) else 0
            return (all_o, has_n, has_s)

        units.sort(key=_unit_regime)
        # Hybrid/exact-DAG models materialize O(SL^2) fallback DAG attention ONLY when neither FlexAttention
        # nor SM75+ Triton Flash DAG attention is available; with Triton Flash DAG attention (0 MiB mask VRAM),
        # full pair_budget=512k fits comfortably <= 2.5 GiB even on 16 GiB T4!
        from casmi.forward.cascade import _can_flex_cascade, supports_triton_run_attn

        needs_dag_clamp = bool(train_cfg.model.frag_cascade_dag) or (train_cfg.model.frag_cascade_modes > 0)
        head_dim_fwd = train_cfg.model.d_pair // max(1, train_cfg.model.frag_heads)
        has_zero_mask_dag = device.type == "cuda" and (
            _can_flex_cascade(device) or supports_triton_run_attn(device, head_dim_fwd, amp_dtype)
        )
        if needs_dag_clamp and not has_zero_mask_dag:
            tot_gib = (torch.cuda.get_device_properties(device).total_memory / 2**30) if device.type == "cuda" else 0.0
            dag_cap = 512_000 if tot_gib >= 24.0 else 128_000
            eff_budget = min(pair_budget, dag_cap)
        else:
            eff_budget = min(pair_budget, 512_000) if needs_dag_clamp else pair_budget
        n_peaks = np.diff(spectra_store.peak_off)
        costs = item_costs(store, n_peaks, [(m, specs) for _, m, specs in units], train_cfg.max_peaks)
        shape = fit_batch_shape(costs, train_cfg, min(train_cfg.pair_budget, eff_budget))
        collator = make_collator(spectra_store, shape, train_cfg)
        collator.cache_scans(s for q in set(qids) for s in q_scans_clean.get(q, ()))
        ds = PackedItems(store, collator, units, costs)
        static = StaticBatch(shape, device) if device.type == "cuda" else None
        layout, _ = shape.layout()
        # Compile ONLY the lightweight 25-line head (called up to 21x/batch; <5s compile, <300 MB RAM).
        # Keep the trunk eager (called 1x/batch) and prefetch Numba collator batches on a zero-copy thread
        # so host RSS stays <2.8 GiB instead of forking 4x PyTorch DataLoader workers + Inductor workers!
        trunk_fn = _PackedTrunkModule(model).eval()
        hd_mod = _PackedHeadModule(model).eval()
        head_fn = torch.compile(hd_mod, dynamic=False) if device.type == "cuda" else hd_mod

        arr_out = np.empty((total_inst, len(FAST_COLS)), dtype=np.float32)
        unm_inst = np.empty((total_inst,), dtype=np.float32) if with_bilat else None
        elem_masses_t = ad_charge_t = ad_cmass_t = ad_ch_t = None
        if with_bilat:
            elem_masses_t = torch.as_tensor(ELEMENT_MASSES, dtype=torch.float64, device=device)
            ad_charge_t = torch.as_tensor(spectra_store.adducts.charge, dtype=torch.int32, device=device)
            ad_cmass_t = torch.as_tensor(spectra_store.adducts.carrier_mass, dtype=torch.float64, device=device)
            ad_ch_t = torch.as_tensor(collator.carrier_h, dtype=torch.int32, device=device)

        n_batches = len(ds.batches)

        def _iter_prefetched():
            it = iter(ds)
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(next, it, None)
                while True:
                    item = fut.result()
                    if item is None:
                        break
                    fut = pool.submit(next, it, None)
                    yield item

        with torch.inference_mode():
            for bi, batch in enumerate(_iter_prefetched(), 1):
                if static is not None:
                    static.load(batch["buf"])
                    inputs = static.views
                else:
                    inputs = views(batch["buf"].to(device, non_blocking=True), layout)
                owner_np = batch["owner"].numpy()
                n = int(batch["n_spectra"])
                rscan = None
                spmz = None
                if with_bilat and inst_phys_scan is not None:
                    rscan = torch.zeros(shape.spectra, dtype=torch.int32, device=device)
                    rscan[:n] = torch.from_numpy(inst_phys_scan[owner_np]).to(device, non_blocking=True)
                    spmz = torch.zeros(shape.spectra, dtype=torch.float64, device=device)
                    spmz[:n] = torch.from_numpy(
                        np.asarray(spectra_store.precursor_mz[inst_scan_id[owner_np]], dtype=np.float64)
                    ).to(device, non_blocking=True)
                with cuda_autocast(device, amp_dtype):
                    sc_b, unm_b = _eval_packed_fast_tta_batch(
                        model,
                        trunk_fn,
                        head_fn,
                        inputs,
                        with_bilat=with_bilat,
                        raw_scan=rscan,
                        obs_off=obs_off,
                        obs_mz=obs_mz,
                        elem_masses=elem_masses_t,
                        ad_charge=ad_charge_t,
                        ad_cmass=ad_cmass_t,
                        ad_ch=ad_ch_t,
                        spec_pmz_f64=spmz,
                        allow_orb_only_shortcut=bool(inst_maj_orb[owner_np].all()),
                    )
                arr_out[owner_np] = sc_b[:n].cpu().numpy()
                if with_bilat and unm_b is not None and unm_inst is not None:
                    unm_inst[owner_np] = unm_b[:n].cpu().numpy()
                if bi == 1 or bi % 64 == 0 or bi == n_batches:
                    print(f"    [fwd_tta_live] {bi}/{n_batches} batches ({time.monotonic() - t_gpu:.1f}s)", flush=True)

        if not np.isfinite(arr_out).all():
            raise RuntimeError("score_forward_tta_live produced nonfinite TTA instance scores")
        if with_bilat and unm_inst is not None and not np.isfinite(unm_inst).all():
            raise RuntimeError("score_forward_tta_live produced nonfinite unmatched_sum values")

        # Aggregate per query bag via exact score_bag_unified_tta(..., mode="fast")
        dom_ce_cols = np.array([[FAST_IDX[f"d{d}_c{c}"] for c in range(7)] for d in range(3)], dtype=np.int64)
        ppm_cols = np.array(
            [FAST_IDX["stock"] if p == 0.0 else FAST_IDX[f"ppm_{'m' if p < 0 else 'p'}{abs(int(p))}"] for p in DELTA_PPM_GRID],
            dtype=np.int64,
        )
        step_dom_cols = np.array([FAST_IDX[f"step_unif_d{d}"] for d in range(3)], dtype=np.int64)

        q_to_items: dict[int, list[int]] = {}
        for item_i, orig_i in enumerate(ok_indices.tolist()):
            q_to_items.setdefault(qids[orig_i], []).append(item_i)

        ce_store = spectra_store.ce
        dom_store = spectra_store.domain_id
        for q, item_list in q_to_items.items():
            u_s = np.asarray(q_scans_clean[q], dtype=np.int64)
            S_q = len(u_s)
            K_q = len(item_list)
            mat = np.empty((K_q, S_q), dtype=np.int64)
            for k_i, item_i in enumerate(item_list):
                mat[k_i] = np.arange(first[item_i], first[item_i + 1], dtype=np.int64)
            n_ce_s = (np.isfinite(ce_store[u_s]) & (ce_store[u_s] > 0.0)).sum(axis=1)
            tta_d_s = np.array([DOM_TO_TTA.get(int(d), 1) for d in dom_store[u_s]], dtype=np.int64)

            L_4d = arr_out[mat[:, :, None, None], dom_ce_cols[None, None, :, :]].astype(np.float64)
            L_step_d = arr_out[mat[:, :, None], step_dom_cols[None, None, :]].astype(np.float64)
            L_ppm = arr_out[mat[:, :, None], ppm_cols[None, None, :]].astype(np.float64)
            stock_ks = arr_out[mat, FAST_IDX["stock"]].astype(np.float64)
            grass_soft_ks = arr_out[mat, FAST_IDX["grass_soft_01"]].astype(np.float64)

            sc_tta, _ = score_bag_unified_tta(
                L_4d, L_step_d, L_ppm, stock_ks, grass_soft_ks, n_ce_s, tta_d_s,
                mode="fast", grass_weight=0.5, use_ppm=True,
            )
            sc_stock = np.sum(stock_ks, axis=1)
            orig_rows = ok_indices[item_list]
            tta_full[orig_rows] = sc_tta
            stock_full[orig_rows] = sc_stock
            if with_bilat and unm_inst is not None and unm_full is not None:
                unm_full[orig_rows] = np.mean(unm_inst[mat].astype(np.float64), axis=1)

    gpu_infer_s = time.monotonic() - t_gpu
    peak_gib = (torch.cuda.max_memory_reserved(device) / 2**30) if device.type == "cuda" else 0.0
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return tta_full, stock_full, unm_full, {
        "wall_s": round(time.monotonic() - t0, 2),
        "load_s": round(load_s, 2),
        "cand_store_cpu_s": round(cand_store_cpu_s, 2),
        "gpu_infer_s": round(gpu_infer_s, 2),
        "peak_vram_gib": round(peak_gib, 3),
        "rows_scored": int(np.isfinite(tta_full).sum()),
        "rows_total": len(cands_df),
        "with_bilat": bool(with_bilat),
        "nan_count": int(np.isnan(tta_full[ok]).sum()) if len(ok_indices) else 0,
    }


def score_treecross_tta_live(
    tc_ckpt: Path,
    packed_dir: Path,
    spectra_dir: Path,
    fp_dir: Path,
    adducts_path: Path,
    cands_df: pl.DataFrame,
    queries_df: pl.DataFrame,
    library_sidecar,
    device: torch.device,
    *,
    tta_enabled: bool = True,
    c1_store=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Live FP16/BF16-safe `TreeCross-v7b` scoring with optional shared-molecule `TreeCross-TTA`."""
    from casmi.treecross.eval import score_panel
    from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer

    t0 = time.monotonic()
    if cands_df.is_empty():
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy(), {
            "wall_s": 0.0,
            "load_s": 0.0,
            "infer_s": 0.0,
            "peak_vram_gib": 0.0,
            "rows_scored": 0,
            "rows_total": 0,
            "tta_enabled": bool(tta_enabled),
            "rag_enabled": False,
        }
    if device.type == "cuda":
        torch.empty(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)
    ck = torch.load(tc_ckpt, map_location="cpu", weights_only=False)
    cfg = TreeCrossConfig.from_checkpoint(ck["model_config"])
    model = TreeCrossFormer(cfg)
    model.load_state_dict(ck["model"], strict=True)
    del ck
    model = model.to(device).eval()
    load_s = time.monotonic() - t0

    t_inf = time.monotonic()
    tc_cands = cands_df.select(pl.col("qid").cast(pl.Int64), pl.col("row").cast(pl.Int64), "formula")
    tc_queries = queries_df.select(pl.col("qid").cast(pl.Int64), "spectra")
    # Cap pair budget (`batch_queries * chunk_cands <= 96` for P>=160) so T4 FP16 VRAM stays <= 2.2 GiB!
    eff_cc = 24 if cfg.p_max >= 160 else 64
    scored = score_panel(
        model,
        tc_queries,
        tc_cands,
        spectra_dir,
        packed_dir,
        fp_dir,
        device,
        batch_queries=4,
        chunk_cands=eff_cc,
        library_sidecar=library_sidecar,
        c1_store=c1_store,
        adducts_path=adducts_path,
        tta_enabled=tta_enabled,
    )
    infer_s = time.monotonic() - t_inf
    tc_norag = scored["tc_score"].cast(pl.Float64).to_numpy()
    tc_bi = scored["tc_bi"].cast(pl.Float64).to_numpy()
    rag_col = "tc_rag_score" if "tc_rag_score" in scored.columns else ("tc_rag" if "tc_rag" in scored.columns else None)
    tc_rag = scored[rag_col].cast(pl.Float64).to_numpy() if rag_col is not None else tc_norag.copy()
    peak_gib = (torch.cuda.max_memory_reserved(device) / 2**30) if device.type == "cuda" else 0.0
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return tc_norag, tc_rag, tc_bi, {
        "wall_s": round(time.monotonic() - t0, 2),
        "load_s": round(load_s, 2),
        "infer_s": round(infer_s, 2),
        "peak_vram_gib": round(peak_gib, 3),
        "rows_scored": int(np.isfinite(tc_rag).sum()),
        "rows_total": len(cands_df),
        "tta_enabled": bool(tta_enabled),
        "rag_enabled": rag_col is not None,
    }


def is_forward_v5_state(state: dict) -> bool:
    """Return True if a loaded checkpoint dict is a `ForwardPhysicsV5` checkpoint (vs legacy `ForwardModel` v4.x)."""
    config = state.get("config", {})
    fmt = str(config.get("format", ""))
    if fmt.startswith("casmi-forward-v5-"):
        return True
    mcfg = config.get("model", {})
    return isinstance(mcfg, dict) and (
        "no_ce_quadrature" in mcfg or "absence_weight" in mcfg or "use_latent_ce" in mcfg
    )


def is_forward_v5_checkpoint(ckpt_path: Path) -> bool:
    """Return True if `ckpt_path` is a `ForwardPhysicsV5` checkpoint (vs legacy `ForwardModel` v4.x)."""
    return is_forward_v5_state(torch.load(ckpt_path, map_location="cpu", weights_only=False))


def _eb_ppm_aggregate_bag(
    ppm_ll_ksd: np.ndarray,
    smooth_log_m_ks: np.ndarray,
    absence_weight: float,
    ppm_grid: tuple[float, ...] = DELTA_PPM_GRID,
    prior_sigma_ppm: float = 4.0,
) -> np.ndarray:
    """Candidate-permutation-invariant empirical-Bayes `delta_ppm` marginalization over a query bag `(K, S, D)`.

    Because `log_q_ppm[d] = logsumexp_k(sum_s L_ppm[k, s, d]) + prior[d]` sums symmetrically over all
    candidates `k = 0..K-1`, the posterior `w_ppm[d]` is strictly invariant to candidate permutation
    (SwapGuard-safe by construction).
    """
    # ppm_ll_ksd: (K, S, D), smooth_log_m_ks: (K, S)
    bag_ppm = np.sum(ppm_ll_ksd, axis=1)  # (K, D)
    grid = np.asarray(ppm_grid, dtype=np.float64)
    log_prior = -0.5 * (grid / float(prior_sigma_ppm)) ** 2
    # Symmetrically pool across K candidates per shift d
    max_k = np.max(bag_ppm, axis=0)  # (D,)
    log_ev = max_k + np.log(np.sum(np.exp(bag_ppm - max_k[None, :]), axis=0)) + log_prior
    log_ev = log_ev - np.max(log_ev)
    w_ppm = np.exp(log_ev)
    w_ppm /= np.sum(w_ppm)
    cal_spec_ll = bag_ppm @ w_ppm  # (K,)
    return cal_spec_ll + float(absence_weight) * np.sum(smooth_log_m_ks, axis=1)


class _V5EnergyStep(torch.nn.Module):
    """Compiled per-energy FiLM + item decoder on static `PackedItems` buffers."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(
        self,
        h_in: torch.Tensor,
        gamma_k: torch.Tensor,
        beta_k: torch.Tensor,
        pair_spec: torch.Tensor,
    ) -> torch.Tensor:
        return self.model._energy_capped(h_in, gamma_k, beta_k, pair_spec)


class _V5GridEnergyStep(torch.nn.Module):
    """Compiled broadcast scalar-CE FiLM + item decoder (zero `(N_pairs, 2*D)` gather allocation)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(
        self,
        h_in: torch.Tensor,
        gamma_1: torch.Tensor,
        beta_1: torch.Tensor,
    ) -> torch.Tensor:
        import torch.nn.functional as F

        scale = 1.0 + torch.tanh(gamma_1)
        mod = h_in * scale + beta_1
        hk = F.gelu(self.model.item_hidden_pre(mod)) if self.model.cfg.energy_before_hidden else F.gelu(mod)
        with torch.autocast(hk.device.type, enabled=False):
            raw = self.model.item_out(hk.float())
            return LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)


_UNSET = object()


class _V5PackedModule(torch.nn.Module):
    """Exact pre-matched `ForwardPhysicsV5` bilateral scorer on `Collator`/`PackedItems` buffers.

    Uses `Collator`'s exact FP64 pre-matched edges (`item_valid`, `e_peak`, `e_item`, `e_dmz`, `e_mz`)
    rather than re-running `_compact_op` (which requires mass-sorted `row_mass`), eliminating any
    binary-search miss or edge overflow while remaining 100% faithful to `ForwardPhysicsV5`
    (including `SpecDenoise ABC`, `ForwardLatentCEEstimator`, and optional zero-NN-FLOP `delta_ppm` TTA).
    """

    def __init__(
        self,
        model,
        *,
        default_with_ppm_tta: bool = False,
        default_latent_ce_grid: tuple[float, ...] | None = None,
    ):
        super().__init__()
        self.model = model
        self.default_with_ppm_tta = bool(default_with_ppm_tta)
        self.default_latent_ce_grid = tuple(float(g) for g in default_latent_ce_grid) if default_latent_ce_grid is not None else None
        self._energy_step = _V5EnergyStep(model).eval()
        self._grid_energy_step = _V5GridEnergyStep(model).eval()

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
        row_mass: torch.Tensor,
        spec_pmz: torch.Tensor,
        peak_mz: torch.Tensor | None = None,
        spec_charge: torch.Tensor | None = None,
        *,
        with_ppm_tta: bool | object = _UNSET,
        latent_ce_grid: tuple[float, ...] | None | object = _UNSET,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if with_ppm_tta is _UNSET:
            with_ppm_tta = self.default_with_ppm_tta
        if latent_ce_grid is _UNSET:
            latent_ce_grid = self.default_latent_ce_grid
        from casmi.forward.data import ITEMS
        from casmi.forward.likelihood import mixture_likelihood
        from casmi.forward.model import INDEX_FIELDS
        from casmi.forward.physics_v5 import grass_safe_weights, segment_lse_2d, spec_denoise_keep_mask
        from casmi.kernels.match_lik import _edge_op

        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in inputs.items()}
        dev = indexed["row_spec"].device
        denoise_on = self.model.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")
        if spec_charge is None:
            spec_charge = torch.where(inputs["mode"].long() > 0, 1, -1).to(torch.int32)

        with torch.autocast(dev.type, enabled=False):
            if peak_mz is not None and (denoise_on or self.model.latent_ce is not None):
                peak_keep = spec_denoise_keep_mask(
                    peak_mz,
                    inputs["peak_w"],
                    inputs["peak_spec"],
                    spec_pmz,
                    spec_charge,
                    inputs["spec_valid"],
                    self.model.cfg.denoise_mode,
                    presorted=False,
                )
            else:
                peak_keep = inputs["spec_valid"][inputs["peak_spec"].long()] & (inputs["peak_w"].float() > 0.0)
            w_safe, f_obs = grass_safe_weights(
                inputs["peak_w"],
                inputs["peak_spec"],
                inputs["spec_valid"],
                self.model.cfg.grass_tau,
                presorted=False,
                peak_keep=peak_keep if denoise_on else None,
            )
            ce_eff, live, log_pi, has_ce = self.model.obs.calibrate_ce(
                indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
            )
            if self.model.latent_ce is not None:
                if peak_mz is None:
                    raise ValueError("ForwardPhysicsV5 with use_latent_ce=True requires peak_mz")
                ce_eff, log_pi, _ = self.model.apply_latent_ce(
                    ce_eff,
                    log_pi,
                    has_ce,
                    indexed["domain_id"],
                    peak_mz,
                    w_safe,
                    peak_keep,
                    inputs["peak_spec"],
                    spec_pmz,
                    spec_charge,
                    inputs["spec_valid"],
                    ce_true=None,
                    presorted=False,
                )

        # Trunk-once decomposition + compiled energy head (reused across stock and latent-CE grid views)
        frag, glob = self.model.fragment_states(indexed)
        with torch.autocast(dev.type, enabled=False):
            cond_base = self.model.base_cond(indexed["adduct_id"], indexed["mode"], indexed["precursor_mz"])
            gamma_base, beta_base = self.model.film(cond_base).chunk(2, dim=-1)
            gamma_e, beta_e = self.model.energy_cond(ce_eff, has_ce)
        row_spec_l = indexed["row_spec"]
        pair_row_l = indexed["pair_row"]
        pair_frag_l = indexed["pair_frag"]
        pair_spec_l = row_spec_l[pair_row_l]
        R_rows = int(row_spec_l.shape[0])
        projected = self.model.frag_proj(frag)
        if self.model.cfg.frag_layers:
            projected = self.model.fragment_context(projected, indexed, glob)
        K_e = ce_eff.shape[1]
        pair_x = projected[pair_frag_l]
        h_pair = pair_x * (1.0 + torch.tanh(gamma_base[pair_spec_l])) + beta_base[pair_spec_l]
        h_in = h_pair if self.model.cfg.energy_before_hidden else self.model.item_hidden_pre(h_pair)
        per_k = [self._energy_step(h_in, gamma_e[:, k], beta_e[:, k], pair_spec_l) for k in range(K_e)]
        with torch.autocast(dev.type, enabled=False):
            capped_all = per_k[0] if K_e == 1 else torch.cat(per_k, dim=-1)
            pooled = segment_lse_2d(capped_all, pair_row_l, R_rows, presorted=False, all_finite=True)
            row_logits_k = pooled.view(R_rows, K_e, ITEMS).permute(1, 0, 2)
        t = self.model.noise_logits(
            indexed,
            cond_base,
            ce_eff=ce_eff,
            live=live,
            has_ce=has_ce,
            peak_valid=peak_keep if denoise_on else None,
        )

        # Precompute grid row_logits & noise_logits (reusing compiled `_grid_energy_step` on static 512k tiles)
        grid_evals: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        if latent_ce_grid is not None:
            S_b = int(inputs["spec_valid"].shape[0])
            live_1 = torch.ones((S_b, 1), dtype=torch.bool, device=dev)
            has_1 = torch.ones((S_b,), dtype=torch.float32, device=dev)
            G_len = len(latent_ce_grid)
            with torch.autocast(dev.type, enabled=False):
                ce_grid_vec = torch.tensor(latent_ce_grid, dtype=torch.float32, device=dev).view(G_len, 1)
                has_g = torch.ones((G_len,), dtype=torch.float32, device=dev)
                ge_all, be_all = self.model.energy_cond(ce_grid_vec, has_g)  # (G, 1, D)
            grid_evals = []
            for g_i, g_val in enumerate(latent_ce_grid):
                cap_g = self._grid_energy_step(h_in, ge_all[g_i : g_i + 1, 0], be_all[g_i : g_i + 1, 0])
                with torch.autocast(dev.type, enabled=False):
                    rl_g = segment_lse_2d(cap_g, pair_row_l, R_rows, presorted=False, all_finite=True).view(
                        1, R_rows, ITEMS
                    )
                ce_g = torch.full((S_b, 1), float(g_val), dtype=torch.float32, device=dev)
                t_g = self.model.noise_logits(
                    indexed,
                    cond_base,
                    ce_eff=ce_g,
                    live=live_1,
                    has_ce=has_1,
                    peak_valid=peak_keep if denoise_on else None,
                )
                grid_evals.append((rl_g, t_g))

        with torch.autocast(dev.type, enabled=False):
            iv = inputs["item_valid"]
            trans = (
                self.model.obs.transmission(row_mass, spec_pmz, inputs["row_spec"], inputs["domain_id"], presorted=False)
                if latent_ce_grid is not None
                else None
            )
            log_p_det, item_valid = self.model.combine_energies_and_observe(
                row_logits_k,
                iv,
                row_mass,
                spec_pmz,
                inputs["row_spec"],
                inputs["domain_id"],
                live,
                log_pi,
                f_obs,
                presorted=False,
                trans=trans,
            )
            ep = inputs["e_peak"]
            ei = inputs["e_item"]
            dm = inputs["e_dmz"].float()
            mz = inputs["e_mz"].float()
            off_c = self.model.obs.offset_ppm.float().contiguous()
            lsp_c = self.model.obs.log_sigma_ppm.float().contiguous()
            lsa_c = self.model.obs.log_sigma_abs.float().contiguous()
            if dev.type == "cuda":
                rl_c = log_p_det.contiguous()
                t_c = t.contiguous()
                rs_c = inputs["row_spec"].contiguous()
                ps_c = inputs["peak_spec"].contiguous()
                ws_c = w_safe.contiguous()
                dom_c = inputs["domain_id"].contiguous()
                mode_c = inputs["mode"].contiguous()
                lr_c = inputs["log_range"].float().contiguous()
                ep_c = ep.contiguous()
                ei_c = ei.contiguous()
                sv_c = inputs["spec_valid"].contiguous()
                edge_out, *_ = _edge_op(
                    rl_c, t_c, iv, rs_c, ps_c, ws_c, dom_c, mode_c, lr_c,
                    ep_c, ei_c, dm.contiguous(), mz.contiguous(),
                    off_c, lsp_c, lsa_c, sv_c, None, True, False, False,
                )
                spec_ll = edge_out[:, 0]
            else:
                lik = mixture_likelihood(
                    inputs | {"peak_w": w_safe},
                    log_p_det,
                    t,
                    off_c,
                    lsp_c,
                    lsa_c,
                    per_peak=True,
                )
                spec_ll = lik["spec_ll"]

            q_dummy = int(inputs["peak_spec"].shape[0]) - 1
            n_edges = (ep < q_dummy).sum().to(torch.int64)
            smooth_log_m, unmatched = self.model.censored_absence_score(
                log_p_det,
                item_valid,
                ei,
                n_edges,
                inputs["row_spec"],
                inputs["spec_valid"],
                presorted=False,
                e_peak=ep if denoise_on else None,
                peak_keep=peak_keep if denoise_on else None,
            )
            bilat = spec_ll + self.model.cfg.absence_weight * smooth_log_m
            if grid_evals is not None:
                S_b = int(inputs["spec_valid"].shape[0])
                G = len(grid_evals)
                ce_mat = torch.empty((S_b, 1 + G), dtype=torch.float32, device=dev)
                ce_mat[:, 0] = bilat.float()
                lp_1 = torch.zeros((S_b, 1), dtype=torch.float32, device=dev)
                for g_i, (rl_g, t_g) in enumerate(grid_evals):
                    lpd_g, iv_g = self.model.combine_energies_and_observe(
                        rl_g, iv, row_mass, spec_pmz, inputs["row_spec"], inputs["domain_id"],
                        live_1, lp_1, f_obs, presorted=False, trans=trans,
                    )
                    if dev.type == "cuda":
                        eo_g, *_ = _edge_op(
                            lpd_g.contiguous(), t_g.contiguous(), iv, rs_c, ps_c, ws_c, dom_c, mode_c, lr_c,
                            ep_c, ei_c, dm.contiguous(), mz.contiguous(),
                            off_c, lsp_c, lsa_c, sv_c, None, True, False, False,
                        )
                        sll_g = eo_g[:, 0]
                    else:
                        sll_g = mixture_likelihood(
                            inputs | {"peak_w": w_safe}, lpd_g, t_g, off_c, lsp_c, lsa_c, per_peak=True
                        )["spec_ll"]
                    sm_g, _ = self.model.censored_absence_score(
                        lpd_g, iv_g, ei, n_edges, inputs["row_spec"], inputs["spec_valid"],
                        presorted=False, e_peak=ep if denoise_on else None, peak_keep=peak_keep if denoise_on else None,
                    )
                    ce_mat[:, 1 + g_i] = (sll_g + self.model.cfg.absence_weight * sm_g).float()
                return bilat, unmatched, ce_mat
            if not with_ppm_tta:
                return bilat, unmatched

            S = int(inputs["spec_valid"].shape[0])
            ppm_mat = torch.empty((S, len(DELTA_PPM_GRID)), dtype=torch.float32, device=dev)
            for d_idx, dppm in enumerate(DELTA_PPM_GRID):
                if dppm == 0.0:
                    ppm_mat[:, d_idx] = spec_ll.float()
                    continue
                dm_shift = (dm - float(dppm) * 1e-6 * mz).contiguous()
                if dev.type == "cuda":
                    o_p, *_ = _edge_op(
                        rl_c, t_c, iv, rs_c, ps_c, ws_c, dom_c, mode_c, lr_c,
                        ep_c, ei_c, dm_shift, mz.contiguous(),
                        off_c, lsp_c, lsa_c, sv_c, None, True, False, False,
                    )
                    ppm_mat[:, d_idx] = o_p[:, 0].float()
                else:
                    lik_p = mixture_likelihood(
                        inputs | {"peak_w": w_safe, "e_dmz": dm_shift},
                        log_p_det,
                        t,
                        off_c,
                        lsp_c,
                        lsa_c,
                        per_peak=True,
                    )
                    ppm_mat[:, d_idx] = lik_p["spec_ll"].float()
            return bilat, smooth_log_m, unmatched, ppm_mat


def _run_forward_v5_live_core(
    fwd5_ckpt: Path,
    cands_df: pl.DataFrame,
    q_to_spectra: Mapping[int, list[int]],
    spectra_store,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    workers: int,
    *,
    pair_budget: int = 512_000,
    with_ppm_tta: bool = False,
    with_latent_ce: bool = False,
    latent_ce_cfg=None,
    ce_posteriors_in: Mapping[int, np.ndarray] | None = None,
    ce_posteriors_out: dict[int, np.ndarray] | None = None,
    preloaded_state: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Shared FP16/BF16-safe `Forward-v5-Physics` live scorer returning `(tta_bilat, stock_bilat, mean_unm, report)`."""
    from concurrent.futures import ThreadPoolExecutor

    from casmi import compile_cache
    from casmi.batchbuf import views
    from casmi.config import apply_overrides
    from casmi.device import cuda_autocast
    from casmi.forward.data import item_costs
    from casmi.forward.latent_ce import AnchoredLatentCEConfig, infer_anchored_latent_ce_bag
    from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
    from casmi.forward.score import PackedItems, candidate_store
    from casmi.forward.train import TrainConfig, fit_batch_shape, make_collator

    if with_latent_ce and with_ppm_tta:
        raise ValueError("with_latent_ce and with_ppm_tta are mutually exclusive")
    lce_cfg = (latent_ce_cfg if latent_ce_cfg is not None else AnchoredLatentCEConfig()) if with_latent_ce else None

    t0 = time.monotonic()
    workers = compile_cache.pool_size(workers)
    if device.type == "cuda":
        torch.empty(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)
    state = preloaded_state if preloaded_state is not None else torch.load(fwd5_ckpt, map_location="cpu", weights_only=False)
    config = state["config"]
    train_cfg = TrainConfig()
    apply_overrides(train_cfg, config, ignore_unknown=True)
    mcfg = PhysicsV5Config(**config["model"])
    train_cfg.model = mcfg
    model = ForwardPhysicsV5(mcfg).to(device).eval()
    weights = state.get("weights") if "weights" in state else state["model"]
    model.load_state_dict(weights, strict=True)
    del state, weights
    load_s = time.monotonic() - t0

    t_cs = time.monotonic()
    store, mol_idx = candidate_store(cands_df["smiles"].to_list(), workers)
    cand_store_cpu_s = time.monotonic() - t_cs

    qids = [int(q) for q in cands_df["qid"].to_list()]
    q_scans_clean = _filter_valid_forward_scans(q_to_spectra, spectra_store)
    ok = (store.status[mol_idx] != 2) & np.fromiter((len(q_scans_clean.get(q, ())) > 0 for q in qids), bool, len(qids))
    ok_indices = np.flatnonzero(ok)

    tta_full = np.full(len(cands_df), np.nan, dtype=np.float64)
    stock_full = np.full(len(cands_df), np.nan, dtype=np.float64)
    unm_full = np.full(len(cands_df), np.nan, dtype=np.float64)
    t_gpu = time.monotonic()

    if len(ok_indices):
        items = [(int(mol_idx[i]), q_scans_clean[qids[i]]) for i in ok_indices.tolist()]
        first = np.cumsum([0, *(len(specs) for _, specs in items)], dtype=np.int64)
        total_inst = int(first[-1])
        inst_item = np.empty(total_inst, dtype=np.int64)
        inst_scan = np.empty(total_inst, dtype=np.int64)
        for item_i, (_, specs) in enumerate(items):
            inst_item[first[item_i] : first[item_i + 1]] = item_i
            inst_scan[first[item_i] : first[item_i + 1]] = specs

        R = train_cfg.spectra_per_mol
        units = [
            (first[i] + np.arange(j, min(j + R, len(specs)), dtype=np.int64), m, specs[j : j + R])
            for i, (m, specs) in enumerate(items)
            for j in range(0, len(specs), R)
        ]
        # Hybrid/exact-DAG models use SM75+ Triton Flash DAG attention (0 MiB mask VRAM), allowing full
        # 512k tiles safely even on 16 GiB T4; only clamp to 128k if neither Flex nor Triton run attn applies.
        from casmi.forward.cascade import _can_flex_cascade, supports_triton_run_attn

        needs_dag_clamp = bool(mcfg.frag_cascade_dag)
        head_dim_v5 = mcfg.d_pair // max(1, mcfg.frag_heads)
        has_zero_mask_dag = device.type == "cuda" and (
            _can_flex_cascade(device) or supports_triton_run_attn(device, head_dim_v5, amp_dtype)
        )
        if needs_dag_clamp and not has_zero_mask_dag:
            total_vram_gib = (
                torch.cuda.get_device_properties(device).total_memory / (1024**3) if device.type == "cuda" else 0.0
            )
            eff_budget = min(pair_budget, 128_000) if total_vram_gib <= 20.5 else min(pair_budget, 512_000)
        elif needs_dag_clamp:
            eff_budget = min(pair_budget, 512_000)
        else:
            eff_budget = pair_budget
        n_peaks = np.diff(spectra_store.peak_off)
        costs = item_costs(store, n_peaks, [(m, specs) for _, m, specs in units], train_cfg.max_peaks)
        shape = fit_batch_shape(costs, train_cfg, min(train_cfg.pair_budget, eff_budget))
        collator = make_collator(spectra_store, shape, train_cfg)
        collator.cache_scans(s for q in set(qids) for s in q_scans_clean.get(q, ()))
        ds = PackedItems(store, collator, units, costs)
        static = StaticBatch(shape, device) if device.type == "cuda" else None
        layout, _ = shape.layout()
        v5_mod = _V5PackedModule(
            model,
            default_with_ppm_tta=with_ppm_tta,
            default_latent_ce_grid=lce_cfg.ce_grid if lce_cfg is not None else None,
        ).eval()
        # Route compilation through casmi.cuda_graph.compiled to uphold budgeted-compile contract.
        # On SM75 / FP16 (`_can_flex_cascade(device) == False`), `_packed_dag_sdpa` / `_build_packed_sdpa_plan`
        # run data-dependent `.tolist()` bucketing per batch, causing Dynamo graph breaks / `FailOnRecompileLimitHit`
        # if the whole trunk is compiled. Keep the trunk eager on non-flex paths and compile only the lightweight
        # static-shape energy/grid decoders (`_energy_step`, `_grid_energy_step`), matching `score_forward_tta_live`.
        if device.type == "cuda":
            from casmi.cuda_graph import compiled as cg_compiled
            from casmi.forward.cascade import _can_flex_cascade

            if _can_flex_cascade(device):
                v5_fn = cg_compiled(v5_mod, variants=4, dynamic=False)
            else:
                v5_mod._energy_step = cg_compiled(v5_mod._energy_step, variants=4, dynamic=False)
                v5_mod._grid_energy_step = cg_compiled(v5_mod._grid_energy_step, variants=4, dynamic=False)
                v5_fn = v5_mod
        else:
            v5_fn = v5_mod

        need_peak_mz = (mcfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")) or bool(mcfg.use_latent_ce)
        pin_mem = device.type == "cuda"
        pmz_table = np.asarray(spectra_store.precursor_mz, dtype=np.float64)
        scan_mz_map = {int(s): sc.mz for s, sc in collator._scans.items()} if need_peak_mz else {}
        scan_ch_map = {int(s): int(sc.charge) for s, sc in collator._scans.items()} if need_peak_mz else {}
        cuda_idx = (
            (device.index if device.index is not None else torch.cuda.current_device())
            if device.type == "cuda"
            else None
        )
        dev_indexed = torch.device("cuda", cuda_idx) if cuda_idx is not None else device

        def _prep_next(it):
            if pin_mem and cuda_idx is not None:
                torch.cuda.set_device(cuda_idx)
            item = next(it, None)
            if item is None:
                return None
            owner_inst = item["owner"].numpy()
            n = int(item["n_spectra"])
            scans_b = inst_scan[owner_inst]
            spmz_t = torch.zeros(shape.spectra, dtype=torch.float64, pin_memory=pin_mem)
            spmz_t[:n].copy_(torch.from_numpy(pmz_table[scans_b]))
            peak_mz_t = None
            spec_charge_t = None
            if need_peak_mz:
                peak_mz_t = torch.zeros(shape.peaks, dtype=torch.float64, pin_memory=pin_mem)
                sc_t = torch.zeros(shape.spectra, dtype=torch.int32, pin_memory=pin_mem)
                pos = 0
                sc_arr = sc_t.numpy()
                pmz_np = peak_mz_t.numpy()
                for idx_s, s in enumerate(scans_b.tolist()):
                    mz_s = scan_mz_map[s]
                    ln = len(mz_s)
                    pmz_np[pos : pos + ln] = mz_s
                    pos += ln
                    sc_arr[idx_s] = scan_ch_map[s]
                spec_charge_t = sc_t
            return item, owner_inst, n, spmz_t, peak_mz_t, spec_charge_t

        def _iter_v5():
            it = iter(ds)
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(_prep_next, it)
                while True:
                    packed = fut.result()
                    if packed is None:
                        break
                    fut = pool.submit(_prep_next, it)
                    yield packed

        elem_masses_t = torch.as_tensor(ELEMENT_MASSES, dtype=torch.float64, device=dev_indexed)
        spmz_dev = torch.zeros(shape.spectra, dtype=torch.float64, device=dev_indexed)
        peak_mz_dev = torch.zeros(shape.peaks, dtype=torch.float64, device=dev_indexed) if need_peak_mz else None
        spec_charge_dev = torch.zeros(shape.spectra, dtype=torch.int32, device=dev_indexed) if need_peak_mz else None

        stock_inst = np.empty(total_inst, dtype=np.float32)
        unm_inst = np.empty(total_inst, dtype=np.float32)
        sm_inst = np.empty(total_inst, dtype=np.float32) if with_ppm_tta else None
        ppm_inst = np.empty((total_inst, len(DELTA_PPM_GRID)), dtype=np.float32) if with_ppm_tta else None
        lce_inst = np.empty((total_inst, 1 + len(lce_cfg.ce_grid)), dtype=np.float32) if lce_cfg is not None else None

        # Pre-allocate device row_mass buffer (shape.item_rows) + pinned CPU ring buffers with per-slot CUDA events
        row_mass_dev = torch.zeros(shape.item_rows, dtype=torch.float64, device=dev_indexed)
        ring_slots = 4
        ring_ll = [torch.empty(shape.spectra, dtype=torch.float32, pin_memory=pin_mem) for _ in range(ring_slots)]
        ring_unm = [torch.empty(shape.spectra, dtype=torch.float32, pin_memory=pin_mem) for _ in range(ring_slots)]
        ring_lce = (
            [torch.empty((shape.spectra, 1 + len(lce_cfg.ce_grid)), dtype=torch.float32, pin_memory=pin_mem) for _ in range(ring_slots)]
            if lce_cfg is not None
            else None
        )
        ring_sm = [torch.empty(shape.spectra, dtype=torch.float32, pin_memory=pin_mem) for _ in range(ring_slots)] if with_ppm_tta else None
        ring_ppm = (
            [torch.empty((shape.spectra, len(DELTA_PPM_GRID)), dtype=torch.float32, pin_memory=pin_mem) for _ in range(ring_slots)]
            if with_ppm_tta
            else None
        )
        pending_cpu: list[tuple[torch.cuda.Event | None, np.ndarray, int, int, bool]] = []

        def _flush_pending() -> None:
            for ev, o_i, n_i, slot_i, has_unm in pending_cpu:
                if ev is not None:
                    ev.synchronize()
                stock_inst[o_i] = ring_ll[slot_i][:n_i].numpy()
                unm_inst[o_i] = ring_unm[slot_i][:n_i].numpy() if has_unm else 0.0
                if lce_inst is not None and ring_lce is not None:
                    lce_inst[o_i] = ring_lce[slot_i][:n_i].numpy()
                if with_ppm_tta and sm_inst is not None and ppm_inst is not None and ring_sm is not None and ring_ppm is not None:
                    sm_inst[o_i] = ring_sm[slot_i][:n_i].numpy()
                    ppm_inst[o_i] = ring_ppm[slot_i][:n_i].numpy()
            pending_cpu.clear()

        with torch.inference_mode():
            for batch, owner_inst, n, spmz_h, peak_mz_h, spec_charge_h in _iter_v5():
                if static is not None:
                    static.load(batch["buf"])
                    inputs = static.views
                else:
                    inputs = views(batch["buf"].to(dev_indexed, non_blocking=True), layout)

                R_rows = int(inputs["row_spec"].shape[0])
                f_mass = inputs["formula_vec"].double() @ elem_masses_t
                pf = inputs["pair_frag"].long()
                pr = inputs["pair_row"].long()
                fid = inputs["frag_formula"][pf].long()
                row_mass = row_mass_dev[:R_rows]
                row_mass.zero_()
                row_mass[pr] = f_mass[fid]
                spmz_dev.copy_(spmz_h, non_blocking=True)
                if need_peak_mz and peak_mz_dev is not None and spec_charge_dev is not None and peak_mz_h is not None and spec_charge_h is not None:
                    peak_mz_dev.copy_(peak_mz_h, non_blocking=True)
                    spec_charge_dev.copy_(spec_charge_h, non_blocking=True)

                with cuda_autocast(dev_indexed, amp_dtype):
                    if lce_cfg is not None:
                        b_ll, b_unm, b_lce = v5_fn(inputs, row_mass, spmz_dev, peak_mz_dev, spec_charge_dev)
                        b_sm = b_ppm = None
                    elif with_ppm_tta:
                        b_ll, b_sm, b_unm, b_ppm = v5_fn(inputs, row_mass, spmz_dev, peak_mz_dev, spec_charge_dev)
                        b_lce = None
                    else:
                        b_ll, b_unm = v5_fn(inputs, row_mass, spmz_dev, peak_mz_dev, spec_charge_dev)
                        b_sm = b_ppm = b_lce = None

                slot_i = len(pending_cpu)
                ring_ll[slot_i][:n].copy_(b_ll[:n].float(), non_blocking=pin_mem)
                has_unm = b_unm is not None
                if has_unm:
                    ring_unm[slot_i][:n].copy_(b_unm[:n].float(), non_blocking=pin_mem)
                if ring_lce is not None and b_lce is not None:
                    ring_lce[slot_i][:n].copy_(b_lce[:n].float(), non_blocking=pin_mem)
                if with_ppm_tta and ring_sm is not None and ring_ppm is not None and b_sm is not None and b_ppm is not None:
                    ring_sm[slot_i][:n].copy_(b_sm[:n].float(), non_blocking=pin_mem)
                    ring_ppm[slot_i][:n].copy_(b_ppm[:n].float(), non_blocking=pin_mem)
                ev = torch.cuda.Event() if pin_mem else None
                if ev is not None:
                    ev.record(torch.cuda.current_stream(dev_indexed))
                pending_cpu.append((ev, owner_inst, n, slot_i, has_unm))
                if len(pending_cpu) >= ring_slots:
                    _flush_pending()

            if pending_cpu:
                _flush_pending()

        if not np.isfinite(stock_inst).all():
            raise RuntimeError("score_forward_v5_live produced nonfinite bilateral_ll values")
        if lce_inst is not None and not np.isfinite(lce_inst).all():
            raise RuntimeError("score_forward_v5_live produced nonfinite latent-CE values")
        if with_ppm_tta and (not np.isfinite(ppm_inst).all() or not np.isfinite(sm_inst).all()):
            raise RuntimeError("score_forward_v5_live produced nonfinite TTA values")

        # Sum stock bilateral_ll per item
        stock_item = np.bincount(inst_item, weights=stock_inst.astype(np.float64), minlength=len(items))
        cnt_item = np.bincount(inst_item, minlength=len(items)).clip(min=1)
        unm_item = np.bincount(inst_item, weights=unm_inst.astype(np.float64), minlength=len(items)) / cnt_item
        stock_full[ok_indices] = stock_item
        unm_full[ok_indices] = unm_item

        if lce_cfg is not None and lce_inst is not None:
            q_to_items: dict[int, list[int]] = {}
            for item_i, orig_i in enumerate(ok_indices.tolist()):
                q_to_items.setdefault(qids[orig_i], []).append(item_i)
            for q, item_list in q_to_items.items():
                scans_q = q_scans_clean[q]
                S_q = len(scans_q)
                K_q = len(item_list)
                mat = np.empty((K_q, S_q), dtype=np.int64)
                for k_i, item_i in enumerate(item_list):
                    mat[k_i] = np.arange(first[item_i], first[item_i + 1], dtype=np.int64)
                L_bag = lce_inst[mat].astype(np.float64)
                frozen_q = ce_posteriors_in.get(int(q)) if ce_posteriors_in is not None else None
                if frozen_q is not None:
                    q_se = np.asarray(frozen_q, dtype=np.float64)
                    if q_se.shape != (S_q, L_bag.shape[-1]):
                        raise RuntimeError(
                            f"Frozen Latent-CE posterior shape {q_se.shape} != expected {(S_q, L_bag.shape[-1])} for qid={q}"
                        )
                    if not np.isfinite(q_se).all():
                        raise RuntimeError(f"Frozen Latent-CE posterior has nonfinite entries for qid={q}")
                    sc_lce = np.sum(L_bag * q_se[None, :, :], axis=(1, 2))
                else:
                    ce_q = np.asarray(spectra_store.ce[scans_q], dtype=np.float32)
                    has_ce_q = (np.isfinite(ce_q) & (ce_q > 0.0)).any(axis=-1)
                    sc_lce, q_se = infer_anchored_latent_ce_bag(L_bag, has_ce_q, lce_cfg)
                if ce_posteriors_out is not None:
                    ce_posteriors_out[int(q)] = np.asarray(q_se, dtype=np.float64)
                if not np.isfinite(sc_lce).all():
                    raise RuntimeError(f"infer_anchored_latent_ce_bag produced nonfinite scores for qid={q}")
                tta_full[ok_indices[item_list]] = sc_lce
        elif with_ppm_tta and ppm_inst is not None and sm_inst is not None:
            q_to_items: dict[int, list[int]] = {}
            for item_i, orig_i in enumerate(ok_indices.tolist()):
                q_to_items.setdefault(qids[orig_i], []).append(item_i)
            for q, item_list in q_to_items.items():
                S_q = len(q_scans_clean[q])
                K_q = len(item_list)
                mat = np.empty((K_q, S_q), dtype=np.int64)
                for k_i, item_i in enumerate(item_list):
                    mat[k_i] = np.arange(first[item_i], first[item_i + 1], dtype=np.int64)
                sc_tta = _eb_ppm_aggregate_bag(
                    ppm_inst[mat].astype(np.float64),
                    sm_inst[mat].astype(np.float64),
                    absence_weight=float(mcfg.absence_weight),
                )
                tta_full[ok_indices[item_list]] = sc_tta
        else:
            tta_full[ok_indices] = stock_item

    gpu_infer_s = time.monotonic() - t_gpu
    peak_gib = (torch.cuda.max_memory_reserved(device) / 2**30) if device.type == "cuda" else 0.0
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return tta_full, stock_full, unm_full, {
        "wall_s": round(time.monotonic() - t0, 2),
        "load_s": round(load_s, 2),
        "cand_store_cpu_s": round(cand_store_cpu_s, 2),
        "gpu_infer_s": round(gpu_infer_s, 2),
        "peak_vram_gib": round(peak_gib, 3),
        "rows_scored": int(np.isfinite(tta_full).sum()),
        "rows_total": len(cands_df),
        "with_ppm_tta": bool(with_ppm_tta),
        "with_latent_ce": bool(with_latent_ce),
        "denoise_mode": str(mcfg.denoise_mode),
        "use_latent_ce": bool(mcfg.use_latent_ce),
        "nan_count": int(np.isnan(tta_full[ok]).sum()) if len(ok_indices) else 0,
    }


def score_forward_v5_tta_live(
    fwd5_ckpt: Path,
    cands_df: pl.DataFrame,
    q_to_spectra: Mapping[int, list[int]],
    spectra_store,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    workers: int,
    *,
    with_ppm_tta: bool = True,
    with_latent_ce: bool = False,
    latent_ce_cfg=None,
    ce_posteriors_in: Mapping[int, np.ndarray] | None = None,
    ce_posteriors_out: dict[int, np.ndarray] | None = None,
    pair_budget: int = 512_000,
    preloaded_state: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Drop-in `ForwardPhysicsV5` live scorer with optional `delta_ppm` TTA or anchored trunk-once Latent-CE.

    Returns `(tta_bilat, stock_bilat, mean_unmatched, report)` matching `score_forward_tta_live`'s 4-tuple API.
    """
    return _run_forward_v5_live_core(
        fwd5_ckpt,
        cands_df,
        q_to_spectra,
        spectra_store,
        device,
        amp_dtype,
        workers,
        pair_budget=pair_budget,
        with_ppm_tta=with_ppm_tta,
        with_latent_ce=with_latent_ce,
        latent_ce_cfg=latent_ce_cfg,
        ce_posteriors_in=ce_posteriors_in,
        ce_posteriors_out=ce_posteriors_out,
        preloaded_state=preloaded_state,
    )


def score_forward_v5_live(
    fwd5_ckpt: Path,
    cands_df: pl.DataFrame,
    q_to_spectra: Mapping[int, list[int]],
    spectra_store,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    workers: int,
    *,
    pair_budget: int = 512_000,
) -> tuple[np.ndarray, dict]:
    """Live FP16/BF16-safe `Forward-v5-Physics` (`bilateral_ll`) scorer on candidate slates."""
    _, stock_full, _, report = _run_forward_v5_live_core(
        fwd5_ckpt,
        cands_df,
        q_to_spectra,
        spectra_store,
        device,
        amp_dtype,
        workers,
        pair_budget=pair_budget,
        with_ppm_tta=False,
    )
    return stock_full, report
