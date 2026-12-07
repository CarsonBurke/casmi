"""Training & profiling CLI for SpecUni v1 (profile, stage1, stage2a, stage2b).

All training uses strictly V4 zero-exposure sealed packs with ZERO data rebuilds:
  - Warm-start: `runs/forward/v5-physics-v3/ema_fixed.pt`
  - Stage 1:    `data/tmp/ionize_bayes_20261129/sidecar/` + `data/molstore/corpus/`
  - Stage 2a:   `data/tmp/iso_unified_20261124/lists-s3-strict/` + `data/e2s/kmine2/{packed,spectra}`
  - Stage 2b:   `data/tmp/iso_rag_20261125/v4-flash-sidecars/fit-r25`
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from casmi.cache import release_random
from casmi.checkpoint import save_atomic
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.ionize.features import PackedGraphs
from casmi.ionize.model import (
    ADDUCT_POLARITY,
    SLICE_ALPHA,
    SLICE_CE_BPI,
    SLICE_DLOGSIG,
    SLICE_PREC_LOGIT,
    SLICE_PRESENCE,
    eval_ce_curve_torch,
    eval_step_curve_torch,
    student_t_log_prob,
)
from casmi.ionize.train import _adduct_ce_term_torch, _load_csr, _within_formula_pair_nll
from casmi.isoformer.library_data import LibrarySidecar, move_library
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import (
    DOMAIN_REBALANCE_WEIGHTS,
    ROOT,
    FastBagPacker,
    apply_single_scan_bag_dropout,
    compute_adduct_bag_weights,
    compute_domain_bag_weights,
    pack_corpus_mols_for_graphormer,
    run_unified_step_from_raw,
    sample_weighted_epoch_order,
)
from casmi.specuni.losses import (
    build_l2sp_anchors,
    build_specuni_param_groups,
    compute_l2sp,
    compute_specuni_loss,
)
from casmi.specuni.model import SpecUni

V5_RUN_DIR = ROOT / "runs/forward/v5-physics-v3"
V5_CKPT = V5_RUN_DIR / "ema_fixed.pt"
IONIZE_SIDECAR = ROOT / "data/tmp/ionize_bayes_20261129/sidecar"
CORPUS_MOLSTORE = ROOT / "data/molstore/corpus"
S3_STRICT_DIR = ROOT / "data/tmp/iso_unified_20261124/lists-s3-strict"
KMINE2_PACKED = ROOT / "data/tmp/iso_unified_20261124/switch-pack/packed"
KMINE2_SPECTRA = ROOT / "data/e2s/kmine2/spectra"
FIT_R25_SIDECAR = ROOT / "data/tmp/iso_rag_20261125/v4-flash-sidecars/fit-r25"
FIT_R4_SIDECAR = ROOT / "data/tmp/iso_rag_20261125/v4-flash-sidecars/fit-r4"


def _build_adduct_map(spectra: PackedSpectra, target_adducts: list[str]) -> np.ndarray | None:
    """Map PackedSpectra adduct IDs to Forward-v5-Physics-v3's adduct vocabulary."""
    if not target_adducts or not hasattr(spectra, "adducts") or spectra.adducts is None:
        return None
    t2i = {a: i for i, a in enumerate(target_adducts)}
    src = spectra.adducts.names if hasattr(spectra.adducts, "names") else list(spectra.adducts)
    fallback = t2i.get("[M+H]+", 0)
    return np.asarray([t2i.get(a, fallback) for a in src], dtype=np.int32)


def _apply_c1_gate_exact_eligible(lib_ev):
    """Gate `same_key` by confirmed C1 evidence (`active & n_matched >= 2`, fail-closed when C1 is absent)."""
    if lib_ev is None:
        return lib_ev
    if lib_ev.c1_feat is None:
        return lib_ev._replace(same_key=torch.zeros_like(lib_ev.same_key))
    nm2_thr = float(math.log1p(2.0) / 3.0) - 1e-5
    c1_ok = (lib_ev.c1_feat[..., 4] > 0.5) & (lib_ev.c1_feat[..., 2] >= nm2_thr)
    return lib_ev._replace(same_key=lib_ev.same_key & c1_ok[:, :, None])


def _load_v4_fit_veto_ids(root: Path = ROOT) -> set[int]:
    """Fail-closed load of V4 copy-witness `blocked-fit-bags.parquet` bag_ids."""
    blk_path = root / "data/tmp/iso_rag_20261125/v4-flash-sidecars/blocked-fit-bags.parquet"
    if not blk_path.is_file():
        raise FileNotFoundError(f"Required V4 fit-bag veto file missing: {blk_path}")
    return {int(x) for x in pl.read_parquet(blk_path)["bag_id"].to_list()}


def verify_sidecar_embargo_manifest(
    sidecar_dir: Path,
    *,
    require_v4_clean: bool = True,
    require_h2_mask_sha256: str | None = None,
) -> dict:
    """Fail-closed verification of sidecar `manifest.json` V4 & opaque-H2 donor-owner/scan embargo receipts."""
    mf_path = Path(sidecar_dir) / "manifest.json"
    if not mf_path.is_file():
        raise FileNotFoundError(f"Sidecar manifest missing (fail-closed): {mf_path}")
    mf = json.loads(mf_path.read_text())
    meta = mf.get("inputs", {}).get("sev2_union", mf.get("sev2_union", mf))
    if require_v4_clean:
        v4_lc = meta.get("v4_leak_check", None)
        if v4_lc != 0:
            raise RuntimeError(
                f"Sidecar {sidecar_dir} failed V4 embargo check (v4_leak_check={v4_lc!r} != 0)"
            )
    if require_h2_mask_sha256 is not None:
        h2_lc = meta.get("h2_mask_leak_check", None)
        h2_sha = meta.get("h2_embargo_mask_sha256", None)
        if h2_lc != 0 or h2_sha != require_h2_mask_sha256:
            raise RuntimeError(
                f"Sidecar {sidecar_dir} failed opaque-H2 donor embargo check: "
                f"h2_mask_leak_check={h2_lc!r}, h2_embargo_mask_sha256={h2_sha!r} "
                f"(expected 0 and {require_h2_mask_sha256!r}). Rebuild sidecar with --h2-embargo-filter."
            )
    return meta


def plan_frag_bounded_pass0_units(
    bags: list[dict],
    frag_off: np.ndarray | None,
    *,
    max_bags: int,
    max_frags: int = 160_000,
) -> list[dict]:
    """Plan Pass-0 bag units capping BOTH multi-bag slices AND oversized singleton bags at `<= max_frags`."""
    if frag_off is None:
        return [
            {"kind": "range", "i0": i0, "i1": min(i0 + max_bags, len(bags))}
            for i0 in range(0, len(bags), max_bags)
        ]
    units: list[dict] = []
    s0 = 0
    cur_f = 0
    n_bags = len(bags)
    for i_b, b_d in enumerate(bags):
        rows_l = b_d["rows"]
        r_arr = np.asarray(rows_l, dtype=np.int64)
        cand_f = (frag_off[r_arr + 1] - frag_off[r_arr]).astype(np.int64) if len(r_arr) else np.zeros(0, dtype=np.int64)
        bf = int(cand_f.sum())
        if bf > max_frags and len(rows_l) > 1:
            if i_b > s0:
                units.append({"kind": "range", "i0": s0, "i1": i_b})
            # Split oversized singleton bag into candidate sub-bags <= max_frags each
            fids_l = b_d["formula_ids"]
            t_orig = int(b_d.get("truth_idx", -1))
            sub_slots: list[int] = []
            sub_f = 0
            chunk_idx = 0
            for ci in range(len(rows_l)):
                cf = int(cand_f[ci])
                if sub_slots and (sub_f + cf > max_frags):
                    t_sub = sub_slots.index(t_orig) if t_orig in sub_slots else -1
                    units.append(
                        {
                            "kind": "singleton_split",
                            "bag_idx": i_b,
                            "chunk_idx": chunk_idx,
                            "slots": list(sub_slots),
                            "bag": {
                                **b_d,
                                "rows": [rows_l[j] for j in sub_slots],
                                "formula_ids": [fids_l[j] for j in sub_slots],
                                "truth_idx": t_sub,
                                "bag_has_truth": bool(b_d.get("bag_has_truth", False)) and (t_sub >= 0),
                            },
                        }
                    )
                    chunk_idx += 1
                    sub_slots = [ci]
                    sub_f = cf
                else:
                    sub_slots.append(ci)
                    sub_f += cf
            if sub_slots:
                t_sub = sub_slots.index(t_orig) if t_orig in sub_slots else -1
                units.append(
                    {
                        "kind": "singleton_split",
                        "bag_idx": i_b,
                        "chunk_idx": chunk_idx,
                        "slots": list(sub_slots),
                        "bag": {
                            **b_d,
                            "rows": [rows_l[j] for j in sub_slots],
                            "formula_ids": [fids_l[j] for j in sub_slots],
                            "truth_idx": t_sub,
                            "bag_has_truth": bool(b_d.get("bag_has_truth", False)) and (t_sub >= 0),
                        },
                    }
                )
            s0 = i_b + 1
            cur_f = 0
        elif i_b > s0 and ((i_b - s0) >= max_bags or (cur_f + bf > max_frags)):
            units.append({"kind": "range", "i0": s0, "i1": i_b})
            s0 = i_b
            cur_f = bf
        else:
            cur_f += bf
    if s0 < n_bags:
        units.append({"kind": "range", "i0": s0, "i1": n_bags})
    return units


def _load_s3_bags(
    s3_dir: Path,
    split: str = "fit",
    max_cands: int = 16,
    max_scans: int = 12,
    seed: int = 42,
    h2_drop_keys: frozenset[str] | None = None,
    blocked_bag_ids: set[int] | None = None,
    blocked_keys: frozenset[str] | None = None,
) -> list[dict]:
    """Load `lists-s3-strict` bags into compact dicts ready for `pack_bags_to_raw`."""
    b_df = pl.read_parquet(s3_dir / "bags.parquet")
    if "split" in b_df.columns and split:
        b_df = b_df.filter(pl.col("split") == split)
    if blocked_bag_ids:
        b_df = b_df.filter(~pl.col("bag_id").is_in(sorted(blocked_bag_ids)))
    b_df = b_df.filter(pl.col("spectra").list.len() > 0)
    drop_keys: set[str] = set()
    if h2_drop_keys:
        drop_keys.update(h2_drop_keys)
    if blocked_keys:
        drop_keys.update(blocked_keys)
    if drop_keys:
        drop_l = sorted(drop_keys)
        if "truth_key" in b_df.columns:
            b_df = b_df.filter(~pl.col("truth_key").is_in(drop_l))
            if b_df.filter(pl.col("truth_key").is_in(drop_l)).height != 0:
                raise RuntimeError("S3 bag truth_key embargo check failed")
    l_df = pl.read_parquet(s3_dir / "lists_s3.parquet").join(
        b_df.select("bag_id", "bag_has_truth"), on="bag_id", how="inner"
    )
    if drop_keys:
        drop_l = sorted(drop_keys)
        k_col = "key" if "key" in l_df.columns else ("ik14" if "ik14" in l_df.columns else None)
        if k_col is not None:
            l_df = l_df.filter(~pl.col(k_col).is_in(drop_l))
            if l_df.filter(pl.col(k_col).is_in(drop_l)).height != 0:
                raise RuntimeError("S3 candidate key embargo check failed")
    # Assign integer formula IDs
    f_vocab = l_df.select("formula").unique(maintain_order=True).with_row_index("_fid")
    l_df = l_df.join(f_vocab, on="formula", how="left")
    # Cap candidates per bag keeping truth + top-ranked rivals
    l_df = (
        l_df.sort(["bag_id", "is_true", "rank"], descending=[False, True, False])
        .with_columns(pl.cum_count("row").over("bag_id").alias("_pos"))
        .filter(pl.col("_pos") <= max_cands)
        .drop("_pos")
    )
    # Group candidate lists by bag_id
    b_cols = ["bag_id", "spectra", "bag_has_truth", "qid"]
    if "adduct" in b_df.columns:
        b_cols.append("adduct")
    if "truth_key" in b_df.columns:
        b_cols.append("truth_key")
    k_col_s3 = "key" if "key" in l_df.columns else ("ik14" if "ik14" in l_df.columns else None)
    agg_exprs = [
        pl.col("row").alias("rows"),
        pl.col("_fid").alias("fids"),
        pl.col("is_true").alias("is_true"),
    ]
    if k_col_s3 is not None:
        agg_exprs.append(pl.col(k_col_s3).cast(pl.String).alias("keys"))
    grouped = (
        l_df.group_by("bag_id", maintain_order=True)
        .agg(agg_exprs)
        .join(b_df.select(b_cols), on="bag_id", how="inner")
    )
    rng = np.random.default_rng(seed)
    bags: list[dict] = []
    for row in grouped.iter_rows(named=True):
        rows_l = list(row["rows"])
        fids_l = list(row["fids"])
        true_l = list(row["is_true"])
        keys_l = list(row["keys"]) if "keys" in row and row["keys"] is not None else None
        # Shuffle candidate order so truth is never fixed at slot 0!
        perm = rng.permutation(len(rows_l))
        rows_s = [rows_l[i] for i in perm]
        fids_s = [fids_l[i] for i in perm]
        true_s = [true_l[i] for i in perm]
        t_idx = next((i for i, t in enumerate(true_s) if t), -1)
        bag_d = {
            "bag_id": int(row["bag_id"]),
            "qid": int(row["qid"]),
            "rows": rows_s,
            "formula_ids": fids_s,
            "spectra": list(row["spectra"])[:max_scans],
            "truth_idx": t_idx,
            "bag_has_truth": bool(row["bag_has_truth"]) and (t_idx >= 0),
        }
        if keys_l is not None:
            bag_d["cand_keys"] = [keys_l[i] for i in perm]
        if "truth_key" in row and row["truth_key"] is not None:
            bag_d["truth_key"] = str(row["truth_key"])
        if "adduct" in row and row["adduct"] is not None:
            bag_d["adduct"] = str(row["adduct"])
        bags.append(bag_d)
    return bags


def _move_to_dev(d: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in d.items()}


def _enable_cuda_fast_math(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def _ema_update(
    ema: SpecUni,
    model: SpecUni,
    decay: float,
    *,
    _cache: tuple[list[torch.Tensor], list[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
    with torch.no_grad():
        if _cache is None:
            pairs = [
                (ep.data, mp.data)
                for ep, mp in zip(ema.parameters(), model.parameters(), strict=True)
                if mp.requires_grad
            ]
            ema_p = [e for e, _ in pairs]
            mod_p = [m for _, m in pairs]
            bufs = list(zip(ema.buffers(), model.buffers(), strict=True))
            _cache = (ema_p, mod_p, bufs)
        ema_p, mod_p, bufs = _cache
        if ema_p:
            torch._foreach_lerp_(ema_p, mod_p, 1.0 - decay)
        for be, bm in bufs:
            be.data.copy_(bm.data)
    return _cache


class _AsyncDevicePrefetcher:
    """Double-buffered async H2D prefetcher on a dedicated CUDA transfer stream (0 ms H2D wait)."""

    def __init__(self, cpu_prefetcher: _PrefetchBatches, device: torch.device):
        self._pf = cpu_prefetcher
        self._dev = device
        self._stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self._next: tuple[dict[str, torch.Tensor], object, dict[str, torch.Tensor]] | None = None
        if self._stream is not None:
            self._enqueue()

    def _enqueue(self) -> None:
        raw_cpu, shape, meta_cpu = self._pf.next_batch()
        assert self._stream is not None
        with torch.cuda.stream(self._stream):
            raw = _move_to_dev(raw_cpu, self._dev)
            meta = _move_to_dev(meta_cpu, self._dev)
        self._next = (raw, shape, meta)

    def next_batch(self) -> tuple[dict[str, torch.Tensor], object, dict[str, torch.Tensor]]:
        if self._stream is None:
            raw_cpu, shape, meta_cpu = self._pf.next_batch()
            return _move_to_dev(raw_cpu, self._dev), shape, _move_to_dev(meta_cpu, self._dev)
        cur_stream = torch.cuda.current_stream(self._dev)
        cur_stream.wait_stream(self._stream)
        assert self._next is not None
        raw, shape, meta = self._next
        for d in (raw, meta):
            for v in d.values():
                if isinstance(v, torch.Tensor):
                    v.record_stream(cur_stream)
        self._enqueue()
        return raw, shape, meta

    def close(self) -> None:
        self._next = None
        self._pf.close()


def _parse_domain_weights(spec: str | None) -> dict[str, float]:
    """Parse `'timstof=0.85,qtof=1.40,orbitrap=1.15,itft=1.25'` over defaults."""
    out = dict(DOMAIN_REBALANCE_WEIGHTS)
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def _load_writer_hn_bags(
    hn_dir: Path,
    *,
    max_cands: int = 24,
    max_scans: int = 12,
    seed: int = 42,
) -> list[dict]:
    """Load strictly V4-clean writer-generated same-formula hard-negative bags."""
    df = pl.read_parquet(Path(hn_dir) / "bags.parquet")
    rng = np.random.default_rng(seed)
    bags: list[dict] = []
    for row in df.iter_rows(named=True):
        rows_l = list(row["rows"])[:max_cands]
        fids_l = list(row["formula_ids"])[:max_cands]
        t_idx_orig = int(row["truth_idx"])
        scans = list(row["spectra"])[:max_scans]
        if len(rows_l) < 2 or not scans or t_idx_orig < 0 or t_idx_orig >= len(rows_l):
            continue
        perm = rng.permutation(len(rows_l))
        rows_s = [rows_l[i] for i in perm]
        fids_s = [fids_l[i] for i in perm]
        t_idx = int(np.where(perm == t_idx_orig)[0][0])
        bags.append(
            {
                "bag_id": int(row["bag_id"]),
                "qid": int(row["qid"]),
                "rows": rows_s,
                "formula_ids": fids_s,
                "spectra": scans,
                "truth_idx": t_idx,
                "bag_has_truth": True,
            }
        )
    return bags


class _PrefetchBatches:
    """Background multi-threaded prefetcher using FastBagPacker with pinned host buffers (0 ms main-thread wait)."""

    def __init__(
        self,
        packer: FastBagPacker,
        bags: list[dict],
        *,
        batch_bags: int,
        c_max: int,
        s_max: int,
        perm_b: int,
        seed: int = 42,
        n_workers: int = 4,
        q_size: int = 8,
        pin: bool = True,
        bag_weights: np.ndarray | None = None,
        hn_packer: FastBagPacker | None = None,
        hn_bags: list[dict] | None = None,
        hn_frac: float = 0.0,
        expanded_source=None,
        expanded_frac: float = 0.0,
        expanded_absent_frac: float = 0.15,
        expanded_cross_formula_prob: float = 0.50,
        expanded_tanimoto_hard_frac: float = 0.50,
        libopen2_packer: FastBagPacker | None = None,
        libopen2_source=None,
        libopen2_frac: float = 0.0,
        libopen2_batch_bags: int | None = None,
        recip_pair_frac: float = 0.80,
        libopen2_absent_frac: float = 0.15,
        libopen2_cross_formula_prob: float = 0.40,
        libopen2_tanimoto_hard_frac: float = 0.55,
        single_scan_drop_prob: float = 0.0,
    ):
        import queue
        import threading
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
        from concurrent.futures import wait as futures_wait

        self._q: queue.Queue = queue.Queue(maxsize=q_size)
        self._stop = threading.Event()
        self._err_sentinel = object()
        self._done_sentinel = object()
        self._pool = ThreadPoolExecutor(max_workers=n_workers)
        use_hn = hn_packer is not None and hn_bags is not None and len(hn_bags) >= batch_bags and hn_frac > 0.0
        use_exp = expanded_source is not None and len(expanded_source) > 0 and expanded_frac > 0.0
        use_lo2 = libopen2_packer is not None and libopen2_source is not None and len(libopen2_source) > 0 and libopen2_frac > 0.0
        b_lo2 = int(libopen2_batch_bags) if (libopen2_batch_bags is not None and int(libopen2_batch_bags) > 0) else int(batch_bags)
        lo2_perm_b = max(2, b_lo2 // 2) if perm_b > 0 else 0

        def _next_order(rng: np.random.Generator) -> np.ndarray:
            if bag_weights is not None:
                return sample_weighted_epoch_order(bag_weights, rng)
            return rng.permutation(len(bags))

        def _next_exp_order(rng: np.random.Generator) -> np.ndarray:
            assert expanded_source is not None
            return sample_weighted_epoch_order(expanded_source.owner_weights, rng)

        def _next_lo2_order(rng: np.random.Generator) -> np.ndarray:
            assert libopen2_source is not None
            return sample_weighted_epoch_order(libopen2_source.owner_weights, rng)

        def _next_lo2_recip_order(rng: np.random.Generator) -> np.ndarray:
            assert libopen2_source is not None
            return sample_weighted_epoch_order(libopen2_source.recip_owner_weights, rng)

        def _shuffle_bag_cands(bag: dict, rng: np.random.Generator) -> dict:
            rows_l = bag["rows"]
            n_c = len(rows_l)
            if n_c <= 1:
                return bag
            perm = rng.permutation(n_c)
            t_orig = bag["truth_idx"]
            t_new = int(np.where(perm == t_orig)[0][0]) if 0 <= t_orig < n_c else t_orig
            return {
                **bag,
                "rows": [rows_l[i] for i in perm],
                "formula_ids": [bag["formula_ids"][i] for i in perm],
                "truth_idx": t_new,
            }

        def _producer():
            rng = np.random.default_rng(seed)
            order = _next_order(rng)
            ptr = 0
            exp_order = _next_exp_order(rng) if use_exp else None
            exp_ptr = 0
            lo2_order = _next_lo2_order(rng) if use_lo2 else None
            lo2_ptr = 0
            lo2_rec_order = _next_lo2_recip_order(rng) if use_lo2 else None
            lo2_rec_ptr = 0
            recip_gid = 1
            hn_order = rng.permutation(len(hn_bags)) if use_hn else None
            hn_ptr = 0
            futs = []
            try:
                while not self._stop.is_set():
                    while len(futs) < n_workers * 2 and not self._stop.is_set():
                        if use_lo2 and rng.random() < libopen2_frac:
                            assert lo2_order is not None and lo2_rec_order is not None and libopen2_source is not None and libopen2_packer is not None
                            n_pairs = min(b_lo2 // 2, int(round((b_lo2 * float(recip_pair_frac)) / 2.0)))
                            n_singles = b_lo2 - 2 * n_pairs
                            pair_picks: list[tuple[int, int]] = []
                            for _ in range(n_pairs):
                                if lo2_rec_ptr >= len(lo2_rec_order):
                                    lo2_rec_order = _next_lo2_recip_order(rng)
                                    lo2_rec_ptr = 0
                                pair_picks.append((int(lo2_rec_order[lo2_rec_ptr]), recip_gid))
                                lo2_rec_ptr += 1
                                recip_gid += 1
                            single_picks: list[int] = []
                            for _ in range(n_singles):
                                if lo2_ptr >= len(lo2_order):
                                    lo2_order = _next_lo2_order(rng)
                                    lo2_ptr = 0
                                single_picks.append(int(lo2_order[lo2_ptr]))
                                lo2_ptr += 1
                            w_seed = int(rng.integers(0, 2**63 - 1))

                            def _sample_and_pack_lo2(
                                pp_=pair_picks,
                                sp_=single_picks,
                                seed_=w_seed,
                                _src=libopen2_source,
                                _pk=libopen2_packer,
                            ):
                                w_rng = np.random.default_rng(seed_)
                                bb_local: list[dict] = []
                                for oid_p, rgid in pp_:
                                    bb_local.extend(
                                        _src.sample_reciprocal_pair(
                                            oid_p,
                                            w_rng,
                                            c_max=c_max,
                                            s_max=s_max,
                                            cross_formula_prob=libopen2_cross_formula_prob,
                                            recip_group_id=rgid,
                                            tanimoto_hard_frac=libopen2_tanimoto_hard_frac,
                                        )
                                    )
                                for oid_s in sp_:
                                    bb_local.append(
                                        _src.sample_bag(
                                            oid_s,
                                            w_rng,
                                            c_max=c_max,
                                            s_max=s_max,
                                            absent_frac=libopen2_absent_frac,
                                            cross_formula_prob=libopen2_cross_formula_prob,
                                            tanimoto_hard_frac=libopen2_tanimoto_hard_frac,
                                        )
                                    )
                                if single_scan_drop_prob > 0.0:
                                    bb_local = apply_single_scan_bag_dropout(bb_local, single_scan_drop_prob, w_rng)
                                return _pk.pack(bb_local, c_max=c_max, s_max=s_max, perm_b=lo2_perm_b, pin=pin)

                            futs.append(self._pool.submit(_sample_and_pack_lo2))
                        elif use_hn and rng.random() < hn_frac:
                            assert hn_order is not None and hn_bags is not None and hn_packer is not None
                            if hn_ptr + batch_bags > len(hn_order):
                                hn_order = rng.permutation(len(hn_bags))
                                hn_ptr = 0
                            bb = [_shuffle_bag_cands(hn_bags[int(i)], rng) for i in hn_order[hn_ptr : hn_ptr + batch_bags]]
                            if single_scan_drop_prob > 0.0:
                                bb = apply_single_scan_bag_dropout(bb, single_scan_drop_prob, rng)
                            hn_ptr += batch_bags
                            futs.append(
                                self._pool.submit(hn_packer.pack, bb, c_max=c_max, s_max=s_max, perm_b=perm_b, pin=pin)
                            )
                        elif use_exp:
                            assert exp_order is not None and expanded_source is not None
                            picks: list[tuple[bool, int]] = []
                            for _ in range(batch_bags):
                                if rng.random() < expanded_frac:
                                    if exp_ptr >= len(exp_order):
                                        exp_order = _next_exp_order(rng)
                                        exp_ptr = 0
                                    picks.append((True, int(exp_order[exp_ptr])))
                                    exp_ptr += 1
                                else:
                                    if ptr >= len(order):
                                        order = _next_order(rng)
                                        ptr = 0
                                    picks.append((False, int(order[ptr])))
                                    ptr += 1
                            worker_seed = int(rng.integers(0, 2**63 - 1))

                            def _sample_and_pack(
                                picks_=picks,
                                seed_=worker_seed,
                                _exp=expanded_source,
                                _bags=bags,
                            ):
                                w_rng = np.random.default_rng(seed_)
                                bb_local = []
                                for is_exp_bag, idx_val in picks_:
                                    if is_exp_bag:
                                        bb_local.append(
                                            _exp.sample_bag(
                                                idx_val,
                                                w_rng,
                                                c_max=c_max,
                                                s_max=s_max,
                                                absent_frac=expanded_absent_frac,
                                                cross_formula_prob=expanded_cross_formula_prob,
                                                tanimoto_hard_frac=expanded_tanimoto_hard_frac,
                                            )
                                        )
                                    else:
                                        bb_local.append(_shuffle_bag_cands(_bags[idx_val], w_rng))
                                if single_scan_drop_prob > 0.0:
                                    bb_local = apply_single_scan_bag_dropout(bb_local, single_scan_drop_prob, w_rng)
                                return packer.pack(bb_local, c_max=c_max, s_max=s_max, perm_b=perm_b, pin=pin)

                            futs.append(self._pool.submit(_sample_and_pack))
                        else:
                            if ptr + batch_bags > len(order):
                                order = _next_order(rng)
                                ptr = 0
                            bb = [bags[int(i)] for i in order[ptr : ptr + batch_bags]]
                            if single_scan_drop_prob > 0.0:
                                bb = apply_single_scan_bag_dropout(bb, single_scan_drop_prob, rng)
                            ptr += batch_bags
                            futs.append(
                                self._pool.submit(packer.pack, bb, c_max=c_max, s_max=s_max, perm_b=perm_b, pin=pin)
                            )
                    if futs:
                        done, _ = futures_wait(futs, return_when=FIRST_COMPLETED)
                        for fut in done:
                            futs.remove(fut)
                            res = fut.result()
                            while not self._stop.is_set():
                                try:
                                    self._q.put(res, timeout=0.5)
                                    break
                                except queue.Full:
                                    continue
            except BaseException as exc:
                import contextlib

                self._stop.set()
                # Ensure consumer wakes immediately with the worker exception instead of deadlocking
                while True:
                    try:
                        self._q.put_nowait((self._err_sentinel, exc))
                        break
                    except queue.Full:
                        with contextlib.suppress(queue.Empty):
                            self._q.get_nowait()
            finally:
                import contextlib

                for f in futs:
                    f.cancel()
                if not self._stop.is_set():
                    with contextlib.suppress(queue.Full):
                        self._q.put_nowait((self._done_sentinel, None))

        self._thr = threading.Thread(target=_producer, daemon=True)
        self._thr.start()

    def next_batch(self):
        item = self._q.get()
        if isinstance(item, tuple) and len(item) == 2:
            if item[0] is self._err_sentinel:
                raise RuntimeError(f"Prefetch worker failed: {item[1]}") from item[1]
            if item[0] is self._done_sentinel:
                raise StopIteration("Prefetch producer stopped unexpectedly")
        return item

    def close(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)


def _maybe_compile_model(model: SpecUni, enable: bool) -> None:
    """Full-graph compile all dense trunk, Head-2 pre/layers/post, full SpecUniDuelHead, Head-4, and IonizeSubHead."""
    if not enable or not torch.cuda.is_available():
        return
    torch._dynamo.config.recompile_limit = max(getattr(torch._dynamo.config, "recompile_limit", 8), 32)
    try:
        from casmi.treecross.train import _patch_inductor_sdpa_bias_constraint

        _patch_inductor_sdpa_bias_constraint()
    except Exception:
        pass
    for i in range(len(model.forward_v5.mol.layers)):
        model.forward_v5.mol.layers[i] = torch.compile(model.forward_v5.mol.layers[i], dynamic=True)  # type: ignore[assignment]
    if model.mol_graphormer is not None:
        model.mol_graphormer = torch.compile(model.mol_graphormer, dynamic=True)  # type: ignore[assignment]
    if model.forward_v5.cfg.frag_layers:
        model.forward_v5.fragment_context = torch.compile(model.forward_v5.fragment_context, dynamic=True)  # type: ignore[method-assign]
    model.forward_v5._energy_capped = torch.compile(model.forward_v5._energy_capped, dynamic=True)  # type: ignore[method-assign]
    model.forward_v5.combine_energies_and_observe = torch.compile(model.forward_v5.combine_energies_and_observe, dynamic=True)  # type: ignore[method-assign]
    model.forward_v5.censored_absence_score = torch.compile(model.forward_v5.censored_absence_score, dynamic=True)  # type: ignore[method-assign]
    model.forward_v5.noise_logits = torch.compile(model.forward_v5.noise_logits, dynamic=True)  # type: ignore[method-assign]
    model.ionize_head.forward_dense = torch.compile(model.ionize_head.forward_dense, dynamic=True)  # type: ignore[method-assign]
    model.spec = torch.compile(model.spec, dynamic=True)  # type: ignore[assignment]
    # Compile Head-2 pre-loop (inlines mist_bias, peak_comp, _cleaved_bond_features) & post-loop (_intensity_budget)
    model._head2_pre = torch.compile(model._head2_pre, dynamic=True)  # type: ignore[method-assign]
    if model.grammar_free_nl is not None:
        model.grammar_free_nl = torch.compile(model.grammar_free_nl, dynamic=True)  # type: ignore[assignment]
    if model.in_ctx_fusion is not None:
        model._apply_in_context_library = torch.compile(model._apply_in_context_library, dynamic=True)  # type: ignore[method-assign]
    model._head2_post = torch.compile(model._head2_post, dynamic=True)  # type: ignore[method-assign]
    if model.atom_peak is not None:
        model.atom_peak = torch.compile(model.atom_peak, dynamic=True)  # type: ignore[assignment]
    if model.peak_atom_xattn is not None:
        model.peak_atom_xattn = torch.compile(model.peak_atom_xattn, dynamic=True)  # type: ignore[assignment]
    for i in range(len(model.cross_layers)):
        model.cross_layers[i] = torch.compile(model.cross_layers[i], dynamic=True)  # type: ignore[assignment]
    if model.recycle_layer is not None:
        model.recycle_layer = torch.compile(model.recycle_layer, dynamic=True)  # type: ignore[assignment]
    if model.post_cand is not None:
        model.post_cand = torch.compile(model.post_cand, dynamic=True)  # type: ignore[assignment]
    # Compile SpecUniDuelHead heavy inner blocks (avoids Inductor CantSplit on symbolic (G-s)*K*d_duel across all d_cross/seeds)
    for i in range(len(model.duel_head.obs_axial)):
        model.duel_head.obs_axial[i] = torch.compile(model.duel_head.obs_axial[i], dynamic=True)  # type: ignore[assignment]
    for i in range(len(model.duel_head.abs_axial)):
        model.duel_head.abs_axial[i] = torch.compile(model.duel_head.abs_axial[i], dynamic=True)  # type: ignore[assignment]
    if model.duel_head.peak_duel is not None:
        model.duel_head.peak_duel = torch.compile(model.duel_head.peak_duel, dynamic=True)  # type: ignore[assignment]
    if model.duel_head.peak_residual_duel is not None:
        model.duel_head.peak_residual_duel = torch.compile(model.duel_head.peak_residual_duel, dynamic=True)  # type: ignore[assignment]
    model.duel_head.duel_mlp = torch.compile(model.duel_head.duel_mlp, dynamic=True)  # type: ignore[assignment]
    model.run_head4_absent = torch.compile(model.run_head4_absent, dynamic=True)  # type: ignore[method-assign]


def run_profile(args: argparse.Namespace) -> None:
    """Gate 2 / make-fast benchmark: 20-step 5090 training profile + K=128, S=12, P=160 FP16 inference VRAM check."""
    import subprocess

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    v7 = bool(getattr(args, "v7_arch", False))
    v9o = bool(getattr(args, "v9_obs", False))
    cfg = SpecUniConfig.from_v5_run_dir(
        V5_RUN_DIR,
        d_cross=int(getattr(args, "d_cross", 256)),
        cross_layers=args.cross_layers,
        duel_axial_layers=args.duel_axial_layers,
        layerscale_init=args.layerscale_init,
        grad_checkpoint_layers=args.grad_checkpoint_layers,
        checkpoint_energies=args.checkpoint_energies,
        p_max=int(getattr(args, "p_max", 160)),
        use_real_frag_atoms=v7 or bool(getattr(args, "use_real_frag_atoms", False)),
        use_nl_pair_bias=v7 or bool(getattr(args, "use_nl_pair_bias", False)),
        use_nl_triangle=v7 or bool(getattr(args, "use_nl_triangle", False)),
        use_attn_pooling=v7 or bool(getattr(args, "use_attn_pooling", False)),
        use_mol_graphormer=bool(getattr(args, "use_mol_graphormer", False)),
        mol_graphormer_layers=int(getattr(args, "mol_graphormer_layers", 2)),
        use_latent_ce=v9o or bool(getattr(args, "use_latent_ce", False)),
        use_prec_iso_obs=v9o or bool(getattr(args, "use_prec_iso_obs", False)),
        ce_drop_prob=(float(args.ce_drop_prob) if float(getattr(args, "ce_drop_prob", 0.0)) > 0.0 else (0.40 if v9o else 0.0)),
        ce_drop_head1_only=bool(getattr(args, "ce_drop_head1_only", False)),
        ce_aux_weight=(float(args.ce_aux_weight) if float(getattr(args, "ce_aux_weight", 0.0)) > 0.0 else (0.15 if v9o else 0.0)),
        use_grammar_free_nl=bool(getattr(args, "use_grammar_free_nl", False)),
        grammar_free_dim=int(getattr(args, "grammar_free_dim", 128)),
        grammar_free_heads=int(getattr(args, "grammar_free_heads", 4)),
        gf_unexplained_only=bool(getattr(args, "gf_unexplained_only", False)),
        use_mass_self_cal=bool(getattr(args, "use_mass_self_cal", False)),
        use_atom_peak=bool(getattr(args, "use_atom_peak", False)),
        atom_peak_dim=int(getattr(args, "atom_peak_dim", 128)),
        atom_peak_heads=int(getattr(args, "atom_peak_heads", 4)),
        atom_peak_gate_init=float(getattr(args, "atom_peak_gate_init", 0.0)),
        use_peak_duel=bool(getattr(args, "use_peak_duel", False)),
        peak_duel_dim=int(getattr(args, "peak_duel_dim", 64)),
        use_bilat_unmatched=bool(getattr(args, "use_bilat_unmatched", False)),
        use_zeroce_multice_head1=bool(getattr(args, "use_zeroce_multice_head1", False)),
        use_frag_tree_pair_bias=bool(getattr(args, "use_frag_tree_pair_bias", False)),
        use_peak_residual_duel=bool(getattr(args, "use_peak_residual_duel", False)),
        clean_head1_math=bool(getattr(args, "clean_head1_math", False)),
        use_in_context_library=args.in_context_library,
        in_ctx_drop_prob=args.in_ctx_drop_prob,
        use_recycle=bool(getattr(args, "use_recycle", False)),
        recycle_eval_k=int(getattr(args, "recycle_eval_k", 16)),
        recycle_temp=float(getattr(args, "recycle_temp", 1.0)),
        recycle_aux_w=float(getattr(args, "recycle_aux_w", 0.25)),
    )
    model = SpecUni(cfg).to(device)
    model.load_forward_v5_warm_start(V5_CKPT)
    _maybe_compile_model(model, enable=args.compile)
    if bool(getattr(args, "freeze_head1", False)):
        freeze_lce = bool(getattr(args, "freeze_latent_ce", False))
        n_f = model.freeze_head1(freeze_latent_ce=freeze_lce)
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[stage2a] --freeze-head1 enabled (freeze_latent_ce={freeze_lce}): froze {n_f:,} params (eval+no_grad); "
            f"trainable Heads 2/3/4/spec/ion = {n_tr:,} params",
            flush=True,
        )
    elif bool(getattr(args, "freeze_latent_ce", False)) and model.latent_ce_est is not None:
        n_lce = 0
        for p in model.latent_ce_est.parameters():
            p.requires_grad_(False)
            n_lce += p.numel()
        model.latent_ce_est.eval()
        model._latent_ce_frozen = True
        print(f"[stage2a] --freeze-latent-ce enabled (Head-1 unfrozen): froze {n_lce:,} latent_ce_est params", flush=True)

    l2sp_weight = float(getattr(args, "l2sp_weight", 1e-2))
    anchors = build_l2sp_anchors(model) if l2sp_weight > 0.0 else []
    opt = torch.optim.AdamW(
        build_specuni_param_groups(
            model,
            base_lr=3e-4,
            backbone_lr_scale=args.backbone_lr_scale,
            bottom_gnn_lr_scale=args.bottom_gnn_lr_scale,
            bottom_gnn_layers=args.bottom_gnn_layers,
            freeze_bottom_gnn_layers=args.freeze_bottom_gnn,
        ),
        fused=(device.type == "cuda"),
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    store = PackedStore(KMINE2_PACKED)
    spectra = PackedSpectra.load(KMINE2_SPECTRA)
    adduct_map = _build_adduct_map(spectra, cfg.adducts)
    train_s_max = min(cfg.s_max, args.train_s_max)
    v4_veto_ids = _load_v4_fit_veto_ids(ROOT)
    bags = _load_s3_bags(
        S3_STRICT_DIR, split="fit", max_cands=args.cands, max_scans=train_s_max, seed=42, blocked_bag_ids=v4_veto_ids
    )
    fit_lib_sc = None
    if cfg.use_in_context_library:
        fit_lib_sc = LibrarySidecar.open(
            args.in_ctx_sidecar, S3_STRICT_DIR, KMINE2_SPECTRA, KMINE2_PACKED, donor_readout=True, flash_analog=True
        )
        print(f"[profile] enabled In-Context Library from {args.in_ctx_sidecar} (drop={cfg.in_ctx_drop_prob}, bags={len(bags):,})", flush=True)
    bag_weights = None
    if args.domain_rebalance:
        bag_weights, dom_summary = compute_domain_bag_weights(
            bags, spectra, _parse_domain_weights(args.domain_weights)
        )
        print(f"[profile] domain-rebalanced sampling: {json.dumps(dom_summary)}", flush=True)
    if getattr(args, "adduct_rebalance", False):
        add_w, add_summary = compute_adduct_bag_weights(
            bags, spectra, cfg.adducts, minor_weight=float(getattr(args, "minor_adduct_weight", 2.0))
        )
        if bag_weights is None:
            bag_weights = add_w
        else:
            bag_weights = bag_weights * add_w
            bag_weights = bag_weights / max(1e-12, float(bag_weights.mean()))
        print(f"[profile] adduct-rebalanced sampling: {json.dumps(add_summary)}", flush=True)
    packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=cfg.p_max, library_sidecar=fit_lib_sc)
    B = args.batch_bags
    perm_b = max(2, B // 2)
    pf = _AsyncDevicePrefetcher(
        _PrefetchBatches(
            packer, bags, batch_bags=B, c_max=args.cands, s_max=train_s_max, perm_b=perm_b,
            seed=42, n_workers=4, q_size=8, pin=(device.type == "cuda"), bag_weights=bag_weights,
        ),
        device,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    step_times: list[float] = []
    watts: list[float] = []
    try:
        for step in range(args.steps):
            t0 = time.perf_counter()
            raw, shape, meta = pf.next_batch()
            t_wait = time.perf_counter() - t0

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out, perm_out = run_unified_step_from_raw(model, raw, shape, meta, compute_perm=True)
                loss_out = compute_specuni_loss(
                    out,
                    truth_idx=meta["truth_idx"][:B],
                    cand_valid=meta["cand_valid"][:B],
                    bag_has_truth=meta["bag_has_truth"][:B],
                    active=torch.ones(B, dtype=torch.bool, device=device),
                    truth_inst_mask=meta["inst_is_truth"],
                    r_cross_perm=perm_out["r_cross_perm"] if perm_out else None,
                    s_duel_perm=perm_out["s_duel_perm"] if perm_out else None,
                    A_neural_perm=perm_out["A_neural_perm"] if perm_out else None,
                    bag_spec_gate_perm=perm_out["bag_spec_gate_perm"] if perm_out else None,
                    cand_valid_perm=perm_out.get("cand_valid_perm") if perm_out else None,
                    perm_target_idx=perm_out.get("perm_target_idx") if perm_out else None,
                    l2sp_anchors=anchors,
                    s3_perm_weight=0.50,
                    p_sd_floor=0.05,
                    var_weight=1.0,
                    aux_rcross0_weight=(cfg.recycle_aux_w if cfg.use_recycle else 0.0),
                )
            loss_out.total.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                if step >= 5:
                    try:
                        pw = subprocess.check_output(
                            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True
                        ).strip().splitlines()[0]
                        watts.append(float(pw))
                    except Exception:
                        pass
            dt = time.perf_counter() - t0
            step_times.append(dt)
            if step in (0, 4, 9, 14, args.steps - 1):
                print(
                    f"[profile step {step+1:02d}/{args.steps}] dt={dt*1000:.1f}ms (wait={t_wait*1000:.1f}ms) "
                    f"tot={loss_out.total.item():.4f} list={loss_out.l_list.item():.4f} "
                    f"perm={loss_out.l_rcross_perm.item():.4f} duel_null={loss_out.l_duel_null.item():.4f}",
                    flush=True,
                )
    finally:
        pf.close()

    train_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    steady_ms = float(np.median(step_times[5:])) * 1000.0 if len(step_times) > 5 else float(np.mean(step_times)) * 1000.0
    eq4_ms = steady_ms * (4.0 / B)
    mean_w = float(np.mean(watts)) if watts else 0.0

    # 2. K=128, S=12, P=160 FP16 inference VRAM & latency check
    del opt, anchors
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    big_bags = _load_s3_bags(S3_STRICT_DIR, split="", max_cands=128, max_scans=12)[:200]
    b0 = copy.deepcopy(max(big_bags, key=lambda x: (len(x["spectra"]), len(x["rows"]))))
    while len(b0["rows"]) < 128:
        b0["rows"].extend(b0["rows"][: 128 - len(b0["rows"])])
        b0["formula_ids"].extend(b0["formula_ids"][: 128 - len(b0["formula_ids"])])
    while len(b0["spectra"]) < 12:
        b0["spectra"].extend(b0["spectra"][: 12 - len(b0["spectra"])])
    b0["rows"] = b0["rows"][:128]
    b0["formula_ids"] = b0["formula_ids"][:128]
    b0["spectra"] = b0["spectra"][:12]

    inf_packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=cfg.p_max)
    raw_inf_cpu, shape_inf, meta_inf_cpu = inf_packer.pack([b0], c_max=128, s_max=12, perm_b=0)
    raw_inf = _move_to_dev(raw_inf_cpu, device)
    meta_inf = _move_to_dev(meta_inf_cpu, device)

    t_inf0 = time.perf_counter()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        out_inf, _ = run_unified_step_from_raw(model, raw_inf, shape_inf, meta_inf, chunk_k=32, compute_perm=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    inf_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    finite_ok = bool(torch.isfinite(out_inf.score).all().item())

    report = {
        "train_steps": args.steps,
        "train_batch_bags": B,
        "train_perm_b": perm_b,
        "train_cands": args.cands,
        "train_s_max": train_s_max,
        "compile": bool(args.compile),
        "train_steady_ms": round(steady_ms, 1),
        "train_4bag_equiv_ms": round(eq4_ms, 1),
        "train_mean_watts": round(mean_w, 1),
        "train_peak_vram_gib": round(train_vram_gb, 3),
        "train_vram_pass": bool(train_vram_gb <= 22.0),
        "inf_k128_s12_p160_ms": round(inf_ms, 1),
        "inf_fp16_peak_vram_gib": round(inf_vram_gb, 3),
        "inf_vram_pass": bool(inf_vram_gb <= 9.0),
        "inf_finite": finite_ok,
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    print("PROFILE REPORT:", json.dumps(report, indent=2), flush=True)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    assert report["train_vram_pass"], f"Train VRAM {train_vram_gb:.2f} GiB > 22 GiB!"
    assert report["inf_vram_pass"], f"Inference FP16 VRAM {inf_vram_gb:.2f} GiB > 9.0 GiB!"
    assert finite_ok, "Non-finite scores in FP16 inference!"


def run_stage1(args: argparse.Namespace) -> None:
    """Stage 1 (~0.12 GPU-h): Warm-start from Forward-v5-v3, jointly calibrate IonizeSubHead + A_states."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = SpecUniConfig.from_v5_run_dir(V5_RUN_DIR)
    model = SpecUni(cfg).to(device)
    model.load_forward_v5_warm_start(V5_CKPT)

    # Freeze everything except shared Graphormer (`forward_v5.mol`), `atom_ln`, and `ionize_head`
    for name, p in model.named_parameters():
        keep = name.startswith(("forward_v5.mol.", "atom_ln.", "ionize_head."))
        p.requires_grad_(keep)

    anchors = [(p, p.detach().clone()) for p in model.forward_v5.mol.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        build_specuni_param_groups(model, base_lr=args.lr, backbone_lr_scale=0.15, cascade_lr_scale=0.05, weight_decay=0.02),
        fused=(device.type == "cuda"),
    )
    ema = copy.deepcopy(model).eval()

    # Load sealed V4 IonizeBayes sidecar + corpus molstore
    mols_df = pl.read_parquet(IONIZE_SIDECAR / "molecules.parquet")
    n_mols = mols_df.height
    mol_ids = mols_df["mol_id"].to_numpy().astype(np.int64)
    is_val = mols_df["is_val"].to_numpy().astype(bool)
    f_vocab = mols_df.select("formula").unique(maintain_order=True).with_row_index("_fid")
    form_ids = mols_df.join(f_vocab, on="formula", how="left")["_fid"].to_numpy().astype(np.int64)
    physchem_all = np.load(IONIZE_SIDECAR / "physchem.npy", mmap_mode="r")
    graphs = PackedGraphs.open(CORPUS_MOLSTORE)

    arm = "v4-full"
    pol_csr = _load_csr(IONIZE_SIDECAR / "pol_obs.parquet", n_mols, arm, {"y_pol": np.float32, "ce_pos": np.float32, "ce_neg": np.float32, "step_pos": np.bool_, "step_neg": np.bool_, "lib_idx": np.int64})
    add_csr = _load_csr(IONIZE_SIDECAR / "adduct_obs.parquet", n_mols, arm, {"y_ratio": np.float32, "add_a": np.int64, "add_b": np.int64, "ce_a": np.float32, "ce_b": np.float32, "step_a": np.bool_, "step_b": np.bool_, "lib_idx": np.int64})
    ce_csr = _load_csr(IONIZE_SIDECAR / "ce_obs.parquet", n_mols, arm, {"y_ce": np.float32, "pol": np.int64, "ce_lo": np.float32, "ce_hi": np.float32, "lib_idx": np.int64})
    step_csr = _load_csr(IONIZE_SIDECAR / "step_obs.parquet", n_mols, arm, {"y_step": np.float32, "pol": np.int64, "ce_sgl": np.float32, "lib_idx": np.int64})
    prec_csr = _load_csr(IONIZE_SIDECAR / "prec_obs.parquet", n_mols, arm, {"y_logit": np.float32, "pol": np.int64, "ce": np.float32, "lib_idx": np.int64})
    pres_csr = _load_csr(IONIZE_SIDECAR / "presence.parquet", n_mols, arm, {"has_pos": np.float32, "has_neg": np.float32, "has_Na": np.float32, "has_NH4": np.float32, "has_Form": np.float32, "has_Cl": np.float32, "lib_idx": np.int64})

    # Active molecules with at least one observation
    has_obs = np.zeros(n_mols, dtype=bool)
    for csr in (pol_csr, add_csr, ce_csr, step_csr, prec_csr, pres_csr):
        has_obs |= (csr.off[1:] - csr.off[:-1]) > 0
    tr_idx = np.flatnonzero(has_obs & ~is_val)
    va_idx = np.flatnonzero(has_obs & is_val)
    print(f"[stage1] active train mols={len(tr_idx):,}, val mols={len(va_idx):,}", flush=True)

    pol_table = torch.tensor(ADDUCT_POLARITY, dtype=torch.long, device=device)
    rng = np.random.default_rng(args.seed)
    steps_per_ep = max(1, len(tr_idx) // args.batch_mols)
    total_steps = args.epochs * steps_per_ep
    t0 = time.monotonic()

    def _forward_ion_mols(m_net: SpecUni, batch_ordinals: np.ndarray) -> torch.Tensor:
        g_pack = pack_corpus_mols_for_graphormer(graphs, mol_ids[batch_ordinals], a_max=cfg.a_max)
        g_dev = _move_to_dev(g_pack, device)
        pc = torch.from_numpy(np.array(physchem_all[batch_ordinals], dtype=np.float32)).to(device, non_blocking=True)
        atom_mask = g_dev["tok_kind"] == 2
        atom_h, _ = m_net.forward_v5.mol(g_dev["tok_feat"].long(), g_dev["tok_kind"].long(), g_dev["pair_code"].long(), g_dev["mol_tok"].long())
        atom_h = atom_h * atom_mask[:, None].to(atom_h.dtype)
        N = len(batch_ordinals)
        a_ar = torch.arange(cfg.a_max, device=device)[None, :]
        a_valid = a_ar < g_dev["mol_atoms"][:, None].clamp(max=cfg.a_max)
        tok_idx = (g_dev["mol_tok"][:, None] + 1 + a_ar).clamp(0, atom_h.shape[0] - 1)
        a_states = m_net.atom_ln(atom_h[tok_idx]) * a_valid[..., None].to(atom_h.dtype)
        flat_a = a_states[a_valid]
        flat_m = torch.arange(N, device=device)[:, None].expand(N, cfg.a_max)[a_valid]
        return m_net.ionize_head(flat_a, flat_m, pc)

    def _ion_batch_loss(m_net: SpecUni, batch_ordinals: np.ndarray, theta: torch.Tensor) -> torch.Tensor:
        ion = m_net.ionize_head
        alpha = theta[:, SLICE_ALPHA]
        alpha_full = torch.cat([torch.zeros((theta.shape[0], 1), device=device), alpha], dim=-1)
        ce_p = theta[:, SLICE_CE_BPI]
        prec_p = theta[:, SLICE_PREC_LOGIT]
        pres_l = theta[:, SLICE_PRESENCE]
        dls = theta[:, SLICE_DLOGSIG]
        ls_base = ion.log_sigma_base
        nu = ion.get_nu()
        lib_a = ion.get_lib_alpha_off()
        lib_p = ion.get_lib_prec_off()
        lib_pr = ion.get_lib_pres_off()
        f_b = torch.from_numpy(form_ids[batch_ordinals]).to(device)

        losses: list[torch.Tensor] = []

        # 1. Pol ratio
        lm, arr = pol_csr.gather(batch_ordinals)
        if len(lm) > 0:
            lm_t = torch.from_numpy(lm).to(device)
            lib_t = torch.from_numpy(arr["lib_idx"]).to(device).clamp(0, lib_a.shape[0] - 1)
            y = torch.from_numpy(arr["y_pol"]).to(device)
            gp = _adduct_ce_term_torch(alpha_full[lm_t], ce_p[lm_t], torch.zeros_like(lm_t), torch.from_numpy(arr["ce_pos"]).to(device), torch.from_numpy(arr["step_pos"]).to(device), pol_table)
            gn = _adduct_ce_term_torch(alpha_full[lm_t], ce_p[lm_t], torch.ones_like(lm_t), torch.from_numpy(arr["ce_neg"]).to(device), torch.from_numpy(arr["step_neg"]).to(device), pol_table)
            mu = (gn - gp) + lib_a[lib_t, 1]
            ls = ls_base[0] + dls[lm_t, 0]
            losses.append(-student_t_log_prob(y, mu, ls, nu[0]).mean())
            pw = _within_formula_pair_nll(y, mu, f_b[lm_t], lib_t, ls_base[0], nu[0])
            if pw is not None:
                losses.append(0.5 * pw)

        # 2. Adduct ratio
        lm, arr = add_csr.gather(batch_ordinals)
        if len(lm) > 0:
            lm_t = torch.from_numpy(lm).to(device)
            lib_t = torch.from_numpy(arr["lib_idx"]).to(device).clamp(0, lib_a.shape[0] - 1)
            aa = torch.from_numpy(arr["add_a"]).to(device).clamp(0, 5)
            ab = torch.from_numpy(arr["add_b"]).to(device).clamp(0, 5)
            y = torch.from_numpy(arr["y_ratio"]).to(device)
            ga = _adduct_ce_term_torch(alpha_full[lm_t], ce_p[lm_t], aa, torch.from_numpy(arr["ce_a"]).to(device), torch.from_numpy(arr["step_a"]).to(device), pol_table)
            gb = _adduct_ce_term_torch(alpha_full[lm_t], ce_p[lm_t], ab, torch.from_numpy(arr["ce_b"]).to(device), torch.from_numpy(arr["step_b"]).to(device), pol_table)
            mu = (ga - gb) + (lib_a[lib_t, aa] - lib_a[lib_t, ab])
            ls = ls_base[1] + dls[lm_t, 1]
            losses.append(-student_t_log_prob(y, mu, ls, nu[1]).mean())

        # 3. CE decay
        lm, arr = ce_csr.gather(batch_ordinals)
        if len(lm) > 0:
            lm_t = torch.from_numpy(lm).to(device)
            mode_t = torch.from_numpy(arr["pol"]).to(device)
            y = torch.from_numpy(arr["y_ce"]).to(device)
            c1 = torch.where(mode_t == 0, ce_p[lm_t, 0], ce_p[lm_t, 3])
            c2 = torch.where(mode_t == 0, ce_p[lm_t, 1], ce_p[lm_t, 4])
            mu = eval_ce_curve_torch(torch.from_numpy(arr["ce_hi"]).to(device), c1, c2) - eval_ce_curve_torch(torch.from_numpy(arr["ce_lo"]).to(device), c1, c2)
            ls = ls_base[2] + dls[lm_t, 2]
            losses.append(0.5 * (-student_t_log_prob(y, mu, ls, nu[2]).mean()))

        # 4. Step decay
        lm, arr = step_csr.gather(batch_ordinals)
        if len(lm) > 0:
            lm_t = torch.from_numpy(lm).to(device)
            mode_t = torch.from_numpy(arr["pol"]).to(device)
            y = torch.from_numpy(arr["y_step"]).to(device)
            c1 = torch.where(mode_t == 0, ce_p[lm_t, 0], ce_p[lm_t, 3])
            c2 = torch.where(mode_t == 0, ce_p[lm_t, 1], ce_p[lm_t, 4])
            ds = torch.where(mode_t == 0, ce_p[lm_t, 2], ce_p[lm_t, 5])
            mu = eval_step_curve_torch(c1, c2, ds) - eval_ce_curve_torch(torch.from_numpy(arr["ce_sgl"]).to(device), c1, c2)
            ls = ls_base[3] + dls[lm_t, 3]
            losses.append(0.5 * (-student_t_log_prob(y, mu, ls, nu[3]).mean()))

        # 5. Precursor survival
        lm, arr = prec_csr.gather(batch_ordinals)
        if len(lm) > 0:
            lm_t = torch.from_numpy(lm).to(device)
            mode_t = torch.from_numpy(arr["pol"]).to(device).clamp(0, 1)
            lib_t = torch.from_numpy(arr["lib_idx"]).to(device).clamp(0, lib_p.shape[0] - 1)
            y = torch.from_numpy(arr["y_logit"]).to(device)
            ce_v = torch.from_numpy(arr["ce"]).to(device)
            x = (ce_v.clamp(5.0, 120.0) - 20.0) / 40.0
            p0 = torch.where(mode_t == 0, prec_p[lm_t, 0], prec_p[lm_t, 3])
            p1 = torch.where(mode_t == 0, prec_p[lm_t, 1], prec_p[lm_t, 4])
            p2 = torch.where(mode_t == 0, prec_p[lm_t, 2], prec_p[lm_t, 5])
            mu = p0 + p1 * x + p2 * (x * x) + lib_p[lib_t, mode_t]
            ls = ls_base[4] + dls[lm_t, 4]
            losses.append(0.5 * (-student_t_log_prob(y, mu, ls, nu[4]).mean()))

        # 6. Presence Bernoulli
        lm, arr = pres_csr.gather(batch_ordinals)
        if len(lm) > 0:
            lm_t = torch.from_numpy(lm).to(device)
            lib_t = torch.from_numpy(arr["lib_idx"]).to(device).clamp(0, lib_pr.shape[0] - 1)
            target = torch.stack(
                [torch.from_numpy(arr[c]).to(device) for c in ("has_pos", "has_neg", "has_Na", "has_NH4", "has_Form", "has_Cl")],
                dim=-1,
            )
            logits = pres_l[lm_t] + lib_pr[lib_t]
            losses.append(0.5 * F.binary_cross_entropy_with_logits(logits, target))

        if ion._last_res_reg is not None:
            losses.append(ion._last_res_reg)
        return sum(losses) if losses else theta.new_zeros(())

    step = 0
    for ep in range(args.epochs):
        model.train()
        order = rng.permutation(tr_idx)
        ep_loss = 0.0
        n_b = 0
        for i0 in range(0, len(order) - args.batch_mols + 1, args.batch_mols):
            step += 1
            lr_fac = 0.5 * (1.0 + math.cos(math.pi * step / max(1, total_steps)))
            lr_fac = max(0.05, lr_fac)
            for pg, base_g in zip(opt.param_groups, [args.lr, args.lr, args.lr * 0.15, args.lr * 0.15], strict=False):
                pg["lr"] = base_g * lr_fac

            b_ord = order[i0 : i0 + args.batch_mols]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                theta = _forward_ion_mols(model, b_ord)
            loss_ion = _ion_batch_loss(model, b_ord, theta)
            loss = loss_ion + 1e-2 * compute_l2sp(anchors)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            _ema_update(ema, model, decay=0.995)
            ep_loss += float(loss.item())
            n_b += 1

        # Quick val Spearman on pol_obs & prec_obs
        ema.eval()
        pol_y_all, pol_p_all = [], []
        prec_y_all, prec_p_all = [], []
        with torch.no_grad():
            for i0 in range(0, len(va_idx), 256):
                b_ord = va_idx[i0 : i0 + 256]
                theta = _forward_ion_mols(ema, b_ord)
                lm, arr = pol_csr.gather(b_ord)
                if len(lm) > 0:
                    pol_y_all.append(arr["y_pol"])
                    pol_p_all.append(theta[lm, 0].cpu().numpy())
                lm, arr = prec_csr.gather(b_ord)
                if len(lm) > 0:
                    prec_y_all.append(arr["y_logit"])
                    mode = arr["pol"]
                    p0 = np.where(mode == 0, theta[lm, 11].cpu().numpy(), theta[lm, 14].cpu().numpy())
                    prec_p_all.append(p0)
        rho_pol = float(spearmanr(np.concatenate(pol_y_all), np.concatenate(pol_p_all)).statistic) if pol_y_all else 0.0
        rho_prec = float(spearmanr(np.concatenate(prec_y_all), np.concatenate(prec_p_all)).statistic) if prec_y_all else 0.0
        print(
            f"[stage1 ep {ep+1:02d}/{args.epochs}] loss={ep_loss/max(1,n_b):.4f} "
            f"val_rho_pol={rho_pol:.4f} val_rho_prec={rho_prec:.4f} elapsed={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    # Restore requires_grad on all params before saving clean Stage 1 checkpoint
    for p in ema.parameters():
        p.requires_grad_(True)
    save_atomic({"config": asdict(cfg), "step": step, "model": ema.state_dict(), "val_rho_pol": rho_pol, "val_rho_prec": rho_prec}, out_dir / "ema_stage1.pt")
    (out_dir / "stage1_result.json").write_text(
        json.dumps({"step": step, "val_rho_pol": round(rho_pol, 5), "val_rho_prec": round(rho_prec, 5), "elapsed_s": round(time.monotonic() - t0, 1)}, indent=2) + "\n"
    )
    print(f"[stage1] saved {out_dir / 'ema_stage1.pt'}", flush=True)


def run_stage2a(args: argparse.Namespace) -> None:
    """Stage 2a: Joint unified training on sealed V4 lists-s3-strict with dual SwapGuard & <28m resume."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_last = out_dir / "ckpt_last.pt"
    start_step = 0
    if ckpt_last.is_file() and not args.fresh:
        ck = torch.load(ckpt_last, map_location="cpu", weights_only=False)
        cfg = SpecUniConfig(**ck["config"])
        model = SpecUni(cfg).to(device)
        ema = copy.deepcopy(model).eval()
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        start_step = int(ck["step"])
        print(f"[stage2a] resumed from {ckpt_last} at step {start_step} (cross={cfg.cross_layers}, duel={cfg.duel_axial_layers})", flush=True)
    else:
        v7 = bool(getattr(args, "v7_arch", False))
        v9o = bool(getattr(args, "v9_obs", False))
        v5_run_dir = Path(getattr(args, "v5_run_dir", None) or V5_RUN_DIR)
        cfg = SpecUniConfig.from_v5_run_dir(
            v5_run_dir,
            d_cross=int(getattr(args, "d_cross", 256)),
            cross_layers=args.cross_layers,
            duel_axial_layers=args.duel_axial_layers,
            layerscale_init=args.layerscale_init,
            grad_checkpoint_layers=args.grad_checkpoint_layers,
            checkpoint_energies=args.checkpoint_energies,
            p_max=int(getattr(args, "p_max", 160)),
            use_real_frag_atoms=v7 or bool(getattr(args, "use_real_frag_atoms", False)),
            use_nl_pair_bias=v7 or bool(getattr(args, "use_nl_pair_bias", False)),
            use_nl_triangle=v7 or bool(getattr(args, "use_nl_triangle", False)),
            use_attn_pooling=v7 or bool(getattr(args, "use_attn_pooling", False)),
            use_mol_graphormer=bool(getattr(args, "use_mol_graphormer", False)),
            mol_graphormer_layers=int(getattr(args, "mol_graphormer_layers", 2)),
            use_latent_ce=v9o or bool(getattr(args, "use_latent_ce", False)),
            use_prec_iso_obs=v9o or bool(getattr(args, "use_prec_iso_obs", False)),
            ce_drop_prob=float(getattr(args, "ce_drop_prob", 0.40 if v9o else 0.0)),
            bag_ce_drop_prob=float(getattr(args, "bag_ce_drop_prob", 0.0)),
            ce_drop_head1_only=bool(getattr(args, "ce_drop_head1_only", False)),
            ce_aux_weight=float(getattr(args, "ce_aux_weight", 0.15 if v9o else 0.0)),
            intensity_warp_prob=float(getattr(args, "intensity_warp_prob", 0.0)),
            intensity_warp_gamma_lo=float(getattr(args, "intensity_warp_gamma_lo", 0.6)),
            intensity_warp_gamma_hi=float(getattr(args, "intensity_warp_gamma_hi", 1.6)),
            free_score_scales=bool(getattr(args, "free_score_scales", False)),
            use_regime_score_scales=bool(getattr(args, "use_regime_score_scales", False)),
            use_grammar_free_nl=bool(getattr(args, "use_grammar_free_nl", False)),
            grammar_free_dim=int(getattr(args, "grammar_free_dim", 128)),
            grammar_free_heads=int(getattr(args, "grammar_free_heads", 4)),
            gf_unexplained_only=bool(getattr(args, "gf_unexplained_only", False)),
            use_mass_self_cal=bool(getattr(args, "use_mass_self_cal", False)),
            use_atom_peak=bool(getattr(args, "use_atom_peak", False)),
            atom_peak_dim=int(getattr(args, "atom_peak_dim", 128)),
            atom_peak_heads=int(getattr(args, "atom_peak_heads", 4)),
            atom_peak_gate_init=float(getattr(args, "atom_peak_gate_init", 0.0)),
            use_peak_atom_xattn=bool(getattr(args, "use_peak_atom_xattn", False)),
            peak_atom_xattn_layers=int(getattr(args, "peak_atom_xattn_layers", 2)),
            peak_atom_xattn_dim=int(getattr(args, "peak_atom_xattn_dim", 128)),
            peak_atom_xattn_heads=int(getattr(args, "peak_atom_xattn_heads", 4)),
            peak_atom_xattn_topk=int(getattr(args, "peak_atom_xattn_topk", 48)),
            peak_atom_xattn_gate_init=float(getattr(args, "peak_atom_xattn_gate_init", 0.05)),
            use_peak_duel=bool(getattr(args, "use_peak_duel", False)),
            peak_duel_dim=int(getattr(args, "peak_duel_dim", 64)),
            use_bilat_unmatched=bool(getattr(args, "use_bilat_unmatched", False)),
            use_zeroce_multice_head1=bool(getattr(args, "use_zeroce_multice_head1", False)),
            use_frag_tree_pair_bias=bool(getattr(args, "use_frag_tree_pair_bias", False)),
            use_peak_residual_duel=bool(getattr(args, "use_peak_residual_duel", False)),
            clean_head1_math=bool(getattr(args, "clean_head1_math", False)),
            denoise_mode=str(getattr(args, "denoise_mode", "raw")),
            use_in_context_library=args.in_context_library,
            in_ctx_drop_prob=args.in_ctx_drop_prob,
            use_recycle=bool(getattr(args, "use_recycle", False)),
            recycle_eval_k=int(getattr(args, "recycle_eval_k", 16)),
            recycle_temp=float(getattr(args, "recycle_temp", 1.0)),
            recycle_aux_w=float(getattr(args, "recycle_aux_w", 0.25)),
        )
        model = SpecUni(cfg).to(device)
        ema = copy.deepcopy(model).eval()
        if args.init_ckpt is not None and Path(args.init_ckpt).is_file():
            if bool(getattr(args, "init_head1_and_duel", False)):
                n_fwd, n_duel, duel_missing = model.load_head1_and_duel_from_specuni_ckpt(Path(args.init_ckpt))
                ema.load_state_dict(model.state_dict())
                print(
                    f"[stage2a] --init-head1-and-duel: loaded forward_v5 ({n_fwd} tensors) + compatible duel_head "
                    f"({n_duel} tensors, fresh_duel_missing={len(duel_missing)}) from {args.init_ckpt}; "
                    f"all other modules freshly initialized (cross={cfg.cross_layers}, duel={cfg.duel_axial_layers})",
                    flush=True,
                )
            elif bool(getattr(args, "init_head1_only", False)):
                init_lce = bool(getattr(args, "init_latent_ce", False))
                n_loaded = model.load_head1_from_specuni_ckpt(Path(args.init_ckpt), include_latent_ce=init_lce)
                ema.load_state_dict(model.state_dict())
                lce_msg = " + latent_ce_est" if (init_lce and model.latent_ce_est is not None) else ""
                print(
                    f"[stage2a] --init-head1-only: loaded forward_v5 ({n_loaded} tensors){lce_msg} from {args.init_ckpt}; "
                    f"all other modules freshly initialized (cross={cfg.cross_layers}, duel={cfg.duel_axial_layers})",
                    flush=True,
                )
            else:
                ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
                sd = ck.get("model", ck)
                src_free = bool((ck.get("config") or {}).get("free_score_scales", False)) if isinstance(ck, dict) else False
                if cfg.free_score_scales and not src_free and "beta_fwd_raw" in sd:
                    # Do NOT inherit legacy -15.0 floor value (dead gradient ~3e-7) when unlocking free_score_scales!
                    sd = {k: v for k, v in sd.items() if k != "beta_fwd_raw"}
                cur_sd = model.state_dict()
                skipped = [k for k, v in sd.items() if k in cur_sd and cur_sd[k].shape != v.shape]
                if skipped:
                    sd = {k: v for k, v in sd.items() if k not in skipped}
                missing, unexpected = model.load_state_dict(sd, strict=False)
                ema.load_state_dict(model.state_dict())
                print(
                    f"[stage2a] initialized from {args.init_ckpt} (cross={cfg.cross_layers}, duel={cfg.duel_axial_layers}, "
                    f"missing={len(missing)}, unexpected={len(unexpected)}, shape_skipped={len(skipped)})",
                    flush=True,
                )
        elif bool(getattr(args, "scratch_head1", False)):
            ema.load_state_dict(model.state_dict())
            print(
                f"[stage2a] --scratch-head1: 100% randomly initialized forward_v5 (NO V5_CKPT warm-start; "
                f"absence_w={cfg.absence_weight}, grass_tau={cfg.fwd_grass_tau}, cross={cfg.cross_layers}, duel={cfg.duel_axial_layers})",
                flush=True,
            )
        else:
            v5_ckpt_name = str(getattr(args, "v5_ckpt_name", "ema_fixed.pt") or "ema_fixed.pt")
            v5_ckpt = Path(getattr(args, "v5_run_dir", None) or V5_RUN_DIR) / v5_ckpt_name
            if not v5_ckpt.is_file() and v5_ckpt_name == "ema_fixed.pt":
                alt = v5_ckpt.parent / "ema_best.pt"
                if alt.is_file():
                    v5_ckpt = alt
            model.load_forward_v5_warm_start(v5_ckpt)
            ema.load_state_dict(model.state_dict())
            print(
                f"[stage2a] initialized forward_v5 from {v5_ckpt} "
                f"(d_pair={cfg.d_pair}, frag_heads={cfg.frag_heads}, frag_cascade_dag={cfg.frag_cascade_dag}, "
                f"absence_w={cfg.absence_weight}, grass_tau={cfg.fwd_grass_tau}, cross={cfg.cross_layers}, duel={cfg.duel_axial_layers})",
                flush=True,
            )

    if bool(getattr(args, "freeze_head1", False)):
        freeze_lce = bool(getattr(args, "freeze_latent_ce", False))
        n_f = model.freeze_head1(freeze_latent_ce=freeze_lce)
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[stage2a] --freeze-head1 enabled (freeze_latent_ce={freeze_lce}): froze {n_f:,} params (eval+no_grad); "
            f"trainable Heads 2/3/4/spec/ion = {n_tr:,} params",
            flush=True,
        )
    elif bool(getattr(args, "freeze_latent_ce", False)) and model.latent_ce_est is not None:
        n_lce = 0
        for p in model.latent_ce_est.parameters():
            p.requires_grad_(False)
            n_lce += p.numel()
        model.latent_ce_est.eval()
        model._latent_ce_frozen = True
        print(f"[stage2a] --freeze-latent-ce enabled (Head-1 unfrozen): froze {n_lce:,} latent_ce_est params", flush=True)

    l2sp_weight = float(getattr(args, "l2sp_weight", 1e-2))
    anchors = build_l2sp_anchors(model) if l2sp_weight > 0.0 else []
    aux_lr_scale = float(getattr(args, "aux_mod_lr_scale", 1.0))
    aux_wd = getattr(args, "aux_mod_weight_decay", None)
    reg_prefixes = (
        ("mol_graphormer.", "grammar_free_nl.")
        if (aux_lr_scale != 1.0 or aux_wd is not None)
        else ()
    )
    new_prefix_list: list[str] = []
    if cfg.use_grammar_free_nl and not reg_prefixes:
        new_prefix_list.append("grammar_free_nl.")
    if cfg.use_latent_ce:
        new_prefix_list.append("latent_ce_est.")
    if cfg.use_mass_self_cal:
        new_prefix_list.extend(
            ("mass_cal_peak_in.", "mass_cal_bag_in.", "duel_head.scan_mass_cal_in.", "duel_head.obs_mass_cal_in.")
        )
    if cfg.use_atom_peak:
        new_prefix_list.append("atom_peak.")
    if cfg.use_peak_atom_xattn:
        new_prefix_list.append("peak_atom_xattn.")
    if cfg.use_regime_score_scales:
        new_prefix_list.append("beta_regime.")
    if cfg.use_peak_duel:
        new_prefix_list.append("duel_head.peak_duel.")
    if cfg.use_bilat_unmatched:
        new_prefix_list.extend(("bilat_w_raw", "bilat_bag_in.", "duel_head.scan_bilat_in."))
    if cfg.use_frag_tree_pair_bias:
        new_prefix_list.append("frag_tree_bias.")
    if cfg.use_peak_residual_duel:
        new_prefix_list.append("duel_head.peak_residual_duel.")
    override_new = str(getattr(args, "new_only_prefixes", "") or "").strip()
    if override_new:
        new_prefixes = tuple(p.strip() for p in override_new.split(",") if p.strip())
    else:
        new_prefixes = tuple(new_prefix_list)
    param_groups = build_specuni_param_groups(
        model,
        base_lr=args.lr,
        head_lr_scale=float(getattr(args, "head_lr_scale", 1.0)),
        new_module_prefixes=new_prefixes,
        reg_module_prefixes=reg_prefixes,
        reg_lr_scale=aux_lr_scale,
        reg_weight_decay=aux_wd,
        backbone_lr_scale=args.backbone_lr_scale,
        bottom_gnn_lr_scale=args.bottom_gnn_lr_scale,
        bottom_gnn_layers=args.bottom_gnn_layers,
        cascade_lr_scale=float(getattr(args, "cascade_lr_scale", 0.05)),
        weight_decay=0.02,
        freeze_bottom_gnn_layers=args.freeze_bottom_gnn,
    )
    opt = torch.optim.AdamW(param_groups, fused=(device.type == "cuda"))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    base_lrs = [g["lr"] for g in opt.param_groups]
    if ckpt_last.is_file() and not args.fresh and "opt" in ck:
        opt.load_state_dict(ck["opt"])

    store = PackedStore(KMINE2_PACKED)
    spectra = PackedSpectra.load(KMINE2_SPECTRA)
    adduct_map = _build_adduct_map(spectra, cfg.adducts)
    train_s_max = min(cfg.s_max, args.train_s_max)
    from casmi.specuni.expanded_data import load_v4_h2_blocked_keys

    v4_veto_ids = _load_v4_fit_veto_ids(ROOT)
    v4_h2_blocked_all, v4_h2_rec = load_v4_h2_blocked_keys(ROOT)
    use_h2_filter = bool(getattr(args, "h2_embargo_filter", False)) or bool(getattr(args, "libopen2_recip_data", False))
    if use_h2_filter:
        active_blocked_keys = v4_h2_blocked_all
        print(
            f"[stage2a] V4+H2 fail-closed embargo ACTIVE (veto_bags={len(v4_veto_ids)}, "
            f"blocked_keys={len(active_blocked_keys):,}, h2_mask_sha={v4_h2_rec['h2_embargo_mask_sha256'][:16]})",
            flush=True,
        )
    else:
        from casmi.specuni.expanded_data import load_h2_embargo_keys

        h2_only_k, _ = load_h2_embargo_keys(ROOT)
        active_blocked_keys = frozenset(v4_h2_blocked_all - h2_only_k)
        print(
            f"[stage2a] V4 fail-closed embargo ACTIVE (veto_bags={len(v4_veto_ids)}, "
            f"v4_blocked_keys={len(active_blocked_keys):,})",
            flush=True,
        )
    fit_bags = _load_s3_bags(
        S3_STRICT_DIR,
        split="fit",
        max_cands=args.cands,
        max_scans=train_s_max,
        seed=args.seed,
        blocked_bag_ids=v4_veto_ids,
        blocked_keys=active_blocked_keys,
    )
    fit_lib_sc = None
    if cfg.use_in_context_library:
        verify_sidecar_embargo_manifest(
            args.in_ctx_sidecar,
            require_v4_clean=True,
            require_h2_mask_sha256=(v4_h2_rec["h2_embargo_mask_sha256"] if use_h2_filter else None),
        )
        fit_lib_sc = LibrarySidecar.open(
            args.in_ctx_sidecar, S3_STRICT_DIR, KMINE2_SPECTRA, KMINE2_PACKED, donor_readout=True, flash_analog=True
        )
        print(
            f"[stage2a] enabled In-Context Library from {args.in_ctx_sidecar} "
            f"(drop={cfg.in_ctx_drop_prob}, unblocked_fit_bags={len(fit_bags):,})",
            flush=True,
        )
    bag_weights = None
    if args.domain_rebalance:
        bag_weights, dom_summary = compute_domain_bag_weights(
            fit_bags, spectra, _parse_domain_weights(args.domain_weights)
        )
        print(f"[stage2a] domain-rebalanced sampling: {json.dumps(dom_summary)}", flush=True)
    if getattr(args, "adduct_rebalance", False):
        add_w, add_summary = compute_adduct_bag_weights(
            fit_bags, spectra, cfg.adducts, minor_weight=float(getattr(args, "minor_adduct_weight", 2.0))
        )
        if bag_weights is None:
            bag_weights = add_w
        else:
            bag_weights = bag_weights * add_w
            bag_weights = bag_weights / max(1e-12, float(bag_weights.mean()))
        print(f"[stage2a] adduct-rebalanced sampling: {json.dumps(add_summary)}", flush=True)
    print(f"[stage2a] loaded {len(fit_bags):,} fit bags (cands<={args.cands}, train_s_max={train_s_max})", flush=True)

    np.random.default_rng(args.seed + start_step)
    t0 = time.monotonic()
    log_path = out_dir / "steps.jsonl"
    B = args.batch_bags
    total_steps = args.total_steps
    stop_step = args.stop_step if args.stop_step > 0 else total_steps
    warmup = int(args.warmup_steps) if int(getattr(args, "warmup_steps", -1)) >= 0 else min(400, total_steps // 10)
    min_lr_arg = float(getattr(args, "min_lr", -1.0))
    min_lr_fac = max(0.0, min(1.0, min_lr_arg / max(1e-12, float(args.lr)))) if min_lr_arg >= 0.0 else 0.05

    def _save(step_now: int, final: bool = False) -> None:
        raw_m = {k.replace("_orig_mod.", ""): v for k, v in model.state_dict().items()}
        raw_e = {k.replace("_orig_mod.", ""): v for k, v in ema.state_dict().items()}
        save_atomic({"config": asdict(cfg), "step": step_now, "model": raw_m, "ema": raw_e, "opt": opt.state_dict()}, ckpt_last)
        save_atomic({"config": asdict(cfg), "step": step_now, "model": raw_e}, out_dir / (f"ema_step{step_now}.pt" if not final else "ema_stage2a.pt"))

    _maybe_compile_model(model, enable=args.compile)
    from casmi.specuni.denoise import DenoiseConfig

    denoise_cfg = DenoiseConfig.from_mode(getattr(cfg, "denoise_mode", "raw"))
    print(f"[stage2a] SpecDenoise mode={denoise_cfg.name} (enabled={denoise_cfg.enabled})", flush=True)
    packer = FastBagPacker(
        store, spectra, adduct_map=adduct_map, p_max=cfg.p_max, library_sidecar=fit_lib_sc, denoise_cfg=denoise_cfg
    )
    expanded_source = None
    expanded_frac = float(getattr(args, "expanded_v4_frac", 0.80))
    expanded_absent_frac = float(getattr(args, "expanded_absent_frac", 0.15))
    expanded_min_sf = int(getattr(args, "expanded_min_same_formula", 0))
    expanded_sf_target = int(getattr(args, "expanded_sf_weight_target", 0))
    expanded_min_mass = float(getattr(args, "expanded_min_mass", 0.0))
    expanded_cf_prob = float(getattr(args, "expanded_cross_formula_prob", 0.50))
    expanded_th = bool(getattr(args, "expanded_tanimoto_hard", False))
    expanded_th_frac = float(getattr(args, "expanded_tanimoto_hard_frac", 0.50))
    if bool(getattr(args, "expanded_v4_data", False)) and expanded_frac > 0.0:
        from casmi.specuni.expanded_data import V4ExpandedBagSource

        expanded_source = V4ExpandedBagSource.load(
            root=ROOT,
            packed_dir=KMINE2_PACKED,
            spectra=spectra,
            domain_rebalance=args.domain_rebalance,
            domain_weights=_parse_domain_weights(args.domain_weights),
            min_same_formula=expanded_min_sf,
            same_formula_weight_target=expanded_sf_target,
            min_mass=expanded_min_mass,
            use_tanimoto_hard=expanded_th,
        )
        print(
            f"[stage2a] enabled V4ExpandedBagSource (frac={expanded_frac:.2f}, absent_frac={expanded_absent_frac:.2f}, "
            f"min_sf={expanded_min_sf}, sf_target={expanded_sf_target}, min_mass={expanded_min_mass:.1f}, "
            f"cf_prob={expanded_cf_prob:.2f}, tanimoto_hard={expanded_th}@{expanded_th_frac:.2f}): "
            f"{json.dumps(expanded_source.audit_receipt)}",
            flush=True,
        )
    hn_packer = None
    hn_bags = None
    hn_frac = float(args.writer_hn_frac)
    if args.writer_hn_pack is not None and Path(args.writer_hn_pack).is_dir() and hn_frac > 0.0:
        hn_dir = Path(args.writer_hn_pack)
        hn_store = PackedStore(hn_dir / "packed")
        hn_spectra = PackedSpectra.load(hn_dir / "spectra")
        hn_adduct_map = _build_adduct_map(hn_spectra, cfg.adducts)
        hn_bags = _load_writer_hn_bags(hn_dir, max_cands=args.cands, max_scans=train_s_max, seed=args.seed + 997)
        hn_packer = FastBagPacker(hn_store, hn_spectra, adduct_map=hn_adduct_map, p_max=cfg.p_max, denoise_cfg=denoise_cfg)
        print(
            f"[stage2a] loaded {len(hn_bags):,} V4-clean writer hard-negative bags from {hn_dir} (hn_frac={hn_frac:.2f})",
            flush=True,
        )
    libopen2_source = None
    libopen2_packer = None
    libopen2_frac = float(getattr(args, "libopen2_recip_frac", 0.85))
    libopen2_batch_bags = int(getattr(args, "libopen2_batch_bags", 0)) or B
    recip_pair_frac = float(getattr(args, "recip_pair_frac", 0.80))
    libopen2_absent_frac = float(getattr(args, "libopen2_absent_frac", 0.15))
    libopen2_cf_prob = float(getattr(args, "libopen2_cross_formula_prob", 0.40))
    libopen2_th = bool(getattr(args, "libopen2_tanimoto_hard", False))
    libopen2_th_frac = float(getattr(args, "libopen2_tanimoto_hard_frac", 0.55))
    recip_weight = float(getattr(args, "recip_weight", 0.0))
    if bool(getattr(args, "libopen2_recip_data", False)) and libopen2_frac > 0.0:
        from casmi.specuni.expanded_data import LibOpen2RecipBagSource

        libopen2_source = LibOpen2RecipBagSource.load(
            root=ROOT,
            epoch_cache_dir=getattr(args, "libopen2_epoch_cache", None),
            domain_rebalance=args.domain_rebalance,
            domain_weights=_parse_domain_weights(args.domain_weights) if args.domain_weights else None,
            use_tanimoto_hard=libopen2_th,
            tanimoto_hard_dir=getattr(args, "libopen2_tanimoto_hard_dir", None),
        )
        lo2_add_map = _build_adduct_map(libopen2_source.spectra, cfg.adducts)
        libopen2_packer = FastBagPacker(
            libopen2_source.store,
            libopen2_source.spectra,
            adduct_map=lo2_add_map,
            p_max=cfg.p_max,
            denoise_cfg=denoise_cfg,
        )
        print(
            f"[stage2a] enabled LibOpen2RecipBagSource (frac={libopen2_frac:.2f}, lo2_B={libopen2_batch_bags}, "
            f"recip_pair_frac={recip_pair_frac:.2f}, recip_w={recip_weight:.2f}, absent_frac={libopen2_absent_frac:.2f}, "
            f"tanimoto_hard={libopen2_th}@{libopen2_th_frac:.2f}): "
            f"{json.dumps(libopen2_source.audit_receipt)}",
            flush=True,
        )
    perm_b = max(2, max(B, libopen2_batch_bags) // 2)
    n_pf = max(1, int(getattr(args, "prefetch_workers", 4)))
    pf = _AsyncDevicePrefetcher(
        _PrefetchBatches(
            packer, fit_bags, batch_bags=B, c_max=args.cands, s_max=train_s_max, perm_b=perm_b,
            seed=args.seed + start_step, n_workers=n_pf, q_size=max(8, 2 * n_pf), pin=(device.type == "cuda"),
            bag_weights=bag_weights,
            hn_packer=hn_packer,
            hn_bags=hn_bags,
            hn_frac=hn_frac,
            expanded_source=expanded_source,
            expanded_frac=expanded_frac,
            expanded_absent_frac=expanded_absent_frac,
            expanded_cross_formula_prob=expanded_cf_prob,
            expanded_tanimoto_hard_frac=expanded_th_frac,
            libopen2_packer=libopen2_packer,
            libopen2_source=libopen2_source,
            libopen2_frac=libopen2_frac,
            libopen2_batch_bags=libopen2_batch_bags,
            recip_pair_frac=recip_pair_frac,
            libopen2_absent_frac=libopen2_absent_frac,
            libopen2_cross_formula_prob=libopen2_cf_prob,
            libopen2_tanimoto_hard_frac=libopen2_th_frac,
            single_scan_drop_prob=float(getattr(args, "single_scan_drop_prob", 0.0)),
        ),
        device,
    )
    ema_cache = None
    model.train()
    try:
        for step in range(start_step + 1, stop_step + 1):
            if step <= warmup and warmup > 0:
                lr_fac = step / max(1, warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr_fac = min_lr_fac + (1.0 - min_lr_fac) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
                pg["lr"] = blr * lr_fac

            raw, shape, meta = pf.next_batch()

            opt.zero_grad(set_to_none=True)
            # Ramp s3_perm_weight smoothly after r_cross builds healthy amplitude so SwapGuard never collapses r_cross
            p_start = int(args.perm_ramp_start)
            p_span = max(1, int(args.perm_ramp_steps))
            perm_ramp = min(1.0, max(0.05, (step - p_start) / float(p_span))) if step > p_start else 0.05
            B_cur = int(meta["b_right"])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out, perm_out = run_unified_step_from_raw(model, raw, shape, meta, compute_perm=True)
                loss_out = compute_specuni_loss(
                    out,
                    truth_idx=meta["truth_idx"][:B_cur],
                    cand_valid=meta["cand_valid"][:B_cur],
                    bag_has_truth=meta["bag_has_truth"][:B_cur],
                    active=torch.ones(B_cur, dtype=torch.bool, device=device),
                    truth_inst_mask=meta["inst_is_truth"],
                    score_perm=perm_out.get("score_perm") if perm_out else None,
                    ll_fwd_perm=perm_out.get("ll_fwd_perm") if perm_out else None,
                    r_cross_perm=perm_out["r_cross_perm"] if perm_out else None,
                    s_duel_perm=perm_out["s_duel_perm"] if perm_out else None,
                    A_neural_perm=perm_out["A_neural_perm"] if perm_out else None,
                    bag_spec_gate_perm=perm_out["bag_spec_gate_perm"] if perm_out else None,
                    cand_valid_perm=perm_out.get("cand_valid_perm") if perm_out else None,
                    perm_target_idx=perm_out.get("perm_target_idx") if perm_out else None,
                    l2sp_anchors=anchors,
                    l2sp_weight=l2sp_weight,
                    bilat_gen_weight=float(getattr(args, "bilat_gen_weight", 0.25)),
                    s3_perm_weight=args.s3_perm_weight * perm_ramp,
                    fwd_perm_weight=float(getattr(args, "fwd_perm_weight", 0.0)) * perm_ramp,
                    shuf_batch_var_weight=float(getattr(args, "shuf_batch_var_weight", 0.0)) * perm_ramp,
                    p_sd_floor=0.05,
                    var_weight=1.0,
                    aux_rcross_weight=float(getattr(args, "aux_rcross_weight", 0.35)),
                    aux_rcross0_weight=(cfg.recycle_aux_w if cfg.use_recycle else 0.0),
                    aux_duel_weight=float(getattr(args, "aux_duel_weight", 0.20)),
                    ce_aux_weight=cfg.ce_aux_weight,
                    recip_partner_idx=meta.get("recip_partner_idx"),
                    recip_mate_bag=meta.get("recip_mate_bag"),
                    recip_weight=recip_weight,
                    detach_fwd_from_list=bool(getattr(args, "detach_fwd_from_list", True)),
                )
            loss_out.total.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
            opt.step()
            ema_cache = _ema_update(ema, model, decay=0.997, _cache=ema_cache)

            if step % 100 == 0 and device.type == "cuda" and torch.cuda.memory_reserved(device) > 20 * (1024**3):
                torch.cuda.empty_cache()
            if step % 500 == 0:
                release_random()
            if step % 100 == 0 or step == stop_step:
                rec = {
                    "step": step,
                    "lr": round(opt.param_groups[0]["lr"], 6),
                    "tot": round(float(loss_out.total.item()), 4),
                    "list": round(float(loss_out.l_list.item()), 4),
                    "abs": round(float(loss_out.l_absent.item()), 4),
                    "bilat": round(float(loss_out.l_bilat_gen.item()), 4),
                    "rc_perm": round(float(loss_out.l_rcross_perm.item()), 4),
                    "fwd_perm": round(float(loss_out.l_fwd_perm.item()), 4) if loss_out.l_fwd_perm is not None else 0.0,
                    "shuf_var": round(float(loss_out.l_shuf_batch_var.item()), 4) if loss_out.l_shuf_batch_var is not None else 0.0,
                    "duel_null": round(float(loss_out.l_duel_null.item()), 4),
                    "duel_gate": round(float(loss_out.l_duel_gate.item()), 4),
                    "ce_aux": round(float(loss_out.l_ce_aux.item()), 4) if loss_out.l_ce_aux is not None else 0.0,
                    "recip": round(float(loss_out.l_recip.item()), 4) if loss_out.l_recip is not None else 0.0,
                    "beta_fwd": round(float(model.beta_fwd.item()), 4),
                    "beta_duel": round(float(model.beta_duel.item()), 4),
                    "beta_regime_fwd": (
                        [round(float(x), 4) for x in F.softplus(model.beta_regime.beta_fwd_raw).detach().cpu().tolist()]
                        if model.beta_regime is not None
                        else None
                    ),
                    "beta_ion": round(float(model.beta_ion.item()), 4),
                    "alpha_gf": round(float(model.grammar_free_nl.alpha_gf.item()), 4) if model.grammar_free_nl is not None else None,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                }
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[stage2a {step:04d}/{total_steps}] {json.dumps(rec)}", flush=True)

            if step % 500 == 0 or (args.wall_budget_s > 0 and (time.monotonic() - t0) >= args.wall_budget_s):
                _save(step, final=(step >= total_steps))
                if args.wall_budget_s > 0 and (time.monotonic() - t0) >= args.wall_budget_s and step < stop_step:
                    print(f"[stage2a] wall budget reached at step {step}; cleanly checkpointed for resume.", flush=True)
                    return

        _save(stop_step, final=(stop_step >= total_steps))
        print(f"[stage2a] finished step {stop_step}/{total_steps}", flush=True)
    finally:
        pf.close()

    if getattr(args, "eval_after_dir", None) is not None and stop_step >= total_steps:
        import gc

        final_ckpt = out_dir / "ema_stage2a.pt"
        eval_dir = Path(args.eval_after_dir)
        eval_mode = str(getattr(args, "eval_after_mode", "fast"))
        eval_bq = int(getattr(args, "eval_batch_queries", 2))
        del model, ema, opt, anchors, trainable_params, fit_bags, store, spectra, packer, pf
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        from casmi.specuni.eval import main as eval_main

        print(f"[stage2a] launching in-process eval ({eval_mode}) on {final_ckpt} -> {eval_dir}", flush=True)
        eval_main(["--ckpt", str(final_ckpt), "--out-dir", str(eval_dir), "--mode", eval_mode, "--batch-queries", str(eval_bq)])


def run_stage2b(args: argparse.Namespace) -> None:
    """Stage 2b (~0.08 GPU-h): Fast cached frozen-trunk Flash v3 RAG + p_absent for full epochs on V4 fit-r25.

    Precomputes the 100%-frozen shared trunk + Head 1 + Head 2 base (`h_base`) + Head 3 (`s_duel`)
    ONCE across all V4-embargoed `fit-r25` bags (~3.5 min on 5090), then trains ONLY `lib_readout.*`
    and `absent_*` for `args.epochs` full epochs (~30 s on 5090). Because `post_cand`, `cross_score_head`,
    `duel_head`, and both trunks remain strictly frozen, `norag` and SwapGuard `table_perm` stay bit-exact.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    cfg.rag_dropout = args.rag_dropout
    cfg.use_exact_flash_feat = bool(getattr(args, "use_exact_flash_feat", False))
    cfg.use_c1_readout = bool(getattr(args, "use_c1_readout", False))
    cfg.c1_dropout = float(getattr(args, "c1_dropout", 0.35))
    cfg.c1_gate_scale = float(getattr(args, "c1_gate_scale", 5.0))
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    if bool(getattr(args, "use_regio_donor_refiner", False)):
        cfg.use_regio_donor_refiner = True
        cfg.regio_refiner_dim = int(getattr(args, "regio_refiner_dim", 64))
        cfg.regio_refiner_heads = int(getattr(args, "regio_refiner_heads", 4))
    model.enable_library_rag()
    model.to(device)

    # Freeze entire shared trunk + Head 1 + Head 2 base + Head 3; train ONLY Flash v3 RAG (+ FormulaDonorDiffRefiner) + absent head!
    # Keeping post_cand & cross_score_head frozen guarantees 100% bit-exact norag & SwapGuard preservation.
    for name, p in model.named_parameters():
        train_p = name.startswith(("lib_readout.", "regio_refiner.", "absent_"))
        p.requires_grad_(train_p)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_regio = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("regio_refiner."))
    print(
        f"[stage2b] frozen-trunk RAG + absent trainable params: {n_train:,} (regio_refiner={n_regio:,}) "
        f"(rag_dropout={cfg.rag_dropout}, exact_flash={cfg.use_exact_flash_feat}, "
        f"c1_readout={cfg.use_c1_readout}, c1_dropout={cfg.c1_dropout}, c1_gate_scale={cfg.c1_gate_scale}, "
        f"use_regio_donor_refiner={cfg.use_regio_donor_refiner})",
        flush=True,
    )

    c1_lr_scale = float(getattr(args, "c1_lr_scale", 3.0))
    regio_lr_scale = float(getattr(args, "regio_lr_scale", 1.0))
    c1_params, regio_params, base_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("lib_readout.c1_readout_net.", "lib_readout.exact_flash_proj.")):
            c1_params.append(p)
        elif name.startswith("regio_refiner."):
            regio_params.append(p)
        else:
            base_params.append(p)
    param_groups = [{"params": base_params, "lr": args.lr, "_scale": 1.0}]
    if c1_params:
        param_groups.append({"params": c1_params, "lr": args.lr * c1_lr_scale, "_scale": c1_lr_scale})
    if regio_params:
        param_groups.append({"params": regio_params, "lr": args.lr * regio_lr_scale, "_scale": regio_lr_scale})
    opt = torch.optim.AdamW(
        param_groups,
        lr=args.lr,
        weight_decay=float(getattr(args, "weight_decay", 0.02)),
        fused=(device.type == "cuda"),
    )
    ema = copy.deepcopy(model).eval()

    # Fail-closed V4 (+ optional opaque-H2) embargo on fit bags, candidates, AND donor sidecar!
    from casmi.specuni.expanded_data import load_h2_embargo_keys, load_v4_h2_blocked_keys

    v4_veto_ids_2b = _load_v4_fit_veto_ids(ROOT)
    v4_h2_blk_2b, v4_h2_rec_2b = load_v4_h2_blocked_keys(ROOT)
    use_h2_2b = bool(getattr(args, "h2_embargo_filter", False))
    if use_h2_2b:
        blk_keys_2b = v4_h2_blk_2b
        req_h2_sha_2b = v4_h2_rec_2b["h2_embargo_mask_sha256"]
    else:
        h2_only_2b, _ = load_h2_embargo_keys(ROOT)
        blk_keys_2b = frozenset(v4_h2_blk_2b - h2_only_2b)
        req_h2_sha_2b = None
    blk_keys_l_2b = sorted(blk_keys_2b)
    b_df = pl.read_parquet(S3_STRICT_DIR / "bags.parquet").filter(pl.col("split") == "fit")
    n_raw_2b = b_df.height
    b_df = b_df.filter(~pl.col("bag_id").is_in(sorted(v4_veto_ids_2b)))
    if "truth_key" in b_df.columns:
        b_df = b_df.filter(~pl.col("truth_key").is_in(blk_keys_l_2b))
        if b_df.filter(pl.col("truth_key").is_in(blk_keys_l_2b)).height != 0:
            raise RuntimeError("[stage2b] truth_key embargo check failed")
    print(
        f"[stage2b] {'V4+H2' if use_h2_2b else 'V4'} fail-closed embargo ACTIVE: {n_raw_2b:,} -> {b_df.height:,} clean fit bags "
        f"(dropped {n_raw_2b - b_df.height:,}, veto_bags={len(v4_veto_ids_2b)}, blocked_keys={len(blk_keys_2b):,})",
        flush=True,
    )
    b_df = b_df.filter(pl.col("spectra").list.len() > 0)
    l_df = pl.read_parquet(S3_STRICT_DIR / "lists_s3.parquet").join(b_df.select("bag_id", "bag_has_truth"), on="bag_id", how="inner")
    k_col_2b = "key" if "key" in l_df.columns else ("ik14" if "ik14" in l_df.columns else None)
    if k_col_2b is not None:
        l_df = l_df.filter(~pl.col(k_col_2b).is_in(blk_keys_l_2b))
        if l_df.filter(pl.col(k_col_2b).is_in(blk_keys_l_2b)).height != 0:
            raise RuntimeError("[stage2b] candidate key embargo check failed")
    store = PackedStore(KMINE2_PACKED)
    spectra = PackedSpectra.load(KMINE2_SPECTRA)
    adduct_map = _build_adduct_map(spectra, cfg.adducts)
    fit_sidecar = Path(getattr(args, "fit_sidecar", FIT_R25_SIDECAR))
    sc_meta_2b = verify_sidecar_embargo_manifest(
        fit_sidecar,
        require_v4_clean=True,
        require_h2_mask_sha256=req_h2_sha_2b,
    )
    lib_sc = LibrarySidecar.open(
        fit_sidecar, S3_STRICT_DIR, KMINE2_SPECTRA, KMINE2_PACKED, donor_readout=True, flash_analog=True
    )
    print(
        f"[stage2b] opened verified LibrarySidecar from {fit_sidecar} "
        f"(v4_leak_check={sc_meta_2b.get('v4_leak_check')}, h2_mask_leak_check={sc_meta_2b.get('h2_mask_leak_check')})",
        flush=True,
    )

    f_vocab = l_df.select("formula").unique(maintain_order=True).with_row_index("_fid")
    l_df = l_df.join(f_vocab, on="formula", how="left")
    l_df = (
        l_df.sort(["bag_id", "is_true", "rank"], descending=[False, True, False])
        .with_columns(pl.cum_count("row").over("bag_id").alias("_pos"))
        .filter(pl.col("_pos") <= args.cands)
        .drop("_pos")
    )
    grouped = (
        l_df.group_by("bag_id", maintain_order=True)
        .agg(pl.col("row").alias("rows"), pl.col("_fid").alias("fids"), pl.col("is_true").alias("is_true"))
        .join(b_df.select("bag_id", "spectra", "bag_has_truth", "qid"), on="bag_id", how="inner")
    )
    bags = []
    for r in grouped.iter_rows(named=True):
        t_idx = next((i for i, t in enumerate(r["is_true"]) if t), -1)
        bags.append(
            {
                "bag_id": int(r["bag_id"]),
                "qid": int(r["qid"]),
                "rows": list(r["rows"]),
                "formula_ids": list(r["fids"]),
                "spectra": list(r["spectra"])[: cfg.s_max],
                "truth_idx": t_idx,
                "bag_has_truth": bool(r["bag_has_truth"]) and (t_idx >= 0),
            }
        )
    N_bags = len(bags)
    C = int(args.cands)
    P = int(cfg.p_max)
    print(f"[stage2b] V4-embargoed fit-r25 bags: {N_bags:,} (C={C}, P={P}, epochs={args.epochs})", flush=True)

    # Pass 0: Precompute frozen trunk + Head 1 + Head 2 base (`h_base`) + Head 3 (`s_duel`) ONCE (with optional disk cache)!
    t0 = time.monotonic()
    cache_path_arg = getattr(args, "cache_path", None)
    cache_file = Path(cache_path_arg) if cache_path_arg is not None else None
    loaded_from_cache = False
    if cache_file is not None and cache_file.is_file():
        cached = torch.load(cache_file, map_location="cpu", weights_only=False)
        if int(cached["c_h_base"].shape[0]) == N_bags and int(cached["c_h_base"].shape[1]) == C:
            c_h_base = cached["c_h_base"]
            c_qp = cached["c_qp"]
            c_ll_fwd = cached["c_ll_fwd"]
            c_ll_ion = cached["c_ll_ion"]
            c_s_duel = cached["c_s_duel"]
            c_score_0 = cached["c_score_0"]
            c_r_cross_0 = cached["c_r_cross_0"]
            c_r_rec = cached["c_r_rec"]
            c_r_gf = cached["c_r_gf"]
            c_s_bilat = cached["c_s_bilat"]
            c_expl = cached["c_expl"]
            c_unm = cached["c_unm"]
            c_gate = cached["c_gate"]
            c_cvalid = cached["c_cvalid"]
            c_cfid = cached["c_cfid"]
            c_truth = cached["c_truth"]
            c_has_t = cached["c_has_t"]
            c_w = cached["c_w"]
            c_pvalid = cached["c_pvalid"]
            c_bag_ids = cached["c_bag_ids"]
            c_row_glob = cached["c_row_glob"]
            c_peak_sid = cached["c_peak_sid"]
            c_peak_loc = cached["c_peak_loc"]
            loaded_from_cache = True
            print(f"[stage2b cache] loaded frozen-trunk cache from {cache_file} in {time.monotonic()-t0:.1f}s", flush=True)
            del cached

    if not loaded_from_cache:
        c_h_base = torch.empty((N_bags, C, cfg.d_cross), dtype=torch.bfloat16)
        c_qp = torch.empty((N_bags, P, cfg.d_spec), dtype=torch.bfloat16)
        c_ll_fwd = torch.empty((N_bags, C), dtype=torch.float32)
        c_ll_ion = torch.empty((N_bags, C), dtype=torch.float32)
        c_s_duel = torch.empty((N_bags, C), dtype=torch.float32)
        c_score_0 = torch.empty((N_bags, C), dtype=torch.float32)
        c_r_cross_0 = torch.empty((N_bags, C), dtype=torch.float32)
        c_r_rec = torch.zeros((N_bags, C), dtype=torch.float32) if cfg.use_recycle else None
        c_r_gf = torch.zeros((N_bags, C), dtype=torch.float32) if cfg.use_grammar_free_nl else None
        c_s_bilat = torch.zeros((N_bags, C), dtype=torch.float32) if cfg.use_bilat_unmatched else None
        c_expl = torch.empty((N_bags, C), dtype=torch.float32)
        c_unm = torch.empty((N_bags, C), dtype=torch.float32)
        c_gate = torch.empty((N_bags,), dtype=torch.float32)
        c_cvalid = torch.zeros((N_bags, C), dtype=torch.bool)
        c_cfid = torch.zeros((N_bags, C), dtype=torch.int64)
        c_truth = torch.full((N_bags,), -1, dtype=torch.int64)
        c_has_t = torch.zeros((N_bags,), dtype=torch.bool)
        c_w = torch.zeros((N_bags, P), dtype=torch.float32)
        c_pvalid = torch.zeros((N_bags, P), dtype=torch.bool)
        c_bag_ids = np.asarray([b["bag_id"] for b in bags], dtype=np.int64)
        c_row_glob = np.full((N_bags, C), -1, dtype=np.int64)
        c_peak_sid = np.full((N_bags, P), -1, dtype=np.int64)
        c_peak_loc = np.full((N_bags, P), -1, dtype=np.int64)

        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        from casmi.specuni.denoise import DenoiseConfig

        denoise_cfg_2b = DenoiseConfig.from_mode(getattr(cfg, "denoise_mode", "raw"))
        print(f"[stage2b] SpecDenoise mode={denoise_cfg_2b.name} (enabled={denoise_cfg_2b.enabled})", flush=True)
        _maybe_compile_model(model, enable=bool(getattr(args, "compile", True)))
        packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=P, denoise_cfg=denoise_cfg_2b)
        B_cache = int(args.cache_batch_bags)
        use_cuda = device.type == "cuda"
        # Cap BOTH multi-bag Pass-0 slices AND oversized singleton bags to <= 160k fragments under d_pair=256.
        units = plan_frag_bounded_pass0_units(
            bags,
            store.frag_off if hasattr(store, "frag_off") else None,
            max_bags=B_cache,
            max_frags=160_000,
        )

        def _pack_unit(u: dict):
            if u["kind"] == "range":
                a, b = int(u["i0"]), int(u["i1"])
                return u, packer.pack(bags[a:b], c_max=C, s_max=cfg.s_max, perm_b=0, pin=use_cuda)
            sub_b = u["bag"]
            return u, packer.pack([sub_b], c_max=len(sub_b["rows"]), s_max=cfg.s_max, perm_b=0, pin=use_cuda)

        def _commit_cached(pending_item: tuple | None) -> None:
            if pending_item is None:
                return
            u_item, sc_c, hb_c, qp_c, gt_c, m_cpu, has_rec, has_gf, has_bilat, done_ev = pending_item
            if done_ev is not None:
                done_ev.synchronize()
            if u_item["kind"] == "range":
                pi0, pi1 = int(u_item["i0"]), int(u_item["i1"])
                c_h_base[pi0:pi1] = hb_c
                c_qp[pi0:pi1] = qp_c
                c_gate[pi0:pi1] = gt_c
                c_ll_fwd[pi0:pi1] = sc_c[0]
                c_ll_ion[pi0:pi1] = sc_c[1]
                c_s_duel[pi0:pi1] = sc_c[2]
                c_score_0[pi0:pi1] = sc_c[3]
                c_r_cross_0[pi0:pi1] = sc_c[4]
                c_expl[pi0:pi1] = sc_c[5]
                c_unm[pi0:pi1] = sc_c[6]
                s_idx = 7
                if has_rec and c_r_rec is not None:
                    c_r_rec[pi0:pi1] = sc_c[s_idx]
                    s_idx += 1
                if has_gf and c_r_gf is not None:
                    c_r_gf[pi0:pi1] = sc_c[s_idx]
                    s_idx += 1
                if has_bilat and c_s_bilat is not None:
                    c_s_bilat[pi0:pi1] = sc_c[s_idx]
                c_cvalid[pi0:pi1] = m_cpu["cand_valid"]
                c_cfid[pi0:pi1] = m_cpu["cand_formula_id"]
                c_truth[pi0:pi1] = m_cpu["truth_idx"]
                c_has_t[pi0:pi1] = m_cpu["bag_has_truth"]
                c_w[pi0:pi1] = m_cpu["sb_w"]
                c_pvalid[pi0:pi1] = m_cpu["sb_peak_valid"]
                c_row_glob[pi0:pi1] = m_cpu["cand_row_global"]
                c_peak_sid[pi0:pi1] = m_cpu["peak_sid"]
                c_peak_loc[pi0:pi1] = m_cpu["peak_orig_local"]
            else:
                bi = int(u_item["bag_idx"])
                slots = u_item["slots"]
                slots_t = torch.tensor(slots, dtype=torch.long)
                n_s = len(slots)
                c_h_base[bi, slots_t] = hb_c[0, :n_s]
                c_ll_fwd[bi, slots_t] = sc_c[0, 0, :n_s]
                c_ll_ion[bi, slots_t] = sc_c[1, 0, :n_s]
                c_s_duel[bi, slots_t] = sc_c[2, 0, :n_s]
                c_score_0[bi, slots_t] = sc_c[3, 0, :n_s]
                c_r_cross_0[bi, slots_t] = sc_c[4, 0, :n_s]
                c_expl[bi, slots_t] = sc_c[5, 0, :n_s]
                c_unm[bi, slots_t] = sc_c[6, 0, :n_s]
                s_idx = 7
                if has_rec and c_r_rec is not None:
                    c_r_rec[bi, slots_t] = sc_c[s_idx, 0, :n_s]
                    s_idx += 1
                if has_gf and c_r_gf is not None:
                    c_r_gf[bi, slots_t] = sc_c[s_idx, 0, :n_s]
                    s_idx += 1
                if has_bilat and c_s_bilat is not None:
                    c_s_bilat[bi, slots_t] = sc_c[s_idx, 0, :n_s]
                c_cvalid[bi, slots_t] = m_cpu["cand_valid"][0, :n_s]
                c_cfid[bi, slots_t] = m_cpu["cand_formula_id"][0, :n_s]
                c_row_glob[bi, slots] = m_cpu["cand_row_global"][0, :n_s]
                if int(u_item["chunk_idx"]) == 0:
                    c_qp[bi] = qp_c[0]
                    c_gate[bi] = gt_c[0]
                    c_w[bi] = m_cpu["sb_w"][0]
                    c_pvalid[bi] = m_cpu["sb_peak_valid"][0]
                    c_peak_sid[bi] = m_cpu["peak_sid"][0]
                    c_peak_loc[bi] = m_cpu["peak_orig_local"][0]
                    c_truth[bi] = int(bags[bi]["truth_idx"])
                    c_has_t[bi] = bool(bags[bi]["bag_has_truth"])

        model.eval()
        with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as ex:
            futs: deque = deque(ex.submit(_pack_unit, u) for u in units[:6])
            next_sub = 6
            idx_s = 0
            pending = None
            while futs:
                fut = futs.popleft()
                u_cur, (raw_cpu, shape, meta_cpu) = fut.result()
                if next_sub < len(units):
                    futs.append(ex.submit(_pack_unit, units[next_sub]))
                    next_sub += 1
                raw = _move_to_dev(raw_cpu, device)
                meta = _move_to_dev(meta_cpu, device)
                del raw_cpu
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                    out, _ = run_unified_step_from_raw(model, raw, shape, meta, library=None, compute_perm=False)
                scalar_list = [
                    out.ll_fwd.float(),
                    out.ll_ion.float(),
                    out.s_duel.float(),
                    out.score.float(),
                    out.r_cross.float(),
                    out.explained_bag.float(),
                    out.unmatched_bag.float(),
                ]
                has_rec = (c_r_rec is not None) and (out.r_rec is not None)
                has_gf = (c_r_gf is not None) and (out.r_gf is not None)
                has_bilat = (c_s_bilat is not None) and (out.s_bilat is not None)
                if has_rec:
                    scalar_list.append(out.r_rec.float())
                if has_gf:
                    scalar_list.append(out.r_gf.float())
                if has_bilat:
                    scalar_list.append(out.s_bilat.float())
                scalars_cpu = torch.stack(scalar_list, dim=0).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).to("cpu", non_blocking=use_cuda)
                hb_cpu = out.h_base.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).bfloat16().to("cpu", non_blocking=use_cuda)
                qp_cpu = out.qp.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).bfloat16().to("cpu", non_blocking=use_cuda)
                gt_cpu = out.bag_spec_gate.float().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).to("cpu", non_blocking=use_cuda)
                done_ev = None
                if use_cuda:
                    done_ev = torch.cuda.Event()
                    done_ev.record()
                del out, raw, meta
                _commit_cached(pending)
                pending = (u_cur, scalars_cpu, hb_cpu, qp_cpu, gt_cpu, meta_cpu, has_rec, has_gf, has_bilat, done_ev)
                idx_s += 1
                done_b = int(u_cur["i1"]) if u_cur["kind"] == "range" else (int(u_cur["bag_idx"]) + 1)
                if (idx_s % 200 == 0) or (idx_s == len(units)):
                    print(f"[stage2b cache] {done_b:,}/{N_bags:,} bags cached in {time.monotonic()-t0:.1f}s", flush=True)
            _commit_cached(pending)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            save_atomic(
                {
                    "c_h_base": c_h_base,
                    "c_qp": c_qp,
                    "c_ll_fwd": c_ll_fwd,
                    "c_ll_ion": c_ll_ion,
                    "c_s_duel": c_s_duel,
                    "c_score_0": c_score_0,
                    "c_r_cross_0": c_r_cross_0,
                    "c_r_rec": c_r_rec,
                    "c_r_gf": c_r_gf,
                    "c_s_bilat": c_s_bilat,
                    "c_expl": c_expl,
                    "c_unm": c_unm,
                    "c_gate": c_gate,
                    "c_cvalid": c_cvalid,
                    "c_cfid": c_cfid,
                    "c_truth": c_truth,
                    "c_has_t": c_has_t,
                    "c_w": c_w,
                    "c_pvalid": c_pvalid,
                    "c_bag_ids": c_bag_ids,
                    "c_row_glob": c_row_glob,
                    "c_peak_sid": c_peak_sid,
                    "c_peak_loc": c_peak_loc,
                },
                cache_file,
            )
            print(f"[stage2b cache] saved frozen-trunk cache to {cache_file}", flush=True)
    release_random()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Pass 1: Train ONLY lib_readout + absent_* for full `args.epochs` epochs!
    from casmi.isoformer.c1_sidecar import C1CandidateStore, attach_c1_features
    from casmi.isoformer.library import LibraryEvidence
    from casmi.specuni.losses import listwise_present_loss, r_cross_swapguard_loss
    from casmi.treecross.rag import assemble_sidecar_for_treecross

    c1_store: C1CandidateStore | None = None
    c1_path = getattr(args, "c1_scores_path", None)
    c1_min_prob = float(getattr(args, "c1_min_prob", 0.0))
    if cfg.use_c1_readout and c1_path is not None and Path(c1_path).is_file():
        c1_store = C1CandidateStore.load(Path(c1_path), min_prob=c1_min_prob)
        n_active_c1 = int((c1_store.feats[:, 4] > 0.5).sum()) if len(c1_store.keys) else 0
        print(
            f"[stage2b] loaded C1CandidateStore from {c1_path}: {len(c1_store.keys):,} (bag_id, row) entries "
            f"(min_prob={c1_min_prob:.2f}, active={n_active_c1:,})",
            flush=True,
        )
    elif cfg.use_c1_readout:
        raise ValueError("--use-c1-readout requires a valid --c1-scores-path parquet file")

    sg_perm_bags = int(getattr(args, "sg_perm_bags", 0))
    sg_perm_weight = float(getattr(args, "sg_perm_weight", 0.0))
    sg_perm_var_weight = float(getattr(args, "sg_perm_var_weight", 0.0))
    analog_mean_weight = float(getattr(args, "analog_mean_weight", 0.0))
    c1_oos_weight = float(getattr(args, "c1_oos_weight", 1.0 if cfg.use_c1_readout else 0.0))
    analog_zm_weight = float(getattr(args, "analog_zero_mean_weight", 0.0))
    regio_oos_weight = float(getattr(args, "regio_oos_weight", 0.0))
    regio_s0_jitter = float(getattr(args, "regio_s0_jitter", 0.0))

    rng = np.random.default_rng(args.seed)
    B = int(args.rag_batch_bags)
    steps_per_epoch = max(1, N_bags // B)
    total_steps = args.steps if args.steps > 0 else int(args.epochs * steps_per_epoch)
    warmup = min(200, total_steps // 10)
    t_tr = time.monotonic()
    print(
        f"[stage2b train] B={B}, sg_perm_bags={sg_perm_bags}, sg_perm_weight={sg_perm_weight}, "
        f"sg_perm_var_weight={sg_perm_var_weight}, analog_zm_weight={analog_zm_weight}, "
        f"analog_mean_weight={analog_mean_weight}, c1_oos_weight={c1_oos_weight}, "
        f"regio_oos_weight={regio_oos_weight}, regio_lr_scale={regio_lr_scale}, regio_s0_jitter={regio_s0_jitter}, "
        f"steps/epoch={steps_per_epoch}, total_steps={total_steps} ({args.epochs} epochs)",
        flush=True,
    )

    # Keep frozen trunk/post_cand in eval mode; ONLY lib_readout + regio_refiner + absent_* in train mode!
    model.eval()
    if model.lib_readout is not None:
        model.lib_readout.train()
    if model.regio_refiner is not None:
        model.regio_refiner.train()
    for mod in (model.absent_q_att, model.absent_q_proj, model.absent_mlp):
        if mod is not None:
            mod.train()

    from collections import deque as _deque
    from concurrent.futures import ThreadPoolExecutor as _TPE

    use_cuda_2b = device.type == "cuda"
    gate_exact_2b = bool(getattr(args, "c1_gate_exact_eligible", False))
    cfg.c1_gate_exact_eligible = gate_exact_2b
    model.cfg.c1_gate_exact_eligible = gate_exact_2b
    ema.cfg.c1_gate_exact_eligible = gate_exact_2b
    step_indices: list[np.ndarray] = []
    order = rng.permutation(N_bags)
    ptr = 0
    for _ in range(total_steps):
        if ptr + B > N_bags:
            order = rng.permutation(N_bags)
            ptr = 0
        step_indices.append(order[ptr : ptr + B].copy())
        ptr += B

    def _pin_t(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        return t.pin_memory() if use_cuda_2b else t

    def _prep_2b_batch(idx_np: np.ndarray):
        lib_cpu = assemble_sidecar_for_treecross(
            lib_sc,
            c_bag_ids[idx_np],
            c_row_glob[idx_np],
            c_peak_sid[idx_np],
            c_peak_loc[idx_np],
            c_pvalid[idx_np].numpy(),
        )
        if c1_store is not None:
            lib_cpu = attach_c1_features(lib_cpu, c1_store.assemble(c_bag_ids[idx_np], c_row_glob[idx_np]))
        if gate_exact_2b:
            lib_cpu = _apply_c1_gate_exact_eligible(lib_cpu)
        if use_cuda_2b:
            lib_cpu = lib_cpu._replace(
                **{
                    f: (getattr(lib_cpu, f).pin_memory() if isinstance(getattr(lib_cpu, f), torch.Tensor) else getattr(lib_cpu, f))
                    for f in lib_cpu._fields
                }
            )
        idx_t = torch.from_numpy(idx_np)
        pack_cpu = (
            _pin_t(c_h_base[idx_t]),
            _pin_t(c_qp[idx_t]),
            _pin_t(c_w[idx_t]),
            _pin_t(c_pvalid[idx_t]),
            _pin_t(c_cvalid[idx_t]),
            _pin_t(c_cfid[idx_t]),
            _pin_t(c_ll_fwd[idx_t]),
            _pin_t(c_ll_ion[idx_t]),
            _pin_t(c_s_duel[idx_t]),
            _pin_t(c_score_0[idx_t]),
            _pin_t(c_r_cross_0[idx_t]),
            _pin_t(c_r_rec[idx_t]) if c_r_rec is not None else None,
            _pin_t(c_r_gf[idx_t]) if c_r_gf is not None else None,
            _pin_t(c_s_bilat[idx_t]) if c_s_bilat is not None else None,
            _pin_t(c_expl[idx_t]),
            _pin_t(c_unm[idx_t]),
            _pin_t(c_gate[idx_t]),
            _pin_t(c_truth[idx_t]),
            _pin_t(c_has_t[idx_t]),
        )
        return lib_cpu, pack_cpu

    def _to_dev_2b(lib_cpu, pack_cpu):
        lib_d = move_library(lib_cpu, device)
        pack_d = tuple(t.to(device, non_blocking=True) if t is not None else None for t in pack_cpu)
        return lib_d, pack_d

    stage2b_trainable = [p for p in model.parameters() if p.requires_grad]
    ema_cache_2b = None
    h2d_stream = torch.cuda.Stream(device=device) if use_cuda_2b else None

    with _TPE(max_workers=2) as pf_ex:
        pf_futs: _deque = _deque()
        next_sub = 0
        while next_sub < min(8, total_steps):
            pf_futs.append(pf_ex.submit(_prep_2b_batch, step_indices[next_sub]))
            next_sub += 1

        def _stage_next():
            nonlocal next_sub
            if not pf_futs:
                return None
            l_c, p_c = pf_futs.popleft().result()
            if next_sub < total_steps:
                pf_futs.append(pf_ex.submit(_prep_2b_batch, step_indices[next_sub]))
                next_sub += 1
            if h2d_stream is not None:
                with torch.cuda.stream(h2d_stream):
                    return _to_dev_2b(l_c, p_c)
            return _to_dev_2b(l_c, p_c)

        staged = _stage_next()

        for step in range(1, total_steps + 1):
            if step <= warmup:
                lr_fac = step / max(1, warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr_fac = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = args.lr * float(pg.get("_scale", 1.0)) * lr_fac

            assert staged is not None
            if h2d_stream is not None:
                cur_s = torch.cuda.current_stream(device)
                cur_s.wait_stream(h2d_stream)
            lib_ev, pack_dev = staged
            if h2d_stream is not None:
                for f in lib_ev._fields:
                    v = getattr(lib_ev, f)
                    if isinstance(v, torch.Tensor):
                        v.record_stream(cur_s)
                for t in pack_dev:
                    if t is not None:
                        t.record_stream(cur_s)
            if step < total_steps:
                l_c, p_c = pf_futs.popleft().result()
                if next_sub < total_steps:
                    pf_futs.append(pf_ex.submit(_prep_2b_batch, step_indices[next_sub]))
                    next_sub += 1
                if h2d_stream is not None:
                    with torch.cuda.stream(h2d_stream):
                        staged = _to_dev_2b(l_c, p_c)
                else:
                    staged = _to_dev_2b(l_c, p_c)
            else:
                staged = None

            (
                h_base_b, qp_b, w_b, pv_b, cv_b, cfid_b, ll_fwd_b, ll_ion_b, s_duel_b,
                score0_b, rc0_b, r_rec_b, r_gf_b, s_bilat_b, expl_b, unm_b, gate_b, truth_b, has_t_b,
            ) = pack_dev

            opt.zero_grad(set_to_none=True)
            # Simulate realistic full-span out-of-sample score_0 uncertainty (matching W1's ~16.8-nat span & ~50% Top-1)
            # so c1_readout_net learns the true Bayesian log-odds scale (+15..+25 nats) without in-sample starvation!
            # Pass clean frozen `score0_b` to FormulaDonorDiffRefiner and OOS-noised `score0_c1_ctx` strictly to C1 readout.
            s0_mean = torch.where(cv_b, score0_b, torch.zeros_like(score0_b)).sum(dim=-1, keepdim=True) / cv_b.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            score0_oos = torch.where(cv_b, 0.60 * (score0_b - s0_mean) + 4.5 * torch.randn_like(score0_b), torch.zeros_like(score0_b))
            score0_c1_ctx = score0_oos if c1_oos_weight > 0.0 else score0_b
            if regio_s0_jitter > 0.0:
                score0_reg_in = torch.where(
                    cv_b, 0.70 * (score0_b - s0_mean) + regio_s0_jitter * torch.randn_like(score0_b), torch.zeros_like(score0_b)
                )
            else:
                score0_reg_in = score0_b

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model.forward_rag_from_base(
                    h_base=h_base_b,
                    qp=qp_b,
                    w=w_b,
                    peak_valid=pv_b,
                    cand_valid=cv_b,
                    cand_formula_id=cfid_b,
                    ll_fwd=ll_fwd_b,
                    ll_ion=ll_ion_b,
                    s_duel=s_duel_b,
                    explained_bag=expl_b,
                    unmatched_bag=unm_b,
                    bag_spec_gate=gate_b,
                    library=lib_ev,
                    r_rec=r_rec_b,
                    r_gf=r_gf_b,
                    s_bilat=s_bilat_b,
                    score_0=score0_reg_in,
                    score_0_c1=score0_c1_ctx,
                )
                loss_out = compute_specuni_loss(
                    out,
                    truth_idx=truth_b,
                    cand_valid=cv_b,
                    bag_has_truth=has_t_b,
                    active=torch.ones(B, dtype=torch.bool, device=device),
                    absent_weight=0.40,
                    bilat_gen_weight=0.0,
                    s3_perm_weight=0.0,
                    duel_null_weight=0.0,
                    l2sp_weight=0.0,
                    aux_rcross_weight=0.25,
                    aux_duel_weight=0.0,
                )
                l_c1_oos = out.score.new_zeros((), dtype=torch.float32)
                if c1_oos_weight > 0.0 and out.lib_out is not None and out.lib_out.r_lib_c1 is not None and lib_ev.c1_feat is not None:
                    has_c1_bag = ((lib_ev.c1_feat[..., 4] > 0.5) & cv_b).any(dim=-1)
                    if has_c1_bag.any():
                        l_c1_oos = listwise_present_loss(
                            score0_oos.detach() + out.lib_out.r_lib_c1.float(),
                            truth_b,
                            cv_b,
                            has_t_b,
                            has_c1_bag,
                        )
                if (
                    c1_oos_weight > 0.0
                    and cfg.use_exact_flash_feat
                    and out.lib_out is not None
                    and out.lib_out.r_lib_exact is not None
                    and out.lib_out.has_exact is not None
                    and out.lib_out.has_exact.any()
                ):
                    l_c1_oos = l_c1_oos + 0.15 * listwise_present_loss(
                        score0_oos.detach() + out.lib_out.r_lib_exact.float(),
                        truth_b,
                        cv_b,
                        has_t_b,
                        out.lib_out.has_exact,
                    )
                l_analog_mean = out.score.new_zeros((), dtype=torch.float32)
                if analog_mean_weight > 0.0 and out.lib_out is not None and out.lib_out.r_lib_analog is not None:
                    a_mask = cv_b & (
                        out.lib_out.has_analog[:, None]
                        if out.lib_out.has_analog is not None
                        else torch.ones((B, 1), dtype=torch.bool, device=device)
                    )
                    cnt_a = a_mask.float().sum(dim=-1)
                    has_a = cnt_a > 0.5
                    if has_a.any():
                        r_la = out.lib_out.r_lib_analog.float()
                        mean_a = torch.where(a_mask, r_la, torch.zeros_like(r_la)).sum(dim=-1) / cnt_a.clamp(min=1.0)
                        l_analog_mean = (mean_a.square() * has_a.float()).sum() / has_a.float().sum().clamp(min=1.0)
                l_sg = out.score.new_zeros((), dtype=torch.float32)
                if sg_perm_bags > 0 and sg_perm_weight > 0.0 and B >= 2:
                    pb = min(sg_perm_bags, B)
                    sh = (torch.arange(pb, device=device) + 1) % B
                    # Leak-free cross-bag pair: randomly assign valid candidate-donor pairs from bag `sh`
                    # so bag `i`'s true-donor Tanimotos never leak into `_neighbor_aggregates` under SwapGuard.
                    pair_sh = lib_ev.pair[sh]
                    cv_sh = cv_b[sh]
                    k_p = pair_sh.shape[1]
                    rand_key = torch.rand((pb, k_p), device=device) + (~cv_sh).float() * 2.0
                    valid_order = rand_key.argsort(dim=-1)
                    m_sh = cv_sh.sum(dim=-1, keepdim=True).clamp(min=1)
                    slot_idx = torch.arange(k_p, device=device)[None, :] % m_sh
                    k_src = valid_order.gather(1, slot_idx)
                    pair_perm = pair_sh.gather(
                        1, k_src[:, :, None, None].expand(-1, -1, pair_sh.shape[2], pair_sh.shape[3])
                    ).masked_fill(~cv_b[:pb, :, None, None], 0.0)
                    lib_perm = LibraryEvidence(
                        peak=lib_ev.peak[sh],
                        peak_valid=lib_ev.peak_valid[sh],
                        direct=lib_ev.direct[sh],
                        donor=lib_ev.donor[sh],
                        pair=pair_perm,
                        same_key=torch.zeros_like(lib_ev.same_key[:pb]),
                        donor_valid=lib_ev.donor_valid[sh] if lib_ev.donor_valid is not None else None,
                        flash_entropy=lib_ev.flash_entropy[sh] if lib_ev.flash_entropy is not None else None,
                        same_metric_key=torch.zeros_like(lib_ev.same_metric_key[:pb]) if lib_ev.same_metric_key is not None else None,
                        c1_feat=torch.zeros_like(lib_ev.c1_feat[:pb]) if lib_ev.c1_feat is not None else None,
                    )
                    out_perm = model.forward_rag_from_base(
                        h_base=h_base_b[:pb],
                        qp=qp_b[sh],
                        w=w_b[sh],
                        peak_valid=pv_b[sh],
                        cand_valid=cv_b[:pb],
                        cand_formula_id=cfid_b[:pb],
                        ll_fwd=ll_fwd_b[:pb],
                        ll_ion=ll_ion_b[:pb],
                        s_duel=s_duel_b[:pb],
                        explained_bag=expl_b[:pb],
                        unmatched_bag=unm_b[:pb],
                        bag_spec_gate=gate_b[sh],
                        library=lib_perm,
                        r_rec=r_rec_b[:pb] if r_rec_b is not None else None,
                        r_gf=r_gf_b[:pb] if r_gf_b is not None else None,
                        s_bilat=s_bilat_b[:pb] if s_bilat_b is not None else None,
                        score_0=score0_b[:pb],
                        score_0_c1=score0_c1_ctx[:pb],
                    )
                    l_sg = r_cross_swapguard_loss(
                        out.r_cross[:pb] - rc0_b[:pb],
                        out_perm.r_cross - rc0_b[:pb],
                        cv_b[:pb],
                        truth_b[:pb],
                        has_t_b[:pb],
                        torch.ones(pb, dtype=torch.bool, device=device),
                        var_weight=sg_perm_var_weight,
                    )
                l_analog_zm = out.score.new_zeros((), dtype=torch.float32)
                if (
                    analog_zm_weight > 0.0
                    and out.lib_out is not None
                    and out.lib_out.r_lib_analog is not None
                    and out.lib_out.has_analog is not None
                    and out.lib_out.has_analog.any()
                ):
                    r_a = out.lib_out.r_lib_analog.float()
                    valid_f = cv_b.float()
                    mean_a = (r_a * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp(min=1.0)
                    l_analog_zm = (mean_a[out.lib_out.has_analog] ** 2).mean()
                l_regio_oos = out.score.new_zeros((), dtype=torch.float32)
                if (
                    regio_oos_weight > 0.0
                    and out.r_regio is not None
                    and out.lib_out is not None
                    and out.lib_out.has_analog is not None
                ):
                    t_safe = truth_b.clamp(0, C - 1)
                    t_fid = cfid_b.gather(1, t_safe[:, None])  # (B, 1)
                    sf_t = cv_b & (cfid_b == t_fid) & (t_fid >= 0)
                    ok_reg = has_t_b & (truth_b >= 0) & out.lib_out.has_analog & (sf_t.sum(dim=-1) >= 2)
                    if ok_reg.any():
                        sf_f = sf_t.float()
                        s0_fm = (score0_b * sf_f).sum(dim=-1, keepdim=True) / sf_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                        s0_sf_oos = torch.where(
                            sf_t,
                            0.60 * (score0_b - s0_fm) + 2.0 * torch.randn_like(score0_b),
                            torch.zeros_like(score0_b),
                        )
                        r_reg_f = out.r_regio.float()
                        l_regio_oos = listwise_present_loss(
                            s0_sf_oos.detach() + r_reg_f, truth_b, sf_t, has_t_b, ok_reg
                        ) + 0.35 * listwise_present_loss(r_reg_f, truth_b, sf_t, has_t_b, ok_reg)
                total_loss = (
                    loss_out.total
                    + c1_oos_weight * l_c1_oos
                    + regio_oos_weight * l_regio_oos
                    + sg_perm_weight * l_sg
                    + analog_zm_weight * l_analog_zm
                    + analog_mean_weight * l_analog_mean
                )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(stage2b_trainable, 2.0)
            opt.step()
            ema_cache_2b = _ema_update(ema, model, decay=0.995, _cache=ema_cache_2b)

            if step % 200 == 0 or step == total_steps:
                ep_now = step / steps_per_epoch
                print(
                    f"[stage2b ep={ep_now:.2f} {step:04d}/{total_steps}] lr={opt.param_groups[0]['lr']:.6f} "
                    f"tot={total_loss.item():.4f} list={loss_out.l_list.item():.4f} c1_oos={l_c1_oos.item():.4f} "
                    f"reg_oos={l_regio_oos.item():.4f} abs={loss_out.l_absent.item():.4f} sg={l_sg.item():.4f} azm={l_analog_zm.item():.4f} am={l_analog_mean.item():.4f} "
                    f"train_s={time.monotonic()-t_tr:.1f}s total_s={time.monotonic()-t0:.1f}s",
                    flush=True,
                )

    save_atomic(
        {
            "config": asdict(cfg),
            "step": total_steps,
            "model": ema.state_dict(),
            "c1_gate_exact_eligible": bool(gate_exact_2b),
        },
        out_dir / "ema_stage2b.pt",
    )
    print(f"[stage2b] saved {out_dir / 'ema_stage2b.pt'} (total {time.monotonic()-t0:.1f}s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="SpecUni v1 training & profiling CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_p = sub.add_parser("profile")
    sp_p.add_argument("--steps", type=int, default=20)
    sp_p.add_argument("--batch-bags", type=int, default=8)
    sp_p.add_argument("--cands", type=int, default=16)
    sp_p.add_argument("--train-s-max", type=int, default=6)
    sp_p.add_argument("--d-cross", type=int, default=256)
    sp_p.add_argument("--cross-layers", type=int, default=3)
    sp_p.add_argument("--duel-axial-layers", type=int, default=2)
    sp_p.add_argument("--layerscale-init", type=float, default=0.0)
    sp_p.add_argument("--freeze-bottom-gnn", type=int, default=4)
    sp_p.add_argument("--freeze-head1", action=argparse.BooleanOptionalAction, default=False)
    sp_p.add_argument("--l2sp-weight", type=float, default=1e-2)
    sp_p.add_argument("--backbone-lr-scale", type=float, default=0.15)
    sp_p.add_argument("--bottom-gnn-lr-scale", type=float, default=None)
    sp_p.add_argument("--bottom-gnn-layers", type=int, default=3)
    sp_p.add_argument("--domain-rebalance", action=argparse.BooleanOptionalAction, default=False)
    sp_p.add_argument("--domain-weights", type=str, default="")
    sp_p.add_argument("--adduct-rebalance", action=argparse.BooleanOptionalAction, default=False)
    sp_p.add_argument("--minor-adduct-weight", type=float, default=2.0)
    sp_p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    sp_p.add_argument("--grad-checkpoint-layers", action=argparse.BooleanOptionalAction, default=True)
    sp_p.add_argument("--checkpoint-energies", action=argparse.BooleanOptionalAction, default=True)
    sp_p.add_argument("--v7-arch", action="store_true", help="Enable all SpecUni v7-arch upgrades (0+1+2)")
    sp_p.add_argument("--use-real-frag-atoms", action="store_true")
    sp_p.add_argument("--use-nl-pair-bias", action="store_true")
    sp_p.add_argument("--use-nl-triangle", action="store_true")
    sp_p.add_argument("--use-attn-pooling", action="store_true")
    sp_p.add_argument("--use-mol-graphormer", action="store_true")
    sp_p.add_argument("--mol-graphormer-layers", type=int, default=2)
    sp_p.add_argument("--v9-obs", action="store_true", help="Enable SpecUni v9-obs (latent CE + prec/iso obs)")
    sp_p.add_argument("--use-latent-ce", action="store_true")
    sp_p.add_argument("--use-prec-iso-obs", action="store_true")
    sp_p.add_argument("--ce-drop-prob", type=float, default=0.0)
    sp_p.add_argument("--ce-drop-head1-only", action="store_true")
    sp_p.add_argument("--ce-aux-weight", type=float, default=0.0)
    sp_p.add_argument("--p-max", type=int, default=160)
    sp_p.add_argument("--use-grammar-free-nl", action="store_true")
    sp_p.add_argument("--grammar-free-dim", type=int, default=128)
    sp_p.add_argument("--grammar-free-heads", type=int, default=4)
    sp_p.add_argument("--gf-unexplained-only", action="store_true")
    sp_p.add_argument("--use-mass-self-cal", action="store_true")
    sp_p.add_argument("--use-atom-peak", action="store_true")
    sp_p.add_argument("--atom-peak-dim", type=int, default=128)
    sp_p.add_argument("--atom-peak-heads", type=int, default=4)
    sp_p.add_argument("--atom-peak-gate-init", type=float, default=0.0)
    sp_p.add_argument("--use-peak-duel", action="store_true")
    sp_p.add_argument("--peak-duel-dim", type=int, default=64)
    sp_p.add_argument("--use-bilat-unmatched", action="store_true")
    sp_p.add_argument("--use-zeroce-multice-head1", action="store_true")
    sp_p.add_argument("--use-frag-tree-pair-bias", action="store_true")
    sp_p.add_argument("--use-peak-residual-duel", action="store_true")
    sp_p.add_argument("--clean-head1-math", action="store_true")
    sp_p.add_argument("--in-context-library", action=argparse.BooleanOptionalAction, default=False)
    sp_p.add_argument("--in-ctx-drop-prob", type=float, default=0.45)
    sp_p.add_argument("--in-ctx-sidecar", type=Path, default=FIT_R4_SIDECAR)
    sp_p.add_argument("--use-recycle", action="store_true", help="Enable 1-step analysis-by-synthesis recycling")
    sp_p.add_argument("--recycle-eval-k", type=int, default=16)
    sp_p.add_argument("--recycle-temp", type=float, default=1.0)
    sp_p.add_argument("--recycle-aux-w", type=float, default=0.25)
    sp_p.add_argument("--out-dir", type=Path, default=None)

    sp_1 = sub.add_parser("stage1")
    sp_1.add_argument("--out-dir", type=Path, required=True)
    sp_1.add_argument("--epochs", type=int, default=6)
    sp_1.add_argument("--batch-mols", type=int, default=128)
    sp_1.add_argument("--lr", type=float, default=3e-4)
    sp_1.add_argument("--seed", type=int, default=42)

    sp_2a = sub.add_parser("stage2a")
    sp_2a.add_argument("--out-dir", type=Path, required=True)
    sp_2a.add_argument("--init-ckpt", type=Path, default=None)
    sp_2a.add_argument("--v5-run-dir", type=Path, default=V5_RUN_DIR, help="ForwardPhysicsV5 run dir for config & default Head-1 init")
    sp_2a.add_argument("--v5-ckpt-name", type=str, default="ema_fixed.pt", help="Forward checkpoint filename inside --v5-run-dir")
    sp_2a.add_argument("--h2-embargo-filter", action=argparse.BooleanOptionalAction, default=False, help="Exclude H2-embargoed bags & candidate keys via blind opaque mask")
    sp_2a.add_argument("--libopen2-recip-data", action=argparse.BooleanOptionalAction, default=False, help="Stream V4+H2-clean library_open_v2 + heavy-NP rivals + reciprocal isomer pairs")
    sp_2a.add_argument("--libopen2-recip-frac", type=float, default=0.85, help="Fraction of Stage-2a batches drawn from LibOpen2RecipBagSource")
    sp_2a.add_argument("--libopen2-batch-bags", type=int, default=0, help="Batch bags for LibOpen2RecipBagSource batches (0 = use --batch-bags)")
    sp_2a.add_argument("--recip-pair-frac", type=float, default=0.80, help="Fraction of bags in each libopen2 batch formed as reciprocal (A,B) isomer pairs")
    sp_2a.add_argument("--recip-weight", type=float, default=0.50, help="Weight of SwapGuard-proof reciprocal isomer loss")
    sp_2a.add_argument("--libopen2-absent-frac", type=float, default=0.15, help="Absent fraction on non-reciprocal single libopen2 bags")
    sp_2a.add_argument("--libopen2-cross-formula-prob", type=float, default=0.40, help="Cross-formula 10-ppm rival probability in libopen2 bags")
    sp_2a.add_argument("--libopen2-tanimoto-hard", action=argparse.BooleanOptionalAction, default=False, help="Use big-endian Morgan2-2048 Top-24 Tanimoto hard same-formula rivals in LibOpen2RecipBagSource")
    sp_2a.add_argument("--libopen2-tanimoto-hard-frac", type=float, default=0.55, help="Fraction of same-formula rival slots reserved for Tanimoto-hard near-isomers")
    sp_2a.add_argument("--libopen2-tanimoto-hard-dir", type=Path, default=None, help="Override Tanimoto hard rival index dir")
    sp_2a.add_argument("--libopen2-epoch-cache", type=Path, default=None, help="Override forward_v6_libopen2_epoch_v1 cache dir")
    sp_2a.add_argument("--scratch-head1", action=argparse.BooleanOptionalAction, default=False, help="Skip V5_CKPT warm-start and train forward_v5 from random initialization")
    sp_2a.add_argument("--batch-bags", type=int, default=4)
    sp_2a.add_argument("--cands", type=int, default=16)
    sp_2a.add_argument("--train-s-max", type=int, default=6)
    sp_2a.add_argument("--d-cross", type=int, default=256)
    sp_2a.add_argument("--cross-layers", type=int, default=3)
    sp_2a.add_argument("--duel-axial-layers", type=int, default=2)
    sp_2a.add_argument("--layerscale-init", type=float, default=0.0)
    sp_2a.add_argument("--writer-hn-pack", type=Path, default=None)
    sp_2a.add_argument("--writer-hn-frac", type=float, default=0.18)
    sp_2a.add_argument("--backbone-lr-scale", type=float, default=0.15)
    sp_2a.add_argument("--head-lr-scale", type=float, default=1.0)
    sp_2a.add_argument("--aux-mod-lr-scale", type=float, default=1.0)
    sp_2a.add_argument("--aux-mod-weight-decay", type=float, default=None)
    sp_2a.add_argument("--bottom-gnn-lr-scale", type=float, default=None)
    sp_2a.add_argument("--bottom-gnn-layers", type=int, default=3)
    sp_2a.add_argument("--cascade-lr-scale", type=float, default=0.05)
    sp_2a.add_argument("--bilat-gen-weight", type=float, default=0.25)
    sp_2a.add_argument("--domain-rebalance", action=argparse.BooleanOptionalAction, default=False)
    sp_2a.add_argument("--domain-weights", type=str, default="")
    sp_2a.add_argument("--adduct-rebalance", action=argparse.BooleanOptionalAction, default=False)
    sp_2a.add_argument("--minor-adduct-weight", type=float, default=2.0)
    sp_2a.add_argument("--total-steps", type=int, default=8000)
    sp_2a.add_argument("--stop-step", type=int, default=0)
    sp_2a.add_argument("--wall-budget-s", type=float, default=1450.0)
    sp_2a.add_argument("--lr", type=float, default=3e-4)
    sp_2a.add_argument("--min-lr", type=float, default=-1.0, help="Cosine floor LR (<0 uses 0.05 * lr)")
    sp_2a.add_argument("--warmup-steps", type=int, default=-1, help="Linear warmup steps (<0 uses min(400, total_steps // 10))")
    sp_2a.add_argument("--s3-perm-weight", type=float, default=0.25)
    sp_2a.add_argument("--aux-rcross-weight", type=float, default=0.35)
    sp_2a.add_argument("--aux-duel-weight", type=float, default=0.20)
    sp_2a.add_argument("--single-scan-drop-prob", type=float, default=0.0, help="Training-only probability of dropping multi-scan bags down to 1 random scan")
    sp_2a.add_argument("--intensity-warp-prob", type=float, default=0.0, help="Training-only per-scan power-law intensity warp probability")
    sp_2a.add_argument("--intensity-warp-gamma-lo", type=float, default=0.6, help="Min power-law intensity warp exponent gamma")
    sp_2a.add_argument("--intensity-warp-gamma-hi", type=float, default=1.6, help="Max power-law intensity warp exponent gamma")
    sp_2a.add_argument("--free-score-scales", action=argparse.BooleanOptionalAction, default=False, help="Remove >=1.0 beta_fwd floor (softplus init 0.35) and add learnable beta_duel (init 1.0)")
    sp_2a.add_argument("--use-regime-score-scales", action=argparse.BooleanOptionalAction, default=False, help="SpecUni v36 4-regime acquisition-conditioned (has_ce, is_multiscan) beta_fwd & beta_duel")
    sp_2a.add_argument("--fwd-perm-weight", type=float, default=0.0, help="Shift-invariant SwapGuard anti-prior weight on Head-1 ll_fwd_perm")
    sp_2a.add_argument("--shuf-batch-var-weight", type=float, default=0.0, help="Cross-batch foreign-spectrum invariance regularizer weight on unified score_perm")
    sp_2a.add_argument("--detach-fwd-from-list", action=argparse.BooleanOptionalAction, default=True, help="Detach Head-1 ll_fwd from L_list & L_recip (False enables true end-to-end Forward-v6b fine-tuning)")
    sp_2a.add_argument("--perm-ramp-start", type=int, default=400)
    sp_2a.add_argument("--perm-ramp-steps", type=int, default=800)
    sp_2a.add_argument("--freeze-bottom-gnn", type=int, default=0)
    sp_2a.add_argument("--new-only-prefixes", type=str, default="", help="Comma-separated module prefixes receiving full base_lr when warm-starting (overrides default new_prefix_list)")
    sp_2a.add_argument("--freeze-head1", action=argparse.BooleanOptionalAction, default=False, help="Freeze Head-1 (forward_v5) completely (eval + no_grad + bit-identical EMA)")
    sp_2a.add_argument("--freeze-latent-ce", action=argparse.BooleanOptionalAction, default=False, help="With --freeze-head1, also freeze pretrained latent_ce_est so Head-1 runs 100% under no_grad + Fused Energy Triton")
    sp_2a.add_argument("--prefetch-workers", type=int, default=4, help="CPU prefetch worker threads for Stage-2a batch packing")
    sp_2a.add_argument("--init-head1-only", action=argparse.BooleanOptionalAction, default=False, help="When --init-ckpt is set, load ONLY forward_v5.* weights and keep all other modules freshly initialized")
    sp_2a.add_argument("--init-latent-ce", action=argparse.BooleanOptionalAction, default=False, help="With --init-head1-only, also warm-start shape-matching latent_ce_est.* weights from --init-ckpt")
    sp_2a.add_argument("--init-head1-and-duel", action=argparse.BooleanOptionalAction, default=False, help="When --init-ckpt is set, load forward_v5.* and compatible duel_head.* weights while keeping new peak_duel/cross_layers/atom_peak/spec/absent freshly initialized")
    sp_2a.add_argument("--l2sp-weight", type=float, default=1e-2, help="L2-SP anchor weight on trainable forward_v5 params (0 disables)")
    sp_2a.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    sp_2a.add_argument("--grad-checkpoint-layers", action=argparse.BooleanOptionalAction, default=True)
    sp_2a.add_argument("--checkpoint-energies", action=argparse.BooleanOptionalAction, default=True)
    sp_2a.add_argument("--v7-arch", action="store_true", help="Enable all SpecUni v7-arch upgrades (0+1+2)")
    sp_2a.add_argument("--use-real-frag-atoms", action="store_true")
    sp_2a.add_argument("--use-nl-pair-bias", action="store_true")
    sp_2a.add_argument("--use-nl-triangle", action="store_true")
    sp_2a.add_argument("--use-attn-pooling", action="store_true")
    sp_2a.add_argument("--use-mol-graphormer", action="store_true")
    sp_2a.add_argument("--mol-graphormer-layers", type=int, default=2)
    sp_2a.add_argument("--use-grammar-free-nl", action="store_true")
    sp_2a.add_argument("--grammar-free-dim", type=int, default=128)
    sp_2a.add_argument("--grammar-free-heads", type=int, default=4)
    sp_2a.add_argument("--gf-unexplained-only", action="store_true")
    sp_2a.add_argument("--use-mass-self-cal", action="store_true")
    sp_2a.add_argument("--use-atom-peak", action="store_true", help="Enable AtomPeak fine-grained atom-to-peak cross-attention")
    sp_2a.add_argument("--atom-peak-dim", type=int, default=128)
    sp_2a.add_argument("--atom-peak-heads", type=int, default=4)
    sp_2a.add_argument("--atom-peak-gate-init", type=float, default=0.0, help="Initial LayerScale value for AtomPeak res_gate (default 0.0)")
    sp_2a.add_argument("--use-peak-atom-xattn", action="store_true", help="Enable SpecUni v35 2-layer Zero-Prior-Bypass Peak-to-Atom Cross-Attention")
    sp_2a.add_argument("--peak-atom-xattn-layers", type=int, default=2)
    sp_2a.add_argument("--peak-atom-xattn-dim", type=int, default=128)
    sp_2a.add_argument("--peak-atom-xattn-heads", type=int, default=4)
    sp_2a.add_argument("--peak-atom-xattn-topk", type=int, default=48)
    sp_2a.add_argument("--peak-atom-xattn-gate-init", type=float, default=0.05)
    sp_2a.add_argument("--use-peak-duel", action="store_true", help="Enable PeakDuel per-peak competitive differential in SpecUniDuelHead")
    sp_2a.add_argument("--peak-duel-dim", type=int, default=64)
    sp_2a.add_argument("--use-bilat-unmatched", action="store_true", help="Enable bilateral unexplained-peak penalty log(1 - unmatched_obs + eps)")
    sp_2a.add_argument("--use-zeroce-multice-head1", action="store_true", help="Enable eval-only Head-1 Multi-CE {10,20,40,60} eV Bayesian TTA when CE=NaN/0")
    sp_2a.add_argument("--use-frag-tree-pair-bias", action="store_true", help="Enable candidate-specific FragTree parent-child + NL-cascade pairwise peak edges")
    sp_2a.add_argument("--use-peak-residual-duel", action="store_true", help="Enable PeakDuel v2 O(K x P) per-peak explanation-residual cross-candidate attention")
    sp_2a.add_argument("--clean-head1-math", action="store_true", help="SpecUni v29 clean Head-1 math: exact iv before match_likelihood, per-row emission row_emb, and trainable duel_frag_proj under freeze_head1")
    sp_2a.add_argument("--denoise-mode", type=str, default="raw", help="Pure-physics SpecDenoise mode (raw, A, B, C, AB, AC, BC, ABC)")
    sp_2a.add_argument("--expanded-v4-data", action=argparse.BooleanOptionalAction, default=False, help="Stream 235k strictly V4-clean owners + 3.0M unblocked rivals")
    sp_2a.add_argument("--expanded-v4-frac", type=float, default=0.80, help="Per-bag probability of sampling from V4ExpandedBagSource vs S3")
    sp_2a.add_argument("--expanded-absent-frac", type=float, default=0.15, help="Fraction of V4ExpandedBagSource bags with truth dropped for Head 4")
    sp_2a.add_argument("--expanded-min-same-formula", type=int, default=0, help="Minimum same-formula rivals required for V4ExpandedBagSource owner sampling")
    sp_2a.add_argument("--expanded-sf-weight-target", type=int, default=0, help="Weight V4ExpandedBagSource owners by min(n_sf, target)/target when > 0")
    sp_2a.add_argument("--expanded-min-mass", type=float, default=0.0, help="Minimum neutral mass (Da) for active V4ExpandedBagSource owners (0 = no filter)")
    sp_2a.add_argument("--expanded-cross-formula-prob", type=float, default=0.50, help="Probability of reserving 10-ppm cross-formula rivals in V4ExpandedBagSource bags")
    sp_2a.add_argument("--expanded-tanimoto-hard", action=argparse.BooleanOptionalAction, default=False, help="Sample Tanimoto-hard same-formula near-isomers in V4ExpandedBagSource")
    sp_2a.add_argument("--expanded-tanimoto-hard-frac", type=float, default=0.50, help="Fraction of same-formula negatives drawn from top-24 Tanimoto-hard rivals")
    sp_2a.add_argument("--eval-after-dir", type=Path, default=None)
    sp_2a.add_argument("--eval-after-mode", choices=("kill_gate", "fast", "full"), default="fast")
    sp_2a.add_argument("--eval-batch-queries", type=int, default=2)
    sp_2a.add_argument("--v9-obs", action="store_true", help="Enable SpecUni v9-obs (latent CE + prec/iso obs)")
    sp_2a.add_argument("--use-latent-ce", action="store_true")
    sp_2a.add_argument("--use-prec-iso-obs", action="store_true")
    sp_2a.add_argument("--ce-drop-prob", type=float, default=0.0)
    sp_2a.add_argument("--bag-ce-drop-prob", type=float, default=0.0, help="Training-only whole-bag 0%-CE dropout probability")
    sp_2a.add_argument("--ce-drop-head1-only", action="store_true")
    sp_2a.add_argument("--ce-aux-weight", type=float, default=0.0)
    sp_2a.add_argument("--p-max", type=int, default=160)
    sp_2a.add_argument("--in-context-library", action=argparse.BooleanOptionalAction, default=False)
    sp_2a.add_argument("--in-ctx-drop-prob", type=float, default=0.45)
    sp_2a.add_argument("--in-ctx-sidecar", type=Path, default=FIT_R4_SIDECAR)
    sp_2a.add_argument("--use-recycle", action="store_true", help="Enable 1-step analysis-by-synthesis recycling")
    sp_2a.add_argument("--recycle-eval-k", type=int, default=16)
    sp_2a.add_argument("--recycle-temp", type=float, default=1.0)
    sp_2a.add_argument("--recycle-aux-w", type=float, default=0.25)
    sp_2a.add_argument("--fresh", action="store_true")
    sp_2a.add_argument("--seed", type=int, default=42)

    sp_2b = sub.add_parser("stage2b")
    sp_2b.add_argument("--out-dir", type=Path, required=True)
    sp_2b.add_argument("--init-ckpt", type=Path, required=True)
    sp_2b.add_argument("--cache-batch-bags", type=int, default=24)
    sp_2b.add_argument("--rag-batch-bags", type=int, default=32)
    sp_2b.add_argument("--cands", type=int, default=24)
    sp_2b.add_argument("--epochs", type=int, default=6)
    sp_2b.add_argument("--steps", type=int, default=0, help="Override total steps (0 = epochs * steps_per_epoch)")
    sp_2b.add_argument("--lr", type=float, default=3e-4)
    sp_2b.add_argument("--weight-decay", type=float, default=0.02)
    sp_2b.add_argument("--rag-dropout", type=float, default=0.35)
    sp_2b.add_argument("--use-exact-flash-feat", action="store_true")
    sp_2b.add_argument("--use-c1-readout", action="store_true")
    sp_2b.add_argument("--c1-dropout", type=float, default=0.35)
    sp_2b.add_argument("--c1-gate-scale", type=float, default=8.0)
    sp_2b.add_argument("--c1-lr-scale", type=float, default=3.0)
    sp_2b.add_argument("--c1-oos-weight", type=float, default=1.0)
    sp_2b.add_argument("--c1-scores-path", type=Path, default=None)
    sp_2b.add_argument("--c1-min-prob", type=float, default=0.0)
    sp_2b.add_argument("--c1-gate-exact-eligible", action=argparse.BooleanOptionalAction, default=False, help="Gate same_key by confirmed C1 evidence (exact parity with serve_v10_native)")
    sp_2b.add_argument("--h2-embargo-filter", action=argparse.BooleanOptionalAction, default=False, help="Exclude H2-embargoed fit bags & candidate keys via blind opaque mask")
    sp_2b.add_argument("--use-regio-donor-refiner", action="store_true", help="Attach same-formula FormulaDonorDiffRefiner in Stage-2b")
    sp_2b.add_argument("--regio-refiner-dim", type=int, default=64)
    sp_2b.add_argument("--regio-refiner-heads", type=int, default=4)
    sp_2b.add_argument("--regio-lr-scale", type=float, default=1.0, help="LR multiplier for regio_refiner.* params")
    sp_2b.add_argument("--regio-oos-weight", type=float, default=0.0, help="OOS within-formula ranking supervision on r_regio")
    sp_2b.add_argument("--regio-s0-jitter", type=float, default=0.0, help="Training-only Gaussian jitter on score_0 input to regio_refiner")
    sp_2b.add_argument("--cache-path", type=Path, default=None, help="Optional disk path to save/reuse Pass-0 frozen-trunk cache")
    sp_2b.add_argument("--fit-sidecar", type=Path, default=FIT_R25_SIDECAR)
    sp_2b.add_argument("--sg-perm-bags", type=int, default=0)
    sp_2b.add_argument("--sg-perm-weight", type=float, default=0.0)
    sp_2b.add_argument(
        "--analog-zero-mean-weight",
        type=float,
        default=0.0,
        help="Optional L2 penalty on per-query mean_k(r_lib_analog) to prevent query-constant offset drift",
    )
    sp_2b.add_argument("--sg-perm-var-weight", type=float, default=0.0)
    sp_2b.add_argument("--analog-mean-weight", type=float, default=0.0)
    sp_2b.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    sp_2b.add_argument("--seed", type=int, default=42)

    args = p.parse_args(argv)
    if args.cmd == "profile":
        run_profile(args)
    elif args.cmd == "stage1":
        run_stage1(args)
    elif args.cmd == "stage2a":
        run_stage2a(args)
    elif args.cmd == "stage2b":
        run_stage2b(args)


if __name__ == "__main__":
    main()
