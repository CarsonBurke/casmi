"""Build V4+H2-clean `SpecEmbed-ANN v3` FP16 embedding index over `DistillStore` COCONUT+LOTUS NPs.

Reads `data/cache/distill_coconut_lotus_fwd5_v4clean/` (`406k` NPs, `2.44M` dual-pol `20/40/60 eV`
`timsTOF` spectra simulated by `Forward-v5-10xData-ZeroCE`), enforces airtight V4 + blind-opaque-H2
zero-exposure (`data/splits/h2_embargo_mask_library_open_v2.npy`, verified SHA-256, NEVER touching
sealed `data/splits/h2_frozen_20261127/`), encodes all 6 channels with frozen `SpecEmbed-ANN v3`
(`runs/analogs/specembed_ann_v3/best.pt`), and pools via its trained `scan_gate` into L2-normalized
FP16 bag embeddings (`embeddings.npy`, `keys.parquet`, `meta.json` compatible with
`validate_specembed_index_compatibility`).

Optionally also saves polarity-specific `[M+H]+` / `[M-H]-` pooled embeddings to `--pol-out-dir`
for controlled comparison against all-6 pooling on single-polarity queries.

Queue via `mlq submit --priority 2` + `scripts/host/gpuscope --mem 8G --vram 8`.
ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO sealed `H2` access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from numba import njit, prange

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/library_open_v2").exists() else ROOT.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import usage  # noqa: E402
from casmi.analogs_embed import (  # noqa: E402
    MAX_ADDUCT_ID,
    load_specembed_checkpoint,
    pool_bag_embeddings,
)
from casmi.distill.store import DistillStore  # noqa: E402
from casmi.generate.modular_np import load_v4_embargo_keys  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.denoise import (  # noqa: E402
    ABOVE_PMZ_DA,
    DEFECT_NEG_INTERCEPT,
    DEFECT_NEG_SLOPE,
    DEFECT_POS_INTERCEPT,
    DEFECT_POS_SLOPE,
    RINGING_MAX_DA,
    RINGING_MIN_DA,
)
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.bienc import _build_strict_v4_blocked  # noqa: E402

EXPECTED_H2_MASK_SHA256 = "43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70"
PROTON_MASS = 1.007276466621
DISTILL_CH_CE = np.array([20.0, 40.0, 60.0, 20.0, 40.0, 60.0], dtype=np.float32)


def _sha256_file(path: Path) -> dict[str, object]:
    with path.open("rb") as fh:
        return {"sha256": hashlib.file_digest(fh, "sha256").hexdigest(), "bytes": path.stat().st_size}


def load_verified_h2_library_embargo_mask(
    mask_path: Path,
    mask_meta_path: Path,
    lib_structures_path: Path,
    *,
    expected_mask_sha256: str | None = EXPECTED_H2_MASK_SHA256,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify H2 mask SHA-256 AND `library_structures_sha256` BEFORE applying the boolean mask."""
    for req_p in (mask_path, mask_meta_path, lib_structures_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"H2 library embargo verification missing required file: {req_p}")

    mask_meta = json.loads(mask_meta_path.read_text())
    if not isinstance(mask_meta, dict):
        raise ValueError(f"H2 mask metadata is not a JSON object: {mask_meta_path}")

    with mask_path.open("rb") as fh:
        mask_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    if expected_mask_sha256 is not None and mask_sha != expected_mask_sha256:
        raise RuntimeError(f"H2 mask sha256 mismatch: {mask_sha} != {expected_mask_sha256}")
    rec_mask_sha = str(mask_meta.get("mask_sha256") or "")
    if not rec_mask_sha or mask_sha != rec_mask_sha:
        raise RuntimeError(f"H2 mask sha256 mismatch vs metadata: {mask_sha} != {rec_mask_sha}")

    rec_lib_sha = str(mask_meta.get("library_structures_sha256") or "")
    if not rec_lib_sha:
        raise RuntimeError(f"H2 mask metadata missing required `library_structures_sha256`: {mask_meta_path}")
    with lib_structures_path.open("rb") as fh:
        obs_lib_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    if obs_lib_sha != rec_lib_sha:
        raise RuntimeError(
            f"H2 mask library_structures_sha256 mismatch: "
            f"structures.parquet={obs_lib_sha} != mask_meta={rec_lib_sha}"
        )

    h2_drop = np.load(mask_path)
    exp_rows = int(mask_meta.get("n_library_rows", -1))
    exp_keep = int(mask_meta.get("n_keep", -1))
    if h2_drop.dtype != np.bool_ or h2_drop.ndim != 1:
        raise RuntimeError(f"Unexpected H2 mask dtype/shape: dtype={h2_drop.dtype}, shape={h2_drop.shape}")
    if exp_rows >= 0 and len(h2_drop) != exp_rows:
        raise RuntimeError(f"H2 mask length mismatch vs metadata: {len(h2_drop)} != {exp_rows}")
    if exp_keep >= 0 and int((~h2_drop).sum()) != exp_keep:
        raise RuntimeError(f"H2 mask keep count mismatch vs metadata: {int((~h2_drop).sum())} != {exp_keep}")

    return h2_drop, {
        "mask_sha256": mask_sha,
        "library_structures_sha256": obs_lib_sha,
        "n_library_rows": int(len(h2_drop)),
        "n_keep": int((~h2_drop).sum()),
    }


def compute_ordered_keys_sha256(keys: list[str] | tuple[str, ...]) -> str:
    """Compute a deterministic SHA-256 over the exact ordered 14-char key sequence."""
    h = hashlib.sha256()
    h.update(f"{len(keys)}\n".encode())
    for k in keys:
        h.update(f"{str(k)[:14]}\n".encode())
    return h.hexdigest()


def compute_distill_polarity_manifest_sha256(
    *,
    ordered_keys_sha256: str,
    n_keys: int,
    dim: int,
    keys_sha256: str,
    embeddings_all6_sha256: str,
    embeddings_pos_sha256: str,
    embeddings_neg_sha256: str,
) -> str:
    """Single manifest SHA-256 binding ordered keys + all three polarity embedding arrays (`all6/pos/neg`)."""
    payload = {
        "format": "casmi-specembed-ann-distill-polarity-manifest-v1",
        "n_keys": int(n_keys),
        "dim": int(dim),
        "ordered_keys_sha256": str(ordered_keys_sha256),
        "keys_sha256": str(keys_sha256),
        "embeddings_all6_sha256": str(embeddings_all6_sha256),
        "embeddings_pos_sha256": str(embeddings_pos_sha256),
        "embeddings_neg_sha256": str(embeddings_neg_sha256),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_distill_polarity_manifest(
    out_dir: Path,
    *,
    keys_path: Path | None = None,
    all6_path: Path | None = None,
    pos_path: Path | None = None,
    neg_path: Path | None = None,
    h2_mask_sha256: str | None = None,
    library_structures_sha256: str | None = None,
) -> dict[str, Any]:
    """Build a verified polarity manifest binding ordered keys + `embeddings{,_pos,_neg}.npy`."""
    d = Path(out_dir)
    kp = Path(keys_path) if keys_path is not None else (d / "keys.parquet")
    ap = Path(all6_path) if all6_path is not None else (d / "embeddings.npy")
    pp = Path(pos_path) if pos_path is not None else (d / "embeddings_pos.npy")
    np_p = Path(neg_path) if neg_path is not None else (d / "embeddings_neg.npy")
    for req_p in (kp, ap, pp, np_p):
        if not req_p.is_file():
            raise FileNotFoundError(f"Distill polarity manifest missing required file: {req_p}")

    kdf = pl.read_parquet(kp, columns=["key"])
    ordered_keys = [str(k)[:14] for k in kdf["key"].to_list()]
    n_keys = len(ordered_keys)
    e_all = np.load(ap, mmap_mode="r")
    e_pos = np.load(pp, mmap_mode="r")
    e_neg = np.load(np_p, mmap_mode="r")
    if e_all.ndim != 2 or e_all.shape[0] != n_keys:
        raise ValueError(f"embeddings.npy shape {e_all.shape} incompatible with {n_keys} keys")
    if e_pos.shape != e_all.shape or e_neg.shape != e_all.shape:
        raise ValueError(
            f"Polarity embedding shape mismatch: all6={e_all.shape}, pos={e_pos.shape}, neg={e_neg.shape}"
        )
    dim = int(e_all.shape[1])

    ord_sha = compute_ordered_keys_sha256(ordered_keys)
    keys_dig = _sha256_file(kp)
    all6_dig = _sha256_file(ap)
    pos_dig = _sha256_file(pp)
    neg_dig = _sha256_file(np_p)
    man_sha = compute_distill_polarity_manifest_sha256(
        ordered_keys_sha256=ord_sha,
        n_keys=n_keys,
        dim=dim,
        keys_sha256=str(keys_dig["sha256"]),
        embeddings_all6_sha256=str(all6_dig["sha256"]),
        embeddings_pos_sha256=str(pos_dig["sha256"]),
        embeddings_neg_sha256=str(neg_dig["sha256"]),
    )
    out: dict[str, Any] = {
        "format": "casmi-specembed-ann-distill-polarity-manifest-v1",
        "n_keys": int(n_keys),
        "dim": int(dim),
        "ordered_keys_sha256": ord_sha,
        "keys": keys_dig,
        "embeddings": all6_dig,
        "embeddings_pos": pos_dig,
        "embeddings_neg": neg_dig,
        "polarity_manifest_sha256": man_sha,
    }
    if h2_mask_sha256 is not None:
        out["h2_mask_sha256"] = str(h2_mask_sha256)
    if library_structures_sha256 is not None:
        out["library_structures_sha256"] = str(library_structures_sha256)
    return out


def verify_distill_polarity_manifest(
    dist_cache: Path,
    *,
    pos_path: Path | None = None,
    neg_path: Path | None = None,
    require_polarity: bool = True,
) -> dict[str, Any]:
    """Verify ordered keys + `embeddings{,_pos,_neg}.npy` against recorded single manifest SHA-256.

    Fails closed (`FileNotFoundError` / `ValueError`) on missing manifest, missing files,
    shape mismatch, or any SHA-256 mismatch.
    """
    d = Path(dist_cache)
    meta_p = d / "meta.json"
    if not meta_p.is_file():
        raise FileNotFoundError(f"Distill cache missing required meta.json: {meta_p}")
    meta = json.loads(meta_p.read_text())

    pol_man_p = d / "polarity_manifest.json"
    pol_man: dict[str, Any] | None = None
    if meta.get("polarity_manifest_sha256"):
        pol_man = meta
    elif pol_man_p.is_file():
        pol_man = json.loads(pol_man_p.read_text())
    elif require_polarity:
        raise ValueError(
            f"Distill cache {d} missing recorded `polarity_manifest_sha256` in meta.json or polarity_manifest.json"
        )

    kp = d / "keys.parquet"
    ap = d / "embeddings.npy"
    pp = Path(pos_path) if pos_path is not None else (d / "embeddings_pos.npy")
    np_p = Path(neg_path) if neg_path is not None else (d / "embeddings_neg.npy")

    obs_keys_dig = _sha256_file(kp)
    obs_all6_dig = _sha256_file(ap)
    if meta.get("keys", {}).get("sha256") != obs_keys_dig["sha256"]:
        raise ValueError(f"Distill cache keys.parquet SHA-256 mismatch in {d}")
    if meta.get("embeddings", {}).get("sha256") != obs_all6_dig["sha256"]:
        raise ValueError(f"Distill cache embeddings.npy SHA-256 mismatch in {d}")

    kdf = pl.read_parquet(kp, columns=["key"])
    ordered_keys = [str(k)[:14] for k in kdf["key"].to_list()]
    n_keys = len(ordered_keys)
    e_all = np.load(ap, mmap_mode="r")
    if e_all.ndim != 2 or e_all.shape[0] != n_keys:
        raise ValueError(f"Distill embeddings.npy shape {e_all.shape} != ({n_keys}, D)")
    dim = int(e_all.shape[1])
    obs_ord_sha = compute_ordered_keys_sha256(ordered_keys)

    if pol_man is not None:
        if not pp.is_file() or not np_p.is_file():
            raise FileNotFoundError(f"Distill polarity arrays missing: pos={pp}, neg={np_p}")
        e_pos = np.load(pp, mmap_mode="r")
        e_neg = np.load(np_p, mmap_mode="r")
        if e_pos.shape != e_all.shape or e_neg.shape != e_all.shape:
            raise ValueError(
                f"Distill polarity shape mismatch: all6={e_all.shape}, pos={e_pos.shape}, neg={e_neg.shape}"
            )
        obs_pos_dig = _sha256_file(pp)
        obs_neg_dig = _sha256_file(np_p)

        exp_ord_sha = str(pol_man.get("ordered_keys_sha256") or "")
        if not exp_ord_sha or exp_ord_sha != obs_ord_sha:
            raise ValueError(f"Distill ordered_keys_sha256 mismatch in {d}")
        if str(pol_man.get("keys", {}).get("sha256") or "") != str(obs_keys_dig["sha256"]):
            raise ValueError(f"Distill polarity manifest keys SHA-256 mismatch in {d}")
        if str(pol_man.get("embeddings", {}).get("sha256") or "") != str(obs_all6_dig["sha256"]):
            raise ValueError(f"Distill polarity manifest embeddings_all6 SHA-256 mismatch in {d}")
        if str(pol_man.get("embeddings_pos", {}).get("sha256") or "") != str(obs_pos_dig["sha256"]):
            raise ValueError(f"Distill polarity manifest embeddings_pos SHA-256 mismatch in {d}")
        if str(pol_man.get("embeddings_neg", {}).get("sha256") or "") != str(obs_neg_dig["sha256"]):
            raise ValueError(f"Distill polarity manifest embeddings_neg SHA-256 mismatch in {d}")

        obs_man_sha = compute_distill_polarity_manifest_sha256(
            ordered_keys_sha256=obs_ord_sha,
            n_keys=n_keys,
            dim=dim,
            keys_sha256=str(obs_keys_dig["sha256"]),
            embeddings_all6_sha256=str(obs_all6_dig["sha256"]),
            embeddings_pos_sha256=str(obs_pos_dig["sha256"]),
            embeddings_neg_sha256=str(obs_neg_dig["sha256"]),
        )
        exp_man_sha = str(pol_man.get("polarity_manifest_sha256") or "")
        if not exp_man_sha or obs_man_sha != exp_man_sha:
            raise ValueError(
                f"Distill polarity_manifest_sha256 mismatch in {d}: "
                f"computed {obs_man_sha[:16]}... != recorded {exp_man_sha[:16]}..."
            )
        return {
            "n_keys": n_keys,
            "dim": dim,
            "ordered_keys_sha256": obs_ord_sha,
            "polarity_manifest_sha256": obs_man_sha,
            "pos_path": str(pp),
            "neg_path": str(np_p),
        }

    return {
        "n_keys": n_keys,
        "dim": dim,
        "ordered_keys_sha256": obs_ord_sha,
        "polarity_manifest_sha256": None,
        "pos_path": None,
        "neg_path": None,
    }


def _collect_eval_truth_keys(data_root: Path) -> set[str]:
    keys: set[str] = set()
    prep_dir = check_unsealed(data_root / "data/tmp/isorefine_v2_20261204/eval/prep")
    for fname in ("znp_records.json", "npex_records.json"):
        p = prep_dir / fname
        if p.is_file():
            for rec in json.loads(p.read_text()):
                for col in ("truth_key", "truth_ik14"):
                    k = str(rec.get(col, ""))[:14]
                    if k:
                        keys.add(k)
    return keys


@njit(parallel=True, cache=True)
def _tokenize_distill_chunk(
    d_mz: np.ndarray,      # (M, 6, 64) float32
    d_prob: np.ndarray,    # (M, 6, 64) float16/float32
    d_mono: np.ndarray,    # (M,) float32
    mh_aid: int,
    mmh_aid: int,
    max_peaks: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Deterministic `SpecDenoise ABC` tokenization of `(M, 6)` distilled scans matching `SpecEmbed-v3` training."""
    m_cnt = d_mz.shape[0]
    n_src = d_mz.shape[2]
    b = m_cnt * 6
    p_mz = np.zeros((b, max_peaks), dtype=np.float32)
    p_nl = np.zeros((b, max_peaks), dtype=np.float32)
    p_int = np.zeros((b, max_peaks), dtype=np.float32)
    p_mask = np.zeros((b, max_peaks), dtype=np.bool_)
    out_pmz = np.zeros(b, dtype=np.float32)
    out_neu = np.zeros(b, dtype=np.float32)
    out_add = np.zeros(b, dtype=np.int64)
    out_pol = np.zeros(b, dtype=np.int64)
    out_ce = np.zeros(b, dtype=np.float32)

    for i in prange(b):
        mi = i // 6
        ch = i % 6
        mono = float(d_mono[mi])
        is_pos = ch < 3
        pmz = mono + PROTON_MASS if is_pos else mono - PROTON_MASS
        out_pmz[i] = np.float32(pmz)
        out_neu[i] = np.float32(mono)
        out_add[i] = mh_aid if is_pos else mmh_aid
        out_pol[i] = 1 if is_pos else 2
        out_ce[i] = DISTILL_CH_CE[ch]

        if not np.isfinite(pmz) or pmz <= 0.0:
            continue

        buf_m = np.empty(n_src, dtype=np.float32)
        buf_w = np.empty(n_src, dtype=np.float32)
        cnt = 0
        for j in range(n_src):
            m = float(d_mz[mi, ch, j])
            w = float(d_prob[mi, ch, j])
            if w <= 0.0 or not np.isfinite(m) or m <= 0.0:
                continue
            d_prec = abs(m - pmz)
            if d_prec > RINGING_MIN_DA and d_prec < RINGING_MAX_DA:
                continue
            if m > pmz + ABOVE_PMZ_DA:
                continue
            frac = m - math.floor(m)
            max_pos = DEFECT_POS_SLOPE * m + DEFECT_POS_INTERCEPT
            max_neg = DEFECT_NEG_SLOPE * m + DEFECT_NEG_INTERCEPT
            if not (frac <= max_pos or frac >= (1.0 - max_neg)):
                continue
            buf_m[cnt] = np.float32(m)
            buf_w[cnt] = np.float32(w)
            cnt += 1

        if cnt < 2:
            cnt = 0
            lim_fb = 8 if n_src >= 8 else n_src
            for j in range(lim_fb):
                m = float(d_mz[mi, ch, j])
                w = float(d_prob[mi, ch, j])
                if w > 0.0 and np.isfinite(m) and m > 0.0:
                    buf_m[cnt] = np.float32(m)
                    buf_w[cnt] = np.float32(w)
                    cnt += 1

        if cnt == 0:
            continue

        order = np.argsort(-buf_w[:cnt])
        k = cnt if cnt < max_peaks else max_peaks
        w_sum = 0.0
        for t in range(k):
            w_sum += float(buf_w[order[t]])
        if w_sum <= 0.0:
            w_sum = 1.0
        for t in range(k):
            oj = order[t]
            wt = buf_w[oj] / np.float32(w_sum)
            if wt <= np.float32(0.0):
                continue
            mt = buf_m[oj]
            nl = np.float32(pmz) - mt
            if nl < np.float32(-1.0):
                nl = np.float32(-1.0)
            elif nl > np.float32(2000.0):
                nl = np.float32(2000.0)
            p_mz[i, t] = mt
            p_nl[i, t] = nl
            p_int[i, t] = wt
            p_mask[i, t] = True

    return p_mz, p_nl, p_int, p_mask, out_pmz, out_neu, out_add, out_pol, out_ce


def build_distill_specembed_index(
    ckpt_path: Path,
    distill_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    pol_out_dir: Path | None = None,
    max_peaks: int = 64,
    mol_chunk: int = 2048,
    max_heavy: int = 96,
) -> dict[str, Any]:
    t0 = time.monotonic()
    # 1. Verify opaque H2 embargo mask SHA-256 AND `library_structures_sha256` BEFORE applying mask (ZERO sealed H2 access!)
    h2_mask_path = check_unsealed(DATA_ROOT / "data/splits/h2_embargo_mask_library_open_v2.npy")
    h2_meta_path = check_unsealed(DATA_ROOT / "data/splits/h2_embargo_mask_library_open_v2.json")
    lib_dir = check_unsealed(DATA_ROOT / "data/library_open_v2")
    lib_struct_path = lib_dir / "structures.parquet"
    h2_drop, h2_verify = load_verified_h2_library_embargo_mask(
        h2_mask_path,
        h2_meta_path,
        lib_struct_path,
        expected_mask_sha256=EXPECTED_H2_MASK_SHA256,
    )
    h2_sha = str(h2_verify["mask_sha256"])
    lib_struct_sha = str(h2_verify["library_structures_sha256"])

    lib_df = pl.read_parquet(lib_struct_path, columns=["key", "train_ik14s"])
    if lib_df.height != len(h2_drop):
        raise RuntimeError(
            f"H2 mask row count mismatch: structures.parquet has {lib_df.height} rows != mask len {len(h2_drop)}"
        )
    h2_lib_embargo: set[str] = set()
    h2_dropped_df = lib_df.filter(pl.Series(h2_drop))
    for k, tiks in zip(
        h2_dropped_df["key"].to_list(), h2_dropped_df["train_ik14s"].to_list(), strict=True
    ):
        if k:
            h2_lib_embargo.add(str(k)[:14])
        if tiks:
            for tk in tiks:
                if tk:
                    h2_lib_embargo.add(str(tk)[:14])
    del lib_df, h2_dropped_df

    # 2. Build full V4 + eval-truth + H2-lib embargo set
    v4_embargo = set(load_v4_embargo_keys(DATA_ROOT / "data"))
    v4_strict, _, _, _, _ = _build_strict_v4_blocked(DATA_ROOT)
    eval_keys = _collect_eval_truth_keys(DATA_ROOT)
    v4_all = v4_embargo | set(v4_strict) | eval_keys
    forbid_all = v4_all | h2_lib_embargo

    # 3. Filter DistillStore rows strictly
    ds = DistillStore(check_unsealed(distill_dir), load_meta=True)
    assert int(ds.manifest["v4_blocked_overlap"]) == 0
    forbid_list = sorted(forbid_all)
    kept_df = (
        ds.meta.select(["mol_idx", "ik14", "smiles", "formula", "mono", "n_heavy", "in_coconut", "in_lotus"])
        .with_columns(pl.col("ik14").cast(pl.String).str.slice(0, 14).alias("key"))
        .filter(
            pl.col("key").is_not_null()
            & (pl.col("key").str.len_bytes() == 14)
            & pl.col("smiles").is_not_null()
            & (pl.col("smiles") != "")
            & pl.col("mono").is_finite()
            & (pl.col("mono") > 30.0)
            & (pl.col("n_heavy") >= 2)
            & (pl.col("n_heavy") <= max_heavy)
            & (~pl.col("key").is_in(forbid_list))
        )
        .unique("key", keep="first", maintain_order=True)
        .sort("mol_idx")
    )
    kept_keys_set = set(kept_df["key"].to_list())
    v4_ov = len(kept_keys_set & v4_all)
    h2_ov = len(kept_keys_set & h2_lib_embargo)
    if v4_ov != 0 or h2_ov != 0:
        raise RuntimeError(f"Leakage assertion failed: v4_ov={v4_ov}, h2_ov={h2_ov}")

    n_mols = kept_df.height
    mol_idxs = kept_df["mol_idx"].to_numpy().astype(np.int64)
    mono_arr = kept_df["mono"].to_numpy().astype(np.float32)

    # Adduct IDs matching `library_open_v2/spectra_store` (exact training IDs of SpecEmbed-v3!)
    sp_store = SpectrumStore(lib_dir / "spectra_store")
    adducts = list(sp_store.adducts.names)
    mh_aid = min(adducts.index("[M+H]+"), MAX_ADDUCT_ID)
    mmh_aid = min(adducts.index("[M-H]-"), MAX_ADDUCT_ID)
    del sp_store

    print(
        f"[distill_se3] filtered {n_mols:,}/{ds.n_mols:,} V4+H2-clean NPs "
        f"(v4_ov=0, h2_ov=0, mh_aid={mh_aid}, mmh_aid={mmh_aid}, {time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    # 4. Load frozen SpecEmbed-ANN v3 and encode all 6 channels per molecule in large chunks
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, model_meta = load_specembed_checkpoint(ckpt_path, device)
    d_emb = int(model_meta.get("d_model", 256))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    emb_all6 = np.empty((n_mols, d_emb), dtype=np.float16)
    emb_pos = np.empty((n_mols, d_emb), dtype=np.float16)
    emb_neg = np.empty((n_mols, d_emb), dtype=np.float16)

    t_enc = time.monotonic()
    for c0 in range(0, n_mols, mol_chunk):
        c1 = min(c0 + mol_chunk, n_mols)
        m_sub = c1 - c0
        ids_sub = mol_idxs[c0:c1]
        d_mz = np.asarray(ds.top_mz[ids_sub], dtype=np.float32)
        d_pr = np.asarray(ds.top_prob[ids_sub], dtype=np.float32)
        d_mo = mono_arr[c0:c1]

        p_mz, p_nl, p_int, p_mask, pmz, neu, aid, pol, ce = _tokenize_distill_chunk(
            d_mz, d_pr, d_mo, mh_aid, mmh_aid, max_peaks
        )

        # Forward through SpecEmbed-v3 in scan sub-batches of 6144 (1024 mols x 6 ch)
        n_scans_c = m_sub * 6
        z_c = torch.empty((n_scans_c, d_emb), device=device, dtype=torch.float32)
        g_c = torch.empty((n_scans_c,), device=device, dtype=torch.float32)
        scan_bs = 6144
        with torch.inference_mode():
            for s0 in range(0, n_scans_c, scan_bs):
                s1 = min(s0 + scan_bs, n_scans_c)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    z_b, g_b = model(
                        torch.from_numpy(p_mz[s0:s1]).to(device, non_blocking=True),
                        torch.from_numpy(p_nl[s0:s1]).to(device, non_blocking=True),
                        torch.from_numpy(p_int[s0:s1]).to(device, non_blocking=True),
                        torch.from_numpy(p_mask[s0:s1]).to(device, non_blocking=True),
                        torch.from_numpy(pmz[s0:s1]).to(device, non_blocking=True),
                        torch.from_numpy(neu[s0:s1]).to(device, non_blocking=True),
                        torch.from_numpy(aid[s0:s1]).to(device, non_blocking=True),
                        torch.from_numpy(pol[s0:s1]).to(device, non_blocking=True),
                        ce=torch.from_numpy(ce[s0:s1]).to(device, non_blocking=True),
                    )
                z_c[s0:s1] = torch.nan_to_num(z_b.float(), nan=0.0, posinf=0.0, neginf=0.0)
                g_c[s0:s1] = torch.nan_to_num(g_b.float(), nan=0.0, posinf=0.0, neginf=0.0)

            bag_ids = torch.arange(m_sub, device=device, dtype=torch.long).repeat_interleave(6)
            z_all6_c = pool_bag_embeddings(z_c, g_c, bag_ids, n_bags=m_sub)
            emb_all6[c0:c1] = z_all6_c.to(torch.float16).cpu().numpy()

            if emb_pos is not None and emb_neg is not None:
                z_3 = z_c.view(m_sub, 6, d_emb)
                g_3 = g_c.view(m_sub, 6)
                bag_ids_3 = torch.arange(m_sub, device=device, dtype=torch.long).repeat_interleave(3)
                z_p_c = pool_bag_embeddings(z_3[:, :3, :].reshape(m_sub * 3, d_emb), g_3[:, :3].reshape(-1), bag_ids_3, n_bags=m_sub)
                z_n_c = pool_bag_embeddings(z_3[:, 3:, :].reshape(m_sub * 3, d_emb), g_3[:, 3:].reshape(-1), bag_ids_3, n_bags=m_sub)
                emb_pos[c0:c1] = z_p_c.to(torch.float16).cpu().numpy()
                emb_neg[c0:c1] = z_n_c.to(torch.float16).cpu().numpy()

        if (c0 // mol_chunk) % 25 == 0 or c1 == n_mols:
            el = time.monotonic() - t_enc
            print(
                f"[distill_se3] encoded {c1:,}/{n_mols:,} mols ({c1 * 6 / max(el, 1e-3):,.0f} scans/s, {el:.1f}s)",
                flush=True,
            )

    if not (np.isfinite(emb_all6).all() and np.isfinite(emb_pos).all() and np.isfinite(emb_neg).all()):
        raise RuntimeError(
            f"Non-finite embeddings generated: all6={int((~np.isfinite(emb_all6)).sum())}, "
            f"pos={int((~np.isfinite(emb_pos)).sum())}, neg={int((~np.isfinite(emb_neg)).sum())}"
        )

    peak_vram_gib = (
        round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )

    # 5. Save primary persistent cache + polarity arrays with single verified manifest SHA-256
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / "embeddings.npy"
    emb_pos_path = out_dir / "embeddings_pos.npy"
    emb_neg_path = out_dir / "embeddings_neg.npy"
    keys_path = out_dir / "keys.parquet"
    np.save(emb_path, emb_all6)
    np.save(emb_pos_path, emb_pos)
    np.save(emb_neg_path, emb_neg)
    kept_df.select(["mol_idx", "key", "smiles", "formula", "mono", "n_heavy", "in_coconut", "in_lotus"]).write_parquet(
        keys_path
    )

    pol_manifest = build_distill_polarity_manifest(
        out_dir,
        keys_path=keys_path,
        all6_path=emb_path,
        pos_path=emb_pos_path,
        neg_path=emb_neg_path,
        h2_mask_sha256=h2_sha,
        library_structures_sha256=lib_struct_sha,
    )
    (out_dir / "polarity_manifest.json").write_text(json.dumps(pol_manifest, indent=2) + "\n")

    if pol_out_dir is not None and pol_out_dir.resolve() != out_dir.resolve():
        pol_out_dir.mkdir(parents=True, exist_ok=True)
        np.save(pol_out_dir / "embeddings_pos.npy", emb_pos)
        np.save(pol_out_dir / "embeddings_neg.npy", emb_neg)
        (pol_out_dir / "polarity_manifest.json").write_text(json.dumps(pol_manifest, indent=2) + "\n")

    wall_s = round(time.monotonic() - t0, 2)
    meta_out: dict[str, Any] = {
        "format": "casmi-specembed-ann-distill-cache-v1",
        "model": model_meta,
        "distill_dir": str(distill_dir),
        "n_keys": int(n_mols),
        "n_scans_encoded": int(n_mols * 6),
        "max_peaks": int(max_peaks),
        "dim": int(d_emb),
        "dtype": str(emb_all6.dtype),
        "h2_mask_sha256": h2_sha,
        "library_structures_sha256": lib_struct_sha,
        "ordered_keys_sha256": pol_manifest["ordered_keys_sha256"],
        "polarity_manifest_sha256": pol_manifest["polarity_manifest_sha256"],
        "v4_overlap": int(v4_ov),
        "h2_lib_overlap": int(h2_ov),
        "embeddings": pol_manifest["embeddings"],
        "embeddings_pos": pol_manifest["embeddings_pos"],
        "embeddings_neg": pol_manifest["embeddings_neg"],
        "keys": pol_manifest["keys"],
        "ckpt_digest": _sha256_file(ckpt_path),
        "peak_vram_reserved_gib": peak_vram_gib,
        "wall_s": wall_s,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    print(json.dumps(meta_out, indent=2), flush=True)
    return meta_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=DATA_ROOT / "runs/analogs/specembed_ann_v3/best.pt")
    ap.add_argument("--distill-dir", type=Path, default=DATA_ROOT / "data/cache/distill_coconut_lotus_fwd5_v4clean")
    ap.add_argument(
        "--out",
        type=Path,
        default=DATA_ROOT / "data/cache/specembed_ann_v3_distill_coconut_lotus_v4h2clean",
    )
    ap.add_argument(
        "--pol-out-dir",
        type=Path,
        default=DATA_ROOT / "data/tmp/specworld_gc_v3_20261205/distill_se3_pol",
    )
    ap.add_argument("--max-peaks", type=int, default=64)
    ap.add_argument("--mol-chunk", type=int, default=2048)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    with usage.Scope() as sc:
        meta = build_distill_specembed_index(
            args.ckpt,
            args.distill_dir,
            args.out,
            device,
            pol_out_dir=args.pol_out_dir,
            max_peaks=args.max_peaks,
            mol_chunk=args.mol_chunk,
        )
    meta["usage"] = sc.report()
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[scope] {sc.report()}", flush=True)


if __name__ == "__main__":
    main()
