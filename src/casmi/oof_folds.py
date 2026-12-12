"""Canonical `skeleton_disjoint_v1` 4-fold OOF splitting and eval-panel skeleton exclusion.

Matches `/home/marvin/Documents/repositories/casmi/.worktrees/spec2fp-v4-jointcov/scripts/casmi_one/train_spec2fp_v4.py`
bit-for-bit on both:
  1. `resolve_ik14_to_skel`: single zero-copy Numba chunked scan of `data/e2s/isomers/{ik14,skel}.npy`
     taking `min(nonzero skel)` per normalized 14-char ASCII `ik14` (avoiding mass-window misses).
  2. `oof_fold_for_skel_or_ik14`: `sha256(skel_u64_le_8b if skel != 0 else ik14_ascii_14b)[:8]_le % n_folds`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numba import njit

OOF_SPLIT_MODE = "skeleton_disjoint_v1"
OOF_HASH_SPEC = "sha256(skel_u64_le_8b if skel != 0 else ik14_ascii_14b)[:8]_le % oof_n_folds"


def norm_ik14_bytes(raw: str | bytes | np.bytes_) -> bytes:
    if isinstance(raw, str):
        return raw.strip().upper()[:14].encode("ascii", errors="ignore")
    return bytes(raw).rstrip(b"\x00").strip().upper()[:14]


def oof_fold_for_ik14(ik14: str | bytes | np.bytes_, n_folds: int) -> int:
    nf = int(n_folds)
    if nf <= 1:
        return 0
    raw = norm_ik14_bytes(ik14)
    return int(int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") % nf)


def oof_fold_for_skel_or_ik14(ik14: str | bytes | np.bytes_, skel_id: int, n_folds: int) -> int:
    nf = int(n_folds)
    if nf <= 1:
        return 0
    sk = int(skel_id)
    if sk != 0:
        raw = sk.to_bytes(8, "little")
        return int(int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") % nf)
    return oof_fold_for_ik14(ik14, nf)


def _as_ik14_u8(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr)
    if a.ndim == 2 and a.shape[1] == 14 and a.dtype == np.uint8:
        return a
    return np.ascontiguousarray(a.astype("S14").reshape(-1)).view(np.uint8).reshape(-1, 14)


def oof_folds_for_skel_and_ik14(
    ik14_arr: np.ndarray,
    skel_u64: np.ndarray | None,
    n_folds: int,
) -> np.ndarray:
    """Deterministic `skeleton_disjoint_v1` fold IDs `(N,) int32` matching `train_spec2fp_v4.py`."""
    arr = np.ascontiguousarray(ik14_arr)
    if arr.ndim == 2 and arr.dtype == np.uint8:
        s14 = arr.view("S14").reshape(-1)
    else:
        s14 = arr.astype("S14").reshape(-1)
    n = len(s14)
    nf = int(n_folds)
    out = np.empty((n,), dtype=np.int32)
    if nf <= 1:
        out.fill(0)
        return out
    sk_arr = np.asarray(skel_u64, dtype=np.uint64).reshape(-1) if skel_u64 is not None else None
    if sk_arr is not None and len(sk_arr) != n:
        raise ValueError(f"skel_u64 length ({len(sk_arr)}) != ik14 length ({n})")
    sha256 = hashlib.sha256
    from_bytes = int.from_bytes
    for i in range(n):
        sk = int(sk_arr[i]) if sk_arr is not None else 0
        if sk != 0:
            raw = sk.to_bytes(8, "little")
        else:
            raw = norm_ik14_bytes(s14[i])
        out[i] = from_bytes(sha256(raw).digest()[:8], "little") % nf
    return out


@njit(nogil=True)
def _pack_ik14_u8_row(u8_row: np.ndarray) -> tuple[np.uint64, np.uint64]:
    k0 = np.uint64(0)
    for i in range(8):
        b = u8_row[i]
        if 97 <= b <= 122:
            b = np.uint8(b - 32)
        k0 |= np.uint64(b) << np.uint64(i * 8)
    k1 = np.uint64(0)
    for i in range(6):
        b = u8_row[8 + i]
        if 97 <= b <= 122:
            b = np.uint8(b - 32)
        k1 |= np.uint64(b) << np.uint64(i * 8)
    return k0, k1


@njit(nogil=True)
def _build_ik14_ht(q_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = q_u8.shape[0]
    cap = np.int64(16)
    while cap < n * 2 + 16:
        cap <<= np.int64(1)
    mask_i = cap - np.int64(1)
    mask = np.uint64(mask_i)
    ht_k0 = np.zeros(cap, dtype=np.uint64)
    ht_k1 = np.zeros(cap, dtype=np.uint64)
    ht_idx = np.full(cap, -1, dtype=np.int32)
    for i in range(n):
        k0, k1 = _pack_ik14_u8_row(q_u8[i])
        if k0 == np.uint64(0) and k1 == np.uint64(0):
            continue
        h = (k0 * np.uint64(0x9E3779B97F4A7C15)) ^ (k1 * np.uint64(0xBF58476D1CE4E5B9))
        h ^= h >> np.uint64(30)
        slot = np.int64(h & mask)
        while True:
            cur = ht_idx[slot]
            if cur == -1:
                ht_k0[slot] = k0
                ht_k1[slot] = k1
                ht_idx[slot] = i
                break
            if ht_k0[slot] == k0 and ht_k1[slot] == k1:
                break
            slot = (slot + np.int64(1)) & mask_i
    return ht_k0, ht_k1, ht_idx


@njit(nogil=True)
def _scan_iso_skel_chunk(
    iso_u8: np.ndarray,
    iso_sk: np.ndarray,
    ht_k0: np.ndarray,
    ht_k1: np.ndarray,
    ht_idx: np.ndarray,
    out_skel: np.ndarray,
) -> None:
    n = iso_u8.shape[0]
    mask_i = np.int64(ht_idx.shape[0] - 1)
    mask = np.uint64(mask_i)
    for i in range(n):
        k0, k1 = _pack_ik14_u8_row(iso_u8[i])
        h = (k0 * np.uint64(0x9E3779B97F4A7C15)) ^ (k1 * np.uint64(0xBF58476D1CE4E5B9))
        h ^= h >> np.uint64(30)
        slot = np.int64(h & mask)
        while True:
            cur = ht_idx[slot]
            if cur == -1:
                break
            if ht_k0[slot] == k0 and ht_k1[slot] == k1:
                sk = iso_sk[i]
                if sk != np.uint64(0):
                    prev = out_skel[cur]
                    if prev == np.uint64(0) or sk < prev:
                        out_skel[cur] = sk
                break
            slot = (slot + np.int64(1)) & mask_i


@njit(nogil=True)
def _lookup_ik14_ht(
    q_u8: np.ndarray,
    ht_k0: np.ndarray,
    ht_k1: np.ndarray,
    ht_idx: np.ndarray,
    uniq_skel: np.ndarray,
) -> np.ndarray:
    n = q_u8.shape[0]
    out = np.zeros(n, dtype=np.uint64)
    mask_i = np.int64(ht_idx.shape[0] - 1)
    mask = np.uint64(mask_i)
    for i in range(n):
        k0, k1 = _pack_ik14_u8_row(q_u8[i])
        if k0 == np.uint64(0) and k1 == np.uint64(0):
            continue
        h = (k0 * np.uint64(0x9E3779B97F4A7C15)) ^ (k1 * np.uint64(0xBF58476D1CE4E5B9))
        h ^= h >> np.uint64(30)
        slot = np.int64(h & mask)
        while True:
            cur = ht_idx[slot]
            if cur == -1:
                break
            if ht_k0[slot] == k0 and ht_k1[slot] == k1:
                out[i] = uniq_skel[cur]
                break
            slot = (slot + np.int64(1)) & mask_i
    return out


def resolve_ik14_to_skel(
    ik14_arrays: Sequence[np.ndarray],
    *,
    isomers_dir: Path = Path("data/e2s/isomers"),
    chunk_size: int = 4_000_000,
) -> list[np.ndarray]:
    """Resolve one or more `ik14` arrays to `uint64` skeleton IDs via ONE zero-copy chunked scan of `isomers`."""
    iso_dir = Path(isomers_dir)
    ik_path = iso_dir / "ik14.npy"
    sk_path = iso_dir / "skel.npy"
    if not ik_path.is_file() or not sk_path.is_file():
        raise FileNotFoundError(
            f"Skeleton-disjoint OOF requires precomputed isomers store ({ik_path} and {sk_path})"
        )
    u8_list = [_as_ik14_u8(a) for a in ik14_arrays]
    if not u8_list:
        return []
    non_empty = [a for a in u8_list if len(a) > 0]
    if not non_empty:
        return [np.zeros(0, dtype=np.uint64) for _ in u8_list]

    all_s14 = np.concatenate([a.view("S14").reshape(-1) for a in non_empty], axis=0)
    uniq_s14 = np.unique(all_s14)
    uniq_u8 = np.ascontiguousarray(uniq_s14).view(np.uint8).reshape(-1, 14)
    ht_k0, ht_k1, ht_idx = _build_ik14_ht(uniq_u8)
    uniq_skel = np.zeros(len(uniq_u8), dtype=np.uint64)

    iso_ik = np.load(ik_path, mmap_mode="r")
    iso_sk = np.load(sk_path, mmap_mode="r")
    n_iso = len(iso_ik)
    if len(iso_sk) != n_iso:
        raise RuntimeError(f"isomers ik14/skel length mismatch: {n_iso} vs {len(iso_sk)}")
    step = max(int(chunk_size), 1)
    for lo in range(0, n_iso, step):
        hi = min(lo + step, n_iso)
        blk_u8 = iso_ik[lo:hi].view(np.uint8).reshape(-1, 14)
        blk_sk = iso_sk[lo:hi]
        _scan_iso_skel_chunk(blk_u8, blk_sk, ht_k0, ht_k1, ht_idx, uniq_skel)

    return [
        _lookup_ik14_ht(a, ht_k0, ht_k1, ht_idx, uniq_skel) if len(a) > 0 else np.zeros(0, dtype=np.uint64)
        for a in u8_list
    ]


def parse_excluded_folds(
    raw: str | int | Sequence[int] | None,
    *,
    n_folds: int,
) -> tuple[int, ...]:
    """Parse single int, comma-separated string (`'0,1'`), or sequence of fold IDs into sorted unique ints."""
    nf = int(n_folds)
    if raw is None:
        return ()
    if isinstance(raw, (int, np.integer)):
        v = int(raw)
        if v < 0:
            return ()
        vals = [v]
    elif isinstance(raw, str):
        toks = [t.strip() for t in raw.split(",") if t.strip()]
        vals = [int(t) for t in toks]
        vals = [v for v in vals if v >= 0]
    else:
        vals = []
        for item in raw:
            if isinstance(item, str):
                for t in item.split(","):
                    t = t.strip()
                    if t:
                        v = int(t)
                        if v >= 0:
                            vals.append(v)
            else:
                v = int(item)
                if v >= 0:
                    vals.append(v)
    out = tuple(sorted(set(vals)))
    for f in out:
        if not (0 <= f < nf):
            raise ValueError(f"excluded fold {f} out of range [0, {nf})")
    return out


def normalize_eval_panel_paths(
    raw: Path | str | Sequence[Path | str] | None,
) -> tuple[Path, ...]:
    """Normalize a single Path/str or sequence of Path/str (also splitting commas) into unique Paths."""
    if raw is None:
        return ()
    items = [raw] if isinstance(raw, (Path, str)) else list(raw)
    out: list[Path] = []
    seen: set[str] = set()
    for item in items:
        if item is None:
            continue
        parts = str(item).split(",") if isinstance(item, str) else [str(item)]
        for tok in parts:
            tok = tok.strip()
            if not tok or tok in seen:
                continue
            seen.add(tok)
            out.append(Path(tok))
    return tuple(out)


def load_eval_panel_exclusions(
    panel_meta_path: Path | str | Sequence[Path | str],
    *,
    isomers_dir: Path = Path("data/e2s/isomers"),
) -> tuple[set[bytes], set[int], set[str]]:
    """Return `(eval_ik14_bytes, eval_nonzero_skel_ids, eval_metric_keys)` from one or more panel files.

    Each path may be either:
      - a `panel_meta.json` (`truth_ik14_by_uid`, `truth_key_by_uid`), or
      - a `.parquet` table containing a `truth_ik14`, `ik14`, or `key` column (e.g. `extra_queries.parquet`).
    """
    paths = normalize_eval_panel_paths(panel_meta_path)
    eval_ik_set: set[bytes] = set()
    eval_mk_set: set[str] = set()
    for p in paths:
        if p.suffix.lower() == ".parquet":
            import polars as pl  # noqa: PLC0415

            df = pl.read_parquet(p)
            ik_col = next((c for c in ("truth_ik14", "ik14", "key") if c in df.columns), None)
            if ik_col is None:
                raise ValueError(f"{p} missing truth_ik14/ik14/key column (columns={df.columns})")
            for v in df[ik_col].to_list():
                if v:
                    b = norm_ik14_bytes(v)
                    if b:
                        eval_ik_set.add(b)
            mk_col = next((c for c in ("truth_key", "metric_key") if c in df.columns), None)
            if mk_col is not None:
                for v in df[mk_col].to_list():
                    if v:
                        eval_mk_set.add(str(v).strip())
        else:
            meta = json.loads(p.read_text(encoding="utf-8"))
            for v in meta.get("truth_ik14_by_uid", {}).values():
                if v:
                    b = norm_ik14_bytes(v)
                    if b:
                        eval_ik_set.add(b)
            for v in meta.get("truth_key_by_uid", {}).values():
                if v:
                    eval_mk_set.add(str(v).strip())

    eval_ik_list = sorted(eval_ik_set)
    if not eval_ik_list:
        return set(), set(), eval_mk_set
    ik_arr = np.array(eval_ik_list, dtype="S14")
    sk_arr = resolve_ik14_to_skel([ik_arr], isomers_dir=isomers_dir)[0]
    eval_sk_set = {int(x) for x in sk_arr.tolist() if int(x) != 0}
    return set(eval_ik_list), eval_sk_set, eval_mk_set


def verify_zero_overlap(
    kept_ik14: np.ndarray,
    kept_skel: np.ndarray,
    blocked_ik14: set[bytes],
    blocked_skel: set[int],
    *,
    label: str = "train",
) -> None:
    """Fail-closed check asserting 0 `ik14` overlap AND 0 non-zero `skel_id` overlap."""
    s14 = _as_ik14_u8(kept_ik14).view("S14").reshape(-1)
    sk = np.asarray(kept_skel, dtype=np.uint64).reshape(-1)
    kept_ik_set = {norm_ik14_bytes(x) for x in s14.tolist()} - {b""}
    ov_ik = len(kept_ik_set & blocked_ik14)
    if ov_ik != 0:
        raise RuntimeError(f"[{label}] ik14 overlap with blocked set: {ov_ik}")
    kept_sk_set = {int(x) for x in sk.tolist() if int(x) != 0}
    ov_sk = len(kept_sk_set & blocked_skel)
    if ov_sk != 0:
        raise RuntimeError(f"[{label}] non-zero skeleton overlap with blocked set: {ov_sk}")
