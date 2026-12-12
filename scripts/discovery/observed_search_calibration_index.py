"""Cross-fitted recurring atom composition counts, preserving calibration populations."""

from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import observed_calibration_atlas as atlas
from scripts.discovery import observed_search_calibration_profile as profile
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PROFILE = "c68ea09aa0b3618d49eb9fec53fbd3b3cc1d8fa93e36767991189bd12546ed1e"
FOLD_BITS = atlas.FOLDS + 1
SHIFT = 20 + FOLD_BITS


@njit(cache=True)
def _count(packed, result):
    """Count every donor once if any contributing occurrence remains admissible."""
    i = 0
    while i < len(packed):
        j = i + 1
        identity = packed[i] >> FOLD_BITS
        denied = packed[i]
        while j < len(packed) and packed[j] >> FOLD_BITS == identity:
            denied &= packed[j]
            j += 1
        row = packed[i] >> SHIFT
        for b in range(atlas.FOLDS + 1):
            if not (denied & (1 << b)):
                result[row, b] += 1
        i = j


def packed_depth(blocks, mapping, donor, veto, rows):
    require(
        0 < rows < 1 << (63 - SHIFT)
        and donor.min() >= 0
        and donor.max() < (1 << (SHIFT - FOLD_BITS))
        and veto.min() >= 0
        and veto.max() < 1 << FOLD_BITS,
        "invalid compact donor representation",
    )
    signature = (donor.astype(np.int64) << FOLD_BITS) + veto
    packed = np.empty(sum(len(x.key) for _, x in blocks), np.int64)
    pos = base = 0
    for start, x in blocks:
        element = mapping[base + x.key // atlas.RF]
        event = element * atlas.RF + x.key % atlas.RF
        packed[pos : pos + len(x.key)] = (event.astype(np.int64) << SHIFT) + signature[start + x.owner]
        pos += len(x.key)
        base += len(x.formula)
    require(base == len(mapping), "invalid block offsets")
    packed.sort()
    result = np.zeros((rows, atlas.FOLDS + 1), np.int32)
    _count(packed, result)
    return result


def reduced(blocks, identity, family, fold):
    keys, inverse = np.unique(
        np.concatenate([atlas.values(x.formula) for _, x in blocks]), return_inverse=True
    )
    mapping = inverse.ravel().astype(np.int32)
    del inverse
    _, formula = np.unique(identity, return_inverse=True)
    _, group = np.unique(family, return_inverse=True)
    encoded = np.left_shift(np.uint8(1), fold.astype(np.uint8))
    mask = np.zeros(formula.max() + 1, np.uint8)
    np.bitwise_or.at(mask, formula, encoded)
    exclusion = mask[formula]
    family_mask = np.zeros(group.max() + 1, np.uint8)
    np.bitwise_or.at(family_mask, group, encoded)
    require(
        fold.min() >= 1 and fold.max() <= atlas.FOLDS and np.array_equal(family_mask[group], encoded),
        "training family crosses held complement",
    )
    n = len(keys) * atlas.RF
    result = packed_depth(blocks, mapping, formula, exclusion, n)
    np.minimum(result, packed_depth(blocks, mapping, group, exclusion, n), out=result)
    keep = np.flatnonzero(result[:, 0] >= atlas.SUPPORT)
    atoms = keys.view(np.uint8).reshape(-1, 16)[keep // atlas.RF]
    kind = (keep % atlas.RF).astype(np.uint8)
    mass = atoms.astype(np.float64) @ atlas.lattice.MASSES
    order = np.lexsort((mass, kind))
    return dict(formula=atoms[order], kind=kind[order], mass=mass[order], support=result[keep[order]])


def inputs():
    p = profile.ROOT / "profile"
    require(data.digest(p / "receipt.json") == PROFILE, "wrong profile")
    doc = json.loads((p / "receipt.json").read_bytes())
    axes = profile.axes()
    require(
        doc["proof"] == profile.proof()
        and doc["axes"] == list(map(data.sha, axes))
        and data.digest(p / "partial.npz") == doc["sha256"],
        "different projection",
    )
    blocks = {}
    with np.load(p / "partial.npz", allow_pickle=False) as f:
        for b in doc["blocks"]:
            begin = b["begin"]
            require(
                data.sha(axes[0][begin : begin + b["n"]]) == b["owners"],
                "different identities in profile",
            )
            blocks[begin] = atlas.Block(
                *(f[f"b{begin}_{k}"] for k in ("formula", "owner", "key")), b["matched"]
            )
    return axes, blocks


def proof():
    return dict(
        schema="casmi.discovery.recurrent.fit.v1",
        profile=PROFILE,
        binding=profile.proof(),
        issuer=data.digest(__file__),
        allow_promotion=False,
    )


def build(scope):
    before = proof()
    (owners, identity, family, fold), cached = inputs()
    pending = deque()
    q = measured = scans = 0
    start = perf_counter()
    workers = max(1, grant() - 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch, truth in profile.training.blocks():
            end = q + len(batch.owners)
            require(
                np.array_equal(owners[q:end], batch.owners)
                and np.array_equal(atlas.values(truth.astype(np.uint8)), identity[q:end]),
                "changed owner or composition",
            )
            if q not in cached:
                pending.append((q, pool.submit(atlas.collect, batch, truth)))
            if len(pending) >= 2 * workers:
                i, job = pending.popleft()
                cached[i] = job.result()
            measured += len(batch.mz)
            scans += len(batch)
            q = end
        for i, job in pending:
            cached[i] = job.result()
    require(q == 70902 and measured == 69648363 and scans == 424020, "wrong exposure")
    blocks = sorted(cached.items())
    stats = dict(
        owners=q,
        peaks=measured,
        scans=scans,
        unique=sum(len(b.key) for _, b in blocks),
        matched=sum(b.hits for _, b in blocks),
        local_codes=sum(len(b.formula) for _, b in blocks),
        seconds=perf_counter() - start,
    )
    print(stats, usage.process(), flush=True)
    t = perf_counter()
    table = reduced(blocks, identity, family, fold)
    stats["reduced_s"] = perf_counter() - t
    stats["counts"] = [
        np.bincount(table["kind"][table["support"][:, i] >= atlas.SUPPORT], minlength=4).tolist()
        for i in range(atlas.FOLDS + 1)
    ]
    print(stats, usage.process(), flush=True)
    require(before == proof(), "changed issuer")
    with TemporaryDirectory(dir=profile.ROOT) as tmp:
        stage = Path(tmp) / "fit"
        stage.mkdir()
        dest = stage / "atlas.npz"
        np.savez(dest, **table)
        report = dict(
            proof=before,
            stats=stats,
            sha256=data.digest(dest),
            bytes=dest.stat().st_size,
            usage=usage.process(),
            scope=scope.report(),
        )
        profile.report(stage, "atlas", report)


def load(pin):
    p = profile.ROOT / "atlas"
    receipt = p / "receipt.json"
    require(not receipt.is_symlink() and data.digest(receipt) == pin, "bad FIT atlas receipt")
    doc = json.loads(receipt.read_bytes())
    dest = p / "atlas.npz"
    require(
        doc["proof"] == proof() and not dest.is_symlink() and data.digest(dest) == doc["sha256"],
        "different atlas or producer",
    )
    with np.load(dest, allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    with usage.Scope() as job:
        build(job)
