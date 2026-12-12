"""V35 training inputs on the signed complete-cell roster. No development role or score reader."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import polars as pl

from scripts.v34 import nomination
from scripts.v34 import nomination_grid as grid
from scripts.v34.nomination_grid import digest, require

FIT = "6e4de7cba2cfd365bbbc0dfbda08fd6e07ce2ef02b926698a80c49b74dc4b28c"
PROOF = "5250386013e6bebd2d58f7108d9900ab8b8699273fc40b594e528990fe757ed5"
AXIS = "7d2ce8b76c365b0388fd57aaf8aed78074d73d2970af279dd38c6735df76c670"


def _sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.int64))
    return h.hexdigest()


def _contract():
    meta = grid.receipt(grid.ROOT, FIT)
    parent = grid.receipt(grid.PAIRED, grid.TRAINING)
    proof_file = nomination.OUT / "physics-proof.json"
    require(digest(proof_file) == meta["proof"] == PROOF, "wrong FoldA proof")
    proof = json.loads(proof_file.read_bytes())
    owners = proof["owners"]
    require(
        proof["contract"] == {k: meta[k] for k in proof["contract"]}
        and owners["n"] == 27292
        and owners["source_fold"] == 1
        and owners["excluded"] == [0, 1]
        and owners["training_overlap"] == 0
        and owners["manifest"] == parent["inputs"]["manifest"] == nomination.judge.MANIFEST,
        "physical projection has different ownership",
    )
    require(
        meta["schema"] == grid.SCHEMA
        and meta["role"] == "fit"
        and meta["allow_promotion"] is False
        and meta["training"] == grid.TRAINING
        and meta["forward"] == parent["inputs"]["checkpoint"] == grid.FORWARD
        and meta["config"] == parent["inputs"]["config"]
        and meta["pairs"] == parent["pairs"] == nomination.judge.PAIRS
        and parent["response"] == nomination.judge.PROJECTION
        and parent["candidate_order"] == ["x", "y"]
        and tuple(meta["obs_channels"]) == tuple(parent["obs_channels"]) == grid.OBS
        and tuple(meta["global_channels"]) == tuple(parent["global_channels"]) == grid.GLOBAL,
        "not the original fit-only FoldA contract",
    )
    return meta, parent, owners["owners"]


def _axes(meta, parent, owner_digest):
    """Filter before materializing. Only selected acquisition IDs address the spectrum store."""
    require(digest(nomination.PAIR_PATH) == meta["pairs"], "different role census")
    p = (
        pl.scan_parquet(nomination.PAIR_PATH, row_index_name="archive")
        .filter(pl.col("fold").is_between(1, 4))
        .select(
            "archive",
            "fold",
            "component",
            "s",
            "t",
            "row_x",
            "row_y",
            "owner_x",
            "owner_y",
            "formula",
            "lib",
            "domain",
        )
        .collect()
    )
    require(
        len(p) == 13646
        and not any(p.null_count().row(0))
        and np.array_equal(np.bincount(p["fold"]), [0, 3591, 3266, 3274, 3515]),
        "wrong training partition",
    )
    owners = p.select("owner_x", "owner_y").to_numpy().ravel()
    require(
        hashlib.sha256(np.ascontiguousarray(owners)).hexdigest() == owner_digest
        and len(np.unique(owners)) == 27292,
        "fit owners changed",
    )
    ids = p.select("s", "t").to_numpy().ravel().astype(np.int64)
    rows = p.select("row_x", "row_y").to_numpy().ravel().astype(np.int64)
    original = (2 * p["archive"].to_numpy().astype(np.int64)[:, None] + np.arange(2)).ravel()
    cell = [p[k].to_numpy() for k in ("formula", "lib", "domain")]
    order = np.argsort(ids)
    for key in ("charge", "domain_id", "adduct_id", "ce", "lib_id"):
        values = np.load(nomination.SPECTRA / f"{key}.npy", mmap_mode="r", allow_pickle=False)[ids]
        require(hashlib.sha256(values[order]).hexdigest() == meta["spectra"][key], "scan drift")
        a = values.reshape(len(ids), -1)
        if key == "ce":
            a[~np.isfinite(a) | (a <= 0)] = 0
        require(np.array_equal(a[::2], a[1::2]), "changed paired acquisition conditions")
        cell.extend(a[::2].T)
    code = pl.DataFrame({str(i): a for i, a in enumerate(cell)}).select(pl.struct(pl.all()).rank("dense"))
    p = p.with_columns(cell=code.to_series())
    require(
        p["cell"].n_unique() == 9018
        and p.group_by("cell").agg(pl.col("component").n_unique())["component"].max() == 1,
        "component boundary changed",
    )
    path = nomination.judge.INPUT / "off.npy"
    require(digest(path) == parent["inputs"]["offset_file"], "peak index changed")
    d = grid.plan(p, ids, rows, original, np.load(path, mmap_mode="r", allow_pickle=False))
    require(
        {k: _sha(v) for k, v in d.items()} == meta["arrays"]
        and _sha(original, ids, rows, d["start"], d["candidate"]) == AXIS,
        "fit projection disagrees with issuer or independent census",
    )
    return d


def _shuffle(d):
    """Independent draws unrelated to scores, owners, cell similarity or the label."""
    start, candidate = d["start"], d["candidate"]
    width = np.diff(start)
    require(
        len(width) and width.min() >= 2 and start[0] == 0 and start[-1] == len(candidate),
        "missing training choices",
    )
    rng = np.random.Generator(np.random.PCG64(3511))
    queries = rng.permutation(len(width))
    shuffled = np.r_[0, width[queries].cumsum()]
    order = np.lexsort((rng.random(len(candidate)), d["owner"]))
    slots = order[grid.tape._ions(start, queries, width[queries])]
    correct = np.flatnonzero(d["owner"][slots] == candidate[slots])
    require(
        np.array_equal(d["owner"][slots[correct]], queries),
        "missing or duplicate correct drawing",
    )
    target = correct - shuffled[:-1]
    offsets = np.r_[0, np.diff(d["ion_off"])[slots].cumsum()]
    return slots, dict(start=shuffled, ion_off=offsets, target=target)


def _pack(d, archive, extra):
    """Scatter directly into the shuffled output. Keep one resident observation matrix."""
    slots, out = _shuffle(d)
    off = out["ion_off"]
    dest = np.empty_like(slots)
    dest[slots] = np.arange(len(slots))
    obs = np.empty((off[-1], 16), dtype=np.float32)
    g = np.empty((len(slots), 4), dtype=np.float32)
    archive_mask = d["candidate"] // 2 == d["owner"] // 2
    stored = np.flatnonzero(archive_mask)
    require(
        stored.size == 2 * len(d["original"])
        and np.array_equal(d["candidate"][stored] % 2, np.tile([0, 1], len(d["original"])))
        and np.array_equal(np.sort(extra["position"]), np.flatnonzero(~archive_mask)),
        "wrong source membership",
    )
    extra_off = np.r_[0, np.diff(d["ion_off"])[extra["position"]].cumsum()]
    require(
        extra["obs"].shape == (extra_off[-1], 16)
        and extra["global"].shape == (len(extra["position"]), 4)
        and archive["obs"].shape == (d["off"][-1], 2, 16)
        and archive["global"].shape == (len(d["off"]) - 1, 2, 4)
        and all(v.dtype == np.float32 for a in (archive, extra) for k, v in a.items() if k != "position"),
        "incorrect physical arrays",
    )
    g[dest[stored]] = archive["global"][d["original"]].reshape(-1, 4)
    g[dest[extra["position"]]] = extra["global"]
    # Each contiguous source block visits the destination once, in original ion order.
    for lo in range(0, len(d["original"]), 2048):
        src = d["original"][lo : lo + 2048]
        lengths = d["off"][src + 1] - d["off"][src]
        pair = archive["obs"][grid.tape._ions(d["off"], src, lengths)]
        for side in (0, 1):
            dst = dest[stored[2 * lo + side : 2 * (lo + len(src)) : 2]]
            obs[grid.tape._ions(off, dst, lengths)] = pair[:, side]
    for lo in range(0, len(extra["position"]), 2048):
        dst = dest[extra["position"][lo : lo + 2048]]
        hi = lo + len(dst)
        loc = grid.tape._ions(off, dst, np.diff(extra_off[lo : hi + 1]))
        obs[loc] = extra["obs"][extra_off[lo] : extra_off[hi]]
    out["obs"], out["global"] = obs, g
    return out


def _validate(out, empty_queries):
    start, off, target, obs, g = (out[k] for k in ("start", "ion_off", "target", "obs", "global"))
    size, lengths = np.diff(start), np.diff(off)
    require(
        start.dtype == off.dtype == target.dtype == np.int64
        and start.ndim == off.ndim == 1
        and len(start) > 1
        and len(off) == start[-1] + 1
        and start[0] == off[0] == 0
        and target.shape == size.shape
        and size.min() >= 2
        and ((target >= 0) & (target < size)).all()
        and obs.shape == (off[-1], 16)
        and g.shape == (start[-1], 4)
        and obs.dtype == g.dtype == np.float32
        and np.isfinite(g).all()
        and g.any(axis=1).all(),
        "misaligned targets or invalid global scores",
    )
    counts = lengths[start[:-1]]
    require(
        (counts == 0).sum() == empty_queries
        and ((counts >= 0) & (counts <= 48)).all()
        and np.array_equal(np.repeat(counts, size), lengths),
        "inconsistent or empty candidate observations",
    )
    for lo in range(0, len(g), 2048):
        hi = min(lo + 2048, len(g))
        x = obs[off[lo] : off[hi]]
        require(
            np.isfinite(x).all()
            and np.array_equal(x[:, 6], x[:, 4] == 0)
            and (x[x[:, 6] == 1, 5] == 0).all()
            and np.array_equal(x[:, -2:], np.repeat(g[lo:hi, 1::-1], lengths[lo:hi], axis=0)),
            "invalid physical observations or likelihood alignment",
        )


def _pack_uniform(d, source):
    require(
        all(np.array_equal(source[k], d[k]) for k in ("start", "candidate", "ion_off"))
        and source["obs"].dtype == source["global"].dtype == np.float32
        and source["obs"].shape == (d["ion_off"][-1], 16)
        and source["global"].shape == (len(d["candidate"]), 4),
        "uniform acquisition order or channels changed",
    )
    slots, out = _shuffle(d)
    obs = np.empty_like(source["obs"], subok=False)
    for lo in range(0, len(slots), 2048):
        batch = slots[lo : lo + 2048]
        stop = lo + len(batch)
        offsets = out["ion_off"][lo : stop + 1]
        index = grid.tape._ions(d["ion_off"], batch, np.diff(offsets))
        obs[offsets[0] : offsets[-1]] = source["obs"][index]
    out["obs"] = obs
    out["global"] = source["global"][slots]
    return out


def fit(*, uniform=False, grid_sha=None):
    """All training cells, raw physics and a relative truth index. No acquisition or proposal IDs."""
    if uniform:
        from scripts.v35 import provenance

        expected_sha = provenance.FIT
    else:
        expected_sha = FIT
    require(bool(expected_sha) and grid_sha in (None, expected_sha), "incorrect training grid digest")
    meta, parent, owners = _contract()
    d = _axes(meta, parent, owners)
    if uniform:
        out = _pack_uniform(d, provenance.load("fit", expected_sha))
    else:
        old = grid.tape._arrays(grid.PAIRED, parent, ("global", "obs"))
        extra = grid.tape._arrays(grid.ROOT, meta, ("global", "obs", "position"))
        expected, _ = grid.additional(d, graph_first=meta["graph_first"])
        require(np.array_equal(expected, extra["position"]), "mismatched source order")
        out = _pack(d, old, extra)
        del old, extra
    _validate(out, empty_queries=5)
    require(
        out["start"].shape == (27293,)
        and out["global"].shape == (139808, 4)
        and out["obs"].shape == (6403104, 16)
        and np.diff(out["start"]).max() == 42,
        "invalid fit census",
    )
    return out
