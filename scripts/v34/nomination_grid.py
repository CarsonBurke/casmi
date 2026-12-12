"""Assemble measured multiway training cells from the paired archive and new cross-pair scores."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl

from scripts.v34 import nomination
from scripts.v34 import slate_physics as tape
from scripts.v34.slate_physics import FORWARD, GLOBAL, OBS, TRAINING, digest, receipt, require

ROOT = nomination.OUT / "physics"
PAIRED = Path("data/tmp/v34_physics_20261211")
SCHEMA = "casmi.v34.nomination-grid.fit.v1"


def plan(p, ids, rows, original, off):
    """Define the complete CSR mapping for one role. original indexes the archived scan rows."""
    n = len(ids)
    require(
        n == 2 * len(p)
        and all(a.shape == (n,) and a.dtype == np.int64 and (a >= 0).all() for a in (ids, rows, original))
        and all(len(np.unique(a)) == n for a in (ids, rows, original)),
        "bad roster axes",
    )
    require(
        off.ndim == 1
        and off[0] == 0
        and (original < len(off) - 1).all()
        and not np.any(original[::2] % 2)
        and np.array_equal(original[1::2], original[::2] + 1),
        "inconsistent paired scan positions",
    )
    counts = off[original + 1] - off[original]
    require(((counts >= 0) & (counts <= 48)).all(), "invalid measured peak count")
    start, candidate = nomination.nomination_grid(p)
    owner = np.repeat(np.arange(n), np.diff(start))
    _, cell, sizes = np.unique(np.repeat(p["cell"].to_numpy(), 2), return_inverse=True, return_counts=True)
    require(
        np.array_equal(sizes[cell], np.diff(start))
        and ((candidate >= 0) & (candidate < n)).all()
        and np.array_equal(cell[owner], cell[candidate])
        and ((np.diff(owner) != 0) | (np.diff(candidate) > 0)).all(),
        "changed assignment or candidate ordering",
    )
    return dict(
        start=start,
        candidate=candidate,
        owner=owner,
        original=original,
        scans=ids,
        rows=rows,
        off=off,
        ion_off=np.r_[0, counts[owner].cumsum()],
    )


def additional(d, graph_first=True):
    """Absolute output positions and contiguous input to the flat physical scorer."""
    owner, candidate = d["owner"], d["candidate"]
    pos = np.flatnonzero(owner // 2 != candidate // 2)
    ids, rows = d["scans"][owner[pos]], d["rows"][candidate[pos]]
    order = np.lexsort((ids, rows) if graph_first else (rows, ids))
    pos = pos[order]
    off = np.r_[0, np.diff(d["ion_off"])[pos].cumsum()]
    return pos, dict(scan_ids=ids[order], rows=rows[order], off=off)


def verify_increment(d, extra):
    """Confirm one fresh value per missing key and the full physical channel contract."""
    pos = extra["position"]
    require(
        pos.dtype == np.int64
        and np.array_equal(np.sort(pos), np.flatnonzero(d["owner"] // 2 != d["candidate"] // 2)),
        "incomplete or repeated new positions",
    )
    off = np.r_[0, np.diff(d["ion_off"])[pos].cumsum()]
    g, obs = extra["global"], extra["obs"]
    require(
        g.shape == (len(pos), len(GLOBAL))
        and obs.shape == (off[-1], len(OBS))
        and obs.dtype == g.dtype == np.float32
        and np.isfinite(g).all(),
        "invalid incremental axes or global scores",
    )
    for a in range(0, len(pos), 2048):
        b = min(len(pos), a + 2048)
        part = obs[off[a] : off[b]]
        require(
            np.isfinite(part).all()
            and np.array_equal(part[:, 6], part[:, 4] == 0)
            and (part[part[:, 6] == 1, 5] == 0).all()
            and np.array_equal(part[:, -2:], np.repeat(g[a:b, 1::-1], np.diff(off[a : b + 1]), axis=0)),
            "invalid measured evidence or broadcast",
        )
    return off


def assemble(d, archive, extra):
    """Return an ordinary slate in candidate order without any reuse or role features."""
    off = verify_increment(d, extra)
    offsets = d["ion_off"]
    pos = extra["position"]
    obs = np.empty((offsets[-1], len(OBS)), np.float32)
    scores = np.empty((len(d["candidate"]), len(GLOBAL)), np.float32)
    scores[pos] = extra["global"]
    for a in range(0, len(pos), 2048):
        b = min(len(pos), a + 2048)
        target = tape._ions(offsets, pos[a:b], np.diff(off[a : b + 1]))
        obs[target] = extra["obs"][off[a] : off[b]]

    original = d["original"]
    stored = np.flatnonzero(d["owner"] // 2 == d["candidate"] // 2)
    require(
        np.array_equal(d["owner"][stored], np.repeat(np.arange(len(original)), 2))
        and np.array_equal(d["candidate"][stored] % 2, np.tile((0, 1), len(original)))
        and archive["global"].shape == (len(d["off"]) - 1, 2, len(GLOBAL))
        and archive["obs"].shape == (d["off"][-1], 2, len(OBS))
        and archive["global"].dtype == archive["obs"].dtype == np.float32,
        "inconsistent paired projection",
    )
    scores[stored] = archive["global"][original].reshape(-1, len(GLOBAL))
    for a in range(0, len(original), 2048):
        b = min(len(original), a + 2048)
        ids = original[a:b]
        counts = d["off"][ids + 1] - d["off"][ids]
        selected = archive["obs"][tape._ions(d["off"], ids, counts)]
        for side in (0, 1):
            target = tape._ions(offsets, stored[2 * a + side : 2 * b : 2], counts)
            obs[target] = selected[:, side]
    return {
        "start": d["start"],
        "candidate": d["candidate"],
        "ion_off": offsets,
        "obs": obs,
        "global": scores,
    }


def training():
    """Bind the fit-only scan and graph rows to the signed original pair acquisition order."""
    parent = receipt(PAIRED, TRAINING)
    paired, ids, rows = nomination.roster()
    require(
        parent["pairs"] == nomination.judge.PAIRS
        and parent["response"] == nomination.judge.PROJECTION
        and parent["inputs"]["checkpoint"] == FORWARD
        and tuple(parent["obs_channels"]) == OBS
        and tuple(parent["global_channels"]) == GLOBAL
        and parent["candidate_order"] == ["x", "y"],
        "wrong paired parent",
    )
    raw = pl.read_parquet(nomination.PAIR_PATH, columns=["fold", "s", "t", "row_x", "row_y"])
    original = np.flatnonzero(np.repeat(raw["fold"].to_numpy() != 0, 2))
    for key, fields, axis in (("ids", ("s", "t"), ids), ("rows", ("row_x", "row_y"), rows)):
        full = raw.select(*fields).to_numpy().ravel().astype(np.int64)
        require(
            hashlib.sha256(full).hexdigest() == parent["inputs"][key]
            and np.array_equal(full[original], axis),
            "original pair order changed",
        )
    path = nomination.judge.INPUT / "off.npy"
    require(digest(path) == parent["inputs"]["offset_file"], "paired peak offsets changed")
    d = plan(paired, ids, rows, original, np.load(path, mmap_mode="r", allow_pickle=False))
    require(
        len(ids) == 27292
        and len(np.unique(paired["cell"])) == 9018
        and len(d["candidate"]) == 139808
        and (d["owner"] // 2 != d["candidate"] // 2).sum() == 85224,
        "training census drift",
    )
    return paired, d


def load(sha, root=ROOT):
    """Load authenticated flat training evidence in nomination_grid(p) order."""
    meta = receipt(root, sha)
    require(
        meta["schema"] == SCHEMA
        and meta["training"] == TRAINING
        and meta["forward"] == FORWARD
        and meta["role"] == "fit"
        and meta["allow_promotion"] is False
        and tuple(meta["obs_channels"]) == OBS
        and tuple(meta["global_channels"]) == GLOBAL,
        "incorrect evidence contract",
    )
    _, d = training()
    archive = tape._arrays(PAIRED, receipt(PAIRED, TRAINING), ("obs", "global"))
    extra = tape._arrays(root, meta, ("position", "obs", "global"))
    expected, _ = additional(d, meta["graph_first"])
    require(np.array_equal(expected, extra["position"]), "training order changed")
    return assemble(d, archive, extra)
