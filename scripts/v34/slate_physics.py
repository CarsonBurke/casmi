"""Authenticated flat FoldA evidence on the development Direct acquisition × drawing grid."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.v33.issue_physical import FORWARD, GLOBAL, OBS

ROOT = Path("data/tmp/v34_slate_20261211/physics")
SCHEMA = "casmi.v34.slate-physics.v1"
TRANSFER = "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff"
ARCHIVE = "8e8652b29982bac24e0511f31ff5a4c8c1a9753d97771979dc1d526901708672"
TRAINING = "8472ea66bd84962fc88bfa16b485270fb37f37b0f62ad30c49810070eb83549f"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def receipt(path, sha):
    raw = (path / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha, f"changed receipt {path}")
    return json.loads(raw)


def _arrays(path, meta, names):
    arrays = {}
    for name in names:
        file = name + ".npy"
        require(digest(path / file) == meta["files"][file], f"changed {file}")
        a = np.load(path / file, mmap_mode="r", allow_pickle=False)
        require(
            list(a.shape) == meta["shapes"][file] and str(a.dtype) == meta["dtypes"][file],
            f"invalid {file}",
        )
        arrays[name] = a
    return arrays


def _physics(path, meta):
    require(
        meta["training"] == TRAINING
        and meta["allow_promotion"] is False
        and tuple(meta["global_channels"]) == GLOBAL
        and tuple(meta["obs_channels"]) == OBS,
        "wrong physical channel contract",
    )
    arrays = _arrays(path, meta, ("obs", "global"))
    require(all(a.dtype == np.float32 for a in arrays.values()), "wrong physical dtype")
    return arrays


def load(sha, projection_sha, root=ROOT):
    """Return read-only obs [selected ions,16] and global [scan × graph keys,4] in projection order."""
    meta = receipt(root, sha)
    require(
        meta["schema"] == SCHEMA
        and meta["projection"] == projection_sha
        and meta["archive"] == ARCHIVE
        and meta["forward"] == FORWARD,
        "unexpected physical projection",
    )
    arrays = _physics(root, meta)
    require(
        arrays["obs"].shape == (meta["observed"], len(OBS))
        and arrays["global"].shape == (meta["instances"], len(GLOBAL)),
        "invalid physical axes",
    )
    return arrays


def archive():
    """Load only the three inference axes and both signed 36736 tensors."""
    path = Path("data/tmp/v34_transfer_20261211")
    old = _arrays(path, receipt(path, TRANSFER), ("scan_ids", "rows", "off"))
    path = Path("data/tmp/v34_physics_transfer_20261211")
    meta = receipt(path, ARCHIVE)
    require(meta["response"] == meta["transfer"] == TRANSFER, "wrong transfer parent")
    old.update(_physics(path, meta))
    return old


def plan(d, old):
    """Validate all keys and reuse pointers, returning new positions and the inverse archived vote map."""
    ids, rows, off, reuse = (d[k] for k in ("scan_ids", "rows", "off", "reuse"))
    n = len(ids)
    require(all(a.dtype == np.int64 for a in (ids, rows, off, reuse)), "expected int64 projection")
    require(
        n > 0 and ids.shape == rows.shape == reuse.shape == (n,) and off.shape == (n + 1,),
        "invalid projection axes",
    )
    require(
        (ids >= 0).all()
        and (rows >= 0).all()
        and ((ids[1:] > ids[:-1]) | ((ids[1:] == ids[:-1]) & (rows[1:] > rows[:-1]))).all(),
        "expected unique sorted scan and drawing keys",
    )
    counts = np.diff(off)
    require(
        off[0] == 0
        and ((counts >= 0) & (counts <= 48)).all()
        and ((ids[1:] != ids[:-1]) | (counts[1:] == counts[:-1])).all(),
        "inconsistent measured peak counts",
    )
    keys = np.column_stack((np.repeat(old["scan_ids"], 2), old["rows"].ravel()))
    unique, back = np.unique(keys, axis=0, return_inverse=True)
    present = np.flatnonzero(reuse >= 0)
    source = reuse[present]
    require(
        (reuse >= -1).all()
        and (source < len(keys)).all()
        and np.array_equal(unique, np.column_stack((ids[present], rows[present])))
        and np.array_equal(keys[source], unique),
        "incomplete archive or wrong reuse pointer",
    )
    positions = present[back].reshape(-1, 2)
    require(
        np.array_equal(counts[positions], np.repeat(np.diff(old["off"])[:, None], 2, axis=1)),
        "archive peak counts changed",
    )
    return np.flatnonzero(reuse == -1), positions


def _ions(off, rows, counts):
    """Flat peak indices for a ragged gather, preserving local centroid ordinals."""
    return np.arange(counts.sum()) + np.repeat(off[rows] - (counts.cumsum() - counts), counts)


def merge(d, old, new, out):
    """Scatter paired archive and flat new grid into a single contiguous projection in bounded blocks."""
    missing, _ = plan(d, old)
    if new.get("graph_first", False):
        missing = missing[np.lexsort((d["scan_ids"][missing], d["rows"][missing]))]
    require(
        np.array_equal(d["scan_ids"][missing], new["scan_ids"])
        and np.array_equal(d["rows"][missing], new["rows"])
        and np.array_equal(np.diff(d["off"])[missing], np.diff(new["off"]))
        and new["off"][0] == 0
        and new["obs"].shape == (new["off"][-1], len(OBS))
        and new["global"].shape == (len(missing), len(GLOBAL))
        and new["obs"].dtype == new["global"].dtype == np.float32,
        "new grid misaligned",
    )
    for stored, data, indices in ((True, old, np.flatnonzero(d["reuse"] >= 0)), (False, new, missing)):
        for start in range(0, len(indices), 2048):
            dst = indices[start : start + 2048]
            lengths = d["off"][dst + 1] - d["off"][dst]
            take = _ions(d["off"], dst, lengths)
            if stored:
                src, col = np.divmod(d["reuse"][dst], 2)
                out["global"][dst] = data["global"][src, col]
                out["obs"][take] = data["obs"][_ions(data["off"], src, lengths), np.repeat(col, lengths)]
            else:
                a, b = data["off"][[start, start + len(dst)]]
                out["global"][dst] = data["global"][start : start + len(dst)]
                out["obs"][take] = data["obs"][a:b]


def verify(d, old, out):
    """Independently replay every old vote, including repetitions and unselected peak scans."""
    _, slots = plan(d, old)
    off, obs, g = d["off"], out["obs"], out["global"]
    require(
        obs.shape == (off[-1], len(OBS)) and g.shape == (len(off) - 1, len(GLOBAL)),
        "truncated physical output",
    )
    require(np.isfinite(g).all() and np.array_equal(g[slots], old["global"]), "global values changed")
    for start in range(0, len(g), 2048):
        stop = min(start + 2048, len(g))
        part = obs[off[start] : off[stop]]
        require(
            np.isfinite(part).all()
            and np.array_equal(part[:, 6], part[:, 4] == 0)
            and np.all(part[part[:, 6] == 1, 5] == 0)
            and np.array_equal(
                part[:, -2:], np.repeat(g[start:stop, 1::-1], np.diff(off[start : stop + 1]), 0)
            ),
            "invalid physical channels",
        )
    owner = np.repeat(np.arange(len(slots)), np.diff(old["off"]))
    ordinal = np.arange(len(owner)) - old["off"][owner]
    for side in (0, 1):
        src = off[slots[owner, side]] + ordinal
        require(np.array_equal(obs[src], old["obs"][:, side]), "archived observed evidence changed")
