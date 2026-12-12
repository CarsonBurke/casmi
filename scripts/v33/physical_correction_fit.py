"""Fit conditional calibration on local folds 1–4 and freeze before any held read."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction as pc

ROOT = Path("data/tmp/v33_physical_correction_20261211")
MODEL = ROOT / "frozen.json"
PHYSICS = Path("data/tmp/v34_physics_20261211")
PROJECTION = Path("data/tmp/v34_response_20261211")
PAIRS = Path("data/tmp/v33_ion_pairs_20261211/pairs.parquet")
RECEIPT = "8472ea66bd84962fc88bfa16b485270fb37f37b0f62ad30c49810070eb83549f"
PROJECT = "cd481f515c62838fc2a66f3a9595e22c702eff4921e944a355501e788f38ddf2"
PAIR_SHA = "d19115161bcf6e4a6e9412f05d05921033d2988aa66939632a6b66995ef95adb"
FORWARD = "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bindings():
    return dict(
        physics=RECEIPT,
        projection=PROJECT,
        pairs=PAIR_SHA,
        forward=FORWARD,
        fit=digest(Path(__file__)),
        scorer=digest(Path(pc.__file__)),
    )


def read():
    response = json.loads(checked(PROJECTION / "receipt.json", PROJECT).read_bytes())
    receipt = json.loads(checked(PHYSICS / "receipt.json", RECEIPT).read_bytes())
    require(
        receipt["schema"] == "casmi.v34.physics.v1"
        and receipt["response"] == PROJECT
        and receipt["pairs"] == response["pairs"] == PAIR_SHA
        and receipt["inputs"]["checkpoint"] == FORWARD
        and tuple(receipt["obs_channels"]) == pc.OBS
        and tuple(receipt["global_channels"]) == pc.GLOBAL
        and receipt["candidate_order"] == ["x", "y"]
        and receipt["inputs"]["offset_file"] == response["files"]["off.npy"],
        "wrong physical study",
    )
    pairs = pl.read_parquet(checked(PAIRS, PAIR_SHA))
    for key in ("component", "formula"):
        require(
            pairs.group_by(key).agg(pl.col("fold").n_unique())["fold"].max() == 1, "component crosses folds"
        )
    require(np.bincount(pairs["fold"].to_numpy()).tolist() == [3204, 3591, 3266, 3274, 3515], "changed folds")

    def load(root, receipt, name):
        return np.load(checked(root / name, receipt["files"][name]), mmap_mode="r", allow_pickle=False)

    off = load(PROJECTION, response, "off.npy")
    g = load(PHYSICS, receipt, "global.npy")
    obs = load(PHYSICS, receipt, "obs.npy")
    require(
        off.dtype == np.int64
        and off.shape == (33_701,)
        and off[0] == 0
        and off[-1] == 1_475_125
        and (np.diff(off) >= 0).all()
        and (np.diff(off) == 0).sum() == 5
        and g.shape == (33_700, 2, 4)
        and obs.shape == (1_475_125, 2, 16)
        and obs.dtype == g.dtype == np.float32,
        "bad physical tape",
    )
    return pairs, obs, g, off


def extract(obs, g, off, scans, block=2048):
    """Select only the requested observations before reducing peak features."""
    require(
        len(scans) > 0 and scans.min() >= 0 and scans.max() < len(g) and block > 0,
        "empty or invalid selection",
    )
    chunks = []
    counts = {}
    swaps = 0
    for start in range(0, len(scans), block):
        ids = scans[start : start + block]
        lengths = off[ids + 1] - off[ids]
        bounds = np.r_[0, np.cumsum(lengths)]
        slots = np.repeat(off[ids] - bounds[:-1], lengths) + np.arange(bounds[-1])
        a, b = obs[slots], g[ids]
        names, x, tally = pc.features(a, b, bounds)
        # A small invariant check on every block including its first/last rows.
        take = min(4, len(ids))
        n, y, _ = pc.features(a[: bounds[take], ::-1], b[:take, ::-1], bounds[: take + 1])
        require(n == names and np.array_equal(y, -x[:take]), "graph permutation or cross-scan mixing")
        swaps += take
        chunks.append(x)
        for k, v in tally.items():
            counts.setdefault(k, []).append(v)
    return names, np.concatenate(chunks), {k: np.concatenate(v) for k, v in counts.items()}, swaps


def incidence(counts, mask):
    """Apply the known orientation only after scoring. Average per-direction votes on exposed scans."""
    idx = np.repeat(mask, 2)
    selected = counts["selected"][idx]
    report = {
        "selected": int(selected[:, 0].sum()),
        "used": int(selected[:, 1].sum()),
        "directions": len(selected),
    }
    for name, c in counts.items():
        if name == "selected":
            continue
        v = c[idx].copy()
        v[1::2] = v[1::2, ::-1].copy()
        n = v.sum(1)
        if name == "shared":
            report[name] = int(v[:, 0].sum())
            continue
        ok = n > 0
        report[name] = {
            "exposed": int(ok.sum()),
            "true": int(v[:, 0].sum()),
            "rival": int(v[:, 1].sum()),
            "true_share": float((v[ok, 0] / n[ok]).mean()) if ok.any() else None,
        }
    return report


def split(pairs, held):
    keep = (pairs["fold"].to_numpy() == 0) == held
    return pairs.filter(keep), np.flatnonzero(np.repeat(keep, 2))


def fit():
    require(not MODEL.exists(), "model already frozen")
    pairs, obs, g, off = read()
    p, idx = split(pairs, False)
    require(not (p["fold"] == 0).any() and len(p) == 13646, "held pair in fit")
    names, x, counts, swaps = extract(obs, g, off, idx)
    near = p["similarity"].to_numpy() >= 0.5
    weights = np.repeat(np.where(near, 4.0, 1.0), 2)
    y = np.where(idx % 2 == 0, 1.0, -1.0)
    model = pc.train(names, x, y, weights)
    model["bindings"] = bindings()
    model["fit_pairs"] = len(p)
    model["swaps"] = swaps
    model["incidence"] = {
        k: incidence(counts, mask) for k, mask in (("all", np.ones(len(p), bool)), ("near", near))
    }
    ROOT.mkdir(exist_ok=True)
    payload = json.dumps(model, allow_nan=False, separators=(",", ":"))
    with MODEL.open("x") as f:
        f.write(payload + "\n")
    return dict(
        sha=digest(MODEL),
        swaps=swaps,
        columns=len(names),
        pairs=len(p),
        iterations={k: v["iterations"] for k, v in model["arms"].items()},
    )


if __name__ == "__main__":
    with Scope() as scope:
        out = fit()
    print(json.dumps(dict(out, usage=process(), scope=scope.report())))
