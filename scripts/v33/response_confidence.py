"""Fit calibrated likelihood ratios, then issue frozen held and transfer votes.

The fitter reads only the measured training projection. Publication reads
ordered anonymous candidate columns. Direct and correctness are judge-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.v33 import response_confidence_model as calibrator
from scripts.v33 import response_judge as judge
from scripts.v33.response_tree import PAIR_PATH, digest, publish, split

BASE = Path("data/tmp")
OUT = BASE / "v34_confidence_20261211"
DIRECT = BASE / "v34_transfer_20261211"
GRAPH = BASE / "v34_balance_graph_20261211"
GRAPH_SHA = "b2b90ff968fae9e6be004d4ca9928da127cf39d736ef3ea29f1110f228f05955"
DIRECT_SHA = "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff"
PHYSICS = "8472ea66bd84962fc88bfa16b485270fb37f37b0f62ad30c49810070eb83549f"
FINALISTS = "8e8652b29982bac24e0511f31ff5a4c8c1a9753d97771979dc1d526901708672"


def sources():
    return dict(
        projection=judge.PROJECTION,
        pairs=judge.PAIRS,
        physical=PHYSICS,
        graph=GRAPH_SHA,
        code=digest(Path(__file__)),
        calibrator=digest(Path(calibrator.__file__)),
    )


def receipt(root, sha):
    return json.loads(checked(root / "receipt.json", sha).read_bytes())


def array(root, meta, key):
    return np.load(checked(root / key, meta["files"][key]), mmap_mode="r", allow_pickle=False)


def independent(raw, obs, q, off, graph, scans, reverse=False, chunk=512):
    """Only gather requested scans. Caller excludes empty scans before reduction."""
    require(
        len(off) == len(raw) + 1
        and off[0] == 0
        and off[-1] == len(q) == len(obs)
        and len(graph) == len(scans)
        and (np.diff(off) >= 0).all()
        and scans.ndim == 1
        and len(scans)
        and scans.min() >= 0
        and scans.max() < len(raw),
        "invalid response selection",
    )
    pieces = []
    s = slice(None, None, -1 if reverse else 1)
    for j in range(0, len(scans), chunk):
        chosen = scans[j : j + chunk]
        n = off[chosen + 1] - off[chosen]
        require((n > 0).all(), "selected empty scan")
        positions = np.arange(n.sum()) + np.repeat(off[chosen] - (n.cumsum() - n), n)
        pieces.append(
            calibrator.aggregate(
                raw[chosen, s].astype(float),
                obs[positions, s],
                q[positions],
                n,
                graph[j : j + chunk, s].astype(float),
            )
        )
    return calibrator.Evidence(
        *(np.vstack([getattr(t, k) for t in pieces]) for k in ("contrast", "reliability", "graph"))
    )


def inputs(role):
    require(role in ("fit", "held", "transfer"), "unknown response axis")
    transfer = role == "transfer"
    base, identity = (DIRECT, DIRECT_SHA) if transfer else (judge.INPUT, judge.PROJECTION)
    src = receipt(base, identity)
    root = BASE / ("v34_physics_transfer_20261211" if transfer else "v34_physics_20261211")
    phys = receipt(root, FINALISTS if transfer else PHYSICS)
    meta = receipt(GRAPH, GRAPH_SHA)
    require(
        phys["response"] == identity
        and meta["pairs"] == judge.PAIRS
        and meta["transfer"] == DIRECT_SHA
        and meta["physics"] == PHYSICS
        and (not transfer or phys["training"] == PHYSICS),
        "unmatched physical inputs",
    )
    off = array(base, src, "off.npy")
    if transfer:
        axis = {k: src["files"][k] for k in ("rows.npy", "scan_ids.npy", "duel_off.npy", "off.npy")}
        require(len(off) == 9213, "transfer votes changed")
        selected = np.arange(len(off) - 1)
    else:
        keys = ["fold", "formula", "component"] + (list(judge.KEYS) if role == "held" else [])
        p = pl.read_parquet(checked(PAIR_PATH, judge.PAIRS), columns=keys)
        held = split(p)
        require(len(off) == 33701 and len(held) == 16850 and held.sum() == 3204, "component split changed")
        axis = None
        if role == "held":
            axis = judge.roster_sha256(p.filter(held))
            require(axis == judge.ROSTER, "wrong pair order")
        selected = np.flatnonzero(np.repeat(held if role == "held" else ~held, 2))
    nonempty = np.diff(off)[selected] > 0
    scans = selected[nonempty]
    if not transfer:
        require(len(scans) == (27287 if role == "fit" else 6408), "missing measured scans")
    graph = array(GRAPH, meta, "transfer.npy" if transfer else "observations.npy")
    args = (
        array(root, phys, "global.npy"),
        array(root, phys, "obs.npy"),
        array(base, src, "q.npy"),
        off,
        graph[scans if transfer else scans // 2],
        scans,
    )
    return args, nonempty, axis


def fit():
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "fit.json"
    require(not path.exists(), "calibration already fitted")
    bound = sources()
    args, _, _ = inputs("fit")
    evidence = independent(*args)
    orientation = np.where(args[-1] % 2 == 0, 1.0, -1.0)
    model = calibrator.fit(evidence, orientation)
    require(bound == sources(), "changed during fit")
    result = dict(sources=bound, model=model, scans=len(orientation), usage=process())
    print("fit", publish(path, result), result["usage"], model["training"])


def score(model, args, nonempty):
    output = {}
    scores = calibrator.predict(model, independent(*args))
    reverse = calibrator.predict(model, independent(*args, reverse=True))
    for k, values in scores.items():
        require(np.array_equal(values, -reverse[k]) and np.isfinite(values).all(), "changed under reversal")
        tape = np.zeros(len(nonempty), dtype="<f4")
        tape[nonempty] = values
        output[k] = tape
    return output


def issue(frozen):
    spec = json.loads(checked(OUT / "fit.json", frozen).read_bytes())
    require(spec["sources"] == sources(), "training inputs or code changed")
    require(not (OUT / "receipt.json").exists(), "confidence already issued")
    result = dict(fit=frozen, projection=DIRECT_SHA, physical=FINALISTS, arms=calibrator.ARMS)
    for role in ("held", "transfer"):
        args, nonempty, axis = inputs(role)
        scores = score(spec["model"], args, nonempty)
        if role == "held":
            scores = {k: a.reshape(-1, 2) for k, a in scores.items()}
        path = OUT / (role + ".npz")
        with path.open("xb") as f:
            np.savez(f, **scores)
        result[role] = dict(
            axis=axis,
            sha256=digest(path),
            count=len(nonempty),
            empty=int((~nonempty).sum()),
            reversed_exact=True,
        )
    require(spec["sources"] == sources(), "changed during issuance")
    result["usage"] = process()
    print("receipt", publish(OUT / "receipt.json", result), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    command = p.add_subparsers(dest="command", required=True)
    command.add_parser("fit")
    command.add_parser("issue").add_argument("--frozen", required=True)
    args = p.parse_args()
    if args.command == "fit":
        fit()
    else:
        issue(args.frozen)
