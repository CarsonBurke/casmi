"""Issue three frozen relation models on the anonymous local and Direct grids."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from casmi.v35 import relational
from scripts.v35 import choices, hold, issue, provenance, relation_fit, slates, train

ROOT = Path("data/tmp/v35_relation_20261211")
HELD_SCHEMA = "casmi.v35.relation.held.v1"
HELD_SHAPE = (6408, 29448, 1333790)
CANONICAL = "physical-bytes-v1"


def dependencies():
    modules = (
        relation_fit,
        relational,
        train,
        train.choice_plan,
        train.features,
        choices,
        provenance,
        hold,
        hold.anonymous,
        hold.grid,
        issue,
        slates,
        slates.tape,
        slates.domains,
        slates.grid,
    )
    return {m.__name__: train.sha(m.__file__) for m in modules}


def _order(globals_, group, tiebreak):
    """Sort within groups on all global bytes. Read the ion bytes only for exact collisions."""
    raw = np.ascontiguousarray(globals_).view(np.uint8)
    order = np.lexsort((*raw.T[::-1], *group))
    a, b = order[:-1], order[1:]
    tied = (raw[a] == raw[b]).all(1)
    for column in group:
        tied &= column[a] == column[b]
    for lo, hi in np.flatnonzero(np.diff(np.r_[False, tied, False])).reshape(-1, 2):
        order[lo : hi + 1] = sorted(order[lo : hi + 1], key=tiebreak)
    return order


def _take(data, order, start):
    off = data["ion_off"]
    sizes = np.diff(off)[order]
    offsets = np.r_[0, sizes.cumsum()]
    take = np.repeat(off[order] - offsets[:-1], sizes)
    take += np.arange(len(take))
    return {"start": start, "ion_off": offsets, "global": data["global"][order], "obs": data["obs"][take]}


def canonical(data):
    """Fix within-scan reductions and batch shapes using only the visible physical arrays."""
    require(data.keys() == {"start", "ion_off", "global", "obs"}, "unexpected inference fields")
    start, off, g, obs = (data[k] for k in ("start", "ion_off", "global", "obs"))
    require(
        start.dtype == off.dtype == np.int64
        and start.ndim == off.ndim == 1
        and len(start) > 1
        and len(off) > 1
        and start[0] == off[0] == 0
        and start[-1] == len(off) - 1
        and g.dtype == obs.dtype == np.float32
        and g.shape == (start[-1], 4)
        and obs.shape == (off[-1], 16),
        "invalid physical shape",
    )
    width, sizes = np.diff(start), np.diff(off)
    require(
        ((width > 0) & (width <= 42)).all()
        and ((sizes >= 0) & (sizes <= 48)).all()
        and np.array_equal(sizes, np.repeat(sizes[start[:-1]], width)),
        "invalid choice or measured peak support",
    )
    for array in (g, obs):
        for lo in range(0, len(array), 65536):
            require(np.isfinite(array[lo : lo + 65536]).all(), "nonfinite physical evidence")

    def ions(i):
        return obs[off[i] : off[i + 1]].tobytes()

    group = np.repeat(np.arange(len(width)), width)
    slots = _order(g, (group,), ions)

    def scan(i):
        return tuple((g[k].tobytes(), ions(k)) for k in slots[start[i] : start[i + 1]])

    # Held permutations also scramble scans. Their padded batches must see
    # identical reduction shapes even where two first rivals share globals.
    first = start[:-1]
    scans = _order(g[slots[first]], (sizes[first], width), scan)
    ordered = np.r_[0, width[scans].cumsum()]
    take = np.repeat(first[scans] - ordered[:-1], width[scans]) + np.arange(len(slots))
    order = slots[take]
    return _take(data, order, ordered), order


def predict(models, data, device):
    clean, order = canonical(data)
    digest = hashlib.sha256()
    for name in ("start", "ion_off", "global", "obs"):
        digest.update(clean[name].view("u1").reshape(-1))
    scores = issue.score(models, clean, device)
    require(tuple(scores) == relational.ARMS, "unexpected relation arms")
    restored = {}
    for name, x in scores.items():
        require(
            x.shape == order.shape and x.dtype == np.float64 and np.isfinite(x).all(),
            "invalid relation logits",
        )
        restored[name] = np.empty_like(x)
        restored[name][order] = x
    return restored, digest.hexdigest()


def _proof(first, second):
    scores, digest = first
    other, repeated = second
    require(digest == repeated, "physical grid changed after canonicalization")
    errors = {}
    for name in relational.ARMS:
        # Exact equality implies every tie and adjacent comparison is preserved.
        require(np.array_equal(scores[name], other[name]), f"permutation changed {name} logits")
        errors[name] = 0.0
    return dict(canonical=CANONICAL, canonical_sha256=digest, max_permutation=errors, weak_order=True)


def held(models, device):
    def run(second):
        data = hold.held(second, uniform=True, grid_sha=provenance.HELD)
        require(
            (len(data["start"]) - 1, len(data["global"]), len(data["obs"])) == HELD_SHAPE,
            "wrong local population",
        )
        empty = int(np.count_nonzero(np.diff(data["ion_off"][data["start"]]) == 0))
        scores, digest = predict(models, data, device)
        return ({k: hold.restore(x, second) for k, x in scores.items()}, digest), empty

    first, empty = run(False)
    second, repeated = run(True)
    require(empty == repeated, "different zero-ion census")
    return first[0], dict(
        schema=HELD_SCHEMA,
        role="local_component_zero",
        order="canonical",
        uniform=True,
        grid=provenance.HELD,
        verification=hold.anonymous.VERIFY_SHA,
        permutations=[False, True],
        arms=list(relational.ARMS),
        scans=HELD_SHAPE[0],
        instances=HELD_SHAPE[1],
        peaks=HELD_SHAPE[2],
        scored=HELD_SHAPE[1],
        empty=0,
        zero_ion_scans=empty,
        **_proof(first, second),
    )


def direct(models, device):
    data = slates.transfer()
    first = predict(models, data, device)
    start = data["start"]
    reverse = np.repeat(start[:-1] + start[1:] - 1, np.diff(start)) - np.arange(start[-1])
    other, digest = predict(models, _take(data, reverse, start), device)
    proof = _proof(first, ({k: x[reverse] for k, x in other.items()}, digest))
    off, order, slots = slates.assignment()
    count = np.diff(off)
    result = {}
    for name, x in first[0].items():
        y = np.add.reduceat(x[order], off[:-1]) / count
        require(np.isfinite(y).all(), "incomplete Direct slot")
        result["relation_" + name] = y
    return result, dict(
        schema=slates.SCHEMA,
        projection=slates.PROJECTION,
        physics=slates.PHYSICS,
        model=slates.MODEL,
        forward=slates.tape.FORWARD,
        slots=slots,
        arms=list(result),
        direction="higher",
        aggregation="Arithmetic mean of every acquisition in each Direct slot",
        scans=slates.SCANS,
        instances=slates.INSTANCES,
        peaks=slates.PEAKS,
        scored=slates.SLOTS,
        empty=0,
        permutations=["original", "reverse"],
        **proof,
    )


def run(fit_sha, device="cuda"):
    dests = ("held", "slate")
    require(not any((ROOT / k).exists() for k in dests), "already issued")
    fit_path = ROOT / "fit" / "receipt.json"
    fit = json.loads(checked(fit_path, fit_sha).read_bytes())
    require(
        all(fit[k] == v for k, v in relation_fit.contract().items())
        and fit["weights"] == train.sha(fit_path.with_name("weights.pt")),
        "invalid relation fit",
    )
    sources, code = dependencies(), train.sha(__file__)
    models = relation_fit.load(fit_sha, device)
    require(
        tuple(models) == relational.ARMS
        and all(
            not m.training and all(p.dtype == torch.double for p in m.parameters()) for m in models.values()
        ),
        "expected frozen double relation models",
    )
    receipts = {}
    with TemporaryDirectory(dir=ROOT) as tmp:
        for key, producer in zip(dests, (held, direct), strict=True):
            scores, meta = producer(models, device)
            stage = Path(tmp) / key
            stage.mkdir()
            tape = stage / "scores.npz"
            np.savez(tape, **scores)
            meta.update(
                fit=fit_sha,
                fit_role="fit",
                grid_sha=provenance.FIT,
                fit_path=str(fit_path),
                weights=fit["weights"],
                dependencies=sources,
                allow_promotion=False,
            )
            if key == "held":
                meta.update(issuer=code, scores=train.sha(tape))
            else:
                meta.update(code=code, predictions=train.sha(tape))
            path = stage / "receipt.json"
            path.write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")
            receipts[key] = train.sha(path)
        require(
            dependencies() == sources and train.sha(__file__) == code and train.sha(fit_path) == fit_sha,
            "issue dependencies changed",
        )
        for key in dests:
            (Path(tmp) / key).rename(ROOT / key)
    return receipts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-sha", required=True)
    with Scope() as scope:
        receipts = run(parser.parse_args().fit_sha)
        print(json.dumps(dict(receipts=receipts, usage=process(), peak=torch.cuda.max_memory_allocated())))
    print(scope.report())
