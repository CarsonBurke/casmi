"""Exact drawing prefix read for the intermediate parent-opportunity policies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import analog_memory_retention as retained
from scripts.discovery import novel_parent_emit as emit
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

OUTPUT = "14d57540bc2e75ee65058fc5bb463949ee78478153ee7af633dee5ec200383d0"
ROOT = retained.ROOT / "exports"
FACTORS = ("distinct", "repeated", "sibling")


def binding():
    return dict(
        endpoint=OUTPUT,
        factors=list(FACTORS),
        producer=data.digest(__file__),
        source={
            module.__name__: data.digest(module.__file__)
            for module in (
                emit,
                emit.law,
                emit.policy,
                emit.base,
                emit.base.graph,
                emit.base.model,
                emit.export,
            )
        },
        promotion=False,
    )


def prices(link, request, sid, chance):
    """The 3-factor prices, grouping channels at the same native parent."""
    n = len(chance)
    total = np.bincount(link, minlength=n)
    require((total > 0).all(), "disconnected drawing")
    multi = total[link] > 1
    count = total.copy()
    if multi.any():
        mixture = np.column_stack((link[multi], sid[request[multi]]))
        distinct = np.unique(mixture, axis=0)
        count[total > 1] = np.bincount(distinct[:, 0], minlength=n)[total > 1]
    opportunity = np.bincount(link, weights=1 / np.bincount(request)[request], minlength=n)
    require(np.array_equal(opportunity, chance), "different sibling weights")
    return np.log(np.vstack((count, total / count, chance / total)))


def select(prefix, scores, ptr, arms):
    """Extract actual displayed indices and prices, retaining ties at rank 25."""
    n = len(ptr) - 1
    off = prefix["off"]
    offered = prefix["position"]
    result = []
    for arm in arms:
        rows = np.arange(n) * len(scores) + arm
        sizes = off[rows + 1] - off[rows]
        ind = np.repeat(off[rows] - np.r_[0, sizes.cumsum()[:-1]], sizes) + np.arange(sizes.sum())
        pos = np.repeat(ptr[:-1], sizes) + offered[ind]
        values = scores[arm, pos]
        require(np.isfinite(values).all() and np.all(pos < np.repeat(ptr[1:], sizes)), "broken prefix")
        result.append((np.r_[0, sizes.cumsum()], pos, values))
    return result


def issue(scope):
    start = perf_counter()
    spec = binding()
    previous, original = emit.load(OUTPUT)
    _, links, _ = emit.base.model.load(emit.base.PIN)
    _, base = emit.base.load(emit.policy.density.PIN)
    _, rows, raw, ptr = emit.base.graph.load(emit.base.model.encoding.PIN)
    _, choices = emit.base.graph.selection.load(emit.base.graph.PIN)
    sid, control = emit.policy.controls()
    require(np.array_equal(links["slots"][links["incidence"]], rows["graph"]), "misplaced drawing")
    factors = prices(links["incidence"], rows["request"], choices["sid"], base["chance"])
    require(
        np.allclose(factors.sum(0), np.log(base["chance"]), rtol=1e-10, atol=1e-10),
        "price decomposition failure",
    )
    codes = np.sum(1 << np.flatnonzero(np.any(factors != 0, axis=1)))
    potential = np.arange(8) & codes
    policies = np.setdiff1d(np.unique(potential), [0, codes])
    require(len(policies) > 0, "empty decomposition")
    switches = (policies[:, None] >> np.arange(3)) & 1
    scores = base["score"][1, None] + switches @ factors
    letters = {k: v.decode() for k, v in zip(original["physical"], original["smiles"], strict=True)}
    registry = emit.Registry(raw, ptr, texts=letters)
    loaded = perf_counter()
    exported, stats = emit.issue_prefixes(scores, sid, control, links, registry)
    emitted = perf_counter()
    axes = links["ptr"]
    ends = select(original, previous, axes, [emit.policy.ARMS.index(k) for k in ("precursor", "opportunity")])
    partial = select(exported, scores, axes, range(len(scores)))
    table = dict(zip(policies, partial, strict=True))
    table[0], table[codes] = ends
    payload = dict(codes=potential)
    for tag, (off, pos, price) in table.items():
        payload[f"off{tag}"] = off
        payload[f"pos{tag}"] = pos
        payload[f"price{tag}"] = price
    stats.update(
        policies=policies.tolist(),
        existing=len(original["physical"]),
        load_s=loaded - start,
        export_s=emitted - loaded,
    )
    require(binding() == spec and not ROOT.exists(), "stale or repeated projection")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        np.savez(stage / "output.npz", **payload)
        doc = dict(
            header=spec,
            stats=stats,
            sha256=data.digest(stage / "output.npz"),
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print(data.digest(ROOT / "receipt.json"), stats)


def load(pin):
    require(
        ROOT.resolve() == Path.cwd() / ROOT
        and {p.name for p in ROOT.iterdir()} == {"output.npz", "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in ROOT.iterdir()),
        "unknown midpoint path",
    )
    raw = (ROOT / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "midpoint receipt")
    doc = json.loads(raw)
    require(doc["header"] == binding(), "changed policy order")
    with (ROOT / "output.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["sha256"], "broken release")
        f.seek(0)
        with np.load(f, allow_pickle=False) as archive:
            return dict(archive)


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
    print(usage.process(), scope.report())
