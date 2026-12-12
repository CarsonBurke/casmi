"""Export scalar rank weights and check the standalone issuer on development.

Run python -m scripts.discovery.verify_arbiter under cpujob at the repo root.
Every use of the family fold assignment stays in this external verifier.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import arbitrate as reference
from scripts.discovery.arbitrate_sensitivity import PRIMARY

SOURCE = Path("src/casmi/models/v33/writer_arbiter.py")
TARGET = reference.ROOT / "arbiter_issue"


def standalone():
    """Use the exact path that works in a CPU image without the v33 package."""
    spec = importlib.util.spec_from_file_location("writer_arbiter", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pack(module, fits):
    """Allowlist the 75 floating-point rank coefficients. Drop outside logits."""
    package = {"schema": module.SCHEMA}
    for name, columns in (("global", reference.GLOBAL), ("gate", reference.FEATURES)):
        require(len(columns) == module.WIDTH[name], "wrong feature count")
        package[name] = [
            [fits[name][str(i)]["coefficients"][c] for c in columns] for i in range(module.FOLDS)
        ]
    return json.dumps(package, separators=(",", ":"), allow_nan=False).encode()


def rank_bounds(trial, base):
    """Sharp bounds with unrestricted answers, one match per unique issued key."""
    low, high, overlap, top = [], [], [], []
    for a, b in zip(trial, base, strict=True):
        require(len(set(a)) == len(a) and len(set(b)) == len(b), "duplicate issued key")
        x = {k: 1 / i for i, k in enumerate(a, 1)}
        y = {k: 1 / i for i, k in enumerate(b, 1)}
        delta = [0.0] + [x.get(k, 0) - y.get(k, 0) for k in x.keys() | y.keys()]
        low.append(min(delta))
        high.append(max(delta))
        size = max(len(a), len(b))
        overlap.append(len(x.keys() & y.keys()) / size if size else 1.0)
        top.append(a[:1] == b[:1])
    require(len(low) > 0, "empty comparison")
    return {
        "min_rr": float(np.mean(low)),
        "max_rr": float(np.mean(high)),
        "overlap": float(np.mean(overlap)),
        "top1_agreement": float(np.mean(top)),
        "top1_changes": len(top) - sum(top),
    }


def inputs(ids):
    search = (
        pl.scan_parquet(
            checked(reference.DATA / "tmp/reach_vs_order_20261211/v32_rows.parquet", PINS["issued_keys"])
        )
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(ids.implode()))
        .select("uid", "mk", "score")
        .collect()
    )
    writer = reference.read_writer(ids)
    keys, d = reference.design(ids, search, writer)
    # Feed the issuer the original lists, before the reference's deduplication,
    # candidate union, sorting, rank and query-confidence transformations.
    raw = search.group_by("uid").agg("mk", "score").sort("uid")
    require(raw["uid"].equals(ids), "wrong primary search lists")
    offers = dict(writer.sort("uid", "writer_rank").group_by("uid").agg("mk").iter_rows())
    a = [list(zip(mk, values, strict=True)) for _, mk, values in raw.iter_rows()]
    b = [offers.get(u, []) for u in ids]
    return keys, d, a, b


def issue(module, package, name, folds, search, writer):
    """Caller supplies one scalar fold per batch. This path has no labels."""
    ranked = [None] * len(folds)
    for fold in range(module.FOLDS):
        model = module.WriterArbiter(package, variant=name, fold=fold)
        idx = np.flatnonzero(folds == fold)
        result = model.infer((search[i] for i in idx), (writer[i] for i in idx), limit=None)
        for i, answers in zip(idx, result, strict=True):
            ranked[i] = answers
    require(all(ranked), "missing predictions")
    return ranked


def reconstruct(name, d, fits, folds):
    """Original held-fold design, independent of the portable inference path."""
    columns = reference.GLOBAL if name == "global" else reference.FEATURES
    scores = np.full(len(d.x), np.nan)
    for fold, fit in fits[name].items():
        mask = folds[d.owner] == int(fold)
        beta = np.array([fit["coefficients"][c] for c in columns])
        scores[mask] = d.x[mask, : len(beta)] @ beta
    empty = ~np.logical_or.reduceat(np.isfinite(d.writer), d.start)
    return np.where(empty[d.owner], d.base, scores)


def verify(keys, start, issued, scores, depth):
    ends = np.r_[start[1:], len(keys)]
    actual = np.empty_like(scores)
    lists = []
    for lo, hi, rows in zip(start, ends, issued, strict=True):
        expected = lo + np.lexsort((keys[lo:hi], -scores[lo:hi]))
        proposed = [r.key for r in rows]
        require(proposed == keys[expected].tolist(), "changed ordered union")
        lists.append(proposed[:depth])
        actual[expected] = [r.score for r in rows]
    error = float(np.max(np.abs(actual - scores)))
    require(error <= 1e-11, f"score discrepancy {error}")
    return lists, actual, error


def grade(d, keys, truth, cells, scores, lists, primary):
    """Answers are first joined here, after the blind checks and ranking bounds."""
    y = truth[d.owner] == keys
    output = {}
    for name, score in scores.items():
        expected = d.judge(y, score)[0]
        rr = np.array(
            [1 / (row.index(t) + 1) if t in row else 0.0 for t, row in zip(truth, lists[name], strict=True)]
        )

        def report(values):
            result = {k: float(values[mask].mean()) for k, mask in cells.items()}
            result["exact"] = 0.85 * result["v13_C1C2"] + 0.15 * result["c3"]
            return result

        archived = report(expected)
        for k, value in archived.items():
            require(abs(value - primary["scores"][k][name]) <= 1e-12, f"changed {name} grades in {k}")
        output[name] = dict(
            expected_tie=archived,
            deterministic=report(rr),
            changed_queries=int((np.abs(expected - rr) > 1e-12).sum()),
            max_abs_rr=float(np.max(np.abs(expected - rr))),
        )
    return output


def run():
    primary = json.loads(checked(reference.ROOT / "arbiter.json", PRIMARY).read_bytes())
    checked(Path(reference.__file__), primary["program"]["sha256"])
    require(primary["writer_release"] == reference.RELEASE, "changed V5 release")
    module = standalone()
    package = pack(module, primary["fits"])
    panel, masks = roster(reference.DATA)
    exact = masks["v13_C1C2"] | masks["c3"]
    population = panel.filter(pl.Series(exact))
    ids = population["uid"]
    path = reference.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    keys, d, search, writer = inputs(ids)
    require(len(keys) == primary["n_keys"] and len(ids) == 845, "changed replay census")
    depth = module.DEPTH
    lists = {
        "v32": [
            keys[lo:hi][np.isfinite(d.base[lo:hi])][:depth].tolist()
            for lo, hi in zip(d.start, np.r_[d.start[1:], len(keys)], strict=True)
        ]
    }
    scores = {"v32": d.base}
    comparisons = {}
    for name in ("global", "gate"):
        start = time.process_time()
        ranked = issue(module, package, name, folds, search, writer)
        elapsed = time.process_time() - start
        expected = reconstruct(name, d, primary["fits"], folds)
        lists[name], scores[name], error = verify(keys, d.start, ranked, expected, depth)
        comparisons[name] = dict(cpu_s=elapsed, max_abs_error=error, equal_ordered_keys=len(keys))
        del ranked

    bounds = {
        f"{a} - {b}": rank_bounds(lists[a], lists[b])
        for a, b in (("gate", "global"), ("global", "v32"), ("gate", "v32"))
    }
    cells = {k: masks[k][exact] for k in ("all", "v13_C1", "v13_C2", "v13_C1C2", "c3")}
    evaluation = grade(d, keys, population["truth_key"].to_numpy(), cells, scores, lists, primary)
    report = dict(
        primary=PRIMARY,
        source=file_digest(SOURCE),
        verifier=file_digest(Path(__file__)),
        n=len(ids),
        depth=depth,
        short_lists={k: sum(len(row) < depth for row in x) for k, x in lists.items()},
        issue=comparisons,
        label_free=bounds,
        grading=evaluation,
        scope="Fold-specific development replay. Unseen-owner ensemble untested. No raw upstream replay.",
        allow_promotion=False,
        usage=process(),
    )
    return package, report


if __name__ == "__main__":
    require(not TARGET.exists(), "issued package already exists")
    payload, report = run()
    with tempfile.TemporaryDirectory(dir=reference.ROOT) as temp:
        stage = Path(temp)
        (stage / "weights.json").write_bytes(payload)
        report["weights"] = file_digest(stage / "weights.json")
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        stage.rename(TARGET)
    print(report["issue"], report["label_free"], report["weights"], report["usage"])
