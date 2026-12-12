"""Study the physical reader's chance processes after locking predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import cleavage_audit_grade as audit
from scripts.discovery import cleavage_opportunity as opp
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PINS = {
    "receiver": "d85e50b7d4c1ede00e162af1943ac75533e41154338251bed862356637524d64",
    "historical": "28ed101a4245bef1783c28a6b32841fbdf99572cfa6cb0e42e456b1b4fd95c23",
}
PROJECTION = "b6c73ada916dffda83110a93b576d9cf7d997bf0ff17c2c27b7c3fe65fe1d7a7"
SUPPORT = "db9740cf10c7648cc5c7bd11540533ed00a26c7c28c295ab24365bb8dd8f6a4b"
NAMES = ("signed", *opp.ARMS)
MEASURES = (*audit.RANK, "same_auc", "other_auc", "conditional_nll")


def proximity(p):
    """Measured maxima on the available historical catalogue subset only."""
    root = Path("data/tmp")
    reference = root / "discovery_observed_anatomy_20261212/fit/history.parquet"
    path = root / "discovery_observed_search_20261212/history/projection.npz"
    require(data.digest(reference) == SUPPORT and data.digest(path) == PROJECTION, "reference drift")
    with np.load(path, allow_pickle=False) as a:
        ids = a["ids"]
    roster = audit.live.population(audit.live.inputs.source.base.DATA).sort("uid")
    table = pl.read_parquet(reference, columns=["owner", "family", "fit_tan", "fit_cos", "np250"])
    index = {v: i for i, v in enumerate(roster["id"])}
    require(set(index) == set(ids) and len(index) == len(ids) == len(p.target), "wrong roster")
    ix = np.array([index[k] for k in ids])[table["owner"].to_numpy()]
    require(
        len(np.unique(ix)) == len(ix)
        and np.array_equal(p.family[ix], table["family"])
        and np.array_equal(p.masks["np250"][ix], table["np250"])
        and np.all(p.masks["v13_C1C2"][ix]),
        "changed proximity alignment",
    )
    out = {}
    for field in ("fit_tan", "fit_cos"):
        x = np.full(len(p.target), np.nan)
        x[ix] = table[field].to_numpy()
        require(np.isfinite(x).sum() == len(ix), "missing fit metrics")
        out[field + "_far"] = x < 0.4
        out[field + "_near"] = x >= 0.65
        out[field + "_middle"] = (x >= 0.4) & (x < 0.65)
    return out


def target(p):
    return np.arange(len(p.valid)), np.minimum(p.target, p.valid.shape[1] - 1)


def strata(p, count):
    ix = target(p)
    x = {k: v[ix].astype(int) for k, v in count.items()}
    include = p.target < p.valid.shape[1]
    live = x["covered"] > 0
    nk = p.valid.sum(1)
    # For counts on the target, restrict to retained owners. The original
    # slices (including every owner in 'all') do not require a retention hit.
    masks = {
        "small": x["atoms"] < 30,
        "medium": (x["atoms"] >= 30) & (x["atoms"] < 40),
        "large": x["atoms"] >= 40,
        "few_bridges": x["cuts"] * 3 < x["atoms"],
        "many_bridges": x["cuts"] * 3 >= x["atoms"] * 2,
        "exposed_rivals": count["cuts"].max(1) >= x["cuts"] + 5,
        "sparse": x["covered"] <= 4,
        "dense": x["covered"] >= 15,
        "rare": x["rare"] > 0,
        "no_rare": x["rare"] == 0,
        "common": live & (2 * x["common"] >= x["covered"]),
        "loose": live & (2 * x["loose_hits"] >= x["covered"]),
        "sharp": live & (2 * x["sharp"] > x["covered"]),
        "low_ce": x["ce_low"] > x["ce_high"],
        "high_ce": (x["ce_high"] > 0) & (x["ce_high"] >= x["ce_low"]),
        "unknown_ce": live & (x["ce_unknown"] == x["covered"]),
        "repeated": live & (x["repeated"] * 2 >= x["covered"]),
        "under_exposed": count["cuts"].sum(1) >= nk * (x["cuts"] + 5),
        "over_exposed": count["cuts"].sum(1) <= nk * (x["cuts"] - 5),
    }
    masks = {k: v & include for k, v in masks.items()}
    if p.role == "historical":
        masks.update(proximity(p))
    return {k: v for k, v in (p.masks | masks).items() if v.any()}


def summaries(metrics, mask):
    out = {"n": int(mask.sum())}
    for i, k in enumerate(MEASURES):
        values = metrics[mask, :, i]
        use = np.isfinite(values[:, 0])
        require(
            np.array_equal(np.isfinite(values), np.broadcast_to(use[:, None], values.shape)),
            "support changed",
        )
        if use.any():
            out[k] = dict(zip(NAMES, values[use].mean(0).tolist(), strict=True))
    return out


def intervals(p, masks, scores):
    if p.role == "historical":
        return audit.live.judge.intervals(
            p.family,
            masks,
            dict(zip(NAMES, scores[:, :, 0].T, strict=True)),
            [(k, "signed") for k in opp.ARMS],
        )
    delta = scores[:, 1:, :3] - scores[:, :1, :3]
    draws = audit.reader.DRAWS
    bands, joint = audit.reader.round_grade.intervals(p.family, delta, draws=draws)
    return dict(
        draws=draws,
        comparisons={
            k: {
                key: dict(
                    delta=float(delta[:, i, j].mean()),
                    ci95=bands[i, j].tolist(),
                    simultaneous95=joint[i, j].tolist(),
                )
                for j, key in enumerate(audit.RANK)
            }
            for i, k in enumerate(opp.ARMS)
        },
    )


def pair_masks(p, ix, count):
    """Rival partitions. All refer to retained targets and exclude the target itself."""
    valid = p.valid & (p.target < p.valid.shape[1])[:, None]
    valid[ix] = False
    more = count["cuts"].astype(np.int32) - count["cuts"][ix][:, None]
    yield "any", valid
    yield "high", valid & (more >= 5)
    yield "low", valid & (more <= -5)
    yield "equal_cuts", valid & (more == 0)
    yield "equal_coverage", p.same
    if p.formulas is not None:
        formula = np.where(p.formulas == None, "", p.formulas)  # noqa: E711
        known = valid & (formula != "") & (formula[ix][:, None] != "")
        same = formula == formula[ix][:, None]
        for name, group in (("same_formula", known & same), ("other_formula", known & ~same)):
            yield name, group
            yield name + "_high", group & (more >= 5)
            yield name + "_low", group & (more <= -5)


def ahead(x, ix):
    truth = x[ix][:, None]
    return (x > truth).astype(np.float32) + np.float32(0.5) * (x == truth)


def joint(p, name):
    key = "paired_joint" if name == "joint" else "paired"
    return p.tape.logits[p.tape.arms.index(key)]


def comparisons(p, masks, counts, changes):
    """Each owner gets equal weight irrespective of its number of qualifying rivals."""
    ix = target(p)
    features = dict(counts)
    features.update(
        positive=p.channels["no_absence"],
        penalty=p.channels["absence_only"],
        physical=p.channels["paired"],
        narrow=p.channels["narrow"],
        alias=p.channels["uniform_alias"],
        **{"delta_" + k: changes[k] for k in ("cuts", "rate", "saturated", "quality", "information")},
    )
    odds = {"physical": ahead(p.channels["paired"], ix)}
    for kind in ("transfer", "joint"):
        full = joint(p, kind)
        odds[kind + "_base"] = ahead(getattr(p.base, kind), ix)
        odds[kind + "_signed"] = ahead(full, ix)
        for k in ("cuts", "saturated", "saturated_rate", "alias_normalized"):
            odds[kind + "_" + k] = ahead(full + changes[k], ix)
    true = {key: x[ix] for key, x in features.items()}
    groups = {}
    for label, selected in pair_masks(p, ix, counts):
        n = selected.sum(1)
        valid = n > 0
        if not valid.any():
            continue
        denominator = np.maximum(1, n)
        # Sum indicators in place by owner, without copying the full
        # candidate table for each diagnostic group or view.
        means = {
            k: np.einsum("ij,ij->i", selected, x, dtype=np.float64) / denominator
            for k, x in (features | {"ahead_" + key: y for key, y in odds.items()}).items()
        }
        grouped = {}
        for cell, use in masks.items():
            keep = use & valid
            if keep.any():
                grouped[cell] = dict(
                    owners=int(keep.sum()),
                    pairs=int(n[keep].sum()),
                    target={k: float(x[keep].mean()) for k, x in true.items()},
                    rival={k: float(x[keep].mean()) for k, x in means.items()},
                )
        groups[label] = grouped
    return groups


def turnover(p, masks, kind, metrics, leaders, counts):
    """Top positions in the historical menu have a deterministic lexical tiebreak."""
    result = {}
    before, source = audit.ordered(getattr(p.base, kind), p.target, p.keys)
    incumbent = metrics[:, 0, 0]
    for group in ("np250", "v13_C2_np", "all"):
        mask = masks[group]
        failures = mask & (source == p.target) & (leaders[:, 0] != p.target)
        rows = {}
        for j, key in enumerate(NAMES[1:], 1):
            rr = metrics[:, j, 0]
            new = leaders[:, j] == p.target
            old = leaders[:, 0] == p.target
            rows[key] = dict(
                recoveries=int((new & failures).sum()),
                restored_from_failures=float((rr - incumbent)[failures].sum() / mask.sum()),
                net_outside_failures=float((rr - incumbent)[mask & ~failures].sum() / mask.sum()),
                gained_first=int((mask & new & ~old).sum()),
                lost_first=int((mask & old & ~new).sum()),
            )
        cases = []
        if group == "np250":
            for i in np.flatnonzero(failures):
                cols = [p.target[i], leaders[i, 0]]
                cases.append(
                    dict(
                        row=int(i),
                        source=float(before[i, 0]),
                        rr=dict(zip(NAMES, metrics[i, :, 0].tolist(), strict=True)),
                        counts={k: x[i, cols].tolist() for k, x in counts.items()},
                    )
                )
        result[group] = dict(n=int(mask.sum()), failures=int(failures.sum()), arms=rows, cases=cases)
    return result


def compare(p, masks, counts, changes, kind):
    tag = "paired_joint" if kind == "joint" else "paired"
    full = joint(p, kind)
    metrics = np.empty((len(full), len(NAMES), len(MEASURES)))
    leaders = np.empty((len(full), len(NAMES)), int)
    for j, name in enumerate(NAMES):
        z = full if not j else full + changes[name]
        metrics[:, j, :3], leaders[:, j] = audit.ordered(z, p.target, p.keys)
        metrics[:, j, 3:] = audit.rivals(z, p.target, p.valid, p.same)
    points = {k: summaries(metrics, v) for k, v in masks.items()}
    for key in p.masks.keys() & p.ref["cells"].keys():
        for field in audit.RANK:
            require(
                abs(p.ref["cells"][key]["scores"][tag][field] - points[key][field]["signed"]) < 1e-10,
                "signed control drift",
            )
    bands = intervals(p, masks, metrics)
    out = dict(points=points, intervals=bands)
    if p.role == "historical":
        scores = bands["scores"]["exact"]
        require(abs(scores["signed"] - p.ref["full"]["scores"]["exact"][tag]) < 1e-10, "changed mixture")
        out["turnover"] = turnover(p, masks, kind, metrics, leaders, counts)
    else:
        scores = points["all"]["rr25"]
    print(p.role, kind, {k: round(x, 6) for k, x in scores.items()}, flush=True)
    return out


def run(role, scope):
    root = opp.ROOT / "grade" / role
    require(not root.exists() and not root.is_symlink(), "already graded")
    doc, delta, axes = opp.read(role, PINS[role])
    p = audit.attach(role)
    require(
        doc["binding"]["intervention"] == audit.PINS[role]
        and delta.shape[1:] == p.valid.shape
        and np.isfinite(delta).all()
        and not delta[:, ~p.valid].any()
        and not axes[:, ~p.valid].any(),
        "invalid axis",
    )
    counts = dict(zip(opp.COUNTS, axes, strict=True))
    changes = dict(zip(opp.ARMS, delta, strict=True))
    require(
        np.array_equal(counts["covered"], p.channels["peaks"])
        and np.array_equal(counts["cuts"], p.channels["cuts"]),
        "wrong counters",
    )
    masks = strata(p, counts)
    result = dict(
        role=role,
        issue=PINS[role],
        binding=doc["binding"],
        support=(dict(projection=PROJECTION, maxima=SUPPORT) if role == "historical" else None),
        allow_promotion=False,
        names=list(NAMES),
        grader=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (audit, audit.original, audit.live.judge, audit.reader, audit.reader.round_grade)
        },
    )
    for kind in ("transfer", "joint"):
        result[kind] = compare(p, masks, counts, changes, kind)
    result["exploration"] = comparisons(p, masks, counts, changes)
    result["usage"] = usage.process()
    result["scope"] = scope.report()
    root.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as temp:
        d = Path(temp) / "grade"
        d.mkdir()
        (d / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        d.rename(root)
    print("Graded", data.digest(root / "report.json"), result["scope"], result["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=list(PINS))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(parser.parse_args().role, scope)
