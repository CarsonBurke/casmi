"""Post-issue TRAIN judgement for matched catalogue fits and reciprocal isomer pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import isomer_exchange as exchange
from scripts.discovery import isomer_grade as judge
from scripts.discovery import isomer_grade_control as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_grade as frozen
from scripts.discovery.refit_model_data import require

REFERENCE = "d2df5e3798642d4b6be823bfaa7a940ef6b832fddf7d7bb71ad09a372196cd14"
CONTROL_FIT = "562a17e0bb62d6205f2d82cabbc74d66d275b031cde732ae318f74182cf40b9b"
CONTROL_ISSUE = "e97d8dd20dd4fd9cef40f4d599a4d2d3da78880e0e7a16dd9737e8fd0aa1c1cb"
EXCHANGE = "d87c5a6be64f853c1f02f944ab504c011380489bc857f158c32e810c885a8f4d"
EXCHANGE_SCRIPT = "20d3e5a25353bb13efa887a865d8839ad9bb99f1802799a591e968f21b5843d8"
ARMS = ("catalogue", "pair", "local", "smooth", "views", "regular", "combined")
LIMIT = metric.MAX_RANK
RTOL = metric.TIE_RTOL
HARMONIC = np.r_[0.0, (1.0 / np.arange(1, LIMIT + 1)).cumsum()]


@njit(cache=True)
def rank_row(scores, group, rep_start, offsets, owners, group_off, local, displaced):
    """Stable physical order and exact tie counts. Scan only possible nonzero null targets."""
    n = len(group)
    result = np.zeros((2, n, 2), np.int32)
    result[:, :, 0] = LIMIT
    order = np.full((n, LIMIT), -1, np.int32)
    uniform = np.zeros(n, np.float64)
    best = np.empty(LIMIT, np.float32)
    for i in range(n):
        g = group[i]
        row = scores[offsets[i] : offsets[i + 1]]
        best[:] = -np.inf
        for slot, value in enumerate(row):
            if not np.isfinite(value):
                raise ValueError("nonfinite predictions")
            if value <= best[-1]:
                continue
            pos = LIMIT - 1
            while pos and value > best[pos - 1]:
                best[pos] = best[pos - 1]
                order[i, pos] = order[i, pos - 1]
                pos -= 1
            best[pos] = value
            order[i, pos] = rep_start[g] + slot
        cutoff = np.float64(best[-1])
        candidates = owners[group_off[g] : group_off[g + 1]]
        for k in candidates:
            if local[k] < 0:
                continue
            target = np.float64(row[local[k]])
            tol = RTOL * max(1.0, abs(target))
            if k != i and k != displaced[i] and cutoff - target > tol:
                continue
            higher, tied = 0, -1
            for s in row:
                distance = np.float64(s) - target
                higher += int(distance > tol)
                tied += int(abs(distance) <= tol)
            if k == i:
                result[0, k, 0] = higher
                result[0, k, 1] = tied
            if k == displaced[i]:
                result[1, k, 0] = higher
                result[1, k, 1] = tied
            if higher < LIMIT:
                uniform[i] += (HARMONIC[min(LIMIT, higher + tied + 1)] - HARMONIC[higher]) / (1 + tied)
        uniform[i] /= len(candidates)
    return result, order, uniform


def ranks(c, row, displaced):
    """Keep only one arm's score pages resident and validate indices before using nopython."""
    group, layout = c.bank.group, c.layout
    found = c.answers >= 0
    local = np.where(found, c.answers - layout.starts, -1)
    require(
        row.dtype == np.float32
        and row.shape == (layout.scores[-1],)
        and displaced.shape == c.answers.shape == group.shape
        and np.array_equal(np.sort(displaced), np.arange(len(group)))
        and np.array_equal(group[displaced], group)
        and np.unique(local[found] + layout.starts[found]).size == found.sum()
        and ((c.answers == -1) | (found & (local >= 0) & (local < np.diff(layout.scores)))).all(),
        "changed owner or answer alignment",
    )
    return rank_row(
        np.asarray(row),
        group,
        c.bank.rep_start,
        layout.scores,
        layout.order,
        layout.query_off,
        local,
        displaced,
    )


def intervals(family, delta, *, draws=judge.DRAWS):
    """Pointwise family bootstrap and max-|t| bands across arms, separately per metric."""
    n, arms, metrics = delta.shape
    require(n == len(family) and n and arms and metrics and draws > 1, "invalid bootstrap axis")
    _, groups = np.unique(family, return_inverse=True)
    sizes = np.bincount(groups)
    clusters = len(sizes)
    require(clusters >= 2 and np.isfinite(delta).all(), "insufficient clusters or nonfinite outcomes")
    means = delta.mean(axis=0)
    totals = np.column_stack([np.bincount(groups, v) for v in delta.reshape(n, -1).T])
    sample = np.empty((draws, arms * metrics))
    state = np.random.default_rng(38015)
    for i in range(0, draws, 64):
        m = min(64, draws - i)
        pick = state.integers(clusters, size=(m, clusters)) + clusters * np.arange(m)[:, None]
        weight = np.bincount(pick.ravel(), minlength=m * clusters).reshape(m, clusters).astype(float)
        sample[i : i + m] = (weight @ totals) / (weight @ sizes)[:, None]
    sample = sample.reshape(draws, arms, metrics)
    pointwise = np.quantile(sample, [0.025, 0.975], axis=0).transpose(1, 2, 0)
    scale = sample.std(axis=0, ddof=1)
    standardized = np.zeros_like(sample)
    np.divide(np.abs(sample - means), scale, out=standardized, where=scale > 1e-14)
    critical = np.quantile(standardized.max(axis=1), 0.95, axis=0)
    radius = scale * critical
    return pointwise, np.stack((means - radius, means + radius), axis=2)


def summarize(arms, family, values, *, bootstrap=True):
    require(len(arms) >= 2 and arms[0] == "catalogue" and len(set(arms)) == len(arms), "unexpected arms")
    comparisons = tuple((name, "catalogue") for name in arms[1:])
    summary = judge.summarize(family, arms, comparisons, values, intervals=False)
    if bootstrap:
        block = np.stack(tuple(values.values()), axis=-1).astype(float)
        pointwise, simultaneous = intervals(family, block[:, 1:] - block[:, :1])
        for i, (a, b) in enumerate(comparisons):
            for j, metric_name in enumerate(values):
                summary["paired"][f"{a} - {b}"][metric_name].update(
                    bootstrap95=pointwise[i, j].tolist(),
                    simultaneous95=simultaneous[i, j].tolist(),
                )
    return summary


def reciprocal_indices(c):
    require(data.digest(exchange.__file__) == EXCHANGE_SCRIPT, "different pair definitions")
    ref = prior.entry(exchange.ROOT / "report.json", EXCHANGE)
    obs, meta = exchange.measurements(c.bank.owners)
    roster, census = exchange.roster(c, obs)
    require(
        ref["census"] == census
        and ref["metadata"] == meta
        and ref["script"] == EXCHANGE_SCRIPT
        and ref["grade"] == REFERENCE
        and ref["issued"] == CONTROL_ISSUE,
        "changed pair support",
    )
    strata = dict(roster.strata())
    close = strata["close"]
    a, b = roster.a[close], roster.b[close]
    slots = np.stack([exchange.slots(c, i, j) for i, j in ((a, a), (a, b), (b, b), (b, a))])
    subsets = {"close": np.ones(len(a), bool), "close_complete": strata["close_complete"][close]}
    require(len(a) == 438 and subsets["close_complete"].sum() == 169, "unexpected measured pairs")
    return slots, np.column_stack((c.family[a], c.family[b])), np.column_stack((a, b)), subsets, ref


def reciprocal(arms, measurements, family, owners, subsets):
    """Subtract after promotion to float64, retaining exact ties separately from strict wins."""
    aa, ab, bb, ba = measurements.astype(np.float64, copy=False)
    u, v = aa - ab, bb - ba
    metrics = dict(
        assigned=exchange.credit(u, v),
        both=((u > 0) & (v > 0)).astype(float),
        same=(u * v < 0).astype(float),
        directional=0.5 * ((u > 0).astype(float) + (v > 0)),
        positive_same=((u * v < 0) & (u + v > 0)).astype(float),
    )
    output = {}
    for key, use in subsets.items():
        comp = exchange.component_labels(family[use])
        effective = len(comp) ** 2 / float(np.square(np.bincount(comp)).sum())
        cell = summarize(arms, comp, {k: v[use] for k, v in metrics.items()}, bootstrap=effective >= 20)
        cell["pairs"] = cell.pop("owners")
        cell["components"] = cell.pop("families")
        cell.update(effective=effective, owners=len(np.unique(owners[use])))
        output[key] = cell
    return output


def owner_cells(c, arms, counts, uniform, nearest, restricted):
    aligned = counts[0]
    values = [frozen.credit(*item.reshape(-1, 2).T).reshape(*item.shape[:2], -1) for item in counts]
    credit, placebo = values
    width = np.diff(c.layout.scores)
    group = c.bank.group
    groups = {
        "all": width > 0,
        "covered": c.answers >= 0,
        "trial_population": np.bincount(group)[group] > 1,
        "close": c.edges.best >= prior.THRESHOLDS[0],
        "very_close": c.edges.best >= prior.THRESHOLDS[1],
        "under128": width < 128,
        "128_2047": (width >= 128) & (width < 2048),
        "2048_9999": (width >= 2048) & (width < 10000),
        "10000plus": width >= 10000,
    }
    cells = {}
    for key, use in groups.items():
        if not use.any():
            continue
        measures = {name: credit[use, :, k] for k, name in enumerate(judge.METRICS)}
        if key in ("close", "very_close"):
            subset = int(key == "very_close")
            pieces = prior.near.parts(nearest[use], aligned[use], restricted[use, subset])
            require(np.array_equal(pieces.pop("all"), measures["rr25"]), "nearest rank mismatch")
            measures.update(pieces)
        if key == "trial_population":
            measures.update(
                rotated=placebo[use, :, 0], uniform=uniform[use], excess=credit[use, :, 0] - uniform[use]
            )
        cell = summarize(arms, c.family[use], measures, bootstrap=key in ("all", "close", "very_close"))
        cell["matches"] = int((c.answers[use] >= 0).sum())
        cell["ties"] = dict(zip(arms, (aligned[use, :, 1] > 0).sum(axis=0).tolist(), strict=True))
        cells[key] = cell
    return cells


def reduce_rows(c, arms, scores, slots):
    require(
        scores.shape == (len(arms), c.layout.scores[-1])
        and slots.ndim == 2
        and len(slots) == 4
        and slots.min() >= 0
        and slots.max() < scores.shape[1],
        "bad score axis",
    )
    n, m = len(c.answers), len(arms)
    counts = np.empty((2, n, m, 2), np.int32)
    order = np.empty((m, n, LIMIT), np.int32)
    null = np.empty((n, m))
    nearest = np.empty((n, m))
    restricted = np.empty((n, len(prior.THRESHOLDS), m, 2), np.int32)
    measurements = np.empty((*slots.shape, m), np.float32)
    displaced = frozen.rotate(c.keys, c.bank.group)
    for i, row in enumerate(scores):
        counts[:, :, i], order[i], null[:, i] = ranks(c, row, displaced)
        closest, near = prior.rivals(c.layout, c.answers, row[None, :], c.edges)
        nearest[:, i] = closest[:, 0]
        restricted[:, :, i] = near[:, :, 0]
        measurements[:, :, i] = row[slots]
        prior.stream.release_pages(scores)
    return order, counts, null, nearest, restricted, measurements


def match_controls(cells, pairs, order, reference, pair_reference):
    """No credit on a differently issued control, even when rounded aggregates agree."""
    require(
        reference["controls"] == judge.CONTROL
        and reference["issued"] == CONTROL_ISSUE
        and reference["fit"] == CONTROL_FIT
        and reference["grader"] == data.digest(judge.__file__),
        "changed historical judge",
    )
    path = prior.ROOT / "grade" / "order.i32"
    require(not path.is_symlink() and data.digest(path) == reference["order"], "changed order receipt")
    historical = np.fromfile(path, dtype="<i4").reshape(2, len(order), LIMIT)
    require(np.array_equal(historical[0], order), "catalogue physical order mismatch")
    require(cells.keys() == reference["cells"].keys(), "different strata")
    for key, old in reference["cells"].items():
        new = cells[key]
        require(
            all(old[k] == new[k] for k in ("owners", "families", "matches"))
            and old["ties"]["catalogue"] == new["ties"]["catalogue"]
            and all(
                abs(value - new["scores"]["catalogue"][k]) < 1e-12
                for k, value in old["scores"]["catalogue"].items()
            ),
            "38066 outcome drift",
        )
    for key, new in pairs.items():
        old = pair_reference["cells"][key]
        base = old["models"]["catalogue"]
        point = new["scores"]["catalogue"]
        require(
            all(old[k] == new[k] for k in ("pairs", "owners", "components", "effective"))
            and all(abs(base[k] - point[k]) < 1e-12 for k in ("assigned", "both", "directional"))
            and all(base[k] == round(point[k] * new["pairs"]) for k in ("same", "positive_same")),
            "38122 reciprocal drift",
        )


def run(pin, fit):
    from scripts.discovery import catalogue_replay as catalogue
    from scripts.discovery import round_grade_issue as issuer

    arms = tuple(issuer.arms())
    require(arms == ARMS, "unbound comparison")
    scores, binding = issuer.tape(pin, fit)
    prior.stream.release_pages(scores)
    c = catalogue.prepare(judge.CONTROL)
    bank, layout = c.bank, c.layout
    ref = prior.entry(prior.ROOT / "grade" / "grade.json", REFERENCE)
    source = prior.entry(prior.ROOT / "issue" / "scores.json", CONTROL_ISSUE)["binding"]
    require(
        binding["catalogue"] == bank.sha256 == catalogue.RECEIPT_SHA
        and binding["control"] == CONTROL_FIT == source["fit"]
        and binding["original"] == source["catalogue"]
        and binding["fit"] == fit
        and binding["allow_promotion"] is False
        and tuple(binding["arms"]) == arms
        and binding["shape"] == [len(arms), 88171434]
        and all(
            binding[k] == source[k] == data.sha(v)
            for k, v in (
                ("owners", bank.owners),
                ("groups", bank.group),
                ("representatives", bank.rep_start),
                ("offsets", layout.scores),
            )
        ),
        "different isomer issue",
    )
    require(
        len(np.unique(c.keys)) == len(c.answers) == 18038
        and (c.answers == -1).sum() == 446
        and np.array_equal(c.edges.best >= 0, c.answers >= 0),
        "changed receiving population",
    )
    slots, family, owners, subsets, ex_ref = reciprocal_indices(c)
    order, counts, null, nearest, restricted, measurements = reduce_rows(c, arms, scores, slots)
    cells = owner_cells(c, arms, counts, null, nearest, restricted)
    pairs = reciprocal(arms, measurements, family, owners, subsets)
    match_controls(cells, pairs, order[0], ref, ex_ref)
    issuer.open_bank()
    report = dict(
        fit=fit,
        issued=pin,
        catalogue=bank.sha256,
        answers=catalogue.ANSWER_SHA,
        baseline=REFERENCE,
        controls=judge.CONTROL,
        exchange_reference=EXCHANGE,
        arms=arms,
        bootstrap_draws=judge.DRAWS,
        simultaneous="max absolute standardized change across arms, per metric and subset",
        cells=cells,
        exchange=dict(cells=pairs),
        order=data.sha(order),
        counts=data.sha(counts),
        evaluator=data.digest(__file__),
        allow_promotion=False,
        scope_note="Exposed TRAIN fold 0 with supplied formulas, 446 misses scored zero.",
        payload_shapes=dict(order=order.shape, counts=counts.shape),
    )
    return order, counts, report


def main():
    from scripts.discovery import round_grade_issue as issuer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    root = issuer.ROOT / "grade"
    require(not root.exists() and not root.is_symlink(), "already judged")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        order, counts, report = run(args.pin, args.fit)
    report.update(usage=usage.process(), scope=scope.report())
    with TemporaryDirectory(dir=root.parent, prefix=".grade-") as tmp:
        stage = Path(tmp)
        for name, value in (("order", order), ("counts", counts)):
            path = stage / f"{name}.i32"
            value.tofile(path)
            require(data.digest(path) == report[name], "failed compact grade integrity")
        (stage / "grade.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(root)
    print("Grade", data.digest(root / "grade.json"), report["usage"], report["scope"])
    print(report["cells"]["all"]["scores"])
    for name, metrics in report["cells"]["all"]["paired"].items():
        print(name, metrics["rr25"])


if __name__ == "__main__":
    main()
