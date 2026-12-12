"""Held-family calibration of exact edit parent retrieval on the frozen FIT nominations."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_full_supervision as donors
from scripts.discovery import novel_site_grade as judge
from scripts.discovery import round_grade
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_inverse_edit_20261212/grade")
SITE_GRADE = "3fab9eb47c71c996c2e9494dca8723f5b198c10f0ee0ec973e13279125288990"
mix = judge.mix
RAW = ("identity", "precursor", "product", "loss", "transport", "phase")
ARMS = (*RAW, "temperature", "calibrated")
PRIMARY = ("calibrated", "temperature")
PAIRS = tuple((x, "identity") for x in ARMS[1:]) + (PRIMARY, ("transport", "phase"))
GRAPH = ("measured_native", "paired", "raw_paired", "calibrated_paired", "uniform", "calibrated_uniform")
GRAPH_PAIRS = (("raw_paired", "paired"), ("calibrated_paired", "paired"), ("calibrated_uniform", "uniform"))
METRICS = ("rr", "one_shift_rr", "within_rr", "nll", "formula_nll", "within_nll")
L2 = 4.0
K = donors.offers.K
LEVELS = np.asarray(donors.LEVELS)


@dataclass(frozen=True)
class Axis:
    """Positions are donor-shift pairs. `start` selects the first occurrence of each donor."""

    row: np.ndarray
    ptr: np.ndarray
    owner: np.ndarray
    start: np.ndarray
    donor: np.ndarray


def axes(h, arm, skel):
    """Reconstruct the original post-omission ranking using no outcomes or stored order choices."""
    full = h["owner"]
    owner = np.flatnonzero(np.r_[True, full[1:] != full[:-1]])
    n = len(owner)
    require(np.array_equal(full[owner], h["who"]) and len(np.unique(h["who"])) == n, "wrong owner order")
    ordinal = np.repeat(np.arange(n, dtype=np.int32), np.diff(np.r_[owner, len(full)]))
    sid = h["sid"]
    rank = h["rank"][:, arm]
    cost = h["native"] + h["evidence"][:, arm]
    require(
        cost.dtype == np.float32
        and np.isfinite(cost).all()
        and np.all((sid >= 0) & (sid < len(skel)))
        and not h["short"][:, arm].any()
        and np.all((full[1:] != full[:-1]) | (sid[1:] >= sid[:-1])),
        "invalid nomination order",
    )
    offered = rank >= 0
    first = np.flatnonzero(np.r_[True, (full[1:] != full[:-1]) | (sid[1:] != sid[:-1])])
    require(np.array_equal(np.minimum.reduceat(rank, first), np.maximum.reduceat(rank, first)), "split donor")
    use = first[offered[first]]
    high = np.maximum.reduceat(cost, first)[offered[first]]
    ptr = np.r_[0, np.bincount(ordinal[use], minlength=n).cumsum()]
    keys = skel[sid[use]]
    require(np.all(keys != 0) and np.all((np.diff(ptr) > 0) & (np.diff(ptr) <= K)), "invalid skeleton count")
    for a, b in zip(ptr[:-1], ptr[1:], strict=True):
        ordered = np.argsort(-high[a:b], kind="stable")
        require(len(np.unique(keys[a:b])) == b - a, "repeated parent skeleton")
        require(np.array_equal(rank[use[a:b]][ordered], np.arange(b - a)), "changed price order")
    cut = np.where(np.diff(ptr) == K, np.minimum.reduceat(high, ptr[:-1]), -np.inf)
    eligible = offered & (cost >= cut[ordinal])
    require(
        np.array_equal(cut, h["cut"][:, arm]) and np.array_equal(eligible, h["eligible"][:, arm]),
        "changed displacement threshold",
    )
    row = np.flatnonzero(eligible).astype(np.int32)
    local = ordinal[row]
    events = np.r_[0, np.bincount(local, minlength=n).cumsum()]
    base = row[:-1]
    start = np.flatnonzero(np.r_[True, (local[1:] != local[:-1]) | (sid[row[1:]] != sid[base])])
    require(
        np.array_equal(sid[row[start]], sid[use]) and np.array_equal(local[start], ordinal[use]),
        "lost donor after displacement selection",
    )
    sizes = np.diff(np.r_[start, len(row)])
    group = np.repeat(np.arange(len(start), dtype=np.int32), sizes)
    multi = np.flatnonzero(sizes[group] > 1)
    for key in ("target", "shift"):
        pair = group[multi].astype(np.int64) * (int(h[key].max()) + 1) + h[key][row[multi]]
        require(len(pair) == len(np.unique(pair)), "duplicate shift or formula on parent")
    return Axis(row, events, local, start, group)


def attached(h, raw):
    """Identity is the exact signed FP32 price. Changes are issuer-provided price differences."""
    require(set(raw) == set(RAW) and np.array_equal(raw["identity"], h["native"]), "altered identity")
    for x in raw.values():
        require(
            x.shape == h["native"].shape and x.dtype == np.float32 and np.isfinite(x).all(),
            "partial transport response",
        )


def logpartition(z, ptr):
    rows = ptr[:-1]
    count = np.diff(ptr)
    require(ptr[0] == 0 and ptr[-1] == len(z) and np.all(count > 0), "empty event")
    high = np.maximum.reduceat(z, rows)
    rel = np.exp(z - np.repeat(high, count))
    norm = np.add.reduceat(rel, rows)
    return high + np.log(norm), rel / np.repeat(norm, count)


def likelihood(theta, x, offset, ptr, positive, positive_ptr, weights):
    """Penalized negative log probability of any successful edit, differentiated exactly."""
    z = offset + x @ theta
    total, p = logpartition(z, ptr)
    right, posterior = logpartition(z[positive], positive_ptr)
    p[positive] -= posterior
    grad = (p * np.repeat(weights, np.diff(ptr))) @ x
    return float((total - right) @ weights + 0.5 * L2 * (theta @ theta)), grad + L2 * theta


def estimate(x, ptr, positive, omitted):
    """Estimate a positive temperature and one optional pooled coefficient on training families."""
    both = np.bincount(omitted.astype(int), minlength=2)
    require(np.all(both > 0) and np.all(np.diff(ptr) > 0), "missing calibration population")
    weights = len(omitted) / (2 * both[omitted.astype(int)])
    count = np.diff(ptr)
    pptr = np.r_[0, np.add.reduceat(positive.astype(int), ptr[:-1]).cumsum()]
    require(np.all(np.diff(pptr) > 0), "missing training contact")
    centers = np.add.reduceat(x, ptr[:-1], axis=0) / count[:, None]
    centered = x - np.repeat(centers, count, axis=0)
    scale = np.sqrt((centered * centered).mean(axis=0))
    scale[scale == 0] = 1
    design = centered / scale
    result = np.zeros((2, 2))
    reports = []
    for r in range(2):
        d = r + 1
        inputs = (design[:, :d], centered[:, 0], ptr, positive, pptr, weights)
        fit = minimize(
            likelihood,
            np.zeros(d),
            jac=True,
            args=inputs,
            method="L-BFGS-B",
            options=dict(maxiter=60, ftol=1e-13, gtol=1e-8),
        )
        result[r, :d] = fit.x / scale[:d]
        result[r, 0] += 1.0
        err = float(np.max(np.abs(fit.jac)))
        require(
            fit.success and result[r, 0] > 0 and np.isfinite(result[r]).all() and err < 1e-3,
            f"failed likelihood fit {fit.message} at gradient {err}",
        )
        reports.append(dict(steps=int(fit.nit), penalized=float(fit.fun / len(omitted)), grad=err))
    return result, reports


def crossfit(h, axis, features, y, labels):
    """Hold each family within its upstream exclusion fold. Only opposite halves train a coefficient."""
    require(features.shape == (len(axis.row), 2) and np.isfinite(features).all(), "bad calibration design")
    result = np.full_like(features, np.nan, dtype=np.float64)
    reports = []
    for fold, side, train, held in mix.fit.splits(h, y):
        fit_rows = mix.fit.segment(axis.ptr, train)
        count = np.add.reduceat(
            labels[fit_rows].astype(int), np.r_[0, np.diff(axis.ptr)[train].cumsum()[:-1]]
        )
        active = train[count > 0]
        rows = mix.fit.segment(axis.ptr, active)
        ptr = np.r_[0, np.diff(axis.ptr)[active].cumsum()]
        weights, solver = estimate(features[rows], ptr, labels[rows], y["indexed"][active])
        evaluation = mix.fit.segment(axis.ptr, held)
        require(np.isnan(result[evaluation]).all(), "duplicate held price")
        result[evaluation] = features[evaluation] @ weights.T
        reports.append(
            dict(
                fold=fold,
                side=side,
                train=io.sha(train),
                held=io.sha(held),
                owners=len(train),
                covered=len(active),
                predictions=len(held),
                coefficients=weights.tolist(),
                solver=solver,
            )
        )
    require(np.isfinite(result).all(), "incomplete held predictions")
    return result, reports


def _first(mask, value, owner):
    """Best single event per owner, breaking ties by ascending SID in the sorted roster."""
    position = np.flatnonzero(mask)
    groups = owner[position]
    start = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    high = np.maximum.reduceat(value[position], start)
    top = value[position] == np.repeat(high, np.diff(np.r_[start, len(position)]))
    winner = position[top]
    return winner[np.r_[True, owner[winner[1:]] != owner[winner[:-1]]]]


def rank(owner, value, candidate, hit, n):
    """Count competitors above the best successful event, leaving absent observations at rank zero."""
    out = np.zeros(n, np.int32)
    require(np.all(candidate[hit]), "positive outside opportunity set")
    if hit.any():
        winner = _first(hit, value, owner)
        pick = np.zeros(n, np.int32)
        pick[owner[winner]] = winner
        rival = pick[owner]
        above = (value > value[rival]) | ((value == value[rival]) & (np.arange(len(value)) < rival))
        count = np.bincount(owner[candidate & above], minlength=n)
        active = owner[winner]
        out[active] = count[active] + 1
    return out


def _mass(z, owner, mask, n):
    """Stable logsumexp without assuming contiguity after filtering."""
    where = np.flatnonzero(mask)
    ids = owner[where]
    a = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    high = np.maximum.reduceat(z[where], a)
    values = np.exp(z[where] - np.repeat(high, np.diff(np.r_[a, len(ids)])))
    result = np.zeros(n)
    result[ids[a]] = high + np.log(np.add.reduceat(values, a))
    return result


def parent_metrics(h, axis, positive, scores):
    """Price all displacements. Only the diagnostic conditional read receives a target formula."""
    z = np.asarray(scores, dtype=np.float64)
    row, who, start, group = axis.row, axis.owner, axis.start, axis.donor
    n = len(axis.ptr) - 1
    require(
        z.shape == row.shape == positive.shape and positive.dtype == bool and np.isfinite(z).all(),
        "mispriced axis",
    )
    target = h["target"][row]
    observed = np.full(n, -1, np.int64)
    observed[who[positive]] = target[positive]
    correct = target == observed[who]
    require(positive.any() and correct[positive].all(), "ambiguous answer formula")
    top = np.maximum.reduceat(z, start)
    shift = h["shift"][row]
    best = z == top[group]
    best_id = np.minimum.reduceat(np.where(best, shift, np.iinfo(shift.dtype).max), start)
    winner = best & (shift == best_id[group])
    full = np.logical_or.reduceat(positive, start)
    one = np.logical_or.reduceat(positive & winner, start)
    all_parents = np.ones(len(top), bool)
    first = rank(who[start], top, all_parents, full, n)
    single = rank(who[start], top, all_parents, one, n)
    conditional = rank(who, z, correct, positive, n)
    ranks = np.column_stack((first, single, conditional))
    active = observed >= 0
    require(
        np.array_equal(first > 0, active)
        and np.array_equal(conditional > 0, active)
        and (ranks <= K).all()
        and np.all((single == 0) | (single >= first)),
        "invalid donor order",
    )
    total = _mass(z, who, np.ones(len(who), bool), n)
    formula = _mass(z, who, correct, n)
    right = _mass(z, who, positive, n)
    loss = np.column_stack((total - right, total - formula, formula - right))
    loss[~active] = 0
    require(
        loss.min() > -1e-9 and np.allclose(loss[:, 0], loss[:, 1] + loss[:, 2], rtol=0, atol=1e-9),
        "incoherent formula decomposition",
    )
    credit = np.divide(1.0, ranks, out=np.zeros(ranks.shape), where=ranks != 0)
    return ranks, np.column_stack((credit, loss))


def populations(h, y):
    _, source = donors.source.load(donors.EDGES)
    require(np.array_equal(np.sort(h["who"]), source["source"]), "foreign FIT sample")
    ids = np.searchsorted(source["source"], h["who"])
    require(np.array_equal(y["possible"], source["full"][ids, 0]), "mismatched support")
    match = np.isin(h["who"], source["matched"][:, 0])
    require(
        match.sum() == 1539 and not np.any(y["indexed"][match]) and y["indexed"].sum() == 1539,
        "changed matched sample",
    )
    return dict(unindexed=~y["indexed"], matched=match, omitted=y["indexed"])


def comparisons(names, pairs, family, values, depths=False):
    left, right = np.array([(names.index(a), names.index(b)) for a, b in pairs]).T
    delta = values[:, left] - values[:, right]
    original = delta.shape[1:]
    if depths:
        delta = delta.reshape(len(values), -1, 1)
    _, band = round_grade.intervals(family, delta, draws=4096)
    return dict(
        delta=delta.mean(axis=0).reshape(original).tolist(),
        simultaneous=band.reshape((*original, 2)).tolist(),
    )


def curves(ranks):
    return (ranks[..., None] > 0) & (ranks[..., None] <= LEVELS)


def compact(axis, positive):
    """After lock, skip deterministic zeroes while retaining every position of every covered owner."""
    group = np.flatnonzero(np.logical_or.reduceat(positive, axis.ptr[:-1]))
    use = mix.fit.segment(axis.ptr, group)
    count = np.diff(axis.ptr)[group]
    owner = np.repeat(np.arange(len(group), dtype=np.int32), count)
    donor = axis.donor[use]
    start = np.flatnonzero(np.r_[True, donor[1:] != donor[:-1]])
    index = np.repeat(np.arange(len(start), dtype=np.int32), np.diff(np.r_[start, len(use)]))
    return Axis(axis.row[use], np.r_[0, count.cumsum()], owner, start, index), group, use


def evaluate_parents(h, raw, axis, truth, held):
    a, covered, use = compact(axis, truth[axis.row])
    positive = truth[a.row]
    rows = (len(h["who"]), len(ARMS))
    ranks, vals = np.zeros((*rows, 3), np.int32), np.zeros((*rows, len(METRICS)))
    for j, name in enumerate(ARMS):
        z = raw[name][a.row] + h["evidence"][a.row, 1] if name in RAW else held[use, j - len(RAW)]
        ranks[covered, j], vals[covered, j] = parent_metrics(h, a, positive, z)
    return ranks, vals


def parent_report(h, raw, original, active, truth, held, doc, y, panels):
    earlier, _ = parent_metrics(
        h, original, truth[original.row], h["native"][original.row] + h["evidence"][original.row, 0]
    )
    ranks, values = evaluate_parents(h, raw, active, truth, held)
    covered = y["assigned"] >= 0
    require(np.all((ranks[:, :, 0] > 0) == covered[:, None]), "different binary coverage")
    require(np.array_equal(ranks[:, 0], ranks[:, ARMS.index("temperature")]), "temperature altered ranks")
    reports = {}
    for name, group in panels.items():
        row = covered & group
        reference = doc["stats"][name]
        control = curves(np.column_stack((earlier[group, 0], ranks[group, 0, 0]))).sum(0).T
        require(np.array_equal(control, np.asarray(reference["depths"])[:, :2]), "different 40475 retrieval")
        recall = curves(ranks[group, :, 0]).astype(np.float64)
        report = dict(
            owners=int(group.sum()),
            families=int(len(np.unique(y["family"][group]))),
            covered=int(row.sum()),
            controls=control.tolist(),
            depths=recall.sum(0).astype(int).tolist(),
            single=curves(ranks[group, :, 1]).sum(0).tolist(),
            conditional=curves(ranks[group, :, 2]).sum(0).tolist(),
            all_rr=values[group, :, :3].mean(0).tolist(),
            means=values[row].mean(0).tolist(),
            effects=comparisons(ARMS, PAIRS, y["family"][row], values[row]),
            depths_all=comparisons(ARMS, PAIRS, y["family"][group], recall, depths=True),
            all_rr_effects=comparisons(ARMS, PAIRS, y["family"][group], values[group, :, :3]),
        )
        reports[name] = report
    return reports, dict(ranks=ranks, values=values)


def graph_scores(q, axis, delta, scratch, archive):
    """Issue the intervention through frozen operators. Verify the 40683 controls at every graph."""
    _, op = mix.fit.load(mix.OPERATOR)
    _, ptr, sites = mix.placement.load(mix.SITE)
    starts = mix.axis(q, ptr)
    row = np.searchsorted(axis.row, q["row"])
    require(
        np.all(row < len(axis.row))
        and np.array_equal(axis.row[row], q["row"])
        and np.array_equal(axis.owner[row], q["owner"]),
        "foreign operation",
    )
    base = op["score"][mix.fit.law.ARMS.index("uniform")].astype(np.float64)
    del op
    # An additive change common to all operations for the same parent/displacement
    # leaves the competition between its own possible operators unchanged.
    logits = np.column_stack((q["reference"], base, base + delta[row, 0], base + delta[row, 1]))
    native, paired = (mix.placement.ARMS.index(s) for s in ("native", "paired"))
    pairs = np.array([[0, native], [1, paired], [2, paired], [3, paired]])
    n = len(q["ptr"]) - 1
    worst = 0.0
    path = scratch / "paired.f32"
    with path.open("xb") as stream:
        for i in range(0, n, 64):
            stop = min(n, i + 64)
            score, error = mix.novel_site.marginal(
                q["ptr"], q["offsets"], q["code"], q["boundary"], starts, i, stop, logits, sites, pairs
            )
            frozen = archive[q["boundary"][i] : q["boundary"][stop]]
            require(
                np.array_equal(score[:, 0], frozen[:, 0])
                and np.array_equal(score[:, 1], frozen[:, mix.PRIMARY]),
                "40683 reproduction failed",
            )
            worst = max(worst, error)
            np.ascontiguousarray(score[:, 2:]).tofile(stream)
    uniform = mix.physical.law.uniform(q["ptr"], q["offsets"], q["code"], q["boundary"], logits[:, 3].copy())
    require((uniform > 0).all() and np.isfinite(uniform).all(), "invalid uniform mass")
    np.log(uniform, out=uniform)
    with (scratch / "uniform.f64").open("xb") as stream:
        uniform.tofile(stream)
    return float(worst)


def archived(q, y, prices):
    receipt = read_receipt(mix.ROOT / "read.json", SITE_GRADE)
    require(
        receipt["issue"] == judge.ISSUE
        and receipt["targets"] == judge.TARGETS
        and receipt["reference"] == judge.REFERENCE
        and receipt["arms"] == [list(a) for a in judge.ARMS],
        "different graph control",
    )
    with np.load(checked(mix.ROOT / "values.npz", receipt["sha"]), allow_pickle=False) as f:
        old = f["values"][:, [0, mix.PRIMARY, -1]]
    primary = read_receipt(mix.fit.ROOT / "read.json", judge.REFERENCE)
    with np.load(checked(mix.fit.ROOT / "values.npz", primary["sha"]), allow_pickle=False) as f:
        uniform = f["values"][:, primary["arms"].index("uniform"), 1:5]
    require(np.array_equal(uniform, old[:, -1]), "40604 control drift")
    verify = judge.outcomes(q, y["assigned"], prices[:, : mix.PRIMARY + 1 : mix.PRIMARY])
    require(np.array_equal(verify, old[:, :2]), "40683 grade drift")
    return old


def graph_report(q, y, panels, paired, uniform, archive):
    old = archived(q, y, archive)
    added = judge.outcomes(q, y["assigned"], paired)
    flat = judge.outcomes(q, y["assigned"], uniform[:, None])
    values = np.concatenate((old[:, :2], added, old[:, 2:], flat), axis=1)
    reports = {}
    for key, mask in panels.items():
        active = mask & (y["assigned"] >= 0)
        report = dict(
            owners=int(mask.sum()),
            covered=int(active.sum()),
            means=values[active].mean(0).tolist(),
            totals=values[active].sum(0).tolist(),
            all_rr=values[mask, :, 1].mean(0).tolist(),
            effects=comparisons(GRAPH, GRAPH_PAIRS, y["family"][active], values[active]),
            all_rr_effects=comparisons(GRAPH, GRAPH_PAIRS, y["family"][mask], values[mask, :, 1:2]),
        )
        reports[key] = report
    return reports, values


def contract(raw_pin, issue):
    return dict(
        role="fit",
        allow_evaluation=False,
        allow_promotion=False,
        offers=donors.PIN,
        original=donors.EDGES,
        labels=mix.fit.labels.LABEL,
        opportunities=judge.TARGETS,
        physical=mix.PHYSICAL,
        operator=mix.OPERATOR,
        sites=mix.SITE,
        reference=judge.ISSUE,
        grade=SITE_GRADE,
        prior_grade=judge.REFERENCE,
        treatment=raw_pin,
        issuer=io.digest(issue.__file__),
        judge=io.digest(__file__),
        dependencies={
            module.__name__: io.digest(module.__file__)
            for module in (judge, mix, round_grade, mix.novel_site, mix.fit, mix.physical.law)
        },
        parent=list(ARMS),
        graph=list(GRAPH),
        levels=LEVELS.tolist(),
        precision=L2,
        parent_pairs=[list(p) for p in PAIRS],
        graph_pairs=[list(p) for p in GRAPH_PAIRS],
        graph_metrics=list(judge.ENDPOINTS),
        parent_metrics=list(METRICS),
    )


def layout():
    require(mix.physical.PARENTS == donors.PIN and donors.offers.K == 512, "different roster")
    _, h = donors.offers.load(donors.PIN, role="fit")
    skel = donors.offers.catalogue._read("skel")
    earlier, active = (axes(h, arm, skel) for arm in (0, 1))
    require(
        len(h["who"]) == 3329
        and len(h["native"]) == 2051173
        and len(active.row) == 1713482
        and len(earlier.row) == 1723156,
        "unexpected population",
    )
    return h, earlier, active


def lock(root, binding, h, a, raw, labels, y, q, archive):
    row = a.row
    native = h["native"][row]
    features = np.column_stack(
        (native + h["evidence"][row, 1], raw["transport"][row].astype(np.float64) - native)
    )
    start = perf_counter()
    held, report = crossfit(h, a, features, y, labels[row])
    timing = perf_counter() - start
    root.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        path = Path(tmp)
        np.save(path / "held.npy", held, allow_pickle=False)
        delta = np.column_stack((features[:, 1], held[:, 1] - held[:, 0]))
        worst = graph_scores(q, a, delta, path, archive)
        graph_time = perf_counter() - start - timing
        receipt = dict(
            binding=binding,
            owners=io.sha(h["who"]),
            eligible=io.sha(row),
            layout=io.sha(q["global_id"]),
            folds=report,
            worst=worst,
            fit_s=timing,
            graph_s=graph_time,
            files={p.name: io.digest(p) for p in path.iterdir()},
        )
        io.stamp(path / "lock.json", receipt)
        pin = io.digest(path / "lock.json")
        require(not root.exists(), "prior locked grade")
        path.rename(root)
    return pin


def locked(root, pin, binding, h, a, q):
    receipt = read_receipt(root / "lock.json", pin)
    require(
        receipt["binding"] == binding
        and receipt["owners"] == io.sha(h["who"])
        and receipt["eligible"] == io.sha(a.row)
        and receipt["layout"] == io.sha(q["global_id"]),
        "changed graph or owner order",
    )

    def check(name):
        return checked(root / name, receipt["files"][name])

    held = np.load(check("held.npy"), mmap_mode="r", allow_pickle=False)
    paired = np.memmap(check("paired.f32"), dtype="<f4", mode="r").reshape(-1, 2)
    uniform = np.memmap(check("uniform.f64"), dtype="<f8", mode="r")
    require(
        held.shape == (len(a.row), 2)
        and held.dtype == np.float64
        and len(paired) == len(uniform) == len(q["global_id"]),
        "incomplete intervention",
    )
    return held, paired, uniform


def run(raw_pin, existing):
    from scripts.discovery import inverse_edit_issue as issue

    started = perf_counter()
    binding = contract(raw_pin, issue)
    raw, _ = issue.load(raw_pin)
    h, earlier, active = layout()
    attached(h, raw)
    _, q = mix.physical.load(mix.PHYSICAL)
    _, archive = mix.load(judge.ISSUE)
    require(len(q["global_id"]) == 15315024 and len(q["row"]) == 1952157, "unexpected graph count")
    print("Signed FIT inputs", len(active.row), len(q["row"]), perf_counter() - started, flush=True)
    doc, truth = donors.load(mix.fit.labels.LABEL)
    _, y = mix.fit.labels.load(judge.TARGETS)
    labels = truth["labels"]
    pin = existing or lock(ROOT, binding, h, active, raw, labels, y, q, archive)
    held, paired, uniform = locked(ROOT, pin, binding, h, active, q)
    print("Locked", pin, perf_counter() - started, flush=True)
    panels = populations(h, y)
    parents, by_owner = parent_report(h, raw, earlier, active, labels, held, doc, y, panels)
    graph, gv = graph_report(q, y, panels, paired, uniform, archive)
    result = ROOT / "values.npz"
    with result.open("xb") as f:
        np.savez(f, **by_owner, graph=gv)
    return dict(
        lock=pin,
        binding=binding,
        parent=parents,
        graph=graph,
        values=io.digest(result),
        total_s=perf_counter() - started,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--issue", required=True)
    parser.add_argument("--lock")
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = run(args.issue, args.lock)
    report.update(process=usage.process(), scope=scope.report())
    io.stamp(ROOT / "grade.json", report)
    for cohort, stats in report["parent"].items():
        print(cohort, stats["owners"], stats["covered"], stats["depths"])
        print("covered", METRICS, np.round(stats["means"], 6))
        print("graphs", GRAPH, np.round(report["graph"][cohort]["means"], 6))
    print(report["total_s"], report["process"], report["scope"])
