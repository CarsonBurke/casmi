"""Measured same-formula exchange on frozen TRAIN inverse scores.

The population is finalized before opening the model tapes. Each query keeps
its entire original scan bundle. No model evaluation or new fingerprint pass.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from casmi import metric, usage
from scripts.discovery import isomer_grade as judge
from scripts.discovery import isomer_grade_control as prior
from scripts.discovery import isomer_grade_issue as issued
from scripts.discovery import panel_nested, panel_spectra
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_isomer_exchange_20261211")
GRADE = "d2df5e3798642d4b6be823bfaa7a940ef6b832fddf7d7bb71ad09a372196cd14"
ENERGY = "fbbcc183156de9f03ef7c6b202fc84006d0870fdd83fc302295f72a44c39dc9c"
ARMS = ("bits", "joint", "catalogue", "contrast")
LOW, HIGH = prior.THRESHOLDS


@dataclass(frozen=True)
class Acquisitions:
    scans: np.ndarray
    instrument: np.ndarray
    exact: np.ndarray
    protocols: list[frozenset]
    timstof: np.ndarray


def signatures(owner, n, metadata, ce):
    """Compare multisets of complete scan protocols, retaining multiplicity."""
    require(len(owner) == len(metadata) == len(ce) and np.isfinite(ce[~np.isnan(ce)]).all(), "invalid scans")
    raw = [[] for _ in range(n)]
    for i, args, row in zip(owner, metadata, ce, strict=True):
        lib, domain, resolution, mode, adduct = args
        known = lib != "unknown" and domain not in ("unknown", "other") and adduct >= 0
        energy = tuple(float(e) for e in row if np.isfinite(e))
        raw[i].append((args if known else None, energy if energy and min(energy) > 0 else None))
    scans = np.bincount(owner, minlength=n)
    require(len(scans) == n and (scans > 0).all(), "owner without scans")
    instrument = np.full(n, -1)
    exact = np.full(n, -1)
    protocols = []
    timstof = np.zeros(n, bool)
    hardware, full = {}, {}
    for i, bundle in enumerate(raw):
        supported = [(a, b) for a, b in bundle if a is not None and b is not None]
        protocols.append(frozenset(supported))
        if all(a is not None for a, _ in bundle):
            key = tuple(sorted(a for a, _ in bundle))
            instrument[i] = hardware.setdefault(key, len(hardware))
            timstof[i] = all(a[1] == "timstof" for a in key)
        if len(supported) == len(bundle):
            exact[i] = full.setdefault(tuple(sorted(supported)), len(full))
    return Acquisitions(scans, instrument, exact, protocols, timstof)


def measurements(owners):
    """Only physical receiver rows, using the common corpus/library acquisition map."""
    role = panel_nested.Plan()
    require(role.sha256 == data.PLAN, "changed TRAIN roles")
    rows = role.rows(0)
    sources = panel_spectra.observed_sources()
    allow = panel_spectra.allowed.Allowlist()
    allow.require_pairs(*rows.T, **sources)
    path = panel_spectra.LIBRARY / "ce.npy"
    require(data.digest(path) == ENERGY, "changed energy metadata")
    frame = (
        pl.scan_parquet(panel_spectra.CORPUS / "meta.parquet")
        .with_row_index("scan")
        .filter(pl.col("scan").is_in(pl.Series(rows[:, 0]).implode()))
        .select("scan", "mol_id", "lib", "domain", "high_res", "mode", "adduct_id")
        .collect()
        .sort("scan")
    )
    scan, mol = (frame[k].to_numpy() for k in ("scan", "mol_id"))
    allow.require_pairs(scan, mol, **sources)
    require(
        np.array_equal(scan, rows[:, 0])
        and np.array_equal(mol, rows[:, 1])
        and np.array_equal(np.unique(mol), owners)
        and not any(frame.null_count().row(0)),
        "changed receiver identities",
    )
    ce = np.load(path, mmap_mode="r", allow_pickle=False)[scan]
    physical = np.load(panel_spectra.CORPUS / "ce.npy", mmap_mode="r", allow_pickle=False)[scan]
    require(np.array_equal(ce, physical, equal_nan=True), "different energies")
    observed = signatures(np.searchsorted(owners, mol), len(owners), frame.drop("scan", "mol_id").rows(), ce)
    return observed, dict(**sources, plan=role.sha256, scans=len(rows), pairs=data.sha(rows), energy=ENERGY)


def pairs(group, answers):
    """One row per unordered pair. No ranking or similarity filter."""
    order = np.argsort(group, kind="stable")
    cuts = np.r_[0, np.bincount(group).cumsum()]
    require(len(np.unique(answers[answers >= 0])) == (answers >= 0).sum(), "repeated answer")
    blocks = []
    for start, end in zip(cuts[:-1], cuts[1:], strict=True):
        if end - start >= 2:
            ix = np.triu_indices(end - start, 1)
            blocks.append(order[start:end][np.stack(ix)])
    left, right = np.hstack(blocks)
    found = (answers[left] >= 0).astype(int) + (answers[right] >= 0)
    require((left < right).all() and (group[left] == group[right]).all(), "wrong pairing")
    return left[found == 2], right[found == 2], np.bincount(found, minlength=3)


def slots(c, row, key):
    position = c.answers[key] - c.layout.starts[row]
    require(((position >= 0) & (position < np.diff(c.layout.scores)[row])).all(), "wrong formula")
    return c.layout.scores[row] + position


def similarities(edges, row, address):
    """Only similarities ≥.65 are retained. Lower values use -1."""
    i = np.searchsorted(edges.slot, address)
    hit = (i < len(edges.slot)) & (edges.slot[np.minimum(i, len(edges.slot) - 1)] == address)
    result = np.full(len(row), -1.0)
    require((edges.owner[i[hit]] == row[hit]).all(), "shifted similarity lookup")
    result[hit] = edges.value[i[hit]]
    return result


@dataclass(frozen=True)
class Roster:
    a: np.ndarray
    b: np.ndarray
    similarity: np.ndarray
    matched: np.ndarray
    instrument: np.ndarray
    shared: np.ndarray
    sizes: np.ndarray
    timstof: np.ndarray

    def strata(self):
        for label, use in (
            ("all", np.ones(len(self.a), bool)),
            ("close", self.similarity >= LOW),
            ("very_close", self.similarity >= HIGH),
        ):
            yield label, use
            yield label + "_complete", use & self.matched
            yield label + "_instrument", use & self.instrument
            yield label + "_any_scan", use & self.shared
            yield label + "_equal_scans", use & (self.sizes == 0)
            yield label + "_complete_timstof", use & self.matched & self.timstof
            yield label + "_complete_else", use & self.matched & ~self.timstof


def roster(c, obs):
    a, b, counts = pairs(c.bank.group, c.answers)
    left = similarities(c.edges, a, slots(c, a, b))
    right = similarities(c.edges, b, slots(c, b, a))
    require(np.array_equal(left, right), "asymmetric close edges")
    instrument = (obs.instrument[a] >= 0) & (obs.instrument[a] == obs.instrument[b])
    exact = (obs.exact[a] >= 0) & (obs.exact[a] == obs.exact[b])
    shared = np.fromiter(
        (not obs.protocols[i].isdisjoint(obs.protocols[j]) for i, j in zip(a, b, strict=True)), bool
    )
    require((~exact | (instrument & shared)).all(), "invalid condition nesting")
    pairs_ = Roster(
        a, b, left, exact, instrument, shared, obs.scans[a] - obs.scans[b], obs.timstof[a] & obs.timstof[b]
    )
    nearest = {}
    for key, threshold in (("close", LOW), ("very_close", HIGH)):
        near = left >= threshold
        to_a = near & (left == c.edges.best[a])
        to_b = near & (left == c.edges.best[b])
        nearest[key] = dict(
            owners=int((c.edges.best >= threshold).sum()),
            measured=len(np.unique(np.r_[a[to_a], b[to_b]])),
            complete=len(np.unique(np.r_[a[to_a & exact], b[to_b & exact]])),
            mutual_pairs=int((to_a & to_b).sum()),
        )
    return pairs_, dict(
        owners=len(c.answers),
        missing=int((c.answers < 0).sum()),
        all_pairs=int(counts.sum()),
        supported_pairs=int(counts[2]),
        one_missing=int(counts[1]),
        both_missing=int(counts[0]),
        nearest=nearest,
        endpoints=[data.sha(a), data.sha(b)],
        thresholded_similarity=data.sha(left),
        strata={k: [int(use.sum()), data.sha(use)] for k, use in pairs_.strata()},
    )


def component_labels(families):
    """Dependence can pass from one pair to another via either endpoint."""
    _, nodes = np.unique(families, return_inverse=True)
    nodes = nodes.reshape(families.shape)
    graph = coo_matrix((np.ones(len(nodes)), nodes.T), shape=(nodes.max() + 1,) * 2)
    _, label = connected_components(graph, directed=False)
    return label[nodes[:, 0]]


def independent(families):
    """Fixed permutation independent of accuracy and molecule identity order."""
    seen = set()
    keep = []
    for k in np.random.default_rng(37807).permutation(len(families)):
        i, j = families[k]
        if i not in seen and j not in seen:
            seen.update((i, j))
            keep.append(k)
    return np.asarray(keep, int)


def credit(u, v):
    total = u + v
    return (total > 0) + 0.5 * (total == 0)


@dataclass(frozen=True)
class Margins:
    u: np.ndarray
    v: np.ndarray
    tolerant: np.ndarray
    preference: np.ndarray
    matched_preference: np.ndarray


def donor_preference(c, scores, a, b, condition=None):
    """Mean A−B on other observations in the formula. O(number of owner pairs)."""
    covered = np.flatnonzero(c.answers >= 0)
    group = c.bank.group[covered]
    size = np.bincount(c.bank.group)[group]
    dest = np.repeat(covered, size)
    start = c.layout.query_off[group]
    source = c.layout.order[np.arange(len(dest)) + np.repeat(start - (np.cumsum(size) - size), size)]
    use = np.ones(len(dest), bool)
    eligible = np.ones(len(a), bool)
    if condition is not None:
        use = (condition[source] >= 0) & (condition[source] == condition[dest])
        eligible = (condition[a] >= 0) & (condition[a] == condition[b])
    n = len(c.answers)
    count = np.bincount(dest[use], minlength=n)
    totals = np.bincount(dest[use], weights=scores[slots(c, source[use], dest[use])], minlength=n)
    valid = eligible & (count[a] > 2)
    require(np.array_equal(count[a[eligible]], count[b[eligible]]), "donor groups differ")
    out = np.full(len(a), np.nan)
    i, j = a[valid], b[valid]
    at_i = totals[i] - scores[slots(c, i, i)] - scores[slots(c, j, i)]
    at_j = totals[j] - scores[slots(c, i, j)] - scores[slots(c, j, j)]
    out[valid] = (at_i - at_j) / (count[i] - 2)
    return out


def margins(c, pairs_, instrument, scores):
    a, b = pairs_.a, pairs_.b
    aa, ab, bb, ba = (scores[slots(c, i, j)].astype(float) for i, j in ((a, a), (a, b), (b, b), (b, a)))
    require(np.isfinite([aa, ab, bb, ba]).all(), "nonfinite pair score")
    high1, tie1 = metric.place(ab, aa)
    high2, tie2 = metric.place(ba, bb)
    return Margins(
        aa - ab,
        bb - ba,
        ~(high1 | tie1 | high2 | tie2),
        donor_preference(c, scores, a, b),
        donor_preference(c, scores, a, b, instrument),
    )


def first_support(c, p, scores, grading):
    """Coverage only. An observed error may be a scored peer in the other direction."""
    path = prior.ROOT / "grade" / "order.i32"
    require(not path.is_symlink() and data.digest(path) == grading["order"], "wrong top choices")
    order = np.fromfile(path, dtype="<i4").reshape(2, len(c.answers), metric.MAX_RANK)[0, :, 0]
    ids = np.flatnonzero(c.answers >= 0)
    top = order - c.bank.rep_start[c.bank.group]
    require(((top >= 0) & (top < np.diff(c.layout.scores))).all(), "choice outside group")
    address = c.layout.scores[:-1] + top
    true = slots(c, ids, ids)
    wrong = np.zeros(len(c.answers), bool)
    wrong[ids] = metric.place(scores[address[ids]], scores[true])[0]
    a, b = p.a, p.b
    same = (wrong[a] & (address[a] == slots(c, a, b))).astype(int) + (
        wrong[b] & (address[b] == slots(c, b, a))
    )
    top_sim = similarities(c.edges, ids, address[ids])
    return dict(
        strict_errors=int(wrong.sum()),
        strict_close=int((wrong[ids] & (top_sim >= LOW)).sum()),
        strict_very_close=int((wrong[ids] & (top_sim >= HIGH)).sum()),
        with_measured_peer={k: int(same[use].sum()) for k, use in p.strata()},
    )


def leave_out(u, v, d):
    live = np.isfinite(d)
    if not live.any():
        return dict(pairs=0)
    u, v, d = u[live], v[live], d[live]
    changed_u = u - d
    changed_v = v + d
    require(np.allclose(changed_u + changed_v, u + v, rtol=0, atol=1.0e-12), "changed assignment")
    baseline = (u > 0) & (v > 0)
    changed = (changed_u > 0) & (changed_v > 0)
    same = (u * v < 0) & (d != 0)
    return dict(
        pairs=int(live.sum()),
        both=float(baseline.mean()),
        centered=float(changed.mean()),
        gained=int((~baseline & changed).sum()),
        lost=int((baseline & ~changed).sum()),
        directional=float(0.5 * ((changed_u > 0).mean() + (changed_v > 0).mean())),
        same_with_preference=int(same.sum()),
        agrees=int((same & (u * d > 0)).sum()),
    )


def report(c, p, use, models):
    if not use.any():
        return dict(pairs=0)
    owners = np.column_stack((p.a[use], p.b[use]))
    family = c.family[owners]
    comp = component_labels(family)
    counts = np.bincount(comp)
    effective = len(comp) ** 2 / float(counts @ counts)
    disjoint = independent(family)
    _, formula = np.unique(c.bank.group[owners[:, 0]], return_inverse=True)
    size = np.bincount(formula)
    detail = dict(
        pairs=len(owners),
        owners=len(np.unique(owners)),
        families=len(np.unique(family)),
        formulas=len(size),
        components=len(counts),
        effective=effective,
        largest=float(counts.max() / len(comp)),
        disjoint=len(disjoint),
    )
    means, rows = {}, {}
    for name, value in models.items():
        u, v = value.u[use], value.v[use]
        assigned = credit(u, v)
        both = ((u > 0) & (v > 0)).astype(float)
        same = u * v < 0
        unequal = (p.sizes[use] != 0) & (u != v)
        rows[name] = dict(
            assigned=float(assigned.mean()),
            both=float(both.mean()),
            both_tolerant=float(value.tolerant[use].mean()),
            directional=float(((u > 0).mean() + (v > 0).mean()) / 2),
            assignment_ties=int(((u + v) == 0).sum()),
            ties=int(((u == 0) | (v == 0)).sum()),
            same=int(same.sum()),
            positive_same=int((same & (assigned == 1)).sum()),
            wrong_both=int(((u < 0) & (v < 0)).sum()),
            exchange_median=float(np.median((u + v) / 2)),
            intercept_mean=float(np.abs((u - v) / 2).mean()),
            unequal_scans=int(unequal.sum()),
            prefers_more_scans=int((((u - v) * p.sizes[use] > 0) & unequal).sum()),
            formula_equal=[float((np.bincount(formula, weights=x) / size).mean()) for x in (assigned, both)],
            disjoint=[float(x[disjoint].mean()) for x in (assigned, both)],
            privileged=leave_out(u, v, value.preference[use]),
            privileged_matching=leave_out(u, v, value.matched_preference[use]),
        )
        means[name] = np.column_stack((assigned, both))
    detail["models"] = rows
    delta = {
        "catalogue_assignment": means["catalogue"][:, 0],
        "catalogue_both": means["catalogue"][:, 1],
        "catalogue_gap": means["catalogue"][:, 0] - means["catalogue"][:, 1],
        "assignment_vs_joint": means["catalogue"][:, 0] - means["joint"][:, 0],
        "both_vs_joint": means["catalogue"][:, 1] - means["joint"][:, 1],
    }
    if effective >= 20:
        bands = judge.bootstrap(comp, np.column_stack(list(delta.values())))
        detail["bootstrap95"] = dict(zip(delta, bands.tolist(), strict=True))
    return detail


def main():
    require(not ROOT.exists() and not ROOT.is_symlink(), "already measured")
    with usage.Scope() as scope:
        c = prior.prepare(judge.CONTROL)
        acquisition, metadata = measurements(c.bank.owners)
        p, census = roster(c, acquisition)
        print("Fixed", census["supported_pairs"], census["strata"]["close"][0], flush=True)
        # Authenticate the old grade only after all pair memberships are fixed.
        grading = prior.entry(prior.ROOT / "grade" / "grade.json", GRADE)
        require(
            tuple(prior.stream.refit.ARMS) + issued.ARMS == ARMS and grading["controls"] == judge.CONTROL,
            "unexpected model order or population",
        )
        bank, layout, old = prior.grade.tape(prior.SCORE)
        require(
            bank.sha256 == c.bank.sha256 and np.array_equal(layout.scores, c.layout.scores),
            "old catalogue changed",
        )
        outcomes = {arm: margins(c, p, acquisition.instrument, old[j]) for j, arm in enumerate(ARMS[:2])}
        prior.stream.release_pages(old)
        del old
        current = issued.tape(grading["issued"], grading["fit"])
        for j, arm in enumerate(ARMS[2:]):
            outcomes[arm] = margins(c, p, acquisition.instrument, current[j])
        errors = first_support(c, p, current[0], grading)
        prior.stream.release_pages(current)
        del current
        cells = {label: report(c, p, use, outcomes) for label, use in p.strata()}
        issued.stream.open_bank(c.bank.sha256)
    result = dict(
        metadata=metadata,
        control=judge.CONTROL,
        old=prior.SCORE,
        grade=GRADE,
        issued=grading["issued"],
        script=data.digest(__file__),
        bootstrap_draws=judge.DRAWS,
        allow_promotion=False,
        census=census,
        error_support=errors,
        cells=cells,
        scope=scope.report(),
        process=usage.process(),
    )
    report_bytes = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    ROOT.mkdir()
    path = ROOT / "report.json"
    with path.open("xb") as stream:
        stream.write(report_bytes)
    print("Measured", data.digest(path), result["process"])


if __name__ == "__main__":
    main()
