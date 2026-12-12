"""Raw receiver ambiguity of measured rivals under matched acquisition conditions."""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations, product
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import njit, set_num_threads

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import analog_memory_exact as entropy
from scripts.discovery import analog_memory_inputs as inputs
from scripts.discovery import context_grade as grade
from scripts.discovery import isomer_exchange as exchange
from scripts.discovery import panel_spectra, transfer_prior
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "63dc62428db5d1a9211889dfd114c754eced44712025d027cc46f7b6605e49a4"


def reciprocal(sid, target):
    """Return candidate positions for both directions exactly once per pair."""
    n, k = sid.shape
    active = np.flatnonzero(target < k)
    truth = sid[active, target[active]]
    require(len(truth) > 0 and truth.min() >= 0 and len(np.unique(truth)) == len(truth), "invalid keys")
    order = np.argsort(truth)
    keys = truth[order]
    at = np.minimum(np.searchsorted(keys, sid), len(keys) - 1)
    rows, columns = np.nonzero((keys[at] == sid) & (target[:, None] < k) & (target[:, None] != np.arange(k)))
    other = active[order[at[rows, columns]]]
    edges = rows * n + other
    require(len(np.unique(edges)) == len(edges) and np.all(rows != other), "invalid directed edge")
    ix = np.argsort(edges)
    take = np.flatnonzero((rows < other) & np.isin(other * n + rows, edges, kind="sort"))
    back = ix[np.searchsorted(edges[ix], other[take] * n + rows[take])]
    return np.column_stack((rows[take], other[take])), np.column_stack((columns[take], columns[back]))


def roster():
    receipt = json.loads(grade.old.rel_issue._read(grade.ROOT / "receiver" / "grade.json", PIN, 4 << 20))
    require(
        receipt["reference"] == grade.alias.PINS["receiver"]
        and receipt["evaluator"] == data.digest(grade.__file__),
        "different grade",
    )
    ref = grade.reference("receiver")
    menu = grade.old.rel_issue.load_receiver()
    labels = grade.old.rel_issue_grade.attach(menu)
    target = labels.target
    public = transfer_prior.load("receiver")
    require(
        labels.sha256 == receipt["labels"] and public.menu == menu.sha256 == receipt["menu"],
        "changed menu, public evidence or targets",
    )
    rows, cols = reciprocal(menu.sid, target)
    require(
        len(rows) == 1738 and np.all(menu.bits.bank.group[rows[:, 0]] == menu.bits.bank.group[rows[:, 1]]),
        "different pair cohort",
    )
    values = public.values[rows, target[rows]]
    require(np.array_equal(values[:, ::-1], public.values[rows, cols]), "query-dependent static fields")
    nature = values[:, :, [public.names.index(x) for x in ("in_coconut", "in_lotus")]].any((1, 2))
    bridge, sites = grade.alias.physical("receiver")
    w = grade.witnesses("receiver", bridge, sites, target, ref)
    exact = np.isin(rows * menu.sid.shape[1] + cols, w.right[w.masks["exact"]])
    same = np.isin(rows * menu.sid.shape[1] + cols, w.right)
    return SimpleNamespace(
        owners=menu.owners,
        rows=rows,
        cols=cols,
        nature=nature,
        exact=exact,
        same=same,
        family=labels.family[rows],
        native=menu.scores,
        target=target,
        receipt=receipt,
        alias_population=int(w.masks["exact"].sum()),
    )


def groups(owner, n, meta, ce):
    """Index exactly the known protocols of the earlier complete-bundle comparison."""
    obs = exchange.signatures(owner, n, meta, ce)
    protocol = [{} for _ in range(n)]
    for scan, (i, fields, energies) in enumerate(zip(owner, meta, ce, strict=True)):
        key = (fields, tuple(map(float, energies[np.isfinite(energies)])))
        if key in obs.protocols[i]:
            protocol[i].setdefault(key, []).append(scan)
    return obs, protocol


def paired_scans(protocol, rows):
    """Expand only within-protocol comparisons and count repetitions within each owner."""
    across, repeated, index, library = [], [], [], []
    for i, (a, b) in enumerate(rows):
        for key in sorted(protocol[a].keys() & protocol[b].keys()):
            left, right = protocol[a][key], protocol[b][key]
            j = len(index)
            index.append(i)
            library.append(key[0][0])
            across.extend((j, x, y) for x, y in product(left, right))
            repeated.extend((j, x, y) for scans in (left, right) for x, y in combinations(scans, 2))

    def table(seq):
        return np.asarray(seq, np.int64).reshape(-1, 3)

    return np.asarray(index, int), np.asarray(library, str), table(across), table(repeated)


def observations(pool):
    raw = inputs.Raw.from_role("receiver", pool.owners)
    # Physical row order, owner correspondence and metadata bytes are checked by Raw.
    frame = (
        pl.scan_parquet(panel_spectra.CORPUS / "meta.parquet")
        .with_row_index("scan")
        .filter(pl.col("scan").is_in(pl.Series(raw.scans).implode()))
        .select("scan", "mol_id", "lib", "domain", "high_res", "mode", "adduct_id")
        .collect()
        .sort("mol_id", "scan")
    )
    owner = np.repeat(np.arange(len(pool.owners)), np.diff(raw.starts))
    require(
        len(frame) == 106004
        and np.array_equal(raw.scans, frame["scan"].to_numpy())
        and np.array_equal(pool.owners[owner], frame["mol_id"].to_numpy())
        and not any(frame.null_count().row(0)),
        "different physical axes",
    )
    path = panel_spectra.LIBRARY / "ce.npy"
    require(data.digest(path) == exchange.ENERGY, "different energy inputs")
    ce = np.load(path, mmap_mode="r", allow_pickle=False)[raw.scans]
    equal = np.load(panel_spectra.CORPUS / "ce.npy", mmap_mode="r", allow_pickle=False)[raw.scans]
    require(np.array_equal(ce, equal, equal_nan=True), "misidentified energy")
    obs, protocol = groups(owner, len(pool.owners), frame.drop("scan", "mol_id").rows(), ce)
    bundle, library, across, repeats = paired_scans(protocol, pool.rows)
    a, b = pool.rows.T
    matched = (obs.exact[a] >= 0) & (obs.exact[a] == obs.exact[b])
    any_scan = np.bincount(bundle, minlength=len(a)) > 0
    gnps = np.bincount(bundle[np.char.find(np.char.lower(library), "gnps") >= 0], minlength=len(a)) > 0
    require(np.all(any_scan | ~matched), "complete bundle without shared acquisition")
    return SimpleNamespace(
        raw=raw,
        bundle=bundle,
        library=library,
        across=across,
        repeats=repeats,
        matched=matched,
        any_scan=any_scan,
        gnps=gnps,
    )


def populations(pool, obs):
    kinds = dict(
        all=np.ones(len(pool.rows), bool),
        shared=obs.any_scan,
        complete=obs.matched,
        shared_gnps=obs.gnps,
        complete_gnps=obs.matched & obs.gnps,
        shared_np=pool.nature & obs.any_scan,
        complete_np=pool.nature & obs.matched,
    )
    for key, mask in (("shared", obs.any_scan), ("complete", obs.matched)):
        kinds[key + "_same"] = mask & pool.same.any(1)
        kinds[key + "_exact"] = mask & pool.exact.any(1)
        kinds[key + "_distinct"] = mask & ~pool.same.any(1)
    return kinds


def census(pool, obs):
    result = dict(
        pair_sha=data.sha(np.c_[pool.rows, pool.cols]),
        matched_sha=data.sha(obs.matched),
        bundles=len(obs.bundle),
        cross_comparisons=len(obs.across),
        repeat_comparisons=len(obs.repeats),
        sources=dict(Counter(obs.library.tolist())),
        exact_alias_population=pool.alias_population,
        groups={},
    )
    for key, mask in populations(pool, obs).items():
        exact, same = pool.exact[mask], pool.same[mask]
        result["groups"][key] = dict(
            pairs=int(mask.sum()),
            any_alias=int(exact.any(1).sum()),
            full_directions=int(exact.sum()),
            either_coverage=int(same.any(1).sum()),
        )
    return result


@njit(cache=True)
def compare(prepared, rows):
    off, end = prepared[0], prepared[2]
    out = np.empty((len(rows), 3), np.float64)
    for i in range(len(rows)):
        a, b = rows[i, 1], rows[i, 2]
        full, part, _ = entropy.compare(prepared, a, prepared, b)
        number = min(end[a] - off[a], end[b] - off[b])
        out[i, 0] = full
        out[i, 1] = part if number else np.nan
        out[i, 2] = part if number >= 4 else np.nan
    return out


def profile(obs):
    index = np.linspace(0, len(obs.across) - 1, min(256, len(obs.across))).astype(int)
    rows = obs.across[index]
    selected = np.zeros(len(obs.raw.scans), bool)
    selected[rows[:, 1:]] = True
    begin = perf_counter()
    prepared = entropy.prepare(obs.raw, selected)
    bound = perf_counter()
    compare(prepared, rows)
    return dict(
        prepare=bound - begin, compare=perf_counter() - bound, selected=int(selected.sum()), rows=len(rows)
    )


PAIR_SHA = "e7ca768b8097ec73cd89a89621693c8e087680e9278de7c4975f7ae82063c744"
MATCH_SHA = "22cab60c80668cf7c88808764421a8ef90a6220aaa723294663a68fb80e93583"


def average(ids, quantity, n):
    """Arithmetic mean over known observations, retaining unavailable coordinates."""
    available = np.isfinite(quantity)
    total = np.bincount(ids[available], quantity[available], minlength=n)
    count = np.bincount(ids[available], minlength=n)
    return np.divide(total, count, where=count > 0, out=np.full(n, np.nan))


def paired_average(bundle, across, values, n):
    """Each acquisition protocol gets one vote, even after repeated scans."""
    by_protocol = average(across[:, 0], values, len(bundle))
    return average(bundle, by_protocol, n), by_protocol


def summarize(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    return dict(
        n=len(x),
        quantiles=np.quantile(x, [0.10, 0.25, 0.50, 0.75, 0.90]).tolist(),
        mean=float(x.mean()),
        low=int((x < 0.50).sum()),
        high=int((x >= 0.80).sum()),
        mirror=int((x >= 0.95).sum()),
    )


def readings(obs, n):
    selected = np.zeros(len(obs.raw.scans), bool)
    selected[obs.across[:, 1:]] = True
    t0 = perf_counter()
    prepared = entropy.prepare(obs.raw, selected)
    t1 = perf_counter()
    cross = compare(prepared, obs.across)
    within = compare(prepared, obs.repeats)
    t2 = perf_counter()
    by_name = {}
    for key, column in (("full", 0), ("fragment", 1), ("four", 2)):
        by_name[key], by_protocol = paired_average(obs.bundle, obs.across, cross[:, column], n)
        if key == "fragment":
            repeated = by_protocol
    report = dict(selected=int(selected.sum()), preparation_s=t1 - t0, comparison_s=t2 - t1)
    for name, mask in (
        ("any_repeats", np.ones(len(within), bool)),
        ("nonmirror_repeats", np.nanmax(within[:, :2], axis=1) < 0.99),
    ):
        by_protocol = average(obs.repeats[:, 0], np.where(mask, within[:, 1], np.nan), len(obs.bundle))
        valid = np.isfinite(by_protocol) & np.isfinite(repeated)
        within_pair = average(obs.bundle, np.where(valid, by_protocol, np.nan), n)
        across_pair = average(obs.bundle, np.where(valid, repeated, np.nan), n)
        have = np.isfinite(within_pair)
        report[name] = dict(
            protocols=int(valid.sum()),
            within=summarize(within_pair),
            across=summarize(across_pair),
            gap=summarize(within_pair - across_pair),
            positive=int(np.sum(within_pair[have] > across_pair[have])),
        )
    return report, by_name


def margins(pool):
    from scripts.discovery import context_issue

    receipt = pool.receipt
    role = "receiver"
    ref = grade.reference(role)
    require(
        data.digest(context_issue.__file__) == receipt["sources"][context_issue.__name__],
        "changed decision source",
    )
    tape = context_issue.load(receipt["issue"], receipt["fit"], role)
    past = grade.cleavage_issue.load(ref["issue"], ref["fit"], role)
    base = grade.old.cleavage_base.load(role)
    require(
        tape.menu == past.menu == base.menu == receipt["menu"] and base.sha256 == receipt["offsets"],
        "different scores",
    )
    z = dict(transfer=base.transfer, structure=pool.native)
    for key, origin in (
        ("paired", past),
        ("root", tape),
        ("donor", tape),
        ("context", tape),
        ("conditional", tape),
        ("context_joint", tape),
    ):
        z[key] = origin.logits[origin.arms.index(key)]
    r = pool.rows
    result = {key: y[r, pool.target[r]].astype(float) - y[r, pool.cols] for key, y in z.items()}
    require(all(np.isfinite(y).all() for y in result.values()), "unpriced pair")
    for key in ("paired", "root", "donor", "context"):
        result[key + "_increment"] = result[key] - result["transfer"]
    return result


def assignment(delta, band):
    """Sum the two opposing margins. A static score cancels exactly."""
    total = delta.sum(1)
    hit = (total > band) + 0.5 * (np.abs(total) <= band)
    return dict(
        assigned=float(hit.mean()),
        ties=int((np.abs(total) <= band).sum()),
        directional=float(((delta > band) + 0.5 * (np.abs(delta) <= band)).mean()),
        both=float((delta > band).all(1).mean()),
    )


def results(pool, obs, read, scores):
    groups = populations(pool, obs)
    fragment = read["fragment"]
    for name in ("complete", "complete_exact", "shared", "shared_exact"):
        groups[name + "_low"] = groups[name] & (fragment < 0.5)
        groups[name + "_high"] = groups[name] & (fragment >= 0.8)
    out = {}
    for name, mask in groups.items():
        if not mask.any():
            continue
        ix = np.flatnonzero(mask)
        subset = ix[exchange.independent(pool.family[ix])]
        fields = {}
        for k, v in scores.items():
            band = 1e-4 if k.endswith("_increment") else 0
            fields[k] = assignment(v[ix], band)
            fields[k]["independent"] = assignment(v[subset], band)["assigned"]
        out[name] = dict(
            pairs=len(ix),
            independent=len(subset),
            similarity={k: summarize(x[ix]) for k, x in read.items()},
            scores=fields,
        )
    return out


def run():
    set_num_threads(grant())
    pool = roster()
    obs = observations(pool)
    counts = census(pool, obs)
    require(
        counts["pair_sha"] == PAIR_SHA and counts["matched_sha"] == MATCH_SHA,
        "changed active receiver sample",
    )
    report, values = readings(obs, len(pool.rows))
    scores = margins(pool)
    return dict(
        census=counts,
        scans=report,
        groups=results(pool, obs, values, scores),
        physical=PIN,
        code=data.digest(__file__),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        findings = run()
    print(json.dumps(findings, allow_nan=False))
    print(usage.process(), scope.report())
