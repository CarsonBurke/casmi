"""Test acquisition direction on exact attachment competitors within the signed ion roster."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi.cache import random_access, release_random
from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.molstore import MAX_K
from casmi.usage import Scope, process
from scripts.discovery.frontier_ions import stored_graph
from scripts.v33 import endpoint_choice_calibration as calibration
from scripts.v33 import ion_direction, ion_teacher_parity
from scripts.v33 import physical_correction_fit as physical
from scripts.v33.endpoint_choice_fit import ARMS, design, fit, measures, select
from scripts.v33.endpoint_choice_geometry import align
from scripts.v33.endpoint_choice_ions import S, _join, local_context, pack, response
from scripts.v33.ion_direction_compare import differences
from scripts.v33.ion_direction_read import scores
from scripts.v33.ion_teacher_features import COLUMNS

SOURCE = Path("data/tmp/v34_response_20261211")
STAMP = "cd481f515c62838fc2a66f3a9595e22c702eff4921e944a355501e788f38ddf2"


def reference(peaks, selected):
    meta = json.loads(checked(SOURCE / "receipt.json", STAMP).read_text())
    require(
        meta["control"] == "local_query" and meta["pairs"] == ion_direction.primary.PAIR_SHA,
        "different baseline",
    )

    def read(name):
        file = name + ".npy"
        return np.load(checked(SOURCE / file, meta["files"][file]), mmap_mode="r", allow_pickle=False)

    off = read("off")
    require(np.array_equal(off, peaks.off), "changed scan order")
    active = np.repeat(selected, 2)
    length = np.diff(off)
    n = length[active]
    margins = scores(read("prior")[np.repeat(active, length)].astype(float), n, np.repeat(1.0 / n, n))
    return margins.reshape(-1, 2), meta["baseline"]


def one_cut(col, row):
    f = slice(*col["frag_off"][row : row + 2])
    u = slice(*col["formula_off"][row : row + 2])
    ids = np.unique(col["frag_formula"][f][col["frag_cuts"][f] <= 1])
    return {arr.tobytes() for arr in col["formulas"][u][ids]}


def paths(col, pair, sites, scans, observations):
    common = MAX_K - max(int(col["status"][row]) for row in pair)
    require(common in (2, 3), "invalid fragment status")
    graphs, contexts = [], []
    for row, site in zip(pair, sites, strict=True):
        graphs.append(pack(col, row, site, common))
        contexts.append(local_context(stored_graph(col, row), site))
    data, relative, n_companions = [], [], []
    for scan, obs in zip(scans, observations, strict=True):
        n = len(scan[0])
        companions = np.zeros((n, n), bool)
        evidence = np.stack(
            [
                _join(*scan, graph, site.shift, site.delta, companions)
                for graph, site in zip(graphs, sites, strict=True)
            ]
        )
        data.append([response(events, scan[1]) for events in evidence])
        extra, count = calibration.relative(obs, evidence, companions)
        relative.append(extra)
        n_companions.append(count)
    return (
        np.asarray(data),
        np.asarray(contexts),
        one_cut(col, pair[0]) == one_cut(col, pair[1]),
        relative,
        n_companions,
    )


def extract():
    pairs, ids, rows, sp, peaks, y, store = ion_direction.checked_inputs()
    require(ion_teacher_parity._digest(peaks, y) == ion_teacher_parity.OBSERVED, "changed observations")
    del y
    source = physical.read()
    require(pairs.equals(source[0]) and np.array_equal(peaks.off, source[3]), "unmatched physical scans")
    fold = pairs["fold"].to_numpy()
    near = pairs["similarity"].to_numpy() >= 0.5
    col = store._mapped
    for name in (*COLUMNS, "frag_lo", "frag_hi", "status"):
        random_access(col[name])
    valid = np.diff(peaks.off).reshape(-1, 2).min(1) > 0
    require(valid[fold == 0].all(), "missing held scan")
    print("input", process(), flush=True)
    chosen = []
    empty_near = 0
    for i in np.flatnonzero((fold != 0) | near):
        if i and i % 2048 == 0:
            release_random()
        pair = rows[2 * i : 2 * i + 2]
        sites = align(*(stored_graph(col, row) for row in pair))
        if sites is not None and valid[i]:
            chosen.append((int(i), pair, sites))
        elif sites is not None and near[i]:
            empty_near += 1
    release_random()
    keep = np.asarray([t[0] for t in chosen])
    held = fold[keep] == 0
    print("eligible", len(keep), int(held.sum()), int((~held & near[keep]).sum()), process(), flush=True)
    require(
        held.sum() == 126 and (~held & near[keep]).sum() + empty_near == 538,
        "one-end roster mismatch",
    )
    print("empty near training pairs", empty_near, flush=True)

    def scan(j):
        k = ids[j]
        p = slice(*peaks.off[j : j + 2])
        return (
            peaks.mz[p],
            peaks.weight[p],
            sp.precursor_mz[k],
            sp.charge[k],
            sp.carrier_mass[k],
            sp.carrier_h[k],
        )

    def compute(task):
        i, pair, sites = task
        obs = [source[1][slice(*peaks.off[j : j + 2])] for j in (2 * i, 2 * i + 1)]
        return paths(col, pair, sites, (scan(2 * i), scan(2 * i + 1)), obs)

    with ThreadPoolExecutor(max_workers=grant()) as pool:
        values, ctx, equal, relative, counts = map(np.asarray, zip(*pool.map(compute, chosen), strict=True))
    release_random()
    require(np.isfinite(values).all() and np.isfinite(ctx).all(), "nonfinite input")
    print("features", values.shape, process(), flush=True)
    selected = np.zeros(len(pairs), bool)
    selected[keep[held]] = True
    prior, baseline = reference(peaks, selected)
    for name, mask in (("one_end", held), ("equal_one_cut", held & equal)):
        require(mask.sum() == baseline[name]["pairs"], "conditional roster changed")
        grade = measures(prior[mask[held]]).mean(0)
        expected = [baseline[name][key] for key in ("single", "both", "exchange", "ties")]
        require(np.array_equal(grade, expected), "frozen baseline mismatch")
    print(
        "valid companions train and held",
        [(int((c > 0).sum()), int(c.sum())) for c in (counts[~held], counts[held])],
    )
    scores = calibration.train(source, keep, relative, prior)
    return (
        values,
        ctx,
        fold[keep],
        near[keep],
        equal[held],
        pairs["component"].to_numpy()[selected],
        prior,
        scores,
    )


def train(values, ctx, fold, near):
    held = fold == 0
    predictions = {}
    for name in ARMS:
        x = design(values, ctx, name)
        if name == "full":
            penalty, aux = select(x[~held], fold[~held], near[~held])
            print("chosen", penalty, aux, flush=True)
        objectives = [(name, aux)]
        if name == "full":
            objectives.append(("single" if aux else "joint", 0.0 if aux else 0.5))
        for arm, w in objectives:
            model = fit(x[~held], penalty, w)
            margins = model.margin(x[held])
            require(np.array_equal(model.margin(-x[held]), -margins), "orientation conflict")
            predictions[arm] = margins
    return predictions


def run():
    values, ctx, fold, near, equal, groups, prior, control = extract()
    held = fold == 0
    estimates = train(values, ctx, fold, near)
    estimates["local_query"] = prior
    estimates["abstain"] = np.zeros_like(prior)
    shifted = values[held][..., [S, S + 6]]
    print("shift detected scans", int(np.count_nonzero(shifted.sum(axis=(2, 3, 4, 5)))), flush=True)
    for name, mask in (("one_end", np.ones(len(equal), bool)), ("equal", equal), ("other", ~equal)):
        print("condition", name, int(mask.sum()), len(np.unique(groups[mask])))
        results = {k: measures(v[mask]) for k, v in estimates.items()}
        for arm, metrics in results.items():
            report = differences(metrics, results["local_query"], groups[mask])
            print(
                arm,
                metrics.mean(0).round(6).tolist(),
                np.round(report["delta_single_both_exchange"][0], 6).tolist(),
                report["net"],
                report["better"],
                report["worse"],
            )
        for arm in ("unlocalized", "no_counterpart", "no_intensity", "one_cut", "abstain"):
            diff = differences(results["full"], results[arm], groups[mask])
            print("full minus", arm, np.round(diff["delta_single_both_exchange"][0], 6).tolist())
        controls = {k: measures(v[mask]) for k, v in control.items()}
        for arm, metrics in controls.items():
            diff = differences(controls["localized"], metrics, groups[mask])
            print(
                arm,
                metrics.mean(0).round(6).tolist(),
                "localized minus",
                np.round(diff["delta_single_both_exchange"][0], 6).tolist(),
                diff["better"],
                diff["worse"],
            )


if __name__ == "__main__":
    with Scope() as scope, threadpool_limits(limits=1):
        run()
    print(process(), scope.report())
