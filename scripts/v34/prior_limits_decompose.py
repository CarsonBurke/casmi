"""Separate prior and physical contributions to the upstream Direct rank features."""

from __future__ import annotations

import json
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.usage import Scope, process
from scripts.v34 import prior_limits as downstream
from scripts.v34 import prior_limits_upstream as up
from scripts.v34 import slate_prior as prior

PREVIOUS = "c1a23dbaad38531e73b7e1aec184178c0ecd0d340774b21697909b2b3366d0e0"
OUTPUT = up.OUTPUT.parent / "decomposition.json"
TERMS = "CGHL"
FULL = (1 << len(TERMS)) - 1
CORNER = dict(baseline=15, clear=8, no_prior=12, no_generated=13, no_channel=11, catalogue_0=14, ll_E_0=7)


def contrast_matrix():
    """Average a first or second difference over the possible predecessor sets.

    A pair enters as one block for the interaction. Such interactions need
    not add up to the total. The four single-feature values must do so.
    """
    rows = {}
    for degree in (1, 2):
        for indices in combinations(range(len(TERMS)), degree):
            bitmask = sum(1 << j for j in indices)
            w = np.zeros(16)
            remaining = len(TERMS) - degree
            for mask in range(16):
                included = (mask & bitmask).bit_count()
                earlier = (mask & ~bitmask).bit_count()
                w[mask] = (-1) ** (degree - included) / ((remaining + 1) * comb(remaining, earlier))
            rows["".join(TERMS[j] for j in indices)] = w
    matrix = np.stack(list(rows.values()))
    np.testing.assert_allclose(matrix[:4].sum(0), np.eye(16)[-1] - np.eye(16)[0], atol=1e-14)
    return list(rows), matrix


def corners(search, parts):
    # Zero terms are removed by construction. Only primary drawing scores
    # change. C1 and all features outside of search rank/gap are held fixed.
    out = []
    active = np.arange(len(search.start) - 1)
    for mask in range(16):
        c, g, h, likelihood = (parts[k] if (mask >> j) & 1 else 0.0 for j, k in enumerate(TERMS))
        raw = likelihood + parts["c1"] + (c + g) + h
        out.append(search.issue(active, raw=raw)[2][0])
    return np.stack(out)


def effects(c, layout, outcomes):
    groups, weights, _ = layout
    labels, t = contrast_matrix()
    values = t @ outcomes
    np.testing.assert_allclose(values[:4].sum(0), outcomes[-1] - outcomes[0], atol=1e-12, rtol=0)
    ids, index = np.unique(c.family, return_inverse=True)
    n = len(ids)
    counts = np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=4096).astype(float)

    def means(cell):
        table = np.zeros((n, len(labels) + 1))
        np.add.at(table, index[cell], np.c_[values[:, cell].T, np.ones(cell.sum())])
        totals = counts @ table
        require((totals[:, -1] > 0).all(), "empty family draw")
        return totals[:, :-1] / totals[:, [-1]]

    boot = 0.85 * means(c.cells["v13_C1C2"]) + 0.15 * means(c.cells["c3"])
    ci = np.quantile(boot, [0.025, 0.975], axis=0).T
    contributions = {
        key: dict(cells=dict(zip(groups, row.tolist(), strict=True)), ci95=pair.tolist())
        for key, row, pair in zip(labels, values @ weights, ci, strict=True)
    }
    observed = {
        ("".join(k for j, k in enumerate(TERMS) if (i >> j) & 1) or "empty"): dict(
            zip(groups, row.tolist(), strict=True)
        )
        for i, row in enumerate(outcomes @ weights)
    }
    return dict(effects=contributions, scores=observed)


def refine(search, c, previous):
    result = {}
    for name, axes in (("ll_E", (0, 1)), ("joint", (1, 1))):
        saved = previous["intervals"][name]
        start = np.array(saved["lower"])
        if name == "joint":
            start = np.maximum(
                start, np.maximum(result["ll_E"]["lower"], previous["intervals"]["catalogue"]["lower"])
            )
        bound = up.optimize(search, c.truth, c.weight, axes, start, min_width=1.0e-9, budget=3000)
        merged = np.minimum(bound["upper"], saved["upper"])
        require((merged >= np.asarray(bound["lower"]) - 1e-11).all(), "nonoverlapping bounds")
        bound["upper"] = merged.tolist()
        bound["width"] = (merged - bound["lower"]).tolist()
        result[name] = bound
        print(name, bound, flush=True)
    return result


def analyze():
    data = prior.load(up.METHOD)
    search, controls, parts = up.raw_inputs(data)
    existing = json.loads(checked(up.OUTPUT, PREVIOUS).read_bytes())
    require(tuple(existing["packets"]) == up.PACKETS and existing["prior"] == up.METHOD, "wrong parent")
    stamps = json.loads(checked(prior.ROOT / "receipt.json", up.METHOD).read_bytes())
    menu = corners(search, parts)
    active = np.arange(len(data["start"]))
    controls.update(catalogue_0=search.score - search.catalogue, ll_E_0=search.score - search.likelihood)
    old = {k: search.issue(active, raw=controls[k])[2][0] for k in CORNER}
    from scripts.v34.slate_judge_reference import reference

    c = reference()
    require(c.slots == stamps["slots"] and np.array_equal(c.owner, data["owner"]), "wrong slots")
    layout = downstream.groups(c, stamps)
    cuts = {}
    for p, packet in enumerate(up.PACKETS):

        def grade(index):
            return np.nan_to_num(grouped_rr(c.start, c.truth, index))

        outcomes = np.array([grade(s[p]) for s in menu])
        check = {}
        for key, mask in CORNER.items():
            base = grade(old[key][p])
            measured = existing["measured"][packet]["controls"][key]["mix"]
            require(abs(c.weight @ base - measured) < 1.0e-11, "different upstream anchor")
            delta = outcomes[mask] - base
            check[key] = dict(
                changed=int((delta != 0).sum()),
                delta=float(c.weight @ delta),
                max_direct=float(abs(old[key][p] - menu[mask, p]).max()),
            )
        cuts[packet] = dict(arithmetic=check, **effects(c, layout, outcomes))
        print(packet, check, flush=True)
    intervals = refine(search, c, existing)
    return dict(
        oracle_only=True,
        allow_promotion=False,
        parent=PREVIOUS,
        prior=up.METHOD,
        upstream=prior.sha(Path(up.__file__).read_bytes()),
        source=prior.sha(Path(__file__).read_bytes()),
        packets=up.PACKETS,
        attribution=cuts,
        intervals=intervals,
        c1_nonzero=int(np.count_nonzero(parts["c1"])),
    )


def main():
    require(not OUTPUT.exists(), "already graded")
    with Scope() as scope:
        result = analyze()
    result.update(usage=process(), scope=scope.report())
    with OUTPUT.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(OUTPUT, prior.sha(OUTPUT.read_bytes()), result["usage"])


if __name__ == "__main__":
    main()
