"""How different are the actual rivals ahead of a retained answer in each signed ordering?"""

from __future__ import annotations

import json

import numpy as np
import torch
from numba import njit

from casmi import metric, usage
from casmi.compile_cache import grant
from casmi.inverse import relational
from scripts.discovery import (
    rel_collision,
    rel_reader_contact,
    rel_reader_grade,
    rel_reader_issue,
    rel_site_inputs,
    rel_sites,
)
from scripts.discovery.refit_model_data import digest, require


@njit(cache=True)
def _distance(sorted_words, a, b):
    """Width minus multiset intersection, including matched zeros in the padded width."""
    width = sorted_words.shape[1]
    d = np.empty(len(a), np.int16)
    for p in range(len(a)):
        x, y = sorted_words[a[p]], sorted_words[b[p]]
        u = v = common = 0
        while u < width and v < width:
            if x[u] == y[v]:
                common += 1
                u += 1
                v += 1
            elif x[u] < y[v]:
                u += 1
            else:
                v += 1
        d[p] = width - common
    return d


def distance(codes, a, b):
    d = _distance(np.sort(codes.view(np.uint64)[..., 0]), a, b)
    marginals = np.maximum.reduce([_distance(np.sort(codes[..., r]), a, b) for r in range(codes.shape[-1])])
    sizes = np.count_nonzero(codes[..., 0], axis=1)
    lengths = np.maximum(sizes[a], sizes[b])
    require((marginals <= d).all() and (d <= lengths).all(), "inconsistent replacement count")
    return d, marginals, lengths


def blockers(z, target):
    hit = target < z.shape[1]
    score = z[np.arange(len(z)), np.where(hit, target, 0)]
    above, tie = metric.place(z, score[:, None])
    rival = hit[:, None] & (np.arange(z.shape[1]) != target[:, None])
    return above & rival, tie & rival


def summarize(z, target, i, j, d, separate, sizes, above, tie):
    n, width = z.shape
    hit = target < width
    first = z.argmax(1)
    wrong = hit & (target != first)
    leads = first[i] == j
    moves = leads & (target[i] == 0)
    require(leads.sum() == wrong.sum(), "wrong leaders outside comparison")
    ahead, tied = above[i, j], tie[i, j]

    def rr(keep):
        return hit * metric.expected_rr(
            np.bincount(i[ahead & keep], minlength=n), np.bincount(i[tied & keep], minlength=n)
        )

    def cohort(mask):
        if not mask.any():
            return {"n": 0}
        return dict(
            n=int(mask.sum()),
            median=float(np.median(d[mask])),
            ratio=float(np.median(d[mask] / sizes[mask])),
            increased=int(np.sum(mask & (d > separate))),
            mean_increase=float((d[mask] - separate[mask]).mean()),
        )

    baseline = rr(True)
    result = dict(
        rr=float(baseline.mean()),
        blockers=cohort(ahead | tied),
        wrong_first=cohort(leads),
        lost_first=cohort(moves),
    )
    for name, near in (("four", d <= 4), ("eight", d <= 8), ("half", 2 * d <= sizes)):
        delta = rr(~near) - baseline
        require((delta >= -1e-12).all() and not delta[~hit].any(), "impossible gain")
        result[name] = dict(
            wrong_first=int((near & leads).sum()),
            lost_first=int((near & moves).sum()),
            gain=float(delta.mean()),
        )
    return result


def ordered_rows(menu):
    judge = rel_reader_grade
    doc = judge.round_grade.prior.entry(judge.ROOT / "grade.json", rel_reader_contact.GRADE)
    require(
        doc["evaluator"] == digest(judge.__file__)
        and doc["code"][rel_reader_issue.__name__] == digest(rel_reader_issue.__file__)
        and doc["allow_promotion"] is False,
        "changed grade",
    )
    tape = rel_reader_issue.load(doc["issued"], doc["fit"])
    judge.verify_tape(tape, doc["issued"], menu)
    labels = judge.rel_issue_grade.attach(menu)
    require(doc["labels"] == labels.sha256, "changed answers")
    scores = {k: tape.logits[tape.arms.index(k)] for k in ("prior", "joint")}
    scores["structure"] = np.where(menu.valid, menu.scores, -np.inf)
    return scores, labels.target, doc["cells"]["all"]["scores"]


def width_probe(menu, target):
    """Target only the two oversized drawings identified in 38579, by verified sid."""
    from casmi.structure.graph import graph_cache

    (row,) = np.flatnonzero(menu.owners == 62537)
    ids = menu.sid[row, [target[row], 5]]
    require(np.array_equal(ids, [90501025, 90501022]), "different collision")
    stats = {}
    enlarged = rel_sites.read(ids, sites=63, stats=stats)
    split = rel_collision.separate(*enlarged)
    store = graph_cache()
    require(store.generation() == rel_sites.GENERATION, "changed drawn inputs")
    c = store.columns()
    atoms, roots = [], []
    for s in ids:
        a, b = c["atom_off"][s : s + 2]
        u, v = c["bond_off"][s : s + 2]
        colors = [tuple(r) for r in c["atom"][a:b, :8].tolist()]
        edges = [[] for _ in colors]
        for (p, q), k in zip(c["bond"][u:v], c["bond_feat"][u:v, 0], strict=True):
            edges[p].append((int(k), colors[q]))
            edges[q].append((int(k), colors[p]))
        atoms.append(sorted(colors))
        roots.append(sorted((x, sorted(y)) for x, y in zip(colors, edges, strict=True)))
    return dict(
        atom_counts=list(map(len, atoms)),
        stats63=stats,
        split63=split,
        same_atoms=atoms[0] == atoms[1],
        same_one_bond=roots[0] == roots[1],
    )


def run():
    menu = rel_reader_grade.rel_issue.load_receiver()
    scores, target, expected = ordered_rows(menu)
    sites = rel_site_inputs.load("receiver")
    require(sites.menu == menu.sha256 and np.array_equal(sites.index > 0, menu.valid), "changed menu")
    masks = {key: blockers(logits, target) for key, logits in scores.items()}
    union = np.logical_or.reduce([a | b for a, b in masks.values()])
    i, j = np.nonzero(union)
    ids = np.stack([sites.index[i, target[i]], sites.index[i, j]])
    distinct, back = np.unique(ids, return_inverse=True)
    require(distinct.min() > 0, "padding competitor")
    codes = np.empty((len(distinct), rel_sites.SITES, 4), np.int16)
    for start in range(0, len(distinct), rel_collision.BLOCK):
        section = slice(start, start + rel_collision.BLOCK)
        codes[section] = relational.rooted(torch.from_numpy(sites.unique[distinct[section]])).numpy()
    diffs = distance(codes, *back.reshape(ids.shape))
    orders = {}
    for name, z in scores.items():
        row = summarize(z, target, i, j, *diffs, *masks[name])
        require(abs(row["rr"] - expected[name]["rr25"]) < 1e-12, "wrong baseline")
        orders[name] = row
    return dict(
        grade=rel_reader_contact.GRADE,
        script=digest(__file__),
        union=len(i),
        drawings=len(codes),
        orders=orders,
        probe=width_probe(menu, target),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        torch.set_num_threads(grant())
        report = run()
    print(json.dumps(dict(report, usage=usage.process(), scope=scope.report()), allow_nan=False))
