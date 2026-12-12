"""Held compact control. No model fitting or checkpoint selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from casmi import receipt, usage
from scripts.discovery.far_proposer import INDEX_SHA
from scripts.discovery.far_proposer_grammar import BASE, load_index, require, sha
from scripts.discovery.far_proposer_stress import partner
from scripts.discovery.parent_rank import Parts, rescore
from scripts.discovery.parent_rank_fit import ROOT, cohorts, cosine_rows, witness
from scripts.discovery.parent_rank_run import FITTED, models


def parent_rank(scores, pairs, ids, truth):
    local = np.searchsorted(ids, truth)
    require(np.array_equal(ids[local], truth), "unsupported side")
    labels = local[:, 0] * len(ids) + local[:, 1]
    idx = np.searchsorted(pairs, labels)
    require(np.array_equal(pairs[idx], labels), "unsupported pair")
    win = idx[np.lexsort((pairs[idx], -scores[idx]))[0]]
    return 1 + int(
        np.count_nonzero((scores > scores[win]) | ((scores == scores[win]) & (pairs < pairs[win])))
    )


def main():
    scope = usage.Scope()
    weights, eligibility = models()
    require(eligibility[-1].all(), "missing compact control model")
    owners, scans, idx, disjoint, train, _ = cohorts()
    rows = witness()
    rows = rows[~train[rows[:, 0]]]
    query_ids = np.unique(rows[:, 0])
    cosines = cosine_rows(scans, owners["molecule_id"][query_ids])
    bank = Parts(load_index(BASE, INDEX_SHA))
    contacts = partner()
    groups = scans.partition_by("molecule_id", maintain_order=True)
    result = {}
    for r, label in enumerate(("bridge", "ring")):
        entries = []
        for q, sim in zip(query_ids, cosines, strict=True):
            truth = rows[(rows[:, 0] == q) & (rows[:, 1] == r), 2:]
            if not len(truth):
                continue
            projected = bank.project(train & disjoint[idx[q]], contacts)
            require(not train[q] and train[projected.owner].all(), "control contamination")
            space = projected.space(bank.query(groups[q], sim), bool(r))
            old = parent_rank(space.base, space.pairs, projected.ids, truth)
            learned = parent_rank(rescore(space, weights[-1]), space.pairs, projected.ids, truth)
            entries.append((old, learned))
        report = {}
        for model, ranks in zip(("old", "fit"), np.array(entries).T, strict=True):
            report[model] = {
                "n": len(ranks),
                "first": int((ranks == 1).sum()),
                "top25": int((ranks <= 25).sum()),
                "median": float(np.median(ranks)),
                "rr25": float(np.mean((ranks <= 25) / ranks)),
            }
        result[label] = report
    doc = {
        "models": FITTED,
        "parent": result,
        "script": sha(Path(__file__)),
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(ROOT / "control.json", doc)
    print(doc)


if __name__ == "__main__":
    main()
