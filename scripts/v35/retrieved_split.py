"""Internal folds on the authenticated fold-1 TRAIN questions only.

The custody loader must first exclude non-fit and uncertified owners and
project foreign_owner_ids over every emitted candidate's keys and formula.
This module uses no candidate rows, ranks, retrieval outcomes or targets.
The split protects the projected skeletons and historical components. There
is no Murcko scaffold or independent acquisition-copy proof in this table.
"""

from __future__ import annotations

import hashlib
import heapq
import re

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.oof_folds import oof_fold_for_skel_or_ik14

FIELDS = (
    "query_id",
    "owner_id",
    "fold_id",
    "family_id",
    "component",
    "truth_formula",
    "truth_key",
    "aliases",
    "scan_ids",
)


def _valid_id(x):
    return type(x) is int and x >= 0


def _text(s):
    return isinstance(s, str) and s == s.strip() and s.lower() not in ("", "-", "unknown", "null", "none")


def _links(table: pl.DataFrame):
    """Yield namespaced equivalence links for every question, including misses."""
    require(
        isinstance(table, pl.DataFrame) and len(table) and set(FIELDS) <= set(table.columns),
        "incomplete TRAIN custody columns",
    )
    require(table["query_id"].n_unique() == len(table), "duplicate training question")
    for uid, owner, fold, family, component, formula, truth, aliases, scans in table.select(
        FIELDS
    ).iter_rows():
        require(_text(uid) and _valid_id(owner), "invalid training identity")
        require(type(fold) is int and fold == 1, "expected source fold 1")
        require(_text(family) and re.fullmatch(r"skel:[1-9][0-9]{0,19}", family), "unresolved skeleton")
        skel = int(family[5:])
        require(
            skel < 2**64 and oof_fold_for_skel_or_ik14(truth, skel, 4) == fold,
            "source skeleton fold mismatch",
        )
        # v33 ion_pairs assigned local fold zero to the held role. Passing
        # this check alone cannot certify membership in the signed fit roster.
        require(
            _text(component) and re.fullmatch("[0-9a-f]{16}", component) and int(component, 16) % 5 != 0,
            "unresolved or held historical component",
        )
        require(_text(formula) and not any(x.isspace() for x in formula), "unknown truth formula")
        require(
            isinstance(aliases, list)
            and truth in aliases
            and all(isinstance(k, str) and re.fullmatch("[A-Z]{14}", k) for k in aliases),
            "incomplete training aliases",
        )
        require(isinstance(scans, list) and scans and all(map(_valid_id, scans)), "invalid acquisition IDs")
        yield (
            ("owner", owner),
            ("skeleton", skel),
            ("component", component),
            ("formula", formula),
            *(("key", k) for k in aliases),
            *(("scan", s) for s in scans),
        )


def family_components(questions: pl.DataFrame) -> np.ndarray:
    """Dense component IDs in row order, stable to question and alias permutations."""
    n = len(questions)
    parent = list(range(n))
    size = [1] * n

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, links in enumerate(_links(questions)):
        for k in links:
            j = seen.setdefault(k, i)
            if i == j:
                continue
            a, b = root(i), root(j)
            if a != b:
                if size[a] < size[b]:
                    a, b = b, a
                parent[b] = a
                size[a] += size[b]

    # Canonicalize each set by its smallest owner, independent of union order.
    labels = {}
    for i, owner in enumerate(questions["owner_id"]):
        j = root(i)
        labels[j] = min(labels.get(j, owner), owner)
    ids = {j: k for k, j in enumerate(sorted(labels, key=labels.get))}
    result = np.fromiter((ids[root(i)] for i in range(n)), np.int64, count=n)
    result.flags.writeable = False
    return result


def family_split(questions: pl.DataFrame, n_folds=5) -> tuple[np.ndarray, np.ndarray]:
    """Pack intact components largest-first. No stratification by labels or coverage."""
    components = family_components(questions)
    sizes = np.bincount(components)
    require(type(n_folds) is int and 2 <= n_folds <= len(sizes), f"only {len(sizes)} training components")
    # Hash the dense component index to disperse ties in catalogue owner order.
    order = sorted(
        range(len(sizes)), key=lambda j: (-sizes[j], hashlib.sha256(j.to_bytes(8, "little")).digest())
    )
    heap = [(0, i) for i in range(n_folds)]
    assignment = np.empty(len(sizes), np.int64)
    for j in order:
        total, i = heap[0]
        assignment[j] = i
        heapq.heapreplace(heap, (total + int(sizes[j]), i))
    folds = assignment[components]
    folds.flags.writeable = False
    return components, folds


def family_folds(questions: pl.DataFrame, n_folds=5) -> np.ndarray:
    return family_split(questions, n_folds)[1]


def train_masks(questions: pl.DataFrame, folds: np.ndarray) -> np.ndarray:
    """Return [held fold, question] eligibility after purging whole training owners.

    A training candidate matching a foreign held truth key, alias or formula
    disqualifies every view of its source owner. The held questions and their
    slates stay intact. Reject stale assignments and unresolved contacts.
    """
    n = len(questions)
    require(
        isinstance(folds, np.ndarray)
        and folds.dtype == np.int64
        and folds.shape == (n,)
        and n > 0
        and folds.min() == 0
        and 1 <= folds.max() < n,
        "invalid internal folds",
    )
    count = int(folds.max()) + 1
    require(np.array_equal(family_folds(questions, count), folds), "internal split mismatch")
    require("foreign_owner_ids" in questions.columns, "missing negative embargo")
    owners = questions["owner_id"].to_list()
    lookup = {owner: i for i, owner in enumerate(owners)}
    fit = np.arange(count)[:, None] != folds
    for owner, contacts in questions.select("owner_id", "foreign_owner_ids").iter_rows():
        require(isinstance(contacts, list), "uncertified candidate contacts")
        for other in contacts:
            require(_valid_id(other) and other in lookup and other != owner, "unresolved foreign owner")
            fit[folds[lookup[other]], lookup[owner]] = False
    if len(lookup) != n:
        fit = fit[:, [lookup[o] for o in owners]]
    remaining = fit.sum(axis=1)
    require(
        (remaining > 0).all(), f"no eligible owners after negative embargo, retained {remaining.tolist()}"
    )
    fit.flags.writeable = False
    return fit
