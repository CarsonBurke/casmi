"""Training-only projection for source vetoes absent from the 739 fitted family."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi.eval.transfer import checked
from scripts.discovery import attachment_apply_fit as site
from scripts.discovery import parent_rank_fit as parent
from scripts.discovery.far_proposer_grammar import require


def train_parent(rows, bank, contacts, idx, disjoint, train, keep, evidence):
    """The signed parent recipe, with projection both on targets and on their contributors."""
    examples = []
    rings = arcs = 0
    for projected, q, ring, truth in parent.group_rows(rows, bank, contacts, idx, disjoint, train, keep):
        require(keep[q] and train[q] and keep[projected.owner].all(), "excluded supervision")
        space = projected.space(evidence[q], ring)
        arcs += len(space.pairs)
        choices = parent.sample(space, projected.ids, truth)
        if choices is None:
            continue
        positions, wins, weight = choices
        x = parent.matrix(space.pairs[positions], space.features)
        examples.append((x, space.base[positions] + weight, wins))
        rings += ring
    require(bool(examples), "unsupported parent deployment")
    weights, report = parent.optimize(examples)
    return weights, dict(report, arcs=arcs, ring_groups=rings)


def attachment_tape():
    source = json.loads(checked(site.learned.REPORT, site.verify.FIT).read_bytes())
    for name, digest in source["sources"].items():
        checked(Path(site.__file__).with_name(name), digest)
    frozen = json.loads(checked(site.learned.build.REPORT, source["tape"]).read_bytes())
    with np.load(checked(site.learned.build.OUT, frozen["tape"]), allow_pickle=False) as data:
        return dict(data)


def fit_new(table, contacts, roles, previous):
    owners, scans, idx, disjoint, train, old = parent.cohorts()
    require(np.array_equal(old, previous), "different training roles")
    require(owners["molecule_id"].to_list() == roles["owners"].tolist(), "donor order")
    missing = np.flatnonzero(roles["historical"] == -1)
    if not len(missing):
        return {}, []
    masks = roles["deployment"][missing]
    rows = parent.witness()
    possible = train & masks.any(axis=0)
    rows = rows[possible[rows[:, 0]]]
    bank = parent.Parts(table)
    queries = np.unique(rows[:, 0])
    sims = parent.cosine_rows(scans, owners["molecule_id"][queries])
    groups = scans.partition_by("molecule_id", maintain_order=True)
    evidence = {q: bank.query(groups[q], sim) for q, sim in zip(queries, sims, strict=True)}
    tape = attachment_tape()
    eligibility = site.roles(tape["fold"], train, masks)
    fitted, stats = {}, []
    with threadpool_limits(1):
        for g, keep, use in zip(missing.tolist(), masks, eligibility, strict=True):
            weights, report = train_parent(rows, bank, contacts, idx, disjoint, train, keep, evidence)
            require(not (use & ~keep).any(), "excluded attachment supervision")
            prior, full, counts = site.train_mask(use, tape)
            fitted[g] = weights, prior, full
            stats.append(dict(group=g, parent=report, site=counts))
    return fitted, stats
