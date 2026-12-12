"""Only projection metadata and training formulas are used to choose query ordinals."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import generated_custody as custody
from scripts.discovery.assembly_rank_cohort import pair_rows
from scripts.discovery.far_proposer_grammar import FIT, OWNER_SHA, require, sha

ROOT = Path("data/tmp/discovery_generated_competition_20261211")
PROOF = ROOT / "split.json"
ARRAYS = PROOF.with_suffix(".npz")
CUSTODY = "648b78c58c3909f85ad75035012f8a7f2fbb334a9903ef2919e14d4cab2c9a85"
FOLD = 3
BUDGET = 840


def training_formulas(roles, train):
    names = pl.Series("molecule_id", roles.owner[train])
    data = (
        pl.scan_parquet(checked(FIT / "owners.parquet", OWNER_SHA))
        .filter(pl.col("molecule_id").is_in(names.implode()))
        .select("molecule_id", "truth_formula")
        .collect()
    )
    require(data["molecule_id"].equals(names), "wrong training target order")
    formula = np.full(len(train), None, dtype=object)
    formula[train] = data["truth_formula"].to_list()
    return formula


def plan(roles, fold, budget, formula):
    source = roles.single_source(fold)
    train = roles.train(fold, excluded_source_id=source)
    held = roles.test(fold, source_id=source)
    require(0 < held.sum() < budget and train.any(), "infeasible fixed budget")
    require(not any(formula[~train]), "forbidden formula")
    pairs = pair_rows(formula, roles.source_ids, roles.disjoint, train)
    same = set(pairs[:, 0])
    order = sorted(
        np.flatnonzero(train), key=lambda i: (i not in same, hashlib.sha256(roles.owner[i].encode()).digest())
    )
    fit = np.zeros(len(train), bool)
    fit[order[: budget - int(held.sum())]] = True
    ordinals = np.flatnonzero(held | fit)
    require(
        not np.intersect1d(roles.family[train], roles.family[held]).size
        and not (train & ~roles.disjoint[source]).any(),
        "shared eligibility",
    )
    masks = np.array([roles.donors(q, train) for q in ordinals])
    require(not masks[np.arange(len(ordinals)), ordinals].any(), "own donor")
    counts = {
        "source_id": source,
        "eligible": int(train.sum()),
        "fit": int(fit.sum()),
        "held": int(held.sum()),
        "fit_families": len(np.unique(roles.family[fit])),
        "held_families": len(np.unique(roles.family[held])),
        "paired_queries": int(fit[list(same)].sum()),
        "contrast_count": int(fit[pairs[:, 0]].sum() - fit[list(same)].sum()),
        "masks": len(np.unique(masks, axis=0)),
        "support": np.quantile(masks.sum(axis=1), [0.0, 0.5, 1.0]).tolist(),
        "total": len(ordinals),
    }
    return {"ordinals": ordinals, "train_keep": train, "fit": fit, "held": held}, counts


def assignment():
    checked(Path(custody.__file__), CUSTODY)
    roles = custody.load()
    train = roles.train(FOLD, excluded_source_id=roles.single_source(FOLD))
    return plan(roles, FOLD, BUDGET, training_formulas(roles, train))


def load(digest):
    doc = json.loads(checked(PROOF, digest).read_bytes())
    require(doc["scripts"] == [CUSTODY, sha(Path(__file__))] and doc["data"] == custody.PINS, "role drift")
    expected, counts = assignment()
    require(doc["counts"] == counts, "mask mismatch")
    with np.load(checked(ARRAYS, doc["arrays"]), allow_pickle=False) as f:
        require(
            set(f) == set(expected) and all(np.array_equal(f[k], v) for k, v in expected.items()),
            "changed role",
        )
    for v in expected.values():
        v.flags.writeable = False
    return expected


if __name__ == "__main__":
    scope = usage.Scope()
    ROOT.mkdir(exist_ok=True)
    require(not ARRAYS.exists() and not PROOF.exists(), "role already assigned")
    arrays, counts = assignment()
    np.savez(ARRAYS, **arrays)
    payload = {
        "scripts": [CUSTODY, sha(Path(__file__))],
        "data": custody.PINS,
        "arrays": sha(ARRAYS),
        "counts": counts,
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(PROOF, payload)
    print(sha(PROOF), counts, payload["process"], payload["usage"])
