"""Resolve missing Fold A heavy-atom keys without recomputing registered identity stores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import parse_formula
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.molstore import mol_cache
from casmi.structure.digests import ATOMIC_NUMBER, row_digests
from casmi.usage import process
from scripts.v33 import response_transfer_forward as source

AUDIT = "d0e2bc2af3911681821b49b6016c2f7274f52bc9658adef4e5ec611aa91c98c0"


def heavy(formula):
    return tuple(sorted((k, v) for k, v in parse_formula(formula).items() if k != "H"))


def cached_skeletons(names):
    cache = mol_cache()
    cols = cache.columns()
    found = cache.found(names)
    lookup = dict(found.select("smiles", "row").iter_rows())
    result = np.zeros(len(names), np.uint64)
    for i, name in enumerate(names):
        row = lookup.get(name)
        if row is None or cols["status"][row] >= 2:
            continue
        atom = slice(*cols["atom_off"][row : row + 2])
        bond = slice(*cols["bond_off"][row : row + 2])
        a = cols["atom_feat"][atom]
        # The skeleton uses element and heavy bond adjacency, independent of H and charge clipping.
        result[i] = row_digests(
            a[:, 0], a[:, 2], a[:, 3] - 2, cols["bonds"][bond], cols["bond_feat"][bond, 0], ATOMIC_NUMBER
        )[0]
    return result


def run():
    root = source.ROOT
    old = json.loads(checked(root / "forward.json", AUDIT).read_bytes())
    receipt = json.loads(checked(root / "receipt.json", source.RECEIPT).read_bytes())
    with np.load(checked(root / "judge.npz", receipt["judge"]), allow_pickle=False) as f:
        fixed = dict(f)
    panel, rows, _, _, scores, *_ = source.policy.direct()
    require(np.array_equal(scores, fixed["score"]), "changed Direct slate")
    query, _, _, _, family = source.audit.query_data(panel)
    _, _, _, fitted, _, extra = source.fitted_owners()
    base = pl.read_parquet(source.audit.LIB / "structures.parquet", columns=["mol_id", "formula"])
    fitted = fitted.join(base, on="mol_id", how="left", validate="1:1", maintain_order="left")
    names = pl.concat([fitted["smiles"], extra["smiles"]])
    formulas = pl.concat([fitted["formula"], extra["formula"]])
    keys = pl.concat([fitted["key"], extra["ik14"]])
    ends = rows[fixed["pairs"][:, 1:].ravel()]
    sk, dev_sk, end_sk = source.resolve_ik14_to_skel(
        [v.to_numpy().astype("S14") for v in (keys, panel["key"], ends["mk"])]
    )
    digest = source.audit.graph_ids(names)[1]
    missing = (digest == 0) & (sk == 0)
    require(missing.sum() == old["fit"]["unresolved_skeleton"], "new skeleton coverage")
    recovered = cached_skeletons(names.filter(missing))
    # A withheld certificate leaves only a conservative necessary condition for equality.
    remaining = {heavy(f) for f in formulas.filter(missing).filter(recovered == 0)}
    require(() not in remaining, "unknown unresolved formula")
    held = recovered[recovered > 0]

    def collision(drawings, official, formula):
        drawn = source.audit.graph_ids(drawings)[1]
        same = np.isin(drawn, held) | np.isin(official, held)
        if remaining:
            same |= np.array([not f or heavy(f) in remaining for f in formula])
        return same

    q = collision(panel["smiles"], dev_sk, query["formula"])
    c = collision(ends["smiles"], end_sk, ends["formula"]).reshape(-1, 2).any(1)
    keep = ~source.audit.closed_family(family, q)[fixed["pairs"][:, 0]] & ~c
    result = dict(
        audit=AUDIT,
        projection=source.RECEIPT,
        source=source.blind._sha(Path(__file__)),
        missing=int(missing.sum()),
        resolved=len(held),
        heavy_signatures=len(remaining),
        owner=int(q.sum()),
        endpoint=int(c.sum()),
        valid=[i for i in old["valid"] if keep[i]],
        unseen_formula=[i for i in old["unseen_formula"] if keep[i]],
        usage=process(),
    )
    with (root / "closure.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(source.blind._sha(root / "closure.json"), {k: v for k, v in result.items() if type(v) is not list})


if __name__ == "__main__":
    run()
