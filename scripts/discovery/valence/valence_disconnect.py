"""Oracle disconnection census on the previously graded 40890 development role only."""

from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import valence_assembly_support as oracle
from scripts.discovery import valence_transfer as transfer
from scripts.discovery import writer_balanced_grade as grade
from scripts.discovery import writer_frontier as prior
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_valence_disconnect_20261212")
ROLE = "prospective"
va = oracle.va


def directory(table, keys):
    ids = np.unique(keys)
    tags = transfer.tags(table["data"], table["off"], ids)
    order = np.argsort(tags)
    return table["data"], table["off"], tags[order], ids[order]


def describe(graph, formula, live, archive, blocks, closed, rings):
    atom = graph[0]
    t, nodes, b, r = va.decompose(*graph)
    count = np.bincount(atom[:, 0], minlength=16)
    count[1] += atom[:, 2].sum()
    active = ((formula == count).all(1) & live).reshape(3, 128).any(1)
    keys = np.array([transfer.lookup(k, *archive[:4]) for k in t], int)
    hot = keys >= 0
    exact = np.array([transfer.lookup(k, *blocks) >= 0 for k, _ in b])
    free = np.array([transfer.lookup(k, *closed) >= 0 for _, k in b])
    size = np.array([k[0] for k in t], int)
    links = np.column_stack((keys.reshape(-1, 2), nodes))
    center, loose, _, _ = oracle.hub(links, b, hot, size, exact, free)
    paired = hot.reshape(-1, 2).all(1)
    independent = bool(len(transfer.joints(*graph, archive)))
    covered = size[hot].max(initial=0)
    return dict(
        resolved=True,
        formula=active.any(),
        db_formula=active[0],
        c_formula=active[1],
        w_formula=active[2],
        independent=independent,
        independent_on_formula=independent and active.any(),
        terminal_half=2 * covered >= len(atom),
        terminal_third=3 * covered >= len(atom),
        direct=paired.any(),
        hub=center,
        new_hub=center and not paired.any(),
        loose=loose,
        recursive=exact.all(),
        free=free.all(),
        missing_shape=any(transfer.lookup(k, *rings) < 0 for k in r),
        multiple=len(r) > 1,
        heavy=len(atom) >= 32,
        light=len(atom) < 20,
        charged=atom[:, 3].sum() != 0,
    )


def run():
    io = grade.io
    old = read_receipt(io.ROOT / ROLE / "grade.json", prior.GRADES[ROLE])
    db, x, p = grade.issue.sealed(ROLE, prior.PIN)
    y, _ = grade.judge.prev.openings(ROLE, db)
    family, keys, known, texts, sk = grade.labels.receivers(ROLE)
    require(
        old["owners"] == sha(db.owners) and old["family"] == sha(family) and old["truth"] == sha(keys),
        "changed role",
    )
    hit, _ = grade.target(db, x, sk, keys)
    offered = (hit & np.isfinite(p.external)).any(1)
    use = np.flatnonzero(y["mask_unindexed"])
    require(
        len(use) == 89 and offered[use].sum() == 25 and (known[use] < 0).sum() == 40, "changed population"
    )
    proj = grade.labels.proj
    rows = proj.k1.graph.addresses(proj.k1.graph_cache(), pl.Series("smiles", [texts[i] for i in use]))
    cols = va.io.model.store_columns()
    table = va.load(oracle.ARCHIVE)
    archive = transfer.directory(table, transfer.junction.audit.bank.load(transfer.junction.audit.BANK))
    blocks = directory(table, table["block"][:, 0])
    closed = directory(table, table["block"][:, 1])
    rings = directory(table, table["ring"])
    result = []
    for j, i in enumerate(use):
        row = rows[j]
        if row < 0 or cols["status"][row]:
            result.append(dict(missing_row=True))
            continue
        try:
            d = describe(
                va.io.graph_arrays(cols, row),
                p.formula[p.group[i]],
                np.isfinite(p.external[i]),
                archive,
                blocks,
                closed,
                rings,
            )
        except ValueError as problem:
            if str(problem) != "disconnected drawing":
                raise
            d = dict(disconnected=True)
        result.append(d)
    masks = dict(all=np.ones(len(use), bool), miss=~offered[use], hit=offered[use], tims=y["mask_tims"][use])
    for name, mask in list(masks.items()):
        masks[name + "_known"] = mask & (known[use] >= 0)
        masks[name + "_unknown"] = mask & (known[use] < 0)
    keys = sorted(set().union(*(d.keys() for d in result)))
    counts = {
        name: dict(
            n=int(mask.sum()),
            **{k: int(sum(d.get(k, False) for d, m in zip(result, mask, strict=True) if m)) for k in keys},
        )
        for name, mask in masks.items()
    }
    for k, v in counts.items():
        print(k, v)
    return dict(
        counts=counts,
        prices=prior.PIN,
        grade=prior.GRADES[ROLE],
        archive=oracle.ARCHIVE,
        code=digest(__file__),
        oracle_only=True,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        grade.io.publish(ROOT / "counts.json", scope, **run())
