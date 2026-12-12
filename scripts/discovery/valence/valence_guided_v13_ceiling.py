"""Aggregate-only post-grade reach for masks absent from all ship_raw positions."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import novel_witness as inverse
from scripts.discovery import valence_guided_grade as ref
from scripts.discovery import valence_guided_v13 as issue
from scripts.discovery.refit_model_data import digest, require

GRADE = "bf5f966b4d8797cb4fbb1aa78a22edfa174ee3f4ea589a2e9ee011c4aa5637ad"


def residual():
    checked(issue.ROOT / "grade.json", GRADE)
    owners, rows, _, loc, _ = issue.menu.literal(("mk",))
    ids, keys, _, controls, cells = ref.prior("history")
    require(np.array_equal(owners, ids), "changed owner order")
    hit = rows["mk"].to_numpy().astype("S14") == keys[loc[0]]
    absent = np.bincount(loc[0][hit], minlength=len(owners)) == 0
    require(
        absent.sum() == 53 and (absent & cells["np"]).sum() == 2 and (absent & cells["enveda"]).sum() == 17,
        "wrong v13 control",
    )
    return ids, keys, absent & (cells["np"] | cells["enveda"]), controls


def exposed(ids, keys, missing, columns):
    raw = inverse.inputs.raw("history")
    _, masks, names, text, _ = inverse.observed_issue_grade.history(raw)
    require(
        np.array_equal(raw.ids, ids)
        and np.array_equal(keys, np.asarray(names, dtype="S14"))
        and masks["c3"][missing].all(),
        "unaligned targets",
    )
    require(np.array_equal(raw.banned, inverse.observed_search.exclusions("history")), "wrong exclusions")
    root = inverse.ceiling.ROOT
    doc = json.loads(checked(root / "audit.json", inverse.PIN).read_bytes())
    table = (
        pl.read_parquet(checked(root / "postgrade.parquet", doc["sha"]))
        .filter(pl.col("role") == "history")
        .sort("case")
    )
    require(np.array_equal(table["case"], inverse.ceiling.read()["history_owner"][masks["c3"]]), "case order")
    cases = table.filter(pl.Series(missing[masks["c3"]])).to_dicts()
    targets = inverse.ion_bridge_graph.addresses(
        inverse.graph_cache(), pl.Series("smiles", [text[i] for i in np.flatnonzero(missing)])
    )
    require(np.all(targets >= 0) and not columns["status"][targets].any(), "absent target drawing")
    graphs = [inverse.edits.inputs(inverse.io.graph_arrays(columns, row)) for row in targets]
    return cases, graphs, set(raw.banned)


def run():
    ids, keys, missing, controls = residual()
    columns = inverse.ion_bridge_graph.columns()
    cases, graphs, banned = exposed(ids, keys, missing, columns)
    grid = inverse.observed_search.catalogue()
    flags = inverse.index._read("flags")
    store = inverse.DigestStore()
    store.check()
    identities = store.identity[: grid.off[-1]]
    require(len(flags) == len(identities) == grid.off[-1], "changed parent store")
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        groups = list(pool.map(inverse.reverse, graphs))
    wanted = np.unique(np.concatenate([r[2] for r in groups if r is not None]))
    candidates = inverse.lookup(identities, wanted[wanted > 0])
    g = np.searchsorted(grid.off, candidates, side="right") - 1
    visible = candidates[
        (candidates < grid.off[g] + grid.reps[g]) & ((flags[candidates] & inverse.isomers.RADICAL) == 0)
    ]
    counts = {}
    for i, case, group in zip(np.flatnonzero(missing), cases, groups, strict=True):
        x = inverse.forward(visible, identities, flags, grid, columns, banned, case, group)
        line = {
            k: x[k] for k in ("n", "any", "curated", "small_group", "visible_parents", "attempts", "refused")
        }
        line.update({k: v[i] for k, v in controls.items()})
        line["either"] = line["duplex"] or line["balanced"]
        line["either_external"] = line["duplex_external"] or line["balanced_external"]
        line["parent_only"] = x["any"] and not line["either"]
        cell = counts.setdefault(case["source"], {})
        for k, v in line.items():
            cell[k] = cell.get(k, 0) + int(v)
    print(counts)
    return dict(program=digest(__file__), grade=GRADE, oracle=True, allow_promotion=False, counts=counts)


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        issue.IO.publish(issue.ROOT / "ceiling.json", scope, **run())
