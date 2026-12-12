"""Apply the workload census to every historical visible v8 slot, ignoring all scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from scripts.v34.slate_physics import digest, receipt, require
from scripts.v35 import layout_cost as census
from scripts.v35 import layout_cost_inputs as source
from scripts.v35 import layout_cost_plan as planner

PLAN = "99e51b0a8844f10e112e603859e65e3a520f1594b3389aa5d37d701466d983b8"


def roster():
    all_slots = pl.read_parquet(
        source.grid.checked(source.VISIBLE, source.V8), columns=["qid", "ik14", "smiles"]
    )
    require(
        all_slots.height == 200_000
        and all_slots["smiles"].n_unique() == 191275
        and not all_slots.select("qid", "ik14").is_duplicated().any()
        and np.array_equal(np.bincount(all_slots["qid"]), np.full(400, 500)),
        "stale visible archive",
    )
    return all_slots.sort("qid", "ik14")


def coverage(data, cache, fill):
    """Resolve only absent drawings and read exact graph eligibility."""
    from casmi.compile_cache import grant

    names = data.select("smiles").unique(maintain_order=True)
    index = cache.found(names["smiles"])
    missing = names.join(index, on="smiles", how="anti")
    if missing.height:
        require(fill, "missing graph records")
        pos = cache.rows(missing["smiles"], workers=min(3, grant()), chunk=128, commit_rows=2048)
        index = pl.concat([index, missing.with_columns(row=pl.Series(pos).cast(index.schema["row"]))])
    resolved = data.join(index, on="smiles", how="left", validate="m:1", maintain_order="left")
    require(
        not resolved["row"].null_count() and resolved["row"].n_unique() == names.height, "invalid row mapping"
    )
    rows = resolved["row"].to_numpy().astype(np.int64)
    status = cache.columns()["status"][rows]
    summary = dict(
        added=missing.height,
        distinct=names.height,
        status=np.bincount(status).tolist(),
        owner_failures=int(resolved.filter(~np.isin(status, [0, 1]))["qid"].n_unique()),
    )
    print(summary, flush=True)
    return rows, summary


def grid(data, rows, axes, width):
    owner = axes["owner"]
    slot = data["qid"].to_numpy()
    require(np.all(np.bincount(slot) == width), "archive lost an occupied slot")
    missing = np.bincount(slot[rows < 0], minlength=len(np.unique(owner)))
    require((missing < width).all(), "unsupported whole roster")
    request = source.grid.schedule(slot, rows, owner, len(np.unique(owner)))
    require(
        np.array_equal(np.bincount(request["scan_ids"]), width - missing[owner])
        and np.array_equal(np.diff(request["slot_off"]), np.where(rows < 0, 0, np.bincount(owner)[slot]))
        and np.array_equal(
            request["rows"][request["slot_instance"]], np.repeat(rows, np.diff(request["slot_off"]))
        ),
        "missing or repeated graph on an acquisition",
    )
    return dict(
        ids=request["scan_ids"], rows=request["rows"], owner=owner, peaks=axes["peaks"], ions=axes["ions"]
    )


def run(fill):
    from casmi.molstore import mol_cache
    from casmi.usage import process

    previous = json.loads(source.grid.checked(census.OUT / "report.json", planner.CENSUS).read_bytes())
    optimized = json.loads(source.grid.checked(census.OUT / "plan.json", PLAN).read_bytes())
    require(
        digest(Path(census.__file__)) == previous["source"]
        and digest(Path(source.__file__)) == previous["inputs"]
        and digest(Path(planner.__file__)) == optimized["source"]
        and optimized["census"] == planner.CENSUS,
        "census script drift",
    )
    cache = mol_cache()
    require(
        not cache.computed
        and cache.root.name == receipt(source.domains.ROOT, source.slates.PHYSICS)["store"],
        "other chemistry",
    )
    tab = roster()
    rows, support = coverage(tab, cache, fill)
    if fill:
        print(process())
        return
    unsupported = cache.columns()["status"][rows] == 2
    require(
        support["status"] == [199999, 0, 1]
        and tab.filter(unsupported).select("qid", "ik14").rows() == [(127, "MNRVSHWKBBPHRD")],
        "changed historical exception",
    )
    rows[unsupported] = -1
    require(census.check_source() == previous["kernel"], "other packing kernel")
    axes = source.visible(cache)
    require(axes["proof"] == previous["subset"], "other sampled roster")
    g = census.Geometry.build(grid(tab, rows, axes, 500), cache)
    population = g.population()
    scan = axes["owner"] == 127
    p, n = axes["peaks"][scan], axes["ions"][scan]
    nominal, actual = (census.evidence(np.full(len(p), w), p, n) for w in (500, 499))
    missing = {k: int((nominal[k] - actual[k]).sum()) for k in nominal}
    for key, total in previous["visible_width"]["500"].items():
        require(
            population["acquisition"][key]["sum"] + missing[key] == total, "nominal and actual support differ"
        )
    counts = g.evaluate(next(g.groups()), "current")
    dual = [g.evaluate(q, "current") for q in g.groups("count")]
    candidate = planner.coalesce(g.owner[g.ids], g.rows, g.fragments[g.rows], workers=2)
    planner.check(g, candidate)
    width = planner.grouped(g)
    comparison = [width.evaluate(q, "current") for q in candidate]
    require(
        sum(d["pairs"] for d in dual) == counts["pairs"] == sum(d["pairs"] for d in comparison),
        "lost comparisons",
    )
    out = dict(
        source=digest(Path(__file__)),
        parent=PLAN,
        roster=source.V8,
        slots=source.grid_slots(tab),
        coverage=support,
        unavailable=dict(qid=127, ik14="MNRVSHWKBBPHRD", work=missing),
        population=population,
        single=counts,
        count=dual,
        component_width=comparison,
    )
    path = census.OUT / "full.json"
    with path.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(digest(path), process())


if __name__ == "__main__":
    from casmi.usage import Scope

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fill", action="store_true", help="Resolve only uncached drawings and check support"
    )
    with Scope() as usage:
        run(parser.parse_args().fill)
    print(usage.report())
