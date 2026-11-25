"""Compare wider DB founder prefixes at fixed W1 nomination budgets."""
from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.absent.evolve import prepare_parents
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.compile_cache import grant
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_neighbor_beam import (
    BEAM_WIDTH,
    DRAWING,
    FIRST_CAP,
    FORMAT,
    SECOND_CAP,
    _arm,
    _choices,
    _init,
    _issue,
    _search,
    _slates,
)
from scripts.editsearch.c3_neighbor_inputs import KEY
from scripts.editsearch.c3_neighbor_w1 import w1_truths

WIDTHS = (16, 32)
WIDEN_FORMAT = "c3-neighbor-widen-v1"


def _prefixes(founders: pl.DataFrame) -> dict[str, pl.DataFrame]:
    return {f"k{n}": founders.filter((pl.col("source") == "spectral") | (pl.col("rank") <= n)) for n in WIDTHS}


def _block_founders(prefixes):
    return pl.concat([seeds.select(*KEY, "mkey", lane=pl.lit(lane)) for lane, seeds in prefixes.items()])


def _query_tasks(data, queries, seeds, wires, first=None, selected=None):
    founders = seeds.partition_by(KEY, as_dict=True)
    prior = first.partition_by(KEY, as_dict=True) if first is not None else {}
    chosen = selected.partition_by(KEY, as_dict=True) if selected is not None else {}
    for query in queries.iter_rows(named=True):
        key = tuple(query[k] for k in KEY)
        old = founders.get(key)
        if old is None:
            continue
        guides = old.filter((pl.col("source") == "spectral") | (pl.col("rank") <= 8))["smiles"].to_list()
        if selected is None:
            rows = old.to_dicts()
            branches = {f"k{n}": [i for i, row in enumerate(rows) if row["source"] == "spectral" or row["rank"] <= n]
                        for n in WIDTHS}
            seen = {lane: () for lane in branches}
        else:
            guides = guides[:BEAM_WIDTH]
            part = chosen.get(key)
            if part is None:
                continue
            distinct = part.unique("smiles", maintain_order=True).with_row_index("pos")
            joined = part.join(distinct.select("smiles", "pos"), on="smiles", validate="m:1", maintain_order="left")
            rows = distinct.to_dicts()
            branches = {group[0]: v["pos"].to_list() for group, v in joined.partition_by("branch", as_dict=True).items()}
            seen = {lane: prior[key].filter(pl.col("lane") == lane)["smiles"].to_list() for lane in branches}
        yield data, query, rows, branches, [wires[row["smiles"]] for row in rows], [wires[s] for s in guides], seen


def _worker(task):
    remaining, arguments = task
    return _search(*arguments, remaining=remaining)


def _collect(tasks, remaining, workers):
    stats = usage.Workers()
    products = []
    with mp.get_context("forkserver").Pool(workers, initializer=_init) as pool:
        for rows, used in pool.imap_unordered(_worker, ((remaining, t) for t in tasks), chunksize=1):
            products.extend(rows)
            stats.add(used)
    return products, stats.report()


def _check_prefix(data, baseline, slates, seeds):
    source = read_json(slates / "slates.json")
    parent = baseline / "slates.json"
    old = read_json(parent)
    require_digest(baseline / "seeds.parquet", old["outputs"]["seeds.parquet"])
    if source["outputs"]["queries.parquet"] != old["outputs"]["queries.parquet"]:
        raise ValueError("widening changed the signed query acquisitions or formula hypotheses")
    _, prior, _, _ = _slates(data, baseline)
    sort = [*KEY, "rank", "source", "mkey"]
    old_w1 = prior.filter(panel="w1").sort(sort)
    new_k8 = seeds.filter(pl.col("rank") <= 8).sort(sort)
    if not new_k8.equals(old_w1):
        raise ValueError("widening changed the original K8 parent prefix")


def _add_arms(first, second):
    arms = []
    for n in WIDTHS:
        lane = f"k{n}"
        prefix = _arm(first, lane, 1)
        suffix = (_arm(second, lane, 2).join(prefix.group_by(KEY).len().rename({"len": "n"}),
                                           on=KEY, how="left", validate="m:1")
                  .with_columns(rank=pl.col("rank") + pl.col("n").fill_null(0)).drop("n"))
        arms.extend((prefix, suffix))
    return pl.concat(arms).sort(*KEY, "arm", "rank")


def generate(data: Path, baseline: Path, slates: Path, out: Path) -> None:
    queries, candidates, veto, stamp = _slates(data, slates)
    q, seeds = queries.filter(panel="w1"), candidates.filter(panel="w1")
    _check_prefix(data, baseline, slates, seeds)
    if not seeds.filter(pl.col("source") != "spectral")["rank"].is_between(1, max(WIDTHS)).all():
        raise ValueError("the wide slate contains unsupported DB ranks")
    prefixes = _prefixes(seeds)
    blocked = _block_founders(prefixes)
    with usage.Scope() as scope:
        workers = min(grant(), 4)
        wires = prepare_parents(seeds["smiles"].unique().to_list(), min(workers, 2))
        raw_first, s1 = _collect(_query_tasks(data, q, seeds, wires), 2, workers)
        print(f"{len(wires):,} exact founder drawings, {len(raw_first):,} first-round raw rows", flush=True)
        first = _issue(raw_first, blocked, workers)
        del raw_first
        selected = pl.concat([_choices(first.filter(lane=lane), veto, None).with_columns(branch=pl.lit(lane))
                              for lane in prefixes])
        selected = selected.with_columns(rank=pl.col("smiles").cum_count().over(*KEY, "branch").cast(pl.Int64))
        guides = seeds.filter(pl.col("rank") <= 8).group_by(KEY, maintain_order=True).head(BEAM_WIDTH)["smiles"]
        wires = prepare_parents(pl.concat([guides, selected["smiles"]]).unique().to_list(), min(workers, 2))
        raw_second, s2 = _collect(_query_tasks(data, q, seeds, wires, first, selected), 1, workers)
        print(f"{len(raw_second):,} second-round raw rows on the same observed formulas", flush=True)
        second = _issue(raw_second, pl.concat([blocked, first.select(*KEY, "mkey", "lane")]), workers)
        # Stage two can keep different drawings of one key in distinct arms.
        first = first.with_columns(ik14=pl.lit("@") + pl.col("smiles"))
        second = second.with_columns(ik14=pl.lit("@") + pl.col("smiles"))
        arms = _add_arms(first, second)
        draws = (pl.concat([first, second]).filter("terminal").select(*DRAWING).unique([*KEY, "ik14"])
                 .sort(*KEY, "ik14"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        arms.write_parquet(dest / "arms.parquet")
        draws.write_parquet(dest / "candidates.parquet")
        result = receipt.receipt({"baseline": baseline / "slates.json", "slates": stamp,
                                  "beam": Path(__file__).with_name("c3_neighbor_beam.py")},
                                 {"format": WIDEN_FORMAT, "widths": WIDTHS, "caps": [FIRST_CAP, SECOND_CAP],
                                  "scope": scope.report(), "workers_first": s1, "workers_second": s2,
                                  "founder_slots": {lane: len(seeds) for lane, seeds in prefixes.items()}})
        result["outputs"] = {p.name: receipt.file_digest(p) for p in dest.iterdir()}
        receipt.write(dest / "draws.json", result)


def _members(root, meta):
    a = pl.read_parquet(require_digest(root / "arms.parquet", meta["outputs"]["arms.parquet"]))
    c = pl.read_parquet(require_digest(root / "candidates.parquet", meta["outputs"]["candidates.parquet"]))
    members = a.join(c.select(*KEY, "ik14", "mkey"), on=[*KEY, "ik14"], validate="m:1")
    if len(members) != len(a):
        raise ValueError("an arm slot does not address its sealed drawing")
    return members


def read(data: Path, baseline: Path, ledger: Path, control: Path, out: Path) -> None:
    base = baseline / "slates.json"
    stamp = ledger / "draws.json"
    policy, result = read_json(base), read_json(stamp)
    control_path = control / "draws.json"
    fixed = read_json(control_path)
    if (result["config"]["format"] != WIDEN_FORMAT or result["inputs"]["baseline"] != receipt.file_digest(base)
            or fixed["config"]["format"] != FORMAT or fixed["config"]["phase"] != "second"
            or fixed["inputs"]["slates"] != receipt.file_digest(base) or "first_scores" in fixed["inputs"]):
        raise ValueError("the K8 fixed-proxy control does not bind the widened experiment's signed baseline")
    q = pl.read_parquet(require_digest(baseline / "queries.parquet", policy["outputs"]["queries.parquet"])).filter(panel="w1")
    previous = _members(control, fixed).filter((pl.col("panel") == "w1") & (pl.col("arm") == "proxy"))
    compared = pl.concat([previous.with_columns(arm=pl.lit("k8")), _members(ledger, result)])
    if compared.select(*KEY, "arm", "mkey").is_duplicated().any():
        raise ValueError("a beam arm repeats an exact metric key")
    truth = w1_truths(data, q, binding=policy["config"]["w1"]).select(*KEY, truth="mkey")
    ranks = (compared.join(truth, on=KEY, validate="m:1").group_by(*KEY, "arm")
             .agg(issued=pl.len(), first_rank=pl.col("rank").filter((pl.col("mkey") == pl.col("truth"))
                                                                  & (pl.col("round") == 1)).min(),
                  rank=pl.col("rank").filter(pl.col("mkey") == pl.col("truth")).min()))
    summary = []
    grid = q.select(*KEY, "subset").join(pl.DataFrame({"arm": ["k8", *[f"k{x}" for x in WIDTHS]]}), how="cross")
    per_bag = (grid.join(ranks, on=[*KEY, "arm"], how="left", validate="1:1")
               .with_columns(issued=pl.col("issued").fill_null(0), first=pl.col("first_rank").is_not_null(),
                             found=pl.col("rank").is_not_null(), at25=(pl.col("rank") <= 25).fill_null(False)))
    for name, group in [("all", per_bag), *[(pool[0], g) for pool, g in per_bag.partition_by("subset", as_dict=True).items()]]:
        prefix = group.filter(arm="k8").select(*KEY, base="found", base25="at25")
        detail = (group.join(prefix, on=KEY, validate="m:1").group_by("arm").agg(
            queries=pl.len(), mean_issued=pl.col("issued").mean(), first=pl.col("first").sum(), at25=pl.col("at25").sum(),
            reach=pl.col("found").sum(), gains=(pl.col("found") & ~pl.col("base")).sum(),
            losses=(~pl.col("found") & pl.col("base")).sum(), gains25=(pl.col("at25") & ~pl.col("base25")).sum(),
            losses25=(~pl.col("at25") & pl.col("base25")).sum()).with_columns(pool=pl.lit(name)))
        summary.extend(detail.sort("arm").to_dicts())
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as stage:
        output = stage / "per-query.parquet"
        per_bag.sort(*KEY, "arm").write_parquet(output)
        info = receipt.receipt({"baseline": base, "control": control_path, "draws": stamp}, {"summary": summary})
        info["outputs"] = {output.name: receipt.file_digest(output)}
        receipt.write(stage / "read.json", info)
    print(pl.DataFrame(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    subs = parser.add_subparsers(dest="phase", required=True)
    subs.add_parser("generate").add_argument("--slates", type=Path, required=True)
    audit = subs.add_parser("read")
    audit.add_argument("--ledger", type=Path, required=True)
    audit.add_argument("--control", type=Path, required=True)
    a = parser.parse_args()
    if a.phase == "generate":
        generate(a.data.resolve(), a.baseline, a.slates, a.out)
    else:
        read(a.data.resolve(), a.baseline, a.ledger, a.control, a.out)


if __name__ == "__main__":
    main()
