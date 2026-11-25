"""Freeze served-founder C3 nominations and compare exact held reach at fixed capacity."""

from __future__ import annotations

import argparse
from functools import cache
from itertools import batched
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time

import polars as pl

from casmi import receipt, usage
from casmi.absent.evolve import Parent, prepare_parents
from casmi.absent.live_beam import BeamPolicy, BeamRequest, _observed, nominate_batch
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.chem import metric_keys
from casmi.compile_cache import grant
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_neighbor import SIZES
from scripts.editsearch.c3_neighbor_beam import _init, _observations, _slates
from scripts.editsearch.c3_neighbor_beam_read import _late_truth
from scripts.editsearch.c3_neighbor_inputs import KEY

FORMAT = "c3-macro-benchmark-v1"
LIMIT = 25
RESERVE = 8
POLICY = BeamPolicy(0.)
TERMINAL = BeamPolicy(0., terminal_only=True)
SCHEMA = {"panel": pl.String, "qid": pl.Int64, "rank": pl.UInt8, "mkey": pl.String,
          "smiles": pl.String, "operation": pl.String}


@cache
def _bank(path: Path):
    from casmi.absent.macro_exchange import load_bank

    return load_bank(path)


def _render(tasks, arm: str, data: Path, bank: Path | None):
    began = process_time()
    inputs = []
    for q, founders, old in tasks:
        active = bool(q["formula"]) and not q.get("exclude_from_strict_w1")
        obs = _observed(_observations(data, q["spectra"][:9])) if active else ()
        inputs.append((BeamRequest(1. if active else None, q["formula"] or "", obs, founders, ()), old))
    if arm in ("baseline", "terminal"):
        policy = TERMINAL if arm == "terminal" else POLICY
        drawings = [tuple((x.key, x.smiles, x.move) for x in row.nominees)
                    for row in nominate_batch([q for q, _ in inputs], policy=policy)]
    else:
        if arm == "macro":
            from casmi.absent.macro_edits import propose_macros

            def proposal(q, old):
                return propose_macros(q.founders, q.formula, q.observations, limit=LIMIT, seen=old)
        else:
            from casmi.absent.macro_exchange import propose_exchanges

            assert bank is not None
            motifs = _bank(bank)

            def proposal(q, old):
                return propose_exchanges(q.founders, q.formula, q.observations, motifs, limit=RESERVE, seen=old)

        nominated = [proposal(q, old) if q.p_absent is not None and q.observations else [] for q, old in inputs]
        unique = list(dict.fromkeys(p.smiles for rows in nominated for p in rows))
        keys = dict(zip(unique, metric_keys(unique, workers=1).astype(str), strict=True)) if unique else {}
        drawings = []
        for (q, _), rows in zip(inputs, nominated, strict=True):
            found = {p.key for p in q.founders}
            issued = []
            for item in rows:
                key = keys[item.smiles]
                if key and key not in found:
                    issued.append((key, item.smiles, item.kind))
                    found.add(key)
            drawings.append(issued)
    rows = [{**{k: q[k] for k in KEY}, "rank": rank, "mkey": key, "smiles": smiles, "operation": move}
            for (q, _, _), proposals in zip(tasks, drawings, strict=True)
            for rank, (key, smiles, move) in enumerate(proposals, 1)]
    return rows, process_time() - began


def _task(args):
    return _render(*args)


def _read_draws(draws: Path, stamp: Path, arm: str, q: pl.DataFrame) -> pl.DataFrame:
    meta = read_json(draws / "draws.json")
    limit = RESERVE if arm == "exchange" else LIMIT
    if (meta["config"]["format"] != FORMAT or meta["config"]["arm"] != arm or meta["config"]["limit"] != limit
            or meta["inputs"]["slates"] != receipt.file_digest(stamp)):
        raise ValueError("drawings do not bind the same founder slates and capacity")
    rows = pl.read_parquet(require_digest(draws / "draws.parquet", meta["outputs"]["draws.parquet"]))
    if (rows.schema != SCHEMA or rows.select(*KEY, "mkey").is_duplicated().any()
            or rows.join(q.select(*KEY), on=KEY, how="anti").height
            or not rows["mkey"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
            or rows.group_by(KEY).agg(pl.len().alias("n"), pl.col("rank").min().alias("lo"),
                                     pl.col("rank").max().alias("hi"), pl.col("rank").n_unique().alias("nu"))
            .filter((pl.col("n") != pl.col("hi")) | (pl.col("n") != pl.col("nu")) | (pl.col("hi") > limit)
                    | (pl.col("lo") != 1)).height):
        raise ValueError("nominees have invalid identities, ranks or query membership")
    return rows.sort(*KEY, "rank")


def nominate(data: Path, slate: Path, arm: str, out: Path, baseline: Path | None, bank: Path | None) -> None:
    began = perf_counter()
    with usage.Scope() as scope:
        queries, seeds, _, stamp = _slates(data, slate)
        if dict(queries.group_by("pool").len().iter_rows()) != SIZES or queries.select(KEY).is_duplicated().any():
            raise ValueError("the macro benchmark requires the full signed query denominator")
        if bank is not None:
            require_digest(stamp, read_json(bank / "bank.json")["inputs"]["slates"])
        old = _read_draws(baseline, stamp, "baseline", queries) if baseline is not None else None
        skipped = {} if old is None else {
            key: group["smiles"].to_list() for key, group in old.partition_by(KEY, as_dict=True).items()
        }
        workers = min(4, grant())
        wires = prepare_parents(seeds["smiles"].unique().to_list(), min(2, workers))
        groups = seeds.partition_by(KEY, as_dict=True)

        def batch_args():
            for batch in batched(queries.iter_rows(named=True), 16):
                tasks = []
                for q in batch:
                    ids = tuple(q[name] for name in KEY)
                    group = groups.get(ids)
                    parents = [] if group is None else [Parent(s, k, 1. / r, wires[s])
                                                        for s, k, r in group.select("smiles", "mkey", "rank").iter_rows()]
                    tasks.append((q, parents[:POLICY.founder_limit], skipped.get(ids, ())))
                yield tasks, arm, data, bank

        rows, cpu = [], 0.
        with get_context("forkserver").Pool(workers, initializer=_init) as pool:
            for emitted, used in pool.imap_unordered(_task, batch_args(), chunksize=1):
                rows.extend(emitted)
                cpu += used
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        draws = dest / "draws.parquet"
        pl.DataFrame(rows, schema=SCHEMA).sort(*KEY, "rank").write_parquet(draws)
        inputs = {"slates": stamp}
        if baseline is not None:
            inputs["baseline"] = baseline / "draws.json"
        if bank is not None:
            inputs["motif_bank"] = bank / "bank.json"
        limit = RESERVE if arm == "exchange" else LIMIT
        meta = receipt.receipt(inputs, {"format": FORMAT, "arm": arm, "limit": limit, "workers": workers,
                                       "requests": len(queries), "nominations": len(rows), "call_cpu_s": cpu,
                                       "wall_s": perf_counter() - began, "usage": scope.report()})
        meta["outputs"] = {draws.name: receipt.file_digest(draws)}
        receipt.write(dest / "draws.json", meta)
    print(meta["config"], flush=True)


def _mix(base: pl.DataFrame, ext: pl.DataFrame, *, keep: int, limit: int) -> pl.DataFrame:
    prefix = base.filter(pl.col("rank") <= keep)
    unique = [*KEY, "mkey"]
    extra = ext.join(prefix.select(unique), on=unique, how="anti", maintain_order="left")
    extra = extra.group_by(KEY, maintain_order=True).head(limit - keep)
    active = (pl.concat([prefix, extra, base.filter(pl.col("rank") > keep)])
              .unique(unique, keep="first", maintain_order=True)
              .group_by(KEY, maintain_order=True).head(limit))
    return active.with_columns(rank=pl.col("mkey").cum_count().over(KEY).cast(pl.UInt8))


def read(data: Path, slate: Path, baseline: Path, macro: Path | None, terminal: Path | None,
         exchange: Path | None, out: Path) -> None:
    with usage.Scope() as scope:
        q, _, _, stamp = _slates(data, slate)
        q = q.sort(KEY)
        base = _read_draws(baseline, stamp, "baseline", q)
        arms = {"baseline": base}
        inputs = {"slates": stamp, "baseline": baseline / "draws.json"}
        if terminal is not None:
            arms["terminal"] = _read_draws(terminal, stamp, "terminal", q)
            inputs["terminal"] = terminal / "draws.json"
        if macro is not None:
            extension = _read_draws(macro, stamp, "macro", q)
            inputs["macro"] = macro / "draws.json"
            require_digest(inputs["baseline"], read_json(inputs["macro"])["inputs"]["baseline"])
            arms |= {"macro_extra": extension, "mixed25": _mix(base, extension, keep=LIMIT - RESERVE, limit=LIMIT),
                     "union50": _mix(base, extension, keep=LIMIT, limit=2 * LIMIT)}
        if exchange is not None:
            swaps = _read_draws(exchange, stamp, "exchange", q)
            inputs["exchange"] = exchange / "draws.json"
            require_digest(inputs["baseline"], read_json(inputs["exchange"])["inputs"]["baseline"])
            arms |= {"exchange_extra": swaps, "exchange25": _mix(base, swaps, keep=LIMIT - RESERVE, limit=LIMIT),
                     "exchange33": _mix(base, swaps, keep=LIMIT, limit=LIMIT + RESERVE)}
        held, inputs["clean_truths"] = _late_truth(data, q, read_json(stamp)["config"]["w1"])
        fields = held.select(*KEY, "pool", formula_correct=(pl.col("formula") == pl.col("truth_formula")).fill_null(False))
        reports = []
        for name, arm in arms.items():
            hits = (arm.join(held.select(*KEY, "truth_key"), on=KEY, validate="m:1")
                    .group_by(KEY).agg(n_raw=pl.len(),
                                       raw_rank=pl.col("rank").filter(pl.col("mkey") == pl.col("truth_key")).min()))
            reports.append(fields.join(hits, on=KEY, how="left", validate="1:1").with_columns(
                arm=pl.lit(name), n_raw=pl.col("n_raw").fill_null(0), raw_reach_all=pl.col("raw_rank").is_not_null(),
                raw_reach25=(pl.col("raw_rank") <= LIMIT).fill_null(False)))
        per = pl.concat(reports).sort("arm", *KEY)
        known = per.filter(arm="baseline").select(*KEY, control="raw_reach_all")
        counts = (per.join(known, on=KEY, validate="m:1").group_by("pool", "arm").agg(
            queries=pl.len(), inserted_queries=(pl.col("n_raw") > 0).sum(), nominal_draws=pl.col("n_raw").sum(),
            correct_formula=pl.col("formula_correct").sum(), raw_truths25=pl.col("raw_reach25").sum(),
            raw_truths_all=pl.col("raw_reach_all").sum(), gains=(pl.col("raw_reach_all") & ~pl.col("control")).sum(),
            drops=(~pl.col("raw_reach_all") & pl.col("control")).sum()).sort("pool", "arm"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        output = dest / "per_query.parquet"
        per.write_parquet(output)
        result = receipt.receipt(inputs, {"format": FORMAT, "usage": scope.report(), "arms": counts.to_dicts(),
                                         "limit": LIMIT, "macro_reserved_slots": RESERVE})
        result["outputs"] = {output.name: receipt.file_digest(output)}
        receipt.write(dest / "read.json", result)
    print(counts, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    generate = modes.add_parser("nominate")
    generate.add_argument("--arm", choices=("baseline", "terminal", "macro", "exchange"), required=True)
    generate.add_argument("--baseline", type=Path)
    generate.add_argument("--bank", type=Path)
    measure = modes.add_parser("read")
    measure.add_argument("--baseline", type=Path, required=True)
    measure.add_argument("--macro", type=Path)
    measure.add_argument("--terminal", type=Path)
    measure.add_argument("--exchange", type=Path)
    for cmd in (generate, measure):
        cmd.add_argument("--data", type=Path, default=Path("data"))
        cmd.add_argument("--slates", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.mode == "nominate":
        if (a.arm in ("macro", "exchange")) != (a.baseline is not None):
            parser.error("supplemental generation needs its frozen baseline")
        if (a.arm == "exchange") != (a.bank is not None):
            parser.error("exchange generation requires the signed motif bank")
        nominate(a.data.resolve(), a.slates.resolve(), a.arm, a.out.resolve(), a.baseline, a.bank)
    else:
        read(a.data.resolve(), a.slates.resolve(), a.baseline.resolve(), a.macro, a.terminal, a.exchange, a.out.resolve())


if __name__ == "__main__":
    main()
