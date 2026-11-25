"""Issue and read fixed-budget blind clean-z structures from ranked formulas."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import replace
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.absent.evolve import Parent, prepare_parents
from casmi.absent.live_beam import BeamRequest, _observed, nominate_batch
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.compile_cache import grant
from casmi.data.catalogue_variants import FILENAME
from casmi.eval.candidates import drawing_variants
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_read import _truth_path
from scripts.editsearch.c3_macro_benchmark import LIMIT, POLICY, _read_draws
from scripts.editsearch.c3_neighbor_beam import _init, _observations, _slates
from scripts.editsearch.c3_neighbor_inputs import C3
from scripts.foundations.msg_audit import MSG, PPM, SOURCE, VARIANT, catalogue_nominees
from scripts.iso_rag.c1_census import output

FORMAT = "c3-formula-reach-v1"
DIAGNOSIS = Path("tmp/c3_formula_20261125/diagnosis/stage/stage.json")
POOLS = {"z_np": 204, "z_other": 534}
FORMULA_ARMS = ("guard", "precursor", "right", "perm")
EXTRA_ARMS = ("reserved", "reserved_perm", "reserved_matched")
DIRECT = 8
DIRECT_POLICY = "variant first, then optional mass-only MSG"
REQUEST = ["qid", "formula", "founder_cap", "draw_cap"]
DRAW = {"qid": pl.Int64, "formula": pl.String, "founder_cap": pl.Int64, "draw_cap": pl.Int64,
        "rank": pl.UInt8, "mkey": pl.String, "smiles": pl.String, "operation": pl.String}
CANDIDATE = ["qid", "mkey", "formula", "smiles", "source", "operation"]


def _arm_names(arms: tuple[str, ...]) -> tuple[str, ...]:
    return (*arms, *(f"{arm}_msg" for arm in arms), "msg_only")


ARMS = _arm_names(FORMULA_ARMS)


def _plans(queries: pl.DataFrame, ranks: pl.DataFrame, cap: int, arms: tuple[str, ...] = FORMULA_ARMS) -> pl.DataFrame:
    guard = (queries.select("qid", "formula").drop_nulls().filter(pl.col("formula") != "")
             .with_columns(arm=pl.lit("guard"), formula_rank=pl.lit(1, pl.UInt32),
                           founder_cap=pl.lit(POLICY.founder_limit, pl.Int64), draw_cap=pl.lit(LIMIT, pl.Int64)))
    active_arms = {"precursor", *arms[1:]}
    active = ranks.filter(pl.col("arm").is_in(active_arms)).sort("qid", "arm", "rank")
    if (set(active["arm"]) != active_arms
            or active.select("qid", "arm", "formula").is_duplicated().any()
            or active.join(queries.select("qid"), on="qid", how="anti").height
            or (active["formula"].str.len_bytes() == 0).any()
            or active.null_count().sum_horizontal().item()
            or not active["score"].is_finite().all()):
        raise ValueError("invalid ranked formula membership")
    if (active.filter(pl.col("rank") != pl.col("formula").cum_count().over("qid", "arm")).height
            or active.group_by("qid", "formula").len().filter(pl.col("len") != len(active_arms)).height):
        raise ValueError("ranked formula arms must share a contiguous ordering of an identical formula menu")
    n, r = pl.col("n"), pl.col("formula_rank")
    ranked = (active.filter(pl.col("arm").is_in(arms[1:]) & (pl.col("rank") <= cap)).rename({"rank": "formula_rank"})
              .with_columns(n=pl.len().over("qid", "arm").cast(pl.Int64)).with_columns(
                  founder_cap=POLICY.founder_limit // n + (r <= POLICY.founder_limit % n).cast(pl.Int64),
                  draw_cap=LIMIT // n + (r <= LIMIT % n).cast(pl.Int64)).select(guard.columns))
    return pl.concat([guard, ranked]).sort("qid", "arm", "formula_rank")


def _query_scope(queries: pl.DataFrame) -> pl.DataFrame:
    return queries.select("qid", "pool", "stratum", "query_mass")


def _catalogue(data: Path, queries: pl.DataFrame, source: dict[str, Path], workers: int) -> pl.DataFrame:
    """Only deposited structure labels and measured neutral mass enter either direct lane."""
    masses = queries.select("qid", "query_mass").drop_nulls()
    source_seal = source["msg_source"]
    src = output(source_seal.parent, read_json(source_seal), MSG)
    structures = pl.read_parquet(src, columns=["smiles", "formula"])
    msg = catalogue_nominees(structures, masses, workers).with_columns(source=pl.lit("msg"))
    db = data / "db/structures.parquet"
    store = drawing_variants(source["variants"], database=db)
    if store is None:
        raise ValueError("blind formula reach requires the live drawing variant companion")
    variants = (store.windows(masses, PPM, workers=workers).join(masses, on="qid", validate="m:1")
                .with_columns(abs_ppm=(pl.col("mono") / pl.col("query_mass") - 1).abs() * 1e6,
                              source=pl.lit("variant")))
    columns = ["qid", "source", "formula", "metric_key", "smiles", "abs_ppm"]
    candidates = (pl.concat([msg.select(columns), variants.select(columns)]).rename({"metric_key": "mkey"})
                  .sort("qid", "source", "abs_ppm", "mkey", "smiles")
                  .unique(["qid", "source", "mkey"], keep="first", maintain_order=True)
                  .with_columns(operation=pl.lit("10ppm_catalogue")))
    return candidates


def _replay_direct(root: Path, queries: pl.DataFrame, inputs: dict[str, Path]) -> pl.DataFrame:
    """Verify the K1 physical roster and source commitments before replaying label-free direct rows."""
    old = read_json(root / "nomination.json")
    expected = {"format": FORMAT, "formula_cap": 1, "founder_cap": POLICY.founder_limit,
                "draw_cap": LIMIT, "direct_cap": DIRECT, "direct_policy": DIRECT_POLICY}
    if any(old["config"].get(k) != v for k, v in expected.items()):
        raise ValueError("direct replay expects the same K1 structure policy")
    for role, path in inputs.items():
        if role != "ranking":
            require_digest(path, old["inputs"][role])
    msg_source = inputs["msg_source"]
    output(msg_source.parent, read_json(msg_source), MSG)
    roster = pl.read_parquet(output(root, old, "queries.parquet"))
    if not roster.equals(_query_scope(queries)):
        raise ValueError("direct replay roster differs from the current measured query scope")
    direct = pl.read_parquet(output(root, old, "direct.parquet"))
    if (direct.select("qid", "source", "mkey").is_duplicated().any()
            or not direct["source"].is_in(["variant", "msg"]).all()
            or direct.join(roster.select("qid").with_columns(pl.col("qid").cast(pl.Int64)), on="qid", how="anti").height):
        raise ValueError("direct replay contains rows outside the sealed source and query policy")
    return direct


def _draw_batch(batch: list) -> tuple[list[tuple], dict]:
    budgets = {}
    for row in batch:
        budgets.setdefault(row[2:4], []).append(row)
    draws = []
    for (founder_cap, draw_cap), work in budgets.items():
        policy = replace(POLICY, founder_limit=founder_cap, limit=draw_cap)
        requests = [BeamRequest(1., formula, observations, founders, ())
                    for (_, formula, _, _, observations, founders) in work]
        for (qid, formula, _, _, _, _), result in zip(work, nominate_batch(requests, policy=policy), strict=True):
            draws.extend((qid, formula, founder_cap, draw_cap, rank, item.key, item.smiles, item.move)
                         for rank, item in enumerate(result.nominees, 1))
    return draws, usage.process()


def _beam(data: Path, queries: pl.DataFrame, seeds: pl.DataFrame, plans: pl.DataFrame, archive: pl.DataFrame,
          workers: int) -> tuple[pl.DataFrame, dict]:
    incumbent = queries.select("qid", "formula").drop_nulls().with_columns(
        founder_cap=pl.lit(POLICY.founder_limit, pl.Int64), draw_cap=pl.lit(LIMIT, pl.Int64))
    replay = archive.join(incumbent, on="qid", validate="m:1").select(*DRAW)
    if len(replay) != len(archive):
        raise ValueError("a registered baseline drawing lacks its incumbent formula")
    seen = plans.select(REQUEST).unique().sort(REQUEST)
    todo = seen.join(incumbent, on=REQUEST, how="anti").sort(REQUEST)
    census = {"distinct_requests": len(seen), "archival_requests": len(seen) - len(todo), "new_requests": len(todo)}
    if todo.is_empty():
        return replay, census
    qids = todo.select("qid").unique()
    seeds = seeds.join(qids, on="qid", how="semi", maintain_order="left")
    wires = prepare_parents(seeds["smiles"].unique().to_list(), min(2, workers))
    founders = {qid: [Parent(s, k, 1. / r, wires[s]) for s, k, r in group.select("smiles", "mkey", "rank").iter_rows()]
                for (qid,), group in seeds.group_by("qid", maintain_order=True)}
    scans = dict(queries.select("qid", "spectra").iter_rows())
    physical = hashlib.sha256()

    def tasks():
        for (qid,), menu in todo.group_by("qid", maintain_order=True):
            parents = founders.get(qid)
            if not parents:
                continue
            observations = _observed(_observations(data, scans[qid][:9]))
            if not observations:
                continue
            physical.update(qid.to_bytes(8, "little", signed=True))
            physical.update(len(observations).to_bytes(4, "little"))
            for adduct, peaks in observations:
                physical.update(adduct.encode() + b"\0" + len(peaks).to_bytes(4, "little"))
                physical.update(peaks.astype("<f8", copy=False).tobytes())
            for plan in menu.select(REQUEST).iter_rows():
                yield (*plan, observations, parents[:plan[2]])

    # Evaluate deterministic bounded waves. Keep SpectrumStore mappings on the submitting side.
    # Materialize the small task list here so the forkserver feeder never races its receipt digest.
    pending = list(tasks())
    stats = usage.Workers()
    generated = []
    if pending:
        with get_context("forkserver").Pool(workers, initializer=_init) as pool:
            for batch, used in pool.imap_unordered(_draw_batch, batched(pending, 16), chunksize=1):
                generated.extend(batch)
                stats.add(used)
    active = pl.DataFrame(generated, schema=DRAW, orient="row")
    return pl.concat([replay, active]).sort(*REQUEST, "rank"), census | {
        "active_requests": len(pending), "selected_peaks_sha256": physical.hexdigest(), "workers": stats.report()}


def _issue(plans: pl.DataFrame, beam: pl.DataFrame, direct: pl.DataFrame,
           arms: tuple[str, ...] = FORMULA_ARMS, direct_cap: int = DIRECT) -> pl.DataFrame:
    generated = (plans.join(beam, on=REQUEST, validate="m:m").sort("qid", "arm", "formula_rank", "rank")
                 .with_columns(source=pl.lit("beam")).select("arm", *CANDIDATE)
                 .unique(["qid", "arm", "mkey"], keep="first", maintain_order=True)
                 .with_columns(order=pl.col("mkey").cum_count().over("qid", "arm")))
    source = direct.with_columns(priority=(pl.col("source") == "msg").cast(pl.Int8))
    out = []
    for base_arm in arms:
        raw = generated.filter(arm=base_arm).select(*CANDIDATE, "order")
        prefix = raw.filter(pl.col("order") <= LIMIT - direct_cap).select(CANDIDATE)
        tail = raw.filter(pl.col("order") > LIMIT - direct_cap).select(CANDIDATE)
        for add_msg in (False, True):
            lane = source if add_msg else source.filter(source="variant")
            additions = (lane.sort("qid", "priority", "abs_ppm", "mkey", "smiles").select(CANDIDATE)
                         .join(prefix.select("qid", "mkey"), on=["qid", "mkey"], how="anti", maintain_order="left")
                         .unique(["qid", "mkey"], keep="first", maintain_order=True)
                         .group_by("qid", maintain_order=True).head(direct_cap))
            arm = f"{base_arm}_msg" if add_msg else base_arm
            out.append(pl.concat([prefix, additions, tail]).with_columns(arm=pl.lit(arm)))
    out.append(source.filter(source="msg").sort("qid", "abs_ppm", "mkey", "smiles").select(CANDIDATE)
               .with_columns(arm=pl.lit("msg_only")))
    group = ["qid", "arm"]
    return (pl.concat(out).unique([*group, "mkey"], keep="first", maintain_order=True)
            .group_by(group, maintain_order=True).head(LIMIT)
            .with_columns(rank=pl.col("mkey").cum_count().over(group).cast(pl.UInt8)).sort(*group, "rank"))


def nominate(data: Path, slates: Path, baseline: Path, ranks_path: Path, rank_seal: Path,
             cap: int, out: Path, *, arms: tuple[str, ...] = FORMULA_ARMS, direct_replay: Path | None = None) -> None:
    with usage.Scope() as scope:
        q, seeds, veto, seal = _slates(data, slates)
        clean = q.filter(panel="clean_z").sort("qid")
        if dict(clean.group_by("pool").len().iter_rows()) != POOLS or clean["qid"].is_duplicated().any():
            raise ValueError("expected all 738 blind clean-z bags")
        rank_meta = read_json(rank_seal)
        if rank_meta["config"]["format"] != "c3-formula-rank-v1":
            raise ValueError("expected a sealed MS2 formula rank tape")
        require_digest(data / C3 / "manifest.json", rank_meta["inputs"]["c3"])
        diagnosis = require_digest(data / DIAGNOSIS, rank_meta["inputs"]["diagnosis"])
        require_digest(seal, read_json(diagnosis)["inputs"]["slates"])
        rank_tape = require_digest(ranks_path, rank_meta["outputs"]["ranks.parquet"])
        if "arms" in rank_meta["config"] and not set(arms[1:]).issubset(rank_meta["config"]["arms"]):
            raise ValueError("the signed rank receipt does not offer the requested formula arm")
        ranks = pl.read_parquet(rank_tape, columns=["qid", "arm", "formula", "rank", "score"])
        plans = _plans(clean, ranks, cap, arms)
        archive = _read_draws(baseline, seal, "baseline", q).filter(panel="clean_z")
        workers = min(grant(), 4)
        founders = seeds.filter(panel="clean_z")
        if founders["mkey"].is_in(veto.implode()).any():
            raise ValueError("protected structure entered a clean-z beam")
        source = {"msg_source": data / SOURCE / "manifest.json", "variants": data / "db" / FILENAME}
        inputs = source | {"slates": seal, "archive": baseline / "draws.json", "ranking": rank_seal,
                           "diagnosis": diagnosis, "panel": data / C3 / "manifest.json", "guard": data / C3 / "guard_keys.parquet"}
        if direct_replay is None:
            direct = _catalogue(data, clean, source, workers)
        else:
            direct = _replay_direct(direct_replay, clean, inputs)
            inputs["direct_replay"] = direct_replay / "nomination.json"
        beam, beam_usage = _beam(data, clean, founders, plans, archive, workers)
        issued = _issue(plans, beam, direct, arms)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        tables = {"queries.parquet": _query_scope(clean), "plans.parquet": plans,
                  "beam.parquet": beam, "direct.parquet": direct, "issued.parquet": issued}
        for name, table in tables.items():
            table.write_parquet(dest / name)
        result = receipt.receipt(inputs, {"format": FORMAT, "formula_cap": cap, "founder_cap": POLICY.founder_limit,
                                         "draw_cap": LIMIT, "direct_cap": DIRECT, "arms": _arm_names(arms),
                                         "direct_policy": DIRECT_POLICY,
                                         "beam": beam_usage, "scope": scope.report()})
        result["outputs"] = {name: receipt.file_digest(dest / name) for name in tables}
        receipt.write(dest / "nomination.json", result)
    print({"bags": len(clean), "candidate_rows": len(issued), "beam": beam_usage}, flush=True)


def _endpoint(queries: pl.DataFrame, plans: pl.DataFrame, beam: pl.DataFrame, issued: pl.DataFrame,
              direct: pl.DataFrame, arms: tuple[str, ...] = ARMS) -> pl.DataFrame:
    arms_frame = pl.DataFrame({"arm": arms}).with_columns(base_arm=pl.col("arm").str.strip_suffix("_msg"))
    formula_hits = (plans.join(queries.select("qid", formula="truth_formula"), on=["qid", "formula"], how="semi")
                    .select("qid", base_arm="arm", truth_formula_rank="formula_rank"))
    truth = queries.select("qid", "truth_key")
    beam_hits = (beam.join(truth, left_on=["qid", "mkey"], right_on=["qid", "truth_key"], how="semi")
                 .select(REQUEST).unique().join(plans, on=REQUEST, validate="1:m")
                 .select("qid", base_arm="arm").unique().with_columns(beam_available=pl.lit(True)))
    pairs = (issued.join(truth, on="qid", validate="m:1").with_columns(hits=pl.col("mkey") == pl.col("truth_key"))
             .group_by("qid", "arm").agg(issued=pl.len(),
                 generated=pl.col("source").eq("beam").sum(),
                 rank=pl.col("rank").filter("hits").min(),
                 beam_hit=(pl.col("hits") & pl.col("source").eq("beam")).any(),
                 variant_hit=(pl.col("hits") & pl.col("source").eq("variant")).any(),
                 msg_hit=(pl.col("hits") & pl.col("source").eq("msg")).any()))
    direct_hits = (direct.join(truth, left_on=["qid", "mkey"], right_on=["qid", "truth_key"], how="semi")
                   .group_by("qid").agg(any_variant=pl.col("source").eq("variant").any(),
                                         any_msg=pl.col("source").eq("msg").any()))
    return (queries.select("qid", "pool", "family").join(arms_frame, how="cross")
            .join(pairs, on=["qid", "arm"], how="left", validate="1:1")
            .join(formula_hits, on=["qid", "base_arm"], how="left", validate="m:1")
            .join(beam_hits, on=["qid", "base_arm"], how="left", validate="m:1")
            .join(direct_hits, on="qid", how="left", validate="m:1")
            .with_columns(pl.col("issued", "generated").fill_null(0),
                          pl.col("beam_available", "beam_hit", "variant_hit", "msg_hit", "any_variant", "any_msg").fill_null(False),
                          exact=pl.col("rank").is_not_null(), formula_hit=pl.col("truth_formula_rank").is_not_null())
            .with_columns(c3_outside_direct=pl.col("beam_hit") & ~pl.col("any_variant") & ~pl.col("any_msg"))
            .drop("base_arm").sort("pool", "qid", "arm"))


def _summary(per_query: pl.DataFrame) -> dict:
    counts = (per_query.group_by("pool", "arm").agg(queries=pl.len(),
              **{name: pl.col(name).sum() for name in ("formula_hit", "exact", "beam_available", "beam_hit", "variant_hit", "msg_hit",
                                                      "c3_outside_direct", "any_variant", "any_msg")},
              mean_issued=pl.col("issued").mean(), mean_generated=pl.col("generated").mean()).sort("pool", "arm"))
    contrasts = [("right", "guard"), ("right", "precursor"), ("right", "perm"), ("right_msg", "guard_msg"),
                 ("right_msg", "right"), ("guard_msg", "guard"), ("reserved_matched", "reserved_perm")]
    for arm in EXTRA_ARMS:
        contrasts.extend([(arm, "guard"), (f"{arm}_msg", "guard_msg"), (f"{arm}_msg", arm)])
    measures = ("exact", "beam_hit", "c3_outside_direct")
    available = set(per_query["arm"])
    paired = []
    for right, left in contrasts:
        if not {right, left} <= available:
            continue
        ref = per_query.filter(arm=left).select("qid", *[pl.col(m).alias(f"base_{m}") for m in measures])
        joined = per_query.filter(arm=right).join(ref, on="qid", validate="1:1")
        for (pool,), part in joined.group_by("pool", maintain_order=True):
            differences = part.select("family", *((pl.col(m).cast(pl.Int64) - pl.col(f"base_{m}").cast(pl.Int64)).alias(m)
                                                   for m in measures))
            delta = differences.select(measures).to_numpy()
            families = differences.group_by("family").agg(pl.col(*measures).sum(), n=pl.len()).sort("family")
            n, population = families["n"].to_numpy(), families.select(measures).to_numpy()
            rng = np.random.default_rng(0)
            samples = np.empty((4000, len(measures)))
            for start in range(0, len(samples), 128):
                batch = samples[start:start + 128]
                idx = rng.integers(len(families), size=(len(batch), len(families)))
                batch[:] = population[idx].sum(axis=1) / n[idx].sum(axis=1, keepdims=True)
            ci = np.quantile(samples, (.025, .975), axis=0).T
            for i, measure in enumerate(measures):
                paired.append({"pool": pool, "right": right, "left": left, "metric": measure, "families": len(families),
                               "delta": float(delta[:, i].mean()), "ci95": ci[i].tolist(),
                               "gains": int((delta[:, i] > 0).sum()), "losses": int((delta[:, i] < 0).sum())})
    return {"arms": counts.to_dicts(), "paired": paired}


def _direct_sensitivity(held: pl.DataFrame, plans: pl.DataFrame, beam: pl.DataFrame, direct: pl.DataFrame,
                        primary: pl.DataFrame, arms: tuple[str, ...]) -> list[dict]:
    """Replay saved candidates under larger shared direct reserves at the same total limit."""
    msg_arms = tuple(arm for arm in arms if arm.endswith("_msg"))
    base_arms = tuple(arm.removesuffix("_msg") for arm in msg_arms)
    fields = ("exact", "beam_hit", "msg_hit", "c3_outside_direct")
    old = primary.filter(pl.col("arm").is_in(msg_arms)).select("qid", "arm", *fields, "generated", "issued")
    reports = []
    for cap in (DIRECT + 1, DIRECT + 2):
        # The reconstruction uses only the sealed rows. Held labels enter the endpoint join.
        issued = _issue(plans, beam, direct, base_arms, direct_cap=cap)
        alternate = _endpoint(held, plans, beam, issued, direct, msg_arms)
        joined = alternate.join(old, on=["qid", "arm"], validate="1:1", suffix="_old")
        movement = {}
        for field in fields:
            before, after = pl.col(f"{field}_old"), pl.col(field)
            movement[f"{field}_gains"] = (after & ~before).sum()
            movement[f"{field}_drops"] = (before & ~after).sum()
        totals = (joined.group_by("pool", "arm").agg(pl.len().alias("queries"), pl.col(*fields).sum(),
                 generated_slot_delta=(pl.col("generated").cast(pl.Int64) - pl.col("generated_old").cast(pl.Int64)).sum(),
                 total_slot_delta=(pl.col("issued").cast(pl.Int64) - pl.col("issued_old").cast(pl.Int64)).sum(),
                 **movement).sort("pool", "arm"))
        reports.extend({"direct_cap": cap, **row} for row in totals.to_dicts())
    return reports


def _archived_msg(data: Path, queries: pl.DataFrame, direct: pl.DataFrame) -> tuple[dict, Path]:
    folder = data / VARIANT
    stamp = folder / "manifest.json"
    path = output(folder, read_json(stamp), "queries.parquet")
    links = ["qid", "truth_key", "truth_formula", "query_mass"]
    archived = pl.read_parquet(path, columns=[*links, "nomination_reached", "added_to_archived"]).sort("qid")
    if not archived.select(links).equals(queries.filter(pool="z_np").select(links).sort("qid")):
        raise ValueError("historical MSG scope and blind run differ in the measured z_np population")
    hits = direct.filter(source="msg").join(archived.select("qid", "truth_key", "truth_formula"),
               left_on=["qid", "mkey", "formula"], right_on=["qid", "truth_key", "truth_formula"], how="semi")
    reached = archived.select("qid", base=pl.col("nomination_reached") | pl.col("added_to_archived"))
    counts = reached.with_columns(msg=pl.col("qid").is_in(hits["qid"].implode())).select(
        archive=pl.col("base").sum(), msg=pl.col("msg").sum(),
        added=(pl.col("msg") & ~pl.col("base")).sum(), union=(pl.col("msg") | pl.col("base")).sum())
    return counts.row(0, named=True), stamp


def read(data: Path, nomination: Path, out: Path) -> None:
    from scripts.editsearch.c3_formula_rank import _families

    with usage.Scope() as scope:
        stamp = nomination / "nomination.json"
        registered = read_json(stamp)
        if registered["config"]["format"] != FORMAT:
            raise ValueError("expected the sealed blind formula nomination ledger")
        arms = tuple(registered["config"]["arms"])
        base_arms = tuple(arm for arm in arms if not arm.endswith("_msg") and arm != "msg_only")
        if (not base_arms or base_arms[0] != "guard" or arms != _arm_names(base_arms)
                or registered["config"].get("direct_cap") != DIRECT):
            raise ValueError("invalid signed formula reach arms or primary direct cap")
        parent = require_digest(data / C3 / "manifest.json", registered["inputs"]["panel"])
        files = {name: output(nomination, registered, name) for name in registered["outputs"]}
        q = pl.read_parquet(files["queries.parquet"])
        plans = pl.read_parquet(files["plans.parquet"])
        beam = pl.read_parquet(files["beam.parquet"])
        issued = pl.read_parquet(files["issued.parquet"])
        direct = pl.read_parquet(files["direct.parquet"])
        if (issued.select("qid", "arm", "mkey").is_duplicated().any() or (issued["rank"] > LIMIT).any()
                or not issued["arm"].is_in(arms).all() or not plans["arm"].is_in(base_arms).all()):
            raise ValueError("the sealed candidate issue exceeded its exact-key or row budget")
        # Every candidate and plan has been bound before opening the held keys and formulas.
        truth_path = _truth_path(data / C3)
        truth = (pl.scan_parquet(truth_path).filter(panel="clean_z").filter(pl.col("pool").is_in(list(POOLS)))
                 .select(pl.col("qid").cast(pl.Int64), "pool", truth_key="mkey", truth_formula="formula").collect().sort("qid"))
        if not truth.select("qid", "pool").equals(q.select("qid", "pool")):
            raise ValueError("held truth roster differs from the issued query roster")
        guard = require_digest(data / C3 / "guard_keys.parquet", registered["inputs"]["guard"])
        if not truth["truth_key"].is_in(pl.read_parquet(guard, columns=["mkey"])["mkey"].implode()).all():
            raise ValueError("the signed founder guard lacks a clean-z truth identity")
        panels = data / C3 / "panels.json"
        require_digest(panels, read_json(parent)["inputs"][str(panels.resolve())])
        scaffold, families = _families(panels, q)
        groups = families.select("qid", family=pl.when(pl.col("scaffold").str.len_chars() > 0)
                                 .then("scaffold").otherwise("key"))
        held = q.join(truth, on=["qid", "pool"], validate="1:1").join(groups, on="qid", validate="1:1")
        per_query = _endpoint(held, plans, beam, issued, direct, arms)
        summary = _summary(per_query)
        sensitivity = _direct_sensitivity(held, plans, beam, direct, per_query, arms)
        history, archive = _archived_msg(data, held, direct)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        path = dest / "per_query.parquet"
        per_query.write_parquet(path)
        report = receipt.receipt({"nomination": stamp, "truths": truth_path, "historical_variant_read": archive,
                                  "scaffolds": scaffold},
                                 {"format": FORMAT, "formula_cap": registered["config"]["formula_cap"],
                                  "draw_cap": LIMIT, "direct_cap": DIRECT, "historical_msg_union": history,
                                  "direct_cap_sensitivity": sensitivity, "scope": scope.report(), **summary})
        report["outputs"] = {path.name: receipt.file_digest(path)}
        receipt.write(dest / "read.json", report)
    print(pl.DataFrame(summary["arms"]), history, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    propose = sub.add_parser("nominate")
    propose.add_argument("--slates", type=Path, required=True)
    propose.add_argument("--baseline", type=Path, required=True)
    propose.add_argument("--ranks", type=Path, required=True)
    propose.add_argument("--rank-receipt", type=Path, required=True)
    propose.add_argument("--formula-cap", type=int, choices=(1, 5), default=1)
    propose.add_argument("--formula-arm", action="append", choices=EXTRA_ARMS,
                         help="ranked arm to include beside the guard, replacing the default comparison arms")
    propose.add_argument("--direct-replay", type=Path, help="signed K1 structure nomination directory")
    evaluate = sub.add_parser("read")
    evaluate.add_argument("--nomination", type=Path, required=True)
    for cmd in (propose, evaluate):
        cmd.add_argument("--data", type=Path, default=Path("data"))
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "nominate":
        selected = tuple(dict.fromkeys(args.formula_arm or FORMULA_ARMS[1:]))
        nominate(args.data.resolve(), args.slates.resolve(), args.baseline.resolve(), args.ranks.resolve(),
                 args.rank_receipt.resolve(), args.formula_cap, args.out.resolve(), arms=("guard", *selected),
                 direct_replay=None if args.direct_replay is None else args.direct_replay.resolve())
    else:
        read(args.data.resolve(), args.nomination.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
