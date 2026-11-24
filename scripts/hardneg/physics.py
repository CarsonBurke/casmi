"""Prepare signed measured c2 TRAIN lists for physics.fragment_bank from original draw ordinals.

Use the physics checkout's CASMI implementation of ExactFragmentStore and PackedSpectra. Cohorts and
both nested attempt prefixes are immutable. All joins are by physical spelling or competition identity
as specified, not by a writer score standing in for a raw draw number.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import locked, write_part
from casmi.receipt import file_digest
from casmi.usage import Scope

STUDY = Path("data/tmp/hardneg_20261120")
C2 = Path("data/aligned/hardneg/c2_own/v1/first128")
STORE = Path("data/aligned/hardneg/v1")
CHECKPOINT = "b8aab786911d20930f236941958a4992419df46c017e1fb8c333fdb831e65450"
C2_PRODUCER = "c2:" + CHECKPOINT + "/own-oracle-512"
IDENTITY = ["bag_id", "metric_key"]


def load(path):
    return json.loads(path.read_text())


def seal(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def check_file(path, expected):
    if file_digest(path) != expected:
        raise ValueError(f"changed signed input {path}")


def acquire(args):
    selection = pl.read_parquet(args.selection)
    split_outputs = load(args.split)["outputs"]
    commit = split_outputs[args.selection.stem]
    check_file(args.selection, commit)
    prep = load(args.native / "prepare.json")
    block = getattr(args, "block", None)
    expected_parent = commit if block is None else split_outputs[prep["cohort_role"]]
    if (
        prep["cohort"] != expected_parent
        or prep["checkpoint"]["sha256"] != CHECKPOINT
        or prep["draws"] != 512
    ):
        raise ValueError("native c2 did not use registered cohort/checkpoint/law")
    check_file(args.native / "attempted.parquet", prep["attempted"])
    attempts = pl.read_parquet(args.native / "attempted.parquet")
    if block is not None:
        if block < 0:
            raise ValueError("negative block number")
        attempts = attempts.slice(block * 128, 128)
        if attempts["bag_id"].to_list() != selection["bag_id"].to_list():
            raise ValueError("selected block does not have the signed native physical order")
    cohort = attempts.select("qid", "bag_id", "spectra", "formula").join(
        selection.select(
            "bag_id",
            "spectra",
            "formula",
            "truth_key",
            "truth_smiles",
            "mol_id",
            "lib",
            "role",
            "external_split",
        ),
        on="bag_id",
        how="left",
        validate="1:1",
    )
    if (
        len(cohort) != len(selection)
        or cohort.filter(
            (pl.col("spectra") != pl.col("spectra_right"))
            | (pl.col("formula") != pl.col("formula_right"))
            | pl.col("truth_key").is_null()
        ).height
    ):
        raise ValueError("native raw attempts do not map to the selected acquisitions")
    if (
        not (cohort["external_split"] == "TRAIN").all()
        or not cohort["role"].is_in(["control", "fit"]).all()
        or cohort["role"].n_unique() != 1
    ):
        raise ValueError("one external TRAIN partition per physics acquisition shard")
    cohort = cohort.drop("spectra_right", "formula_right").sort("qid")
    span = getattr(args, "native_span", None)
    if span is not None:
        start, stop = span
        if block is None or not 0 <= start < stop <= len(cohort):
            raise ValueError("raw bag span must lie within the registered block")
        cohort = cohort.slice(start, stop - start)
    return cohort, prep


def views(args, bags):
    from casmi.e2s.explain import scan_peaks
    from casmi.e2s.kpack import PackedSpectra
    from casmi.forward.spectrum_subset import SpectrumSubset

    path = args.data / "corpus/spectra_store"
    ids = np.unique(bags["spectra"].explode(empty_as_null=False).to_numpy())
    source = SpectrumSubset(path, ids, expected_vocabulary_sha256=file_digest(path / "adducts.txt")["sha256"])
    known = np.flatnonzero(source.adduct_id >= 0)
    charge = np.zeros(len(ids), np.int16)
    charge[known] = source.adducts.charge[source.adduct_id[known]]
    known = known[np.abs(charge[known]) == 1]
    packed = PackedSpectra.build(source, known)
    rows = []
    for ix, scan in enumerate(ids):
        mz, _, weight = scan_peaks(packed, ix)
        good = bool(packed.kept[ix] and len(mz) > 0 and np.isfinite(weight).all())
        energy = np.asarray(source.ce[ix], dtype="<f4")
        # Preserve exact conditioning bits, including missing CE positions. These are the physics bank's
        # native acquisition inputs and the frozen renderer's library/domain/adduct/precursor conditions.
        mz32 = np.array([source.precursor_mz[ix]], dtype="<f4")
        md = np.asarray(
            [source.lib_id[ix], source.domain_id[ix], source.adduct_id[ix], charge[ix]], dtype="<i4"
        )
        condition = hashlib.sha256(md.tobytes() + mz32.tobytes() + energy.tobytes()).hexdigest()
        rows.append(
            (
                int(scan),
                int(source.mol_id[ix]),
                int(source.lib_id[ix]),
                int(source.domain_id[ix]),
                int(source.adduct_id[ix]),
                int(charge[ix]),
                float(mz32[0]),
                energy.tolist(),
                condition,
                good,
                len(mz),
            )
        )
    frames = pl.DataFrame(
        rows,
        schema={
            "spectrum_row": pl.UInt32,
            "mol_id": pl.UInt32,
            "lib_id": pl.Int32,
            "domain_id": pl.Int32,
            "adduct_id": pl.Int32,
            "charge": pl.Int16,
            "precursor_mz": pl.Float32,
            "ce": pl.List(pl.Float32),
            "condition_id": pl.String,
            "physical_view": pl.Boolean,
            "nonprecursor_peaks": pl.UInt32,
        },
        orient="row",
    )
    slots = (
        bags.select("bag_id", "mol_id", spectrum_row="spectra")
        .explode("spectrum_row", empty_as_null=False)
        .with_columns(slot=pl.int_range(pl.len(), dtype=pl.UInt32).over("bag_id"))
        .join(frames, on=["spectrum_row", "mol_id"], how="left", validate="m:1")
    )
    if slots["condition_id"].null_count() or len(slots) != bags["spectra"].list.len().sum():
        raise ValueError("native ordered bag includes an acquisition of another structure")
    return slots, source.source_stamps


def prefix_draws(traces, limit):
    """Reconstruct release native places *inside* a raw draw prefix, with first physical draw preserved."""
    native = traces.filter(pl.col("draw") <= limit).sort("qid", "draw")
    valid = native.filter(pl.col("chem_status") == "valid")
    # A repeated exact token path receives its last score, at the path's original insertion position.
    paths = valid.group_by("qid", "token_path", maintain_order=True).agg(
        pl.col("draw").first().alias("first_draw"),
        pl.col("sampled_logp").last(),
        pl.col(
            "bag_id", "smiles", "metric_key", "ik14", "candidate_formula", "native_hypothesis_formula"
        ).first(),
    )
    if paths.is_empty():
        return paths.select(
            "bag_id", "metric_key", "smiles", "candidate_formula", "native_hypothesis_formula", "first_draw"
        ).with_columns(rank=pl.lit(0, dtype=pl.UInt32))
    scored = []
    for g in paths.group_by(["qid", "smiles"], maintain_order=True):
        (_, s), t = g
        h = t.row(0, named=True)
        scored.append(
            (
                h["bag_id"],
                s,
                h["metric_key"],
                h["ik14"],
                h["candidate_formula"],
                h["native_hypothesis_formula"],
                int(t["first_draw"].min()),
                float(np.logaddexp.reduce(t["sampled_logp"].cast(pl.Float64).to_numpy())),
            )
        )
    names = {
        "bag_id": pl.String,
        "smiles": pl.String,
        "metric_key": pl.String,
        "ik14": pl.String,
        "candidate_formula": pl.String,
        "native_hypothesis_formula": pl.String,
        "first_draw": pl.UInt32,
        "prefix_logp": pl.Float64,
    }
    ranked = (
        pl.DataFrame(scored, schema=names, orient="row")
        .sort(["bag_id", "prefix_logp", "smiles"], descending=[False, True, True])
        .with_columns(rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("bag_id"))
        .unique(["bag_id", "ik14"], keep="first", maintain_order=True)
    )
    return ranked.drop("prefix_logp", "ik14")


def validated_traces(args, bags):
    raw = load(args.native / "native.json")
    check_file(args.native / "prepare.json", raw["prepare"])
    selected_qids = set(bags["qid"].to_list())
    for idx, sign in raw["files"].items():
        if int(idx) not in selected_qids:
            continue
        check_file(args.native / "draws" / f"{idx}.npz", sign)
    cert = load(args.ordinals_binding)
    digest = file_digest(args.ordinals)
    if digest not in cert.values() and digest not in cert.get("outputs", {}).values():
        raise ValueError("raw ordinal sidecar lacks a matching signed receipt")
    native_hash = file_digest(args.native / "native.json")
    if native_hash["sha256"] not in json.dumps(cert):
        raise ValueError("ordinal provenance is unrelated to the raw C2 run")
    traces = pl.scan_parquet(args.ordinals).filter(pl.col("qid").is_in(sorted(selected_qids))).collect()
    if traces.select(pl.struct("qid", "draw").is_duplicated().any()).item():
        raise ValueError("repeated trajectory")
    counts = (
        traces.group_by("qid")
        .agg(pl.len(), pl.col("draw").min().alias("lo"), pl.col("draw").max().alias("hi"))
        .sort("qid")
    )
    expected = [i for i, s in enumerate(raw["status"]) if s == "decoded" and i in selected_qids]
    if (
        counts["qid"].to_list() != expected
        or counts.filter((pl.col("len") != 512) | (pl.col("lo") != 1) | (pl.col("hi") != 512)).height
    ):
        raise ValueError("raw ordinal table omits decoded trajectories")
    if (
        traces.select("qid", "bag_id")
        .unique()
        .join(bags.select("qid", "bag_id"), on=["qid", "bag_id"], how="anti")
        .height
    ):
        raise ValueError("trajectory belongs to another acquisition")
    return traces, raw


def guard(args, bags):
    denied = pl.read_parquet(args.study / "c2/draw_split/protected_keys.parquet", columns=["key"]).rename(
        {"key": "metric_key"}
    )
    guard_receipt = load(args.study / "c2/draw_split/split.json")["outputs"]
    check_file(args.study / "c2/draw_split/protected_keys.parquet", guard_receipt["protected_keys"])
    from casmi.hardneg import training_exclusions

    protected, scans = training_exclusions(args.store)
    denied = pl.concat([denied, pl.DataFrame({"metric_key": protected})]).unique()
    if bags["spectra"].explode(empty_as_null=False).is_in(scans).any():
        raise ValueError("registered training acquisition is a held-out scan")
    if bags.join(denied, left_on="truth_key", right_on="metric_key", how="semi").height:
        raise ValueError("protected held-out structure in training cohort")
    return denied


def other_sources(args, bags):
    # Read only observed historical source provenance. W1 edit origins are explicitly owner-fingerprint-seeded.
    from casmi import hardneg

    guards = guard(args, bags)
    common = hardneg.observations(
        args.store, iterations=args.rounds, bag_ids=bags["bag_id"].to_list()
    ).collect()
    common = common.filter(
        (pl.col("source").is_in(["search_pool", "judge_search"]))
        | ((pl.col("source") == "own_write") & pl.col("producer").str.starts_with("c5"))
    )
    # Resolve *actual* formula for the selected missing physical drawings through the same registered chemical identities C2 uses.
    needs = common.filter(pl.col("candidate_formula").is_null()).select("smiles").unique()
    if len(needs):
        from casmi.cache import cached_values
        from casmi.generate.pipeline import IDENTITY_CACHE, _identities

        signed = cached_values(
            IDENTITY_CACHE,
            needs["smiles"].to_list(),
            _identities,
            {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64},
            args.workers,
        )
        common = common.join(
            signed.select("smiles", physical_formula="formula"), on="smiles", how="left", validate="m:1"
        ).with_columns(candidate_formula=pl.coalesce("candidate_formula", "physical_formula"))
    common = common.with_columns(
        channel=pl.col("source").replace_strict(
            {"search_pool": "oracle_seed_edit", "judge_search": "judge_search", "own_write": "c5_own"}
        )
    )
    columns = [
        "bag_id",
        "metric_key",
        "smiles",
        "source",
        "producer",
        "channel",
        "rank",
        "candidate_formula",
        "native_hypothesis_formula",
    ]
    source = common.select(columns)
    signatures = {
        str(i): file_digest(args.store / "rounds" / f"{i:08d}" / "manifest.json") for i in args.rounds
    }
    if args.catalogue is not None:
        cert = load(args.catalogue / "binding.json")
        check_file(args.catalogue / "nominations.parquet", cert["outputs"]["nominations"])
        check_file(args.catalogue / "queries.parquet", cert["outputs"]["queries"])
        named = pl.read_parquet(args.catalogue / "queries.parquet")
        if bags.join(named, on=["bag_id", "formula"], how="anti").height:
            raise ValueError("catalogue issuer is missing registered bag/formula pairs")
        nominees = pl.read_parquet(args.catalogue / "nominations.parquet").select(
            "bag_id",
            "metric_key",
            "smiles",
            source=pl.lit("formula_isomer"),
            producer="issuer",
            channel=pl.lit("blind_catalogue"),
            rank="blind_rank",
            candidate_formula="formula",
            native_hypothesis_formula="formula",
        )
        source = pl.concat(
            [source, nominees.join(bags.select("bag_id"), on="bag_id", how="semi")], how="vertical_relaxed"
        )
        signatures["catalogue"] = file_digest(args.catalogue / "binding.json")
    return source.join(guards, on="metric_key", how="anti"), signatures


def stamped_inputs(args):
    span = getattr(args, "native_span", None)
    return {
        **({"raw_block_span": list(span)} if span is not None else {}),
        "selection": file_digest(args.selection),
        "split": file_digest(args.split),
        "attempted": file_digest(args.native / "attempted.parquet"),
        "prepare": file_digest(args.native / "prepare.json"),
        "native": file_digest(args.native / "native.json"),
    }


def reusable(path, inputs):
    if not path.exists():
        return None
    receipt = load(path)
    if receipt["inputs"] != inputs:
        raise ValueError(f"another population owns immutable {path}")
    for name, digest in receipt["outputs"].items():
        check_file(path.parent / (name + ".parquet"), digest)
    return receipt


def prepare(args):
    bags, _ = acquire(args)
    inputs = stamped_inputs(args)
    inputs.update(
        {str(i): file_digest(args.store / "rounds" / f"{i:08d}" / "manifest.json") for i in args.rounds}
    )
    if args.catalogue is not None:
        inputs["catalogue"] = file_digest(args.catalogue / "binding.json")
    dest = args.out / "prepared.json"
    with locked(args.out / ".prepare.lock"):
        current = reusable(dest, inputs)
        if current:
            return current
        with Scope(whole=True) as scope:
            slots, stamps = views(args, bags)
            other, origin = other_sources(args, bags)
            write_part(slots, args.out / "views.parquet")
            write_part(other, args.out / "other.parquet")
        result = {
            "inputs": inputs,
            "outputs": {k: file_digest(args.out / (k + ".parquet")) for k in ("views", "other")},
            "scope": scope.report(),
            "source_stamps": stamps,
            "origins": origin,
            "bags": len(bags),
            "all_view_bags": slots.group_by("bag_id")
            .agg(pl.col("physical_view").all())
            .filter("physical_view")
            .height,
            "unique_scans": slots["spectrum_row"].n_unique(),
            "conditions": slots["condition_id"].n_unique(),
        }
        seal(dest, result)
    return result


def source_rows(bags, c2, other, guards):
    owner = bags.select("bag_id", "formula", "truth_key", "truth_smiles")
    writes = c2.with_columns(
        channel=pl.lit("c2_own"), source=pl.lit("own_write"), producer=pl.lit(C2_PRODUCER)
    )
    other = other.with_columns(first_draw=pl.lit(None, dtype=pl.UInt32))
    cols = [
        "bag_id",
        "metric_key",
        "smiles",
        "channel",
        "source",
        "producer",
        "rank",
        "first_draw",
        "candidate_formula",
        "native_hypothesis_formula",
    ]
    proposals = (
        pl.concat([writes.select(cols), other.select(cols)], how="vertical_relaxed")
        .join(owner, on="bag_id", validate="m:1")
        .filter(
            pl.col("candidate_formula") == pl.col("formula"),
            pl.col("native_hypothesis_formula") == pl.col("formula"),
        )
        .join(guards, on="metric_key", how="anti")
    )
    truth = bags.select(
        "bag_id",
        metric_key="truth_key",
        smiles="truth_smiles",
        channel=pl.lit("truth"),
        source=pl.lit("truth"),
        producer=pl.lit("signed_target"),
        rank=pl.lit(0, dtype=pl.UInt32),
        first_draw=pl.lit(None, dtype=pl.UInt32),
        candidate_formula="formula",
        native_hypothesis_formula="formula",
    )
    return pl.concat([truth, proposals.select(cols)], how="vertical_relaxed").join(
        owner.select("bag_id", "truth_key"), on="bag_id"
    )


def physical_records(drawings, workers):
    from casmi import usage
    from casmi.e2s.fragment_overflow import ExactFragmentStore
    from casmi.molstore import mol_cache
    from casmi.structure import featurise
    from casmi.structure.graph import graph_cache

    cache = mol_cache()
    graphs = graph_cache()
    both = featurise.ensure(drawings["smiles"], {"molstore": cache, "drawn": graphs}, workers=workers, write_drawn=True)
    rows, sids = both["molstore"], both["drawn"]
    exact = ExactFragmentStore(cache)
    states = exact.status[rows].copy()
    recovered = np.isin(rows, list(exact.extra))
    states[recovered] = 0
    ok = graphs.columns()["status"][sids] == 0
    table = drawings.with_columns(
        graph_sid=pl.Series(sids, dtype=pl.UInt64),
        row=pl.Series(rows, dtype=pl.Int64),
        fragment_status=pl.Series(states),
        depth3_recovered=pl.Series(recovered),
        graph_ok=pl.Series(ok),
    )
    return table, {
        "fragment_cache": cache.root.name,
        "cache_generation": cache.generation(),
        "overflow_generation": exact.overflow.generation(),
        "overflow_rows": len(exact.extra),
        "drawn_graph_cache": graphs.root.name,
        "graph_generation": graphs.generation(),
        "main": usage.process(),
    }


def priority_pool(proposals, skip):
    """Distinct physical candidates to try next: preserve rank, all score/label comparisons within one origin."""
    good = proposals.filter((pl.col("metric_key") != pl.col("truth_key")) | (pl.col("channel") == "truth"))
    widths = {
        "truth": 1,
        "c2_own": 8,
        "blind_catalogue": 3,
        "oracle_seed_edit": 3,
        "judge_search": 3,
        "c5_own": 4,
    }
    ordered = (
        good.sort("bag_id", "channel", "rank", "metric_key", "smiles")
        .unique(["bag_id", "channel", "metric_key"], keep="first", maintain_order=True)
        .with_columns(
            position=pl.int_range(pl.len()).over(["bag_id", "channel"]),
            width=pl.col("channel").replace_strict(widths),
        )
    )
    return ordered.filter(
        pl.col("position").is_between(skip * pl.col("width"), (skip + 1) * pl.col("width") - 1)
    )


def choose(proposals, records, slots):
    """Select up to eight available C2 identities, plus distinct source alternatives, on complete native bags."""
    ordered = proposals.join(records, on="smiles", how="inner").filter(
        pl.col("fragment_status") == 0, pl.col("graph_ok")
    )
    valid_bags = set(
        slots.group_by("bag_id").agg(pl.col("physical_view").all()).filter("physical_view")["bag_id"]
    )
    result = []
    grouped = ordered.partition_by("bag_id", as_dict=True)
    for bag_id in proposals["bag_id"].unique():
        g = grouped.get((bag_id,))
        if g is None or bag_id not in valid_bags:
            continue
        marked = g.filter(pl.col("channel") == "truth")
        if len(marked) != 1:
            continue
        chosen = [marked.row(0, named=True)]
        truth = chosen[0]["metric_key"]
        seen = {truth}
        candidates = g.filter(pl.col("metric_key") != truth).sort("rank", "metric_key", "smiles")
        for channels, cap in (
            (["c2_own"], 8),
            (["blind_catalogue"], 1),
            (["judge_search", "oracle_seed_edit"], 1),
            (["c5_own"], 4),
        ):
            used = 0
            for r in candidates.filter(pl.col("channel").is_in(channels)).iter_rows(named=True):
                if r["metric_key"] in seen:
                    continue
                chosen.append(r)
                seen.add(r["metric_key"])
                used += 1
                if used == cap:
                    break
            if channels == ["c2_own"] and used < 2:
                chosen = []
                break
        result.extend(chosen)
    if not result:
        return ordered.head(0)
    return pl.DataFrame(result, schema=ordered.schema)


def parameters():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["prepare", "publish", "certify"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--study", type=Path, default=STUDY)
    ap.add_argument("--store", type=Path, default=STORE)
    ap.add_argument("--rounds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--native", type=Path, default=C2)
    ap.add_argument("--selection", type=Path, default=STUDY / "c2/draw_split/c2rank/first128.parquet")
    ap.add_argument("--split", type=Path, default=STUDY / "c2/draw_split/c2rank/split.json")
    ap.add_argument("--catalogue", type=Path, default=STUDY / "judge/catalogue_blind")
    ap.add_argument(
        "--block", type=int, help="Zero-based independently registered 128-owner block within --native"
    )
    ap.add_argument(
        "--native-span",
        type=int,
        nargs=2,
        metavar=("START", "STOP"),
        help="Process only this half-open owner span of an independently sealed block",
    )
    ap.add_argument("--without-catalogue", action="store_true")
    ap.add_argument("--without-r2-side", action="store_true")
    ap.add_argument("--ordinals", type=Path)
    ap.add_argument("--ordinals-binding", type=Path)
    ap.add_argument("--controls", type=Path)
    ap.add_argument("--control-split", type=Path)
    ap.add_argument("--out", type=Path, default=STUDY / "physics/first128")
    ap.add_argument("--side", type=Path, default=STORE / "sides/c2rank_first128_r2_guarded")
    ap.add_argument("--permanent", type=Path, default=Path("data/aligned/hardneg/physics/v1"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    stem = args.native / "chemistry" / f"{args.block:05d}" if args.block is not None else None
    args.ordinals = args.ordinals or (
        stem.with_suffix(".ordinals.parquet") if stem else args.native / "ordinals.parquet"
    )
    args.ordinals_binding = args.ordinals_binding or (
        stem.with_suffix(".json") if stem else args.native / "ordinal_binding.json"
    )
    if args.without_catalogue:
        args.catalogue = None
    if args.without_r2_side:
        args.side = None
    return args


def complete(bags, proposals, slots, workers):
    """Acquire records in rank windows. Continue only channels still short of complete distinct keys."""
    all_known = []
    remaining = None
    pass_no = 0
    good = (
        slots.group_by("bag_id").agg(pl.col("physical_view").all()).filter("physical_view").select("bag_id")
    )
    required = {"truth": 1, "c2_own": 8, "blind_catalogue": 1, "search": 1, "c5_own": 4}
    bucket = (
        pl.when(pl.col("channel").is_in(["judge_search", "oracle_seed_edit"]))
        .then(pl.lit("search"))
        .otherwise(pl.col("channel"))
        .alias("bucket")
    )
    checked = proposals.join(good, on="bag_id", how="semi")
    unique_drawings = pl.DataFrame(schema={"smiles": pl.String})
    basis = None
    while True:
        trials = priority_pool(checked, pass_no).with_columns(bucket)
        if remaining is not None:
            trials = trials.join(remaining, on=["bag_id", "bucket"], how="semi")
        if trials.is_empty():
            break
        new = trials.select("smiles").unique().join(unique_drawings, on="smiles", how="anti").sort("smiles")
        if len(new):
            acquired, basis = physical_records(new, workers)
            all_known.append(acquired)
            unique_drawings = pl.concat([unique_drawings, new])
        records = pl.concat(all_known)
        selected = choose(checked, records, slots)
        caps = (
            checked.with_columns(bucket)
            .select("bag_id", "bucket")
            .unique()
            .with_columns(cap=pl.col("bucket").replace_strict(required))
        )
        # A bad target makes the entire bag ineligible regardless of candidate availability.
        true_usable = (
            checked.filter(pl.col("channel") == "truth")
            .join(
                records.filter((pl.col("fragment_status") == 0) & pl.col("graph_ok")), on="smiles", how="semi"
            )
            .select("bag_id")
        )
        remaining = (
            caps.join(true_usable, on="bag_id", how="semi")
            .join(
                selected.with_columns(bucket).group_by("bag_id", "bucket").len(),
                on=["bag_id", "bucket"],
                how="left",
            )
            .filter(pl.col("len").fill_null(0) < pl.col("cap"))
            .select("bag_id", "bucket")
        )
        pass_no += 1
    if basis is None:
        empty = bags.select(smiles="truth_smiles").unique()
        acquired, basis = physical_records(empty, workers)
        all_known.append(acquired)
    return choose(checked, pl.concat(all_known), slots), pl.concat(all_known), basis, pass_no


def publish_prefix(dest, bags, proposals, chosen, slots, records, basis, attempts, raw, inputs):
    dest.mkdir(parents=True, exist_ok=True)
    commit = dest / "usage.json"
    existing = reusable(commit, inputs)
    if existing:
        return existing
    ids = chosen.select("smiles", "row", "graph_sid").unique().sort("smiles").with_row_index("drawing_id")
    cohort = bags.join(chosen.select("bag_id").unique(), on="bag_id", how="semi")
    roster = (
        chosen.with_columns(is_true=pl.col("metric_key") == pl.col("truth_key"))
        .join(ids, on=["smiles", "row", "graph_sid"], validate="m:1")
        .join(bags.select("bag_id", "qid", "formula", spectrum_rows="spectra"), on="bag_id", validate="m:1")
        .sort("qid", "drawing_id")
    )
    provenance = (
        proposals.join(roster.select(IDENTITY), on=IDENTITY, how="semi")
        .join(
            records.select(
                "smiles",
                observed_sid="graph_sid",
                observed_fragment_row="row",
                observed_status="fragment_status",
            ),
            on="smiles",
            how="left",
        )
        .sort("bag_id", "metric_key", "channel", "rank")
    )
    own = roster.filter(pl.col("channel") == "c2_own")
    stats = roster.group_by("qid").agg(
        pl.col("is_true").sum().alias("true"), (pl.col("channel") == "c2_own").sum().alias("c2")
    )
    if stats.filter((pl.col("true") != 1) | (pl.col("c2") < 2) | (pl.col("c2") > 8)).height:
        raise ValueError("physics quota or positive physical identity violated")
    request = (
        roster.select("bag_id", "row", "graph_sid", "drawing_id")
        .join(slots.select("bag_id", "slot", "spectrum_row", "condition_id", "physical_view"), on="bag_id")
        .sort("graph_sid", "spectrum_row", "bag_id")
    )
    if not request["physical_view"].all():
        raise ValueError("fragment roster contains unavailable native view")
    usable_slots = slots.join(cohort.select("bag_id"), on="bag_id", how="semi")
    outputs = {}
    for key, t in (
        ("bags", cohort),
        ("roster", roster),
        ("provenance", provenance),
        ("drawings", ids),
        ("views", usable_slots),
        ("requests", request),
    ):
        write_part(t, dest / (key + ".parquet"))
        outputs[key] = file_digest(dest / (key + ".parquet"))
    report = {
        **basis,
        "inputs": inputs,
        "outputs": outputs,
        "raw_attempts_per_bag": attempts,
        "attempted_bags": len(bags),
        "usable_bags": len(cohort),
        "all_view_bags": slots.group_by("bag_id")
        .agg(pl.col("physical_view").all())
        .filter("physical_view")
        .height,
        "c2_before_physical": proposals.filter(
            (pl.col("channel") == "c2_own") & (pl.col("metric_key") != pl.col("truth_key"))
        )
        .group_by("bag_id")
        .agg(pl.col("metric_key").n_unique().alias("n"))
        .filter(pl.col("n") >= 2)
        .height,
        "at_least_four": stats.filter(pl.col("c2") >= 4).height,
        "at_least_eight": stats.filter(pl.col("c2") == 8).height,
        "by_source": roster.group_by("channel")
        .agg(pl.len(), pl.col("bag_id").n_unique().alias("bags"))
        .to_dicts(),
        "by_library": cohort.group_by("lib").len().to_dicts(),
        "c2_pairs": len(own),
        "pairs": len(roster),
        "unique_drawings": len(ids),
        "unique_scans": request["spectrum_row"].n_unique(),
        "ordered_view_requests": len(request),
        "unique_draw_scan": request.select("row", "spectrum_row").n_unique(),
        "graph_conditions": request.select("graph_sid", "condition_id").n_unique(),
        "unique_conditions": request["condition_id"].n_unique(),
        "spectra_namespace": "corpus",
        "source_semantics": "oracle true formula C2 on measured native views; historical search_pool is owner-fingerprint-seeded; candidates compared by normalized metric key",
    }
    seal(commit, report)
    return report


def decode_budget(raw):
    """Use the signed whole-lease denominator on a joint fit/control acquisition."""
    if "joint" in raw:
        archive = Path(raw["joint"]["archive"]) / "native.json"
        check_file(archive, raw["joint"]["shared_native"])
        parent = load(archive)
        if parent["native_decode_s"] != raw["joint_decode_s"]:
            raise ValueError("different duration for the same native lease")
        return {"seconds": parent["native_decode_s"], "owners": len(parent["status"]), "whole_joint": True}
    return {"seconds": raw["native_decode_s"], "owners": len(raw["status"]), "whole_joint": False}


def publish(args):
    prep = prepare(args)
    bags, _ = acquire(args)
    if (args.controls is None) != (args.control_split is None):
        raise ValueError("supply both signed control manifest and its publisher receipt")
    if args.controls is not None:
        seal_info = load(args.control_split)
        check_file(args.controls, seal_info["outputs"][args.controls.stem])
        hold = pl.read_parquet(args.controls)
        if len(hold) != 64 or hold["formula"].n_unique() != 64:
            raise ValueError("physics control manifest must contain 64 distinct formulas")
        if (
            not bags.select("bag_id").equals(hold.select("bag_id"))
            and bags.join(hold, on="formula", how="semi").height
        ):
            raise ValueError("fit and control formulas intersect")
    slots = pl.read_parquet(args.out / "views.parquet")
    other = pl.read_parquet(args.out / "other.parquet")
    protected = guard(args, bags)
    traces, raw = validated_traces(args, bags)
    if args.block is None:
        finished = args.native / "finish.json"
        source = args.native / "emitted.parquet"
        finish = load(finished)
        check_file(source, finish["emitted"])
        check_file(args.native / "native.json", finish["native"])
    else:
        stem = args.native / "chemistry" / f"{args.block:05d}"
        finished = stem.with_suffix(".json")
        source = stem.with_suffix(".parquet")
        finish = load(finished)
        check_file(source, finish["drawings"])
        check_file(args.native / "native.json", finish["inputs"]["native"])
        registered = list(range(finish["inputs"]["start"], finish["inputs"]["stop"]))
        if args.native_span is not None:
            start, stop = args.native_span
            registered = registered[start:stop]
        if registered != bags["qid"].to_list():
            raise ValueError("sealed raw block bounds differ from selected native qids")
    emitted = pl.scan_parquet(source).filter(pl.col("bag_id").is_in(bags["bag_id"].to_list())).collect()
    by_size = {n: prefix_draws(traces, n) for n in (128, 512)}
    fields = ["bag_id", "rank", "metric_key", "smiles"]
    if (
        not emitted.select(fields)
        .sort("bag_id", "rank")
        .equals(by_size[512].select(fields).sort("bag_id", "rank"), null_equal=True)
    ):
        raise ValueError("full raw ordinal replay differs from signed production native places")
    inputs = prep["inputs"] | {
        "physics_prepare": file_digest(args.out / "prepared.json"),
        "ordinals": file_digest(args.ordinals),
        "ordinal_receipt": file_digest(args.ordinals_binding),
        "native_finish": file_digest(finished),
        "protected_controls": file_digest(args.controls) if args.controls else None,
    }
    pub = {}
    with Scope(whole=True) as scope:
        for n, inner in by_size.items():
            dest = args.out / f"prefix{n}"
            current = inputs | {"attempt_prefix": n}
            cached = reusable(dest / "usage.json", current)
            if cached:
                pub[n] = cached
                continue
            pool = source_rows(bags, inner, other, protected)
            picked, records, basis, passes = complete(bags, pool, slots, args.workers)
            pub[n] = publish_prefix(dest, bags, pool, picked, slots, records, basis, n, raw, current)
    short, long = pub[128], pub[512]
    a = (
        pl.read_parquet(args.out / "prefix128/roster.parquet")
        .filter(pl.col("channel") == "c2_own")
        .group_by("bag_id")
        .len()
    )
    b = (
        pl.read_parquet(args.out / "prefix512/roster.parquet")
        .filter(pl.col("channel") == "c2_own")
        .group_by("bag_id")
        .len()
    )
    strategy = (
        bags.select("bag_id")
        .join(a, on="bag_id", how="left")
        .join(b.rename({"len": "deep"}), on="bag_id", how="left")
        .fill_null(0)
    )
    extend = strategy.filter(pl.col("len") < 4)
    adaptive = strategy.with_columns(n=pl.when(pl.col("len") >= 4).then("len").otherwise("deep")).filter(
        pl.col("n") >= 2
    )
    return {
        "inputs": inputs,
        "native_decode_s": raw.get("native_decode_s"),
        "decode_lease": decode_budget(raw),
        "prefix128": {"usable": short["usable_bags"], "at_least_four": short["at_least_four"]},
        "prefix512": {"usable": long["usable_bags"], "at_least_four": long["at_least_four"]},
        "adaptive": {
            "extend_to_512": len(extend),
            "usable_bags": len(adaptive),
            "at_least_four": adaptive.filter(pl.col("n") >= 4).height,
        },
        "scope": scope.report(),
        "receipts": {str(n): file_digest(args.out / f"prefix{n}/usage.json") for n in pub},
    }


def side_alignment(path):
    side = load(path / "side.json")
    align = path / "row_order.parquet"
    check_file(align, side["files"]["row_order.parquet"])
    if "guard" not in path.name:
        raise ValueError("require the issuer side protected against both R0 and the stricter candidate guard")
    r2 = pl.read_parquet(align).select(
        "bag_id", "metric_key", "smiles", "feature_row", "c", "spelling", side_graph_sid="graph_sid"
    )
    return r2, align


def certify(args):
    """Atomically publish the physics reader's prefix rosters with the independent R2/controls joins."""
    bags, prep = acquire(args)
    controls = args.controls or args.study / "c2/draw_split/controls/control64.parquet"
    receipt = args.control_split or controls.parent / "split.json"
    cs = load(receipt)
    check_file(controls, cs["outputs"][controls.stem])
    hold = pl.read_parquet(controls)
    if len(hold) != 64 or hold["formula"].n_unique() != 64 or not (hold["role"] == "control").all():
        raise ValueError("invalid held-back TRAIN control cohort")
    if not set(hold["bag_id"]) == set(bags["bag_id"]) and any(
        bags.join(hold, on=k, how="semi").height for k in ("bag_id", "formula", "truth_key")
    ):
        raise ValueError("overlapping physics training and control cohorts")
    if args.side is None:
        r2 = pl.DataFrame(
            schema={
                "bag_id": pl.String,
                "metric_key": pl.String,
                "smiles": pl.String,
                "feature_row": pl.UInt32,
                "c": pl.Int64,
                "spelling": pl.Int64,
                "side_graph_sid": pl.UInt64,
            }
        )
        align = None
    else:
        r2, align = side_alignment(args.side)

    inputs = {
        "fit": file_digest(args.selection),
        "fit_split": file_digest(args.split),
        "control64": file_digest(controls),
        "control_split": file_digest(receipt),
        "side": file_digest(args.side / "side.json") if args.side else None,
        "r2_cands": file_digest(align) if align else None,
        "usage": file_digest(args.out / "price.json"),
        "guard_r0": file_digest(args.store / "rounds/00000000/exclusions.json"),
        "guard_strict": file_digest(args.study / "c2/draw_split/protected_keys.parquet"),
        "checkpoint": prep["checkpoint"],
        "ordinal_binding": file_digest(args.ordinals_binding),
        "ordinals": file_digest(args.ordinals),
    }
    bundle = args.permanent / args.selection.stem
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with locked(bundle.parent / ("." + bundle.name + ".lock")):
        final = bundle / "binding.json"
        if final.exists():
            old = load(final)
            if old["inputs"] != inputs:
                raise ValueError("an existing frozen physics population has different inputs")
            for f, digest in old["files"].items():
                check_file(bundle / f, digest)
            return old
        with tempfile.TemporaryDirectory(dir=bundle.parent) as scratch:
            dest = Path(scratch) / "ready"
            dest.mkdir()
            pricing = {}
            support = {}
            regs = {}
            raw = load(args.native / "native.json")
            lease = decode_budget(raw)
            for n in (128, 512):
                source = args.out / f"prefix{n}"
                out = dest / f"prefix{n}"
                out.mkdir()
                trace = load(source / "usage.json")
                for f, sign in trace["outputs"].items():
                    path = source / (f + ".parquet")
                    check_file(path, sign)
                    os.link(path, out / path.name)
                os.link(source / "usage.json", out / "usage.json")
                roster = pl.read_parquet(out / "roster.parquet")
                joined = (
                    roster.select("bag_id", "metric_key", "smiles", "graph_sid", "channel", "is_true")
                    .join(r2, on=["bag_id", "metric_key", "smiles"], how="left", validate="1:1")
                    .join(
                        r2.select("bag_id", "metric_key").unique().with_columns(side_key=pl.lit(True)),
                        on=IDENTITY,
                        how="left",
                        validate="m:1",
                    )
                    .with_columns(pl.col("side_key").fill_null(False))
                )
                if joined.filter(pl.col("graph_sid") != pl.col("side_graph_sid")).height:
                    raise ValueError("same physical spelling maps to different graph SIDs")
                write_part(joined, out / "r2_alignment.parquet")
                missing = joined.filter(pl.col("feature_row").is_null())
                provenance = pl.read_parquet(out / "provenance.parquet")
                only = missing.join(
                    provenance.group_by(["bag_id", "metric_key", "smiles"]).agg(
                        pl.col("channel").unique().alias("nominated_by")
                    ),
                    on=["bag_id", "metric_key", "smiles"],
                ).filter(
                    pl.col("nominated_by").list.len() == 1,
                    pl.col("nominated_by").list.contains("blind_catalogue"),
                )
                support[n] = {
                    "exact": len(joined) - len(missing),
                    "assessed": align is not None,
                    "missing": len(missing) if align else None,
                    "missing_blind_only": len(only),
                    "alt_spelling_same_key": missing["side_key"].sum(),
                    "missing_by_channel": missing.group_by("channel").len().to_dicts(),
                }
                allviews = pl.read_parquet(out / "requests.parquet")
                own = (
                    roster.filter(pl.col("channel") == "c2_own")
                    .sort("bag_id", "rank")
                    .with_columns(native_place=pl.int_range(1, pl.len() + 1).over("bag_id"))
                )
                keep = (
                    roster.filter(pl.col("channel") != "c2_own")
                    .select("bag_id", "drawing_id")
                    .vstack(own.filter(pl.col("native_place") <= 4).select("bag_id", "drawing_id"))
                )
                f4 = allviews.join(keep, on=["bag_id", "drawing_id"], how="semi")
                raw_count = trace["attempted_bags"]
                usable = trace["usable_bags"]
                ratio = usable / raw_count
                metrics = {
                    "four": {
                        "pairs": len(keep),
                        "drawings": f4["graph_sid"].n_unique(),
                        "scans": f4["spectrum_row"].n_unique(),
                        "graph_conditions": f4.select("graph_sid", "condition_id").n_unique(),
                        "graph_scans": f4.select("graph_sid", "spectrum_row").n_unique(),
                    },
                    "eight": {
                        "pairs": len(roster),
                        "drawings": trace["unique_drawings"],
                        "scans": trace["unique_scans"],
                        "graph_conditions": trace["graph_conditions"],
                        "graph_scans": trace["unique_draw_scan"],
                    },
                }
                pricing[n] = {}
                for label, target, attempted in (
                    ("fit256", 256, math.ceil(256 / ratio) if ratio else None),
                    ("fit1024", 1024, math.ceil(1024 / ratio) if ratio else None),
                    ("protected64", 64 * ratio, 64),
                ):
                    pricing[n][label] = {
                        "attempted_est": attempted,
                        "usable_est": target,
                        "native_gpu_s_width512": attempted * lease["seconds"] / lease["owners"]
                        if attempted is not None
                        else None,
                        "physical_projected": {
                            k: {m: math.ceil(v * target / usable) if usable else None for m, v in a.items()}
                            for k, a in metrics.items()
                        },
                    }
                regs[n] = {
                    "measured": metrics,
                    "raw_bags": raw_count,
                    "usable": usable,
                    "complete_four": trace["at_least_four"],
                    "complete_eight": trace["at_least_eight"],
                }
            os.link(args.out / "price.json", dest / "price.json")
            if (args.out / "prepared.json").exists():
                os.link(args.out / "prepared.json", dest / "views_binding.json")
            outputs = {
                str(p.relative_to(dest)): file_digest(p) for p in sorted(dest.rglob("*")) if p.is_file()
            }
            info = {
                "inputs": inputs,
                "files": outputs,
                "cohort_role": args.selection.stem,
                "registry_rounds": args.rounds,
                "control_role": controls.stem,
                "raw_tradeoff": load(args.out / "price.json")["adaptive"],
                "r2": support,
                "pricing": pricing,
                "populations": regs,
                "known_control_acquisition_rows": hold["spectra"].explode(empty_as_null=False).n_unique(),
                "source_basis": "production C2 native prefix under oracle formula; registered measured TRAIN acquisitions; physical formula-equality and union guards before chemistry-identity selection",
                "pricing_basis": "Linear projection from the observed balanced 128. Current native width 512 rounds 128 to one full block. Extension of already archived raw draws costs no additional decode. New 128-wide sampling needs separate calibration and produces a different random stream.",
                "native_decode_seconds": raw.get("native_decode_s"),
                "decode_lease": lease,
                "no_control_outcomes_used": bags["role"].item(0) == "fit",
                "partition": bags["role"].item(0),
            }
            seal(dest / "binding.json", info)
            dest.rename(bundle)
    return info


if __name__ == "__main__":
    args = parameters()
    args.out.mkdir(parents=True, exist_ok=True)
    work = {"prepare": prepare, "publish": publish, "certify": certify}[args.stage]
    result = work(args)
    if args.stage == "publish":
        seal(args.out / "price.json", result)
    print(json.dumps(result, indent=2), flush=True)
