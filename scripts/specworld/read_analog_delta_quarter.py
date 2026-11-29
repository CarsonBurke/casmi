"""Prepare and score the exact quarter-data W1 and official SwapGuard shelves."""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import compile_cache, receipt, usage
from casmi.cuda_graph import compiled
from casmi.e2s.kdraw import _scaffolds
from casmi.libmatch.store import CE_UNITS
from casmi.queries import read_queries
from casmi.specworld.analog_delta import AnalogDeltaReader
from casmi.specworld.analog_delta_training import AnalogBatch, score_slate
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import training_device
from scripts.forward_v3.report import LL, within_query_spearman
from scripts.frag_physics.roster import Inputs, read
from scripts.neuralms.fitdata import V4_CORPUS
from scripts.specworld.analog_delta_coverage import REPLAY, WIDE
from scripts.specworld.physics_data import open_panel, open_signed_fit
from scripts.specworld.profile_analog_delta import DATA, NEAR63_FORMAT, ROOT, geometry_context, pack_geometry
from scripts.specworld.read_fragment_reader import (
    PERM,
    RIGHT,
    V5_REPORT,
    V6_REPORT,
    _conditional,
    _ranks,
)
from scripts.specworld.union_family_routes import SCAFFOLDS
from scripts.specworld.union_spectrum_views import open_np500_archive

FORMAT = "casmi-analog-quarter-held-geometry-v1"
PANELS = ("w1", RIGHT, PERM)
NP = Path("tmp/verifier_20261122/np500")
NP_SOURCE = Path("tmp/simdata_20261124/np500-native")


def frozen(inputs, name, folder, manifest):
    return pl.read_parquet(inputs.bind(folder / name, manifest["outputs"][name]))


def held_tables(name, inputs):
    archive = DATA / REPLAY
    manifest = read(inputs.bind(archive / "report.json", V6_REPORT))
    bags = frozen(inputs, f"{name}-rr.parquet", archive, manifest)
    rows = frozen(inputs, f"{name}.parquet", archive, manifest)
    if name == "w1":
        bags = bags.filter("disjoint_1713")
        rows = (rows.join(bags.select("bag_id", "truth_formula"), on="bag_id", validate="m:1")
                .filter(pl.col("formula") == pl.col("truth_formula")).drop("truth_formula"))
        competitive = rows.group_by("bag_id").agg(
            pl.col("is_true").any().alias("found"), pl.col("key").n_unique().alias("width"),
        ).filter(pl.col("found") & (pl.col("width") > 1))
        bags = bags.join(competitive, on="bag_id", how="semi")
        if len(bags) != 1181:
            raise ValueError("W1 conditional read must retain the same 1,181 competitive bags")
        rows = rows.join(bags.select("bag_id"), on="bag_id", how="semi")
        source = DATA / WIDE
        wide = read(inputs.bind(source / "input.json"))
        candidates, drawings = (
            pl.read_parquet(inputs.bind(source / wide["tables"][label]["path"], wide["tables"][label]["digest"]))
            for label in ("candidates", "drawings")
        )
        native = ["bag_id", "qid", "row", "key"]
        candidate_ids = candidates.select(native).cast(rows.select(native).schema)
        drawn = rows.join(candidate_ids, on=native, how="semi").join(
            drawings.select("row", "smiles"), on="row", validate="m:1",
        )
        routes = read(inputs.bind(ROOT / "family-routes/manifest.json"))
        scaffolds = pl.read_parquet(inputs.bind(DATA / SCAFFOLDS, routes["inputs"]["scaffolds"]))
        roster = read_queries(inputs.bind(DATA / "splits/queries.parquet"))
        families = (bags.select("qid", "spectra").join(roster.select("qid", "spectra", "mol_id"),
                                                     on=["qid", "spectra"], validate="1:1")
                    .join(scaffolds.cast({"mol_id": roster.schema["mol_id"]}), on="mol_id", validate="m:1"))
    else:
        folder = DATA / NP_SOURCE
        proof = read(inputs.bind(folder / "manifest.json"))
        reference = pl.read_parquet(inputs.bind(folder / "panel.parquet", proof["inputs"]["panel.parquet"]),
                                    columns=["qid", "ik14", "mkey", "smiles", "is_true"])
        drawn = rows.join(reference.rename({"mkey": "key"}), on=["qid", "ik14", "key", "is_true"],
                          validate="m:1")
        official = reference.filter("is_true").select("qid", key="mkey", smiles="smiles").unique()
        exact = bags.select("qid", key="truth_key").join(official, on=["qid", "key"], validate="1:1")
        families = exact.with_columns(scaffold=pl.Series(_scaffolds(exact["smiles"].to_list())))
        wrong, _ = open_np500_archive(DATA / NP)
        physical = bags.select("qid", "spectra").sort("qid")
        if name == PERM and not physical.equals(wrong.select(physical.columns).cast(physical.schema).sort("qid")):
            raise ValueError("NP500 held permutation does not use the archived raw donor scans")
        if len(bags) != 500:
            raise ValueError("NP500 SwapGuard requires its complete 500-bag denominator")
    if len(drawn) != len(rows) or drawn["smiles"].null_count() or len(families) != len(bags):
        raise ValueError(f"{name}: fixed physical drawing, family or acquisition lookup failed")
    drawn = drawn.sort("bag_id", "cell_index")
    return drawn, bags.sort("bag_id"), families.select("qid", "scaffold")


def conditions(raw, inputs, route):
    metadata = raw.meta.select("spec_id", "adduct", "mode", "precursor_mz").with_row_index("condition_scan")
    details = pl.read_parquet(inputs.bind(raw.path.parent / "spectra.parquet"), columns=["spec_id", "ce_units"])
    values = metadata.join(details, on="spec_id", validate="1:1", maintain_order="left")
    if not values["spec_id"].equals(metadata["spec_id"]) or values["ce_units"].null_count():
        raise ValueError("NP500 acquisition units do not match the raw scan coordinates")
    values = values.with_columns(
        unit=pl.col("ce_units").replace_strict(CE_UNITS, default=0).cast(pl.Int8),
    )
    ce = raw.ce
    finite = np.isfinite(ce)
    lo = np.where(finite, ce, np.inf).min(-1)
    hi = np.where(finite, ce, -np.inf).max(-1)
    energy = np.full(len(values), np.nan, dtype=np.float32)
    known = np.isfinite(lo) & np.isfinite(hi)
    energy[known] = (lo[known] + hi[known]) * .5
    values = values.with_columns(pl.Series("energy", energy)).cast({"condition_scan": pl.Int64})
    return route.join(values, on="condition_scan", validate="m:1", maintain_order="left")


def prepare(name, out):
    from numba import set_num_threads

    set_num_threads(compile_cache.grant())
    inputs = Inputs()
    drawn, bags, families = held_tables(name, inputs)
    panel = open_panel(name, inputs, DATA, load_native_features=False)
    if not bags.select("qid", "bag_id", "spectra").join(
        panel.bags.select("qid", "bag_id", "spectra").cast(bags.select("qid", "bag_id", "spectra").schema),
        on=["qid", "bag_id", "spectra"], how="anti",
    ).is_empty():
        raise ValueError("candidate bags and Forward-v4.0 acquisition witnesses differ")
    source = open_signed_fit(read_peak_features=False)
    context = geometry_context(source, inputs, fold=4)
    owners = context[1]
    family = owners.select("family", "component").unique()
    family_roles = families.with_columns(
        family=pl.when(pl.col("scaffold") != "").then(pl.concat_str(pl.lit("murcko:"), "scaffold")).otherwise(None),
    ).join(family, on="family", how="left", validate="m:1")
    if name in (RIGHT, PERM):
        # Both sides of the archived reassignment share a single family veto.
        components = family_roles["component"].drop_nulls().unique().to_list()
        context = geometry_context(source, inputs, fold=4, forbidden_components=components)
    route = (bags.select("bag_id", "qid", condition_scan="spectra").explode("condition_scan", empty_as_null=False)
             .join(family_roles.select("qid", "component"), on="qid", validate="m:1", maintain_order="left")
             .with_row_index("virtual_qid").with_columns(
                 pl.col("virtual_qid").cast(pl.Int64) + 3_000_000, pl.col("component").fill_null(-1),
                 swap_qid=pl.lit(None, dtype=pl.Int64), peak_scan=pl.lit(None, dtype=pl.Int64),
             ).drop("qid").rename({"virtual_qid": "qid"}))
    raw = None if name == "w1" else panel.spectra.store
    if raw is not None:
        route = conditions(raw, inputs, route)
    native = pl.read_parquet(inputs.bind(source.packed.parent / "smiles.parquet"), columns=["row", "smiles"])
    data = drawn.drop("qid").with_columns(positive=pl.col("is_true"), source_flags=pl.lit(0, dtype=pl.UInt8))
    width = int(drawn.group_by("bag_id").len()["len"].max())
    occupancy = Counter()
    outputs = []
    for offset in range(0, len(route), 256):
        views = route.slice(offset, 256)
        slate = (views.select("qid", "bag_id").join(data, on="bag_id")
                 .sort("qid", "cell_index").with_columns(
                     slot=pl.int_range(pl.len(), dtype=pl.Int32).over("qid"),
                 ))
        if len(slate) == 0:
            raise ValueError("held acquisitions lack their signed candidate slate")
        stage = pack_geometry(out, source, views.drop("bag_id"), slate, native, None, np.empty(0, np.int64), inputs,
                              fold=4, owners_per_tile=16, candidate_width=width, context=context,
                              first_tile=len(outputs), observation_store=raw)
        position = out / f"map-{offset}.parquet"
        slate.select("qid", "slot", "cell_index").write_parquet(position)
        for item in stage["files"]:
            occupancy.update({key: item[key] for key in ("owners", "live_candidates", "live_donors")})
        outputs.extend(stage["files"])
        for item in stage["files"]:
            item["map"] = position.name
            item["map_digest"] = receipt.file_digest(position)
        print(f"{name} prepared {offset + len(views)}/{len(route)} views", flush=True)
    if occupancy["live_candidates"] != int(drawn["scan_count"].sum()):
        raise ValueError("held candidate-acquisition counts differ from the archived replay")
    return {"format": FORMAT, "panel": name, "shape": stage["shape"], "owners": route["qid"].to_list(),
            "files": outputs, "counts": dict(occupancy), "inputs": inputs.digests}


def prepare_nearest63(tape, tape_sha256, out, validation_owners=None):
    from numba import set_num_threads

    set_num_threads(compile_cache.grant())
    inputs = Inputs()
    data = pl.read_parquet(inputs.bind(tape, tape_sha256))
    candidates = data.select(
        pl.col("qid").cast(pl.Int64), key="metric_key", smiles="smiles", formula="formula", positive="is_true",
    )
    source = open_signed_fit(read_peak_features=False)
    audit = read(inputs.bind(V4_CORPUS / "manifest.json", source.binding["corpus"]))
    forbidden = pl.read_parquet(inputs.bind(V4_CORPUS / "blocked-keys.parquet", audit["outputs"]["blocked-keys.parquet"]))
    if not candidates.join(forbidden.select(key="metric_key"), on="key", how="semi").is_empty():
        raise ValueError("nearest-63 carries a V4 embargoed key")
    exact = source.members.select(pl.col("mol_id").cast(pl.Int64).alias("qid"), "key", "formula", "spectra")
    truth = candidates.filter("positive").select("qid", "key", "formula")
    members = truth.join(exact, on=["qid", "key", "formula"], validate="1:1")
    sizes = candidates.group_by("qid").agg(pl.col("positive").sum().alias("truths"), pl.len().alias("width"))
    if (not len(members) or len(members) != len(sizes) or len(truth) != len(sizes)
            or not sizes.filter((pl.col("truths") != 1) | ~pl.col("width").is_between(2, 64)).is_empty()
            or candidates.select("qid", "key").is_duplicated().any()
            or not candidates.join(truth.select("qid", "formula"), on=["qid", "formula"], how="anti").is_empty()):
        raise ValueError("nearest-63 requires one signed V4 truth, its exact formula and at most 63 distinct rivals")
    native = pl.read_parquet(inputs.bind(source.packed.parent / "smiles.parquet"), columns=["row", "smiles"])
    if "scan" in data.columns:
        requested = data.select(pl.col("qid").cast(pl.Int64), pl.col("scan").cast(pl.Int64).alias("condition_scan"))
        requested = requested.unique().join(members.select("qid", "spectra"), on="qid", validate="1:1")
        if not requested["spectra"].list.contains(requested["condition_scan"]).fill_null(False).all():
            raise ValueError("nearest-63 scan is absent from its signed V4 owner")
        route = requested.select("qid", "condition_scan")
    else:
        route = members.select("qid", condition_scan=pl.col("spectra").list.first())
    route = route.with_columns(swap_qid=pl.lit(None, dtype=pl.Int64), peak_scan=pl.lit(None, dtype=pl.Int64))
    veto = truth.select("qid", "key")
    veto_digest = None
    if validation_owners is not None:
        owner_path, owner_sha = validation_owners
        owner_path = inputs.bind(owner_path, owner_sha)
        veto_digest = receipt.file_digest(owner_path)
        veto = pl.read_parquet(owner_path).select("qid", key="metric_key")
        if (veto["qid"].is_duplicated().any() or not truth.join(veto, on=["qid", "key"], how="anti").is_empty()
                or not veto.join(exact.select("qid", "key"), on=["qid", "key"], how="anti").is_empty()):
            raise ValueError("nearest-63 and the role veto differ from the signed V4 exact owners")
    context = geometry_context(source, inputs, fold=4, forbidden_qids=veto["qid"].to_list())
    components = sorted(context[1].join(veto.select("qid"), on="qid", how="semi")["component"].unique().to_list())
    if not components:
        raise ValueError("nearest-63 has no signed family/copy components")
    rows = candidates.sort("qid", "key").with_columns(source_flags=pl.lit(0, dtype=pl.UInt8))
    stage = pack_geometry(out, source, route, rows, native, None, np.empty(0, np.int64), inputs,
                          fold=4, owners_per_tile=16, candidate_width=64, context=context)
    return stage | {"format": NEAR63_FORMAT, "panel": "val-nearest63", "width": 64, "forbidden_components": components,
                    "validation_owners": len(veto), "validation_owner_tape": veto_digest}


@torch.no_grad()
def score_panel(folder, name, scorer, device, inputs):
    spec = read(inputs.bind(folder / "manifest.json"))
    if spec["format"] != FORMAT or spec["panel"] != name:
        raise ValueError("held geometry has a substituted role")
    shape = AnalogBatch(**spec["shape"])
    values, offset = [], 0
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for item in spec["files"]:
            path = inputs.bind(folder / item["name"], {key: item[key] for key in ("sha256", "bytes")})
            tile = torch.from_numpy(np.load(path, allow_pickle=False)).to(device)
            matrix = scorer(shape.views(tile), shape.owners).float().cpu().numpy()[:item["owners"]]
            values.append(matrix)
            offset += len(matrix)
    if offset != len(spec["owners"]):
        raise ValueError("held GPU replay skipped acquisition views")
    dense = np.concatenate(values)
    positions = {qid: i for i, qid in enumerate(spec["owners"])}
    maps = {item["map"]: item["map_digest"] for item in spec["files"]}
    sparse = []
    for filename, digest in maps.items():
        slots = pl.read_parquet(inputs.bind(folder / filename, digest))
        owners = np.fromiter((positions[qid] for qid in slots["qid"]), dtype=np.int64, count=len(slots))
        sparse.append(slots.select("cell_index").with_columns(
            reader=pl.Series(dense[owners, slots["slot"].to_numpy()]),
        ))
    summed = pl.concat(sparse).group_by("cell_index").agg(pl.col("reader").sum(), pl.len().alias("n"))
    drawn, bags, _ = held_tables(name, inputs)
    joined = drawn.join(summed, on="cell_index", validate="1:1")
    if (len(joined) != len(drawn) or (joined["n"] != joined["scan_count"]).any()
            or not joined["reader"].is_finite().all()):
        raise ValueError("held scores do not bind every physical drawing and acquisition")
    return joined, bags


def paired_w1_gate(rows, queries, sample=None):
    """Compare the reader with Forward on the exact same W1 drawing rows."""
    if sample is not None:
        identity = ["bag_id", "row", "key", "is_true"]
        witnesses = sample.select(identity).cast(rows.select(identity).schema)
        if witnesses.is_duplicated().any() or not len(witnesses):
            raise ValueError("the frozen W1 sample must identify distinct drawing rows")
        pool = rows.join(witnesses, on=identity, how="semi")
        if len(pool) != len(witnesses):
            raise ValueError("W1 replay and the frozen sample use different drawing rows")
        rows = pool
        queries = queries.join(rows.select("bag_id").unique(), on="bag_id", how="semi")
    result = _conditional(rows, queries, ("forward_v4", "reader"))
    if result["bags"] != len(queries):
        raise ValueError("W1 sample lost a competitive exact-key bag")
    return result


@torch.inference_mode()
def score(fit, geometry, out):
    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("held scoring must run under mlq and gpuscope")
    began = time.perf_counter()
    device = training_device()
    inputs = Inputs()
    report = read(inputs.bind(fit / "fit.json"))
    full = report["scope"] == "all-folds-v4"
    if report["scope"] not in {"quarter-data", "all-folds-v4"} or not report["plateau"]:
        raise ValueError("held scoring requires a selected plateau")
    gate = read(inputs.bind(fit / "epoch-one.json", report["epoch_one_gate"]))
    if gate["epoch"] != 1 or (not full and not gate["passed"]) or (full and gate["rule"] != "paired_forward"):
        raise ValueError("held scoring requires the registered epoch-one W1 read")
    checkpoint = torch.load(inputs.bind(fit / "best.pt", report["checkpoint"]), weights_only=True, map_location="cpu")
    model = AnalogDeltaReader(checkpoint["edit_channels"], checkpoint["condition_channels"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    scorer = compiled(lambda view, owners: score_slate(model, view, owners)[0],
                      variants=4, fullgraph=True, dynamic=False)
    scores, panel_wall_s = {}, {}
    paired_sample = None
    for name in PANELS:
        started = time.perf_counter()
        joined, bags = score_panel(geometry / name, name, scorer, device, inputs)
        scores[name] = joined
        if name == "w1":
            physics_path = DATA / "tmp/specworld_physics_v5_20261127/eval"
            legacy = read(inputs.bind(physics_path / "report.json", V5_REPORT))
            physics = frozen(inputs, "w1.parquet", physics_path, legacy)
            identity = ["bag_id", "qid", "ik14", "row", "key", "formula", "scan_count", "is_true"]
            merged = joined.join(physics.select(*identity, physics_v5="physics").cast(joined.select(identity).schema),
                                 on=identity, validate="1:1")
            if len(merged) != len(joined):
                raise ValueError("the Physics-v5 comparator uses different exact W1 rows")
            result = _conditional(merged, bags, ("forward_v4", "physics_v5", "reader"))
            if full:
                sample = gate["w1_sample"]
                witness = pl.read_parquet(inputs.bind(check_unsealed(Path(sample["path"])), sample["sha256"]))
                paired_sample = paired_w1_gate(joined, bags, witness)
        panel_wall_s[name] = time.perf_counter() - started
    perm, _ = _ranks(scores[PERM], ("reader",))
    if len(perm["reader"]) != 500:
        raise ValueError("registered SwapGuard permutation denominator changed")
    right, wrong = (scores[view].select("qid", "ik14", pl.col("reader").alias(LL)) for view in (RIGHT, PERM))
    guard = within_query_spearman(right, wrong)
    mrr = float(np.nan_to_num(perm["reader"]).mean())
    rho = guard["median_rho"]
    guard.update(perm_mrr_at_25=mrr, passed=mrr <= .090 and rho is not None and rho <= .12)
    receipt.write(out, {"scope": report["scope"], "w1": result, "swapguard": guard,
                        "w1_paired_sample": paired_sample, "fit_dose": report.get("dose"),
                        "selected_dose": report.get("selected_dose"), "fit_telemetry": report["telemetry"],
                        "gpu_busy_gate": report["gpu_busy_gate"], "epoch_budget_gate": report.get("epoch_budget_gate"),
                        "wall_s": time.perf_counter() - began, "panel_wall_s": panel_wall_s,
                        "fit": receipt.file_digest(fit / "fit.json"), "inputs": inputs.digests})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("panel", choices=PANELS)
    prep.add_argument("out", type=Path)
    near = commands.add_parser("prepare-nearest63")
    near.add_argument("tape", type=Path)
    near.add_argument("out", type=Path)
    near.add_argument("--tape-sha256", required=True)
    near.add_argument("--validation-owners", type=Path)
    near.add_argument("--validation-owners-sha256")
    gpu = commands.add_parser("score")
    gpu.add_argument("fit", type=Path)
    gpu.add_argument("geometry", type=Path)
    gpu.add_argument("out", type=Path)
    args = parser.parse_args()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.action in {"prepare", "prepare-nearest63"}:
        with TemporaryDirectory(dir=out.parent) as temp, usage.Scope() as scope:
            stage = Path(temp) / "geometry"
            stage.mkdir()
            if args.action == "prepare-nearest63" and bool(args.validation_owners) != bool(args.validation_owners_sha256):
                parser.error("supply the full validation owner tape and its digest together")
            report = (prepare(args.panel, stage) if args.action == "prepare"
                      else prepare_nearest63(check_unsealed(args.tape), args.tape_sha256, stage,
                                             (check_unsealed(args.validation_owners), args.validation_owners_sha256)
                                             if args.validation_owners is not None else None))
            receipt.write(stage / "manifest.json", report | {"usage": scope.report()})
            stage.rename(out)
    else:
        score(check_unsealed(args.fit), check_unsealed(args.geometry), out)


if __name__ == "__main__":
    main()
