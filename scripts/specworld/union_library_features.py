"""Score independently acquired library references on the exact held W1 slate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import require_reference_prefix
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_library import (
    EXACT_FEATURES,
    KEY,
    acquisition_conditions,
    matched_pairs,
    reference_scores,
)
from scripts.ceiling_audit.identifiability import versioned_ce
from scripts.frag_physics.roster import Inputs
from scripts.iso_rag import c1_census
from scripts.iso_rag.reference_guard import copy_components
from scripts.specworld.assemble_union_plateau_features import ROOT, _artifact, _read
from scripts.specworld.prepare_union_native_shard import _nomination
from scripts.specworld.score_union_forward_v4 import RECIPIENT_SHA
from scripts.specworld.score_union_physics_v5 import _signed
from scripts.specworld.union_reference_roles import (
    C1_SCOPE,
    PRECISE_SCOPE,
    ROUTE,
    accurate_mz,
    measured_reference_rows,
)
from scripts.specworld.union_reference_roles import FORMAT as ROLES
from scripts.specworld.union_spectrum_views import open_v4_slots

FORMAT = "casmi-union-stock-w1-reference-features-v1"
W1_CENSUS = "9c4d29f120530dfe92d869c3d0cd856c0b68959e530add31de0ac2484ec341ae"
W1_REFERENCE = Path("tmp/iso_rag_20261124/c1-w1/census.json")
COPY_REPLAY_LIMIT = 8_000_000


def _stock_w1(data: Path, receipts: Inputs, *, accept_accurate: bool):
    archive = _read(receipts, data / W1_REFERENCE, W1_CENSUS)
    analog_path = data / c1_census.ANALOG
    analog = _read(receipts, analog_path, archive["inputs"]["analog_guard"])["guard"]
    directory = data / c1_census.GUARD
    guard = _read(receipts, directory / "manifest.json", analog["guard"])
    held = pl.read_parquet(_artifact(receipts, directory, guard, "outer-keys.parquet"))["metric_key"]
    meta, keys = c1_census.metadata(data, guard, analog["mirrors"])
    exact, processed, copy_sources = c1_census.source_snapshots(data, meta, analog["mirrors"])
    archive_path = data / c1_census.UNIFIED / "eval/w1"
    bags = _read(receipts, archive_path / "eval.json", archive["inputs"]["native"])
    full = pl.read_parquet(_artifact(receipts, archive_path, bags, "bags.parquet"))
    blocked, veto, _, w1_sources = c1_census.w1_roles(data, guard, meta, full, held)
    legacy = pl.read_parquet(receipts.bind(data / c1_census.HISTORICAL_PROCESSED, analog["processed_copy_input"]),
                             columns=["kind", "row"]).filter(kind="processed")["row"].unique().to_numpy()
    blocked = np.union1d(blocked, legacy)
    components = copy_components(exact, processed)
    if accept_accurate:
        meta = meta.with_columns(accurate_mz(data, data / c1_census.LIBRARY, receipts))
    measured = measured_reference_rows(meta).rename({"ref_scan": "spec_row"})
    public = meta.join(measured, on="spec_row", how="semi").join(keys, on="mol_id", validate="m:1")
    clean = ~np.isin(components, np.unique(components[blocked]))
    # Public reference evidence is admitted uniformly for every candidate key.
    # The registered physical W1 scan veto and other panels' embargoes still apply.
    admitted = public.filter(pl.Series(clean[public["spec_row"].to_numpy()]) & ~pl.col("key").is_in(veto.implode()))
    original = w1_sources.pop("full_query_acquisitions")
    return (meta, full, admitted, exact, processed, components, blocked, original,
            {"w1": w1_sources, "processed_copy": copy_sources})


def w1(data: Path, held_root: Path, out: Path, *, accept_accurate: bool = False) -> dict:
    data, held_root, out = map(check_unsealed, (data, held_root, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        base, wide = (held_root / name for name in ("top3-features", "legacy-append-features"))
        top3, both = (_read(inputs, path / "manifest.json") for path in (base, wide))
        if top3["panel"] != "w1" or both["panel"] != "w1" or top3["owners"] != 1713 or both["owners"] != 1713:
            raise ValueError("expected the exact 1713 donor-disjoint W1 menu and append")
        slate_path = _signed(base, top3["slate"])
        slate = _read(inputs, slate_path)
        roster = pl.read_parquet(_artifact(inputs, slate_path.parent, slate, "queries.parquet"),
                                 columns=["qid", "bag_id", "spectra"]).sort("qid")
        candidates = pl.read_parquet(_artifact(inputs, wide, both, "features.parquet"), columns=KEY).sort(KEY)
        meta, full, admitted, exact, processed, components, blocked, original, provenance = _stock_w1(
            data, inputs, accept_accurate=accept_accurate,
        )
        physical = full.select("qid", "bag_id", "spectra").cast(roster.schema)
        if roster.join(physical, on=roster.columns, how="anti").height or len(candidates) != both["rows"]:
            raise ValueError("W1 reference export changed the signed independent evaluation roster or slate")
        path = data / c1_census.LIBRARY
        store = SpectrumStore(path)
        energy = versioned_ce(path, data, inputs)
        scans = (roster.select("qid", condition_scan="spectra").explode("condition_scan", empty_as_null=False)
                 .with_columns(peak_scan=pl.col("condition_scan")))
        queries = acquisition_conditions(meta, scans, "condition_scan", energy)
        qcomponent = components[queries["condition_scan"].to_numpy()]
        queries = queries.with_columns(pl.Series("condition_copy", qcomponent), pl.Series("peak_copy", qcomponent))
        catalog = admitted.select(metric_key="key", ref_scan="spec_row").join(
            candidates.select("metric_key").unique(), on="metric_key", how="semi",
        )
        references = acquisition_conditions(meta, catalog, "ref_scan", energy)
        references = references.with_columns(pl.Series("ref_copy", components[references["ref_scan"].to_numpy()]))
        provisional = matched_pairs(candidates, queries, references)
        replay, copy_stats, copy_inputs = c1_census.replay_candidates(
            data, meta, original, provisional["ref_scan"].unique().sort().to_numpy(), COPY_REPLAY_LIMIT,
        )
        if not replay.is_empty():
            witnesses = replay.select("query_row", "reference_row").to_numpy()
            closed = copy_components(exact, np.concatenate((processed, witnesses)))
            independent = ~np.isin(closed[provisional["ref_scan"].to_numpy()], np.unique(closed[blocked]))
            pairs = provisional.filter(pl.Series(independent))
        else:
            pairs = provisional
        table = reference_scores(candidates, pairs, store, store)
        stage = Path(scratch) / "evidence"
        stage.mkdir()
        table.write_parquet(stage / "reference.parquet")
        replay.write_parquet(stage / "copy-replay.parquet")
        result = {"format": FORMAT, "queries": len(roster), "rows": len(table), "provisional_pairs": len(provisional),
                  "matched_pairs": len(pairs), "coverage": table["ref_count"].gt(0).sum(),
                  "reference_precision": PRECISE_SCOPE if accept_accurate else C1_SCOPE,
                  "inputs": inputs.digests, "reference_admission": provenance, "processed_replay": copy_stats,
                  "processed_replay_inputs": copy_inputs, "usage": scope.report(),
                  "outputs": {file.name: receipt.file_digest(file) for file in stage.iterdir()}}
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def v4_support(data: Path, roles: Path, out: Path) -> dict:
    """Audit the C1 acquisition conditions before producing any training features."""
    data, roles, out = map(check_unsealed, (data, roles, out))
    if out.exists():
        raise FileExistsError(out)
    inputs = Inputs()
    with usage.Scope() as scope:
        root = data / ROOT / "formula-recipients"
        first = _read(inputs, root / "manifest.json", RECIPIENT_SHA)
        simulation = _read(inputs, roles / "manifest.json")
        if simulation["format"] != ROLES or simulation["inputs"][str(root / "manifest.json")] != receipt.file_digest(
            root / "manifest.json"
        ):
            raise ValueError("simulation uses a different signed first-view acquisition roster")
        query = pl.read_parquet(_artifact(inputs, roles, simulation, "queries.parquet"),
                                columns=["qid", "metric_key", "fold", "cls"]).filter(pl.col("cls") == "C1")
        same = pl.read_parquet(_artifact(inputs, roles, simulation, "c1-references.parquet"))
        prefix = inputs.bind(Path(first["raw"]) / "meta.parquet")
        library = data / c1_census.LIBRARY
        meta = (pl.read_parquet(inputs.bind(library / "meta.parquet"),
                                columns=["spec_id", "mol_id", "adduct", "mode", "precursor_mz", "high_res"])
                .with_row_index("spec_row").cast({"spec_row": pl.Int64}))
        require_reference_prefix(pl.read_parquet(prefix, columns=["spec_id", "mol_id"]), meta.select("spec_id", "mol_id"))
        dose = versioned_ce(library, data, inputs)
        known = meta.filter(pl.col("high_res")).select(pl.col("spec_row").alias("ref_scan"))
        refs = acquisition_conditions(meta, same.select("qid", "metric_key", ref_scan="scan", ref_copy="copy_root")
                                      .join(known, on="ref_scan", how="semi"), "ref_scan", dose)
        cover = []
        for fold in range(4):
            name = f"fold{fold}.parquet"
            active = query.filter(pl.col("fold") == fold).select(KEY)
            path = inputs.bind(root / name, first["outputs"][name]["digest"])
            conditions_only = (pl.read_parquet(path, columns=["qid", "spectra"]).join(active, on="qid", how="semi")
                               .select("qid", condition_scan="spectra").explode("condition_scan", empty_as_null=False)
                               .with_columns(peak_scan=pl.col("condition_scan"),
                                             condition_copy=pl.lit(None, pl.Int64),
                                             peak_copy=pl.lit(None, pl.Int64)))
            received = acquisition_conditions(meta, conditions_only, "condition_scan", dose)
            pairs = matched_pairs(active, received, refs.join(active, on=KEY, how="semi"))
            supported = pairs["qid"].n_unique()
            cover.append({"fold": fold, "simulated_c1": len(active), "matched_c1": supported,
                          "matched_pairs": len(pairs), "right_scans": len(received)})
        report = {"simulation": receipt.file_digest(roles / "manifest.json"), "inputs": inputs.digests,
                  "coverage": cover, "usage": scope.report()}
        out.parent.mkdir(parents=True, exist_ok=True)
        receipt.write(out, report)
    return report


def _view(meta, dose, roots, scans):
    conditions = acquisition_conditions(meta, scans, "condition_scan", dose)
    for name in ("condition", "peak"):
        conditions = conditions.join(roots.rename({"scan": f"{name}_scan", "copy_root": f"{name}_copy"}),
                                     on=f"{name}_scan", how="left", validate="m:1")
        if conditions[f"{name}_copy"].null_count():
            raise ValueError("a matched library scan lacks its signed V4 copy root")
    return conditions


def v4_tape(data: Path, roles: Path, nomination: Path, out: Path) -> dict:
    """Score a signed V4 fold once using its complement and the declared C1 exception."""
    data, roles, nomination, out = map(check_unsealed, (data, roles, nomination, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        stage = Path(scratch) / "scores"
        stage.mkdir()
        root = data / ROOT
        current = nomination / "manifest.json"
        if not current.is_file():
            current = nomination / "profile.json"
        nominee = _read(inputs, current)
        fold = nominee["scope"]["excluded_fold"]
        role = _read(inputs, roles / "manifest.json")
        route = _read(inputs, root / "family-routes/manifest.json", ROUTE)
        if (role["format"] != ROLES or role.get("c1_eligibility") not in {C1_SCOPE, PRECISE_SCOPE} or fold not in range(4)
                or role["inputs"][str(root / "family-routes/manifest.json")] != receipt.file_digest(
                    root / "family-routes/manifest.json")
                or not nominee["parts"]):
            raise ValueError("expected the signed comparable C1 and C3 simulation for this V4 fold")
        first = _read(inputs, root / "formula-recipients/manifest.json", RECIPIENT_SHA)
        name = f"fold{fold}.parquet"
        path = inputs.bind(root / "formula-recipients" / name, first["outputs"][name]["digest"])
        queries = pl.read_parquet(path, columns=["qid", "spectra"])
        slots, physical = open_v4_slots(root / "formula-recipients", root / "family-routes", fold)
        scans = pl.read_parquet(_artifact(inputs, root / "family-routes", route, "routes.parquet"),
                                columns=["scan", "metric_key", "copy_root", "fold"])
        own = (pl.read_parquet(_artifact(inputs, roles, role, "c1-references.parquet"))
               .filter(pl.col("fold") == fold))
        removed = pl.read_parquet(_artifact(inputs, roles, role, "c3-catalogue-mask.parquet"))
        admitted = scans.filter(pl.col("fold") != fold)
        lib_path = data / c1_census.LIBRARY
        store = SpectrumStore(lib_path)
        prefix = inputs.bind(Path(first["raw"]) / "meta.parquet")
        inputs.bind(lib_path / "meta.parquet")
        require_reference_prefix(pl.read_parquet(prefix, columns=["spec_id", "mol_id"]),
                                 store.meta.select("spec_id", "mol_id"))
        dose = versioned_ce(lib_path, data, inputs)
        meta = store.meta.with_row_index("spec_row").cast({"spec_row": pl.Int64})
        if role["c1_eligibility"] == PRECISE_SCOPE:
            meta = meta.with_columns(accurate_mz(data, lib_path, inputs))
        high = measured_reference_rows(meta)
        normal = acquisition_conditions(meta, admitted.select("metric_key", ref_scan="scan", ref_copy="copy_root")
                                        .join(high, on="ref_scan", how="semi"), "ref_scan", dose)
        positive = acquisition_conditions(meta, own.select(*KEY, ref_scan="scan", ref_copy="copy_root")
                                          .join(high, on="ref_scan", how="semi"), "ref_scan", dose)
        roots = scans.select("scan", "copy_root")
        right = _view(meta, dose, roots, queries.select("qid", condition_scan="spectra")
                      .explode("condition_scan", empty_as_null=False).with_columns(peak_scan=pl.col("condition_scan")))
        wrong = _view(meta, dose, roots, slots.select("qid", "condition_scan", "peak_scan").cast(
            {"qid": pl.Int64, "condition_scan": pl.Int64, "peak_scan": pl.Int64},
        ))
        reports = []
        for part in nominee["parts"]:
            ordinal = part["source_part"]["number"]
            _, _, slate = _nomination(nomination, ordinal, nominee["limit"], inputs)
            offered = slate.join(removed, on=KEY, how="anti").sort(KEY)
            local = offered.select(KEY)
            recipients = local.select("qid").unique()
            output = offered
            for name, view in (("right", right), ("wrong", wrong)):
                subset = view.join(recipients, on="qid", how="semi")
                pairs = pl.concat((matched_pairs(local, subset, normal), matched_pairs(local, subset, positive)))
                values = reference_scores(local, pairs, store, store)
                if name == "wrong":
                    values = (values.join(subset.select("qid").unique().with_columns(valid=pl.lit(True)),
                                          on="qid", how="left", validate="m:1", maintain_order="left")
                              .with_columns(pl.when(pl.col("valid")).then(pl.col(key)).alias(key)
                                            for key in EXACT_FEATURES))
                output = output.hstack(values.select(pl.col(key).alias(f"{name}_{key}") for key in EXACT_FEATURES))
            file = stage / f"part-{ordinal:06d}.parquet"
            output.write_parquet(file)
            reports.append({"part": ordinal, "rows": len(output), "masked": len(slate) - len(output),
                            "right_supported": output["right_ref_count"].gt(0).sum(),
                            "wrong_supported": output["wrong_ref_count"].gt(0).sum(),
                            "output": receipt.file_digest(file)})
        result = {"format": "casmi-union-v4-library-feature-shards-v1", "fold": fold, "parts": reports,
                  "physical": physical, "inputs": inputs.digests, "scope": scope.report()}
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--held-root", type=Path)
    source.add_argument("--roles", type=Path)
    parser.add_argument("--nomination", type=Path)
    parser.add_argument("--accept-accurate", action="store_true", help="also admit the shared libmatch accurate-m/z records")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.nomination is not None:
        if args.roles is None:
            parser.error("V4 nominee scoring requires the signed simulation roles")
        report = v4_tape(args.data, args.roles, args.nomination, args.out)
    else:
        report = (w1(args.data, args.held_root, args.out, accept_accurate=args.accept_accurate)
                  if args.held_root is not None else
                  v4_support(args.data, args.roles, args.out))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
