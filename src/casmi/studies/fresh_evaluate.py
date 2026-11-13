"""Policy-aware evaluation of fresh M0/M01 candidate pools using frozen PoE math.

Raw core and provenance are policy-specific. This remains an explicitly
authorized mixed-producer conditional assay, not a pure generator experiment.
All preparation/fitting commands belong in mlq; no neural inference is done here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import polars as pl

from casmi.queries import read_queries
from casmi.studies import chimera_evaluate as base
from casmi.studies.chimera_readout import atomic_json, atomic_parquet
from casmi.studies.poe import lb_mix as frozen_lb_mix
from casmi.studies.poe import readout as frozen_readout

ROOT = base.ROOT
FRESH = ROOT / "data/tmp/refactor_20261107/chimera_one_site"
POLICIES = {"m0_299": ["M0"], "m01_299": ["M0", "M1"]}
GENERATOR = Path(__file__).with_name("chimera_one_site.py")
GENERATOR_HASH = "4130b40398ef484beccffa639e4e1bc7daeff5aec8f60ffd0ca624f60aeb4dff"
SCORER = Path(__file__).with_name("chimera_fresh_scores_v2.py")
SCORER_HASH = "3c0003c68a68ed072e39f5e924db22cf2bd1319b5c98d879ec8acc77c63864ef"
SCORER_ARCHIVE = Path(__file__).with_name("chimera_fresh_scores.py")
SCORER_ARCHIVE_HASH = "94c05c751dba482667ee798949c940d6f84d29698a44bde01754acb7d56f1e80"
EVALUATOR_HASH = "7b9b7c2d86c855efdfadd3f378a1d73fd49a7286dcdf8e3b6b1059d350f8c2c6"
READOUT = Path(base.__file__).with_name("chimera_readout.py")
READOUT_HASH = "b09ac12f135c7af57d86d24c5be6b6b87ec76bc4d5de351dfe7a34aa7683e7e3"
CORE = ["qid", "ik14", "smiles", "formula", "mono", "query_mass"]
SCOPE = ("fresh independent M0/M01 identity-before-299 admission; all original queries/folds/weights; "
         "current mixed-producer conditional pool/refit assay, not pure generator causality")
LIMITATIONS = [
    "The explicit Iteration 2 mixed-producer waiver permits measurement; it does not establish producer compatibility.",
    "Matched readout controls do not remove new-only neural-producer drift.",
    "Known-C3 generation is an oracle class policy; A3 dependencies and research selection are not fully nested.",
    "M0 and M01 are independently admitted under separate budgets/representatives, not nested candidate sets.",
]


def merged(*groups) -> dict:
    result = {}
    for group in groups:
        for path, digest in group.items():
            if path in result and result[path] != digest:
                raise ValueError(f"conflicting provenance binding: {path}")
            result[path] = digest
    return result


def checked(path: Path, complete: bool = True) -> dict:
    record = json.loads(path.read_text())
    if complete and record.get("complete") is not True:
        raise ValueError(f"incomplete producer: {path}")
    base.verify_bindings(record["bindings"])
    base.verify_bindings(record.get("outputs", {}))
    return record


def assay_metadata() -> tuple[dict, dict]:
    facts, files = {}, []
    for label, path in {
        "current_forward": base.OUT.parent / "chimera_readout/calibration/comparison.json",
        "archived_forward": base.OUT.parent / "chimera_readout_legacy_probe/calibration/comparison.json",
        "current_inverse": base.OUT.parent / "chimera_inverse_parity/current/comparison.json",
    }.items():
        if path.exists():
            record = json.loads(path.read_text())
            facts[label] = {"path": str(path.resolve()), "sha256": base.file_hash(path),
                            "status": record.get("status"), "passed": record.get("passed"), "acceptance_gate": False}
            files.append(path)
        else:
            facts[label] = {"status": "not_available", "acceptance_gate": False}
    return {"authority": "explicit Iteration 2 current mixed-producer conditional-assay instruction",
            "compatibility_not_asserted": True, "parity_facts": facts}, base.bindings(files)


def paths(args) -> dict[str, Path]:
    policy = args.policy
    return {"admitted": args.root / "c3" / policy / "new_rows.parquet",
            "provenance": args.root / "c3" / policy / "provenance.parquet",
            "generation": args.root / "c3/report.json", "manifest": args.root / "c3/manifest.json",
            "score": args.root / "stage2" / policy,
            "out": args.root / "evaluation" / policy / args.readout_policy,
            "base": args.root / "evaluation" / policy / "no_readout/expanded_short.parquet",
            "readout": args.root / "readout" / policy}


def inherited_args(args) -> Namespace:
    p = paths(args)
    restored = args.readout_policy == "restored"
    return Namespace(out=p["out"], shortlist=base.SHORT, new_evidence=p["score"] / "new_rows_evidence.parquet",
                     metric_ids=p["score"] / "new_metric_ids.parquet", old_metric_ids=p["score"] / "old_metric_ids.parquet",
                     admitted=p["admitted"], provenance=p["provenance"],
                     queries=ROOT / "data/splits/queries.parquet",
                     control_readout=p["readout"] / "control_readout.parquet" if restored else None,
                     treatment_readout=p["readout"] / "treatment_readout.parquet" if restored else None,
                     readout_manifest=p["readout"] / "heads.json" if restored else None,
                     arm=args.arm, protocol=args.protocol)


def isolated_output(args) -> None:
    output = paths(args)["out"].resolve()
    protected = [base.OUT, args.root / "c3", args.root / "stage2", args.root / "scores", args.root / "readout"]
    if any(output.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("fresh evaluation must not write inside immutable primary or producer artifacts")
    contexts = [(args.root / "evaluation" / policy / mode).resolve()
                for policy in POLICIES for mode in ("no_readout", "restored")]
    if len(set(contexts)) != len(contexts):
        raise ValueError("fresh policy/readout namespaces must be physically distinct")


def producer_contract(args) -> tuple[dict, dict]:
    base.verify_bindings({str(Path(base.__file__).resolve()): EVALUATOR_HASH})
    p = paths(args)
    generation, manifest = checked(p["generation"]), checked(p["manifest"], complete=False)
    evidence_file = p["score"] / "evidence.json"
    evidence = checked(evidence_file)
    if (generation.get("source_sha256") != GENERATOR_HASH
            or manifest["bindings"].get(str(GENERATOR.resolve())) != GENERATOR_HASH
            or generation.get("queries") != 1146 or manifest.get("queries") != 1146
            or manifest.get("protocol", {}).get("version") != "fresh-one-site-metric-before-budget-v1"):
        raise ValueError("fresh generation source/population/protocol differs from the declared policies")
    source_queries = base.query_table().filter(pl.col("cls") == "C3")["qid"].to_list()
    if set(manifest["task_bindings"]) != {f"c3_all_{qid}" for qid in source_queries}:
        raise ValueError("generation manifest must cover every eligible C3 query, including zero-output queries")
    required = {"complete": True, "policy": args.policy, "seed_k": 20,
                "mechanisms": POLICIES[args.policy], "backfill": False, "identity_rows_removed": 0}
    if any(evidence.get(key) != value for key, value in required.items()):
        raise ValueError("scoring receipt changes the admitted policy, mechanism/K filter or identity population")
    if (evidence["bindings"].get(str(SCORER.resolve())) != SCORER_HASH
            or evidence["bindings"].get(str(SCORER_ARCHIVE.resolve())) != SCORER_ARCHIVE_HASH):
        raise ValueError("fresh scoring receipt does not bind the reviewed exact-CORE policy publisher")
    snapshot, _ = producer_diagnostics(evidence)
    for source in (p["generation"], p["admitted"], p["provenance"]):
        key = str(source.resolve())
        if evidence["bindings"].get(key) != base.file_hash(source):
            raise ValueError("scoring receipt does not bind its exact admitted generation/provenance")
    outputs = [p["score"] / name for name in ("prepared_rows.parquet", "new_metric_ids.parquet",
               "old_metric_ids.parquet", "new_rows_evidence.parquet", "provenance.parquet")]
    if any(evidence["outputs"].get(str(path.resolve())) != base.file_hash(path) for path in outputs):
        raise ValueError("scoring receipt lacks exact complete policy-specific artifacts")
    bound = merged(base.bindings((p["generation"], p["manifest"], evidence_file, Path(__file__))),
                   generation["bindings"], generation["outputs"], manifest["bindings"],
                   evidence["bindings"], evidence["outputs"], snapshot["source_bindings"])
    return evidence, bound


def producer_diagnostics(evidence: dict) -> tuple[dict, dict]:
    """Preserve v2 source closures and distinguish potential from executed reuse."""
    snapshot, admission = evidence.get("producer_snapshot", {}), evidence.get("cache_admission", {})
    families = {"inverse", "forward", "analog", "environment"}
    if set(snapshot.get("family_source_paths", {})) != families or set(admission) != families:
        raise ValueError("fresh v2 receipt lacks complete producer-family diagnostics")
    base.verify_bindings(snapshot["source_bindings"])
    if any(path not in snapshot["source_bindings"]
           for paths in snapshot["family_source_paths"].values() for path in paths):
        raise ValueError("producer snapshot does not bind its full family source closure")
    if (snapshot["source_bindings"].get(str(SCORER.resolve())) != SCORER_HASH
            or snapshot["source_bindings"].get(str(SCORER_ARCHIVE.resolve())) != SCORER_ARCHIVE_HASH):
        raise ValueError("producer snapshot does not match the reviewed v2 and archived helper sources")
    totals = set()
    for info in admission.values():
        if (type(info.get("cached")) is not int or type(info.get("missing")) is not int
                or info["cached"] < 0 or info["missing"] < 0):
            raise ValueError("producer cache row counts must be nonnegative integers")
        totals.add(info["cached"] + info["missing"])
        if info.get("reuse_allowed") is False:
            if info["cached"] != 0 or info.get("decision") != "rescore_entire_family":
                raise ValueError("source-drift family must be entirely cold, never partly reused")
        elif info.get("reuse_allowed") is True:
            if info.get("decision") != "exact_CORE_reuse" or info.get("reasons"):
                raise ValueError("allowed cache family must have exact source/runtime agreement")
        else:
            raise ValueError("producer cache admission is not explicit")
    if len(totals) != 1:
        raise ValueError("producer-family coverage disagrees on the physical union population")
    return snapshot, admission


def fresh_provenance(registered: pl.DataFrame, admitted: pl.DataFrame, provenance: pl.DataFrame,
                     ids: pl.DataFrame, policy: str) -> pl.DataFrame:
    expected = {"qid": pl.UInt32, "ik14": pl.String, "metric_key": pl.String,
                "policy": pl.String, "scope": pl.String, "seed_rank": pl.UInt32}
    if any(provenance.schema.get(c) != dtype for c, dtype in expected.items()):
        raise ValueError("fresh provenance dtypes differ from the actual admission contract")
    for name, table in (("admitted", admitted), ("fresh provenance", provenance)):
        base.require_unique(table, base.KEYS, name)
    base.require_unique(provenance, ["qid", "metric_key"], "fresh canonical provenance")
    for table in (registered, provenance, ids):
        if (table.select(base.KEYS).join(admitted.select(base.KEYS), on=base.KEYS, how="anti").height
                or admitted.select(base.KEYS).join(table.select(base.KEYS), on=base.KEYS, how="anti").height):
            raise ValueError("fresh evidence/provenance must exactly cover all independently admitted policy rows")
    if provenance.filter((pl.col("policy") != policy) | (pl.col("scope") != "c3_all")
                         | ~pl.col("seed_rank").is_between(1, 20)
                         | pl.col("seed_rank").is_null() | pl.col("policy").is_null()
                         | pl.col("scope").is_null()).height:
        raise ValueError("fresh provenance has the wrong actual policy, scope or K20 seed range")
    labelled = registered.join(provenance.select(*base.KEYS, "policy", "scope", "seed_rank",
                                                 pl.col("metric_key").alias("admitted_metric_key")),
                                 on=base.KEYS, validate="1:1", maintain_order="left")
    if labelled.filter(pl.col("metric_key") != pl.col("admitted_metric_key")).height:
        raise ValueError("scored canonical identity differs from actual admitted policy provenance")
    return labelled.drop("admitted_metric_key")


def prepare(args) -> None:
    started = time.monotonic()
    isolated_output(args)
    p, a = paths(args), inherited_args(args)
    evidence, bound = producer_contract(args)
    short, new, admitted = (pl.read_parquet(path) for path in (base.SHORT, a.new_evidence, a.admitted))
    ids, old_ids = (pl.read_parquet(path) for path in (a.metric_ids, a.old_metric_ids))
    if evidence.get("rows") != admitted.height or new.height != admitted.height:
        raise ValueError("scoring may not silently remove, truncate or backfill fresh admitted candidates")
    core_digest = hashlib.sha256(new.select(CORE).sort(["qid", "ik14", "smiles"]).write_ndjson().encode()).hexdigest()
    if evidence.get("core_sha256") != core_digest:
        raise ValueError("fresh scoring core digest differs from actual policy evidence")
    missing = {column: {"null": new[column].null_count(),
                       "nonfinite_nonnull": int((~new[column].is_finite()).fill_null(False).sum())}
               for column in base.EVIDENCE if column in new.columns}
    if any(info["nonfinite_nonnull"] for info in missing.values()):
        raise ValueError("fresh evidence contains nonfinite non-null scores")
    if not new.select(CORE).sort(base.KEYS).equals(pl.read_parquet(p["score"] / "prepared_rows.parquet").select(CORE).sort(base.KEYS)):
        raise ValueError("scoring changed prepared candidate representations")
    q = base.query_table()
    truth = base.truth_registry(read_queries(a.queries).join(q.select("qid"), on="qid", how="semi"))
    expanded, registered = base.append_candidates(short, new, ids, truth, admitted, old_ids)
    provenance = pl.read_parquet(a.provenance)
    if not pl.read_parquet(p["score"] / "provenance.parquet").sort(base.KEYS).equals(provenance.sort(base.KEYS)):
        raise ValueError("scoring provenance must preserve the actual independently admitted policy")
    labelled = fresh_provenance(registered, admitted, provenance, ids, args.policy)
    support = base.support_table(short, expanded, truth, q)
    restored = args.readout_policy == "restored"
    names = base.artifacts(restored)
    p["out"].mkdir(parents=True, exist_ok=True)
    readout_inputs, readout_diagnostics, head = [], None, None
    if restored:
        head = base.validate_readout_receipt(a.readout_manifest, base.SHORT, p["base"],
                                            a.control_readout, a.treatment_readout, q.height)
        if (head.get("control_rows"), head.get("treatment_rows")) != (short.height, expanded.height):
            raise ValueError("readout receipt population differs from actual policy rows")
        dump_file = p["readout"] / "dump.json"
        if head["bindings"].get(str(dump_file.resolve())) != base.file_hash(dump_file) \
                or head["bindings"].get(str(READOUT.resolve())) != READOUT_HASH:
            raise ValueError("policy readout does not bind its exact current dump and frozen B09 source")
        dumped = checked(dump_file)
        if dumped["bindings"].get(str(p["admitted"].resolve())) != base.file_hash(p["admitted"]):
            raise ValueError("readout density dump did not consume this policy's exact admitted CORE")
        if not pl.read_parquet(p["base"]).equals(expanded):
            raise ValueError("readout context is not this policy's exact admitted expanded evidence")
        readout_inputs = [a.control_readout, a.treatment_readout]
        control, expanded, readout_diagnostics = base.apply_readout_tables(
            short, expanded, *(pl.read_parquet(path) for path in readout_inputs), q)
        atomic_parquet(p["out"] / names["control"], control)
        bound = merged(bound, head["bindings"], head["outputs"], dumped["bindings"], dumped["outputs"],
                       base.bindings((a.readout_manifest, dump_file)))
    for name, table in (("treatment", expanded), ("labels", labelled), ("support", support)):
        atomic_parquet(p["out"] / names[name], table)
    report = base.support_report(support)
    authorization, authorization_bindings = assay_metadata()
    report.update(scope=SCOPE, policy=args.policy, seed_k=20, mechanisms=POLICIES[args.policy],
                  conditional_producer_assay=True, parity_is_not_acceptance_gate=True,
                  authorization=authorization, limitations=LIMITATIONS,
                  producer_snapshot=evidence.get("producer_snapshot"), cache_admission=evidence.get("cache_admission"),
                  shortlist=str(base.SHORT.resolve()), original_rows=short.height, expanded_rows=expanded.height,
                  restored_readout=restored, original_rows_preserved=not restored,
                  original_non_readout_columns_preserved=True,
                  model_shortlists={"control": str(((p["out"] / names["control"]) if restored else base.SHORT).resolve()),
                                    "treatment": str((p["out"] / names["treatment"]).resolve())},
                  fwd_readout_policy="matched policy-specific restored tables" if restored else "uniform readout drop",
                  readout_inputs=[str(path.resolve()) for path in readout_inputs],
                  readout_diagnostics=readout_diagnostics, readout_producer=head,
                  evidence_missing=missing,
                  bindings=merged(bound, authorization_bindings,
                                  base.bindings((base.SHORT, a.queries, base.QUERIES, base.FOLDS, Path(base.__file__)))),
                  outputs=base.bindings(p["out"] / names[key] for key in (
                      "treatment", "labels", "support", *(["control"] if restored else []))),
                  elapsed_s=time.monotonic() - started)
    atomic_json(p["out"] / names["preparation"], report)
    print(json.dumps({key: report[key] for key in ("policy", "original_rows", "expanded_rows", "eligible_C3", "elapsed_s")}))


def verified_preparation(args) -> tuple[dict, Path]:
    isolated_output(args)
    p, a = paths(args), inherited_args(args)
    restored = args.readout_policy == "restored"
    names = base.artifacts(restored)
    path = p["out"] / names["preparation"]
    record = checked(path, complete=False)
    if (record.get("policy") != args.policy or record.get("conditional_producer_assay") is not True
            or record.get("restored_readout") is not restored):
        raise ValueError("prepared policy or conditional producer scope differs")
    expected = {"control": str(((p["out"] / names["control"]) if restored else base.SHORT).resolve()),
                "treatment": str((p["out"] / names["treatment"]).resolve())}
    inputs = [str(path.resolve()) for path in (a.control_readout, a.treatment_readout)] if restored else []
    if record.get("model_shortlists") != expected or record.get("readout_inputs") != inputs:
        raise ValueError("prepared evidence/readout paths differ from the exact requested policy context")
    return record, path


def canonical_recipe(command: list[str]) -> dict:
    if command[1:3] != ["-m", "casmi.studies.poe"]:
        raise ValueError("control was not produced by the frozen PoE entry point")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--shortlist", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smooth", type=float, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--drop", nargs="*", default=[])
    recipe, unknown = parser.parse_known_args(command[3:])
    if unknown:
        raise ValueError("control recipe includes unreviewed options")
    return {"smooth": recipe.smooth, "drop": recipe.drop}


def exact_control_evidence(source: pl.DataFrame, target: pl.DataFrame, short: pl.DataFrame,
                           expanded_prefix: pl.DataFrame) -> None:
    if not expanded_prefix.equals(short):
        raise ValueError("fresh base expanded prefix differs from immutable original SHORT")
    if not source.equals(target) or not source.drop("fwd_readout").equals(short.drop("fwd_readout")):
        raise ValueError("control evidence/schema/order is not exactly equivalent")
    for column in source.columns:
        if source.schema[column].is_float():
            a, b = source[column].drop_nulls().to_numpy(), target[column].drop_nulls().to_numpy()
            if not np.array_equal(a.view(np.uint8), b.view(np.uint8)):
                raise ValueError(f"control floating-point bits differ: {column}")


def math_sources() -> list[Path]:
    return [Path(base.__file__), Path(base.__file__).with_name("poe.py"),
            Path(base.__file__).with_name("refactor_eval.py"), ROOT / "src/casmi/rank.py",
            ROOT / "src/casmi/metric.py", ROOT / "src/casmi/eval/report.py", base.QUERIES, base.FOLDS]


def reuse_control(args) -> None:
    """Copy a saved MAIN control only after evidence, recipe, prefix and source proof."""
    started = time.monotonic()
    preparation, preparation_path = verified_preparation(args)
    p = paths(args)
    restored = args.readout_policy == "restored"
    tag = base.fit_tag("control", args.protocol, restored)
    source_path = base.OUT / f"{tag}_paired.json"
    source = json.loads(source_path.read_text())
    base.verify_bindings(source["bindings"])
    base.verify_bindings(source["outputs"])
    if (source.get("arm"), source.get("protocol"), source.get("restored_readout"), source.get("nboot")) != (
            "control", args.protocol, restored, 2000):
        raise ValueError("MAIN control protocol/readout/paired recipe does not match")
    command = base.fit_command("control", args.protocol, p["out"], base.SHORT, restored=restored)
    if canonical_recipe(source["command"]) != canonical_recipe(command):
        raise ValueError("control smoothing/drop recipe is not exactly equivalent")
    current_sources = base.bindings(math_sources())
    if any(source["bindings"].get(name) != digest for name, digest in current_sources.items()):
        raise ValueError("control math, folds or query weights changed since the source fit")
    source_short = Path(source["shortlist"])
    target_short = Path(preparation["model_shortlists"]["control"])
    short = pl.read_parquet(base.SHORT)
    prefix = pl.read_parquet(p["base"]).head(short.height)
    exact_control_evidence(pl.read_parquet(source_short), pl.read_parquet(target_short), short, prefix)
    bindings = merged(source["bindings"], source["outputs"], current_sources,
                      base.bindings((source_path, source_short, target_short, p["base"], preparation_path,
                                     Path(__file__), p["out"] / base.artifacts(restored)["support"])))
    target_receipt = p["out"] / f"{tag}_paired.json"
    if target_receipt.exists():
        prior = json.loads(target_receipt.read_text())
        base.verify_bindings(prior["bindings"])
        base.verify_bindings(prior["outputs"])
        if (prior.get("source_control_receipt") != str(source_path.resolve()) or prior.get("policy") != args.policy
                or prior.get("protocol") != args.protocol or prior.get("restored_readout") is not restored
                or prior.get("shortlist") != str(target_short.resolve())):
            raise ValueError("fresh control already belongs to a different execution")
        print("reuse existing verified fresh control receipt", flush=True)
        return
    source_oof = base.OUT / f"{tag}_oof_0.03.npy"
    source_model = base.OUT / f"{tag}.json"
    if source["outputs"].get(str(source_oof.resolve())) != base.file_hash(source_oof) \
            or source["outputs"].get(str(source_model.resolve())) != base.file_hash(source_model):
        raise ValueError("source control receipt does not bind the exact saved OOF/model outputs")
    oof = np.load(source_oof)
    q = base.query_table()
    if oof.shape != (q.height,) or not np.isfinite(oof).all() or ((oof < 0) | (oof > 1)).any():
        raise ValueError("control OOF array does not follow the fixed query population")
    target_oof, target_model = p["out"] / source_oof.name, p["out"] / source_model.name
    if target_oof.exists() or target_model.exists():
        raise ValueError("unreceipted control outputs already exist; do not overwrite them")
    shutil.copyfile(source_oof, target_oof)
    shutil.copyfile(source_model, target_model)
    result = source | {"scope": SCOPE, "policy": args.policy, "shortlist": str(target_short.resolve()),
                       "source_shortlist": str(source_short.resolve()), "execution": "exact control OOF reuse; no fresh fit",
                       "source_control_receipt": str(source_path.resolve()), "equivalent_recipe": command,
                       "evidence_prefix_recipe_source_protocol_verified": True, "bindings": bindings,
                       "outputs": base.bindings((target_oof, target_model)),
                       "source_fit_elapsed_s": source.get("elapsed_s"), "reuse_elapsed_s": time.monotonic() - started}
    result.pop("elapsed_s", None)
    atomic_json(target_receipt, result)
    print(json.dumps({k: result[k] for k in ("policy", "protocol", "execution", "reuse_elapsed_s")}))


def run(args) -> None:
    preparation, _ = verified_preparation(args)
    p, a = paths(args), inherited_args(args)
    restored = args.readout_policy == "restored"
    if args.mode == "fit":
        receipt = p["out"] / f"{base.fit_tag(args.arm, args.protocol, restored)}_paired.json"
        if receipt.exists():
            previous = json.loads(receipt.read_text())
            base.verify_bindings(previous["bindings"])
            base.verify_bindings(previous["outputs"])
            raise ValueError("complete fresh fit/control result already exists; preserve its execution provenance")
        base.fit(a)
        report_path = receipt
    else:
        base.readout(a)
        report_path = p["out"] / base.artifacts(restored)["report"]
    result = json.loads(report_path.read_text())
    result.update(scope=SCOPE, policy=args.policy, conditional_producer_assay=True,
                  actual_policy_provenance=preparation["bindings"],
                  authorization=preparation["authorization"], limitations=LIMITATIONS,
                  producer_limitation="matched controls do not remove new-only NN producer drift")
    for protocol in result.get("protocols", {}).values():
        for key in ("control_vs_frozen", "generator_increment", "treatment_vs_frozen"):
            protocol[key]["scope"] = SCOPE
    atomic_json(report_path, result)


def c3_readout(q: pl.DataFrame, rr: np.ndarray, ref: np.ndarray) -> dict:
    mask = (q["cls"] == "C3").to_numpy()
    selected = q.filter(mask)
    mass = selected["wh"].sum()
    if mass <= 0:
        raise ValueError("all-C3 readout requires positive frozen C3 weight")
    lb_mass = frozen_lb_mix(q).filter(pl.col("cls") == "C3")["wh"].sum()
    contribution = frozen_readout(selected, rr[mask], ref[mask], nboot=2000, lb=False)
    conditional = frozen_readout(selected.with_columns(wh=pl.col("wh") / mass),
                                  rr[mask], ref[mask], nboot=2000, lb=False)
    return {"n": selected.height, "nboot": 2000, "positive_weight_queries": int((selected["wh"] > 0).sum()),
            "headline_contribution": contribution,
            "conditional_C3_MRR": conditional,
            "lb_mix_contribution_delta": contribution["delta"] * lb_mass / mass,
            "lb_mix_contribution_ci90": [value * lb_mass / mass for value in contribution["delta_ci90"]],
            "scope": "C3-weighted subset; e180 has zero headline/LB weight; contributions are not global MRR"}


def compare(args) -> None:
    q = base.query_table()
    reports, result, all_bindings = {}, {"scope": SCOPE, "readout_policy": args.readout_policy,
                                       "protocols": {}, "limitations": LIMITATIONS}, {}
    restored = args.readout_policy == "restored"
    for policy in POLICIES:
        policy_args = Namespace(**vars(args) | {"policy": policy})
        preparation, preparation_path = verified_preparation(policy_args)
        p = paths(policy_args)
        path = p["out"] / base.artifacts(restored)["report"]
        report = json.loads(path.read_text())
        base.verify_bindings(report["bindings"])
        if report.get("policy") != policy:
            raise ValueError("policy comparison reads a different arm")
        for protocol in ("full", "route_free"):
            for arm in ("control", "treatment"):
                receipt_path = p["out"] / f"{base.fit_tag(arm, protocol, restored)}_paired.json"
                receipt = json.loads(receipt_path.read_text())
                base.verify_bindings(receipt["bindings"])
                base.verify_bindings(receipt["outputs"])
                if (receipt.get("policy"), receipt.get("arm"), receipt.get("protocol"),
                        receipt.get("restored_readout"), receipt.get("shortlist")) != (
                        policy, arm, protocol, restored, preparation["model_shortlists"][arm]):
                    raise ValueError("policy comparison fit receipt has a different policy/arm/protocol/evidence")
                oof_path = p["out"] / f"{base.fit_tag(arm, protocol, restored)}_oof_0.03.npy"
                if receipt["outputs"].get(str(oof_path.resolve())) != base.file_hash(oof_path):
                    raise ValueError("policy comparison ranks are not the exact bound OOF output")
                all_bindings = merged(all_bindings, base.bindings((receipt_path,)), receipt["outputs"])
        reports[policy] = (report, p["out"])
        all_bindings = merged(all_bindings, base.bindings((path, preparation_path)), preparation["bindings"], preparation["outputs"])
    for protocol in ("full", "route_free"):
        ranks = {policy: {arm: np.load(out / f"{base.fit_tag(arm, protocol, restored)}_oof_0.03.npy")
                          for arm in ("control", "treatment")} for policy, (_, out) in reports.items()}
        reference = np.load(base.BASE / ("poe_v2_oof_0.03.npy" if protocol == "full" else "abl_gen_oof_0.03.npy"))
        pair = base.paired(q, ranks["m01_299"]["treatment"], ranks["m0_299"]["treatment"])
        pair["scope"] = SCOPE + "; actual M01 minus M0 endpoints, not a subset or isolated ring-walk effect"
        result["protocols"][protocol] = {
            "m01_minus_m0": pair,
            "m01_minus_m0_all_C3": c3_readout(q, ranks["m01_299"]["treatment"], ranks["m0_299"]["treatment"]),
            "control_difference": base.paired(q, ranks["m01_299"]["control"], ranks["m0_299"]["control"]),
            "policies": {policy: {"matched_increment": reports[policy][0]["protocols"][protocol]["generator_increment"],
                                   "all_C3_matched_increment": c3_readout(q, ranks[policy]["treatment"], ranks[policy]["control"]),
                                   "treatment_vs_frozen": reports[policy][0]["protocols"][protocol]["treatment_vs_frozen"],
                                   "all_C3_vs_frozen": c3_readout(q, ranks[policy]["treatment"], reference),
                                   "cohorts": reports[policy][0]["protocols"][protocol]["cohorts"]} for policy in POLICIES}}
    result["bindings"] = merged(all_bindings, base.bindings((Path(__file__),)))
    destination = args.root / "evaluation" / f"comparison_{args.readout_policy}.json"
    atomic_json(destination, result)
    print(json.dumps({"out": str(destination), "scope": SCOPE}))


def cli(args, mode: str, policy: str | None = None, readout_policy: str | None = None,
        arm: str | None = None, protocol: str | None = None) -> list[str]:
    command = [sys.executable, "-m", "casmi.studies.fresh_evaluate", mode, "--root", str(args.root)]
    for name, value in (("policy", policy), ("readout-policy", readout_policy), ("arm", arm), ("protocol", protocol)):
        if value is not None:
            command += ["--" + name, value]
    return command


def commands(args) -> None:
    plan = {"scope": SCOPE, "source_sha256": base.file_hash(Path(__file__)),
            "producer_sources": {str(SCORER): SCORER_HASH, str(SCORER_ARCHIVE): SCORER_ARCHIVE_HASH},
            "queue": {"priority": 0, "gpu_exclusive": True,
             "max_memory_heavy_jobs": 2, "memory_scope": "28G/no-swap", "per_attempt_minutes_at_most": 15,
             "polars_threads": 16, "root_submits_only": True}, "policies": {}}
    for policy in ([args.policy] if args.policy else POLICIES):
        specific = Namespace(**vars(args) | {"policy": policy, "readout_policy": "no_readout"})
        p = paths(specific)
        entry = {"prepare_no_readout": cli(args, "prepare", policy, "no_readout"),
                 "density_dump": [sys.executable, "-m", "casmi.studies.chimera_readout", "dump",
                                  "--out", str(p["readout"]), "--candidates", str(p["admitted"]), "--workers", "8"],
                 "heads": [sys.executable, "-m", "casmi.studies.chimera_readout", "heads",
                           "--out", str(p["readout"]), "--expanded", str(p["base"])],
                 "prepare_restored": cli(args, "prepare", policy, "restored"), "readout_policies": {}}
        for readout_policy in ("no_readout", "restored"):
            entry["readout_policies"][readout_policy] = {
                "reuse_controls_only_after_exact_proof": [cli(args, "reuse-control", policy, readout_policy,
                                                              protocol=protocol) for protocol in ("full", "route_free")],
                "separate_controls_if_valid_evidence_differs": [cli(args, "fit", policy, readout_policy, "control", protocol)
                                                               for protocol in ("full", "route_free")],
                "fit_treatments": [cli(args, "fit", policy, readout_policy, "treatment", protocol)
                                   for protocol in ("full", "route_free")],
                "paired_readout": cli(args, "readout", policy, readout_policy)}
        plan["policies"][policy] = entry
    plan["compare_policies"] = [cli(args, "compare", readout_policy=policy) for policy in ("no_readout", "restored")]
    plan["cost_prediction_not_measurement"] = {
        "treatment_fits": "8 if both readout policies; MAIN empirical 309-445 s/fit, fresh size/curvature may differ; use resume and 15m cap",
        "control_fits": "0 only if all exact equivalence proofs pass; otherwise up to8 separate control fits",
        "density": "one dump/head lease per policy; primary143490-row dump73.6s suggests row-linear~176s at342654 rows; fragment cost may differ",
        "head": "primary26.3s; actual per-policy context and timings must be measured"}
    plan["reuse_failure_policy"] = ("root selects reuse OR separate valid control fits; "
                                    "data/prefix/policy/hash integrity failures stop and must not be bypassed")
    print(json.dumps(plan, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "reuse-control", "fit", "readout", "compare", "commands"])
    ap.add_argument("--root", type=Path, default=FRESH)
    ap.add_argument("--policy", choices=POLICIES)
    ap.add_argument("--readout-policy", choices=["no_readout", "restored"], default="no_readout")
    ap.add_argument("--arm", choices=["control", "treatment"], default="treatment")
    ap.add_argument("--protocol", choices=["full", "route_free"], default="full")
    args = ap.parse_args()
    if args.mode not in ("compare", "commands") and args.policy is None:
        ap.error("--policy is required for policy preparation/fitting")
    {"prepare": prepare, "reuse-control": reuse_control, "fit": run, "readout": run,
     "compare": compare, "commands": commands}[args.mode](args)


if __name__ == "__main__":
    main()
