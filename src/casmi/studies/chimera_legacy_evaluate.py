"""Qualify and apply archived-W1 forward scores to new chimera rows only.

The frozen evaluator and main-producer artifacts are unchanged. This additive
namespace requires both the 96-row probe and the complete dump to pass the
original f9 parity gate, then reuses the original append/support/PoE routines.
Run preparation and all fits through mlq with the existing resource limits.
"""

from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import polars as pl

from casmi.studies import chimera_evaluate as evaluator
from casmi.studies import chimera_inverse_parity as inverse
from casmi.studies.chimera_legacy_forward import FULL, ORIGINAL_PREPARATION, PROBE, checked_report
from casmi.studies.chimera_readout import atomic_json, atomic_parquet
from casmi.studies.chimera_readout_parity import LIMITS

OUT = evaluator.ROOT / "data/tmp/refactor_20261106/chimera_stage2_legacy"
KEYS = evaluator.KEYS
FORWARD = ["fwd_ll", "fwd_explained"]
ADAPTER = Path(__file__).with_name("chimera_legacy_forward.py")
COMPARATOR = Path(__file__).with_name("chimera_readout_parity.py")
FROZEN = {
    str(ADAPTER.resolve()): "8bef0c65bf8bc0bff0a520a2f4d37167caa4cfe75e7d2b72cb0efc8b86ab2594",
    str(COMPARATOR.resolve()): "f9b22bb7461ff2d321f76b142939a796db230d9d95eb047f134b051b571e4dd5",
    str(Path(evaluator.__file__).resolve()): "7b9b7c2d86c855efdfadd3f378a1d73fd49a7286dcdf8e3b6b1059d350f8c2c6",
    str(ADAPTER.with_name("chimera_readout.py").resolve()): "b09ac12f135c7af57d86d24c5be6b6b87ec76bc4d5de351dfe7a34aa7683e7e3",
}
INVERSE_SOURCE = Path(inverse.__file__).resolve()
INVERSE_HASH = "5d36d0d7923ef50feb90d9fd858a42425eaa627ca8c9d82ef874479b20353d41"


def merge_bindings(*groups: dict[str, str]) -> dict[str, str]:
    merged = {}
    for group in groups:
        for path, digest in group.items():
            if path in merged and merged[path] != digest:
                raise ValueError(f"conflicting source bindings: {path}")
            merged[path] = digest
    return merged


def validate_forward_producer(overlay: Path, dump_path: Path, probe_path: Path,
                              comparison_path: Path, expected_rows: int) -> dict:
    """Reject failed, partial, stale or differently sourced parity qualifications."""
    evaluator.verify_bindings(FROZEN)
    original = checked_report(ORIGINAL_PREPARATION)
    records = [(ORIGINAL_PREPARATION, original)]
    original_reference = pl.read_parquet(ORIGINAL_PREPARATION.parent / "reference.parquet")
    if (original.get("limits") != LIMITS or original_reference.height != 96
            or original_reference["qid"].n_unique() != 24):
        raise ValueError("the original frozen 96-row calibration reference is required")
    for label, path, new_rows in (("probe", probe_path, 0), ("full", comparison_path, expected_rows)):
        comparison = checked_report(path)
        dump_file = path.parent.parent / "dump.json"
        dumped = checked_report(dump_file)
        prepared_file = path.parent / "prepare.json"
        prepared = checked_report(prepared_file)
        reference_file = path.parent / "reference.parquet"
        reference = pl.read_parquet(reference_file)
        if (comparison.get("status") != "pass" or comparison.get("passed") is not True
                or comparison.get("limits") != LIMITS or comparison.get("pooled", {}).get("rows") != 96
                or comparison.get("pooled", {}).get("finite_current") != 96):
            raise ValueError(f"{label} must pass the complete, unmodified f9 parity gate")
        required = {"dtype": "cuda_bfloat16", "compiled": True, "producer": "archived_W1_forward_score",
                    "rows": 96 + new_rows, "new_rows": new_rows}
        if any(dumped.get(k) != value for k, value in required.items()):
            raise ValueError(f"{label} dump is not the required complete archived-W1 BF16 producer")
        if dumped["bindings"].get(str(ADAPTER.resolve())) != FROZEN[str(ADAPTER.resolve())]:
            raise ValueError(f"{label} dump does not bind the frozen archived-W1 adapter")
        if comparison["bindings"].get(str(COMPARATOR.resolve())) != FROZEN[str(COMPARATOR.resolve())]:
            raise ValueError(f"{label} comparison does not bind the frozen f9 comparator")
        expected = evaluator.bindings((dump_file, prepared_file, reference_file))
        if any(comparison["bindings"].get(p) != digest for p, digest in expected.items()):
            raise ValueError(f"{label} comparison is not bound to its exact dump/preparation/reference")
        if (prepared.get("limits") != LIMITS or prepared.get("old_rows") != 96
                or prepared.get("new_rows") != new_rows or not reference.equals(original_reference)):
            raise ValueError(f"{label} does not retain the original calibration population and values")
        if dumped["bindings"].get(str(prepared_file.resolve())) != evaluator.file_hash(prepared_file):
            raise ValueError(f"{label} dump uses a different calibration preparation")
        if str(evaluator.SHORT.resolve()) not in dumped["bindings"]:
            raise ValueError(f"{label} dump does not bind the immutable original shortlist")
        records.extend(((path, comparison), (dump_file, dumped), (prepared_file, prepared)))
    if (comparison_path.parent.parent / "dump.json").resolve() != dump_path.resolve():
        raise ValueError("full comparison and forward overlay manifest belong to different producers")
    full = records[-2][1]
    if full["outputs"].get(str(overlay.resolve())) != evaluator.file_hash(overlay):
        raise ValueError("forward overlay is not an output of the qualified full producer")
    if full["bindings"].get(str(probe_path.resolve())) != evaluator.file_hash(probe_path):
        raise ValueError("full producer does not bind its passing probe")
    bound = merge_bindings(FROZEN, evaluator.bindings(p for p, _ in records),
                           *(r[group] for _, r in records for group in ("bindings", "outputs")))
    return {"complete": True, "probe_passed": True, "full_passed": True,
            "limits": LIMITS, "producer": "archived_W1_forward_score", "new_rows": expected_rows,
            "probe_comparison": str(probe_path.resolve()), "full_comparison": str(comparison_path.resolve()),
            "bindings": bound}


def overlay_forward(new: pl.DataFrame, scores: pl.DataFrame, short: pl.DataFrame) -> pl.DataFrame:
    """Keep membership, representations, metadata and all other evidence verbatim."""
    evaluator.require_unique(new, KEYS, "original new evidence")
    evaluator.require_unique(scores, KEYS, "new-row forward overlay")
    if set(scores.columns) != {*KEYS, *FORWARD}:
        raise ValueError("forward overlay may contain only keys and the two forward score columns")
    if any(scores.schema[c] != new.schema[c] for c in KEYS):
        raise ValueError("forward overlay key dtypes must match retained new evidence")
    if (new.select(KEYS).join(scores.select(KEYS), on=KEYS, how="anti").height
            or scores.select(KEYS).join(new.select(KEYS), on=KEYS, how="anti").height):
        raise ValueError("forward overlay must exactly cover all retained new candidate keys")
    if short.select(KEYS).join(scores.select(KEYS), on=KEYS, how="inner").height:
        raise ValueError("forward overlay must never contain an original shortlist key")
    if any(scores.schema[c] != short.schema[c] for c in FORWARD):
        raise ValueError("forward overlay dtypes must match original shortlist forward columns")
    if any(scores[c].null_count() or not scores[c].is_finite().all() for c in FORWARD):
        raise ValueError("all retained new forward scores must be finite and non-null")
    updated = new.drop(FORWARD).join(scores, on=KEYS, validate="1:1", maintain_order="left").select(new.columns)
    if not updated.drop(FORWARD).equals(new.drop(FORWARD)):
        raise AssertionError("forward overlay changed candidate order, metadata or other evidence")
    return updated


def validate_inverse(path: Path) -> dict:
    """Only current-producer qualification can qualify unchanged primary inverse evidence."""
    if not path.exists():
        raise ValueError("inverse compatibility qualification is required before final fits or generator attribution")
    evaluator.verify_bindings({str(INVERSE_SOURCE): INVERSE_HASH})
    comparison = checked_report(path)
    score_path, preparation_path = path.parent / "score.json", path.parent.parent / "prepare.json"
    scored, prepared = checked_report(score_path), checked_report(preparation_path)
    if (comparison.get("producer") != "current" or comparison.get("status") != "pass"
            or comparison.get("passed") is not True or comparison.get("limits") != inverse.LIMITS
            or comparison.get("columns") != inverse.COLS or set(comparison.get("metrics", {})) != set(inverse.COLS)):
        raise ValueError("all six current inverse/XE/joint columns must pass the frozen compatibility gates")
    if any(comparison["metrics"][c].get("rows") != 96 or not inverse.passes(comparison["metrics"][c])
           for c in inverse.COLS):
        raise ValueError("inverse qualification fails at least one complete 96-row column gate")
    expected_paths = {"primary_inverse_receipt": inverse.PRIMARY, "reference": inverse.REFERENCE}
    if any(comparison.get(k) != str(p.resolve()) for k, p in expected_paths.items()):
        raise ValueError("inverse qualification uses a different primary producer or reference population")
    required = evaluator.bindings((inverse.PRIMARY, inverse.REFERENCE, score_path, preparation_path))
    required[str(INVERSE_SOURCE)] = INVERSE_HASH
    if any(comparison["bindings"].get(p) != digest for p, digest in required.items()):
        raise ValueError("inverse comparison does not bind its exact primary/reference/scores/frozen source")
    runtime = scored.get("runtime", {})
    if (scored.get("producer") != "current" or scored.get("columns") != inverse.COLS
            or scored.get("limits") != inverse.LIMITS or scored.get("precision") != "cuda_bfloat16"
            or scored.get("compiled") is not True or runtime.get("compiled") is not True
            or runtime.get("precision") != "cuda_bfloat16" or runtime.get("compiled_graphs", 0) <= 0
            or runtime.get("unseen_lib") != "unknown" or runtime.get("own_library") is not False):
        raise ValueError("inverse qualification runtime is not the current compiled BF16/unknown-library producer")
    raw_files = tuple(path.parent / name for name in ("scores.parquet", "runtime.json", "command.json"))
    expected_raw = evaluator.bindings(raw_files)
    if any(scored["outputs"].get(p) != digest or comparison["bindings"].get(p) != digest
           for p, digest in expected_raw.items()):
        raise ValueError("inverse qualification does not bind its exact raw scores/runtime/command outputs")
    if json.loads(raw_files[1].read_text()) != runtime:
        raise ValueError("inverse qualification runtime receipt differs from score metadata")
    if (prepared.get("limits") != inverse.LIMITS or prepared.get("columns") != inverse.COLS
            or prepared.get("rows") != 96 or prepared.get("queries") != 24):
        raise ValueError("inverse qualification preparation differs from the frozen six-column protocol")
    reference_path = preparation_path.with_name("reference.parquet")
    expected_reference = evaluator.bindings((reference_path,))
    if any(prepared["outputs"].get(p) != digest or comparison["bindings"].get(p) != digest
           for p, digest in expected_reference.items()):
        raise ValueError("inverse qualification does not bind its prepared reference")
    columns = [*KEYS, "smiles", "formula"]
    reference, original = [pl.read_parquet(p).select(columns).sort(KEYS) for p in (reference_path, inverse.REFERENCE)]
    if not reference.equals(original):
        raise ValueError("inverse qualification changes the original 96 candidate keys or spellings")
    records = ((path, comparison), (score_path, scored), (preparation_path, prepared))
    bound = merge_bindings(evaluator.bindings(p for p, _ in records),
                           *(r[group] for _, r in records for group in ("bindings", "outputs")))
    return {"complete": True, "status": "pass", "producer": "current", "rows": 96,
            "columns": inverse.COLS, "limits": inverse.LIMITS, "comparison": str(path.resolve()),
            "scope": "96 fixed old candidates; source compatibility qualification, not exhaustive new-score equivalence",
            "bindings": bound}


def base_args(args) -> Namespace:
    return Namespace(out=args.out, shortlist=evaluator.SHORT, new_evidence=args.out / "new_rows_evidence.parquet",
                     metric_ids=evaluator.OUT / "new_metric_ids.parquet",
                     old_metric_ids=evaluator.OUT / "old_metric_ids.parquet", admitted=evaluator.ADMITTED,
                     provenance=evaluator.ADMITTED.with_name("provenance.parquet"),
                     queries=evaluator.ROOT / "data/splits/queries.parquet",
                     control_readout=args.control_readout, treatment_readout=args.treatment_readout,
                     readout_manifest=args.readout_manifest, arm=args.arm, protocol=args.protocol)


def verified_overlay(args) -> dict:
    report = checked_report(args.out / "forward_overlay.json")
    if (report.get("probe_passed"), report.get("full_passed"), report.get("limits")) != (True, True, LIMITS):
        raise ValueError("a qualified full forward overlay is required")
    requested = {"overlay": args.new_forward_overlay, "dump": args.forward_overlay_manifest,
                 "probe_comparison": args.probe_comparison, "full_comparison": args.full_comparison,
                 "source_evidence": args.source_evidence}
    if report["inputs"] != {k: str(v.resolve()) for k, v in requested.items()}:
        raise ValueError("forward overlay inputs differ from the prepared experiment")
    return report


def prepare(args) -> None:
    if args.out.resolve() in {evaluator.OUT.resolve(), args.source_evidence.parent.resolve(), FULL.resolve(), PROBE.resolve()}:
        raise ValueError("legacy preparation requires an isolated output directory")
    if args.source_evidence.resolve() != (evaluator.OUT / "new_rows_evidence.parquet").resolve():
        raise ValueError("forward-only recovery must preserve the unchanged primary inverse evidence source")
    new = pl.read_parquet(args.source_evidence)
    qualified = validate_forward_producer(args.new_forward_overlay, args.forward_overlay_manifest,
                                         args.probe_comparison, args.full_comparison, new.height)
    updated = overlay_forward(new, pl.read_parquet(args.new_forward_overlay),
                              pl.read_parquet(evaluator.SHORT, columns=[*KEYS, *FORWARD]))
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / "new_rows_evidence.parquet"
    if destination.exists():
        if not pl.read_parquet(destination).equals(updated):
            raise ValueError("existing legacy evidence belongs to a different overlay; use a new isolated output")
    else:
        atomic_parquet(destination, updated)
    report = qualified | {"inputs": {"overlay": str(args.new_forward_overlay.resolve()),
                          "dump": str(args.forward_overlay_manifest.resolve()),
                          "probe_comparison": str(args.probe_comparison.resolve()),
                          "full_comparison": str(args.full_comparison.resolve()),
                          "source_evidence": str(args.source_evidence.resolve())},
                          "updated_columns": FORWARD, "other_new_evidence_preserved": True,
                          "old_shortlist_unchanged": True,
                          "requires_current_inverse_qualification_before_fit": True,
                          "outputs": evaluator.bindings((destination,))}
    report["bindings"] = merge_bindings(report["bindings"], evaluator.bindings((args.source_evidence, Path(__file__))))
    overlay_file = args.out / "forward_overlay.json"
    if overlay_file.exists():
        prior = checked_report(overlay_file)
        if prior != report:
            raise ValueError("existing overlay receipt belongs to different qualified inputs")
    else:
        atomic_json(overlay_file, report)
    inverse_report = (validate_inverse(args.inverse_comparison) if args.inverse_comparison.exists() else
                      {"status": "pending", "required_before_fit_or_generator_attribution": True,
                       "comparison": str(args.inverse_comparison.resolve())})
    inherited = base_args(args)
    evaluator.prepare(inherited)
    restored = args.control_readout is not None
    preparation_path = args.out / evaluator.artifacts(restored)["preparation"]
    preparation = json.loads(preparation_path.read_text())
    preparation["forward_overlay"] = {k: v for k, v in report.items() if k not in ("bindings", "outputs")}
    preparation["inverse_qualification"] = {k: v for k, v in inverse_report.items() if k != "bindings"}
    preparation["bindings"] = merge_bindings(preparation["bindings"], report["bindings"], report["outputs"],
                                               evaluator.bindings((overlay_file,)), inverse_report.get("bindings", {}))
    atomic_json(preparation_path, preparation)


def qualified_run(args) -> None:
    verified_overlay(args)
    qualification = validate_inverse(args.inverse_comparison)
    preparation_path = args.out / evaluator.artifacts(args.control_readout is not None)["preparation"]
    preparation = json.loads(preparation_path.read_text())
    if preparation.get("inverse_qualification") != {k: v for k, v in qualification.items() if k != "bindings"}:
        raise ValueError("rerun preparation with the passing inverse qualification before final execution")
    evaluator.verify_bindings(preparation["bindings"])
    evaluator.verify_bindings(preparation["outputs"])
    {"fit": evaluator.fit, "readout": evaluator.readout}[args.mode](base_args(args))
    name = (f"{evaluator.fit_tag(args.arm, args.protocol, args.control_readout is not None)}_paired.json"
            if args.mode == "fit" else evaluator.artifacts(args.control_readout is not None)["report"])
    path = args.out / name
    result = json.loads(path.read_text())
    result["inverse_qualification"] = {k: v for k, v in qualification.items() if k != "bindings"}
    result["forward_overlay"] = preparation["forward_overlay"]
    atomic_json(path, result)


def guarded_fit_command(args, arm: str, protocol: str) -> list[str]:
    """Commands must retain the qualification wrapper rather than bypassing its gates."""
    command = [sys.executable, "-m", "casmi.studies.chimera_legacy_evaluate", "fit",
               "--arm", arm, "--protocol", protocol]
    for field in ("out", "source_evidence", "new_forward_overlay", "forward_overlay_manifest",
                  "probe_comparison", "full_comparison", "inverse_comparison", "control_readout",
                  "treatment_readout", "readout_manifest"):
        value = getattr(args, field)
        if value is not None:
            command += ["--" + field.replace("_", "-"), str(value)]
    return command


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "fit", "readout", "commands"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--source-evidence", type=Path, default=evaluator.OUT / "new_rows_evidence.parquet")
    ap.add_argument("--new-forward-overlay", type=Path, default=FULL / "new_forward.parquet")
    ap.add_argument("--forward-overlay-manifest", type=Path, default=FULL / "dump.json")
    ap.add_argument("--probe-comparison", type=Path, default=PROBE / "calibration/comparison.json")
    ap.add_argument("--full-comparison", type=Path, default=FULL / "calibration/comparison.json")
    ap.add_argument("--inverse-comparison", type=Path, default=inverse.OUT / "current/comparison.json")
    ap.add_argument("--control-readout", type=Path)
    ap.add_argument("--treatment-readout", type=Path)
    ap.add_argument("--readout-manifest", type=Path)
    ap.add_argument("--arm", choices=["control", "treatment"], default="control")
    ap.add_argument("--protocol", choices=["full", "route_free"], default="full")
    args = ap.parse_args()
    if (args.control_readout is None) != (args.treatment_readout is None):
        ap.error("--control-readout and --treatment-readout must be supplied together")
    if args.readout_manifest is not None and args.control_readout is None:
        ap.error("--readout-manifest requires paired readout tables")
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "commands":
        print(json.dumps({f"{arm}_{protocol}": guarded_fit_command(args, arm, protocol)
            for arm in ("control", "treatment") for protocol in ("full", "route_free")}, indent=2))
    else:
        qualified_run(args)


if __name__ == "__main__":
    main()
