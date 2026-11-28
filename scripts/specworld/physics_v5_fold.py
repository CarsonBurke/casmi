"""Repack and fit a fresh Physics-v5 model on one signed V4 fold complement.

The three-pass historical dose reproduces the initialization, loss and update
recipe for an external-panel comparator. This endpoint has no held-loss
plateau qualification. A three-fold training complement cannot issue the
nested ranker fit features for queries in its own training roster.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt
from casmi.forward.refit import signed
from casmi.specworld.data import check_unsealed
from scripts.forward_v3.peak_features import PeakFeatureSidecar
from scripts.forward_v3.train import check_admission
from scripts.fwd_cascade.train import OptCfg, checked_endpoint, fit_config, run
from scripts.path_ion_full.pack import Epoch, open_epoch, select_instances, stage
from scripts.specworld.physics_data import REBIND
from scripts.specworld.train_physics_v5 import EPOCH_ROOT, FEATURE_ROOT
from scripts.specworld.union_family_routes import COPY_RECEIPT_SHA256, FOLDS, SCAFFOLD_SHA256
from scripts.specworld.union_family_routes import FORMAT as ROUTE_FORMAT
from scripts.specworld.union_family_routes import OUT as ROUTES

FORMAT = "casmi-specworld-physics-v5-complement-v1"
DOSE = 3
EDGES = Path("runs/e2s/ktrain/kin_counts/kgroups.npz")


@dataclass(frozen=True)
class Plan:
    parent: Epoch
    scans: np.ndarray
    ancestry: pl.DataFrame
    binding: dict
    full_audit: Path
    features: Path


def complement_roles(routes: pl.DataFrame, roles: pl.DataFrame, held: int) -> tuple[np.ndarray, pl.DataFrame, int]:
    """Select whole signed owner families and copy groups before any graph collation."""
    owners = roles.select("qid", "group", "family", "fold")
    route_keys = routes.select(pl.col("mol_id").alias("qid"), "fold").unique()
    if (owners.is_empty() or owners["qid"].n_unique() != len(owners) or any(owners.null_count().row(0))
            or not owners.select("qid", "fold").sort("qid").equals(route_keys.sort("qid"))):
        raise ValueError("signed scan roles differ from signed owners")
    for name in ("group", "family"):
        if owners.select(pl.col("fold").n_unique().over(name).max()).item() != 1:
            raise ValueError(f"the signed {name} crosses physical folds")
    fit = owners.filter(pl.col("fold") != held)
    selected = routes.filter(pl.col("fold") != held)["scan"].sort().to_numpy().astype(np.int64, copy=False)
    if fit.is_empty() or len(fit) == len(owners) or not len(selected) or np.any(selected[1:] <= selected[:-1]):
        raise ValueError("missing held fold, empty complement, or repeated physical scans")
    return selected, fit.select("group", "family").unique().sort("group", "family"), len(fit)


def open_plan(data: Path, fold: int) -> tuple[Plan, PeakFeatureSidecar]:
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(check_unsealed(data / REBIND.relative_to("data"))))
    source = data / EPOCH_ROOT.relative_to("data")
    feature_root = data / FEATURE_ROOT.relative_to("data")
    audit, admission, features = source / "audit.json", feature_root / "admission/receipt.json", feature_root / "fit-peak-features"
    parent, _, total_scans, sidecar = check_admission(
        check_unsealed(audit), check_unsealed(source / "epoch"), check_unsealed(features), check_unsealed(admission),
    )
    route_root = check_unsealed(data / ROUTES)
    stamp = check_unsealed(route_root / "manifest.json")
    route = json.loads(stamp.read_text())
    if (fold not in range(FOLDS) or route["format"] != ROUTE_FORMAT or any(route["overlap"].values())
            or any(route["inherited_v4_overlap"].values()) or route["counts"]["scans"] != total_scans
            or route["inputs"]["copy_manifest"]["sha256"] != COPY_RECEIPT_SHA256
            or route["inputs"]["scaffolds"]["sha256"] != SCAFFOLD_SHA256):
        raise ValueError("the teacher requires signed, zero-overlap V4 family routes")
    route_path, keys_path = (
        signed(check_unsealed(route_root / name), route["outputs"][name]) for name in ("routes.parquet", "keys.parquet")
    )
    routes = pl.read_parquet(route_path, columns=["scan", "mol_id", "fold"])
    roles = pl.read_parquet(keys_path, columns=["qid", "group", "family", "fold"])
    if not np.array_equal(np.sort(parent.roster[:, 1]), routes["scan"].sort().to_numpy()):
        raise ValueError("V4 family routes use different physical acquisitions from PathIon")
    scans, ancestry, fit_owners = complement_roles(routes, roles, fold)
    held = route["folds"][fold]
    if (held["fold"] != fold or held["scans"] + len(scans) != total_scans
            or held["owners"] + fit_owners != route["counts"]["owners"] or len(roles) != route["counts"]["owners"]):
        raise ValueError("fold complements disagree with the signed owner/scan counts")
    binding = {
        "held_fold": fold, "fit_scans": len(scans), "fit_owners": fit_owners,
        "held_scans": held["scans"], "held_owners": held["owners"],
        "family_routes": receipt.file_digest(stamp), "full_audit": receipt.file_digest(audit),
        "full_admission": receipt.file_digest(admission), "full_epoch": parent.receipt,
        "fit_peak_features": sidecar.digest,
    }
    return Plan(parent, scans, ancestry, binding, audit, features), sidecar


def check_epoch(plan: Plan, physical: Epoch) -> None:
    if (physical.source["selection"] != plan.binding or physical.adducts != plan.parent.adducts
            or physical.hits != plan.parent.hits):
        raise ValueError("prepared fold epoch changed the signed selection or physical chemistry")
    drawings, scans = select_instances(plan.parent.roster[:, 0], plan.parent.roster[:, 1], plan.scans)
    if not (np.array_equal(physical.roster[:, 0], drawings) and np.array_equal(physical.roster[:, 1], scans)):
        raise ValueError("prepared fold epoch changed an inherited physical drawing or scan order")


def prepare(data: Path, edges: Path, fold: int, out: Path) -> dict:
    data, edges, out = (check_unsealed(path) for path in (data, edges, out))
    if out.exists():
        raise FileExistsError(out)
    plan, _ = open_plan(data, fold)
    parent_audit = json.loads(plan.full_audit.read_text())
    old_plan = json.loads(Path(parent_audit["epoch"]["path"]).joinpath("manifest.json").read_text())["planning"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        staging = Path(tmp) / "fold"
        staging.mkdir()
        epoch_path = staging / "epoch"
        stage(data, check_unsealed(Path(parent_audit["corpus"])), edges, epoch_path, old_plan,
              selection=(plan.scans, plan.binding))
        physical = open_epoch(epoch_path, expected_corpus=plan.parent.source["corpus"], expected_scans=len(plan.scans))
        check_epoch(plan, physical)
        stamp = {
            "format": FORMAT, "initializer": None, "selection": plan.binding,
            "epoch": physical.receipt, "steps": len(physical), "source": receipt.source_digests(),
            "selection_policy": "three-pass fixed architecture-matched comparator",
            "held_loss_plateau": False,
        }
        receipt.write(staging / "manifest.json", stamp)
        staging.rename(out)
    return stamp


def open_prepared(data: Path, prepared: Path):
    path = check_unsealed(prepared / "manifest.json")
    stamp = json.loads(path.read_text())
    if stamp["format"] != FORMAT or stamp["initializer"] is not None or stamp["held_loss_plateau"] is not False:
        raise ValueError("expected a fresh-init, fixed-dose Physics-v5 complement receipt")
    plan, sidecar = open_plan(data, stamp["selection"]["held_fold"])
    physical = open_epoch(check_unsealed(prepared / "epoch"), expected_corpus=plan.parent.source["corpus"],
                          expected_scans=len(plan.scans))
    if stamp["selection"] != plan.binding or stamp["epoch"] != physical.receipt or stamp["steps"] != len(physical):
        raise ValueError("prepared Physics-v5 complement disagrees with the signed route or tape")
    check_epoch(plan, physical)
    return plan, physical, sidecar


def fit(data: Path, prepared: Path, out: Path, workers: int) -> dict:
    from casmi.specworld.packed_physics import PackedHybridFragPhysics
    from casmi.specworld.training import FitThroughput

    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("SpecWorld CUDA work requires mlq and gpuscope")
    data, prepared, out = (check_unsealed(path) for path in (data, prepared, out))
    plan, physical, sidecar = open_prepared(data, prepared)
    proof = check_unsealed(prepared / "manifest.json")

    def admitted(audit, epoch, features, admission):
        if (audit, epoch, features, admission) != (proof, prepared / "epoch", plan.features, proof):
            raise ValueError("Physics-v5 complement trainer requested a different signed input")
        return physical, len(physical), len(plan.scans), sidecar

    with FitThroughput() as timing:
        result = run(
            proof, prepared / "epoch", plan.features, proof, out, workers, epochs=DOSE,
            model_factory=PackedHybridFragPhysics, matching_law="isotope", artifact_format=FORMAT,
            throughput=timing, admission_reader=admitted,
        )
    ancestry = out / "ancestry.parquet"
    plan.ancestry.with_columns(checkpoint=pl.lit(result["checkpoint"]["sha256"])).write_parquet(ancestry)
    receipt.write(out / "ancestry.json", {
        "format": FORMAT, "initializer": None, "checkpoint": result["checkpoint"],
        "fit_result": receipt.file_digest(out / "result.json"), "selection": plan.binding,
        "ancestry": receipt.file_digest(ancestry), "held_loss_plateau": False,
    })
    return result


def checked_fold_endpoint(run_dir: Path, proof: Path, data: Path = Path("data")) -> tuple[dict, dict]:
    """Verify an external-panel complement endpoint through the native scorer's loader seam."""
    proof = check_unsealed(proof)
    if proof.name != "manifest.json":
        raise ValueError("expected the exact prepared Physics-v5 fold manifest")
    plan, physical, _ = open_prepared(data, proof.parent)

    def inventory(path):
        if path != proof:
            raise ValueError("Physics-v5 complement scorer requested a different signed fold")
        return {
            "fit_binding": {"inventory_scans": len(plan.scans)},
            "epoch": {"steps": len(physical), "manifest": physical.receipt},
        }

    saved, result = checked_endpoint(check_unsealed(run_dir), proof, artifact_format=FORMAT, audit_reader=inventory)
    ancestor = json.loads(check_unsealed(run_dir / "ancestry.json").read_text())
    rows = pl.read_parquet(signed(check_unsealed(run_dir / "ancestry.parquet"), ancestor["ancestry"]))
    config = saved["config"]
    if (ancestor["format"] != FORMAT or ancestor["initializer"] is not None
            or ancestor["held_loss_plateau"] is not False or ancestor["checkpoint"] != result["checkpoint"]
            or ancestor["fit_result"] != receipt.file_digest(run_dir / "result.json")
            or ancestor["selection"] != plan.binding
            or not rows.equals(plan.ancestry.with_columns(checkpoint=pl.lit(result["checkpoint"]["sha256"])))
            or config["epochs"] != DOSE or config["matching_law"] != "isotope"
            or config["model"] != asdict(fit_config(physical.adducts)) or config["optimizer"] != asdict(OptCfg())
            or config["endpoint_admission"] != receipt.file_digest(proof)
            or config["fit_peak_features"] != plan.binding["fit_peak_features"]):
        raise ValueError("Physics-v5 complement endpoint ancestry or fit dose changed")
    return saved, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--fold", type=int, choices=range(FOLDS), required=True)
    prep.add_argument("--edges", type=Path, default=EDGES)
    train = commands.add_parser("fit")
    train.add_argument("--prepared", type=Path, required=True)
    train.add_argument("--workers", type=int, choices=(1, 2), default=2)
    for command in (prep, train):
        command.add_argument("--data", type=Path, default=Path("data"))
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        report = prepare(args.data, args.edges, args.fold, args.out)
    else:
        report = fit(args.data, args.prepared, args.out, args.workers)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
