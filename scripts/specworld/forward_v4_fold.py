"""Fit the stock monoisotopic Forward-v4.0 on a signed V4 physical complement."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.forward.model import ForwardModel
from casmi.forward.refit import signed
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import FitThroughput
from casmi.training import ema_decay
from scripts.forward_v3.train import CE_MISSING, SEED
from scripts.fwd_cascade.train import OptCfg, checked_endpoint, fit_config, run
from scripts.specworld.physics_v5_fold import open_prepared

FORMAT = "casmi-specworld-forward-v4-cascade-complement-v1"
DOSE = 12
MATCHING = "monoisotopic"
# Archived Forward-v4.0 config.json binds the acquisition inputs before folding.
ARCHIVED_INPUTS = {
    "full_audit": "d8a259944a2681eb9e31eeb9c765c6a9b9378c0b899af7db8b6521b45db3f7ec",
    "full_admission": "472995af8c56c724eef8c381fb6fc4a2bde96c4cff80b1ec09b20ca0146ed93d",
    "full_epoch": "64e74bcd78e701b9af1f3b51733d81364e9fc2d1dd7bab71da518907a2f6f463",
    "fit_peak_features": "e5399065531d68bd5a9167571d18fbafa465d010739c7c6fa25c769ab1e4d17e",
}


def _open_fold(data: Path, proof: Path):
    if proof.name != "manifest.json":
        raise ValueError("expected the signed physical complement manifest")
    plan, epoch, sidecar = open_prepared(check_unsealed(data), proof.parent)
    if ({name: plan.binding[name]["sha256"] for name in ARCHIVED_INPUTS} != ARCHIVED_INPUTS
            or {name: value for name, value in epoch.source.items() if name != "selection"} != plan.parent.source):
        raise ValueError("physical complement changed the archived Forward-v4.0 inputs")
    return plan, epoch, sidecar


def _inputs(proof, plan, epoch) -> dict:
    return {
        "prepared": receipt.file_digest(proof),
        "selection": plan.binding,
        "epoch": epoch.receipt,
        "steps_per_epoch": len(epoch),
    }


def _ancestry(plan, result: dict) -> pl.DataFrame:
    return plan.ancestry.with_columns(checkpoint=pl.lit(result["checkpoint"]["sha256"]))


def _manifest(out, proof, plan, epoch, result: dict) -> dict:
    return {
        "format": FORMAT,
        "initializer": None,
        "held_loss_plateau": False,
        "matching_law": MATCHING,
        "epochs": DOSE,
        "inputs": _inputs(proof, plan, epoch),
        "checkpoint": result["checkpoint"],
        "fit_result": receipt.file_digest(out / "result.json"),
        "schedule": result["schedule"],
        "ancestry": receipt.file_digest(out / "ancestry.parquet"),
    }


def fit(data: Path, prepared: Path, out: Path, workers: int, *, profile: bool = False) -> dict:
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("Forward-v4.0 CUDA work requires mlq and gpuscope")
    data, prepared, out = (check_unsealed(path) for path in (data, prepared, out))
    if out.exists():
        raise FileExistsError(out)
    proof = check_unsealed(prepared / "manifest.json")
    plan, epoch, sidecar = _open_fold(data, proof)
    epoch_path = check_unsealed(prepared / "epoch")

    def admitted(audit, tape, features, admission):
        if (audit, tape, features, admission) != (proof, epoch_path, plan.features, proof):
            raise ValueError("Forward-v4.0 requested inputs outside the signed complement")
        return epoch, len(epoch), len(plan.scans), sidecar

    print(json.dumps({"format": FORMAT, "epochs": DOSE, "matching_law": MATCHING, "profile": profile,
                      "inputs": _inputs(proof, plan, epoch)}), flush=True)
    with FitThroughput() as timing:
        result = run(
            proof, epoch_path, plan.features, proof, out, workers, epochs=DOSE, data_root=data, profile=profile,
            model_factory=ForwardModel, matching_law=MATCHING, artifact_format=FORMAT,
            throughput=timing, admission_reader=admitted,
        )
    if not profile:
        _ancestry(plan, result).write_parquet(out / "ancestry.parquet")
        receipt.write(out / "ancestry.json", _manifest(out, proof, plan, epoch, result))
    return result


def checked_fold_endpoint(run_dir: Path, proof: Path, data: Path = Path("data")) -> tuple[dict, dict]:
    """Load a complete native endpoint and verify its exact fit ancestry."""
    run_dir, proof = (check_unsealed(path) for path in (run_dir, proof))
    plan, epoch, sidecar = _open_fold(data, proof)

    def inventory(path):
        if path != proof:
            raise ValueError("Forward-v4.0 requested an unrelated complement proof")
        return {
            "fit_binding": {"inventory_scans": len(plan.scans)},
            "epoch": {"steps": len(epoch), "manifest": epoch.receipt},
        }

    for name in ("result.json", "ema_fixed.pt", "schedule.npy"):
        check_unsealed(run_dir / name)
    saved, result = checked_endpoint(run_dir, proof, artifact_format=FORMAT, audit_reader=inventory)
    manifest = json.loads(check_unsealed(run_dir / "ancestry.json").read_text())
    path = signed(check_unsealed(run_dir / "ancestry.parquet"), manifest["ancestry"])
    optimizer = OptCfg()
    expected = {
        "epochs": DOSE,
        "adducts": list(epoch.adducts),
        "adduct_ion_modes": None,
        "matching_law": MATCHING,
        "model": asdict(fit_config(epoch.adducts)),
        "optimizer": asdict(optimizer),
        "scan_weighting": {"heavy_weight": 1.0, "minor_weight": 1.0, "weight_cap": 2.5},
        "steps_per_epoch": len(epoch),
        "warmup_steps": len(epoch),
        "ema_decay": ema_decay(optimizer, len(epoch)),
        "seed": SEED,
        "ce_missing": CE_MISSING,
        "peak_features": "native14",
        "fit_peak_features": sidecar.digest,
        "endpoint_admission": receipt.file_digest(proof),
    }
    if ({key: saved["config"].get(key) for key in expected} != expected
            or manifest != _manifest(run_dir, proof, plan, epoch, result)
            or not pl.read_parquet(path).equals(_ancestry(plan, result))):
        raise ValueError("Forward-v4.0 complement endpoint changed the stock recipe or signed ancestry")
    return saved, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("preflight")
    train = commands.add_parser("fit")
    verify = commands.add_parser("verify")
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--workers", type=int, choices=(1, 2), default=2)
    train.add_argument("--profile", action="store_true", help="measure 64 signed updates without sealing a teacher")
    verify.add_argument("--run", type=Path, required=True)
    for command in (preflight, train, verify):
        command.add_argument("--data", type=Path, default=Path("data"))
        command.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    proof = check_unsealed(args.prepared / "manifest.json")
    if args.command == "preflight":
        plan, epoch, _ = _open_fold(args.data, proof)
        result = _inputs(proof, plan, epoch)
    elif args.command == "fit":
        result = fit(args.data, args.prepared, args.out, args.workers, profile=args.profile)
    else:
        _, result = checked_fold_endpoint(args.run, proof, args.data)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
