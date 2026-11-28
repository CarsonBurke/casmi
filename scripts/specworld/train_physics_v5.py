"""Fit packed HybridFragPhysics on the signed V4 physical positive tape."""

from __future__ import annotations

import argparse
from pathlib import Path

from casmi.forward.model import ForwardConfig
from casmi.specworld.training import FitThroughput
from scripts.forward_v3.train import CE_MISSING, WINDOW
from scripts.fwd_cascade.train import checked_endpoint, run

FORMAT = "casmi-specworld-hybridfrag-packed-v5"
EPOCH_ROOT = Path("data/tmp/path_ion_full_20261126")
FEATURE_ROOT = Path("data/tmp/forward_v3_20261126")


def checked_v5_endpoint(run_dir: Path, audit: Path) -> tuple[dict, dict]:
    """Bind the v5 endpoint to the audited inventory, positive loss, and isotope scoring law."""
    saved, finish = checked_endpoint(run_dir, audit, artifact_format=FORMAT)
    config = saved["config"]
    model = ForwardConfig(**config["model"])
    weights = config["scan_weighting"]
    if (
        config["matching_law"] != "isotope"
        or config["epochs"] not in (3, 4)
        or config["ce_missing"] != CE_MISSING
        or weights["heavy_weight"] != 1.0
        or weights["minor_weight"] != 1.0
        or (model.d_model, model.n_layers, model.frag_layers) != (256, 6, 2)
        or not (model.qk_norm and model.relu2 and model.zero_init and model.frag_cascade)
        or (model.noise_dim, model.noise_layers) != (128, 2)
    ):
        raise ValueError("packed HybridFragPhysics endpoint does not match the registered v5 fit")
    return saved, finish


def main() -> None:
    from casmi.specworld.packed_physics import PackedHybridFragPhysics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=EPOCH_ROOT / "audit.json")
    parser.add_argument("--epoch", type=Path, default=EPOCH_ROOT / "epoch")
    parser.add_argument("--features", type=Path, default=FEATURE_ROOT / "fit-peak-features")
    parser.add_argument("--admission", type=Path, default=FEATURE_ROOT / "admission/receipt.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, choices=(3, 4), default=3)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-steps", type=int, default=3 * WINDOW)
    args = parser.parse_args()
    if args.profile and args.profile_steps < 2 * WINDOW:
        parser.error(f"--profile-steps must provide at least {WINDOW} captured steps after compile")
    with FitThroughput() as timing:
        run(
            args.audit, args.epoch, args.features, args.admission, args.out, args.workers,
            epochs=args.epochs, profile=args.profile, profile_steps=args.profile_steps,
            model_factory=PackedHybridFragPhysics, matching_law="isotope", artifact_format=FORMAT,
            throughput=timing,
        )


if __name__ == "__main__":
    main()
