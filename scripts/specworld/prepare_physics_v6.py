"""Project audited native physical tapes into compact exact lattice geometry."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from casmi import receipt
from scripts.forward_v3.admission import open_admission
from scripts.forward_v3.peak_features import PeakFeatureSidecar, packed_eval_path
from scripts.forward_v3.train import check_admission, require_fit_features
from scripts.frag_physics.roster import Inputs
from scripts.fwd_gap.fit_eval import registered_inputs
from scripts.path_ion_fit.inputs import open_staged
from scripts.path_ion_full.train import open_fit
from scripts.specworld.lattice_batches import MatchCache, project_native, stage, write_stage
from scripts.specworld.physics_data import REBIND
from scripts.specworld.train_physics_v5 import EPOCH_ROOT, FEATURE_ROOT


def fit_sources(audit, epoch_path, features, admission):
    epoch, steps, scans, sidecar = check_admission(audit, epoch_path, features, admission)
    binding = {
        "guard": receipt.file_digest(audit), "admission": receipt.file_digest(admission),
        "epoch": epoch.receipt, "fit_peaks": sidecar.digest, "inventory_scans": scans,
    }
    return epoch, steps, scans, sidecar, binding



def projected_fit_sources(audit, epoch_path, features, admission):
    """Bind the stored projection to its signed peak manifest and physical inventory."""
    epoch, steps, scans = open_fit(audit, epoch_path)
    open_admission(admission, audit_path=audit, epoch=epoch)
    feature_manifest = features / "manifest.json"
    guard = receipt.file_digest(audit)
    require_fit_features(json.loads(feature_manifest.read_text()), guard, epoch.receipt, scans)
    binding = {
        "guard": guard, "admission": receipt.file_digest(admission), "epoch": epoch.receipt,
        "fit_peaks": receipt.file_digest(feature_manifest), "inventory_scans": scans,
    }
    return epoch, steps, scans, binding

def profile_indices(bucket):
    """Two stable interior tiles per registered shape, independent of model outcome."""
    indices = []
    for b in np.unique(bucket):
        members = np.flatnonzero(bucket == b)
        if len(members) < 2:
            raise ValueError("a fit shape has fewer than two representative tiles")
        indices.extend(members[np.array([len(members) // 3, 2 * len(members) // 3])])
    return np.asarray(sorted(indices), np.int64)


def prepare_fit(audit, epoch_path, features, admission, out, workers, *, profile=False):
    epoch, steps, _, sidecar, binding = fit_sources(audit, epoch_path, features, admission)
    order = profile_indices(epoch.steps.bucket) if profile else np.arange(steps)
    return stage(out, epoch, order, np.r_[0, np.cumsum(epoch.step_scan_count)], epoch.roster[:, 1],
                 sidecar, epoch.adducts, binding | {"role": "profile" if profile else "fit"}, workers)


def held_sources(data):
    inputs = Inputs()
    _, stages, peaks, refs = registered_inputs(data, inputs)
    return tuple((p, peaks[p.name], {
        "role": "held",
        "panel": p.name,
        "stage": refs[p.name]["binding"]["stage"],
        "peaks": refs[p.name]["binding"]["peaks"],
    }) for p in stages)


def held_profile_indices(panel):
    """Take a median and a wide archived-edge tile in each registered native shape."""
    work = np.add.reduceat(panel.edges, panel.inst_off[:-1])
    selected = []
    for b in np.unique(panel.bucket):
        group = np.flatnonzero(panel.bucket == b)
        ids = group[np.argsort(work[group], kind="stable")]
        selected.extend(ids[0:1] if len(ids) == 1 else ids[[(len(ids) - 1) // 2, -1]])
    return np.asarray(sorted(selected), np.int64)


def stage_held_profile(out, panel, sidecar, binding, workers):
    indices = held_profile_indices(panel)
    match = MatchCache(panel.adducts)

    def project(i, _):
        # Use the same repeated-formula/scan reuse as the complete held tape.
        shape = panel.shapes[int(panel.bucket[i])]
        raw = panel.steps.load(i, int(panel.steps.nbytes[i]))
        a, b = panel.inst_off[i:i + 2]
        return project_native(shape, shape.views(raw.numpy()), panel.i_spec[a:b], sidecar, match)

    return write_stage(out, indices, project, panel.adducts, binding | {"role": "held-profile"},
                       workers, buckets=3)


def prepare_held(data, out, workers, *, selected=None, profile=False):
    selected = set(selected or ())
    artifacts = {}
    out.mkdir(parents=True, exist_ok=True)
    for path, peaks, binding in held_sources(data):
        if selected and path.name not in selected:
            continue
        panel = open_staged(path)
        sidecar = PeakFeatureSidecar.open(peaks, packed_eval_path(path))
        if sidecar.digest != binding["peaks"]:
            raise ValueError("held peak features changed after admission")
        if profile:
            artifacts[path.name] = stage_held_profile(out / path.name, panel, sidecar, binding, workers)
        else:
            artifacts[path.name] = stage(out / path.name, panel, np.arange(len(panel)), panel.inst_off,
                                         panel.i_spec, sidecar, panel.adducts, binding, workers)
    if not artifacts or (selected and selected != set(artifacts)):
        raise ValueError("held request leaves the registered five-panel scope")
    return artifacts


def add_fit_paths(parser):
    parser.add_argument("--audit", type=Path, default=EPOCH_ROOT / "audit.json")
    parser.add_argument("--epoch", type=Path, default=EPOCH_ROOT / "epoch")
    parser.add_argument("--features", type=Path, default=FEATURE_ROOT / "fit-peak-features")
    parser.add_argument("--admission", type=Path, default=FEATURE_ROOT / "admission/receipt.json")


def main():
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(REBIND.resolve()))
    parser = argparse.ArgumentParser(description=__doc__)
    arms = parser.add_subparsers(dest="role", required=True)
    for role in ("profile", "fit", "held", "probe"):
        arm = arms.add_parser(role)
        arm.add_argument("--out", type=Path, required=True)
        arm.add_argument("--workers", type=int, default=4, choices=range(1, 9))
        if role in ("held", "probe"):
            arm.add_argument("--data", type=Path, default=Path("data"))
        if role == "held":
            arm.add_argument("--panel", action="append")
            arm.add_argument("--profile", action="store_true")
        else:
            add_fit_paths(arm)
    args = parser.parse_args()
    if args.role == "held":
        result = prepare_held(args.data, args.out, args.workers, selected=args.panel, profile=args.profile)
    elif args.role == "probe":
        from scripts.specworld.lattice_probe import prepare_probe

        epoch, _, _, _, binding = fit_sources(args.audit, args.epoch, args.features, args.admission)
        result = prepare_probe(args.data, epoch, args.audit, binding, args.out, args.workers)
    else:
        result = prepare_fit(args.audit, args.epoch, args.features, args.admission, args.out, args.workers,
                             profile=args.role == "profile")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
