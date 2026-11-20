"""Build and qualify fixed-capacity f0 lookup archives on a prepared physical ledger."""

import argparse
import os
import time
from pathlib import Path

import challenge_f0_score as native
import numpy as np
import torch

from casmi.one import fread_fixed
from casmi.one.ftrain import cap_compile_pool


def prepare_replay(out, source):
    out.mkdir(parents=True, exist_ok=True)
    for name in ("instances.npz", "assignment.npz", "chunks.npz", "prepare.json", "spectra", "acquisition.pt"):
        target, path = out / name, source / name
        if not target.is_symlink():
            target.symlink_to(path.resolve(strict=True))
        elif not target.samefile(path):
            raise ValueError(f"replay input already points to another ledger: {target}")


def build(source, staging):
    if native.file_sha(native.RUN / "last.pt") != native.CHECKPOINT:
        raise ValueError("unexpected frozen checkpoint")
    if not (source / "acquisition.pt").is_file():
        raise FileNotFoundError(source / "acquisition.pt")
    native.OUT = source
    cap_compile_pool()
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    model, saved = native.fread.load(native.RUN, device)
    if saved["step"] != native.STEP:
        raise ValueError("unexpected frozen checkpoint step")
    del saved
    (specs,) = native.instance_arrays(source / "instances.npz", "spec")
    ids = np.unique(specs)
    cond, noise, computed = native.cache_acquisition(model, ids)
    if computed:
        raise ValueError("expected the ledger's previously computed acquisition tensors")
    slot = torch.as_tensor(np.r_[np.searchsorted(ids, specs), 0], device=device)
    dim = model.f.config.d_cond
    slot = fread_fixed.bind(model, slot, cond, noise)
    staging.mkdir(parents=True, exist_ok=True)
    stats = {}
    for shape in native.fdata.SHAPES:
        path = fread_fixed.archive_path(staging, shape, dim, device)
        start = time.monotonic()
        temp = path.with_suffix(".partial")
        fread_fixed.build(temp, model, slot, shape)
        temp.replace(path)
        stats[str(shape.atoms)] = {"file": path.name, "bytes": path.stat().st_size, "wall_s": time.monotonic() - start}
    return stats


def verify(source, out, staging):
    prepare_replay(out, source)
    native.OUT = out
    result = native.gpu(0, 2, profile=True, package_root=staging, fixed_lookup=True)
    with np.load(source / "ll_0.npz") as before, np.load(out / "ll_0.npz") as after:
        mine = after["mine"]
        np.testing.assert_array_equal(mine, before["mine"])
        np.testing.assert_array_equal(np.isfinite(after["ll"]), np.isfinite(before["ll"]))
        delta = np.abs(after["ll"][mine] - before["ll"][mine])
    rows, specs = native.instance_arrays(out / "instances.npz", "row", "spec")
    return result | {
        "paired_max": float(delta.max()),
        "paired_median": float(np.median(delta)),
        "paired_p99": float(np.quantile(delta, .99)),
        "paired_bit_equal": int(np.count_nonzero(delta == 0)),
        "graphs": len(np.unique(rows)),
        "scans": len(np.unique(specs)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("gpu",))
    parser.add_argument("operation", choices=("build", "verify"))
    parser.add_argument("--source", type=Path, required=True, help="prepared frontier with frozen lookup scores")
    parser.add_argument("--staging", type=Path, required=True, help="candidate package directory")
    parser.add_argument("--out", type=Path, required=True, help="scratch output and receipts")
    parser.add_argument("--publish", action="store_true", help="publish only after all buckets pass")
    args = parser.parse_args()
    if native.CHECKOUT:
        parser.error("select the published snapshot for this archive family")
    args.out.mkdir(parents=True, exist_ok=True)
    with native.usage.Scope(whole=True) as scope, torch.no_grad():
        if args.operation == "build":
            result = build(args.source, args.staging)
        else:
            result = verify(args.source, args.out, args.staging)
    dest = args.out / f"{args.operation}.json"
    native.write_json(dest, result | {"scope": scope.report()})
    if args.operation == "verify":
        if (
            result["packaged_atom_buckets"] != [shape.atoms for shape in native.fdata.SHAPES]
            or result["unread"] or result["controls"] < 6
            or result["paired_max"] > .006 or result["paired_median"] > .001
            or result["control_abs_max"] > .006 or result["control_abs_median"] > .001
        ):
            raise ValueError("fixed lookup archives failed the whole-ledger parity gate")
        if args.publish:
            cache = native.MAIN / "data/cache/torchinductor_f0_step4737/aoti"
            cache.mkdir(parents=True, exist_ok=True)
            for name in result["packaged_files"].values():
                source, dest = args.staging / name, cache / name
                try:
                    os.link(source, dest)
                except FileExistsError:
                    if not source.samefile(dest) and native.file_sha(source) != native.file_sha(dest):
                        raise


if __name__ == "__main__":
    main()
