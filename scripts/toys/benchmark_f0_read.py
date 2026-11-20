"""Profile the frozen f0 scorer on the 145,260 graph/view pairs from job 21750."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch

import challenge_f0_score as native
import numpy as np
import polars as pl

SOURCE = native.MAIN / "data/tmp/rerank_20261119/listed_placebo"
DEFAULT = native.MAIN / "data/tmp/f0fast_20261119"
KEY = ["sid", "spectrum_row"]


class NarrowAdviceStream(native.CachedStream):
    """Vary the page merge distance in worker processes for the I/O contrast."""

    def __iter__(self):
        from casmi import cache

        with patch.object(cache, "page_spans", partial(cache.page_spans, gap=self.gap)):
            yield from super().__iter__()


def prepare(out):
    """Recover the panel's fragment row binding and reuse the published spectrum and acquisition arrays."""
    from casmi.molstore import MolStore, mol_cache

    source = SOURCE / "scoring"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("spectra", "acquisition.pt", "prepare.json"):
        path = out / name
        if not path.is_symlink():
            path.symlink_to(source / "f" / name)
    reference = pl.read_parquet(source / "f_results.parquet")
    assert len(reference) == 145260 and reference.select(KEY).n_unique() == len(reference)
    ids = np.load(source / "f/corpus_scan_ids.npy")
    cache = mol_cache()
    wanted = reference.select("sid").unique()
    structures = (
        pl.scan_parquet(native.MAIN / "data/eval_lists/v1/structures.parquet")
        .join(wanted.lazy(), on="sid", how="semi")
        .select("sid", "smiles")
        .unique()
        .collect()
    )
    mapped = structures.join(cache.found(structures["smiles"]), on="smiles").select("sid", "row").unique()
    reference = reference.join(mapped, on="sid", validate="m:1").sort("row", "spectrum_row")
    assert len(reference) == 145260
    rows = reference["row"].to_numpy()
    scans = reference["spectrum_row"].to_numpy()
    specs = np.searchsorted(ids, scans)
    np.testing.assert_array_equal(ids[specs], scans)
    np.savez(out / "instances.npz", row=rows, spec=specs)
    jobs = native.fread.chunks(rows, MolStore(cache).atom_off)
    np.savez(
        out / "chunks.npz",
        index=np.concatenate([ix for _, ix in jobs]).astype(np.int32),
        offset=np.r_[0, np.cumsum([len(ix) for _, ix in jobs])],
        bucket=np.array([k for k, _ in jobs], np.int8),
        ng=[np.unique(rows[ix]).size for _, ix in jobs],
        profile=np.ones(len(jobs), dtype=bool),
    )
    expected = reference["new_f"].to_numpy()
    np.savez(out / "assignment.npz", archive=expected, pos=np.arange(len(rows)), control=np.arange(len(rows)))


def build(out, dynamo, bucket, package_root=None):
    import torch
    from torch._inductor import config

    native.casmi.__path__.append(str(native.WORK / "src/casmi"))
    from casmi import f0_runtime
    from casmi.one.ftrain import cap_compile_pool

    run = native.RUN
    if native.file_sha(run / "last.pt") != f0_runtime.F0_SHA256:
        raise ValueError("checkpoint does not match the frozen f0 binding")
    cap_compile_pool()
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    if dynamo:
        torch.set_num_threads(2)
    model = f0_runtime.load_ema(run, device)
    dim = model.f.noise.cond.in_features
    root = native.MAIN / "data/cache/torchinductor_f0_step4737/aoti" if package_root is None else package_root
    packages = []
    # The host launcher runs for warm-up and capture. CUDA replays the captured
    # kernels directly, so optimising this C++ wrapper adds build cost only.
    if dynamo:
        with np.load(out / "instances.npz") as prepared:
            specs = prepared["spec"]
        tables = torch.load(out / "acquisition.pt", map_location=device, weights_only=True)
        for name in ("cond", "noise"):
            tables[name] = tables[name].detach().requires_grad_()
        slot = torch.as_tensor(np.r_[np.searchsorted(np.unique(specs), specs), 0], device=device)
    with config.patch({"aot_inductor.compile_wrapper_opt_level": "O0"}):
        for k, shape in enumerate(native.fdata.SHAPES):
            if bucket is not None and k != bucket:
                continue
            if dynamo and bucket is None and shape.atoms not in native.DYNAMO_ATOMS:
                continue
            path = f0_runtime.package_path(root, shape, dim, device=device)
            if dynamo:
                path = path.with_suffix(".ptd")
            start = time.monotonic()
            fresh = not path.exists()
            if fresh:
                print(f"Building {path.name}", flush=True)
                if dynamo:
                    f0_runtime.build_dynamo(path, model, shape, slot, tables["cond"], tables["noise"], device)
                else:
                    f0_runtime.build_package(path, model, shape, dim, device)
            entry = dict(file=path.name, size_bytes=path.stat().st_size, built=fresh, wall_s=time.monotonic() - start)
            packages.append(entry)
            print(json.dumps(entry), flush=True)
    return dict(packages=packages, gpu_peak_gb=torch.cuda.max_memory_allocated() / 2**30)


def profile(out, label, aot, optimized_loader, dynamo, bucket, lookup_padding, package_root=None):
    import torch

    native.OUT = out
    with native.usage.Scope(whole=True, interval=0.1) as scope, torch.no_grad():
        start = time.monotonic()
        receipt = native.gpu(
            0, 2, profile=True, aot=aot, optimized_loader=optimized_loader, dynamo=dynamo, bucket=bucket,
            lookup_padding=lookup_padding, package_root=package_root,
        )
        receipt["scorer_wall_s"] = time.monotonic() - start
    with np.load(out / "ll_0.npz") as scored, np.load(out / "assignment.npz") as expected:
        mine = scored["mine"]
        ll = scored["ll"][mine]
        ref = expected["archive"][mine]
        receipt["parity"] = {"job_21750": differences(ll, ref)}
        with np.load(out / "chunks.npz") as plan:
            counts = np.diff(plan["offset"])
            buckets = np.empty(len(mine), dtype=np.int8)
            buckets[plan["index"]] = np.repeat(plan["bucket"], counts)
        receipt["bucket_parity"] = {
            int(k): differences(ll[buckets[mine] == k], ref[buckets[mine] == k])
            for k in np.unique(buckets[mine])
        }
    baseline = out / "baseline-scores.npz"
    if (aot or optimized_loader or dynamo) and baseline.exists():
        with np.load(baseline) as scored:
            receipt["parity"]["paired_baseline"] = differences(ll, scored["ll"][mine])
    if not aot and dynamo is False and not optimized_loader and label == "baseline":
        (out / "ll_0.npz").replace(baseline)
    receipt["scope"] = scope.report()
    native.write_json(out / f"{label}.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    checks = receipt["parity"] | {f"bucket {k}": stats for k, stats in receipt["bucket_parity"].items()}
    for reference, stats in checks.items():
        if not (stats["median"] <= 0.001 and stats["max"] <= 0.006):
            raise AssertionError(f"f0 parity missed the tolerance against {reference}: {stats}")


def differences(scores, expected):
    assert scores.shape == expected.shape and np.isfinite(scores).all() and np.isfinite(expected).all()
    delta = np.abs(scores - expected)
    return {
        "same_bits": int((scores.view(np.uint32) == expected.view(np.uint32)).sum()),
        "median": float(np.median(delta)),
        "p99": float(np.quantile(delta, 0.99)),
        "max": float(delta.max()),
    }


def profile_loader(out, workers, optimized, read_ahead, gap):
    with np.load(out / "chunks.npz") as plan:
        index, offsets = plan["index"], plan["offset"]
        jobs = [(int(k), index[a:b]) for k, a, b in zip(plan["bucket"], offsets[:-1], offsets[1:], strict=True)]
    loader = native.batch_loader(
        out, jobs, workers=workers, profile=True, optimized=optimized, pin_memory=False, read_ahead=read_ahead
    )
    if gap is not None:
        loader.dataset.__class__ = NarrowAdviceStream
        loader.dataset.gap = gap
    counts = Counter()
    with native.usage.Scope(whole=True, interval=0.1) as scope:
        start = time.monotonic()
        first = None
        for batch in loader:
            first = first or time.monotonic()
            counts.update(batches=1, views=int(batch["n_instances"]), bytes=batch["buf"].numel())
            counts.update(batch["sections"])
        elapsed = time.monotonic() - start
    stat = {
        "workers": workers,
        "first_s": first - start,
        "wall_s": elapsed,
        "counts": dict(counts),
        "scope": scope.report(),
    }
    mode = "dynamic" if optimized else "original"
    if not read_ahead:
        mode += "-demand"
    if gap is not None:
        mode += f"-gap{gap}"
    native.write_json(out / f"loader-{workers}-{mode}.json", stat)
    print(json.dumps(stat, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "gpu"))
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--label")
    backends = parser.add_mutually_exclusive_group()
    backends.add_argument("--aot", action="store_true", help="reproduce the rejected torch.export experiment")
    backends.add_argument("--dynamo-package", action="store_true", help="require a serialized Dynamo callable")
    backends.add_argument("--validated-packages", action="store_true", help="use the production package selection")
    parser.add_argument("--bucket", type=int, choices=range(4))
    parser.add_argument("--lookup-padding", type=int, default=0)
    parser.add_argument("--package-root", type=Path, help="stage or verify executables outside the served cache")
    parser.add_argument("--optimized-loader", action="store_true")
    parser.add_argument("--build-package", action="store_true")
    parser.add_argument("--loader-only", type=int, metavar="WORKERS")
    parser.add_argument("--demand-pages", action="store_true")
    parser.add_argument("--advice-gap", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        with native.usage.Scope(whole=True, interval=0.1) as scope:
            prepare(args.out)
        native.write_json(args.out / "prepare-usage.json", scope.report())
    elif args.build_package:
        dynamo = not args.aot
        with native.usage.Scope(whole=True, interval=0.1) as scope:
            receipt = build(args.out, dynamo, args.bucket, args.package_root)
        receipt_name = "build-dynamo-usage.json" if dynamo else "build-usage.json"
        native.write_json(args.out / receipt_name, receipt | {"scope": scope.report()})
    elif args.loader_only:
        optimized = args.optimized_loader or args.aot or args.dynamo_package
        profile_loader(args.out, args.loader_only, optimized, not args.demand_pages, args.advice_gap)
    else:
        label = args.label
        if label is None:
            if args.validated_packages:
                label = "production"
            elif args.dynamo_package:
                label = "dynamo"
            elif args.aot:
                label = "aot"
            else:
                label = "loader-dynamo" if args.optimized_loader else "baseline"
        profile(
            args.out, label, args.aot,
            args.aot or args.optimized_loader or args.dynamo_package or args.validated_packages,
            None if args.validated_packages else args.dynamo_package, args.bucket, args.lookup_padding,
            args.package_root,
        )


if __name__ == "__main__":
    main()
