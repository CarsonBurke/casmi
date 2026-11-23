"""Time a complete linear listwise ridge fit and development read.

The features use live graph dimensions, raw peak counts and precursor m/z.
This scorer exercises the reader, without dependence on archived model scores.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from casmi import receipt, usage
from casmi.bench import Bench
from casmi.bench.__main__ import evaluate


def features(bench: Bench, roster: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One feature vector per graph-supported candidate, ordered by query."""
    if bench.read_cache is None:
        raise ValueError("build this bench's graph dimensions with casmi.bench.read_cache")
    dimensions = np.load(bench.read_cache / f"{bench.path.name}_dimensions.npy", mmap_mode="r")
    selected = np.flatnonzero(bench.row_mask(roster) & (dimensions[:, 0] > 0))
    atoms, bonds = dimensions[selected].astype(np.float32).T
    group = np.searchsorted(bench.query_off[1:], selected, side="right")
    scans = bench.scan_meta["peak_row"].to_numpy()
    n_scans = np.diff(bench.scan_off)
    group_scan = np.repeat(np.arange(len(n_scans)), n_scans)
    count = bench.peak_off[scans + 1] - bench.peak_off[scans]
    precursor = np.nan_to_num(bench.scan_meta["precursor_mz"].to_numpy())
    count_mean = np.bincount(group_scan, weights=count, minlength=len(n_scans)) / np.maximum(n_scans, 1)
    mass_mean = np.bincount(group_scan, weights=precursor, minlength=len(n_scans)) / np.maximum(n_scans, 1)
    cycle = (bonds - atoms + 1) / atoms
    density = np.log1p(count_mean[group]).astype(np.float32)
    mass = np.log1p(mass_mean[group]).astype(np.float32)
    return selected, group, np.column_stack([cycle, atoms / 100, bonds / 100, cycle**2, cycle * density,
                                            cycle * mass, (atoms - bonds) * density / 100])


def fit(bench: Bench) -> tuple[np.ndarray, dict]:
    import torch

    selected, group, x = features(bench, "predicted")
    keys = np.asarray(bench.queries["truth_key"].to_numpy(), dtype="S14")
    true = bench.rows["key"][selected] == keys[group]
    has_truth = np.bincount(group, weights=true, minlength=len(keys)) > 0
    defined = (bench.queries["panel"].to_numpy() == "fit") & has_truth
    keep = defined[group]
    group, x, true = group[keep], x[keep], true[keep]
    bags = np.bincount(group, minlength=len(keys))
    n = len(x)
    if not n:
        raise ValueError("training support contains no fit bags with a graph-supported truth")

    start = time.perf_counter()
    g = torch.as_tensor(group, device="cuda")
    a = torch.as_tensor(x, device="cuda")
    y = torch.as_tensor(true.astype(np.float32), device="cuda")
    count = torch.as_tensor(bags, dtype=torch.float32, device="cuda").clamp_min_(1)
    torch.cuda.synchronize()
    uploaded = time.perf_counter()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    # Center by bag so each query's common score offset cancels. Weight queries equally.
    sums = a.new_zeros((len(keys), a.shape[1])).index_add_(0, g, a)
    inv_sqrt = count[g].rsqrt()
    a = (a - sums[g] / count[g, None]) * inv_sqrt[:, None]
    y = y * inv_sqrt
    gram = a.T @ a
    gram.diagonal().add_(0.01)
    rhs = a.T @ y
    end.record()
    # The remaining 7x7 system is a host-side optimizer step, avoiding a cuSolver startup.
    weights = np.linalg.solve(gram.cpu().numpy(), rhs.cpu().numpy())
    done = time.perf_counter()
    return weights, {
        "fit_rows": n, "fit_queries": int(defined.sum()), "fit_features": x.shape[1],
        "cuda_setup_and_upload_s": uploaded - start, "solve_and_download_s": done - uploaded,
        "fit_cuda_stream_s": begin.elapsed_time(end) / 1000,
        "host_to_device_bytes": group.nbytes + x.nbytes + true.size * 4 + bags.size * 4,
    }


def score(bench: Bench, roster: str, weights: np.ndarray, stats: dict | None = None) -> np.ndarray:
    import torch

    selected, _, x = features(bench, roster)
    scores = np.full(bench.query_off[-1], np.nan, dtype=np.float32)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    values = torch.as_tensor(x, device="cuda") @ torch.as_tensor(weights, device="cuda")
    end.record()
    scores[selected] = values.cpu().numpy()
    if stats is not None:
        stats.update(score_cuda_stream_s=begin.elapsed_time(end) / 1000, scored_rows=len(x),
                     score_host_to_device_bytes=x.nbytes + weights.nbytes)
    return scores


def load(path: Path, _bench: Bench):
    weights = np.load(path)
    return lambda bench, roster: score(bench, roster, weights)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope(whole=True) as scope:
        start = time.perf_counter()
        binding = args.pack / "binding.json"
        data = Path(json.loads(binding.read_text())["request"]["data"])
        train, dev = (Bench(args.pack / split, data) for split in ("train", "dev"))
        opened = time.perf_counter()
        weights, fit_usage = fit(train)
        checkpoint = args.out / "weights.npy"
        np.save(checkpoint, weights)
        fitted = time.perf_counter()
        score_usage = {}
        scores = score(dev, "predicted", weights, score_usage)
        scored = time.perf_counter()
        per_query, report = evaluate(dev, scores, "predicted", args.bootstrap)
        done = time.perf_counter()
        result = {
            "pack": receipt.file_digest(binding), "checkpoint": receipt.file_digest(checkpoint),
            "bootstrap": args.bootstrap, "source": receipt.source_digests(), "versions": receipt.versions(),
            "fit": fit_usage, "score": score_usage, "report": report,
            "wall_s": {"open": opened - start, "fit": fitted - opened, "scoring": scored - fitted,
                       "query_metric_and_bootstrap": done - scored, "total": done - start},
            "usage": scope.report(), "process": usage.process(),
        }
        if dev.np_membership is not None:
            result["np_membership"] = dev.np_membership
        per_query.write_parquet(args.out / "queries.parquet")
        receipt.write(args.out / "result.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("source", "report")}, indent=2))


if __name__ == "__main__":
    main()
