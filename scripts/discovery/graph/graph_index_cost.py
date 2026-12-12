"""One-shot exact owner/digest lookup. The executable benchmark reads synthetic inputs only."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl

KEYS = ("molecule_id", "certificate_sha256")
DIGEST = KEYS[1]


def direct(ranked, targets):
    """Reference left join. Per-owner candidate digests are unique in the signed ranking."""
    result = targets.join(ranked, on=KEYS, how="left", maintain_order="left")["rank"].fill_null(0)
    if len(result) != len(targets):
        raise ValueError("duplicate candidate for owner and digest")
    return result.to_numpy()


def reversed_join(ranked, targets):
    """Build on the smaller inputs and scatter matched ranks back to the original slots."""
    hits = ranked.join(targets.with_row_index("slot"), on=KEYS, how="inner")
    result = np.zeros(len(targets), dtype=np.int32)
    result[hits["slot"].to_numpy()] = hits["rank"].to_numpy()
    return result


def hash16(values):
    return values.hash().to_numpy().astype(np.uint16)


def prefix16(values):
    """Use the four-byte inline prefix of each Arrow string view, honoring sliced offsets."""
    import pyarrow as pa

    parts = []
    for chunk in values.get_chunks():
        if not len(chunk):
            continue
        data = chunk.to_arrow(compat_level=pl.CompatLevel.newest())
        if not pa.types.is_string_view(data.type):
            raise TypeError("Arrow string views unavailable")
        # 16 bytes per Arrow view. Skip the length word, read the inline prefix.
        raw = np.ndarray(
            (len(data),), dtype="<u4", buffer=data.buffers()[1], offset=data.offset * 16 + 4, strides=(16,)
        )
        parts.append(((raw * np.uint32(0x9E3779B1)) >> np.uint32(16)).astype(np.uint16))
    return np.concatenate(parts) if parts else np.empty(0, np.uint16)


def filter_join(ranked, targets, pack):
    """Equal strings have equal short hashes. A positive filter response never decides a match."""
    keep = np.zeros(1 << 16, bool)
    keep[pack(targets[DIGEST])] = True
    selection = np.flatnonzero(keep[pack(ranked[DIGEST])])
    return direct(ranked[selection], targets)


def first_ranks(ranked, targets):
    """Return a rank per target in original order, with zero for all nonmatches."""
    return filter_join(ranked, targets, hash16)


def prefix_ranks(ranked, targets):
    return filter_join(ranked, targets, prefix16)


def synthetic(case):
    """Exactly 60,183 positions. Only the last two owners are empty."""
    if case not in ("sparse", "dense", "fragmented", "prefix_collision"):
        raise ValueError("unknown workload")
    rng = np.random.default_rng(37485)
    n, owners = 60183, 845
    raw = rng.bytes(10 * owners).hex()
    names = [raw[i : i + 20] for i in range(0, len(raw), 20)]
    raw = rng.bytes((n + owners) * 32).hex()
    hashes = [raw[i : i + 64] for i in range(0, len(raw), 64)]
    if case == "prefix_collision":
        hashes = ["dead" + s[4:] for s in hashes]
    counts = np.full(owners - 2, n // (owners - 2))
    counts[: n - counts.sum()] += 1
    ix = np.repeat(np.arange(len(counts)), counts)
    starts = np.cumsum(counts) - counts
    rank = (1 + np.arange(n) - starts[ix]).astype(np.int32)
    ranked = pl.DataFrame({"molecule_id": [names[k] for k in ix], "rank": rank, DIGEST: hashes[:n]})
    answers = hashes[n:]
    expected = np.zeros(owners, np.int32)
    hit = range(len(counts)) if case == "dense" else range(55)
    for k in hit:
        pos = k % 25 if k < 27 else int(rng.integers(25, counts[k]))
        answers[k] = hashes[starts[k] + pos]
        expected[k] = pos + 1
    for k in range(55, 95):
        answers[k] = None
        expected[k] = 0
    for k in range(95, 125):
        answers[k] = hashes[starts[k - 1]]
        expected[k] = 0
    order = rng.permutation(owners)
    target = pl.DataFrame({"molecule_id": names, DIGEST: answers})[order]
    if case == "fragmented":
        ranked = pl.concat(ranked.iter_slices(n_rows=2033), rechunk=False)
        target = pl.concat(target.iter_slices(n_rows=203), rechunk=False)
    return ranked, target, expected[order]


def timed(fn, ranked, target, answer):
    wall = time.perf_counter_ns()
    start = time.process_time_ns()
    output = fn(ranked, target)
    used = time.process_time_ns() - start
    elapsed = time.perf_counter_ns() - wall
    if output.dtype != np.int32 or not np.array_equal(output, answer):
        raise ValueError(f"incorrect results from {fn.__name__}")
    return np.array([used, elapsed]) * 1e-6


def compare(fn, args, blocks=10):
    runs = np.array([[timed(call, *args) for call in (direct, fn, fn, direct)] for _ in range(blocks)])
    a = runs[:, [0, 3]].mean(axis=1)
    b = runs[:, [1, 2]].mean(axis=1)
    return {
        "reference_ms": np.median(a, axis=0).tolist(),
        "candidate_ms": np.median(b, axis=0).tolist(),
        "speedup": np.median(a / b, axis=0).tolist(),
        "minimum": np.min(a / b, axis=0).tolist(),
        "blocks": runs.tolist(),
    }


def main():
    from casmi import receipt, usage

    scope = usage.Scope(interval=0.1)
    path = Path("data/tmp/discovery_graph_index_cost_20261211/benchmark.json")
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    results = {}
    methods = (reversed_join, first_ranks, prefix_ranks)
    for case in ("sparse", "dense", "fragmented", "prefix_collision"):
        args = synthetic(case)
        if case == "sparse":
            cold = {fn.__name__: timed(fn, *args).tolist() for fn in (direct, *methods)}
            print("first use", cold, flush=True)
        results[case] = {fn.__name__: compare(fn, args) for fn in methods}
        print(
            case,
            {
                fn: {k: [round(n, 4) for n in v] for k, v in info.items() if k != "blocks"}
                for fn, info in results[case].items()
            },
            flush=True,
        )
    report = {
        "script": receipt.file_digest(Path(__file__))["sha256"],
        "units": ["CPU_ms", "wall_ms"],
        "first": cold,
        "workloads": results,
        "process": usage.process(),
        "scope": scope.report(),
    }
    receipt.write(path, report)
    print(report["process"], report["scope"])


if __name__ == "__main__":
    main()
