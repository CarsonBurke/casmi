"""Record-wise public acquisition stream without whole-column eager prefetch."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import usage
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_frame as raw
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_prospective_streaming_20261212")
TOTAL = 2539608
PREFIX = 2184776


def batches(*, baseline=False):
    """Always address all observed rows by physical ordinal, retaining unknown modes."""
    options = {} if baseline else dict(pre_buffer=False, memory_map=True)
    pf = pq.ParquetFile(raw.RAW, **options)
    require(pf.metadata.num_rows == TOTAL, "changed raw namespace")
    n = 0
    for b in pf.iter_batches(
        batch_size=2048, columns=["ms2_mzs", "ms2_normalized_intensities"], use_threads=False
    ):
        x, y = b.columns
        require(not x.null_count and not y.null_count and x.offsets.equals(y.offsets), "bad peak axis")
        yield n, b
        n += len(b)
    require(n == TOTAL, "incomplete physical stream")


def read(batch):
    x, y = batch.columns
    off = x.offsets.to_numpy().astype(np.int64)
    mz = x.values.to_numpy(zero_copy_only=False)
    power = y.values.to_numpy(zero_copy_only=False)
    require(off[0] == 0 and off[-1] == len(mz) == len(power), "wrong scan offsets")
    return off, mz, power


def positives(off, mz, power):
    active = (mz > 0) & np.isfinite(mz) & (power > 0) & np.isfinite(power)
    if active.all():
        return np.diff(off)
    return np.diff(np.r_[0, active.cumsum(dtype=np.int64)][off])


def locations():
    require(sha(custody.META) == custody.PINS[custody.META], "wrong physical metadata")
    table = pl.read_parquet(custody.META, columns=["spec_id", "n_peaks"])
    origin = table["spec_id"].to_numpy()
    require(len(table) == PREFIX and origin.min() >= 0 and origin.max() < TOTAL, "wrong physical range")
    index = np.full(TOTAL, -1, np.int32)
    index[origin] = np.arange(PREFIX, dtype=np.int32)
    require((index >= 0).sum() == PREFIX, "duplicate raw address")
    return index, table["n_peaks"].to_numpy()


def report(scope, baseline):
    ROOT.mkdir(exist_ok=True)
    path = ROOT / ("reference.json" if baseline else "bounded.json")
    require(not path.exists(), "already profiled")
    before = sha(__file__)
    index, known = locations()
    stat = raw.RAW.stat()
    receipt = json.loads(custody.bound(raw.FRAME / "frame.json", custody.FRAME_SHA))
    require(
        stat.st_size == receipt["raw_bytes"] and stat.st_mtime_ns == receipt["raw_mtime_ns"],
        "raw source changed",
    )
    digest = hashlib.sha256()
    raw_peaks = changed = extra = extra_peaks = changed_peaks = 0
    start = process_time()
    for first, batch in batches(baseline=baseline):
        off, mz, power = read(batch)
        for block in (off, mz, power):
            digest.update(block)
        count = positives(off, mz, power)
        old = index[first : first + len(batch)]
        positions = old >= 0
        physical = count[positions]
        recorded = known[old[positions]]
        require((physical >= recorded).all(), "unexpected additional stored peaks")
        different = physical > recorded
        changed += int(different.sum())
        changed_peaks += int(physical[different].sum())
        extra += int((physical - recorded).sum())
        extra_peaks += int(count[~positions].sum())
        raw_peaks += int(count.sum())
        if first == 0:
            print("Initial block", len(count), process_time() - start, usage.process(), flush=True)
    require(raw.RAW.stat() == stat and sha(__file__) == before, "changed stream")
    counts = dict(
        total=TOTAL,
        indexed=PREFIX,
        positive=raw_peaks,
        changed=changed,
        changed_peaks=changed_peaks,
        additional=extra,
        omitted_peaks=extra_peaks,
    )
    result = dict(
        producer=before,
        baseline=baseline,
        frame=custody.FRAME_SHA,
        metadata=custody.PINS[custody.META],
        digest=digest.hexdigest(),
        counts=counts,
        process=usage.process(),
        scope=scope.report(),
        allow_training=False,
        allow_evaluation=False,
        allow_promotion=False,
    )
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(sha(path), result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", action="store_true")
    options = p.parse_args()
    with usage.Scope() as scope:
        report(scope, options.baseline)
