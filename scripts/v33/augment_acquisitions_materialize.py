"""Check the frozen raw selection against the measured spectral arrays and serving packer."""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from itertools import batched
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.usage import process
from casmi.v32.input import bag_to_serve_scans, load_test_bags
from casmi.v33.serve_pipeline import ServeSpectraPacker
from scripts.v33 import augment_acquisitions as acq
from scripts.v33 import augment_acquisitions_plan as plan
from scripts.v33 import training_slates as train

SELECTION_SHA = "8cb4f70a8d4b17cde919d723a80bf519bd115441f87b0cef69e03157a6d66099"


def _selection(source):
    report = acq.ROOT / "allocation_v2.json"
    train._check_hash(report, SELECTION_SHA)
    summary = json.loads(report.read_bytes())
    require(
        summary["plan_sha256"] == acq.PLAN
        and summary["guard_sha256"] == plan.GUARD
        and summary["census_sha256"] == plan.CENSUS
        and summary["allow_promotion"] is False,
        "different allocation",
    )
    p = acq.ROOT / "allocation.parquet"
    train._check_hash(p, summary["allocation_sha256"])
    take = pl.read_parquet(p)
    require(
        take["id"].equals(source["id"]) and take["scan_ids"].explode(empty_as_null=False).is_unique().all(),
        "misaligned allocation",
    )
    return take["scan_ids"].to_list(), summary


def _measurement(s):
    return (s.precursor_mz, s.adduct, list(s.ce_ev), s.instrument, s.raw_mzs.tolist(), s.raw_ints.tolist())


def _regenerate(panel, picked, blocked):
    recs, by_owner, ext = plan._catalogue(panel)
    peaks = plan.Peaks(ext)
    fields = {k: [] for k in train.OBSERVATIONS}
    stats = Counter()
    for row, ids in zip(
        panel.select("owner_id", "scan_ids", *train.OBSERVATIONS).iter_rows(named=True), picked, strict=True
    ):
        owner = row["owner_id"]
        original = row["scan_ids"]
        require(
            set(original) <= set(ids) <= set(original) | set(by_owner[owner]), "other owner's acquisition"
        )
        require(str(owner) not in blocked or ids == original, "quarantined owner modified")
        observed = {sid: _measurement(peaks.read(recs[sid])) for sid in ids}
        for j, sid in enumerate(original):
            for key, value in zip(fields, observed[sid], strict=True):
                if row[key][j] != value:
                    stats[f"mismatched_{key}"] += 1
        for j, field in enumerate(fields.values()):
            field.append([observed[t][j] for t in ids])
        active = [recs[k] for k in ids[:4]]
        if plan._multi(active) and len({s.adduct for s in active}) == 1:
            stats["multi_pmz_one_adduct"] += 1
        if plan._multi(active) and not plan._multi([recs[k] for k in original[:4]]):
            stats["new_multi_pmz"] += 1
        for sid in ids:
            if sid not in original:
                stats["added"] += 1
                stats["same_source"] += int(
                    any((recs[sid].lib, recs[sid].domain) == (recs[i].lib, recs[i].domain) for i in original)
                )
                stats["same_domain"] += int(any(recs[sid].domain == recs[i].domain for i in original))
    require(stats["multi_pmz_one_adduct"] == 0, "multiple precursor groups under one adduct")
    require(
        not any(k.startswith("mismatched") for k in stats) and stats["same_domain"] == stats["added"],
        "changed control measurement",
    )
    return panel.with_columns(
        pl.Series("scan_ids", picked, dtype=panel.schema["scan_ids"]),
        *[pl.Series(k, v, dtype=panel.schema[k]) for k, v in fields.items()],
    ), stats


def _check_packing(path, panel, blocked):
    bags = load_test_bags(path)
    require([q.molecule_id for q in bags] == panel["id"].to_list(), "changed owner order")
    packer = ServeSpectraPacker()
    allowed = panel.select("owner_id", "scan_precursor_mz", "scan_adduct").iter_rows()
    counts = Counter()
    for group in batched(bags, 32):
        sp, ids, _, _ = packer.pack_chunk([bag_to_serve_scans(bag) for bag in group])
        for q, idx in zip(group, ids, strict=True):
            owner, pmz, ad = next(allowed)
            require(
                [(s.precursor_mz, s.adduct) for s in q.scans] == list(zip(pmz, ad, strict=True))
                and np.array_equal(sp.precursor_mz[idx], pmz[:4])
                and len(idx) > 0,
                "serving dropped an observation",
            )
            if str(owner) not in blocked:
                counts["n_owners"] += 1
                counts["n_scans"] += len(idx)
                counts["n_multi_scan"] += int(len(idx) > 1)
                counts["n_multi_pmz"] += int(np.ptp(sp.precursor_mz[idx]) > 0.05)
    return dict(counts)


def materialize():
    _, panel, _ = acq._original()
    blocked = plan.excluded(panel)
    picked, summary = _selection(panel)
    new, stats = _regenerate(panel, picked, blocked)
    raw = train._raw(new)
    target = acq.ROOT / "test.parquet"
    require(not target.exists(), "raw measurements already published")
    with tempfile.TemporaryDirectory(dir=acq.ROOT) as tmp:
        pq = Path(tmp) / "test.parquet"
        raw.write_parquet(pq)
        packed = _check_packing(pq, new, blocked)
        require(all(summary["eligible_after"][k] == v for k, v in packed.items()), "packed coverage differs")
        pq.rename(target)
    report = dict(
        allow_promotion=False,
        selection_sha256=SELECTION_SHA,
        test_sha256=train._sha(target),
        n_raw=len(raw),
        packed=packed,
        **stats,
    )
    train._write(acq.ROOT / "measured_v2.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(dict(materialize(), usage=process()), indent=2, allow_nan=False))
