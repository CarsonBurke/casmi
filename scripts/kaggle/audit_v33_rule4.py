"""Localize an archived Rule 4 gap from its saved raw inputs and overlap counts.

Uses no checkpoint, labels, catalogue or stored scores. The raw scan comparison is
a reconstruction using the exported fields and both real packers. It cannot
recover missing metadata, original slot order or Pass-1 seed provenance.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi.v32.input import bag_to_serve_scans, group_rows_to_bags
from casmi.v33.serve_pipeline import ServeSpectraPacker
from scripts.v33.build_joint_bags_from_slates import CompactSpectraAccumulator, ServeScanRecord


def _pack_panel(records, cap):
    acc = CompactSpectraAccumulator()
    raw = []
    for record in records:
        if len(raw) == cap:
            break
        if acc.add_scan(record) is not None:
            raw.append(np.asarray(record.mz, dtype=np.float32))
    return acc.build(), raw


def _different(left, right):
    a, raw_a = left
    b, raw_b = right
    if len(raw_a) != len(raw_b):
        yield "n_scans"
        return
    if any(not np.array_equal(x, y, equal_nan=True) for x, y in zip(raw_a, raw_b, strict=True)):
        yield "raw_mzs"
    for key, value in vars(a).items():
        if value is None and getattr(b, key) is None:
            continue
        if not np.array_equal(value, getattr(b, key), equal_nan=True):
            yield key


def scan_contrasts(rows, *, cap=4):
    """Isolate sanitization from packing on the same ordered raw query rows."""
    if not rows or cap < 1:
        raise ValueError("Expected scans from one query and a positive cap")
    direct = [
        ServeScanRecord(
            mz=np.asarray(r["ms2_mzs"], np.float64),
            intensity=np.asarray(r["ms2_normalized_intensities"], np.float32),
            precursor_mz=r["precursor_mz"],
            adduct=r["adduct"],
            ce=tuple(x for x in (r["collision_energy_ev"] or []) if x > 0),
            domain=r["instrument_type"],
            base_peak_intensity=0.0,
        )
        for r in rows
    ]
    (bag,) = group_rows_to_bags(rows)
    parsed = bag_to_serve_scans(bag)
    packed, _, (raw,), _ = ServeSpectraPacker().pack_chunk([parsed], max_scans_per_bag=cap)
    panel = _pack_panel(direct, cap)
    panel_parsed = _pack_panel(parsed, cap)
    return {
        "input_rows": len(rows),
        "parsed_rows": len(parsed),
        "multi_pmz": len(np.unique(packed.precursor_mz)) > 1,
        "sanitization": list(_different(panel, panel_parsed)),
        "packer": list(_different(panel_parsed, (packed, raw))),
        "end_to_end": list(_different(panel, (packed, raw))),
    }


def audit(inputs: Path, per_query: list[dict], *, cap=4):
    grouped = defaultdict(list)
    for row in pl.read_parquet(inputs).iter_rows(named=True):
        grouped[row["molecule_id"]].append(row)
    expected = {q["uid"] for q in per_query}
    if not expected or len(expected) != len(per_query) or expected != grouped.keys():
        raise ValueError("Query roster mismatch")
    fields = {name: Counter() for name in ("sanitization", "packer", "end_to_end")}
    by_group = defaultdict(Counter)
    total = Counter()
    for q in per_query:
        row = scan_contrasts(grouped[q["uid"]], cap=cap)
        matched = round(25 * q["top25_overlap"])
        shared = q["serve_top25_in_eval_slate"]
        if not 0 <= matched <= shared <= 25 or abs(matched / 25 - q["top25_overlap"]) > 1e-6:
            raise ValueError("Inconsistent saved overlap counts")
        counts = dict(
            matched=matched,
            shared_reordered=shared - matched,
            missing_from_eval=25 - shared,
            queries=1,
            input_rows=row["input_rows"],
            parsed_rows=row["parsed_rows"],
            multi_pmz=int(row["multi_pmz"]),
            scan_differences=int(bool(row["end_to_end"])),
        )
        total.update(counts)
        by_group[q["group"]].update(counts)
        for name, misses in fields.items():
            misses.update(row[name])
    return {"scan_cap": cap, "total": total, "by_group": by_group, "differing_query_counts": fields}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory containing gate2_summary.json")
    parser.add_argument("--scan-cap", type=int, default=4)
    args = parser.parse_args()
    summary = json.loads((args.run_dir / "gate2_summary.json").read_text())["rule4_parity_30q"]
    inputs = Path(summary.get("run_dir", args.run_dir / "rule4_30q")) / "test.parquet"
    report = audit(inputs, summary["raw_e2e_parity"]["per_query"], cap=args.scan_cap)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
