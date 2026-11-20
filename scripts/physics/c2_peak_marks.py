"""Fit c2 intensity marks from the signed, embargo-filtered measured TRAIN bags."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from casmi import usage
from casmi.aligned.peak_marks import (
    FORMAT,
    MARK_SHAPE,
    MarkContext,
    fit_mark_table,
    recurrence_counts,
)
from casmi.receipt import file_digest
from scripts.physics.c2_peak_inputs import FIT, PACK, PeakInputStore, fit_bags

ROOT = Path("data/tmp/physics_20261119/c2_full_peak")
SPECTRA = Path("data/corpus/spectra.parquet")
MIN_PAIRS = 12
MIN_PEAKS = 512


@dataclass(frozen=True)
class MarkScan:
    source_id: int
    mol_id: int
    pmz: float
    context: MarkContext


def load_mark_contexts(rows, path=SPECTRA) -> dict[int, MarkScan]:
    """Project only condition metadata and bind it by physical corpus row."""
    rows = np.unique(np.asarray(list(rows), dtype=np.int64))
    source = pq.ParquetFile(path)
    if len(rows) and (rows[0] < 0 or rows[-1] >= source.metadata.num_rows):
        raise ValueError("Peak mark acquisition falls outside the corpus")
    names = ["spec_id", "mol_id", "precursor_mz", "lib", "instrument", "adduct", "ce", "ce_units"]
    metadata = {}
    start = 0
    for group in range(source.num_row_groups):
        stop = start + source.metadata.row_group(group).num_rows
        a, b = np.searchsorted(rows, [start, stop])
        selected = rows[a:b]
        if len(selected):
            cursor = start
            for batch in source.iter_batches(row_groups=[group], columns=names, batch_size=8192, use_threads=False):
                end = cursor + batch.num_rows
                a, b = np.searchsorted(selected, [cursor, end])
                wanted = selected[a:b]
                if len(wanted):
                    records = batch.take(pa.array(wanted - cursor)).to_pylist()
                    for row, record in zip(wanted, records, strict=True):
                        context = MarkContext(
                            record["lib"] or "", record["instrument"] or "", record["adduct"] or "",
                            tuple(float(x) for x in (record["ce"] or []) if x is not None and np.isfinite(x)),
                            record["ce_units"] or "",
                        )
                        metadata[int(row)] = MarkScan(
                            record["spec_id"], record["mol_id"], record["precursor_mz"], context,
                        )
                cursor = end
        start = stop
    if len(metadata) != len(rows):
        raise ValueError("Missing physical peak mark metadata")
    return metadata


def formula_fold(formula):
    """Hold out one fifth of neutral formulas, irrespective of owner and library."""
    return hashlib.blake2b(formula.encode(), digest_size=1).digest()[0] % 5 == 0


def repeat_groups(bags, metadata):
    groups = defaultdict(set)
    for mol_id, formula, rows in bags.select("mol_id", "hill_formula", "spectra").iter_rows():
        if not formula:
            raise ValueError("Cannot assign a mark calibration fold without a bound formula")
        for row in rows:
            scan = metadata[row]
            if scan.mol_id != mol_id:
                raise ValueError("Peak mark physical acquisition does not match its signed owner")
            ctx = scan.context
            if ctx.library and ctx.instrument and ctx.adduct and ctx.energies and ctx.energy_units:
                groups[formula, mol_id, ctx].add(row)
    return groups


def tally(groups, metadata, store):
    """Pair disjoint, same-condition scans and compare aligned and shifted centroids."""
    counts = [defaultdict(lambda: np.zeros((4, *MARK_SHAPE), np.int64)) for _ in range(2)]
    support = [defaultdict(int) for _ in range(2)]
    repeats = [0, 0]
    copies = 0
    repeat_scans = set()
    for (formula, _, context), rows in groups.items():
        if len(rows) < 2:
            continue
        held = formula_fold(formula)
        anchor = None
        for row in sorted(rows):
            pmz = metadata[row].pmz
            if pmz is None or not np.isfinite(pmz) or pmz <= 0:
                raise ValueError("Invalid precursor in bound mark calibration acquisition")
            mz, intensity = store.peaks(row)
            if len(mz) == 0:
                continue
            if np.any(mz[1:] < mz[:-1]):
                order = np.argsort(mz, kind="stable")
                mz, intensity = mz[order], intensity[order]
            if anchor is not None:
                left_row, left_pmz, left_mz, left_intensity = anchor
                if abs(left_pmz - pmz) <= .005 + 1e-5 * pmz:
                    if np.array_equal(mz, left_mz) and np.array_equal(intensity, left_intensity):
                        copies += 1
                        continue
                    pair = recurrence_counts(left_mz, left_intensity, left_pmz, mz)
                    pair += recurrence_counts(mz, intensity, pmz, left_mz)
                    for key in context.groups():
                        counts[held][key] += pair
                        support[held][key] += 1
                    repeats[held] += 1
                    repeat_scans.update((left_row, row))
                    anchor = None
                    continue
            anchor = row, pmz, mz, intensity
    return counts, support, repeats, copies, repeat_scans


def fit_tables(counts, support):
    tables = []
    heldout_backoff = {}
    for key, cells in sorted(counts.items()):
        if support[key] < MIN_PAIRS or cells[0].sum() < MIN_PEAKS:
            continue
        signal, background, marked, unmarked = fit_mark_table(cells)
        heldout_backoff[key] = marked, unmarked
        tables.append({
            "context": key,
            "pairs": support[key],
            "marks": int(cells[0].sum()),
            "aligned_rate": float(cells[1].sum() / cells[0].sum()),
            "shifted_rate": float(cells[3].sum() / cells[2].sum()),
            "log_ratio": np.log(signal / background).tolist(),
        })
    return tables, heldout_backoff


def heldout_loss(counts, predictions):
    n = 0
    with_marks = no_marks = 0.0
    unsupported = 0
    for key, cells in counts.items():
        if len(key) <= 2:
            continue
        total, matched = cells[:2]
        candidate = next((predictions[k] for k in (key, key[:2], key[:1]) if k in predictions), None)
        if candidate is None:
            unsupported += int(total.sum())
            continue
        marked, unmarked = candidate
        n += int(total.sum())
        for p, is_marked in ((marked, True), (unmarked, False)):
            loss = -((matched * np.log(p)) + ((total - matched) * np.log1p(-p))).sum()
            if is_marked:
                with_marks += loss
            else:
                no_marks += loss
    return {"tested_marks": n, "unsupported_marks": unsupported,
            "marked_nll": with_marks / n if n else None, "unmarked_nll": no_marks / n if n else None}


def fit(restored=None, *, fit_dir=FIT, pack_dir=PACK):
    bags, receipt = fit_bags(fit_dir, pack_dir)
    rows = bags["spectra"].explode(empty_as_null=False).unique().to_list()
    scans = load_mark_contexts(rows)
    store = PeakInputStore(restored=restored)
    counts, support, pairs, copies, repeat_scans = tally(repeat_groups(bags, scans), scans, store)
    tables, predictions = fit_tables(counts[0], support[0])
    measured = heldout_loss(counts[1], predictions)
    encoded = json.dumps({row: asdict(scans[row]) for row in sorted(repeat_scans)}, sort_keys=True).encode()
    if not tables:
        raise ValueError("No eligible exact-repeat context supports the mark calibration")
    return {
        "format": FORMAT,
        "tables": tables,
        "receipt": receipt,
        "formula_split": "blake2b(formula,digest_size=1)[0] % 5; zero held out",
        "physical_metadata_sha256": hashlib.sha256(encoded).hexdigest(),
        "restored": file_digest(restored) if restored else None,
        "train_pairs": pairs[0],
        "heldout_pairs": pairs[1],
        "duplicate_acquisitions_skipped": copies,
        "physical_repeat_scans": len(repeat_scans),
        "heldout": measured,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "peak_marks.json")
    parser.add_argument("--restored", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope(interval=.1) as scope:
        result = fit(args.restored)
    result.update(scope=scope.report(), main=usage.process())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
