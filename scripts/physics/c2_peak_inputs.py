"""Bind full and released c2 peak views to the same ordered physical scan bags."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.data.corpus import ABOVE_PRECURSOR, MAX_PEAKS, _clean_peaks, clean_peaks
from casmi.receipt import file_digest

CORPUS = Path("data/corpus/spectra_store")
RAW = Path("data/raw/competition/train.parquet")
FIT = Path("data/tmp/c2rank_20261119/discriminative/fit_v1")
PACK = Path("data/aligned/wpack2")
QUERIES = Path("data/eval_lists/v1/queries.parquet")
# Released WriterConfig. The first cut occurs independently in Acquired.of and WriterPack.
ACQUISITIONS = 9
SCAN_LIMIT = 64
BAG_QUOTA = 118


@dataclass(frozen=True)
class PackedPeaks:
    mz: np.ndarray
    intensity: np.ndarray
    bag_offsets: np.ndarray
    scan_slot: np.ndarray

    def tensors(self, device):
        """Place the peak arrays; retain host offsets for exact ragged packing."""
        import torch

        return {"mz": torch.as_tensor(self.mz, device=device),
                "intensity": torch.as_tensor(self.intensity, device=device),
                "bag_offsets": self.bag_offsets,
                "scan_slot": torch.as_tensor(self.scan_slot, device=device)}


def released_indices(intensity: np.ndarray, quota: int) -> np.ndarray:
    """Reproduce both deployed cuts, including ties under the float32 sqrt weights."""
    if len(intensity) <= min(SCAN_LIMIT, quota):
        return np.arange(len(intensity))
    keep = np.argsort(-intensity, kind="stable")[:SCAN_LIMIT]
    keep.sort()
    weight = np.sqrt(intensity[keep] / intensity.max())
    keep = keep[np.argsort(-weight, kind="stable")[:quota]]
    return np.sort(keep)


class PeakInputStore:
    """Read corpus physical rows and, when requested, a sparse removed-tail extension.

    The extension's row list is the exact scope of cap-hit scans checked against
    source data. Its offsets include empty tails for genuinely 512-peak scans.
    """

    @classmethod
    def from_prepared(cls, prepared, root=CORPUS):
        """Load a sealed fit/eval acquisition policy, checking its sparse extension."""
        prepared, root = Path(prepared), Path(root)
        receipt = json.loads((prepared / "peak_input.json").read_text())
        if file_digest(root / "peak_off.npy") != receipt["offsets"]:
            raise ValueError("Prepared acquisition offsets changed")
        restored = None
        if receipt["policy"] == "all_clean_raw":
            restored = prepared / "raw_peak_tails.npz"
            if file_digest(restored) != receipt["tails"]:
                raise ValueError("Prepared raw peak extension changed")
        elif receipt["policy"] != "all_stored":
            raise ValueError("Unknown prepared acquisition policy")
        return cls(root=root, restored=restored)

    def __init__(self, root=CORPUS, restored=None):
        self.root = Path(root)
        self.off = np.asarray(np.load(self.root / "peak_off.npy", mmap_mode="r"))
        self.mz = np.asarray(np.load(self.root / "mz.npy", mmap_mode="r"))
        self.intensity = np.asarray(np.load(self.root / "intensity.npy", mmap_mode="r"))
        self.restored = None
        if restored is not None:
            with np.load(restored, allow_pickle=False) as tail:
                rows, off, mz, weight = (tail[name] for name in ("rows", "offsets", "mz", "intensity"))
            if (len(off) != len(rows) + 1 or off[0] != 0 or off[-1] != len(mz) or len(mz) != len(weight)
                    or np.any(rows < 0) or np.any(rows >= len(self.off) - 1) or np.any(np.diff(rows) <= 0)
                    or np.any(np.diff(off) < 0) or np.any(self.off[rows + 1] - self.off[rows] != MAX_PEAKS)):
                raise ValueError("Invalid restored peak sidecar")
            self.restored = {int(row): (mz[a:b], weight[a:b])
                             for row, a, b in zip(rows, off[:-1], off[1:], strict=True)}

    def stored(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= row < len(self.off) - 1:
            raise ValueError(f"Unknown physical spectrum row {row}")
        a, b = self.off[row:row + 2]
        return self.mz[a:b], self.intensity[a:b]

    def peaks(self, row: int, released_quota=None) -> tuple[np.ndarray, np.ndarray]:
        mz, intensity = self.stored(row)
        if released_quota is not None:
            keep = released_indices(intensity, released_quota)
            mz, intensity = mz[keep], intensity[keep]
        elif self.restored is not None and len(mz) == MAX_PEAKS:
            if row not in self.restored:
                raise ValueError(f"No verified raw boundary binding for physical row {row}")
            tail_mz, tail_intensity = self.restored[row]
            if len(tail_mz):
                mz = np.concatenate((mz, tail_mz))
                intensity = np.concatenate((intensity, tail_intensity))
                order = np.argsort(mz, kind="stable")
                mz, intensity = mz[order], intensity[order]
        return mz.astype(np.float32, copy=False), intensity

    def count(self, row: int) -> int:
        if not 0 <= row < len(self.off) - 1:
            raise ValueError(f"Unknown physical spectrum row {row}")
        n = int(self.off[row + 1] - self.off[row])
        if self.restored is not None and n == MAX_PEAKS:
            if row not in self.restored:
                raise ValueError(f"No verified raw boundary binding for physical row {row}")
            n += len(self.restored[row][0])
        return n

    def pack(self, bags, *, released=False) -> PackedPeaks:
        """Pack scan peaks in physical bag order, with no padding and no annotations."""
        mz_parts, intensity_parts, slot_parts = [], [], []
        counts = [0]
        for bag in bags:
            if len(bag) > ACQUISITIONS:
                raise ValueError("Peak input has more scans than the bound Writer acquisition slots")
            quota = BAG_QUOTA // len(bag) if released and len(bag) else None
            count = 0
            for slot, row in enumerate(bag):
                mz, weight = self.peaks(int(row), released_quota=quota)
                mz_parts.append(mz)
                intensity_parts.append(weight)
                slot_parts.append(np.full(len(mz), slot, dtype=np.int64))
                count += len(mz)
            counts.append(count)
        return PackedPeaks(np.concatenate(mz_parts) if mz_parts else np.empty(0, np.float32),
                           np.concatenate(intensity_parts) if intensity_parts else np.empty(0, np.float32),
                           np.cumsum(counts, dtype=np.int64),
                           np.concatenate(slot_parts) if slot_parts else np.empty(0, np.int64))


def fit_bags(fit_dir=FIT, pack_dir=PACK):
    """Return original admitted bag IDs and ordered scan positions after a whole-list embargo."""
    from scripts.c2rank import external_embargo

    binding_path = fit_dir / "binding.json"
    binding = json.loads(binding_path.read_text())
    for name, digest in binding["files"].items():
        if file_digest(fit_dir / name) != digest:
            raise ValueError(f"Signed c2 fit changed: {name}")
    owners = pl.read_parquet(fit_dir / "bags.parquet")
    candidates = pl.read_parquet(fit_dir / "pairs.parquet", columns=["bag", "metric_key"])
    guard = external_embargo.load()
    kept_owners, owner_audit = external_embargo.partition(owners, "truth_key", "formula", guard)
    scoped = candidates.join(owners.select("bag", "formula"), on="bag", how="left", validate="m:1")
    kept, candidate_audit = external_embargo.partition(scoped, "metric_key", "formula", guard)
    counts = scoped.group_by("bag").len(name="n").join(kept.group_by("bag").len(name="allowed"),
                                                       on="bag", how="left", validate="1:1")
    denied = counts.filter(pl.col("n") != pl.col("allowed").fill_null(0))["bag"]
    admitted = kept_owners.filter(~pl.col("bag").is_in(denied.implode()))
    pack = pl.read_parquet(pack_dir / "spectra.parquet", columns=["spec_id", "role"])
    info = admitted.select("pack_rows", "spectra").explode("pack_rows", "spectra", empty_as_null=False)
    pointer = info["pack_rows"].to_numpy()
    if (len(pointer) == 0 or not np.array_equal(pack["spec_id"].gather(pointer).to_numpy(),
                                               info["spectra"].to_numpy())
            or np.any(pack["role"].gather(pointer).to_numpy() & 1 == 0)):
        raise ValueError("Embargoed fit bags do not bind TRAIN physical row IDs in order")
    if any(not len(s) or len(s) > ACQUISITIONS for s in admitted["spectra"]):
        raise ValueError("An admitted signed fit bag violates the released acquisition extent")
    return admitted, {"fit_binding": file_digest(binding_path), "embargo": guard[2],
                      "owners": owner_audit, "candidates": candidate_audit,
                      "bags_admitted": len(admitted), "bags_vetoed": len(owners) - len(admitted)}


def raw_tail(mz, intensity, precursor, stored_mz, stored_intensity):
    """Validate the unchanged store subset and return only missing cleaned records."""
    off = np.array([0, len(mz)], dtype=np.int64)
    mz, intensity = np.asarray(mz, np.float64), np.asarray(intensity, np.float64)
    precursor = np.array([precursor], np.float64)
    _, limited_mz, limited_intensity = clean_peaks(off, mz, intensity, precursor)
    if not (np.array_equal(limited_mz, stored_mz) and np.array_equal(limited_intensity, stored_intensity)):
        raise ValueError("Cleaned top-512 differs from registered stored m/z or intensity")
    _, full_mz, full_intensity = _clean_peaks(off, mz, intensity, precursor, len(mz), ABOVE_PRECURSOR)
    remaining = Counter(zip(stored_mz, stored_intensity, strict=True))
    keep = np.ones(len(full_mz), bool)
    for i, key in enumerate(zip(full_mz, full_intensity, strict=True)):
        if remaining[key]:
            keep[i] = False
            remaining[key] -= 1
    if any(remaining.values()):
        raise ValueError("Registered subset is missing from the raw peak multiset")
    return full_mz[keep], full_intensity[keep]


def restore_tails(store, scans, raw=RAW):
    """Project source payload once for the exact capped row set and verify each physical scan."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    scans = np.unique(scans).astype(np.int64)
    if len(scans) and (scans[0] < 0 or scans[-1] >= len(store.off) - 1):
        raise ValueError("Invalid requested spectrum row")
    capped = scans[store.off[scans + 1] - store.off[scans] == MAX_PEAKS]
    meta = pl.read_parquet(store.root / "meta.parquet", columns=["spec_id", "lib", "precursor_mz"])[capped]
    sources = {raw_id: (int(row), lib, prec) for row, (raw_id, lib, prec) in
               zip(capped, meta.iter_rows(), strict=True)}
    source_rows = np.array(sorted(sources), dtype=np.int64)
    if len(source_rows) != len(capped):
        raise ValueError("Selected corpus rows alias a raw spectrum")
    parquet = pq.ParquetFile(raw)
    columns = ["ingest_lib", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    result = {}
    start = 0
    for group in range(parquet.num_row_groups):
        stop = start + parquet.metadata.row_group(group).num_rows
        left, right = np.searchsorted(source_rows, [start, stop])
        selected = source_rows[left:right]
        if len(selected):
            cursor = start
            for block in parquet.iter_batches(row_groups=[group], columns=columns,
                                              batch_size=1024, use_threads=False):
                end = cursor + block.num_rows
                a, b = np.searchsorted(selected, [cursor, end])
                indices = selected[a:b]
                if len(indices):
                    objects = block.take(pa.array(indices - cursor)).to_pylist()
                    for index, obj in zip(indices, objects, strict=True):
                        row, lib, prec = sources[index]
                        if obj["ingest_lib"] != lib or obj["precursor_mz"] != prec:
                            raise ValueError(f"Unbound raw acquisition {index} for corpus row {row}")
                        result[row] = raw_tail(obj["ms2_mzs"], obj["ms2_normalized_intensities"], prec, *store.stored(row))
                cursor = end
            if cursor != stop:
                raise ValueError("Raw Parquet scan row groups changed during content binding")
        start = stop
    if result.keys() != set(capped.tolist()):
        raise ValueError("The restored sparse raw scan set differs from the requested binding")
    parts = [result[row] for row in capped]
    return {"rows": capped, "offsets": np.r_[0, np.cumsum([len(mz) for mz, _ in parts], dtype=np.int64)],
            "mz": np.concatenate([mz for mz, _ in parts]) if parts else np.empty(0, np.float64),
            "intensity": np.concatenate([w for _, w in parts]) if parts else np.empty(0, np.float32)}


def coverage(store, bags):
    """Frozen loss strata use the supplied physical treatment and released peak policy."""
    result = []
    for bag in bags:
        raw = np.array([store.count(row) for row in bag], dtype=np.int64)
        old = np.minimum(raw, MAX_PEAKS)
        kept = int(np.minimum(old, min(SCAN_LIMIT, BAG_QUOTA // len(bag))).sum()) if len(bag) else 0
        result.append((int(raw.sum()), kept))
    return result


def prepare(out, restore):
    fit, audit = fit_bags()
    queries = pl.read_parquet(QUERIES, columns=["qid", "q_spectra"]).sort("qid")
    q_bags, fit_bags_ = queries["q_spectra"].to_list(), fit["spectra"].to_list()
    store = PeakInputStore()
    if restore:
        spectra = [row for bag in [*q_bags, *fit_bags_] for row in bag]
        tails = restore_tails(store, spectra)
        tail_path = out / "raw_peak_tails.npz"
        with tail_path.open("xb") as handle:
            np.savez(handle, **tails)
        store = PeakInputStore(restored=tail_path)
        audit |= {"raw": file_digest(RAW), "tails": file_digest(tail_path), "cap_hit_scans": len(tails["rows"]),
                  "restored_peaks": int(tails["offsets"][-1])}
    summary = {}
    for kind, frame, column, bags in (("eval", queries, "qid", q_bags), ("fit", fit, "bag", fit_bags_)):
        full, released = np.asarray(coverage(store, bags)).T
        report = pl.DataFrame({column: frame[column], "all_peaks": full, "released_peaks": released,
                               "lost_gt_half": 2 * released < full})
        report.write_parquet(out / f"{kind}_peak_extent.parquet")
        summary[kind] = {"bags": len(full), "all_peaks": int(full.sum()), "released_peaks": int(released.sum()),
                         "bags_lost_gt_half": int((2 * released < full).sum()),
                         "extent": file_digest(out / f"{kind}_peak_extent.parquet")}
    return audit | {"queries": file_digest(QUERIES), "pack_spectra": file_digest(PACK / "spectra.parquet"),
                    "offsets": file_digest(CORPUS / "peak_off.npy"), "coverage": summary,
                    "policy": "all_clean_raw" if restore else "all_stored"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--restore-raw", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope(interval=.05) as scope:
        result = prepare(args.out, args.restore_raw)
    result |= {"scope": scope.report(), "main": usage.process()}
    with (args.out / "peak_input.json").open("x") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
