"""Count decoder and spectral token extents for the reciprocal-isomer plan."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from casmi import usage
from casmi.data.corpus import ABOVE_PRECURSOR, MAX_PEAKS
from casmi.receipt import file_digest

from scripts.c2rank.blocker_pair_supply import AREA, PACK, REGISTRY
from scripts.c2rank.discriminative_read import LISTS, from_bank, listed

OFFSETS = Path("data/corpus/spectra_store/peak_off.npy")
META = OFFSETS.with_name("meta.parquet")
RAW = Path("data/raw/competition/train.parquet")
OUT = AREA / "protected_blocker_peak_extent.json"
PERCENTILES = (0, .1, .25, .5, .75, .9, .95, .99, 1)


def dist(values):
    v = np.asarray(values)
    return {"n": len(v), "sum": int(v.sum()), "mean": float(v.mean()), "quantiles": dict(zip(
        ("min", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max"),
        np.quantile(v, PERCENTILES).tolist(), strict=True))}


def bag_extents(peak_counts, spectra):
    parts = [peak_counts[np.asarray(s[:9], dtype=np.int64)] for s in spectra]
    published = np.array([np.minimum(c, min(64, 118 // len(c))).sum() if len(c) else 0 for c in parts])
    all_peaks = np.array([c.sum() for c in parts])
    return published, all_peaks


def scaling(published, all_peaks):
    # Existing writer always keeps nine acquisition slots plus one formula token.
    cap, full = published + 10, all_peaks + 10
    return {"linear_unpadded": float(full.sum() / cap.sum()),
            "self_attention_unpadded": float(np.square(full).sum() / np.square(cap).sum()),
            "attention_length_ratios": dist_ratios(full / cap),
            "published_padded_memory_per_bag": 128,
            "uncapped_memory_tokens": dist(full)}


def dist_ratios(x):
    return dict(zip(("p50", "p95", "p99", "max"), np.quantile(x, [.5, .95, .99, 1]).tolist(), strict=True))


def lifted_ingest_cap(peaks, scans):
    """Count pre-cap peaks only where a signed selection reached the corpus cap."""
    capped = np.unique(scans[peaks[scans] == MAX_PEAKS])
    meta = pl.read_parquet(META, columns=["spec_id", "lib", "precursor_mz"])[capped]
    by_raw = {raw: (slot, lib, prec) for slot, (raw, lib, prec) in
              zip(capped.tolist(), meta.iter_rows(), strict=True)}
    raw_ids = np.array(sorted(by_raw))
    counts = peaks.copy()
    filtered = 0
    src = pq.ParquetFile(RAW)
    offset = 0
    cols = ["ingest_lib", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    for g in range(src.metadata.num_row_groups):
        end = offset + src.metadata.row_group(g).num_rows
        left, right = np.searchsorted(raw_ids, [offset, end])
        if left < right:
            expect = raw_ids[left:right]
            start = offset
            for block in src.iter_batches(row_groups=[g], columns=cols, batch_size=8192, use_threads=False):
                stop = start + block.num_rows
                local = expect[(expect >= start) & (expect < stop)]
                if len(local):
                    rows = block.take(pa.array(local - start)).to_pylist()
                    for i, obj in zip(local.tolist(), rows, strict=True):
                        scan, lib, prec = by_raw[i]
                        if obj["ingest_lib"] != lib or obj["precursor_mz"] != prec:
                            raise ValueError(f"Raw scan {i} does not bind its exact corpus metadata")
                        mz = np.asarray(obj["ms2_mzs"])
                        inten = np.asarray(obj["ms2_normalized_intensities"])
                        valid = ((inten > 0) & np.isfinite(mz) & np.isfinite(inten)
                                 & (mz > 0) & (mz <= prec + ABOVE_PRECURSOR))
                        n = int(valid.sum())
                        if n < MAX_PEAKS:
                            raise ValueError(f"Corpus cap provenance no longer matches raw scan {i}")
                        counts[scan] = n
                        filtered += 1
                start = stop
            assert start == end
        offset = end
    assert filtered == len(capped)
    return counts, filtered


def run():
    peaks = np.diff(np.load(OFFSETS, mmap_mode="r"))
    pack_rows = PACK / "spectra.parquet"
    pack = pl.read_parquet(pack_rows, columns=["n_raw_peaks", "n_peaks", "spec_id"])
    bags = pl.read_parquet(REGISTRY, columns=["role", "mol", "pack_rows", "spectra"])
    queries = pl.read_parquet(LISTS / "queries.parquet", columns=["qid", "q_spectra"]).sort("qid")
    np.testing.assert_array_equal(queries["qid"], np.arange(len(queries)))
    selected_scans = np.concatenate([bags["spectra"].explode(empty_as_null=True).drop_nulls().to_numpy(),
                                     queries["q_spectra"].explode(empty_as_null=True).drop_nulls().to_numpy()])
    full_peaks, restored = lifted_ingest_cap(peaks, selected_scans)
    train = {}
    mol_sp = np.load(PACK / "m_sp.npy", mmap_mode="r")
    spell = np.load(PACK / "sp_off.npy", mmap_mode="r")
    for role in ("fit", "control"):
        part = bags.filter(pl.col("role") == role)
        scans = part["spectra"].explode(empty_as_null=True).drop_nulls().to_numpy()
        pointers = part["pack_rows"].explode(empty_as_null=True).drop_nulls().to_numpy()
        np.testing.assert_array_equal(pack["spec_id"].to_numpy()[pointers], scans)
        raw, stored = (pack[c].to_numpy()[pointers] for c in ("n_raw_peaks", "n_peaks"))
        np.testing.assert_array_equal(raw, peaks[scans])
        np.testing.assert_array_equal(stored, np.minimum(raw, 64))
        owners = part["mol"].to_numpy()
        first = mol_sp[owners[np.diff(mol_sp)[owners] > 0]]
        lengths = np.diff(spell)[first]
        pub, stored_bag = bag_extents(peaks, part["spectra"].to_list())
        _, all_bag = bag_extents(full_peaks, part["spectra"].to_list())
        train[role] = {"registered_singleton_active_118": dist(stored), "all_stored_singleton_peaks": dist(raw),
                       "uncapped_singleton_peaks": dist(full_peaks[scans]),
                       "singleton_scaling": scaling(stored, full_peaks[scans]), "first_packed_spelling_bos_eos_tokens": dist(lengths),
                       "scans_at_corpus_ingest_cap": int((raw == MAX_PEAKS).sum()),
                       "released_active_bag_peaks": dist(pub), "all_stored_bags": dist(stored_bag), "all_peak_bags": dist(all_bag),
                       "bags_scaling": scaling(pub, all_bag)}
    h_spectra = queries["q_spectra"].to_list()
    pub, stored_bag = bag_extents(peaks, h_spectra)
    _, all_bag = bag_extents(full_peaks, h_spectra)
    h_cap = np.array([np.count_nonzero(peaks[np.asarray(s[:9], dtype=np.int64)] == MAX_PEAKS)
                      for s in h_spectra])
    rows = listed()
    sizes, numerator, denominator = [], 0, 0
    for i in (0, 1):
        selected, refs, bank = from_bank(i, rows)
        lengths = np.diff(bank.off)[refs]
        query = selected["qid"].to_numpy()
        sizes.append(lengths)
        # Cross-attention dot products scale with usable target length times spectral memory.
        numerator += int((lengths - 1) @ (all_bag[query] + 10))
        denominator += int((lengths - 1) @ (pub[query] + 10))
    return {"train": train, "historical": {"released_active_bag_peaks": dist(pub), "all_stored_bags": dist(stored_bag), "all_peak_bags": dist(all_bag),
                                           "bags_scaling": scaling(pub, all_bag),
                                           "decoder_bos_eos_tokens": dist(np.concatenate(sizes)),
                                           "cross_dot_products_unpadded": numerator / denominator,
                                           "scans_at_corpus_ingest_cap": int(h_cap.sum()),
                                           "bags_with_scan_at_corpus_ingest_cap": int((h_cap > 0).sum())},
            "published_policy": "Up to 9 known-adduct scans, first 64 peaks per scan, then floor(118 / scans) quota.",
            "uncapped_policy": "All peaks passing the registered finite, positive, precursor+2 cleaning rule in the same scans. Reconstruct lengths from exact raw rows at the stored ingest cap.",
            "raw_cap_hit_scans_reconstructed": restored,
            "inputs": {str(p): file_digest(p) for p in (OFFSETS, META, RAW, REGISTRY, pack_rows, LISTS / "queries.parquet",
                                                        PACK / "m_sp.npy", PACK / "sp_off.npy")}}


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result["usage"] = scope.report()
    with OUT.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
