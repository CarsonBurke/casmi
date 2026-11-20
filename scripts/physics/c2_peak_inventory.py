"""Count physically stored peaks and both c2 quota losses without reading peak payloads."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.receipt import file_digest
from casmi.spectra import LIBS

PACK = Path("data/aligned/wpack2/spectra.parquet")
OFFSETS = Path("data/corpus/spectra_store/peak_off.npy")
META = OFFSETS.with_name("meta.parquet")
EVAL = Path("data/eval_lists/v1/queries.parquet")
FIT = Path("data/tmp/c2rank_20261119/discriminative/fit_v1/bags.parquet")


def describe(counts):
    hist = np.bincount(counts)
    cumulative = hist.cumsum()
    return {
        "n": len(counts),
        "peaks": int(counts.sum()),
        "mean": float(counts.mean()),
        **{f"p{p}": int(np.searchsorted(cumulative, (p * len(counts) + 99) // 100))
           for p in (50, 90, 95, 99, 100)},
        **{f"over{p}": int(hist[p + 1:].sum()) for p in (64, 118, 128)},
        "at512": int(hist[512]) if len(hist) > 512 else 0,
    }


def scans(full, packed):
    if not np.array_equal(np.minimum(full, 64), packed):
        raise ValueError("Physical and wpack2 peak counts disagree")
    return describe(full) | {"packed_peaks": int(packed.sum())}


def bags(queries, offsets, rows_col):
    counts, quota118, quota64, n_scans, saturated = [], [], [], [], []
    for rows in queries[rows_col]:
        rows = rows.to_numpy()
        n = offsets[rows + 1] - offsets[rows]
        k = len(n)
        counts.append(int(n.sum()))
        quota118.append(int(np.minimum(n, min(64, 118 // k)).sum()) if k else 0)
        quota64.append(int(np.minimum(n, 64 // k).sum()) if k else 0)
        n_scans.append(k)
        saturated.append(int((n == 512).sum()))
    full = np.asarray(counts)
    summary = describe(full)
    del summary["at512"]
    return {**summary, "scan_occurrences": sum(n_scans), "saturated_scan_occurrences": sum(saturated),
            "quota118_peaks": sum(quota118), "quota64_peaks": sum(quota64),
            "lost_at_118": int((full > quota118).sum()), "lost_at_64": int((full > quota64).sum())}


def inventory():
    off = np.load(OFFSETS, mmap_mode="r")
    pack = pl.read_parquet(PACK, columns=["spec_id", "role", "n_peaks"])
    ids, roles, packed = (pack[name].to_numpy() for name in ("spec_id", "role", "n_peaks"))
    counts = off[ids + 1] - off[ids]
    splits = {}
    for name, bit in (("train", 1), ("s1", 2), ("eval", 4)):
        member = (roles & bit) > 0
        splits[name] = scans(counts[member], packed[member])
    member = (roles & 1) > 0
    metadata = pl.read_parquet(META, columns=["lib_id"])["lib_id"].to_numpy()
    train_lib = metadata[ids[member]]
    train_counts, train_packed = counts[member], packed[member]
    sources = {}
    for code in np.unique(train_lib):
        library = train_lib == code
        sources[LIBS[code]] = scans(train_counts[library], train_packed[library])

    q = pl.read_parquet(EVAL, columns=["qid", "pool", "q_spectra"])
    f = pl.read_parquet(FIT, columns=["pack_rows"])
    f = f.with_columns(scan_rows=pl.Series([ids[row.to_numpy()[:9]].tolist() for row in f["pack_rows"]],
                                          dtype=pl.List(pl.Int64)))
    result = {}
    for pool, frame in [("all", q), *[(key[0], v) for key, v in q.group_by("pool")]]:
        observed = np.unique(frame["q_spectra"].explode(empty_as_null=False).to_numpy())
        physical = off[observed + 1] - off[observed]
        result[pool] = {"scans": scans(physical, np.minimum(physical, 64)), "bags": bags(frame, off, "q_spectra")}
    return {"definitions": {"train": "wpack2 role=TRAIN", "eval": "ordered native q_spectra",
                            "fit": "signed discriminative fit_v1, first nine physical scans",
                            "counts": "nearest-rank quantiles of physical stored peaks, including empty bags"},
            "roles": splits, "train_sources": sources, "eval": result, "fit": bags(f, off, "scan_rows"),
            "inputs": {str(p): file_digest(p) for p in (PACK, OFFSETS, META, EVAL, FIT)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope(interval=.05) as scope:
        result = inventory()
    result.update(scope=scope.report(), main=usage.process())
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
