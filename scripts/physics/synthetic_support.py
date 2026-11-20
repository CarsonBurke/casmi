"""Price registered synthetic acquisitions on the measured assignment training keys."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.aligned.pack import key_ids
from casmi.receipt import file_digest

PRIOR = Path("data/aligned/wpack2")
SYNTH = Path("data/aligned/synth2")
FRESH = Path("data/splits/panel_policy_fresh.parquet")


def lookup_unique(asked: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """One streamed key pass. Pick no prior row where exact-key identity is ambiguous."""
    index = np.full(len(asked), -1, np.int64)
    count = np.zeros(len(asked), np.int64)
    for start in range(0, len(prior), 1 << 19):
        rows = prior[start:start + (1 << 19)]
        at = np.searchsorted(asked, rows).clip(max=len(asked) - 1)
        hit = rows == asked[at]
        np.add.at(count, at[hit], 1)
        index[at[hit]] = np.flatnonzero(hit) + start
    index[count != 1] = -1
    return index


def compatible(a, b, ce1, ce2, p1, p2):
    """Per quartet whether the selected prior structures have matched simulated acquisition conditions."""
    ce1, ce2 = np.sort(ce1, axis=-1), np.sort(ce2, axis=-1)
    known1, known2 = np.isfinite(ce1), np.isfinite(ce2)
    both = known1[:, :, None, :] & known2[:, None, :, :]
    count = both.sum(axis=-1)
    same_layout = (known1[:, :, None, :] == known2[:, None, :, :]).all(axis=-1)
    distance = np.where(both, abs(ce1[:, :, None, :] - ce2[:, None, :, :]), 0).max(axis=-1)
    valid = ((a[:, :, None] == b[:, None, :]) & p1[:, :, None] & p2[:, None, :]
             & same_layout & (distance <= 2.))
    return (valid & (count > 0)).any(axis=(1, 2)), (valid & (count == 0)).any(axis=(1, 2))


def run(pairs_path, out):
    fresh = pl.read_parquet(FRESH, columns=["formula"])["formula"].drop_nulls().unique().implode()
    train = pl.read_parquet(pairs_path).filter((pl.col("split") == "train") & ~pl.col("formula").is_in(fresh))
    keys = tuple(key_ids(train[k]) for k in ("key1", "key2"))
    asked = np.unique(np.concatenate(keys))
    index = lookup_unique(asked, np.load(PRIOR / "prior_key.npy", mmap_mode="r"))
    x, y = (index[np.searchsorted(asked, k)] for k in keys)
    hit = (x >= 0) & (y >= 0)
    adduct, energies, present = (np.load(SYNTH / f"{name}.npy", mmap_mode="r")
                                  for name in ("cond_adduct", "cond_energies", "present"))
    known, unknown = compatible(adduct[x[hit]], adduct[y[hit]], energies[x[hit]], energies[y[hit]],
                                present[x[hit]], present[y[hit]])
    status = np.full(len(train), "missing prior", dtype="<U24")
    status[hit] = np.where(known, "known matched CE", np.where(unknown, "unrecorded matched CE", "no matched condition"))
    table = train.select("group", "formula", "m1", "m2", "lib").with_columns(
        s1_prior=pl.Series(x), s2_prior=pl.Series(y), status=pl.Series(status))
    table.write_parquet(out / "pairs.parquet")
    report = table.group_by("status").agg(pairs=pl.len(), groups=pl.col("group").n_unique()).sort("status")
    report.write_csv(out / "summary.tsv", separator="\t")
    return {"status": report.to_dicts(),
            "bindings": {str(p): file_digest(p) for p in (pairs_path, FRESH, PRIOR / "index.json", SYNTH / "build.json")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        report = run(args.pairs, args.out)
    report.update(scope=scope.report(), main=usage.process())
    (args.out / "usage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
