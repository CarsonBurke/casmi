"""Truth-free census of the six-column catalogue and archived fold-1 DB support."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from casmi.oof_folds import _build_ik14_ht, _lookup_ik14_ht
from casmi.usage import Scope, process


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _changes(a1: np.ndarray, flags: np.ndarray, npl: np.ndarray) -> dict[str, np.ndarray]:
    coconut = (flags & 2) != 0
    lotus = (flags & 4) != 0
    missing_pc = (flags & 1) == 0
    org = (a1[:, 4] | a1[:, 5]) != 0
    wrong_coconut = coconut != (a1[:, 4] != 0)
    wrong_lotus = lotus != (a1[:, 5] != 0)
    nonzero = np.isfinite(npl) & (npl != 0)
    declared = nonzero | wrong_coconut | wrong_lotus | missing_pc | org
    alt = nonzero | coconut | lotus | missing_pc | org | (a1[:, 2] != 0)
    return {
        "coconut": coconut,
        "lotus": lotus,
        "pubchem_absent": missing_pc,
        "coconut_count": a1[:, 4] != 0,
        "lotus_count": a1[:, 5] != 0,
        "coconut_delta": wrong_coconut,
        "lotus_delta": wrong_lotus,
        "np_nonzero": nonzero,
        "np_present": np.isfinite(npl),
        "organisms_nonzero": org,
        "patents_nonzero": a1[:, 2] != 0,
        "declared_delta": declared,
        "alt_delta": alt,
    }


def census() -> None:
    data = Path("data")
    index = data / "e2s/isomers"
    staged = data / "tmp/kaggle_isomers_index_20261208"
    priors = data / "cache/a1_priors_u8.npy"
    prior_stage = data / "tmp/v33_joint_stage_20261211/dataset/a1_priors_u8.npy"
    hashes = {}
    for host, stage in [(priors, prior_stage)] + [
        (index / name, staged / name) for name in ("flags.npy", "ik14.npy", "np_likeness.npy")
    ]:
        hashes[host.name] = _sha(host)
        assert host.samefile(stage) or hashes[host.name] == _sha(stage)
    print("Host and stage SHA-256", json.dumps(hashes), flush=True)

    files = data / "tmp/pretrain_slates_20261211/slates/*-f1.parquet"
    df = (
        pl.scan_parquet(files)
        .filter((pl.col("fold_id") == 1) & (pl.col("route") == "db") & (pl.col("is_c3") == 0))
        .select("owner_id", "ik14", "exact_mass", "np_likeness")
        .collect(engine="streaming")
    )
    owners = df["owner_id"].to_numpy()
    # The archive can repeat the same structure in many different bags.
    unique, inverse = np.unique(df["ik14"].to_numpy().astype("S14"), return_inverse=True)
    print("Archive rows, owners, keys", len(df), len(np.unique(owners)), len(unique), flush=True)
    ht = _build_ik14_ht(unique.view(np.uint8).reshape(-1, 14))
    ids = np.arange(1, len(unique) + 1, dtype=np.uint64)
    lookup = np.full(len(ids), -1, dtype=np.int32)
    hits = np.zeros(len(ids), dtype=np.int32)

    a1 = np.load(priors, mmap_mode="r")
    keys, flags, npl, offsets, masses = (
        np.load(index / f"{name}.npy", mmap_mode="r")
        for name in ("ik14", "flags", "np_likeness", "group_off", "group_mass")
    )
    counts = Counter()
    for start in range(0, len(keys), 1_000_000):
        s = slice(start, start + 1_000_000)
        values = _changes(a1[s], flags[s], npl[s])
        counts.update({k: int(v.sum()) for k, v in values.items()})
        positions = _lookup_ik14_ht(keys[s].view(np.uint8).reshape(-1, 14), *ht, ids)
        found = np.flatnonzero(positions)
        bins = positions[found] - 1
        np.add.at(hits, bins, 1)
        lookup[bins] = found + start
    print("Catalogue", len(keys), json.dumps(counts), flush=True)
    rows = lookup[inverse]
    single = hits[inverse] == 1
    group = np.searchsorted(offsets, rows, side="right") - 1
    matched = single & (masses[group] == df["exact_mass"].to_numpy())
    print("Unique-identity matches, exact-mass matches", single.sum(), matched.sum())
    rows = rows[matched]
    owners = owners[matched]
    features = _changes(a1[rows], flags[rows], npl[rows])
    np_archive = df["np_likeness"].to_numpy()[matched]
    features["archive_np_nonzero"] = np.isfinite(np_archive) & (np_archive != 0)
    features["archive_np_delta"] = np.nan_to_num(np_archive) != np.nan_to_num(npl[rows])
    print("Matched owners", len(np.unique(owners)))
    for name, mask in features.items():
        print(name, "rows", int(mask.sum()), "owners", len(np.unique(owners[mask])))


if __name__ == "__main__":
    with Scope() as scope:
        census()
    print("Usage", process(), scope.report())
