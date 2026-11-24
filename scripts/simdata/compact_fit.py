"""Prepare a guard-clean resident forward fit with increased NP exposure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.data.held_panels import SCAFFOLDS
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.forward.refit import ROW_ARRAYS, PreparedFit, signed
from casmi.forward.resident_data import prepare, seal
from casmi.holdout import key_digest
from scripts.simdata.prepare import GUARD_FORMAT

SEED = 20261124


def cluster_sample(owners: np.ndarray, scaffolds: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    """Keep all small cores and roughly sqrt(cluster size) from the largest clusters."""
    codes, inverse, counts = np.unique(scaffolds, return_inverse=True, return_counts=True)
    counts[codes == ""] = 1  # the absence of a ring scaffold does not define one series
    target = np.minimum(counts, np.ceil(cap * np.sqrt(counts))).astype(np.int64)
    order = np.lexsort((rng.random(len(owners)), inverse))
    ranked = inverse[order]
    starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
    rank = np.arange(len(owners)) - np.repeat(starts, np.diff(np.r_[starts, len(owners)]))
    return owners[order[(codes[ranked] == "") | (rank < target[ranked])]]


def acquisition_sample(scans: np.ndarray, owner: np.ndarray, condition: np.ndarray, max_scans: int,
                       rng: np.random.Generator) -> np.ndarray:
    """Give each distinct recorded condition its first scan before filling from replicates."""
    if not len(scans):
        return np.empty(0, np.uint32)
    order = np.lexsort((rng.random(len(scans)), condition[scans], owner[scans]))
    rows = scans[order]
    key = np.stack((owner[rows], condition[rows]), axis=1)
    repeat = np.r_[False, (key[1:] == key[:-1]).all(axis=1)]
    rows = rows[np.lexsort((rng.random(len(rows)), repeat, owner[rows]))]
    starts = np.flatnonzero(np.r_[True, np.diff(owner[rows]) != 0])
    rank = np.arange(len(rows)) - np.repeat(starts, np.diff(np.r_[starts, len(rows)]))
    return np.sort(rows[rank < max_scans]).astype(np.uint32)


def build(data: Path, base_dir: Path, guard: Path, staged: Path) -> dict:
    base = PreparedFit.open(base_dir)
    base.require_whole_source()
    if base.data.resolve() != data.resolve():
        raise ValueError("the registered compact recipe refers to another data root")
    guard_path = guard / "manifest.json"
    audited = json.loads(guard_path.read_text())
    if (audited["format"] != GUARD_FORMAT or
            audited["inputs"]["corpus/spectra_store/meta.parquet"] != base.manifest["corpus_meta"] or
            audited["inputs"]["corpus/structures.parquet"] != base.manifest["corpus_structures"]):
        raise ValueError("the joint guard addresses another physical corpus release")
    digest = audited["outputs"]
    approved_fit = np.load(signed(guard / "fit-scans.npy", digest["fit-scans.npy"]))
    approved_dev = np.load(signed(guard / "selection-scans.npy", digest["selection-scans.npy"]))
    fit_rows = np.intersect1d(base.train, approved_fit, assume_unique=True)
    selection = np.intersect1d(base.selection, approved_dev, assume_unique=True)

    scan_dir = data / "corpus/spectra_store"
    meta = pl.read_parquet(scan_dir / "meta.parquet", columns=["mol_id", "lib_id", "domain_id", "adduct_id"])
    owner = meta["mol_id"].to_numpy()
    base_fit_owners = np.unique(owner[fit_rows])
    path = data / SCAFFOLDS[0].relative_to(SCAFFOLDS[0].parents[2])
    if receipt.file_digest(path)["sha256"] != SCAFFOLDS[1]:
        raise ValueError("scaffold index differs from the registered series guard")
    structs = pl.read_parquet(path, columns=["mol_id", "key", "scaffold"]).sort("mol_id")
    if not np.array_equal(structs["mol_id"], np.arange(len(structs))):
        raise ValueError("scaffold rows do not address the corpus owners")

    iso = data / "e2s/isomers"
    own = np.load(iso / "anchors/own.npy", mmap_mode="r")
    flags = np.load(iso / "flags.npy", mmap_mode="r")
    is_np = (own >= 0) & ((flags[own] & (COCONUT | LOTUS)) != 0)
    np_owners = base_fit_owners[is_np[base_fit_owners]]
    rng = np.random.default_rng(SEED)
    np_owners = cluster_sample(np_owners, structs["scaffold"].gather(np_owners).to_numpy(), 4, rng)

    # Sample non-NP chemistry separately from e180 and the public libraries. A compound with
    # both kinds of measurement can enter the open-library pool, retaining its adduct/CE views.
    e180 = np.unique(owner[fit_rows[meta["lib_id"].to_numpy()[fit_rows] == 0]])
    other = base_fit_owners[~is_np[base_fit_owners]]
    e180 = np.intersect1d(e180, other, assume_unique=True)
    public = np.setdiff1d(other, e180, assume_unique=True)
    chosen_e180 = rng.choice(e180, min(6000, len(e180)), replace=False)
    chosen_public = rng.choice(public, min(4000, len(public)), replace=False)
    fit_owners = np.sort(np.concatenate([np_owners, chosen_e180, chosen_public]))
    fit_rows = fit_rows[np.isin(owner[fit_rows], fit_owners)]

    # Hash the full ordered CE vector including the explicit missing slots, alongside the
    # physical domain and adduct. Library name is not needed to identify a condition.
    ce = np.load(scan_dir / "ce.npy", mmap_mode="r")
    condition = (meta.select("domain_id", "adduct_id").with_columns(pl.Series("ce", ce))
                 .select(pl.struct(pl.all()).hash(seed=SEED)).to_series().to_numpy())
    train = acquisition_sample(fit_rows, owner, condition, 6, rng)
    select = acquisition_sample(selection, owner, condition, 3, rng)
    if not len(train) or not len(select) or np.isin(owner[train], owner[select]).any():
        raise ValueError("invalid balanced fit/selection populations")

    train_dir = staged / "fit"
    train_dir.mkdir()
    for name, rows in zip(ROW_ARRAYS, (train, select), strict=True):
        np.save(train_dir / name, rows, allow_pickle=False)
    held_key_path = signed(guard / "outer-keys.parquet", digest["outer-keys.parquet"])
    outer = pl.read_parquet(held_key_path)["metric_key"]
    binding = base.manifest["split_binding"] | {"simdata_guard": receipt.file_digest(guard_path),
               "simdata_outer_keys": key_digest(outer),
               "selection_owners": key_digest(structs["key"].gather(np.unique(owner[select])))}
    report = {"fit_scans": len(train), "fit_owners": len(fit_owners), "selection_scans": len(select),
              "np_scans": int(is_np[owner[train]].sum()), "np_owners": len(np_owners), "source_np_owners":
              int(is_np[base_fit_owners].sum()), "e180_owners": len(chosen_e180), "public_other_owners": len(chosen_public)}
    receipt.write(train_dir / "manifest.json", base.manifest | {"split_binding": binding, "counts": report,
                   "simdata_inputs": {"fit": receipt.file_digest(base_dir / "manifest.json"),
                                      "guard": receipt.file_digest(guard_path), "scaffolds": receipt.file_digest(path)},
                   "outputs": {name: receipt.file_digest(train_dir / name) for name in ROW_ARRAYS}})
    resident = staged / "resident"
    prepared = prepare(train_dir, resident)
    receipt.write(resident / "content-seal.json", seal(resident, prepared))
    return report | {"resident_file_bytes": sum(p.stat().st_size for p in resident.rglob("*") if p.is_file())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "guard", "out"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as tmp:
        staged = Path(tmp)
        report = build(args.data, args.base, args.guard, staged)
        report.update(scope=scope.report(), source=receipt.source_digests())
        receipt.write(staged / "manifest.json", report)
        staged.rename(args.out)
    print(json.dumps(report | {"source": None}, indent=2))


if __name__ == "__main__":
    main()
