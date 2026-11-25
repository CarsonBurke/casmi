"""Build the resident Spec2FP fit tensors from signed, existing acquisition and structure stores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MORGAN_BITS, morgan_cache
from casmi.compile_cache import grant
from casmi.inverse.fingerprint import FP_DIM, fp_cache
from casmi.spec2fp.fingerprints import BITS, add_csr, extra_cache
from scripts.analog_ctx.coverage import checked
from scripts.spec2fp.population import ANNOTATED, GUARD, KEY_ARCHIVE

PEAKS = 64
SCANS_PER_OWNER = 3
STRATA = ("public_np", "public_other", "e180")
CONTRAST = Path("tmp/analog_ctx_20261124/training-refs")


def stamp(path: Path) -> dict:
    s = path.stat()
    return {"bytes": s.st_size, "mtime_ns": s.st_mtime_ns, "ctime_ns": s.st_ctime_ns}


def select_scans(fit: pl.DataFrame) -> pl.DataFrame:
    """Select real acquisitions independently per owner and sampling stratum."""
    return (fit.filter(pl.col("n_peaks") > 0)
            .with_columns(pl.col("spec_row").hash(seed=20261124).alias("sample_order"))
            .sort("stratum", "mol_id", "sample_order")
            .group_by("stratum", "mol_id", maintain_order=True).head(SCANS_PER_OWNER)
            .drop("sample_order"))


def save_peaks(pack: Path, rows: np.ndarray, out: Path) -> None:
    def load(name):
        return np.load(pack / f"{name}.npy", mmap_mode="r")

    offsets = load("peak_off")
    source_mz, source_weight, source_fragment, source_n = (load(n) for n in ("p_mz", "p_w", "p_alt", "p_n"))
    shapes = {"mz": (np.float32, ()), "weight": (np.float16, ()),
              "fragment": (np.uint8, (source_fragment.shape[-1],)), "flags": (np.uint8, ())}
    arrays = {name: np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype,
                                              shape=(len(rows), PEAKS, *extra))
              for name, (dtype, extra) in shapes.items()}
    # Read in physical storage order to give sorted CSR reads and bounded temporary arrays.
    order = np.argsort(rows)
    for lo in range(0, len(order), 4096):
        where = order[lo:lo + 4096]
        row = rows[where]
        start, end = offsets[row], offsets[row + 1]
        indices = np.minimum(start[:, None] + np.arange(128), end[:, None] - 1)
        valid = np.arange(128) < (end - start)[:, None]
        weight = source_weight[indices]
        keep = np.argsort(np.where(valid, -weight, np.inf), axis=1, kind="stable")[:, :PEAKS]
        peak = np.take_along_axis(indices, keep, axis=1)
        valid = np.take_along_axis(valid, keep, axis=1)
        annotated = valid & (source_n[peak] > 0)
        arrays["mz"][where] = np.where(valid, source_mz[peak], 0)
        arrays["weight"][where] = np.where(valid, source_weight[peak], 0).astype(np.float16)
        arrays["fragment"][where] = np.where(annotated[..., None], source_fragment[peak, 0], 0)
        arrays["flags"][where] = valid.astype(np.uint8) + annotated.astype(np.uint8)
    for arr in arrays.values():
        arr.flush()
    ce = load("s_ce")[rows]
    ce_valid = np.isfinite(ce)
    mean_ce = np.where(ce_valid, ce, 0).sum(1) / ce_valid.sum(1).clip(1)
    np.save(out / "ce.npy", mean_ce.astype(np.float16), allow_pickle=False)
    np.save(out / "precursor.npy", load("s_pmz")[rows], allow_pickle=False)
    np.save(out / "adduct.npy", load("s_adduct")[rows], allow_pickle=False)


def build_fingerprints(data: Path, fit_owners: pl.DataFrame, decoys: pl.Series, workers: int) -> np.ndarray:
    smiles = pl.concat([fit_owners["smiles"], decoys])
    bits = np.zeros((len(smiles), BITS // 8), dtype=np.uint8)
    fp_dir = data / "corpus/fp"
    corpus_idx = np.load(fp_dir / "idx.npy", mmap_mode="r")
    corpus_off = np.load(fp_dir / "off.npy", mmap_mode="r")
    add_csr(bits[:len(fit_owners)], 0, fit_owners["mol_id"].to_numpy(), corpus_idx, corpus_off)
    canonical = fp_cache()
    negatives = canonical.rows(decoys, workers=workers)
    idx, _, offsets = canonical.arrays()
    add_csr(bits[len(fit_owners):], 0, negatives, idx, offsets)
    for start, cache in ((FP_DIM, morgan_cache()), (FP_DIM + MORGAN_BITS, extra_cache())):
        rows = cache.rows(smiles, workers=workers)
        idx, _, offsets = cache.arrays()
        add_csr(bits, start, rows, idx, offsets)
    if not (bits[:, :FP_DIM // 8] != 0).any(1).all():
        raise ValueError("an admitted structure has an empty base fingerprint")
    return bits


def contrast_lists(data: Path, groups: pl.DataFrame, guard: dict, pop: dict) -> tuple[pl.DataFrame, dict, int]:
    prior = data / CONTRAST
    info_path = prior / "training-refs.json"
    info = json.loads(info_path.read_text())
    if info["guard"] != pop["extra_embargo"]:
        raise ValueError("contrastive lists and fit population use different joint embargoes")
    locators = pl.read_parquet(checked(prior / "queries.parquet", info["outputs"]["queries.parquet"]))
    candidates = pl.read_parquet(checked(prior / "candidates.parquet", info["outputs"]["candidates.parquet"]))
    key_path = checked(data / KEY_ARCHIVE, guard["inputs"][KEY_ARCHIVE])
    owners = pl.read_parquet(key_path, columns=["mol_id", "metric_key", "formula"])
    certified = (locators.join(owners, on="mol_id", suffix="_corpus")
                 .filter((pl.col("metric_key") == pl.col("metric_key_corpus"))
                         & (pl.col("formula") == pl.col("formula_corpus"))))
    if len(certified) != len(locators):
        raise ValueError("contrastive list owner has a different certified key or formula")
    used = (groups.filter(pl.col("stratum") != "e180").join(
        certified.select("mol_id", "qid", "formula", "metric_key"), on="mol_id", validate="1:1")
        .rename({"formula": "truth_formula", "metric_key": "truth_key"}))
    rows = candidates.join(used, on="qid", validate="m:1")
    outer_path = checked(data / GUARD / "outer-keys.parquet", guard["outputs"]["outer-keys.parquet"])
    held = pl.read_parquet(outer_path)["metric_key"]
    excluded_path = checked(data / GUARD / "synthetic-excluded-keys.parquet",
                            guard["outputs"]["synthetic-excluded-keys.parquet"])
    excluded = pl.read_parquet(excluded_path)["metric_key"]
    critical = (rows["metric_key"].is_null() | rows["metric_key"].is_in(held.implode())
                | rows["formula"].ne(rows["truth_formula"]) | ((rows["slot"] == 0) !=
                                                              (rows["metric_key"] == rows["truth_key"])))
    if critical.any():
        raise ValueError("the retained contrastive lists violate a signed key, formula or role")
    selection = np.load(checked(data / GUARD / "selection-scans.npy", guard["outputs"]["selection-scans.npy"]))
    meta = checked(data / "corpus/spectra_store/meta.parquet",
                   guard["inputs"]["corpus/spectra_store/meta.parquet"])
    selection_owner = pl.read_parquet(meta, columns=["mol_id"])["mol_id"].gather(selection).to_numpy()
    selection_keys = owners["metric_key"].gather(np.unique(selection_owner))
    banned = (rows["slot"] > 0) & (rows["metric_key"].is_in(excluded.implode())
                                  | rows["metric_key"].is_in(selection_keys.implode()))
    rows = rows.filter(~banned)
    # Slots refer to native training-only decoys. Compact holes independently of roster order.
    lists = (rows.sort("group", "slot").group_by("group", maintain_order=True)
             .agg("owner", "slot", "smiles")
             .filter((pl.col("slot").list.first() == 0) & (pl.col("slot").list.len() >= 4)))
    if lists.is_empty() or lists["slot"].list.len().max() > 16:
        raise ValueError("invalid size for a served-composition contrastive list")
    return lists, receipt.file_digest(info_path), int(banned.sum())


def build(data: Path, population: Path, out: Path, workers: int) -> dict:
    source = population / "population.json"
    pop = json.loads(source.read_text())
    guard = json.loads(checked(data / GUARD / "manifest.json", pop["guard"]).read_text())
    fit = pl.read_parquet(checked(population / "fit.parquet", pop["outputs"]["fit.parquet"]))
    archive = data / ANNOTATED
    for field, expected in pop["writer_pack"]["arrays"].items():
        if stamp(archive / f"{field}.npy") != expected:
            raise ValueError(f"the signed archive array {field} changed")
    retained = select_scans(fit)
    del fit
    owner_map = retained.select("mol_id", "pack_mol").unique().sort("mol_id").with_row_index("owner")
    structures = pl.read_parquet(data / "corpus/structures.parquet", columns=["mol_id", "smiles"])
    digest_structure = receipt.file_digest(data / "corpus/structures.parquet")
    owners = owner_map.join(structures, on="mol_id", validate="1:1", maintain_order="left")
    if len(owners) != owners["mol_id"].n_unique() or len(owners) != len(owner_map):
        raise ValueError("the fit fingerprint owner table is ambiguous")
    grouped = (retained.group_by("stratum", "mol_id", maintain_order=True).agg("pack_row", "spec_row")
               .join(owners.select("mol_id", "owner"), on="mol_id", validate="m:1", maintain_order="left")
               .with_row_index("group"))
    counts = grouped["pack_row"].list.len().to_numpy()
    starts = np.cumsum(counts, dtype=np.int64) - counts
    for name, array in {"group_start": starts.astype(np.int32), "group_count": counts.astype(np.int8),
                        "group_owner": grouped["owner"].to_numpy().astype(np.int32),
                        "formula": np.load(archive / "m_formula.npy", mmap_mode="r")[owners["pack_mol"].to_numpy()]}.items():
        np.save(out / f"{name}.npy", array, allow_pickle=False)
    lists, contrast_binding, removed = contrast_lists(data, grouped, guard, pop)
    negative_smiles = lists["smiles"].list.slice(1).explode().unique(maintain_order=True)
    negatives = {drawing: len(owners) + i for i, drawing in enumerate(negative_smiles)}
    contrast = np.full((len(lists), 16), -1, dtype=np.int32)
    for i, (owner_rows, drawings) in enumerate(lists.select("owner", "smiles").iter_rows()):
        contrast[i, 0] = owner_rows[0]
        contrast[i, 1:len(drawings)] = [negatives[drawing] for drawing in drawings[1:]]
    np.save(out / "contrast_target.npy", contrast, allow_pickle=False)
    np.save(out / "contrast_group.npy", lists["group"].to_numpy().astype(np.int32), allow_pickle=False)
    print(f"{len(owners):,} owners, {len(retained):,} scans, {len(lists):,} hard-negative lists", flush=True)
    np.save(out / "fingerprint.npy", build_fingerprints(data, owners, negative_smiles, workers), allow_pickle=False)
    packed_rows = grouped["pack_row"].explode().to_numpy()
    save_peaks(archive, packed_rows, out)
    grouped.drop("pack_row").write_parquet(out / "groups.parquet")
    return {"format": 1, "population": receipt.file_digest(source), "contrast_lists": contrast_binding,
            "corpus_structures": digest_structure, "peaks": PEAKS, "bits": BITS, "owners": len(owners),
            "scans": len(packed_rows), "negative_drawings": len(negative_smiles), "contrast_rows": len(lists),
            "removed_contrast_candidates": removed, "strata": {s: grouped.filter(pl.col("stratum") == s)["group"].len() for s in STRATA},
            "sources": receipt.source_digests(),
            "outputs": {p.name: receipt.file_digest(p) for p in out.iterdir()}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--population", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".fit-pack-") as scratch:
        stage = Path(scratch) / "pack"
        stage.mkdir()
        with usage.Scope() as scope:
            result = build(args.data.resolve(), args.population, stage, grant())
        result["usage"] = scope.report()
        receipt.write(stage / "pack.json", result)
        stage.rename(args.out)
    print(json.dumps({k: v for k, v in result.items() if k not in ("outputs", "sources")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
