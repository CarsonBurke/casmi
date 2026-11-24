"""Bind measured fit rows and build a disjoint, mass-ordered natural-product catalogue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import metric_keys
from casmi.compile_cache import grant
from casmi.data.held_panels import CLEAN_SERIES, PANELS, SERIES, exclusion
from casmi.data.mirrors import copies_in
from casmi.e2s.isomers import COCONUT, LOTUS, IsomerStore
from casmi.forward.refit import selection_copy_mask
from casmi.spectra import SpectrumStore
from scripts.bench.refit_inverse import AUDIT, CORPUS_KEYS_SHA, bound

NP500 = Path("tmp/verifier_20261122/np500/query_list.parquet")
NOVEL = Path("aligned/holdouts/novel_z.parquet")
NOVEL_SHA = "0dd228c5a627d31e4a41eba951837e7188504938d6cd03b67b58c9f9d3d1f0c6"
H1 = Path("splits/panel_policy_fresh.parquet")
H1_READ = Path("tmp/lead/h1e2e/truth.parquet")
DEV = Path("splits/queries.parquet")
CATALOGUE = Path("e2s/isomers")
CORE_FEATURES = Path("tmp/aligned_20261116/agents/novel-eval/realc3_features.parquet")
CORE_STORE = Path("decoys/reach/splits/cuts")
GUARD_FORMAT = 2


def keyed(drawings: pl.Series, workers: int) -> pl.Series:
    return pl.Series("metric_key", np.char.decode(metric_keys(drawings, workers), "ascii"))


def protected_drawings(path: Path, drawing: str, expected: int, workers: int) -> pl.DataFrame:
    rows = pl.read_parquet(path, columns=["key", drawing]).unique().rename({drawing: "smiles"})
    if rows["key"].n_unique() != expected or rows["smiles"].null_count():
        raise ValueError(f"{path}: unexpected held-out identity population")
    rows = rows.with_columns(keyed(rows["smiles"], workers))
    if (rows["metric_key"] == "").any():
        raise ValueError(f"{path}: an outer truth has no metric key")
    return rows


def key_union(*columns: pl.Series) -> pl.Series:
    keys = pl.concat([c.rename("metric_key") for c in columns]).drop_nulls()
    return keys.filter(keys != "").unique().sort()


def outer_acquisitions(data: Path, meta: pl.DataFrame, held: np.ndarray) -> tuple[np.ndarray, dict]:
    """Close held corpus owners and independent H1 acquisitions over registered mirror edges."""
    h1 = pl.read_parquet(data / H1, columns=["mz", "intensity", "precursor_mz", "mode"])
    sizes = h1["mz"].list.len().to_numpy()
    if not np.array_equal(sizes, h1["intensity"].list.len().to_numpy()):
        raise ValueError("H1 m/z and intensity arrays disagree")
    library = SpectrumStore(data / "library/spectra_store")
    external = copies_in(library, h1["mz"].explode(empty_as_null=False).to_numpy(),
                         h1["intensity"].explode(empty_as_null=False).to_numpy(),
                         np.r_[0, np.cumsum(sizes)], h1["precursor_mz"].to_numpy(), h1["mode"].to_numpy(), n_min=1)
    mask, report = selection_copy_mask(data, meta, np.union1d(np.flatnonzero(held), external))
    return mask, report | {"h1_direct_copies": len(external), "additional_corpus_scans": int((mask & ~held).sum())}


def fit_population(data: Path, out: Path, workers: int) -> dict:
    raw_corpus = data / "corpus/structures.parquet"
    archive = bound(data / AUDIT / "corrected_corpus_metric_keys.parquet", CORPUS_KEYS_SHA)
    corpus = pl.read_parquet(archive)
    source = pl.read_parquet(raw_corpus, columns=["mol_id", "smiles", "key", "formula"])
    if not source.equals(corpus.select(source.columns)) or not np.array_equal(corpus["mol_id"], np.arange(len(corpus))):
        raise ValueError("the measured key audit belongs to a different physical corpus")

    panels = {"np500": protected_drawings(data / NP500, "smiles", 500, workers),
              "dev": protected_drawings(data / DEV, "smiles", 2750, workers),
              "h1": protected_drawings(data / H1, "drawing", 156, workers)}
    h1_read = pl.read_parquet(data / H1_READ, columns=["key"])
    if h1_read["key"].n_unique() != 154 or not h1_read["key"].is_in(panels["h1"]["key"].implode()).all():
        raise ValueError("the H1 served read differs from the protected release")
    novel = pl.read_parquet(bound(data / NOVEL, NOVEL_SHA), columns=["key", "kind", "mol_id"])
    z_truth = novel.filter(pl.col("kind").is_in(["structure", "twin"]))
    z_owners = corpus.join(z_truth, on=["mol_id", "key"], validate="m:1")
    if z_owners.height != z_truth.height or z_owners["metric_key"].null_count():
        raise ValueError("novel-z measured owners differ from the metric-key audit")

    registry = exclusion(CLEAN_SERIES, corpus=data / "corpus", bench=data / "bench")
    r_owners = corpus.filter(pl.col("key").is_in(registry.keys.implode()) |
                             pl.col("mol_id").is_in(pl.Series(registry.mols).implode()))
    outer = key_union(registry.keys, r_owners["metric_key"], z_truth["key"], z_owners["metric_key"],
                      *(column for t in panels.values() for column in (t["key"], t["metric_key"])))
    extra = novel.filter(pl.col("kind").is_in(["prior_variant", "synth_near"]))["key"]
    key_union(outer, extra).to_frame().write_parquet(out / "synthetic-excluded-keys.parquet")
    outer.to_frame().write_parquet(out / "outer-keys.parquet")

    library = data / "library/structures.parquet"
    reference = pl.read_parquet(library, columns=["smiles", "key"])
    extra_drawings = reference.join(corpus.select("smiles"), on="smiles", how="anti")["smiles"].unique()
    extra_metrics = keyed(extra_drawings, workers)
    if corpus["metric_key"].null_count() or (extra_metrics == "").any():
        raise ValueError("the measured exclusion includes unresolved metric keys")
    key_union(corpus["metric_key"], extra_metrics).to_frame().write_parquet(out / "measured-keys.parquet")

    splits = data / "splits"
    old_mols = np.load(splits / "train_excluded_mols.npy")
    old_scans = np.load(splits / "train_excluded_spectra.npy")
    old_val = np.load(splits / "val_spectra.npy")
    legacy_held = corpus[old_mols.astype(np.int64)]["metric_key"]
    excluded_mols = (corpus.filter(pl.col("metric_key").is_in(key_union(outer, legacy_held).implode()) |
                                   pl.col("key").is_in(outer.implode()))["mol_id"].to_numpy())
    outer_mols = corpus.filter(pl.col("metric_key").is_in(outer.implode()) |
                               pl.col("key").is_in(outer.implode()))["mol_id"].to_numpy()

    scan_dir = data / "corpus/spectra_store"
    meta = pl.read_parquet(scan_dir / "meta.parquet", columns=["spec_id", "mol_id", "lib", "high_res", "n_peaks", "adduct_id"])
    owner = meta["mol_id"].to_numpy()
    outer_scan = registry.spectra | np.isin(owner, outer_mols)
    copied, mirror_report = outer_acquisitions(data, meta, outer_scan)
    eligible = (meta["high_res"] & (meta["n_peaks"] >= 2) & (meta["adduct_id"] >= 0)).to_numpy()
    fit = eligible & ~copied & ~np.isin(owner, excluded_mols)
    fit[old_scans] = False
    select = old_val[eligible[old_val] & ~copied[old_val]]
    fit_rows = np.flatnonzero(fit)
    fit_owners = np.unique(owner[fit_rows])
    if not len(select) or not len(fit_rows) or np.isin(owner[select], fit_owners).any():
        raise ValueError("empty or overlapping fit/selection populations")
    for name, rows in (("fit-scans", fit_rows), ("selection-scans", select), ("held-owners", excluded_mols)):
        np.save(out / f"{name}.npy", rows, allow_pickle=False)

    anchor_dir = data / CATALOGUE / "anchors"
    anchor_meta = json.loads((anchor_dir / "manifest.json").read_text())
    catalogue_meta = json.loads((anchor_dir.parent / "meta.json").read_text())
    if anchor_meta["corpus"] != receipt.file_digest(raw_corpus) or anchor_meta["build"] != catalogue_meta["build"]:
        raise ValueError("catalogue membership addresses another corpus or catalogue")
    own = np.load(anchor_dir / "own.npy", mmap_mode="r")
    flags = np.load(anchor_dir.parent / "flags.npy", mmap_mode="r")
    members = (own >= 0) & ((flags[own] & (COCONUT | LOTUS)) != 0)
    ce = np.load(scan_dir / "ce.npy", mmap_mode="r")
    report = (meta[fit_rows].select("mol_id", "lib", "n_peaks")
              .with_columns(np_member=pl.Series(members[owner[fit_rows]]),
                            ce_count=pl.Series(np.isfinite(ce[fit_rows]).sum(axis=1)))
              .group_by("lib", "np_member").agg(
                  scans=pl.len(), owners=pl.col("mol_id").n_unique(),
                  peaks_median=pl.col("n_peaks").median(), at_most_32=(pl.col("n_peaks") <= 32).mean(),
                  ce_missing=(pl.col("ce_count") == 0).mean(), ce_stepped=(pl.col("ce_count") > 1).mean())
              .sort("lib", "np_member"))
    report.write_parquet(out / "exposure.parquet")

    return {"fit_scans": len(fit_rows), "fit_owners": len(fit_owners), "selection_scans": len(select),
            "np_fit_scans": int(members[owner[fit_rows]].sum()), "np_fit_owners": int(members[fit_owners].sum()),
            "held_owners": len(excluded_mols), "guard_scan_rows": int(copied.sum()), "outer_mirrors": mirror_report,
            "outer_keys": len(outer), "library_extra_drawings": len(extra_drawings),
            "panels": {name: {"metric_keys": t["metric_key"].n_unique(),
                               "legacy_key_differs": int((t["key"] != t["metric_key"]).sum()),
                               "corpus_owners": corpus.filter(pl.col("metric_key").is_in(t["metric_key"].implode())).height}
                       for name, t in panels.items()},
            "inputs": {str(p.relative_to(data)): receipt.file_digest(p) for p in
                       (raw_corpus, archive, data / NP500, data / DEV, data / H1, data / H1_READ, data / NOVEL,
                        library, scan_dir / "meta.parquet", scan_dir / "ce.npy", anchor_dir / "own.npy",
                        *(splits / f for f in ("train_excluded_mols.npy", "train_excluded_spectra.npy", "val_spectra.npy")))}}


def novel_series(data: Path, candidates: pl.DataFrame) -> tuple[pl.Series, int, list[Path]]:
    """Return keys carrying a held truth's half-molecule single-cut core or lacking a cut record."""
    novel = pl.read_parquet(bound(data / NOVEL, NOVEL_SHA))
    clean = novel.filter((pl.col("kind") == "structure") & (pl.col("cell") == "z") & ~pl.col("series_train"))
    features = pl.read_parquet(data / CORE_FEATURES, columns=["mol_id", "cores"]).with_columns(pl.col("mol_id").cast(pl.Int64))
    features = clean.select("mol_id").join(features, on="mol_id", how="left", validate="1:1")
    if features["cores"].null_count():
        raise ValueError("clean-z half-core index is incomplete")
    wanted = features["cores"].explode(empty_as_null=False).drop_nulls().unique()
    paths = sorted((data / CORE_STORE).glob("cuts_*.parquet"))
    if not paths:
        raise ValueError("the registered single-cut store is unavailable")
    cuts = (pl.scan_parquet(paths).select("smiles", "key", "core")
            .join(candidates.select("smiles").lazy(), on="smiles", how="semi")
            .select("smiles", known=pl.col("key").is_not_null(),
                    held=pl.col("core").list.eval(pl.element().is_in(wanted.implode())).list.any())
            .group_by("smiles").agg(pl.col("known").all(), pl.col("held").any()).collect(engine="streaming"))
    joined = candidates.select("metric_key", "smiles").join(cuts, on="smiles", how="left", validate="m:1")
    unknown = ~pl.col("known").fill_null(False)
    return joined.filter(unknown | pl.col("held"))["metric_key"].unique(), joined.filter(unknown).height, paths


def catalogue_population(data: Path, guard: Path, out: Path, workers: int) -> dict:
    from casmi.cache import CACHE, cached_values
    from scripts.bench.refit_rank_data import structure_chunk

    files = ("synthetic-excluded-keys.parquet", "measured-keys.parquet")
    manifest = json.loads((guard / "manifest.json").read_text())
    if manifest["format"] != GUARD_FORMAT:
        raise ValueError("the catalogue needs the current audited guard format")
    for name in (NP500, DEV, H1, H1_READ, NOVEL, Path("corpus/structures.parquet"), Path("library/structures.parquet")):
        if manifest["inputs"][str(name)] != receipt.file_digest(data / name):
            raise ValueError(f"{name}: changed after the audited guard was built")
    for f in files:
        if manifest["outputs"][f] != receipt.file_digest(guard / f):
            raise ValueError(f"{guard / f}: changed after the audited guard was built")
    protected, measured = (pl.read_parquet(guard / f)["metric_key"] for f in files)
    store = IsomerStore.open(data / CATALOGUE, unmasked=True)
    rows = store.strata_rows[store.strata_start[0]:store.strata_start[1]]
    keys = np.char.decode(store.metric_keys(rows, workers), "ascii")
    groups = store.group_of(rows)
    frame = pl.DataFrame({"isomer_row": rows, "neutral_mass": store.group_mass[groups],
                          "flags": store.flags[rows], "metric_key": keys})
    if not ((frame["flags"] & (COCONUT | LOTUS)) != 0).all():
        raise ValueError("catalogue NP stratum contains another source class")
    keyed_rows = frame.filter(pl.col("metric_key") != "")
    safe = keyed_rows.filter(~pl.col("metric_key").is_in(protected.implode()) &
                             ~pl.col("metric_key").is_in(measured.implode()))
    safe = safe.with_columns(smiles=pl.Series(store.smiles(safe["isomer_row"].to_numpy())))
    path, sha = PANELS[SERIES].scaffolds[0]
    source = bound(data / "bench" / path.relative_to(path.parents[2]), sha)
    scaffolds = pl.read_parquet(source)["scaffold"]
    fields = cached_values(data / "cache" / CACHE.name / "murcko_stereo_free_v1", safe["smiles"].to_list(), structure_chunk,
                           {"parsed_scaffold": pl.String, "parsed_hill": pl.String}, workers)
    checked = safe.join(fields, on="smiles", validate="m:1")
    blocked = checked.filter(pl.col("parsed_scaffold").is_null() | pl.col("parsed_hill").is_null() |
                             pl.col("parsed_scaffold").is_in(scaffolds.implode()))["metric_key"].unique()
    series, missing_cuts, cut_parts = novel_series(data, checked)
    removed = key_union(blocked, series)
    pool = (checked.filter(~pl.col("metric_key").is_in(removed.implode()))
            .drop("parsed_scaffold").rename({"parsed_hill": "formula"}).sort("isomer_row")
            .unique("metric_key", keep="first").sort("neutral_mass", "isomer_row"))
    if pool.is_empty() or pool["formula"].null_count():
        raise ValueError("the candidate index has empty support or unresolved formulas")
    pool.write_parquet(out / "np-catalogue.parquet")
    np.save(out / "neutral-mass.npy", pool["neutral_mass"].to_numpy(), allow_pickle=False)
    return {"catalogue": store.meta["build"], "np_representatives": len(frame), "key_failures": len(frame) - len(keyed_rows),
            "held_rows": int(keyed_rows["metric_key"].is_in(protected.implode()).sum()),
            "measured_rows": int(keyed_rows["metric_key"].is_in(measured.implode()).sum()),
            "after_keys": len(safe), "scaffold_excluded_keys": len(blocked),
            "clean_z_series_or_unknown_keys": len(series), "missing_cut_rows": missing_cuts,
            "pool": len(pool), "inputs": {"guard": receipt.file_digest(guard / "manifest.json"),
                                           "scaffolds": receipt.file_digest(source),
                                           "clean_z_cores": receipt.file_digest(data / CORE_FEATURES),
                                           "cut_parts": {p.name: receipt.file_digest(p) for p in cut_parts}}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--guard", type=Path, help="build catalogue using this audited fit guard")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as tmp:
        staged = Path(tmp)
        if args.guard is None:
            report = fit_population(args.data, staged, grant())
        else:
            report = catalogue_population(args.data, args.guard, staged, grant())
        report.update(format=GUARD_FORMAT, source=receipt.source_digests(), usage=scope.report(),
                      outputs={f.name: receipt.file_digest(f) for f in sorted(staged.iterdir())})
        receipt.write(staged / "manifest.json", report)
        staged.rename(args.out)
    print(json.dumps({k: v for k, v in report.items() if k not in {"inputs", "outputs", "source"}}, indent=2))


if __name__ == "__main__":
    main()
