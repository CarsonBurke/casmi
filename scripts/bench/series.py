"""Freeze an outcome-blind full-peak Enveda-180 leave-series-out split."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.pack import ROLE_TRAIN
from casmi.cache import locked
from casmi.data.mirrors import Mirrors
from casmi.e2s.isomers import COCONUT, LOTUS
from scripts.bench.panel import INTACT, embargo

PANEL = "enveda-series-v1"
MIN_PEAKS = 4
TARGET_PROTONATED_PERCENT = 79
ENERGIES = [20.0, 40.0, 60.0]
N_OWNERS = 2000


def release_scans(data: Path, cross_label: np.ndarray) -> tuple[pl.DataFrame, Path]:
    raw, = (data / "raw/competition").rglob("train.parquet")
    spectra = data / "corpus/spectra.parquet"
    native = (
        pl.scan_parquet(spectra)
        .with_row_index("spectrum_row")
        .filter(
            (pl.col("lib") == "enveda-180")
            & (pl.col("domain") == "timstof")
            & pl.col("high_res")
            & (pl.col("ppm").abs() <= 20)
            & (pl.col("n_peaks") >= MIN_PEAKS)
            & pl.col("adduct").is_in(sorted(INTACT))
            & (pl.col("ce_units") == "eV")
            & (pl.col("ce").list.len() > 0)
            & pl.col("ce").list.eval(pl.element().is_in(ENERGIES).fill_null(False)).list.all()
        )
        .select("spectrum_row", "spec_id", "mol_id", "adduct", "ce", "n_peaks")
        .collect(engine="streaming")
    )
    native = native.filter(pl.Series(~cross_label[native["spectrum_row"].to_numpy()]))
    release = (
        pl.scan_parquet(raw)
        .with_row_index("spec_id")
        .filter(pl.col("ingest_lib") == "enveda-180")
        .select("spec_id", raw_peaks="num_peaks", release_ce="collision_energy_ev")
        .collect(engine="streaming")
    )
    joined = native.join(release, on="spec_id", validate="1:1")
    if len(joined) != len(native) or not joined.select(pl.col("ce").eq_missing(pl.col("release_ce")).all()).item():
        raise ValueError("corpus spec_id or collision energies disagree with the Enveda release")
    return joined.drop("release_ce"), raw


def select(owners: pl.DataFrame, count: int) -> pl.DataFrame:
    """Draw distinct scaffold and formula groups under a fixed adduct balance."""
    rows = owners.select("key", "scaffold", "formula", "protonated", "scans")
    digest = {scaffold: hashlib.sha256((PANEL + scaffold).encode()).digest()
              for scaffold in rows["scaffold"].unique()}
    order = sorted(rows.iter_rows(), key=lambda row: (digest[row[1]], hashlib.sha256(row[0].encode()).digest()))
    h = TARGET_PROTONATED_PERCENT
    rich = iter(row for row in order if 100 * row[3] >= h * row[4])
    other = iter(row for row in order if 100 * row[3] < h * row[4])
    picked: list[str] = []
    series, formulas = set(), set()
    protonated = scans = 0
    while len(picked) < count:
        primary, backup = (rich, other) if 100 * protonated <= h * scans else (other, rich)
        row = next((row for row in primary if row[1] not in series and row[2] not in formulas), None)
        if row is None:
            row = next((row for row in backup if row[1] not in series and row[2] not in formulas), None)
        if row is None:
            raise ValueError(f"Only {len(picked)} distinct series and formula representatives")
        key, scaffold, formula, n_protonated, n_scans = row
        picked.append(key)
        series.add(scaffold)
        formulas.add(formula)
        protonated += n_protonated
        scans += n_scans
    return owners.filter(pl.col("key").is_in(picked)).sort("key").with_row_index("qid")


def corpus_anchors(data: Path, paths: dict[str, Path]) -> pl.DataFrame:
    paths["corpus"] = data / "corpus/structures.parquet"
    corpus_sig = receipt.file_digest(paths["corpus"])
    paths["scaffolds"] = data / f"tmp/e2s_20261109/scaffolds_{corpus_sig['sha256'][:16]}.parquet"
    paths["anchors"] = data / "e2s/isomers/anchors/own.npy"
    anchor_receipt = paths["anchors"].with_name("manifest.json")
    if json.loads(anchor_receipt.read_text())["corpus"] != corpus_sig:
        raise ValueError("catalogue witnesses index another corpus")
    corpus = pl.read_parquet(paths["corpus"], columns=["mol_id", "key", "formula", "mass", "charge", "libs"])
    scaffolds = pl.read_parquet(paths["scaffolds"])
    corpus = corpus.join(scaffolds, on=["mol_id", "key"], validate="1:1").sort("mol_id")
    witness = np.load(paths["anchors"], mmap_mode="r")
    if len(corpus) != len(witness) or not np.array_equal(corpus["mol_id"].to_numpy(), np.arange(len(corpus))):
        raise ValueError("corpus rows do not match cached anchors")
    return corpus.with_columns(catalogue_row=pl.Series(witness))


def reference_rows(data: Path, paths: dict[str, Path]) -> tuple[pl.DataFrame, Mirrors, np.ndarray]:
    store = data / "library/spectra_store"
    mirror = Mirrors.open(store, data / "library/mirrors")
    paths["library_meta"] = store / "meta.parquet"
    reference = pl.read_parquet(paths["library_meta"], columns=["spec_id", "mol_id"])
    a, b = mirror.copy_pairs()
    lib_owner = reference["mol_id"].to_numpy()
    conflicted = mirror.group[a[lib_owner[a] != lib_owner[b]]]
    return reference, mirror, np.isin(mirror.group, conflicted)


def prior_panels(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, list[Path]]:
    old_keys, old_formulas, past = embargo(data)
    for name in ("fresh-enveda", "fresh-massbank"):
        p = data / f"bench/fresh/v1/{name}.parquet"
        previous = pl.read_parquet(p, columns=["key", "formula"])
        old_keys = pl.concat([old_keys, previous.select("key")]).unique()
        old_formulas = pl.concat([old_formulas, previous.select("formula")]).unique()
        past.append(p)
    return old_keys, old_formulas, past


def c2_fit_rows(data: Path) -> pl.DataFrame:
    """The writer pack's spec_id is a physical corpus-store row."""
    return (
        pl.read_parquet(data / "aligned/wpack2/spectra.parquet", columns=["spec_id", "role"])
        .filter((pl.col("role") & ROLE_TRAIN) > 0)
        .select(pl.col("spec_id").cast(pl.Int64).alias("spectrum_row"))
    )


def build(data: Path, out: Path, count: int) -> dict:
    paths: dict[str, Path] = {}
    corpus = corpus_anchors(data, paths)
    reference, mirror, cross_label = reference_rows(data, paths)
    scans, paths["release"] = release_scans(data, cross_label)
    if not np.array_equal(reference["spec_id"].to_numpy()[scans["spectrum_row"].to_numpy()], scans["spec_id"].to_numpy()):
        raise ValueError("serving library lacks the aligned corpus prefix")

    old_keys, old_formulas, past = prior_panels(data)
    candidates = (
        corpus.filter(
            (pl.col("libs") == pl.lit(["enveda-180"]))
            & (pl.col("catalogue_row") >= 0)
            & (pl.col("scaffold") != "")
            & (pl.col("charge") == 0)
            & pl.col("mass").is_between(100, 1500)
        )
        .join(old_keys, on="key", how="anti")
        .join(old_formulas, on="formula", how="anti")
        .join(
            scans.group_by("mol_id").agg(scans=pl.len(), protonated=(pl.col("adduct") == "[M+H]+").sum()),
            on="mol_id",
            validate="1:1",
        )
    )
    owners = select(candidates, count)
    paths["catalogue_flags"] = data / "e2s/isomers/flags.npy"
    flags = np.load(paths["catalogue_flags"], mmap_mode="r")[owners["catalogue_row"].to_numpy()]
    owners = owners.drop("charge", "libs").with_columns(np_db=pl.Series((flags & (COCONUT | LOTUS)) != 0))
    acquisitions = scans.join(owners.select("qid", "mol_id"), on="mol_id", validate="m:1").sort("qid", "spec_id")

    series = owners.select("scaffold").sort("scaffold")
    series_members = corpus.join(series, on="scaffold", how="semi")
    formulas = series_members.select("formula").unique().sort("formula")
    veto = corpus.join(formulas, on="formula", how="semi").select("mol_id", "key", "formula", "scaffold").sort("mol_id")
    recorded = reference["mol_id"].is_in(veto["mol_id"].implode()).to_numpy()
    copy_rows = np.flatnonzero(mirror.copies(np.flatnonzero(recorded)))
    reference_veto = reference[copy_rows].with_columns(spectrum_row=pl.Series(copy_rows)).sort("spectrum_row")
    c2_fit = c2_fit_rows(data)
    c2_veto = c2_fit.join(reference_veto.select("spectrum_row"), on="spectrum_row", how="semi")

    frames = {
        "queries": owners, "scans": acquisitions, "held-scaffolds": series,
        "held-formulas": formulas, "held-corpus": veto, "held-reference-scans": reference_veto,
    }
    for name, frame in frames.items():
        frame.write_parquet(out / f"{name}.parquet")
    return {
        "panel": PANEL, "query_owners": len(owners), "scans": len(acquisitions),
        "selectable": {"owners": len(candidates), "scaffolds": candidates["scaffold"].n_unique(),
                       "formulas": candidates["formula"].n_unique()},
        "protonated_share": owners["protonated"].sum() / len(acquisitions),
        "median_release_peaks": acquisitions["raw_peaks"].median(),
        "queried_np_db_owners": int(owners["np_db"].sum()),
        "series_members": len(series_members), "held_formulas": len(formulas), "held_corpus_keys": len(veto),
        "held_reference_scans": len(reference_veto), "c2_fit_scans": len(c2_fit), "c2_veto_scans": len(c2_veto),
        "sources": {name: str(path) for name, path in paths.items()},
        "outer_embargoes": {str(p): receipt.file_digest(p) for p in past if p != paths["corpus"]},
        "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.glob("*.parquet"))},
        "corpus": receipt.file_digest(paths["corpus"]),
        "copy_scope": "registered equal-peak n>=4 groups; sparse and processed closure pending",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--owners", type=int, default=N_OWNERS)
    args = parser.parse_args()
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as name:
            with usage.Scope(whole=True, interval=0.05) as scope:
                result = build(args.data.resolve(), Path(name), args.owners)
            receipt.write(Path(name) / "manifest.json", result | {"scope": scope.report()})
            Path(name).rename(out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
