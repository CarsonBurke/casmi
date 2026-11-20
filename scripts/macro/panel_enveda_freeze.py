"""Freeze the Enveda-180 Zenodo unexposed panel: identities and spectra only, no model output.

Starting point is Astra's physically verified unexposed Enveda release subset (`enveda_verified.parquet`: 416 keys
with no corpus copy, c2/F0 truth-unexposed, eval-formula disjoint). This keeps spectra with a hidden-test adduct,
then applies the strict H1 rule: drop any key or neutral formula used as a development truth (Astra's
`screen_source_general` dev lists, plus the `data/one/harness/s2_window` decision harness, which that screener
does not read). Catalogue membership is read alias-complete from Astra's `enveda_database.parquet`.

Truth-unexposed is not negative-unexposed: many keys were wrong candidates in decoy, F0 and c2 tables. Each key
carries `negative_exposures`, the number of such tables it appears in as a non-truth, so readers can stratify.

The frozen file embeds the release peaks, so the panel does not depend on any spectra store. Writing refuses to
replace an existing frozen file with different content.

    PYTHONPATH=src .venv/bin/python .worktrees/macro/scripts/macro/panel_enveda_freeze.py   # CPU, ~1 min
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import polars as pl

POL = Path("data/tmp/toys_20261119/astra/challenge_f0_placement/policy")
VERIFIED = POL / "fresh_confirmation/enveda_verified.parquet"
DATABASE = POL / "fresh_confirmation/enveda_database.parquet"
SCREENER = POL / "external_sources/screen_source_general.py"
RAW = Path("data/raw/enveda180_zenodo/enveda-180-filtered.parquet")
HARNESS = Path("data/one/harness/s2_window/queries.parquet")
TEST = Path("data/raw/competition/test.parquet")
OUT = Path("data/tmp/macro_20261120/panels")
FROZEN = Path("data/splits/panel_enveda_ext_frozen.parquet")
# Tables in which a key can appear as a wrong candidate (column holding the key, optional truth flag).
NEGATIVES = {
    "data/decoys/mined.parquet": ("key", None),
    "data/decoys/hard.parquet": ("key", None),
    "data/decoys/foreign.parquet": ("key", None),
    "data/decoys/decoys.parquet": ("key", None),
    "data/e2s/kgroups_all/cands.parquet": ("key", None),
    "data/e2s/kgroups/cands.parquet": ("key", None),
    "data/aligned/c2tables/v1/kgroups5k/pairs.parquet": ("metric_key", "is_true"),
    "data/tmp/e2s_20261109/s0/gap/train_table.parquet": ("ik14", "is_true"),
}
EXPOSURE = ["in_prior", "in_c2_measured", "in_f0_measured", "used_truth", "used_formula", "used_raw_ik14"]


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def screen(rows: pl.DataFrame) -> pl.DataFrame:
    spec = importlib.util.spec_from_file_location("screen_source_general", SCREENER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = OUT
    # Lexically first spelling per key, so the screener input does not depend on row order.
    src = (rows.sort("key", "smiles").group_by("key", maintain_order=True)
           .agg(pl.col("formula", "smiles", "inchikey").first())
           .with_row_index("i")
           .select("i", source=pl.lit("Enveda180ext"), library=pl.lit("enveda-180_ext"),
                   original_key=pl.col("inchikey").str.slice(0, 14), formula="formula", drawing="smiles",
                   alternate=pl.lit(None, pl.String), panel_key="key"))
    module.run(src.drop("panel_key"), prefix="enveda_ext")
    out = pl.read_parquet(OUT / "enveda_ext_screen.parquet").join(src.select("i", "panel_key"), on="i", validate="1:1")
    assert out["key"].null_count() == 0 and (out["aliases"] == 1).all(), "unresolved or ambiguous screener keys"
    assert (out["key"] == out["panel_key"]).all(), "screener key disagrees with the verified metric key"
    return out


def negative_exposures(keys: pl.Series) -> pl.DataFrame:
    hits = []
    for path, (column, truth) in NEGATIVES.items():
        frame = pl.scan_parquet(path).filter(pl.col(column).is_in(keys.implode()))
        if truth is not None:
            frame = frame.filter(~pl.col(truth))
        hits.append(frame.select(key=pl.col(column)).unique().with_columns(table=pl.lit(path)).collect())
    return (pl.concat(hits).group_by("key").agg(negative_exposures=pl.len(), negative_tables=pl.col("table").sort()))


def main() -> None:
    vocab = pl.read_parquet(TEST, columns=["adduct"])["adduct"].unique()
    verified = pl.read_parquet(VERIFIED)
    assert verified.height == 1507 and verified["key"].n_unique() == 416
    assert not verified["any_library_or_conflicting_copy"].any()
    rows = verified.filter(pl.col("adduct").is_in(vocab.implode()))

    screened = screen(rows)
    harness = pl.read_parquet(HARNESS, columns=["key", "formula"])
    dev = screened.filter(pl.any_horizontal(EXPOSURE) | pl.col("key").is_in(harness["key"].implode())
                          | pl.col("formula").is_in(harness["formula"].implode()))
    rows = rows.filter(~pl.col("key").is_in(dev["key"].implode()) & ~pl.col("formula").is_in(dev["formula"].implode()))
    keys = rows["key"].unique().sort()

    database = pl.read_parquet(DATABASE, columns=["key", "db_present", "db_np"])
    casmi22 = pl.read_parquet("data/splits/panel_policy_fresh.parquet", columns=["key", "formula"])
    assert not rows["key"].is_in(casmi22["key"].implode()).any()
    assert not rows["formula"].is_in(casmi22["formula"].implode()).any()

    raw = (pl.read_parquet(RAW, columns=["mzs", "intensities", "pepmass", "inchikey"]).with_row_index("raw_row")
           .filter(pl.col("raw_row").is_in(rows["raw_row"].implode()))
           .select(pl.col("raw_row").cast(rows.schema["raw_row"]),
                   mz=pl.col("mzs").cast(pl.List(pl.Float64)),
                   intensity=pl.col("intensities").cast(pl.List(pl.Float64)),
                   raw_pepmass=pl.col("pepmass").cast(pl.Float64), raw_inchikey="inchikey"))
    frozen = (rows.select("key", "formula", "spec_id", "release_row", "raw_row", "adduct", "mode", "ce", "precursor_mz")
              .join(raw, on="raw_row", how="left", validate="1:1")
              .join(database, on="key", how="left", validate="m:1")
              .join(negative_exposures(keys), on="key", how="left", validate="m:1")
              .with_columns(pl.col("negative_exposures").fill_null(0), n_peaks=pl.col("mz").list.len())
              .rename({"db_present": "catalogue_member", "db_np": "np_db"})
              .sort("key", "release_row"))
    # raw_row must point at the same release record: precursor and InChIKey agree, then drop the witnesses.
    witness = rows.select("raw_row", "precursor_mz", "inchikey").join(raw, on="raw_row", validate="1:1")
    assert witness.height == rows.height and (witness["precursor_mz"] - witness["raw_pepmass"]).abs().max() < 1e-4
    assert (witness["inchikey"] == witness["raw_inchikey"]).all()
    frozen = frozen.drop("raw_pepmass", "raw_inchikey")
    assert frozen["mz"].null_count() == 0 and frozen["catalogue_member"].null_count() == 0
    assert (frozen["n_peaks"] > 0).all()

    FROZEN.parent.mkdir(exist_ok=True)
    staged = FROZEN.with_suffix(".staged.parquet")
    frozen.write_parquet(staged, statistics=False)
    if FROZEN.exists() and sha(FROZEN) != sha(staged):
        staged.unlink()
        raise SystemExit(f"{FROZEN} already frozen with different content; refusing to replace it")
    staged.replace(FROZEN)

    per_key = frozen.group_by("key").agg(pl.col("catalogue_member", "np_db", "negative_exposures").first())
    receipt = dict(
        frozen=str(FROZEN), frozen_sha256=sha(FROZEN), frozen_bytes=FROZEN.stat().st_size,
        key_list_sha256=hashlib.sha256("\n".join(keys.to_list()).encode()).hexdigest(),
        inputs={str(p): sha(p) for p in (VERIFIED, DATABASE, SCREENER, RAW, HARNESS, TEST, Path(__file__))},
        keys=len(keys), spectra=frozen.height, formulas=frozen["formula"].n_unique(),
        catalogue_member_keys=per_key["catalogue_member"].sum(), np_db_keys=per_key["np_db"].sum(),
        negative_exposed_keys=(per_key["negative_exposures"] > 0).sum(),
        negative_exposures_by_table=frozen.select("key", "negative_tables").unique("key").explode("negative_tables")
            .drop_nulls().group_by("negative_tables").len().sort("negative_tables").to_dicts(),
        test_adduct_keys=screened.height, dropped_dev_keys=dev.height,
        dropped_flags=dev.select(pl.col(EXPOSURE).sum()).to_dicts()[0],
        dropped_harness_only=dev.filter(~pl.any_horizontal(EXPOSURE)).height,
        modes=frozen.group_by("mode").agg(keys=pl.col("key").n_unique(), spectra=pl.len()).sort("mode").to_dicts(),
        adducts=frozen.group_by("adduct").len().sort("len", descending=True).to_dicts(),
        n_peaks_quartiles=frozen["n_peaks"].quantile(.25), n_peaks_median=frozen["n_peaks"].median(),
        test_n_peaks_median=pl.read_parquet(TEST, columns=["ms2_mzs"])["ms2_mzs"].list.len().median(),
        casmi22_key_or_formula_overlap=0, model_outputs_read=0)
    (OUT / "enveda_ext_freeze.json").write_text(json.dumps(receipt, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "inputs"}, indent=1, default=str))


if __name__ == "__main__":
    main()
