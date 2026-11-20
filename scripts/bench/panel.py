"""Freeze outcome-blind development queries from the local MassBank and Enveda releases.

Run from the root checkout with its shared caches on PYTHONPATH. The receipts
bind acquisition identities and survey inputs. The raw peak tables preserve
the deposited arrays. Catalogue membership is a static check before retrieval.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import TEST_ADDUCTS, formula_mass, hill, parse_formula
from casmi.data.massbank import _records
from casmi.e2s.isomers import IsomerStore
from casmi.eval.candidates import metric_keys
from casmi.receipt import file_digest, receipt, require, write
from casmi.structure.digests import skeletons
from casmi.usage import Scope, process

SURVEY = Path("tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation")
OUTER_SPLITS = ("splits/panel_policy_fresh.parquet", "splits/panel_enveda_ext_frozen.parquet")
OLD_LISTS = ("eval_lists/v1/queries.parquet", "one/harness/s2_window/queries.parquet")
OLD_TARGETS = (
    ("e2s/ksel/queries.parquet", "mol_id"),
    ("tmp/aligned_20261116/agents/forward/k1/queries.parquet", "qid"),
)
MASS_RANGE = (100, 1500)
MAX_PPM = 20
MIN_PEAKS = 4
INTACT = {"[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+Cl]-", "[M+CH2O2-H]-"}


def embargo(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, list[Path]]:
    paths = [data / p for p in (*OUTER_SPLITS, *OLD_LISTS)]
    sources = [pl.read_parquet(p, columns=["key", "formula"]) for p in paths]
    corpus = data / "corpus/structures.parquet"
    paths.append(corpus)
    measured = pl.read_parquet(corpus, columns=["mol_id", "key", "formula"])
    for p, column in OLD_TARGETS:
        paths.append(data / p)
        ids = pl.read_parquet(data / p, columns=[column]).rename({column: "mol_id"})
        sources.append(measured.join(ids.cast({"mol_id": pl.UInt32}), on="mol_id", how="semi").drop("mol_id"))
    held = pl.concat(sources)
    keys = held.select("key").drop_nulls().unique()
    formulas = (
        held.select("formula")
        .drop_nulls()
        .unique()
        .with_columns(
            pl.col("formula").map_elements(lambda f: hill(parse_formula(f)), return_dtype=pl.String)
        )
        .unique()
    )
    return keys, formulas, paths


def eligible(rows: pl.DataFrame, keys: pl.DataFrame, formulas: pl.DataFrame) -> pl.DataFrame:
    return (
        rows.join(keys, on="key", how="anti")
        .join(formulas, on="formula", how="anti")
        .filter(
            pl.col("high_res")
            & pl.col("adduct").is_in(TEST_ADDUCTS)
            & pl.col("precursor_mz").is_finite()
            & (pl.col("precursor_mz") > 0)
            & (pl.col("n_peaks") >= MIN_PEAKS)
            & (pl.col("ppm").abs() <= MAX_PPM)
        )
        .with_columns(
            neutral_mass=pl.col("formula").map_elements(
                lambda f: formula_mass(parse_formula(f)), return_dtype=pl.Float64
            )
        )
        .filter(pl.col("neutral_mass").is_between(*MASS_RANGE))
    )


def catalogue(data: Path, structures: pl.DataFrame) -> pl.DataFrame:
    """Find positive same-formula metric-key witnesses in the catalogue or the W1 DB."""
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    structures = structures.sort("key")
    digests = skeletons(structures["smiles"].to_list(), workers=1, extend=False)
    positions, rows = [], []
    for i, (formula, digest) in enumerate(zip(structures["formula"], digests, strict=True)):
        if not digest:
            continue
        try:
            group = store.group(formula)
        except KeyError:
            continue
        hits = np.flatnonzero(store.skel[group.start : group.stop] == digest) + group.start
        positions.extend([i] * len(hits))
        rows.extend(hits.tolist())
    found = np.full(len(structures), -1, dtype=np.int64)
    if rows:
        hit = np.asarray(rows, dtype=np.int64)
        unique, inverse = np.unique(hit, return_inverse=True)
        key_at = np.searchsorted(store.key_rows, unique)
        saved = (key_at < len(store.key_rows)) & (
            store.key_rows[key_at.clip(max=len(store.key_rows) - 1)] == unique
        )
        actual = np.empty(len(unique), dtype="S14")
        actual[saved] = store.key[key_at[saved]]
        todo = store.smiles(unique[~saved])
        known = dict(metric_keys(todo, workers=1).iter_rows()) if todo else {}
        actual[~saved] = [known[s] or "" for s in todo]
        at = np.asarray(positions, dtype=np.int64)
        agrees = actual[inverse] == structures["key"].to_numpy().astype("S14")[at]
        found[at[agrees]] = store.ident[hit[agrees]]
    result = structures.with_columns(catalogue_row=pl.Series(found)).with_columns(
        catalogue_witness=pl.when(pl.col("catalogue_row") >= 0).then(pl.lit("same_formula_metric_key")),
        catalogue_ik14=pl.lit(None, pl.String),
    )
    unresolved = (
        result.filter(pl.col("catalogue_row") < 0)
        .select("key", "formula", "train_ik14s")
        .explode("train_ik14s", empty_as_null=False)
    )
    if len(unresolved):
        db = data / "db/structures.parquet"
        if db.stat().st_size != store.meta["database"]["bytes"]:
            raise ValueError("W1 DB changed size since the catalogue index was built")
        database = pl.scan_parquet(db, parallel="prefiltered")
        mass = [formula_mass(parse_formula(f)) for f in unresolved["formula"].unique()]
        # The DB is ordered by monoisotopic mass. First search the expected mass envelope to skip unrelated
        # row groups. A second pass for unresolved keys allows aliases with a formula-identical mass shift.
        matched = db_witnesses(
            database.filter(pl.col("mono").is_between(min(mass) - 0.05, max(mass) + 0.05)), unresolved
        )
        remaining = unresolved.join(matched.select("key"), on="key", how="anti")
        if len(remaining):
            matched = pl.concat([matched, db_witnesses(database, remaining)])
        result = (
            result.join(matched, on="key", how="left")
            .with_columns(
                catalogue_ik14=pl.col("ik14"),
                catalogue_witness=pl.coalesce(
                    "catalogue_witness",
                    pl.when(pl.col("ik14").is_not_null()).then(pl.lit("w1_db_metric_key")),
                ),
            )
            .drop("ik14")
        )
    return result.select("key", "catalogue_row", "catalogue_witness", "catalogue_ik14")


def db_witnesses(database: pl.LazyFrame, wanted: pl.DataFrame) -> pl.DataFrame:
    aliases = wanted["train_ik14s"].drop_nulls().unique()
    matches = (
        database.filter(pl.col("ik14").is_in(aliases.implode()))
        .select("ik14", "formula", "smiles")
        .join(wanted.lazy(), left_on=["ik14", "formula"], right_on=["train_ik14s", "formula"])
        .collect(engine="streaming")
    )
    if not len(matches):
        return pl.DataFrame(schema={"key": pl.String, "ik14": pl.String})
    exact = metric_keys(matches["smiles"].unique().to_list(), workers=1).rename({"key": "witness_key"})
    return (
        matches.join(exact, on="smiles")
        .filter(pl.col("key") == pl.col("witness_key"))
        .group_by("key")
        .agg(pl.col("ik14").min())
    )


def massbank_raw(path: Path, scans: pl.DataFrame) -> pl.DataFrame:
    """Load only the selected peak lists from the signed MSP, at native intensity scale."""
    wanted = {
        row: (accession, mz)
        for row, accession, mz in scans.select("release_row", "accession", "precursor_mz").iter_rows()
    }
    schema = {
        "release_row": pl.UInt32,
        "raw_mz": pl.List(pl.Float64),
        "raw_intensity": pl.List(pl.Float64),
        "deposit_name": pl.String,
    }
    if not wanted:
        return pl.DataFrame(schema=schema)
    rows = []
    for row, (meta, lines) in enumerate(_records(path)):
        if row not in wanted:
            continue
        accession, mz = wanted.pop(row)
        if meta["DB#"] != accession or float(meta["PrecursorMZ"]) != mz:
            raise ValueError(f"MassBank row {row} differs from registry for {accession}")
        if len(lines) != int(meta["Num Peaks"]):
            raise ValueError(f"Inconsistent peak count in {accession}")
        data = [tuple(map(float, line.split()[:2])) for line in lines]
        raw_mz, raw_intensity = zip(*data, strict=True)
        rows.append(
            {
                "release_row": row,
                "raw_mz": raw_mz,
                "raw_intensity": raw_intensity,
                "deposit_name": meta["Name"],
            }
        )
        if not wanted:
            break
    if wanted:
        raise ValueError(f"Missing {len(wanted)} registered MassBank rows")
    return pl.DataFrame(rows, schema=schema)


def massbank(data: Path, keys: pl.DataFrame, formulas: pl.DataFrame) -> tuple[pl.DataFrame, dict, list[Path]]:
    screen = data / SURVEY / "native_screened.parquet"
    additions = data / "library/spectra.parquet"
    lib = data / "library/structures.parquet"
    index = data / "e2s/isomers/meta.json"
    raw = data / "raw/massbank/MassBank_NISTformat.msp"
    corpus_path = data / "corpus/structures.parquet"
    library_receipt = data / "library/library.json"
    groups = sorted(
        (data / "library/mirrors").glob("v1_build0.005_tol0.001_icos0.99_n4_prec1.5/mz*/group.npy")
    )
    if len(groups) != 1:
        raise ValueError("Expected one matching served-library mirror ledger")
    # `native_screened` already removes c2 measured/structural-prior eligibility, any mixed-label mirror group,
    # c2 training scan groups, and old evaluation formulas. Tighten to genuinely absent corpus identities/copies.
    corpus = pl.read_parquet(corpus_path, columns=["key"])
    n_corpus = json.loads(library_receipt.read_text())["first_added_row"]
    copy = np.load(groups[0], mmap_mode="r")
    pre = (
        pl.read_parquet(screen)
        .filter(
            (pl.col("lib") == "massbank_ext")
            & pl.col("named_source")
            & ~pl.col("f0_supervision")
            & ~pl.col("old_family")
        )
        .with_columns(formula=pl.col("normalized_formula"))
    )
    rows = (
        eligible(pre, keys, formulas)
        .join(corpus, on="key", how="anti")
        .filter(pl.col("mirror_group") >= n_corpus)
    )
    if not np.array_equal(copy[rows["store_row"].to_numpy()], rows["mirror_group"].to_numpy()):
        raise ValueError("Native screen no longer indexes the served library mirror ledger")
    structures = (
        rows.select("key", "formula", "smiles", "mol_id")
        .unique("key")
        .join(pl.read_parquet(lib, columns=["mol_id", "train_ik14s"]), on="mol_id", validate="1:1")
    )
    witnesses = catalogue(data, structures)
    rows = rows.join(witnesses, on="key", validate="m:1").filter(pl.col("catalogue_witness").is_not_null())
    scans = (
        pl.scan_parquet(additions)
        .filter(pl.col("lib") == "massbank_ext")
        .select(
            "store_row", "release_row", "accession", "instrument", "ce", "ce_units", "contributor", "license"
        )
        .join(rows.select(pl.col("store_row").cast(pl.Int64)).lazy(), on="store_row", how="semi")
        .collect()
        .cast({"store_row": pl.UInt32})
    )
    rows = rows.join(scans, on="store_row", how="left", validate="1:1")
    if rows["accession"].null_count() or rows["accession"].n_unique() != len(rows):
        raise ValueError("Missing or duplicate accession in MassBank source")
    rows = rows.sort("key", "store_row").unique("mirror_group", keep="first", maintain_order=True)
    peaks = massbank_raw(raw, rows)
    return (
        rows.join(peaks, on="release_row", validate="1:1"),
        {
            "eligible_before_catalogue": len(witnesses),
            "catalogue_confirmed": rows["key"].n_unique(),
            "catalogue_unconfirmed": witnesses["catalogue_witness"].null_count(),
        },
        [screen, additions, lib, index, raw, groups[0], library_receipt],
    )


def enveda(data: Path, keys: pl.DataFrame, formulas: pl.DataFrame) -> tuple[pl.DataFrame, list[Path]]:
    physical = data / SURVEY / "enveda_verified.parquet"
    database = data / SURVEY / "enveda_database.parquet"
    raw = data / "raw/enveda180_zenodo/enveda-180-filtered.parquet"
    rows = eligible(
        pl.read_parquet(physical).filter(~pl.col("any_library_or_conflicting_copy")), keys, formulas
    )
    confirmed = pl.read_parquet(database, columns=["key", "store_row", "db_present", "inchikey14"]).filter(
        "db_present"
    )
    rows = rows.join(confirmed, on="key", validate="m:1").rename(
        {"store_row": "catalogue_row", "copy_group": "mirror_group"}
    )
    rows = rows.with_columns(
        catalogue_witness=pl.when(pl.col("catalogue_row") >= 0)
        .then(pl.lit("same_formula_metric_key"))
        .otherwise(pl.lit("survey_standard_key")),
        catalogue_ik14=pl.col("inchikey14"),
    )
    native = (
        pl.scan_parquet(raw)
        .with_row_index("raw_row")
        .filter(pl.col("raw_row").is_in(rows["raw_row"].implode()))
        .select(
            "raw_row",
            deposit_name="title",
            raw_mz=pl.col("mzs").cast(pl.List(pl.Float64)),
            raw_intensity=pl.col("intensities").cast(pl.List(pl.Float64)),
            raw_precursor=pl.col("pepmass").cast(pl.Float64),
            raw_key="inchikey",
        )
        .collect(engine="streaming")
    )
    rows = rows.join(native, on="raw_row", how="left", validate="1:1")
    precursor_matches = (rows["raw_precursor"] - rows["precursor_mz"]).abs().le(1e-8).fill_null(False)
    if not precursor_matches.all() or not rows["raw_key"].equals(rows["inchikey"]):
        raise ValueError("Enveda peak rows disagree with the registered precursor or key")
    return rows.drop("raw_precursor", "raw_key"), [physical, database, raw]


def format_manifest(rows: pl.DataFrame, panel: str) -> pl.DataFrame:
    if not rows["raw_mz"].list.len().equals(rows["raw_intensity"].list.len()):
        raise ValueError(f"Ragged peak arrays are mismatched in {panel}")
    return rows.with_columns(
        panel=pl.lit(panel),
        qid=pl.concat_str(pl.lit(panel), pl.lit(":"), "key"),
        acquisition_stratum=pl.when(pl.col("adduct").is_in(sorted(INTACT)))
        .then(pl.lit("intact"))
        .otherwise(pl.lit("loss_adduct")),
        raw_peak_count=pl.col("raw_mz").list.len(),
    ).sort("qid", "accession")


def publish(path: Path, rows: pl.DataFrame) -> dict:
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    try:
        rows.write_parquet(temporary, statistics=False)
        binding = file_digest(Path(temporary))
        try:
            os.link(temporary, path)
        except FileExistsError:
            if file_digest(path) != binding:
                raise ValueError(f"Refusing to replace a different frozen panel at {path}") from None
        return binding
    finally:
        Path(temporary).unlink()


def counts(rows: pl.DataFrame) -> dict:
    strata = (
        rows.group_by("domain", "acquisition_stratum")
        .agg(spectra=pl.len(), keys=pl.col("key").n_unique(), formulas=pl.col("formula").n_unique())
        .sort("domain", "acquisition_stratum")
    )
    return {
        "keys": rows["key"].n_unique(),
        "formulas": rows["formula"].n_unique(),
        "spectra": len(rows),
        "strata": strata.to_dicts(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with Scope(interval=0.1, whole=True) as scope:
        keys, formulas, guards = embargo(data)
        mb, flow, mb_inputs = massbank(data, keys, formulas)
        en, en_inputs = enveda(data, keys, formulas)
        # Keep the sources as separate panels. If a formula nevertheless occurs in both, assign it to MassBank.
        en = en.join(mb.select("formula").unique(), on="formula", how="anti").join(
            mb.select("key").unique(), on="key", how="anti"
        )
        outputs = {}
        for name, rows in [("fresh-massbank", mb), ("fresh-enveda", en)]:
            path = out / f"{name}.parquet"
            rows = format_manifest(rows, name)
            outputs[name] = counts(rows) | {"file": publish(path, rows)}
        binding = receipt(
            {"embargo": guards, "massbank": mb_inputs, "enveda": en_inputs},
            {
                "adducts": list(TEST_ADDUCTS),
                "mass_range": MASS_RANGE,
                "max_abs_ppm": MAX_PPM,
                "min_peaks": MIN_PEAKS,
                "massbank_flow": flow,
                "outputs": outputs,
            },
        )
        require(out / "manifest.json", binding)
    usage = {"scope": scope.report(), "process": process()}
    write(out / "usage.json", usage)
    print(flow, outputs, usage)


if __name__ == "__main__":
    main()
