"""Screen CASMI 2016 (cat 2+3) and 2017 answer keys with Astra's exposure screener (identical exclusions), plus
catalogue membership, training-library presence and overlap with the CASMI 2022 panel. Reads no model output.

    PYTHONPATH=src .venv/bin/python .worktrees/macro/scripts/macro/panel_casmi1617_screen.py   # CPU, ~1 min
"""
import importlib.util, json
from pathlib import Path
import polars as pl

from casmi.eval.candidates import metric_keys

ROOT = Path(".")  # run from the repository root
WORKERS = 4
OUT = ROOT / "data/tmp/macro_20261120/panels"
DL = ROOT / "data/raw/casmi_hist/dl"
POL = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy"
spec = importlib.util.spec_from_file_location("ssg", POL / "external_sources/screen_source_general.py")
ssg = importlib.util.module_from_spec(spec); spec.loader.exec_module(ssg)
ssg.OUT = OUT  # write the screen beside this script, not into Astra's directory

def formula(inchi):
    return pl.col(inchi).str.split("/").list.get(1, null_on_oob=True)


def main():
    s16 = pl.read_csv(DL / "2016_solutions_casmi2016_cat2and3.csv", infer_schema=False).select(
        source=pl.lit("CASMI2016"), library=pl.col("ION_MODE").str.strip_chars(), original_key=pl.col("INCHIKEY").str.slice(0, 14),
        formula=formula("INCHI"), drawing="SMILES", alternate=pl.lit(None, pl.String))
    s17 = pl.read_csv(DL / "2017_CASMI-solutions.csv", infer_schema=False).select(
        source=pl.lit("CASMI2017"), library=pl.when(pl.col("Challenge").str.slice(-3).cast(pl.Int32) <= 45).then(pl.lit("cat1_1-45")).otherwise(pl.lit("46-243")),
        original_key=pl.col("InChIkey").str.slice(0, 14), formula=formula("InChI"), drawing=pl.col("SMILES").str.strip_chars(), alternate=pl.lit(None, pl.String))
    src = pl.concat([s16, s17]).filter(pl.col("original_key").str.contains("^[A-Z]{14}$")).unique().with_row_index("i")
    counts = ssg.run(src, prefix="casmi1617")
    df = pl.read_parquet(OUT / "casmi1617_screen.parquet")
    keys = df["key"].drop_nulls().unique()
    # The screen's `key` is a metric key (stereo-free, tautomer-canonical); the catalogue's ik14 is plain InChIKey14,
    # so membership is decided on the metric keys of the catalogue's same-formula SMILES, not on ik14.
    formulas = df["formula"].drop_nulls().unique()
    cat = pl.scan_parquet(ROOT / "data/db/structures.parquet").select("smiles", "formula", "in_coconut", "in_lotus").filter(
        pl.col("formula").is_in(formulas.implode())).collect()
    cat = cat.join(metric_keys(cat["smiles"].to_list(), WORKERS), on="smiles").filter(pl.col("key").is_in(keys.implode()))
    lib = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "libs"]).filter(pl.col("key").is_in(keys.implode()))
    p22 = pl.read_parquet(ROOT / "data/splits/panel_policy_fresh.parquet", columns=["key"])["key"].unique()

    df = df.with_columns(in_catalogue=pl.col("key").is_in(cat["key"].implode()), in_np_db=pl.col("key").is_in(cat.filter(pl.col("in_coconut") | pl.col("in_lotus"))["key"].implode()),
                         in_train_library=pl.col("key").is_in(lib["key"].implode()), in_casmi22_panel=pl.col("key").is_in(p22.implode()))
    clean = ~pl.any_horizontal("in_prior", "in_c2_measured", "in_f0_measured", "used_truth", "used_formula") & pl.col("key").is_not_null() & ~pl.col("formula").str.contains("[.+-]")
    summ = df.group_by("source", "library").agg(
        challenges=pl.len(), keys=pl.col("key").n_unique(), in_train_library=pl.col("in_train_library").mean(), in_catalogue=pl.col("in_catalogue").mean(),
        in_np_db=pl.col("in_np_db").mean(), in_c2_prior=pl.col("in_prior").mean(), in_c2_measured=pl.col("in_c2_measured").mean(), in_f0_measured=pl.col("in_f0_measured").mean(),
        dev_truth=pl.col("used_truth").mean(), dev_formula=pl.col("used_formula").mean(), clean_keys=pl.col("key").filter(clean).n_unique(),
        clean_absent=pl.col("key").filter(clean & ~pl.col("in_catalogue")).n_unique(), casmi22_overlap=pl.col("in_casmi22_panel").sum()).sort("source", "library")
    print(summ)
    (OUT / "casmi1617_summary.json").write_text(json.dumps(dict(astra_counts=counts, summary=summ.to_dicts()), indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
