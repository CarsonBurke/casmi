"""Audit MassSpecGym structure overlap and blind z_np nomination without reading its peak values."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from casmi.chem import formula_mass, metric_keys, parse_formula
from casmi.compile_cache import grant
from casmi.eval.candidates import BUCKET, window_buckets
from scripts.iso_rag.c1_census import checked, output, read
from scripts.iso_rag.source_audit import exact_hits
from scripts.iso_rag.source_structures import admitted

SOURCE = Path("tmp/iso_rag_20261124/source-spectra-fast")
VARIANT = Path("tmp/iso_rag_20261125/variant-nomination")
PANELS = Path("tmp/c3_search_20261124/inputs")
W1 = Path("tmp/iso_unified_20261124/w1-pair/eval/four")
MSG = "massspecgym_v1_5.parquet"
PPM = 10.0


def catalogue_nominees(catalogue: pl.DataFrame, queries: pl.DataFrame, workers: int) -> pl.DataFrame:
    """Use the source drawings and measured neutral query mass, with no truth or spectrum metadata."""
    molecules = catalogue.select("smiles", "formula").drop_nulls().unique()
    formulae = (molecules.select("formula").unique()
                .filter(pl.col("formula").str.contains(r"^[A-Za-z0-9]+$")))
    names, masses = [], []
    for name in formulae["formula"]:
        try:
            mass = formula_mass(parse_formula(name))
        except (KeyError, ValueError):
            continue
        names.append(name)
        masses.append(mass)
    derived = pl.DataFrame({"formula": names, "mono": masses}, schema={"formula": pl.String, "mono": pl.Float64})
    molecules = molecules.join(derived, on="formula", validate="m:1").filter(admitted())
    ratio = PPM * 1e-6
    windows = window_buckets(queries.filter(pl.col("query_mass").is_finite()).with_columns(
        lo=pl.col("query_mass") * (1 - ratio), hi=pl.col("query_mass") * (1 + ratio),
    ))
    matched = (molecules.with_columns(bucket=(pl.col("mono") * BUCKET).floor().cast(pl.Int64))
               .join(windows, on="bucket").filter(pl.col("mono").is_between(pl.col("lo"), pl.col("hi")))
               .select("qid", "smiles", "formula", "mono", "query_mass"))
    drawings = matched.select("smiles").unique().sort("smiles")
    keys = metric_keys(drawings["smiles"], workers).astype(str)
    keyed = drawings.with_columns(metric_key=pl.Series(keys, dtype=pl.String))
    return (matched.join(keyed, on="smiles", validate="m:1").filter(pl.col("metric_key").str.len_bytes() == 14)
            .with_columns(abs_ppm=(pl.col("mono") / pl.col("query_mass") - 1).abs() * 1e6)
            .sort("qid", "abs_ppm", "metric_key", "smiles")
            .unique(["qid", "metric_key"], keep="first", maintain_order=True))


def overlap(out: Path, data: Path, source: pl.DataFrame, workers: int) -> tuple[dict, list[dict]]:
    source_manifest = read(data / SOURCE / "manifest.json")
    ((relative, identity),) = source_manifest["inputs"]["massspecgym_v1_5"].items()
    raw = checked(data / relative, identity)
    folds = (pl.scan_csv(raw, separator="\t", quote_char=None, infer_schema=False)
             .select("fold", record_id="identifier").collect())
    source = source.join(folds, on="record_id", how="left", validate="1:1")
    if source["fold"].null_count() or len(source) != len(folds):
        raise ValueError("the raw split rows do not bind the normalized structure ledger")
    w1_manifest = read(data / W1 / "eval.json")
    w1_path = output(data / W1, w1_manifest, "bags.parquet")
    w1 = (pl.read_parquet(w1_path, columns=["qid", "truth_key", "truth_smiles", "pool", "cls", "member", "variant"])
          .filter(variant="primary").with_columns(qid=pl.col("qid").cast(pl.Int64), panel=pl.lit("w1")))
    panel_manifest = read(data / PANELS / "panels.json")
    znp_path = output(data / PANELS, panel_manifest, "truths.parquet")
    znp = (pl.read_parquet(znp_path, columns=["qid", "panel", "pool", "mkey", "smiles"])
           .filter((pl.col("panel") == "np500") | (pl.col("pool") == "z_np"))
           .rename({"mkey": "truth_key", "smiles": "truth_smiles"}))
    truth = pl.concat([w1, znp], how="diagonal")
    witnesses = exact_hits(source, truth.select("truth_key", "truth_smiles").unique(), workers)
    per_key = witnesses.group_by("metric_key").agg(
        pl.col("fold").unique().sort(), train=(pl.col("fold") == "train").any(),
    )
    by_query = (truth.drop("truth_smiles", "variant").join(
        per_key, left_on="truth_key", right_on="metric_key", how="left", validate="m:1")
        .with_columns(msg_any=pl.col("fold").is_not_null(), msg_train=pl.col("train").fill_null(False))
        .drop("train").sort("panel", "qid"))
    by_query.write_parquet(out / "split-overlap.parquet")
    views = (("w1", by_query.filter(panel="w1")), ("w1_np_nonmember", by_query.filter(
        (pl.col("panel") == "w1") & (pl.col("pool") == "np") & ~pl.col("member"))),
        ("np500", by_query.filter(panel="np500")), ("z_np", by_query.filter(pool="z_np")))
    counts = [{"panel": name, "n": len(frame), "release": int(frame["msg_any"].sum()), "train": int(frame["msg_train"].sum())}
              for name, frame in views]
    return {role: receipt.file_digest(path) for role, path in (("msg_tsv", raw), ("w1", w1_path), ("np500_z", znp_path))}, counts


def run(data: Path, out: Path) -> dict:
    workers = grant()
    src_path = output(data / SOURCE, read(data / SOURCE / "manifest.json"), MSG)
    window_path = output(data / VARIANT, read(data / VARIANT / "manifest.json"), "queries.parquet")
    source = pl.read_parquet(src_path, columns=["record_id", "smiles", "formula", "metric_key"])
    queries = pl.read_parquet(window_path, columns=["qid", "query_mass"])
    if len(queries) != 204 or queries["qid"].n_unique() != 204 or queries["query_mass"].null_count() != 1:
        raise ValueError("unexpected guarded z_np mass roster")
    nominated = catalogue_nominees(source, queries, workers)
    nominees = out / "nominees.parquet"
    nominated.write_parquet(nominees)
    sealed_nominees = receipt.file_digest(nominees)
    # Labels enter only after every candidate and its rank tie-break are sealed.
    control = pl.read_parquet(window_path, columns=["qid", "truth_key", "truth_formula", "nomination_reached",
                                                   "added_to_archived"])
    hits = (nominated.join(control, on="qid", validate="m:1")
            .filter(pl.col("metric_key") == pl.col("truth_key")))
    sizes = nominated.group_by("qid").agg(nominees=pl.len())
    h = hits.select("qid", msg_hit=pl.lit(True), same_formula=pl.col("formula") == pl.col("truth_formula"))
    panel = (control.join(sizes, on="qid", how="left", validate="1:1").join(h, on="qid", how="left", validate="1:1")
             .with_columns(pl.col("nominees").fill_null(0), pl.col("msg_hit", "same_formula").fill_null(False))
             .sort("qid"))
    panel.write_parquet(out / "read.parquet")
    base = pl.col("nomination_reached") | pl.col("added_to_archived")
    stats = panel.select(
        original=pl.col("nomination_reached").sum(), with_variants=base.sum(),
        msg_truths=pl.col("msg_hit").sum(), same_formula=pl.col("same_formula").sum(),
        msg_new=(~base & pl.col("msg_hit")).sum(), union=(base | pl.col("msg_hit")).sum(),
        mean_nominees=pl.col("nominees").mean(), max_nominees=pl.col("nominees").max(),
    ).row(0, named=True)
    inputs, exposure = overlap(out, data, source, workers)
    return {
        "format": "casmi.foundations.msg-structure-audit.v1",
        "inputs": inputs | {"structure_ledger": receipt.file_digest(src_path), "measured_windows": receipt.file_digest(window_path)},
        "outputs": {"nominees.parquet": sealed_nominees} | {
            name: receipt.file_digest(out / name) for name in ("read.parquet", "split-overlap.parquet")},
        "nomination": stats | {"query_count": len(panel), "candidate_rows": len(nominated), "ppm": PPM},
        "split_overlap": exposure,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent, prefix=".msg-audit-") as stage:
        staged = Path(stage) / "report"
        staged.mkdir()
        with usage.Scope() as scope:
            report = run(args.data.resolve(), staged)
        report["usage"] = scope.report()
        receipt.write(staged / "manifest.json", report)
        staged.rename(args.out)
    print(report["nomination"], report["split_overlap"], flush=True)


if __name__ == "__main__":
    main()
