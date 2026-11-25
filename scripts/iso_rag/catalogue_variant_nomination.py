"""Replay live drawing-variant nomination on the guarded z_np precursor windows."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.data.catalogue_variants import FILENAME
from casmi.eval.candidates import build_candidates, drawing_variants, query_masses
from scripts.iso_rag.c1_census import checked, output, read

C3 = Path("tmp/c3_search_20261124/inputs")
AUDIT = Path("tmp/iso_rag_20261124/open-source-c3-exact")
META = Path("corpus/spectra_store/meta.parquet")
LIBRARY = {
    "smiles": pl.String, "formula": pl.String, "mono": pl.Float64, "lib_mol_id": pl.Int64,
    "train_ik14s": pl.List(pl.String), "lib_metric_key": pl.String,
}


def run(data: Path, out: Path) -> dict:
    panel_root = data / C3
    panel_path = panel_root / "panels.json"
    panel = read(panel_path)
    queries_path = output(panel_root, panel, "queries.parquet")
    queries = pl.read_parquet(queries_path).filter(panel="clean_z", pool="z_np").select("qid", "spectra")
    if queries.height != 204 or queries["qid"].is_duplicated().any():
        raise ValueError("the guarded z_np denominator changed")
    path = data / META
    spec = panel["inputs"][str(path.resolve())]
    meta = pl.read_parquet(checked(path, spec), columns=["adduct", "precursor_mz"])
    scans = queries["spectra"].explode(empty_as_null=False)
    if scans.min() < 0 or scans.max() >= len(meta):
        raise ValueError("guarded query scans lie outside the bound corpus")
    masses = query_masses(queries, meta)
    del meta

    database = data / "db/structures.parquet"
    variant_path = database.with_name(FILENAME)
    variants = drawing_variants(variant_path, database=database)
    workers = min(4, grant())
    pool = build_candidates(masses, pl.DataFrame(schema=LIBRARY), 10.0, workers, database=database, variants=variants)
    fields = ["qid", "ik14", "source_ik14", "metric_key", "formula", "smiles", "mono", "variant_provenance", "query_mass"]
    nominated = pool.filter(pl.col("variant_provenance").is_not_null()).select(fields).sort("qid", "ik14")
    baseline = pool.filter(pl.col("variant_provenance").is_null()).height
    del pool

    report = {}
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        physical = stage / "nominees.parquet"
        nominated.write_parquet(physical)
        nomination_sig = receipt.file_digest(physical)

        # No truth string, true formula or source-hit hint enters neutral-mass proposal.
        truths_path = output(panel_root, panel, "truths.parquet")
        audit_path = data / AUDIT / "manifest.json"
        audit = read(audit_path)
        if audit["inputs"]["db"] != variants.binding["inputs"]["database"]:
            raise ValueError("the absence audit used a different primary catalogue")
        lineage = audit["inputs"]["panels"]["inputs"]
        if receipt.file_digest(truths_path) != lineage[str(C3 / "truths.parquet")]:
            raise ValueError("the absence audit used a different truth roster")
        expected = (pl.read_parquet(truths_path).filter(panel="clean_z", pool="z_np")
                    .select("qid", truth_key="mkey", truth_formula="formula"))
        current = (pl.read_parquet(output(audit_path.parent, audit, "queries.parquet")).filter(panel="z_np")
                   .select("qid", "truth_key", "truth_formula", "db_present", "nomination_reached"))
        keys = ["qid", "truth_key", "truth_formula"]
        if (len(expected) != len(queries) or len(current) != len(queries)
                or expected.join(current, on=keys, how="anti").height or current["db_present"].any()):
            raise ValueError("signed absent-panel lineage or roster disagrees")
        witness = nominated.join(expected, left_on=["qid", "metric_key", "formula"], right_on=keys, how="semi")
        endpoints = (queries.select("qid").join(current, on="qid", validate="1:1")
                     .join(masses, on="qid", how="left", validate="1:1")
                     .join(witness.group_by("qid").len("alternate_truth_drawings"), on="qid", how="left", validate="1:1")
                     .with_columns(pl.col("alternate_truth_drawings").fill_null(0))
                     .with_columns(added_to_archived=(pl.col("alternate_truth_drawings") > 0) & ~pl.col("nomination_reached"))
                     .sort("qid"))
        endpoints.write_parquet(stage / "queries.parquet")
        report = {
            "inputs": {
                "panels": receipt.file_digest(panel_path), "queries": panel["outputs"]["queries.parquet"],
                "truths": panel["outputs"]["truths.parquet"], "meta": spec, "historical_absence_audit": receipt.file_digest(audit_path),
                "database": variants.binding["inputs"]["database"], "variants": receipt.file_digest(variant_path),
            },
            "outputs": {"nominees.parquet": nomination_sig, "queries.parquet": receipt.file_digest(stage / "queries.parquet")},
            "result": {
                "qids": len(queries), "measured_windows": len(masses), "ppm": 10.0, "primary_rows": baseline,
                "alternate_rows": len(nominated), "alternate_qids": nominated["qid"].n_unique(),
                "same_formula_exact_alternate_hits": witness["qid"].n_unique(),
                "added_to_archived": endpoints["added_to_archived"].sum(),
                "nomination_only": True,
            },
            "source": receipt.source_digests(),
        }
        stage.rename(out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        result = run(args.data.resolve(), args.out)
    result["usage"] = scope.report()
    receipt.write(args.out / "manifest.json", result)
    print(result["result"], result["usage"])


if __name__ == "__main__":
    main()
