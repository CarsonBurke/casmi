"""Project original comparative drawings for matched independent reader scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.prepare_clean_writer_e2e_context import FORMAT as COMPARATIVE_FORMAT
from scripts.specworld.prepare_clean_writer_evidence import FORMAT, PANELS, ROW
from scripts.specworld.read_union_incumbent import KEY, _artifact, _read


def run(contexts: Path, targets: Path, out: Path) -> dict:
    contexts, targets, out = map(check_unsealed, (contexts, targets, out))
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        outer = _read(inputs, targets / "manifest.json")
        if outer["format"] != FORMAT:
            raise ValueError("expected the signed append evidence targets")
        panels = {}
        for panel, (_, n_queries, _, _) in PANELS.items():
            source = contexts / panel
            originals = targets / panel
            context = _read(inputs, source / "pool.json")
            target = _read(inputs, originals / "manifest.json", outer["panels"][panel]["manifest"])
            if (context["format"], context["panel"], context["target"]) != (
                COMPARATIVE_FORMAT, panel, inputs.digests[str((originals / "manifest.json").resolve())],
            ):
                raise ValueError(f"{panel}: comparative pool must bind the exact target slate")
            pool = pl.read_parquet(_artifact(inputs, source, context, "pool.parquet"))
            query_path = _artifact(inputs, originals, target, "queries.parquet")
            queries = pl.read_parquet(query_path)
            physical = pl.read_parquet(_artifact(inputs, source, context, "queries.parquet")).select(queries.columns)
            if len(queries) != n_queries or not queries.sort("qid").equals(physical.sort("qid")):
                raise ValueError(f"{panel}: comparative pool changed the original physical rosters")
            old = pool.filter(~pl.col("from_clean_writer")).select(ROW).cast({"qid": pl.Int64}).sort(KEY)
            appended = pl.read_parquet(_artifact(inputs, originals, target, "slate.parquet"))
            if (len(old) != context["counts"]["original_rows"] or old.select(KEY).is_duplicated().any()
                    or old.join(appended.select(KEY), on=KEY, how="semi").height):
                raise ValueError(f"{panel}: original and append drawing roles overlap or differ in key count")
            dest = stage / panel
            dest.mkdir()
            old.write_parquet(dest / "slate.parquet")
            queries.write_parquet(dest / "queries.parquet")
            pairs = old.join(queries, on="qid", validate="m:1")["spectra"].list.len().sum()
            signed = {"format": FORMAT, "panel": panel, "store": target["store"], "role": "original_comparative",
                      "rows": len(old), "queries": n_queries, "pairs": pairs, "inputs": dict(inputs.digests),
                      "source": receipt.file_digest(Path(__file__)),
                      "outputs": {p.name: receipt.file_digest(p) for p in sorted(dest.iterdir())}}
            receipt.write(dest / "manifest.json", signed)
            panels[panel] = {"rows": len(old), "queries": n_queries, "pairs": pairs,
                             "manifest": receipt.file_digest(dest / "manifest.json")}
        result = {"format": FORMAT, "panels": panels, "role": "original_comparative", "usage": scope.report()}
        receipt.write(stage / "manifest.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("contexts", "targets", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    print(json.dumps(run(**vars(cli.parse_args()))), flush=True)
