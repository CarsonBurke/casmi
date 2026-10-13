"""Finalize the frozen FCP protocol after CPU preparation (queue through mlq)."""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from casmi.forward.ranking import ROOT, resolve, sha256


def main() -> None:
    path = ROOT / "data/tmp/fcp/protocol.json"
    manifest = json.loads(path.read_text())
    dev = pl.read_parquet(resolve(manifest["inputs"]["dev_queries"]["path"]))
    candidates = pl.read_parquet(resolve(manifest["inputs"]["dev_candidates"]["path"]))
    expected = pl.read_parquet(resolve(manifest["inputs"]["w1_shortlist"]["path"])).join(
        dev.select("qid", pl.col("formula").alias("truth_formula")), on="qid", maintain_order="left"
    ).filter(pl.col("formula") == pl.col("truth_formula")).drop("truth_formula")
    if not candidates.select(expected.columns).equals(expected):
        raise ValueError("prepared candidates do not exactly preserve filtered W1 order/content")
    for name in ("dev_queries", "dev_queries_including_c1", "outer_queries", "dev_candidates", "batches_index",
                 "excluded_equivalents", "reference_query_ranks", "metric_implementation"):
        record = manifest["inputs"][name]
        if sha256(resolve(record["path"])) != record["sha256"]:
            raise ValueError(f"frozen input hash mismatch: {name}")
    sources = {"control_config": ROOT / "data/tmp/fcp/fcp_ctl.json",
               "query_config": ROOT / "data/tmp/fcp/fcp_query.json",
               "forward_model": ROOT / "src/casmi/forward/model.py",
               "fragment_pooling": ROOT / "src/casmi/forward/pooling.py",
               "forward_data": ROOT / "src/casmi/forward/data.py",
               "forward_graph": ROOT / "src/casmi/forward/graph.py",
               "forward_trainer": ROOT / "src/casmi/forward/train.py",
               "forward_scorer": ROOT / "src/casmi/forward/score.py",
               "ranking_implementation": ROOT / "src/casmi/forward/ranking.py",
               "preparation_implementation": ROOT / "scripts/fcp/prepare.py",
               "freeze_validation": Path(__file__).resolve()}
    for name, source in sources.items():
        manifest["inputs"][name] = {"path": str(source.relative_to(ROOT)), "sha256": sha256(source)}
    manifest["freeze_validation"] = {
        "exact_filtered_w1_order_verified": True,
        "prepared_artifact_hashes_verified": True,
        "preparation_source_amended_during_job": [
            "Made Polars left order explicit; final artifact compared equal to explicitly ordered W1 filter.",
            "Removed deprecated is_in(Series) syntax, with unchanged equivalent-identity selection.",
            "Added constructor replay-file hash verification; ranking function unchanged.",
        ],
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)
    print(json.dumps({"status": "validated", "protocol_sha256": sha256(path),
                      "reference_metrics": manifest["reference_metrics"],
                      "precision": manifest["precision"], "audit": manifest["audit"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
