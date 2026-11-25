"""Admit only the sealed, fresh native PMI archive for four-slot writer parents."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.aligned.retriever_fit import verify_release

FORMAT = "c3-parent-pmi-ranks-v1"
RANK_FIELDS = {
    "panel": pl.String, "qid": pl.Int64, "slot": pl.UInt8, "isomer_row": pl.Int64, "metric_key": pl.String,
    "formula": pl.String, "smiles": pl.String, "score": pl.Float64,
}


def read_ranks(archive: Path, c3: Path, panel: str, queries: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    if panel not in ("fit", "clean_z"):
        raise ValueError("unknown PMI recipient cohort")
    path = archive / "meta.json"
    stamp = read_json(path)
    if stamp["format"] != FORMAT:
        raise ValueError("parent ranks lack the guarded native-PMI format")
    if stamp["inputs"]["c3"] != receipt.file_digest(c3):
        raise ValueError("PMI ranks are for another outer C3 universe")
    release = require_digest(Path(stamp["paths"]["release"]), stamp["inputs"]["release"])
    admitted = verify_release(release)
    checkpoint = admitted["manifest"]["inputs"]["checkpoint"]
    if (checkpoint != stamp["inputs"]["checkpoint"]
            or admitted["fit_recipients_sha256"] != stamp["inputs"]["mixed"]["sha256"]):
        raise ValueError("PMI ranks do not bind the exact admitted recipient-disjoint checkpoint")
    mixed_path = require_digest(Path(stamp["paths"]["mixed"]), stamp["inputs"]["mixed"])
    mixed = read_json(mixed_path)
    recipients = require_digest(mixed_path.with_name("queries.parquet"), mixed["outputs"]["queries.parquet"])
    local = pl.read_parquet(recipients, columns=["metric_key", "fit_dev"]).filter("fit_dev")["metric_key"]
    prep = read_json(require_digest(Path(stamp["paths"]["prepared"]), stamp["inputs"]["prepared"]))
    if (prep["config"].get("format") != "c3-parent-pmi-input-v1"
            or any(stamp["inputs"][key] != prep["inputs"][key] for key in ("c3", "mixed"))
            or stamp["inputs"]["queries"] != prep["outputs"]["queries.parquet"]
            or admitted["binding"]["copy_closure_sha256"] != prep["config"]["copy_closure"]["v3_proof"]["sha256"]):
        raise ValueError("PMI score geometry or copy closure differs from the admitted checkpoint")
    all_queries = require_digest(Path(stamp["paths"]["queries"]), stamp["inputs"]["queries"])
    columns = ("qid", "formula", "spectra")
    staged = pl.read_parquet(all_queries).filter(panel=panel).select(*columns).sort("qid")
    if not staged.equals(queries.select(*columns).sort("qid")):
        raise ValueError("PMI ranks change the full roster, issued formulas or physical acquisitions")
    ranked = require_digest(archive / "ranks.parquet", stamp["outputs"]["ranks.parquet"])
    table = pl.read_parquet(ranked).filter(panel=panel)
    if (table.schema != RANK_FIELDS or any(table.null_count().row(0)) or not table["score"].is_finite().all()
            or table["metric_key"].is_in(local.implode()).any()):
        raise ValueError("invalid native PMI rank schema or score")
    return table.drop("panel"), {
        "receipt": receipt.file_digest(path), "ranks": receipt.file_digest(ranked), "release": admitted["stamp"],
        "checkpoint": checkpoint, "queries": stamp["inputs"]["queries"],
    }
