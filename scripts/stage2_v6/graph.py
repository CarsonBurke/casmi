"""Bind experiment graph features to the exact packed indices in the TreeCross tapes."""
import json
from dataclasses import replace
from pathlib import Path
from time import monotonic

import polars as pl

from casmi import receipt
from casmi.isoformer.fp_sidecar import FpSidecar
from casmi.stage2_v5.consensus_panel import GRAPH_COLUMNS, MASK_PREFIX, attach_consensus
from scripts.stage2_v5.panels import WRITER_W1_ALL, Stage2Panel

SIDECARS = {
    "w1-disjoint": ("w1", "w1"),
    "w1-strict": ("w1", "w1"),
    "np500-table": ("np500", "np500_table_k64"),
    "np500-table_perm": ("np500", "np500_table_perm_k64"),
    "h1-k128": ("h1-k128", "h1_k128"),
}
DRAW = ["qid", "ik14"]
W1_PRIOR = Path("tmp/codex_writer_pmi_20261126/v2/w1-prior.parquet")


def with_w1_writer_pmi(rows: pl.DataFrame, data: Path) -> pl.DataFrame:
    """Project the archived, spectrum-blind v4 prior onto unchanged v4 q."""
    prior = data / W1_PRIOR
    read = json.loads(prior.with_name("held-w1-pmi.json").read_text())["inputs"]
    if (receipt.file_digest(prior) != read["null"][0]
            or receipt.file_digest(data / WRITER_W1_ALL) != read["canonical_scores"][0]):
        raise ValueError("W1 Writer PMI inputs differ from the registered replay")
    joined = rows.join(pl.read_parquet(prior), on="ik14", how="left", validate="m:1", maintain_order="left")
    return joined.with_columns(writer_pmi=pl.col("writer") - pl.col("frozen_prior")).drop("frozen_prior")


def bind_packed_rows(rows: pl.DataFrame, source: Path, name: str) -> pl.DataFrame:
    """Verify packed molecule row identity against the registered TreeCross tape."""
    index = pl.read_parquet(source, columns=[*DRAW, "row", "formula"])
    bound = rows.join(
        index.rename({"row": "_packed_row"}), on=[*DRAW, "formula"], how="left",
        validate="1:1", maintain_order="left",
    )
    if bound["_packed_row"].null_count():
        raise ValueError(f"{name}: TreeCross packed row binding is incomplete")
    if "row" in bound.columns and not (bound["row"] == bound["_packed_row"]).all():
        raise ValueError(f"{name}: TreeCross packed row differs from stage2 row")
    return bound.with_columns(row=pl.col("_packed_row")).drop("_packed_row")


def attach_panel_graphs(
    panels: dict[str, Stage2Panel], data: Path, tc_dir: Path,
) -> tuple[dict[str, Stage2Panel], dict]:
    sidecars = {
        name: FpSidecar(data / "tmp/gemini_20261125/fp_sidecars" / name)
        for name in {sidecar for sidecar, _ in SIDECARS.values()}
    }
    out = {}
    report = {}
    for name, panel in panels.items():
        start = monotonic()
        fp_name, tape = SIDECARS[name]
        bound = bind_packed_rows(panel.rows, tc_dir / f"{tape}.parquet", name)
        sidecar = sidecars[fp_name]
        w1 = name.startswith("w1-")
        swap_clean = name.startswith("np500-")
        rows = attach_consensus(bound, sidecar=sidecar, swap_clean=swap_clean, include_writer_mask=w1)
        writer = bound["writer_pmi" if swap_clean else "writer"]
        if name == "w1-disjoint":
            clean_inputs = with_w1_writer_pmi(bound, data)
            clean = attach_consensus(clean_inputs, sidecar=sidecar).with_columns(bound["writer_pmi"])
            out["w1-disjoint-swap-clean"] = replace(panel, rows=clean, shelf=None)
            report["w1-disjoint-swap-clean"] = {
                "finite_writer_rows": int(clean_inputs["writer_pmi"].is_finite().sum()),
                "writer_reference": str(data / W1_PRIOR),
            }
        shelf = panel.shelf
        if shelf is not None:
            columns = [*GRAPH_COLUMNS, *(MASK_PREFIX + c for c in GRAPH_COLUMNS)]
            shelf = shelf.join(
                rows.select(*DRAW, *columns), on=DRAW, how="left",
                validate="1:1", maintain_order="left",
            )
        report[name] = {
            "sidecar": str(sidecar.root), "query_count": len(panel.queries),
            "native_rows": len(rows), "seconds": monotonic() - start,
            "fingerprints": receipt.file_digest(sidecar.root / "manifest.json"),
            "finite_writer_rows": int(writer.is_finite().sum()),
        }
        out[name] = replace(panel, rows=rows, shelf=shelf)
    return out, report
