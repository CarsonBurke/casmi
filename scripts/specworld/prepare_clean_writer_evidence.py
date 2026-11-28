"""Seal literal generated drawings and physical acquisitions for independent readers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld import clean_writer_guard_replay as guard
from scripts.specworld.evaluate_clean_writer import SCORE_SHA
from scripts.specworld.fit_clean_writer_formula import SHELF_SHA
from scripts.specworld.fit_clean_writer_incumbent import ISSUE, ISSUE_SHA
from scripts.specworld.formula_picker_panels import ARCHIVES
from scripts.specworld.read_clean_writer_formula_held import SHELVES
from scripts.specworld.read_clean_writer_guard_attribution import GUARD_SHA
from scripts.specworld.read_union_incumbent import KEY, ROOT, _artifact, _read
from scripts.specworld.score_clean_writer_incumbent import issued_prefix

PANELS = {
    "w1": ("w1", 1713, 22528, 56852),
    "h1": ("h1-k128", 154, 2210, 28668),
    "np500": ("np500-k128", 500, 7471, 52568),
    "np500-perm": ("np500-k128", 500, 8000, 57888),
}
ROW = (*KEY, "smiles", "formula")
FORMAT = "casmi-clean-writer-independent-target-v1"


def _outer(data: Path, panel: str, inputs: Inputs):
    root = data / ISSUE
    seal = _read(inputs, root / "issue.json", ISSUE_SHA)
    offers = pl.read_parquet(_artifact(inputs, root, seal, f"{panel}/offers.parquet"))
    owners = pl.read_parquet(_artifact(inputs, root, seal, f"{panel}/queries.parquet"))
    physical = data / ROOT / "formula-picker-panels/score"
    roster = _read(inputs, physical / "manifest.json", SCORE_SHA)
    queries = pl.read_parquet(_artifact(inputs, physical / panel, roster["panels"][panel], "queries.parquet")).sort("qid")
    if not queries.select("qid", "bag_id").equals(owners.select("qid", "bag_id").sort("qid")):
        raise ValueError("clean Writer issue differs from the signed query and bag roster")
    return issued_prefix(offers, owners), queries.select("qid", "spectra")


def _parent(data: Path, panel: str, inputs: Inputs) -> pl.DataFrame:
    if panel == "w1":
        root = data / ROOT / "clean-writer-reach-and-order/shelf"
        spec = _read(inputs, root / "manifest.json", SHELF_SHA)
        field = ~pl.col("from_clean_writer")
    else:
        root = data / ROOT / f"incumbent-plus/{panel}-shelf"
        spec = _read(inputs, root / "manifest.json", SHELVES[panel])
        field = pl.col("from_incumbent")
    return (pl.scan_parquet(_artifact(inputs, root, spec, "features.parquet"))
            .filter(field).select(pl.col("qid").cast(pl.Int64), "metric_key").unique().collect(engine="streaming"))


def run(data: Path, guard_root: Path, out: Path) -> dict:
    data, guard_root, out = map(check_unsealed, (data, guard_root, out))
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        guard_score_dir = guard_root / "guard-replay"
        checked = _read(inputs, guard_score_dir / "swapguard.json", GUARD_SHA)
        routes, spectra = guard._inputs(data, guard_root, inputs)
        summary = {}
        for panel, (outer, count, draws, terms) in PANELS.items():
            if panel == "np500-perm":
                queries = pl.read_parquet(_artifact(inputs, guard_root / "guard-inputs", routes, "perm.parquet"))
                offers = guard._offers(data, guard_root, "perm", routes, spectra, queries, inputs)
                parent = None
            else:
                offers, queries = _outer(data, outer, inputs)
                parent = _parent(data, panel, inputs)
            if panel.startswith("np500"):
                arm = "perm" if panel.endswith("-perm") else "right"
                scored = pl.read_parquet(_artifact(inputs, guard_score_dir, checked, f"{arm}-scores.parquet"),
                                         columns=["qid", "key", "from_clean_writer"])
                observed = scored.select(pl.col("qid").cast(pl.Int64), metric_key="key", from_clean_writer="from_clean_writer")
                guard_parent = observed.filter(~pl.col("from_clean_writer")).select(KEY).unique().sort(KEY)
                if parent is not None and not parent.sort(KEY).equals(guard_parent):
                    raise ValueError("NP500 external and guard shelves differ in original metric-key support")
                parent = guard_parent
            queries = queries.select(pl.col("qid").cast(pl.Int64), pl.col("spectra").cast(pl.List(pl.Int64))).sort("qid")
            slate = offers.select(ROW).cast({"qid": pl.Int64}).join(parent, on=KEY, how="anti").sort(KEY)
            if len(queries) != count or len(slate) != draws or slate.select(KEY).is_duplicated().any():
                raise ValueError(f"{panel}: issue changed the frozen appended key roster")
            actual = slate.join(queries, on="qid", validate="m:1")["spectra"].list.len().sum()
            if actual != terms:
                raise ValueError(f"{panel}: exact physical candidate/spectrum terms changed")
            if panel.startswith("np500") and not slate.select(KEY).equals(
                observed.filter("from_clean_writer").select(KEY).sort(KEY),
            ):
                raise ValueError(f"{panel}: append keys disagree with the prior guard")
            dest = stage / panel
            dest.mkdir()
            slate.write_parquet(dest / "slate.parquet")
            queries.write_parquet(dest / "queries.parquet")
            store = check_unsealed(data / ARCHIVES[outer][2])
            signed = {"format": FORMAT, "panel": panel, "store": str(store.resolve()),
                      "rows": len(slate), "queries": len(queries), "pairs": actual,
                      "inputs": dict(inputs.digests), "source": receipt.file_digest(Path(__file__)),
                      "outputs": {p.name: receipt.file_digest(p) for p in sorted(dest.iterdir())}}
            receipt.write(dest / "manifest.json", signed)
            summary[panel] = {"rows": draws, "queries": count, "pairs": terms,
                              "manifest": receipt.file_digest(dest / "manifest.json")}
        result = {"format": FORMAT, "panels": summary, "usage": scope.report()}
        receipt.write(stage / "manifest.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--guard-root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(**vars(cli.parse_args()))), flush=True)
