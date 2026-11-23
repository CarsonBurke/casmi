"""Publish one complete arm of signed fresh incumbent outputs."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.bench.catalogue import clustered_delta
from casmi.cache import locked
from scripts.bench.incumbent_projection import panel_answers

ARTIFACTS = {
    "issued.parquet": "issue",
    "issued-slots.parquet": "compare",
    "per-query.parquet": "compare",
    "q-and-prior.parquet": "catalogue-q",
}


def assemble(data: Path, arm: str, out: Path, native_stop: int | None = None) -> dict:
    panel = data / "bench" / arm
    membership = panel / "v1/manifest.json"
    query_input = receipt.file_digest(panel / "input-v1/manifest.json")
    queries_path = panel / "v1/queries.parquet"
    members = json.loads(membership.read_text())
    if receipt.file_digest(queries_path) != members["outputs"][queries_path.name]:
        raise ValueError("the frozen query membership changed")
    panel_ids = pl.read_parquet(queries_path, columns=["qid"]).sort("qid")
    mapping = panel_answers(panel / "input-v1/input").select("qid", "panel_qid", "molecule_id")
    if not mapping.select(pl.col("panel_qid").sort().alias("qid")).equals(panel_ids):
        raise ValueError("published native query IDs do not map to frozen panel IDs")
    stop = mapping.height if native_stop is None else native_stop
    if not 1 <= stop <= mapping.height:
        raise ValueError("publication coverage must lie inside the frozen native query set")
    root = data / "tmp/bench_20261120"
    replay = root / "incumbent" / arm
    reference = receipt.file_digest(root / "incumbent-reference-v1/manifest.json")
    runtime = {key: receipt.file_digest(replay.parent / filename) for key, filename in (
        ("w1", "runtime-w1/mount.json"), ("writer", "runtime-c2/casmi-writer.json"),
    )}
    catalogue = panel / "catalogue-v1/manifest.json"
    catalogue_digest = receipt.file_digest(catalogue)
    windows_path = catalogue.with_name("rosters.parquet")
    catalogue_manifest = json.loads(catalogue.read_text())
    if receipt.file_digest(windows_path) != catalogue_manifest["outputs"][windows_path.name]:
        raise ValueError("the frozen catalogue windows changed")
    windows = pl.read_parquet(windows_path).select("qid", "molecule_id", "isomer_start", "isomer_stop")
    windows = windows.join(mapping, left_on=["qid", "molecule_id"], right_on=["panel_qid", "molecule_id"],
                           how="left", validate="1:1", suffix="_native")
    if windows.height != mapping.height or windows["qid_native"].null_count():
        raise ValueError("catalogue windows belong to different panel members")
    mapping = mapping.head(stop)
    native = mapping.select("qid")
    starts, parts, tables = 0, [], {name: [] for name in ARTIFACTS}
    root_receipts = ("shortlist", "stage2", "readout", "rank-stage2", "writer", "issue", "compare", "catalogue-q")
    for path in sorted(replay.iterdir()):
        bounds = re.fullmatch(r"(\d{5})-(\d{5})", path.name)
        if not bounds or not (path / "catalogue-q/complete.json").is_file():
            continue
        begin, end = map(int, bounds.groups())
        if begin >= stop:
            break
        if begin != starts or end <= begin or end > stop:
            raise ValueError(f"signed replay coverage has a gap or overlap at {path.name}")
        bindings = {}
        records = {}
        for stage in root_receipts:
            file = path / stage / "complete.json"
            record = json.loads(file.read_text())
            if (record["phase"] != stage or record["query_range"] != [begin, end] or record["query_input"] != query_input
                    or record["reference"] != reference or record["runtime"] != runtime):
                raise ValueError(f"{file} belongs to a different replay")
            for parent, digest in record["parents"].items():
                if receipt.file_digest(path / parent / "complete.json") != digest:
                    raise ValueError(f"{file} has stale {parent} lineage")
            bindings[file.relative_to(data).as_posix()] = receipt.file_digest(file)
            records[stage] = record
        projection = records["catalogue-q"]["metrics"]
        if projection.get("query_identity") != "molecule_id" or projection["roster_binding"] != catalogue_digest:
            raise ValueError(f"{path.name} lacks a signed molecule_id catalogue projection")
        for name, stage in ARTIFACTS.items():
            file = path / stage / name
            if receipt.file_digest(file) != records[stage]["outputs"][name]:
                raise ValueError(f"the signed replay output changed: {file}")
            chunk = pl.read_parquet(file)
            if name == "q-and-prior.parquet":
                tranche = windows.filter(pl.col("qid_native").is_between(begin, end - 1))
                valid = chunk.join(tranche, on="qid", how="inner", validate="m:1").filter(
                    (pl.col("isomer_row") >= pl.col("isomer_start")) & (pl.col("isomer_row") < pl.col("isomer_stop")),
                )
                if valid.height != chunk.height:
                    raise ValueError(f"{file} contains rows outside its signed catalogue windows")
            elif not chunk["qid"].is_between(begin, end - 1).all():
                raise ValueError(f"{file} contains native IDs outside its tranche")
            tables[name].append(chunk)
        parts.append({"range": [begin, end], "stages": bindings})
        starts = end
    if not parts or starts != stop:
        raise ValueError(f"signed replay covers {starts} of {stop} queries")
    outputs = {name: pl.concat(chunks) for name, chunks in tables.items()}
    outputs["q-and-prior.parquet"] = outputs["q-and-prior.parquet"].sort("qid", "isomer_row")
    outputs["query-map.parquet"] = mapping
    for name in ("issued.parquet", "per-query.parquet"):
        if not outputs[name].select("qid").equals(native):
            raise ValueError(f"{name} has a missing or duplicate query")
    for name, key, domain in (("issued-slots.parquet", "slot", native["qid"]),
                              ("q-and-prior.parquet", "isomer_row", mapping["panel_qid"])):
        table = outputs[name]
        if table.select(pl.struct("qid", key).is_duplicated().any()).item() or not table["qid"].is_in(domain.implode()).all():
            raise ValueError(f"{name} has an invalid physical join key")
    slots = outputs["issued-slots.parquet"].group_by("qid", maintain_order=True).agg("smiles")
    if not slots.equals(outputs["issued.parquet"]):
        raise ValueError("the flat slots differ from the native issued drawings or order")
    for name, table in outputs.items():
        table.write_parquet(out / name)
    weights_path = data / "bench/series-guard/weights-v3/report.json"
    weights = json.loads(weights_path.read_text())
    per_query = weights_path.with_name("per-query.parquet")
    if receipt.file_digest(per_query) != weights["outputs"][per_query.name]:
        raise ValueError("the signed evaluation weights changed")
    weights = pl.read_parquet(per_query).filter(pl.col("panel") == arm).select("qid", "cluster", "weight")
    observed = outputs["per-query.parquet"]
    if not observed.select(mapping.columns).equals(mapping):
        raise ValueError("per-query evaluation belongs to different panel members")
    values = observed.join(weights.rename({"qid": "panel_qid"}), on="panel_qid", validate="1:1", maintain_order="left")
    if values.height != stop:
        raise ValueError("the evaluation weights do not cover all published queries")
    methods = ("stage1_rr", "stage2_rr", "fused_rr", "issued_rr")
    rr = values.select(methods).to_numpy()
    changes = np.column_stack((np.diff(rr), rr[:, -1] - rr[:, 0]))
    contrasts = {}
    for name, weight in (("unweighted", np.ones(len(rr))), ("obscurity_1", values["weight"].to_numpy())):
        contrasts[name] = {"rr": np.average(rr, axis=0, weights=weight).tolist()} | clustered_delta(
            changes, weight, values["cluster"].to_numpy(), 2000,
        )
    return {
        "arm": arm, "queries": starts, "panel_queries": panel_ids.height, "native_range": [0, stop],
        "membership": receipt.file_digest(membership), "query_input": query_input,
        "catalogue": catalogue_digest, "reference": reference, "runtime": runtime, "tranches": parts,
        "outputs": {name: receipt.file_digest(out / name) for name in outputs}, "methods": methods,
        "contrasts": contrasts, "contrast_order": ["stage2-stage1", "fused-stage2", "issued-fused", "issued-stage1"],
        "conditional_shortlist_rr": values.select(pl.col("F_rr", "c2_q_rr").mean()).row(0, named=True),
        "conditional_shortlist_queries": values.select(pl.col("F_rr", "c2_q_rr").is_not_null().sum()).row(0, named=True),
        "correct_stage1_heads": int((values["stage1_rank"] == 1).sum()),
        "correct_stage1_heads_retained": int(((values["stage1_rank"] == 1) & (values["stage2_rank"] == 1)).sum()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--arm", required=True, choices=("enveda-series", "np-series"))
    p.add_argument("--pilot", type=int, metavar="NATIVE_QUERIES", help="publish a signed native prefix separately")
    a = p.parse_args()
    out = a.data / "bench" / a.arm / ("incumbent-v1" if a.pilot is None else "incumbent-pilot-v1")
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as tmp:
            stage = Path(tmp)
            with usage.Scope(whole=True) as scope:
                result = assemble(a.data, a.arm, stage, a.pilot)
            receipt.write(stage / "manifest.json", result | {"scope": scope.report()})
            stage.rename(out)


if __name__ == "__main__":
    main()
