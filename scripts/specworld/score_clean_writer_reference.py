"""Project measured, V4-admitted donor evidence onto the exact clean Writer drawings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import morgan_cache, pack_morgan, tanimoto
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.formula_selector_fit import CORPUS_SHA, V4_CORPUS
from scripts.specworld.prepare_clean_writer_evidence import FORMAT as TARGET_FORMAT
from scripts.specworld.prepare_clean_writer_evidence import PANELS, ROW
from scripts.specworld.read_union_incumbent import _artifact, _read
from scripts.specworld.union_spectrum_views import NP500_RIGHT_SHA, NP500_WRONG_SHA

ANALOG = Path("tmp/analog_ctx_20261124")
ANALOG_SHA = {
    "w1": "d48c146fbe3fcf7bc337e9ac1972eff72dec6aced6eea69d7dbcb273360a7315",
    "h1": "c4d191bfb375227e86e05e025b57b5e6e349453e56c229ca144870f5e492b34d",
    "np500": "315040ce132f7299a4c65956fff05b9bf5da19a70b3f98f82632469831d260cd",
    "np500-perm": "9bee7f6469118868062aa67ab0ff91b8db56f4a1add09402f3f9a24a3339bbf3",
}
GUARD = Path("tmp/simdata_20261124/guard-v2/manifest.json")
GUARD_SHA = "137dffb5e5cbc34716bf6cec5185545ed93ebd3b31ab52c621ca16f311ab8704"
COVERAGE_SHA = "60a5f73530f0c94e1fb60063ae52cf3f51c737b72f5d7e89bffcf6ab7201631c"
FIELDS = ("ref_v4_exact_sim_max", "ref_v4_analog_weighted_morgan", "ref_v4_analog_joint_max")
COUNTS = ("ref_v4_exact_count", "ref_v4_analog_count")
FORMAT = "casmi-clean-writer-v4-measured-reference-v1"


def checked_slots(hits: pl.DataFrame, queries: pl.DataFrame, members: pl.DataFrame,
                  physical: pl.DataFrame, blocked_keys: pl.Series) -> pl.DataFrame:
    """Check same physical scan ownership and admit only the signed V4 public donor members."""
    allowed = (queries.select("qid", query_row="spectra").explode("query_row", empty_as_null=False))
    hits = (hits.with_columns(pl.col("qid").cast(pl.Int64)).join(queries.select("qid"), on="qid", how="semi"))
    if (hits.join(allowed, on=["qid", "query_row"], how="anti").height
            or hits.select("qid", "lib_row").is_duplicated().any()
            or hits.filter(~pl.col("sim").is_finite() | ~pl.col("sim").is_between(0., 1.00001)).height
            or any(hits.null_count().row(0))):
        raise ValueError("archived donor rows do not match the issued physical query bags")
    if hits.select("lib_row", "mol_id").join(physical.select("lib_row", "mol_id"), on=["lib_row", "mol_id"],
                                            how="anti").height:
        raise ValueError("a reference row belongs to another structure in the signed library")
    eligible = hits.join(members, on=["lib_row", "mol_id"], how="inner", validate="m:1")
    if eligible["metric_key"].is_in(blocked_keys.implode()).any():
        raise ValueError("signed V4 donor members crossed the structural embargo")
    return (eligible.join(physical.select("lib_row", "measured"), on="lib_row", validate="m:1")
            .filter("measured").sort(["qid", "sim", "lib_row"], descending=[False, True, False])
            .unique(["qid", "copy_root"], keep="first", maintain_order=True))


def panel_scores(rows: pl.DataFrame, slots: pl.DataFrame, fps: np.ndarray, index: dict[str, int]) -> pl.DataFrame:
    """Measured donor similarity and same/different-key structural support on the nominated literal rows."""
    values = np.full((len(rows), len(FIELDS)), np.nan, dtype=np.float32)
    counts = np.zeros((len(rows), len(COUNTS)), dtype=np.uint16)
    donors_by_q = slots.partition_by("qid", as_dict=True)
    for owners in rows.with_row_index("_row").partition_by("qid", maintain_order=True):
        donors = donors_by_q.get((owners["qid"][0],))
        if donors is None:
            continue
        position = owners["_row"].to_numpy()
        matches = owners["metric_key"].to_numpy()[:, None] == donors["metric_key"].to_numpy()
        similarity = donors["sim"].to_numpy()[None, :]
        f = fps[[index[name] for name in owners["smiles"]]]
        d = fps[[index[name] for name in donors["smiles"]]]
        comparables = ~matches & f.any(axis=1)[:, None] & d.any(axis=1)[None, :]
        weights = np.where(comparables, similarity ** 4, 0.0)
        denom = weights.sum(1)
        pair = tanimoto(f, d)
        counts[position, 0] = matches.sum(1)
        counts[position, 1] = comparables.sum(1)
        values[position, 0] = np.where(matches.any(1), np.where(matches, similarity, 0.0).max(1), np.nan)
        values[position, 1] = np.divide((weights * pair).sum(1), denom, out=np.full(len(position), np.nan),
                                        where=denom > 0)
        values[position, 2] = np.where(comparables.any(1), np.where(comparables, similarity * pair, 0.0).max(1), np.nan)
    return rows.with_columns(
        *(pl.Series(name, values[:, i]).fill_nan(None) for i, name in enumerate(FIELDS)),
        *(pl.Series(name, counts[:, i]) for i, name in enumerate(COUNTS)),
    )


def _archive_slots(data: Path, panel: str, query_meta: Path, reference_meta: dict, inputs: Inputs) -> pl.DataFrame:
    archive = data / ANALOG / "eval" / panel
    seal = _read(inputs, archive / "eval-pack.json", ANALOG_SHA[panel])
    old_inputs = seal["inputs"]
    if panel in ("w1", "np500-perm"):
        source_guard = old_inputs["guard"]
    else:
        coverage = _read(inputs, data / ANALOG / "coverage/coverage.json", COVERAGE_SHA)
        if old_inputs["donors"] != coverage["outputs"][f"{panel}-donors.parquet"]:
            raise ValueError("held donors do not bind the shared guarded search")
        source_guard = coverage["guard"]
    inputs.bind(data / GUARD, GUARD_SHA)
    if (seal["panel"] != panel or inputs.digests[str((data / GUARD).resolve())] != source_guard["guard"]
            or source_guard["mirrors"]["serving_meta"] != reference_meta):
        raise ValueError("historical similarities require their exact independent copy-guarded donor tape")
    if (panel == "np500-perm" and old_inputs["permutation"]["sha256"] != NP500_WRONG_SHA
            or panel == "np500" and old_inputs["np500"]["queries.parquet"]["sha256"] != NP500_RIGHT_SHA):
        raise ValueError("NP500 donor hits use another spectrum assignment")
    if panel != "w1":
        inputs.bind(query_meta, old_inputs["h1" if panel == "h1" else "np500"]["spectrum_meta"])
    return pl.read_parquet(inputs.bind(archive / "donors.parquet", seal["donors"]))


def run(data: Path, targets: Path, out: Path) -> dict:
    data, targets, out = map(check_unsealed, (data, targets, out))
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        root = data / V4_CORPUS
        guard = _read(inputs, root / "manifest.json", CORPUS_SHA)
        member_path = _artifact(inputs, root, guard, "donor-members.parquet")
        members = (pl.read_parquet(member_path, columns=["mol_id", "spectra"])
                   .explode("spectra", empty_as_null=False).rename({"spectra": "lib_row"}))
        keys = pl.read_parquet(_artifact(inputs, root, guard, "blocked-keys.parquet"))["metric_key"]
        blocked = np.load(_artifact(inputs, root, guard, "blocked-copy-scans.npy"), mmap_mode="r", allow_pickle=False)
        with np.load(_artifact(inputs, root, guard, "copy-components.npz"), allow_pickle=False) as components:
            roots = pl.DataFrame({"lib_row": components["scan"], "copy_root": components["root"]})
        if np.isin(members["lib_row"].to_numpy(), blocked).any():
            raise ValueError("V4 donor membership crosses the physical copy embargo")
        members = members.join(roots, on="lib_row", how="left", validate="1:1")
        if members["copy_root"].null_count():
            raise ValueError("a signed donor row lacks its physical V4 copy component")
        meta = data / "library/spectra_store/meta.parquet"
        meta_digest = guard["inputs"]["data/library/spectra_store/meta.parquet"]
        fields = ["mol_id", "high_res", "lib", "n_peaks"]
        physical = (pl.read_parquet(inputs.bind(meta, meta_digest),
                                    columns=fields).with_row_index("lib_row").cast({"lib_row": pl.Int64, "mol_id": pl.Int64})
                    .select("lib_row", "mol_id", measured=pl.col("high_res") & ~pl.col("lib").str.starts_with("enveda")
                            & ~pl.col("lib").eq("unknown") & (pl.col("n_peaks") > 0)))
        old_guard = _read(inputs, data / GUARD, GUARD_SHA)
        library = pl.scan_parquet(inputs.bind(data / "library/structures.parquet",
                                               old_guard["inputs"]["library/structures.parquet"])).select(
            pl.col("mol_id").cast(pl.Int64), "smiles", literal_key="key")
        summary = _read(inputs, targets / "manifest.json")
        if summary["format"] != TARGET_FORMAT:
            raise ValueError("expected clean Writer evidence target rosters")

        panels = {}
        parent = summary.get("role") == "original_comparative"
        if summary.get("role") is not None and not parent:
            raise ValueError("unsupported clean Writer evidence target role")
        for panel, (_, n_queries, n_rows, _) in PANELS.items():
            source = targets / panel
            spec = _read(inputs, source / "manifest.json", summary["panels"][panel]["manifest"])
            if parent:
                if spec.get("role") != summary["role"]:
                    raise ValueError("reference parent targets changed their signed drawing role")
                n_rows = spec["rows"]
            rows = pl.read_parquet(_artifact(inputs, source, spec, "slate.parquet"))
            queries = pl.read_parquet(_artifact(inputs, source, spec, "queries.parquet"))
            if len(rows) != n_rows or len(queries) != n_queries or tuple(rows.columns) != ROW:
                raise ValueError("the exact appended drawing or acquisition roster changed")
            query_meta = check_unsealed(Path(spec["store"])) / "meta.parquet"
            hits = _archive_slots(data, panel, query_meta, meta_digest, inputs)
            slots = checked_slots(hits, queries, members, physical, keys)
            names = library.join(slots.select("mol_id").unique().lazy(), on="mol_id", how="semi").collect()
            slots = slots.join(names, on="mol_id", how="left", validate="m:1")
            if (slots["smiles"].null_count() or slots["literal_key"].null_count()
                    or slots["literal_key"].is_in(keys.implode()).any()):
                raise ValueError("reference literal structure is missing or blocked")
            panels[panel] = (rows, slots)
        names = pl.concat([t["smiles"] for pair in panels.values() for t in pair]).unique().sort()
        cache = morgan_cache()
        ordered = cache.rows(names, workers=grant())
        bits, _, offsets = cache.arrays()
        fps = pack_morgan(bits, offsets, ordered)
        index = dict(zip(names, range(len(names)), strict=True))
        counts = {}
        for panel, (rows, slots) in panels.items():
            result = panel_scores(rows, slots, fps, index)
            result.write_parquet(stage / f"{panel}.parquet")
            counts[panel] = {
                "rows": len(result), "slots": len(slots), "queries_with_slots": slots["qid"].n_unique(),
                "exact_covered": int(result[COUNTS[0]].gt(0).sum()),
                "analog_covered": int(result[COUNTS[1]].gt(0).sum()),
            }
        report = {
            "format": FORMAT, "panels": counts, "inputs": inputs.digests, "usage": scope.report(),
            "scope": "V4 copy-safe measured analog slots",
            "role": "original_comparative" if parent else "clean_writer_append",
            "source": receipt.file_digest(Path(__file__)),
            "outputs": {p.name: receipt.file_digest(p) for p in sorted(stage.iterdir())},
        }
        receipt.write(stage / "report.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--targets", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(**vars(cli.parse_args()))["panels"]), flush=True)
