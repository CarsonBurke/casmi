"""Resume the signed W1 FP16 ABSENT read from whole-query geometry shards."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.isoformer.c3_router import BACKBONE_SHA, MODEL_SHA, probabilities, request_table
from scripts.kaggle.c3_router_full_fp16 import BACKBONE, HEAD, KEY, TABLE, _require

N_SHARDS = 12


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _score_inputs(out: Path) -> dict:
    source = _read(out / "prepare.json")
    roots = source["inputs"]
    for path, key in ((HEAD, "checkpoint"), (BACKBONE, "backbone"), (TABLE / "count.json", "count"),
                      (TABLE / "build.json", "baseline_build"), (TABLE / "queries.parquet", "physical_queries")):
        _require(path, roots[key])
    if roots["checkpoint"]["sha256"] != MODEL_SHA or roots["backbone"]["sha256"] != BACKBONE_SHA:
        raise ValueError("the independently admitted Omni backbone or Stage3 head changed")
    return source["outputs"]


def _geometry(table, query, slate):
    from casmi.e2s.kpack import PackedSpectra, PackedStore
    from casmi.e2s.ktrain import CostTables
    from casmi.isoformer.eval import _pack_read_batches
    from casmi.isoformer.serve import select_slate
    from casmi.omni.data import QueryReadSet

    rows, cells, cands = select_slate(table, query, slate, False)
    store = PackedStore(TABLE / "packed")
    spectra = PackedSpectra.load(TABLE / "spectra")
    ct = CostTables(store, spectra, TABLE / "edges.npz")
    rs = QueryReadSet("w1-fp16-recovery", store, spectra, cells, cands=cands)
    shapes, buckets = _pack_read_batches(rs, ct, cands, max_units=1, eval_pairs=750000,
                                         edge_counts=ct.instance_edges(rs.i_mol, rs.i_spec))
    qids = rows["qid"].to_numpy()[rs.cell[rs.u_off[:-1]]]
    return qids, shapes, buckets


def stage(original: Path, assignment: Path, reference: Path, out: Path) -> dict:
    """Seal complete ordered shard slates and their native chosen shapes."""
    out.mkdir(exist_ok=False)
    for name in ("prepare.json", "slate.parquet", "queries.parquet", "guard.parquet", "old-probabilities.parquet"):
        (out / name).symlink_to((original / name).resolve())
    inputs = _score_inputs(out)
    geo_receipt = assignment.with_name("recovery-geometry.json")
    geo = _read(geo_receipt)
    _require(assignment, geo["outputs"][assignment.name])
    _require(out / "slate.parquet", geo["inputs"]["plan"])
    archive = pl.read_parquet(_require(out / "slate.parquet", inputs["slate.parquet"]))
    sample = pl.read_parquet(reference, columns=[*KEY, "score", "z_absent"])
    if len(sample["qid"].unique()) != 32 or not archive.join(sample.select("qid").unique(), on="qid", how="semi",
                                                            maintain_order="left").equals(sample.select(*KEY).cast(
                                                                archive.schema)):
        raise ValueError("the parity tape must use the original 32 complete ordered bags")
    sample.write_parquet(out / "reference.parquet")
    assignments = pl.read_parquet(assignment)
    if assignments["qid"].is_duplicated().any() or not assignments.select("qid").sort("qid").equals(
            archive.select("qid").unique().sort("qid")) or sorted(assignments["shard"].unique()) != list(range(N_SHARDS)):
        raise ValueError("shards do not partition the exact signed scored bag roster")
    table = pl.read_parquet(TABLE / "table.parquet", columns=[*KEY, "formula", "row", "ok"])
    query = pl.read_parquet(_require(out / "queries.parquet", inputs["queries.parquet"]))
    stats = []
    for i in range(N_SHARDS):
        shard = out / f"shard-{i:02}"
        shard.mkdir()
        ids = assignments.filter(pl.col("shard") == i).select("qid")
        slate = archive.join(ids, on="qid", how="semi", maintain_order="left")
        keys, shapes, buckets = _geometry(table, query, slate)
        slate.write_parquet(shard / "slate.parquet")
        pl.DataFrame({"qid": keys, "bucket": buckets}).write_parquet(shard / "geometry.parquet")
        hist = np.bincount(buckets)
        stats.append({"shard": i, "queries": len(ids), "rows": len(slate), "histogram": hist.tolist(),
                      "shapes": [asdict(s) for s in shapes]})
    proof = receipt.receipt({"prepare": out / "prepare.json", "geometric_census": geo_receipt,
                             "assignments": assignment, "reference": reference, "code": Path(__file__)},
                            {"parts": stats})
    files = [out / "reference.parquet", *out.glob("shard-*/*.parquet")]
    proof["outputs"] = {str(f.relative_to(out)): receipt.file_digest(f) for f in files}
    receipt.write(out / "geometry.json", proof)
    print({"shards": len(stats), "rows": sum(s["rows"] for s in stats), "bags": sum(s["queries"] for s in stats)},
          flush=True)
    return proof


def _shape_plan(out: Path, shard: int, geometry: dict) -> tuple[pl.DataFrame, tuple]:
    from casmi.omni.contracts import OmniShape

    f = out / f"shard-{shard:02}" / "geometry.parquet"
    mapping = pl.read_parquet(_require(f, geometry["outputs"][str(f.relative_to(out))]))
    shapes = tuple(OmniShape(**s) for s in geometry["config"]["parts"][shard]["shapes"])
    return mapping, shapes


def _configure() -> None:
    import torch

    from casmi.isoformer import model as architecture
    from casmi.isoformer.kaggle_serve import configure_fp16

    configure_fp16()
    architecture._can_flex = lambda _: False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    architecture.IsoFormer.compile_hot_blocks = lambda _: None
    device_bytes = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., 13.5 * 2**30 / device_bytes))


def _run(slate: Path, output: Path, shape_by_qid: dict):
    """Apply the actually selected shape to each scored bag, including partial parity reads."""
    from casmi.isoformer import serve

    drawn = pl.read_parquet(slate, columns=[*KEY])
    qids = drawn["qid"].to_numpy()

    def layout(rs, _ct, cands, *, max_units, **_kwargs):
        if max_units != 1 or cands != 128:
            raise ValueError("recovery requires complete one-unit, 128-wide Stage3 evaluations")
        rs.ends = np.arange(1, len(rs) + 1, dtype=np.int64)
        shapes = [shape_by_qid[int(q)] for q in qids[rs.cell[rs.u_off[:-1]]]]
        used = {s: i for i, s in enumerate(dict.fromkeys(shapes))}
        return tuple(used), np.array([used[s] for s in shapes], dtype=np.int64)

    with patch.object(serve, "_pack_read_batches", layout):
        report = serve.score_packed(HEAD, TABLE, output, slate=slate, backbone=BACKBONE,
                                    backbone_sha=BACKBONE_SHA, workers=2, max_units=1, compile_iso=False)
    scores = pl.read_parquet(output, columns=[*KEY, "score", "z_absent"])
    if not scores.select(*KEY).cast(drawn.schema).equals(drawn):
        raise ValueError("the scorer reordered, omitted or added a candidate drawing")
    return scores, report


def _stage_proof(out: Path) -> dict:
    g = out / "geometry.json"
    plan = _read(g)
    _require(out / "prepare.json", plan["inputs"]["prepare"])
    _require(Path(__file__), plan["inputs"]["code"])
    _score_inputs(out)
    return plan


def _shape_dictionary(mapping: pl.DataFrame, shapes: tuple) -> dict:
    return {int(q): shapes[b] for q, b in mapping.iter_rows()}


def parity(out: Path) -> dict:
    """Score the unchanged 32-case FP16 tape in the actual full shard geometries."""
    g = _stage_proof(out)
    f = out / "reference.parquet"
    expected = pl.read_parquet(_require(f, g["outputs"][f.name]))
    s = out / "parity-slate.parquet"
    expected.select(*KEY).write_parquet(s)
    shapes_used = {}
    for i in range(N_SHARDS):
        mapping, shapes = _shape_plan(out, i, g)
        mapping = mapping.join(expected.select("qid").unique().cast({"qid": mapping.schema["qid"]}), on="qid", how="semi")
        shapes_used.update(_shape_dictionary(mapping, shapes))
    if len(shapes_used) != 32:
        raise ValueError("incomplete coverage of the 32 original parity bags")
    _configure()
    raw = out / "parity-scores.parquet"
    with usage.Scope() as scope:
        scores, result = _run(s, raw, shapes_used)
    actual_p = probabilities(scores)["p_absent"].to_numpy()
    expected_p = probabilities(expected)["p_absent"].to_numpy()
    chosen = float(_read(out / "prepare.json")["config"]["n_bags"] // 5)
    old = pl.read_parquet(out / "old-probabilities.parquet")["p_absent"].drop_nulls().sort(descending=True)
    cutoff = float(old[int(chosen) - 1])
    result |= {"exact_float64_probabilities": bool(np.array_equal(actual_p.view(np.uint64), expected_p.view(np.uint64))),
               "max_probability_delta": float(np.abs(actual_p - expected_p).max()),
               "cutoff_crossings": int(((actual_p >= cutoff) != (expected_p >= cutoff)).sum()),
               "max_score_delta": float((scores["score"] - expected["score"]).abs().max()),
               "max_absent_logit_delta": float((scores["z_absent"] - expected["z_absent"]).abs().max()),
               "shape_count": len(set(shapes_used.values())), "scope": scope.report()}
    proof = receipt.receipt({"geometry": out / "geometry.json", "reference": f, "score": raw}, result)
    receipt.write(out / "parity.json", proof)
    print(result, flush=True)
    if not result["exact_float64_probabilities"]:
        raise ValueError("shard FP16 changed the bound ABSENT probabilities")
    return proof


def _admitted(out: Path) -> dict:
    binding = out / "parity.json"
    checked = _read(binding)
    _require(out / "geometry.json", checked["inputs"]["geometry"])
    _require(out / "parity-scores.parquet", checked["inputs"]["score"])
    if checked["config"]["units"] != 32 or not checked["config"]["exact_float64_probabilities"]:
        raise ValueError("sharded scoring requires the exact signed 32-case parity check")
    return checked


def score_shard(out: Path, shard_id: int) -> dict:
    """Publish a signed finite score for one complete shard, or verified reuse."""
    g = _stage_proof(out)
    _admitted(out)
    d = out / f"shard-{shard_id:02}"
    slate, raw, p, proof = (d / name for name in ("slate.parquet", "scores.parquet", "prob.parquet", "receipt.json"))
    _require(slate, g["outputs"][str(slate.relative_to(out))])
    if proof.exists():
        sealed = _read(proof)
        for path, name in ((out / "parity.json", "parity"), (slate, "slate"), (raw, "scores"), (p, "probabilities")):
            _require(path, sealed["inputs"][name])
        return sealed
    mapping, shapes = _shape_plan(out, shard_id, g)
    with usage.Scope() as scope:
        scores, report = _run(slate, raw, _shape_dictionary(mapping, shapes))
        prob = probabilities(scores)
        if not prob.select("qid").cast({"qid": mapping.schema["qid"]}).sort("qid").equals(mapping.select("qid").sort("qid")):
            raise ValueError("shard probability coverage does not match its signed planned qids")
        prob.write_parquet(p)
    info = receipt.receipt({"parity": out / "parity.json", "slate": slate, "scores": raw, "probabilities": p},
                           report | {"shard": shard_id, "scope": scope.report()})
    receipt.write(proof, info)
    print({"shard": shard_id, "wall_s": report["wall_s"], "gpu_event_s": report["omni_event_s"] + report["iso_event_s"],
           "reserved_bytes": report["reserved_bytes"]}, flush=True)
    return info


def combine(out: Path) -> dict:
    """Apply one global quota only after all signed shard probabilities exist."""
    plan = _stage_proof(out)
    _admitted(out)
    inputs = _score_inputs(out)
    raw_parts, p_parts, receipts = [], [], {}
    for i in range(N_SHARDS):
        d = out / f"shard-{i:02}"
        seal = d / "receipt.json"
        actual = _read(seal)
        if actual["config"]["shard"] != i:
            raise ValueError("wrong shard receipt")
        _require(out / "parity.json", actual["inputs"]["parity"])
        _require(d / "slate.parquet", actual["inputs"]["slate"])
        raw_parts.append(pl.read_parquet(_require(d / "scores.parquet", actual["inputs"]["scores"])))
        p_parts.append(pl.read_parquet(_require(d / "prob.parquet", actual["inputs"]["probabilities"])))
        receipts[f"shard_{i:02}"] = seal
    queries = pl.read_parquet(_require(out / "queries.parquet", inputs["queries.parquet"]))
    guard = pl.read_parquet(_require(out / "guard.parquet", inputs["guard.parquet"]))
    slate = pl.read_parquet(_require(out / "slate.parquet", inputs["slate.parquet"]))
    merged = pl.concat(raw_parts)
    if len(merged) != len(slate):
        raise ValueError("incorrect total candidate draw count")
    raw = slate.join(merged.cast({k: slate.schema[k] for k in KEY}), on=KEY, how="left",
                     maintain_order="left", validate="1:1")
    prob = pl.concat(p_parts).sort("qid")
    if (not raw["score"].is_finite().fill_null(False).all() or not prob["p_absent"].is_finite().fill_null(False).all()
            or not prob.select("qid").cast({"qid": queries.schema["qid"]}).equals(
                queries.filter(pl.col("spectra").list.len() > 0).select("qid").sort("qid"))):
        raise ValueError("full probability or candidate coverage does not match the signed readable W1 roster")
    outputs = {"full-scores-fp16.parquet": raw, "probabilities-fp16.parquet": prob,
               "guarded-requests-fp16.parquet": request_table(prob, queries, guard)}
    for filename, frame in outputs.items():
        frame.write_parquet(out / filename)
    stats = {"guarded_requests": len(outputs["guarded-requests-fp16.parquet"]), "rows": len(raw), "units": len(prob),
             "shards": len(receipts)}
    result = receipt.receipt({"prepare": out / "prepare.json", "geometry": out / "geometry.json",
                              "parity": out / "parity.json"} | receipts, stats)
    if sum(part["rows"] for part in plan["config"]["parts"]) != len(raw):
        raise ValueError("shard census disagrees with complete scored rows")
    result["outputs"] = {name: receipt.file_digest(out / name) for name in outputs}
    receipt.write(out / "score.json", result)
    print(stats, flush=True)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    phases = p.add_subparsers(dest="phase", required=True)
    for name in ("stage", "parity", "shards", "combine"):
        sub = phases.add_parser(name)
        sub.add_argument("--out", required=True, type=Path)
        if name == "stage":
            for arg in ("original", "assignment", "reference"):
                sub.add_argument(f"--{arg}", required=True, type=Path)
        if name == "shards":
            sub.add_argument("ids", nargs="+", type=int, choices=range(N_SHARDS))
    args = vars(p.parse_args())
    phase = args.pop("phase")
    if phase == "shards":
        out = args["out"]
        _admitted(out)
        _configure()
        for i in args["ids"]:
            score_shard(out, i)
    else:
        {"stage": stage, "parity": parity, "combine": combine}[phase](**args)


if __name__ == "__main__":
    main()
