"""Prepare and read exposure-qualified, frozen writer K16 proposals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.e2s.ktrain import CostTables
from casmi.forward.resident_data import sealed_stamp
from casmi.isoformer.eval import _pack_read_batches
from casmi.metric import grouped_rr
from casmi.omni import data as odata
from scripts.forward_v3 import peak_features
from scripts.iso_unified.evaluate import paired
from scripts.path_ion_fit.inputs import CANDIDATE, EvalInput, _cells, _stage_panel, open_staged
from scripts.path_ion_full.audit import open_audit

C3 = Path("data/tmp/c3_rerank_20261126")
AUDIT = Path("data/tmp/path_ion_full_20261126/audit.json")
PORTFOLIO = Path("data/tmp/writer_analog_20261124/c3_portfolio_v4_24k/portfolio")
FIT = Path("data/tmp/omni_np_v4_20261125/corpus")
CORRECTED = Path("data/tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
PANELS = {"np500": 500, "clean_z": 738}
TILING = {"cands": 16, "max_units": 8, "eval_pairs": 240_000, "max_inst": 512}
IDS = ["qid", "ik14", "key", "formula", "writer_rank"]
PHYSICAL = ["panel", "bag_id", "qid", "row", "ik14"]
LL = "forward_v3_ll"


def read(path):
    return json.loads(path.read_text())


def checked(path, expected, bindings):
    actual = receipt.file_digest(path)
    if expected is not None and expected not in (actual, actual["sha256"]):
        raise ValueError(f"frozen evidence changed: {path}")
    bindings[str(path.resolve())] = actual
    return path


def same_rows(left, right, cols, context):
    selected = left.select(cols)
    if not selected.sort(cols).equals(right.select(cols).cast(selected.schema).sort(cols)):
        raise ValueError(f"{context} changed the frozen physical roster")


def admission(root, audit, bindings):
    guarded = open_audit(checked(audit, None, bindings))["fit_binding"]
    proof = read(checked(root / "exposure.json", None, bindings))
    bound = proof["inputs"]
    if proof["config"]["format"] != "c3-reader-exposure-v1":
        raise ValueError("missing independent C3 exposure proof")
    for role, name in (("corpus", "v4_corpus"), ("members", "v4_active_owners"), ("copy_closure", "v4_copy_veto")):
        if guarded[role] != bound[name]:
            raise ValueError(f"Forward-v3 and C3 exposure audit disagree on {role}")
    for name, no in PANELS.items():
        info = proof["config"]["panel"][name]
        if (info["queries"] != no or info["omni_overlap"]["v4_positive_truth_keys"] != 0
                or (name == "clean_z" and info["omni_overlap"]["missing_v4_copy_veto"] != 0)):
            raise ValueError(f"{name} has no exact positive-fit admission")
    owners = pl.scan_parquet(checked(FIT / "members.parquet", bound["v4_active_owners"], bindings)).filter(
        pl.col("spectra").list.len() > 0
    ).select("mol_id")
    aliases = owners.join(pl.scan_parquet(checked(CORRECTED, bound["corrected_corpus_keys"], bindings)).select(
        "mol_id", "key", "metric_key"
    ), on="mol_id", how="left", validate="1:1").collect()
    if aliases.height != guarded["inventory_owners"] or aliases["metric_key"].null_count():
        raise ValueError("fit-owner metric-key table is incomplete")
    active = pl.concat([aliases["key"], aliases["metric_key"].rename("key")]).drop_nulls().unique()
    protected = pl.read_parquet(checked(FIT / "blocked-keys.parquet", bound["v4_blocked_keys"], bindings),
                                columns=["metric_key"])["metric_key"]
    copies = np.load(checked(FIT / "blocked-copy-scans.npy", bound["v4_copy_veto"], bindings), allow_pickle=False)
    return proof, active, protected, copies


def native_geometry(folder, panel, source, bindings, frozen=None):
    native_path = folder / "native.json"
    native = read(checked(native_path, None if frozen is None else frozen[str(native_path.resolve())], bindings))
    cfg = native["config"]
    if (cfg["format"], cfg["panel"]) != ("c3-rerank-native-v1", panel):
        raise ValueError("C3 native pack belongs to a different panel")
    raw_meta = "np500_raw_meta" if panel == "np500" else "fwd_corpus_meta"
    for role, parent in (("pool_manifest", "pool"), ("pool", "candidates"), ("queries", "queries"),
                         ("spectrum_meta", raw_meta)):
        if native["inputs"][role] != source[parent]:
            raise ValueError(f"{panel} changed the signed native {role}")
    for name in ("table.parquet", "queries.parquet", "raw_peaks.npy", "build.json"):
        path = folder / name
        expected = native["outputs"][name]
        if frozen is not None and frozen[str(path.resolve())] != expected:
            raise ValueError(f"{panel} staged input differs from the native sealed output: {name}")
        checked(path, expected, bindings)
    return native


def native_panel(root, panel, source, roster, selected, bindings, *, max_rank=TILING["cands"]):
    folder = root / "native" / panel
    native = native_geometry(folder, panel, source, bindings)
    cfg = native["config"]
    count = read(checked(folder / "count.json", None, bindings))
    if count["geometry"] != bindings[str((folder / "native.json").resolve())] or tuple(count["basis"]["adducts"]) != tuple(cfg["adducts"]):
        raise ValueError("C3 count does not bind native geometry and acquisition vocabulary")
    for name, group in (("packed", "packed"), ("spectra", "packed_spectra")):
        for file, stamp in cfg[group].items():
            if sealed_stamp(folder / name / file) != stamp:
                raise ValueError(f"C3 packed record changed: {folder / name / file}")
    build_path = folder / "build.json"
    expected_build = native["outputs"]["build.json"]
    if count["basis"]["build"] not in (expected_build, expected_build["sha256"]):
        raise ValueError("C3 count does not bind the signed native build")
    built = read(build_path)
    edge_path = checked(folder / "edges.npz", count["output"], bindings)
    physical = pl.read_parquet(folder / "table.parquet")
    queries = pl.read_parquet(folder / "queries.parquet")
    same_rows(queries, roster, ["qid", "spectra"], panel)
    chosen = physical.filter(pl.col("writer_rank") <= max_rank)
    same_rows(chosen, selected, IDS, panel)
    if chosen["ok"].null_count() or not chosen["ok"].all() or (chosen["row"] < 0).any():
        raise ValueError(f"{panel} has a rejected physical drawing")
    clipped = chosen.join(selected.select(*IDS, "writer", "fit_seen"), on=IDS, validate="1:1").rename(
        {"writer_rank": "rank"}
    ).with_columns(bag_id=pl.col("qid")).sort("bag_id", "rank", "ik14")
    rows = clipped.select(*CANDIDATE, "writer", "fit_seen").with_row_index("cell_index").with_columns(panel=pl.lit(panel))
    bags = queries.select(bag_id=pl.col("qid"), qid=pl.col("qid"), spectra=pl.col("spectra"))
    store, spectra = PackedStore(folder / "packed"), PackedSpectra.load(folder / "spectra")
    cost = CostTables(store, spectra, edge_path)
    cells = _cells(rows, bags, spectra.kept, cost.frags, TILING["cands"], TILING["eval_pairs"], TILING["max_inst"])
    reader = odata.QueryReadSet(panel, store, spectra, cells, cands=TILING["cands"])
    exact = cost.instance_edges(reader.i_mol, reader.i_spec)
    if exact is None or not 0 < int(count["widest"]) <= 32:
        raise ValueError(f"{panel} has an uncounted instance or unsupported hit width")
    shapes, bucket = _pack_read_batches(reader, cost, **TILING, edge_counts=exact)
    packed_raw = np.load(folder / "raw_peaks.npy", mmap_mode="r", allow_pickle=False)
    colls = tuple(odata.QueryReadCollator(store, spectra, shape, raw_peaks=packed_raw) for shape in shapes)
    raw = Path(built["store"]).resolve()
    if raw != Path(cfg["store"]).resolve():
        raise ValueError("C3 native pack has a different measured spectrum source")
    for file, stamp in cfg["source_spectra"].items():
        if sealed_stamp(raw / file) != stamp:
            raise ValueError(f"C3 measured source changed: {raw / file}")
    src = EvalInput(panel, rows, bags, reader, shapes, bucket, colls, exact, tuple(cfg["adducts"]),
                    int(count["widest"]), bindings.copy())
    return src, raw


def prepare(root, audit, out):
    bindings = {}
    proof, active, protected, copies = admission(root, audit, bindings)
    pool_path = checked(root / "pool/pool.json", proof["inputs"]["pool"], bindings)
    pool = read(pool_path)
    candidates_path = checked(root / "pool/pool.parquet", proof["inputs"]["candidates"], bindings)
    queries_path = checked(root / "pool/queries.parquet", proof["inputs"]["queries"], bindings)
    if any(receipt.file_digest(p) != pool["outputs"][p.name] for p in (candidates_path, queries_path)):
        raise ValueError("the C3 pool and exposure proof bind different rows")
    candidates = pl.read_parquet(candidates_path).filter(pl.col("writer_rank") <= TILING["cands"])
    queries = pl.read_parquet(queries_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    plan = {}
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temp:
        path = Path(temp)
        for panel, total in PANELS.items():
            truth = pl.read_parquet(checked(PORTFOLIO / f"{panel}_meta.parquet",
                                            proof["inputs"][f"{panel}_roster"], bindings),
                                    columns=["qid", "pool", "key"]).with_columns(pl.col("qid").cast(pl.UInt32))
            if (len(truth) != total or truth["qid"].n_unique() != total or truth["key"].null_count()
                    or truth["key"].is_in(active.implode()).any() or not truth["key"].is_in(protected.implode()).all()):
                raise ValueError(f"{panel} does not close registered truth aliases against the exact fit")
            roster = queries.filter(panel=panel)
            same_rows(truth, roster, ["qid"], panel)
            scan_ids = roster["spectra"].explode(empty_as_null=False).drop_nulls().unique().to_numpy()
            if panel == "clean_z" and not np.isin(scan_ids, copies).all():
                raise ValueError("clean_z acquisitions escaped the signed corpus-copy veto")
            selected = candidates.filter(panel=panel).with_columns(
                fit_seen=pl.col("key").is_in(active.implode()) | pl.col("ik14").is_in(active.implode())
            )
            if (selected.select("qid", "key").is_duplicated().any() or not selected["writer"].is_finite().all()
                    or selected.group_by("qid").agg(pl.col("writer_rank").cast(pl.Int64).sort().alias("r")).filter(
                        pl.col("r") != pl.int_ranges(1, pl.col("r").list.len() + 1)
                    ).height):
                raise ValueError(f"{panel} writer K16 prefix is not a finite contiguous unique-key prefix")
            cfg = {"panel": panel, "roster": receipt.file_digest(queries_path), "selector": "writer_rank <= 16"}
            source, raw = native_panel(root, panel, proof["inputs"], roster, selected, bindings)
            stage = path / panel
            _stage_panel(stage, source, TILING)
            manifest = stage / "manifest.json"
            # The sidecar builder seals the final location of its raw and packed inputs. Its output path is relocatable.
            features = peak_features.build(raw, packed_eval_path(manifest), np.unique(source.read.i_spec), {
                "stage": receipt.file_digest(manifest), **cfg,
            }, path / f"{panel}-peaks")
            plan[panel] = {
                "stage": receipt.file_digest(manifest), "features": receipt.file_digest(path / f"{panel}-peaks/manifest.json"),
                "rows": len(source.rows), "queries": total, "active_queries": source.rows["qid"].n_unique(),
                "fit_candidate_rows": source.rows["fit_seen"].sum(),
                "physical_scans": features["selected_scans"], "instances": len(source.read.i_spec), "steps": len(source),
            }
        receipt.write(path / "preparation.json", {"format": "forward-v3-c3-k16-v1", "inputs": bindings, "panels": plan})
        path.rename(out)
    print(json.dumps(plan), flush=True)


def packed_eval_path(manifest):
    return Path(read(manifest)["spectra"])


def reciprocal_rank(table, meta, column):
    t = table.select("qid", "key", column).join(meta.select("qid", "truth_key"), on="qid", validate="m:1").sort("qid")
    ids = t["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]]) if len(ids) else np.zeros(0, np.int64)
    scores = np.zeros(len(meta))
    vals = grouped_rr(starts, (t["key"] == t["truth_key"]).to_numpy(), t[column].cast(pl.Float64).to_numpy(),
                      t["key"].to_numpy())
    scores[np.searchsorted(meta["qid"].to_numpy(), ids[starts])] = np.nan_to_num(vals)
    return scores


def report(prep, scores, out, audit, root):
    bindings = {}
    plan = read(checked(prep / "preparation.json", None, bindings))
    if plan["format"] != "forward-v3-c3-k16-v1":
        raise ValueError("unexpected K16 preparation")
    guard = plan["inputs"][str(audit.resolve())]
    checked(audit, guard, bindings)
    scored = read(checked(scores / "scores.json", None, bindings))
    if scored["binding"]["guard"] != guard:
        raise ValueError("scores use a different positive-corpus audit")
    if set(scored["panels"]) != set(PANELS):
        raise ValueError("missing signed C3 panel scores")
    proof_path = root / "exposure.json"
    proof = read(checked(proof_path, plan["inputs"][str(proof_path.resolve())], bindings))
    results = {}
    for panel, total in PANELS.items():
        native_geometry(root / "native" / panel, panel, proof["inputs"], bindings, frozen=plan["inputs"])
        p = prep / panel
        checked(p / "manifest.json", plan["panels"][panel]["stage"], bindings)
        stage = open_staged(p)
        seal = read(checked(scores / f"{panel}.json", scored["panels"][panel], bindings))
        expected = scored["binding"] | {
            "panel": panel,
            "stage": plan["panels"][panel]["stage"],
            "peaks": plan["panels"][panel]["features"],
        }
        if seal["binding"] != expected:
            raise ValueError("score receipt belongs to a different K16 experiment")
        values = pl.read_parquet(checked(scores / f"{panel}.parquet", seal["output"], bindings))
        same_rows(stage.rows, values, PHYSICAL, panel)
        if not values[LL].is_finite().all() or values.select(PHYSICAL).is_duplicated().any():
            raise ValueError("K16 score is missing or duplicated")
        rows = stage.rows.join(values.select(*PHYSICAL, LL), on=PHYSICAL, validate="1:1")
        meta_path = PORTFOLIO / f"{panel}_meta.parquet"
        meta = pl.read_parquet(checked(meta_path, plan["inputs"][str(meta_path.resolve())], bindings),
                               columns=["qid", "pool", "key"]).with_columns(pl.col("qid").cast(pl.UInt32)).rename(
            {"key": "truth_key"}
        ).sort("qid")
        same_rows(meta, stage.bags, ["qid"], panel)
        if len(meta) != total:
            raise ValueError("held query denominator changed")
        reach = rows.join(meta.select("qid", "truth_key"), on="qid", validate="m:1").filter(
            pl.col("key") == pl.col("truth_key")
        ).select("qid")
        reached = np.isin(meta["qid"].to_numpy(), reach["qid"].to_numpy())
        metrics = {}
        for name, raw in (("all_candidates", rows), ("unseen_candidates", rows.filter(~pl.col("fit_seen")))):
            ranked = raw.with_columns(rrf=1. / (10. + pl.col("rank").rank("ordinal").over("qid"))
                                      + 1. / (10. + pl.col(LL).rank("average", descending=True).over("qid")))
            rr = {label: reciprocal_rank(ranked, meta, arm) for label, arm in (("writer", "writer"), ("forward", LL),
                                                                                ("rrf", "rrf"))}
            if not np.array_equal(rr["writer"] > 0., reached):
                raise ValueError("candidate exposure filter changed an admitted truth's reach")
            groups = {"all": np.ones(total, dtype=bool)}
            if panel == "clean_z":
                groups.update({group: meta["pool"].to_numpy() == group for group in ("z_np", "z_other")})
            metrics[name] = {}
            for group, keep in groups.items():
                group_reached = keep & reached
                metrics[name][group] = {
                    "queries": int(keep.sum()), "reached": int(group_reached.sum()),
                    "mrr": {arm: float(x[keep].mean()) for arm, x in rr.items()},
                    "mrr_given_reach": {arm: float(x[group_reached].mean()) if group_reached.any() else None
                                        for arm, x in rr.items()},
                    "strict_top1": {arm: float((x[keep] == 1).mean()) for arm, x in rr.items()},
                    "delta_rrf_vs_writer": paired((rr["rrf"] - rr["writer"])[keep], meta["qid"].to_numpy()[keep]),
                }
        results[panel] = {"admission": plan["panels"][panel], "score_wall_s": seal["wall_s"],
                          "score_peak_gib": seal["peak_gib"], "matching": seal["matching"], "reads": metrics}
    out.mkdir(parents=True, exist_ok=False)
    return {"format": "forward-v3-c3-k16-report-v1", "input_digests": bindings, "results": results,
            "checkpoint": scored["binding"]["checkpoint"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    build = sub.add_parser("prepare")
    build.add_argument("--root", type=Path, default=C3)
    build.add_argument("--audit", type=Path, default=AUDIT)
    build.add_argument("--out", type=Path, required=True)
    readout = sub.add_parser("report")
    for name in ("prep", "scores", "out"):
        readout.add_argument(f"--{name}", type=Path, required=True)
    readout.add_argument("--audit", type=Path, default=AUDIT)
    readout.add_argument("--root", type=Path, default=C3)
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.audit, args.out)
    else:
        with usage.Scope() as scope:
            result = report(args.prep, args.scores, args.out, args.audit, args.root)
        receipt.write(args.out / "report.json", result | {"usage": scope.report()})
        print(json.dumps(result["results"]), flush=True)


if __name__ == "__main__":
    main()
