"""Pack and score sealed np500 candidates with the guarded Stage 2 IsoFormer.

Pack the graph and acquisition tables in a CPU scope. The GPU scope counts kinetic
edges and reads candidate chunks against the same frozen baseline anchors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import polars as pl

from casmi import receipt, usage
from casmi.cache import locked
from scripts.editsearch.c3_inputs import ROOT

KEY = ("panel", "qid", "ik14")
NP500 = "np500"
CTX_K = 32
CHECKPOINT = ROOT / "runs/isoformer/stage2-full/ema_s1_step3411.pt"
BACKBONE = ROOT / "runs/omni/ladder/omni-kin2/ema_2822.pt"
PANEL = ROOT / "data/bench/np-series/input-v1"
ROSTER = ROOT / "data/tmp/verifier_20261122/np500/queries.parquet"
SERIES = ROOT / "data/bench/series-guard/v2/manifest.json"
APPROVED = {
    "checkpoint": "5cec0e14f8b8ad4db8347b86ec2b26309ba0484cfd8d12e2b9eeb39d52178d47",
    "backbone": "a8080551edb8dbe8f2802fd99456336f1a5f770794d8fd44c3cbda50ebff8b52",
    "panel": "9775a55694d0a2d7e277971d10cd2dbfd911d2879f644fa865b61b1db2b2614b",
    "roster": "f1b9a946869b50f3da0158bdb2346fa0f5f9749732b8eea781bcea88a7d9449a",
    "series": "5944a2d6b7bf18af3cb40c449f48819bae6f533f6f17525962c269532bb56627",
}


def approved_files(checkpoint: Path, backbone: Path) -> dict[str, Path]:
    files = {"checkpoint": checkpoint, "backbone": backbone, "panel": PANEL / "manifest.json", "roster": ROSTER,
             "series": SERIES}
    for role, path in files.items():
        if receipt.file_digest(path)["sha256"] != APPROVED[role]:
            raise ValueError(f"{role} is outside the approved np500 Stage 2 binding: {path}")
    return files


def _sealed_output(path: Path, expected: dict) -> None:
    actual = receipt.file_digest(path)
    if any(expected.get(field) != value for field, value in actual.items()):
        raise ValueError(f"{path} changed after sealing")


def _acquisitions() -> Path:
    release = json.loads((PANEL / "manifest.json").read_text())
    for name, expected in release["outputs"].items():
        if name.startswith("input/spectra_store/"):
            _sealed_output(PANEL / name, expected)
    return PANEL / "input/spectra_store"


def bound_queries(inputs: Path) -> tuple[pl.DataFrame, Path]:
    """Read the acquisition list from the sealed C3 panel and match every row to the certified roster."""
    stage = inputs / "panels.json"
    manifest = json.loads((inputs / "manifest.json").read_text())
    stage_digests = [d for p, d in manifest["inputs"].items() if Path(p).name == stage.name]
    if stage_digests != [receipt.file_digest(stage)]:
        raise ValueError("C3 manifest does not bind the panel receipt")
    panel = json.loads(stage.read_text())
    query = inputs / "queries.parquet"
    for saved in (manifest, panel):
        _sealed_output(query, saved["outputs"][query.name])
    scans = _acquisitions()
    if Path(panel["config"]["spectra"][NP500]).resolve() != scans.resolve():
        raise ValueError("C3 np500 names a different acquisition store")
    queries = (pl.scan_parquet(query).filter(panel=NP500).select(pl.col("qid").cast(pl.Int64), "spectra")
               .sort("qid").collect())
    roster = pl.read_parquet(ROSTER).select(pl.col("qid").cast(pl.Int64), "spectra").sort("qid")
    if queries.height != 500 or not queries.equals(roster):
        raise ValueError("C3 does not bind the 500 certified np500 acquisition bags")
    return queries, scans


def _np500_rows(rows: pl.DataFrame, description: str) -> pl.DataFrame:
    if rows.is_empty() or rows["panel"].null_count() or (rows["panel"] != NP500).any():
        raise ValueError(f"{description} must contain exclusively np500 rows")
    rows = rows.with_columns(pl.col("qid").cast(pl.Int64))
    keys = rows.select(KEY)
    if sum(keys.null_count().row(0)) or keys.is_duplicated().any():
        raise ValueError(f"{description} has invalid or duplicate physical IDs")
    return rows


def _slate(candidates: pl.DataFrame, anchors: pl.DataFrame, queries: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows = _np500_rows(candidates.select(*KEY, "smiles"), "candidate table")
    if rows["smiles"].null_count() or rows.filter(pl.col("smiles").str.len_chars() == 0).height:
        raise ValueError("candidate table has a missing drawing")
    if rows.select("qid").join(queries.select("qid"), on="qid", how="anti").height:
        raise ValueError("candidate table addresses a query outside the np500 roster")
    base = _np500_rows(anchors.select(*KEY, pl.col("score").cast(pl.Float64)), "baseline anchor table")
    if base.select("qid").join(queries.select("qid"), on="qid", how="anti").height:
        raise ValueError("baseline anchor table addresses a query outside the np500 roster")
    base = base.join(rows.select("qid").unique(), on="qid", how="semi")
    if base.join(rows.select(KEY), on=KEY, how="anti").height:
        raise ValueError("candidate table must include the frozen baseline anchor rows")
    base = (base.filter(pl.col("score").is_finite()).sort("qid", "score", "ik14", descending=[False, True, False])
            .group_by("qid", maintain_order=True).head(CTX_K))
    return rows.sort(KEY).drop("panel"), base.drop("panel")


def _artifacts(directory: Path) -> list[Path]:
    return [directory / name for name in ("table.parquet", "queries.parquet", "anchors.parquet", "build.json",
                                           "packed/packed.json", "packed/source_rows.npy")] + sorted(
        p for p in (directory / "spectra").iterdir() if p.is_file()
    )


def prepare(args: argparse.Namespace) -> None:
    from casmi.compile_cache import grant
    from casmi.e2s.kpack import pack_store
    from casmi.omni.evaluate import prepare as prepare_table
    from casmi.omni.evaluate import readable_spectra
    from casmi.omni.serve import FWD_V2_PACKING
    from casmi.spectra import SpectrumStore

    files = approved_files(args.checkpoint, args.backbone)
    queries, scans = bound_queries(args.inputs)
    rows, anchors = _slate(pl.read_parquet(args.candidates, columns=[*KEY, "smiles"]),
                           pl.read_parquet(args.anchors, columns=[*KEY, "score"]), queries)
    queries = queries.join(rows.select("qid").unique(), on="qid", how="semi", maintain_order="left")
    store = SpectrumStore(scans)
    physical = queries["spectra"].explode(empty_as_null=False).to_numpy()
    if not readable_spectra(store, FWD_V2_PACKING["high_res_only"])[physical].all():
        raise ValueError("the locked IsoFormer panel contains an unreadable acquisition")
    files |= {"candidates": args.candidates, "anchor_scores": args.anchors, "c3_manifest": args.inputs / "manifest.json",
              "c3_panels": args.inputs / "panels.json", "c3_queries": args.inputs / "queries.parquet"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with usage.Scope() as scope, TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}.") as work:
        stage = Path(work) / "table"
        native = prepare_table(rows, queries, store, SimpleNamespace(**FWD_V2_PACKING), workers=grant())
        pack_store([(native.mols, int(i)) for i in native.rows], stage / "packed", threads=grant())
        native.t.write_parquet(stage / "table.parquet")
        native.q.write_parquet(stage / "queries.parquet")
        native.spectra.save(stage / "spectra")
        anchors.write_parquet(stage / "anchors.parquet")
        build = native.summary | {"inputs": {k: receipt.file_digest(f) for k, f in files.items()}}
        receipt.write(stage / "build.json", build)
        outcomes = {str(p.relative_to(stage)): receipt.file_digest(p) for p in _artifacts(stage)}
        config = {"panel": NP500, "ctx_k": CTX_K, "rows": rows.height, "anchors": anchors.height, "artifacts": outcomes,
                  "scope": scope.report()}
        receipt.write(stage / "prepare.json", receipt.receipt(files, config))
        stage.rename(args.out)


def _verified_pack(prepared: Path, files: dict[str, Path]) -> Path:
    preparation = prepared / "prepare.json"
    saved = json.loads(preparation.read_text())
    config = saved["config"]
    if (config["panel"], config["ctx_k"]) != (NP500, CTX_K):
        raise ValueError("prepared wire is outside the np500 frozen-anchor protocol")
    for role, path in files.items():
        if saved["inputs"].get(role) != receipt.file_digest(path):
            raise ValueError(f"prepared wire addresses another {role}")
    artifacts = {str(p.relative_to(prepared)): p for p in _artifacts(prepared)}
    if artifacts.keys() != config["artifacts"].keys():
        raise ValueError("prepared IsoFormer wire artifacts do not match its receipt")
    for name, path in artifacts.items():
        _sealed_output(path, config["artifacts"][name])
    return preparation


def score(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    from casmi.cuda_graph import use_expandable_segments
    from casmi.e2s.kpack import within
    from casmi.e2s.ktrain import keys_of
    from casmi.isoformer.eval import score_table
    from casmi.omni.evaluate import count, network_config, read_cells
    from casmi.spectra import SpectrumStore

    files = approved_files(args.checkpoint, args.backbone)
    preparation = _verified_pack(args.prepared, files)
    queries = pl.read_parquet(args.prepared / "queries.parquet")
    roster = pl.read_parquet(ROSTER).select(pl.col("qid").cast(pl.Int64), "spectra").sort("qid")
    wanted = roster.join(queries.select("qid"), on="qid", how="semi", maintain_order="left")
    if queries.is_empty() or not queries.equals(wanted):
        raise ValueError("prepared wire's np500 acquisition bags differ from the certified roster")

    saved = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    linked = Path(saved["backbone_ckpt"])
    linked = linked if linked.is_absolute() else ROOT / linked
    if linked.exists() and receipt.file_digest(linked)["sha256"] != APPROVED["backbone"]:
        raise ValueError("IsoFormer links to a different backbone")
    if not saved["model_config"]["comparative"] or saved["model_config"]["ctx_k"] != CTX_K:
        raise ValueError("the Stage 2 checkpoint does not implement the frozen context size")
    del saved
    backbone = torch.load(args.backbone, map_location="cpu", mmap=True, weights_only=False)
    adducts = tuple(backbone["omni"]["adducts"])
    del backbone
    if adducts != tuple(SpectrumStore(_acquisitions()).adducts.names):
        raise ValueError("the np500 acquisition vocabulary differs from the guarded backbone")
    use_expandable_segments()
    if not torch.cuda.is_available():
        raise RuntimeError("IsoFormer Stage 2 requires a CUDA lease")

    table = pl.read_parquet(args.prepared / "table.parquet")
    keys = ("qid", "ik14")
    anchors = args.prepared / "anchors.parquet"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}.") as work:
        raw = Path(work) / "raw.parquet"
        cells = read_cells(table, queries)
        scans_per_cell = np.diff(cells.spec_off)[cells.query]
        rows = np.repeat(cells.row, scans_per_cell)
        scans = cells.spec[np.repeat(cells.spec_off[cells.query], scans_per_cell) + within(scans_per_cell)]
        instances = np.unique(keys_of(rows, scans))
        if len(cells.cell):
            cfg = network_config(args.backbone, None)
            with locked(args.prepared / ".iso-count.lock"):
                count(args.prepared, cfg, adducts, instances, lambda line: print(line, flush=True))
            score_table(args.checkpoint, args.prepared, raw, mode="fixed-ctx", proposal_path=anchors, max_units=1,
                        backbone_ckpt=args.backbone)
            values = pl.read_parquet(raw)
            if not values.select(keys).equals(table.select(keys)):
                raise ValueError("native IsoFormer results changed physical candidate order or coverage")
            if values.filter(pl.col("scored_by_iso") & ~pl.col("score").is_finite().fill_null(False)).height:
                raise ValueError("native IsoFormer produced a nonfinite score for a supported candidate")
        else:
            values = table.select(keys).with_columns(score=pl.lit(None, pl.Float64), ll_weighted=pl.lit(None, pl.Float64),
                                                       r_iso=pl.lit(None, pl.Float64), w_ll=pl.lit(None, pl.Float64),
                                                       scored_by_iso=pl.lit(False))
        output = values.with_columns(panel=pl.lit(NP500)).rename({"score": "iso"}).select(*KEY, pl.exclude(KEY))
        out = Path(work) / "scores.parquet"
        output.write_parquet(out)
        out.replace(args.out)
    files |= {"prepare": preparation, "anchor_table": anchors, "scores": args.out}
    if len(cells.cell):
        files["edges"] = args.prepared / "edges.npz"
    config = {"panel": NP500, "context": "fixed baseline anchors", "ctx_k": CTX_K, "max_units": 1,
              "anchor_source": json.loads(preparation.read_text())["inputs"]["anchor_scores"],
              "rows": table.height, "scored_rows": int(output["scored_by_iso"].sum()), "instances": len(instances),
              "scope": scope.report()}
    receipt.write(args.out.with_suffix(".json"), receipt.receipt(files, config))
    print(json.dumps(config), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, function in (("prepare", prepare), ("score", score)):
        stage = sub.add_parser(name)
        stage.set_defaults(run_stage=function)
        stage.add_argument("--out", type=Path, required=True)
        stage.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
        stage.add_argument("--backbone", type=Path, default=BACKBONE)
        if name == "prepare":
            stage.add_argument("--inputs", type=Path, required=True)
            stage.add_argument("--candidates", type=Path, required=True)
            stage.add_argument("--anchors", type=Path, required=True)
        else:
            stage.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    args.run_stage(args)


if __name__ == "__main__":
    main()
