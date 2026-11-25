"""Bind exact Stage 3 scorer inputs and convert native bag scores into paired eval receipts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.omni.startup import file_identity
from scripts.iso_unified.evaluate import CANDIDATE_ID, signed
from scripts.iso_unified.pack_w1 import file_stamps

SCORE_ID = ("bag_id", "qid", "ik14")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def frozen(path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    meta = read(path / "eval.json")
    return tuple(pl.read_parquet(signed(path / f, meta["outputs"][f]))
                 for f in ("bags.parquet", "lists_s3.parquet"))


def counts_cover(counts: Path, candidates: pl.DataFrame, bags: pl.DataFrame) -> int:
    from casmi.e2s.ktrain import keys_of

    cells = (candidates.filter("ok").select("bag_id", "row").unique().join(
        bags.select("bag_id", "spectra"), on="bag_id", how="inner", validate="m:1")
        .explode("spectra", empty_as_null=False).drop_nulls("spectra"))
    keys = np.unique(keys_of(cells["row"].to_numpy(), cells["spectra"].to_numpy()))
    with np.load(counts, allow_pickle=False) as pack:
        have = pack["keys"]
        at = np.searchsorted(have, keys)
        if (len(have) == 0 and len(keys)) or np.any(at == len(have)) or not np.array_equal(have[at], keys):
            raise ValueError(f"{counts}: missing candidate/scan edge counts")
    return len(keys)


def evidence_stamps(table: Path) -> dict:
    from casmi.spectra import CORPUS

    raw = table / "raw_peaks.npy"
    if raw.is_file():
        return file_stamps(table) | {"raw_peaks.npy": file_identity(raw)}
    store = read(table / "build.json").get("store")
    source = (Path(store) if store else CORPUS / "spectra_store") / "peak_off.npy"
    return file_stamps(table) | {str(source.resolve()): file_identity(source)}


def project_w1(rows: pl.DataFrame, table: pl.DataFrame) -> pl.DataFrame:
    joined = rows.join(table.select("qid", "ik14", "source", "source_row", packed_row="row"),
                       left_on=("qid", "ik14", "source", "row"), right_on=("qid", "ik14", "source", "source_row"),
                       how="left", validate="m:1", maintain_order="left")
    if joined["packed_row"].null_count():
        raise ValueError("the count projection is missing a frozen W1 nomination")
    return joined.with_columns(row=pl.col("packed_row"), source=pl.lit("w1-packed")).drop("packed_row")


def stage(eval_pack: Path, table: Path, out: Path) -> dict:
    from casmi.e2s.kpack import rows_id
    from casmi.omni.evaluate import count_basis

    meta = read(eval_pack / "eval.json")
    bags, rows = frozen(eval_pack)
    native = pl.read_parquet(table / "table.parquet")
    packed_bags = pl.read_parquet(table / "queries.parquet")
    build = read(table / "build.json")
    stamp = evidence_stamps(table)
    current_count = read(table / "count.json")
    if (build.get("rows_id") != rows_id(table / "packed")
            or current_count["basis"] != count_basis(table, tuple(current_count["basis"]["adducts"]))):
        raise ValueError("the packed row or kinetic count generation changed")
    counts = table / "edges.npz"
    if "output" in current_count:
        signed(counts, current_count["output"])
    if meta["panel"] == "w1":
        rows = project_w1(rows, native)
    cols = ["qid", "ik14", "key", "row", "ok"]
    if "formula" in native.columns:
        cols.append("formula")
    identity = native.rename({"mkey": "key"}).select(cols)
    compare = rows.select(identity.columns).unique()
    if compare.join(identity, on=identity.columns, how="anti").height:
        raise ValueError("a frozen candidate points to other packed graph evidence")
    acq = bags.select("qid", "spectra").unique().sort("qid")
    reference = packed_bags.select("qid", "spectra").join(acq.select("qid"), on="qid", how="semi").sort("qid")
    if not acq.equals(reference):
        raise ValueError("frozen acquisitions differ from the packed spectrum table")
    instances = counts_cover(counts, rows, bags)
    # The partner scorer needs physical identities and list order. Keep truth metadata in eval_pack.
    bags.select("bag_id", "spectra").write_parquet(out / "bags.parquet")
    rows.select(*SCORE_ID, "formula", "row", "rank", "ok").write_parquet(out / "lists_s3.parquet")
    if stamp != evidence_stamps(table):
        raise ValueError("the packed evidence changed during the projection")
    live = rows.filter("ok").group_by("bag_id").len()
    return {"format": 1, "slate": receipt.file_digest(eval_pack / "eval.json"), "panel": meta["panel"],
            "table": str(table.resolve()), "table_files": stamp, "edges": receipt.file_digest(counts),
            "instances": instances, "rows": rows.height, "bags": bags.height,
            "max_candidates": live["len"].max() or 0,
            "outputs": {f: receipt.file_digest(out / f) for f in ("bags.parquet", "lists_s3.parquet")}}


def adapt_scores(bags: pl.DataFrame, rows: pl.DataFrame, native: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    score = native.select(*SCORE_ID, *(pl.col(c).fill_nan(None) for c in ("score", "p_absent")))
    if not score.select(SCORE_ID).sort(SCORE_ID).equals(rows.select(SCORE_ID).sort(SCORE_ID)):
        raise ValueError("native scores do not match the frozen candidate identities")
    joined = rows.join(score, on=SCORE_ID, how="left", validate="1:1", maintain_order="left")
    live = bags.filter(pl.col("spectra").list.len() > 0).select("bag_id")
    check = joined.join(live.with_columns(has_spectra=pl.lit(True)), on="bag_id", how="left", validate="m:1")
    if check.filter((pl.col("ok") & pl.col("has_spectra").fill_null(False)) !=
                    pl.col("score").is_finite().fill_null(False)).height:
        raise ValueError("native scorer did not cover exactly the readable candidates")
    probabilities = joined.group_by("bag_id").agg(
        pl.col("p_absent").drop_nulls().n_unique().alias("n"), pl.col("p_absent").drop_nulls().first(),
        pl.col("score").is_finite().fill_null(False).any().alias("readable"))
    if probabilities.filter((pl.col("n") > 1) | (pl.col("readable") & (pl.col("n") != 1))
                            | (~pl.col("p_absent").is_between(0., 1.)).fill_null(False)).height:
        raise ValueError("native scorer did not supply a single valid P(ABSENT) per readable bag")
    route = (bags.select("bag_id", has_spectra=pl.col("spectra").list.len() > 0)
             .join(probabilities, on="bag_id", how="left", validate="1:1", maintain_order="left")
             .select("bag_id", p_absent=pl.when(~pl.col("readable").fill_null(False) & pl.col("has_spectra"))
                     .then(1.).otherwise(pl.col("p_absent"))))
    return joined.select(*CANDIDATE_ID, "score"), route


def fit_inputs(train: dict, backbone: Path) -> dict:
    import torch

    pack = Path(train["s3_dir"])
    roster_path = pack / "manifest.json"
    roster = read(roster_path)
    roster_sha = receipt.file_digest(roster_path)
    geometry = read(pack / "edges.json")
    if (roster.get("format") != "iso-unified-lists-s3-v1" or "edit_guard" not in roster["stats"]
            or geometry["roster"] != roster_sha or geometry["keys"] != roster["stats"]["edge_plan"]["pairs"]):
        raise ValueError("Stage 3 fit lacks the guarded product roster and exact counted evidence")
    for f in ("bags.parquet", "lists_s3.parquet"):
        signed(pack / f, roster["outputs"][f])
    signed(pack / "edges.npz", geometry["output"])

    inputs = roster["inputs"]
    groups = Path(train["groups"])
    prep = signed(groups.parent / "manifest.json", inputs["prepared"])
    replay_info = read(prep)
    if not replay_info["zero_exposure"]:
        raise ValueError("the donor replay pack is missing its joint exposure certificate")
    for role, source in (("members", groups / "members.parquet"), ("cands", groups / "cands.parquet"),
                         ("s2", Path(train["sel"]) / "s2.parquet"), ("spectra_offsets", groups / "spectra/off.npy")):
        signed(source, replay_info["training"][role])
    rivals = Path(train["lists_s2_path"])
    rival_meta = read(signed(rivals.parent / "manifest.json", inputs["rivals"]))
    signed(rivals, rival_meta["outputs"]["lists.parquet"])
    replay_edges = Path(train["edges_s2_path"])
    if replay_edges.parent.resolve() != prep.parent.resolve():
        raise ValueError("the donor replay counts address a different fit pack")
    replay = read(replay_edges.with_suffix(".json"))
    signed(replay_edges, replay["output"])
    omni = torch.load(backbone, map_location="cpu", mmap=True, weights_only=True)
    if omni.get("weights") != "ema" or omni.get("fit_binding") != inputs["prepared"]:
        raise ValueError("the inherited Omni weights do not bind the joint holdout fit pack")
    return {"roster": roster_sha, "geometry": geometry["output"], "replay": inputs["prepared"],
            "rivals": inputs["rivals"], "replay_edges": replay["output"]}


def fit_contract(comparative: Path, independent: Path) -> dict:
    """Bind both saved training configurations and require one matched fit intervention."""
    import torch

    from casmi.isoformer.checkpoints import require_checkpoint

    arms, normalized, checkpoints = {}, {}, {}
    frozen_backbone = None
    for arm, checkpoint in (("comparative", comparative), ("independent", independent)):
        use_context = arm == "comparative"
        ck = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        require_checkpoint(ck, checkpoint)
        model = dict(ck["model_config"])
        train = dict(ck["train_config"])
        if (model.pop("comparative", None) is not use_context or model.pop("cand_struct_bias", None) is not use_context
                or train.get("comparative") is not use_context or train.get("init_stage2") or not model.get("use_absent_head")):
            raise ValueError(f"{checkpoint}: expected a fresh strict Stage 3 {arm} checkpoint")
        if train.get("resume") and Path(train["resume"]).parent.resolve() != Path(train["run_dir"]).resolve():
            raise ValueError(f"{checkpoint}: Stage 3 resume must descend from its own fit")
        backbone_path = Path(ck["backbone_ckpt"])
        if arm == "comparative":
            frozen_backbone = backbone_path
        arms[arm] = train
        normalized[arm] = (model, int(ck["step"]), receipt.file_digest(backbone_path),
                           {k: v for k, v in train.items() if k not in ("comparative", "run_dir", "resume")})
        checkpoints[arm] = receipt.file_digest(checkpoint)
    if normalized["comparative"] != normalized["independent"] or checkpoints["comparative"] == checkpoints["independent"]:
        raise ValueError("Stage 3 checkpoints do not share the same backbone, update count and fit protocol")
    model, step, backbone, _ = normalized["comparative"]
    return {"format": 1, "arms": arms, "checkpoints": checkpoints, "step": step, "model": model, "backbone": backbone,
            "holdout": fit_inputs(arms["comparative"], frozen_backbone)}


def score(eval_pack: Path, inputs: Path, ckpt: Path, fit: Path, out: Path, arm: str,
          cands: int, ctx_k: int, units: int, p_max: int, allow_approximate_chunks: bool = False) -> dict:
    import torch

    from casmi.isoformer.checkpoints import require_checkpoint
    from casmi.isoformer.eval import ROOT, score_bags

    evidence = inputs / "evidence.json"
    manifest = read(evidence)
    slate = receipt.file_digest(eval_pack / "eval.json")
    tables = Path(manifest["table"])
    if manifest["slate"] != slate or evidence_stamps(tables) != manifest["table_files"]:
        raise ValueError("the frozen slate or its packed evidence changed")
    for name, digest in manifest["outputs"].items():
        signed(inputs / name, digest)
    checkpoint = receipt.file_digest(ckpt)
    binding = read(fit)
    if binding.get("format") != 1 or binding["checkpoints"][arm] != checkpoint:
        raise ValueError("checkpoint bytes differ from the registered fit arm")
    model = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)
    require_checkpoint(model, ckpt)
    config = dict(model["model_config"])
    if (config.pop("comparative", None) is not (arm == "comparative")
            or not config.get("use_absent_head") or model.get("train_config") != binding["arms"][arm]):
        raise ValueError("the checkpoint does not match the registered Stage 3 fit arm")
    # The strict independent has no inter-candidate block, including its optional structural bias.
    if config.get("cand_struct_bias") != (arm == "comparative"):
        raise ValueError("the checkpoint has the wrong cross-candidate structural bias for this arm")
    del config["cand_struct_bias"]
    step = int(model["step"])
    if step != binding["step"]:
        raise ValueError("the checkpoint is from another matched update count")
    contract = receipt.file_digest(fit)
    backbone_path = ROOT / Path(model["backbone_ckpt"])
    backbone = receipt.file_digest(backbone_path)
    if backbone != binding["backbone"] or config != binding["model"]:
        raise ValueError("checkpoint model protocol or backbone changed after the fit match")
    del model
    backbone_vocab = torch.load(backbone_path, map_location="cpu", mmap=True, weights_only=True)["omni"]["adducts"]
    table_vocab = read(tables / "count.json")["basis"]["adducts"]
    if tuple(backbone_vocab) != tuple(table_vocab):
        raise ValueError("the frozen edge counts use a different backbone adduct vocabulary")
    max_candidates = manifest.get("max_candidates")
    if max_candidates is None:
        maxima = pl.scan_parquet(inputs / "lists_s3.parquet").filter("ok").group_by("bag_id").len()
        max_candidates = maxima.select(pl.col("len").max()).collect().item() or 0
    chunked = max_candidates > cands
    if chunked and not allow_approximate_chunks:
        raise ValueError(f"the frozen bag needs cands >= {max_candidates} for exact comparative context")
    if ctx_k != config["ctx_k"] or not 0 < ctx_k < cands:
        raise ValueError("nomination chunk context and checkpoint context must agree and fit within a bag")
    raw = out / "native.parquet"
    score_bags(ckpt, inputs, {"default": tables}, raw, cands=cands, ctx_k=ctx_k, max_units=units, p_max_override=p_max)
    bags, rows = frozen(eval_pack)
    candidates, routed = adapt_scores(bags, rows, pl.read_parquet(raw))
    if (checkpoint != receipt.file_digest(ckpt) or backbone != receipt.file_digest(backbone_path)
            or manifest["table_files"] != evidence_stamps(tables)):
        raise ValueError("checkpoint or physical evidence changed during scoring")
    candidates.write_parquet(out / "candidates.parquet")
    routed.write_parquet(out / "bags.parquet")
    return {"format": 1, "arm": arm, "slate": slate, "evidence": receipt.file_digest(evidence),
            "model": {"comparative": arm == "comparative", "checkpoint": checkpoint,
                      "matched_fit": contract, "step": step, "backbone": backbone, "config": config},
            "inference": {"cands": cands, "ctx_k": ctx_k, "max_units": units,
                          "p_max": p_max or config["p_max"], "approximate_chunks": chunked},
            "outputs": {f: receipt.file_digest(out / f) for f in ("native.parquet", "candidates.parquet", "bags.parquet")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("stage")
    prep.add_argument("--table", type=Path, required=True)
    run = sub.add_parser("score")
    run.add_argument("--inputs", type=Path, required=True)
    run.add_argument("--ckpt", type=Path, required=True)
    run.add_argument("--fit-contract", type=Path, required=True)
    run.add_argument("--arm", choices=("comparative", "independent"), required=True)
    run.add_argument("--cands", type=int, default=128)
    run.add_argument("--ctx-k", type=int, default=32)
    run.add_argument("--max-units", type=int, default=1)
    run.add_argument("--p-max", type=int, default=0)
    run.add_argument("--allow-approximate-chunks", action="store_true")
    fit = sub.add_parser("fit-contract")
    fit.add_argument("--comparative", type=Path, required=True)
    fit.add_argument("--independent", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    for p in (prep, run):
        p.add_argument("--eval-pack", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.phase == "fit-contract":
        receipt.write(a.out, fit_contract(a.comparative, a.independent) | {"sources": receipt.source_digests()})
        return
    with TemporaryDirectory(dir=a.out.parent, prefix=".iso-score-") as temp:
        target = Path(temp) / "pack"
        target.mkdir()
        with usage.Scope() as scope:
            if a.phase == "stage":
                result = stage(a.eval_pack, a.table, target)
            else:
                result = score(a.eval_pack, a.inputs, a.ckpt, a.fit_contract, target, a.arm, a.cands,
                               a.ctx_k, a.max_units, a.p_max, a.allow_approximate_chunks)
        receipt.write(target / ("evidence.json" if a.phase == "stage" else "score.json"),
                      result | {"usage": scope.report(), "sources": receipt.source_digests()})
        target.rename(a.out)
    print(json.dumps({k: v for k, v in result.items() if k not in ("table_files", "outputs")}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
