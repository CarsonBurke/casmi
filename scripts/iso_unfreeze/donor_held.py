"""Read the matched Stage 3 donor endpoints on the fixed NP500 acquisition control."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from scripts.iso_unfreeze.held import ID, TREATMENT, _context_mode, _json, _part, _signed
from scripts.iso_unified.score import counts_cover

STAGE3_FILES = ("bags.parquet", "lists_s3.parquet")


def prepare(source: Path, backbone: Path, attestation: Path, out: Path) -> None:
    """Bind the same right/perm structural context to the clean V2 scoring initializer."""
    release = _json(attestation)
    _signed(backbone, release["checkpoint_emas"]["9627"])
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as workspace, usage.Scope() as scope:
        work = Path(workspace) / "views"
        work.mkdir()
        for view in ("right", "perm"):
            raw, cfg, ancestry = _part(source, view)
            if ancestry["config"]["panel"] != "np500" or _context_mode(raw) != "fixed-formula-ctx":
                raise ValueError("expected the signed NP500 same-formula physical roster")
            part = work / view
            part.mkdir()
            for path in raw.iterdir():
                (part / path.name).symlink_to(path.resolve())
            table = pl.read_parquet(raw / "table.parquet")
            bags = pl.read_parquet(raw / "queries.parquet").select(bag_id=pl.col("qid"), spectra=pl.col("spectra"))
            proposal = pl.read_parquet(raw / "proposal.parquet")
            if table.group_by("qid").agg(pl.col("formula").n_unique().alias("n")).filter(pl.col("n") != 1).height:
                raise ValueError("NP500 fixed-formula proposal contains cross-formula context")
            if proposal.filter(~pl.col("score").is_finite().fill_null(False)).height:
                raise ValueError("NP500 proposal context lacks a finite external rank")
            ranked = (proposal.sort(["qid", "score", "ik14"], descending=[False, True, False])
                      .with_columns(rank=pl.col("qid").cum_count().over("qid")).drop("score"))
            lists = table.join(ranked, on=list(ID), validate="1:1", maintain_order="left").with_columns(bag_id=pl.col("qid"))
            if len(lists) != len(table) or len(table) != cfg["rows"]:
                raise ValueError("the native Stage 3 projection changed candidate membership")
            counts_cover(part / "edges.npz", lists, bags)
            bags.write_parquet(part / STAGE3_FILES[0])
            lists.write_parquet(part / STAGE3_FILES[1])
        queries = source / "queries.parquet"
        base = _json(source / "manifest.json")
        _signed(queries, base["config"]["queries"])
        (work / "queries.parquet").symlink_to(queries.resolve())
        config = base["config"]
        for view, part_cfg in config["parts"].items():
            part = work / view
            part_cfg["files"] |= {f: receipt.file_digest(part / f) for f in STAGE3_FILES}
        result = receipt.receipt({"prepared": source / "manifest.json", "backbone": backbone, "attestation": attestation},
                                 config | {"usage": scope.report()})
        receipt.write(work / "manifest.json", result)
        work.rename(out)


def score(prepared: Path, view: str, checkpoint: Path, backbone: Path, out: Path) -> None:
    from casmi.isoformer.checkpoints import load_checkpoint
    from casmi.isoformer.eval import score_bags

    part, _, binding = _part(prepared, view)
    _signed(backbone, binding["inputs"]["backbone"])
    saved = load_checkpoint(checkpoint)
    plan = saved.get("fit_binding") or {}
    cfg = saved["train_config"]
    mode = cfg["unfreeze_backbone_mode"]
    if (plan.get("format") != "stage3-kinetic-axial-v1" or cfg.get("use_cand_ev") or cfg.get("library_sidecar")
            or cfg.get("r_only_weight") != .5 or saved.get("step") != 3423 or saved.get("fixed_steps") != 3423
            or saved.get("backbone_sha256") != binding["inputs"]["backbone"]["sha256"]
            or Path(saved["backbone_ckpt"]).resolve() != backbone.resolve()
            or mode not in ("none", "top-gnn")):
        raise ValueError("expected the signed fixed-step donor-centred Stage 3 EMA")
    shared = plan | {"config": {k: v for k, v in plan["config"].items() if k not in TREATMENT},
                     "model": saved["model_config"], "step": saved["step"]}
    del saved
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as workspace, usage.Scope() as scope:
        temp = Path(workspace) / "native.parquet"
        score_bags(checkpoint, part, {"default": part}, temp, cands=64, max_units=1, fixed_anchors=True)
        values = pl.read_parquet(temp).drop("bag_id").with_columns(
            scored_by_iso=pl.col("score").is_finite().fill_null(False),
        )
        table = pl.read_parquet(part / "table.parquet", columns=[*ID, "ok"])
        if not values.select(ID).equals(table.select(ID)) or not values["scored_by_iso"].equals(table["ok"]):
            raise ValueError("native donor snapshot did not score the exact signed row list")
        values.write_parquet(temp)
        temp.replace(out)
        result = receipt.receipt({"prepared": prepared / "manifest.json", "checkpoint": checkpoint,
                                  "edges": part / "edges.npz", "count": part / "count.json", "scores": out},
                                 {"part": view, "mode": mode, "context_mode": _context_mode(part), "max_units": 1,
                                  "fit": shared, "usage": scope.report()})
        receipt.write(out.with_suffix(".json"), result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p, s = sub.add_parser("prepare"), sub.add_parser("score")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--attestation", type=Path, required=True)
    s.add_argument("--prepared", type=Path, required=True)
    s.add_argument("--view", choices=("right", "perm"), required=True)
    s.add_argument("--checkpoint", type=Path, required=True)
    for cli in (p, s):
        cli.add_argument("--backbone", type=Path, required=True)
        cli.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args.source, args.backbone, args.attestation, args.out)
    else:
        score(args.prepared, args.view, args.checkpoint, args.backbone, args.out)


if __name__ == "__main__":
    main()
