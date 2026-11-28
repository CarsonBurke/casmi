"""Fill the signed V4 Writer owners whose scans are absent from the Writer pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.evaluate_clean_writer import _acquire
from scripts.specworld.specreader_writer_negatives import (
    DRAW_FORMAT,
    DRAWS,
    ROUTES,
    ROUTES_SHA256,
    V4,
    open_json,
    open_sources,
    owner_roster,
)

FALLBACK_FORMAT = "casmi-specreader-v4-writer-missing-pack-draws-v1"
PHYSICAL = Path("corpus/spectra_store")
RAW_FILES = ("adducts.txt", "meta.parquet", "peak_off.npy", "mz.npy", "intensity.npy", "ce.npy")


def decode_fallback(data, out):
    import torch

    from casmi.aligned.pack import WriterPack
    from casmi.aligned.score import _cuda
    from casmi.device import inference_autocast_dtype
    from casmi.inverse.annotate import formula_counts
    from scripts.aligned.c3_portfolio_decode import _cast_decoder_bf16
    from scripts.aligned.stage1_guided_decode import decode_panel

    started = perf_counter()
    with usage.Scope() as scope:
        inputs = Inputs()
        roles_root, fit, checkpoint, _, _ = open_sources(data, inputs)
        pack = WriterPack(roles_root / "pack")
        roles = open_json(inputs, roles_root / "roles.json")
        v4 = open_json(inputs, data / V4 / "manifest.json", roles["inputs"][f"data/{V4}/manifest.json"])
        routes = open_json(inputs, data / ROUTES / "manifest.json", ROUTES_SHA256)
        scans_path = inputs.bind(data / ROUTES / "routes.parquet", routes["outputs"]["routes.parquet"])
        members_path = inputs.bind(data / V4 / "members.parquet", v4["outputs"]["members.parquet"])
        missing = pl.concat([
            owner_roster(data, fold, roles_root / "pack", inputs).filter(pl.col("spectra").is_null())
            for fold in range(4)
        ]).drop("formula", "spectra")
        physical = data / PHYSICAL
        for name in RAW_FILES:
            proof = roles["inputs"][f"data/{PHYSICAL}/meta.parquet"] if name == "meta.parquet" else None
            inputs.bind(check_unsealed(physical / name), proof)
        raw_owners = (
            pl.scan_parquet(physical / "meta.parquet").with_row_index("scan")
            .select(pl.col("scan").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64).alias("qid")).collect()
        )
        signed_scans = (
            pl.scan_parquet(scans_path).select(pl.col("mol_id").alias("qid"), "scan", "fold", truth_key="metric_key")
            .join(missing.lazy().select("qid", "fold", "truth_key"), on=["qid", "fold", "truth_key"], how="semi")
            .collect()
        )
        if signed_scans.join(raw_owners, on=["qid", "scan"], how="anti").height:
            raise ValueError("a signed fallback acquisition no longer addresses the V4 recipient")
        witness = signed_scans.group_by("qid").agg(pl.col("scan").sort().alias("spectra"))
        members = pl.read_parquet(members_path, columns=["mol_id", "formula"]).rename({"mol_id": "qid"})
        roster = (
            missing.join(members, on="qid", validate="1:1")
            .join(witness, on="qid", validate="1:1").sort("qid")
        )
        forms = formula_counts(roster["formula"].to_list())
        if roster.height != missing.height or not (forms.sum(1) > 0).all():
            raise ValueError("the missing Writer owners need a supported signed exact formula")
        model, state, device = _cuda(fit.parent)
        if (tuple(state["vocab"]) != pack.vocab.tokens or state["holdout"] != pack.guard["cohort_sha256"]
                or not model.config.lossless or not model.config.context_v2 or model.config.context != 4):
            raise ValueError("checkpoint and Writer pack disagree")
        del state
        _cast_decoder_bf16(model, inference_autocast_dtype(device, fp32=False))
        ordered = [np.asarray(rows, np.int64) for rows in roster["spectra"].to_list()]
        names = (physical / "adducts.txt").read_text().split("\n")
        source, spectra, _ = _acquire(physical, ordered, names, pack.adduct_deltas, pack.vocab, model.config)
        if any(not len(rows) for rows in spectra):
            raise ValueError("a previously supported V4 fallback owner lost every scan")
        workspace = {}
        try:
            with torch.inference_mode():
                stats = decode_panel(
                    model, pack.vocab, source, pack, roster["qid"].to_numpy(), forms, spectra, [0.0],
                    DRAWS, DRAWS, 64, out, "missing", workspace, seed=177, grouped_cross=True,
                )
        finally:
            for key in [key for key in workspace if isinstance(key, tuple) and key[0] == "gws"]:
                workspace.pop(key).close()
        roster.write_parquet(out / "owners.parquet")
        torch.cuda.synchronize()
        report = {
            "format": FALLBACK_FORMAT, "scope": "the V4 Writer pack scan complement, raw scans, no analog donors",
            "inputs": inputs.digests, "checkpoint": receipt.file_digest(checkpoint), "stats": stats,
            "outputs": {name: receipt.file_digest(out / name) for name in ("owners.parquet", "missing_w0p00.npz")},
            "draws_per_owner": DRAWS, "owners": roster.height, "wall_s": perf_counter() - started,
            "gpu_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "source": receipt.file_digest(Path(__file__)),
        }
    return report | {"usage": scope.report()}


def bridge(base, fallback, out):
    started = perf_counter()
    with usage.Scope() as scope:
        inputs = Inputs()
        old = open_json(inputs, base / "manifest.json")
        extra = open_json(inputs, fallback / "manifest.json")
        if (old["format"] != DRAW_FORMAT or old["profile_size"] or extra["format"] != FALLBACK_FORMAT
                or old["checkpoint"] != extra["checkpoint"] or old["draws_per_owner"] != extra["draws_per_owner"]):
            raise ValueError("fallback and packed decoding receipts do not share the production checkpoint")
        route_inputs = {k: v for k, v in old["inputs"].items() if k.endswith(str(ROUTES / "manifest.json"))}
        if len(route_inputs) != 1 or any(extra["inputs"].get(k) != v for k, v in route_inputs.items()):
            raise ValueError("fallback and packed owners came from different V4 family routes")
        owners = pl.read_parquet(inputs.bind(base / "owners.parquet", old["outputs"]["owners.parquet"]))
        add_all = pl.read_parquet(inputs.bind(fallback / "owners.parquet", extra["outputs"]["owners.parquet"]))
        add = add_all.filter(pl.col("fold") == old["fold"])
        key = ["qid", "fold", "truth_key"]
        if not owners.filter(pl.col("spectra").is_null()).select(key).equals(add.select(key)):
            raise ValueError("raw fallback must replace exactly the missing Writer pack owners")
        cached = owners.filter(pl.col("spectra").is_not_null()).with_columns(scan_reference=pl.lit("writer-pack"))
        added = add.select(owners.columns).with_columns(scan_reference=pl.lit("v4-raw"))
        merged = pl.concat([cached, added]).select(*owners.columns, "scan_reference")
        if merged.height != old["owners"] or merged["qid"].n_unique() != old["owners"]:
            raise ValueError("completed tape did not preserve the signed owner denominator")
        with np.load(inputs.bind(fallback / "missing_w0p00.npz", extra["outputs"]["missing_w0p00.npz"]),
                     allow_pickle=False) as tape:
            if not np.array_equal(tape["qids"], add_all["qid"].to_numpy()):
                raise ValueError("fallback raw sample and owner orders differ")
            keep = add_all["fold"].to_numpy() == old["fold"]
            np.savez(out / "zz-fallback_w0p00.npz", **{name: tape[name][keep] for name in tape.files})
        parts = {}
        for name, piece in old["parts"].items():
            (out / name).symlink_to(inputs.bind(base / name, piece["file"]))
            parts[name] = piece
        parts["zz-fallback_w0p00.npz"] = {"file": receipt.file_digest(out / "zz-fallback_w0p00.npz"),
                                        "stats": {"queries": len(add), "draws": DRAWS}}
        merged.write_parquet(out / "owners.parquet")
        report = old | {
            "scope": "original Writer pack draws followed by exact V4 raw scan fallback",
            "inputs": old["inputs"] | inputs.digests, "parts": parts, "owners_with_pack_scans": merged.height,
            "outputs": {"owners.parquet": receipt.file_digest(out / "owners.parquet")},
            "added_raw_owners": len(add), "original_owners_with_pack_scans": cached.height,
            "wall_s": perf_counter() - started, "source": receipt.file_digest(Path(__file__)),
        }
    return report | {"usage": scope.report()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("decode", "bridge"))
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--fallback", type=Path)
    args = cli.parse_args()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    if args.stage == "bridge" and (args.base is None or args.fallback is None):
        cli.error("bridging requires --base and --fallback")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        stage = Path(temp)
        report = (decode_fallback(args.data, stage) if args.stage == "decode"
                  else bridge(check_unsealed(args.base), check_unsealed(args.fallback), stage))
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    print(json.dumps({k: report[k] for k in ("format", "owners", "wall_s", "usage")}), flush=True)


if __name__ == "__main__":
    main()
