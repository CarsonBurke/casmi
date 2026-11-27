"""Measure no-RAG Stage-3 ABSENT parity and nomination drift on a representative W1 slice."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.receipt import file_digest, receipt, write
from scripts.kaggle.c3_router_audit import GATE, PAIR, bound_queries

ROOT = Path("data/tmp")
REF = ROOT / "gemini_20261124/stage3_v2_eval/w1_norag.parquet"
HEADER = ROOT / "iso_kaggle_20261124/stage3-v2-corrected-gate-binding.json"
HEAD = Path("runs/isoformer/stage3-v2clean-rag/ema_fixed.pt")
BASE = Path("runs/omni/omni-np/v2-clean/ema_9627.pt")


def _selection(scores, queries):
    scores = scores.filter(pl.col("p_absent").is_finite()).sort(
        ["p_absent", "qid"], descending=[True, False],
    )
    boundary = len(queries) // 5
    nearby = scores.slice(boundary - 8, 16)["qid"].to_list()
    heavy = (
        queries.with_columns(scans=pl.col("spectra").list.len()).sort(
            ["scans", "qid"], descending=[True, False],
        ).join(scores.select("qid"), on="qid", how="semi").head(4)["qid"].to_list()
    )
    rest = scores.filter(~pl.col("qid").is_in(pl.Series(nearby + heavy).implode()))["qid"]
    wide = rest.gather(np.linspace(0, len(rest)-1, num=32-len(set(nearby + heavy)), dtype=int)).to_list()
    picked = pl.DataFrame({"qid": pl.Series(sorted(set(nearby + heavy + wide)), dtype=scores.schema["qid"])})
    if len(picked) != 32:
        raise RuntimeError("wrong no-RAG profile cohort size")
    return picked, float(scores["p_absent"][boundary - 1])


def _delta(a: pl.DataFrame, b: pl.DataFrame, cutoff: float) -> dict:
    aligned = a.join(b, on="qid", validate="1:1", suffix="_reference")
    if len(aligned) != len(a) or len(aligned) != len(b):
        raise ValueError("C3 router comparison does not bind the same physical queries")
    lhs, rhs = aligned["p_absent"].to_numpy(), aligned["p_absent_reference"].to_numpy()
    diff = np.abs(lhs-rhs)
    return {"queries": len(a), "max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
            "rank_corr": float(aligned.select(pl.corr("p_absent", "p_absent_reference", method="spearman")).item()),
            "cutoff": cutoff, "crossing_cutoff": int(((lhs >= cutoff) != (rhs >= cutoff)).sum())}


def run(out: Path) -> dict:
    import torch

    from casmi.isoformer import eval as native
    from casmi.isoformer import model as architecture
    from casmi.isoformer.c3_router import BACKBONE_SHA, MODEL_SHA, probabilities
    from casmi.isoformer.kaggle_serve import configure_fp16
    from casmi.isoformer.serve import score_packed

    proof = json.loads(HEADER.read_text())
    if file_digest(HEAD) != proof["checkpoint"] or file_digest(BASE) != proof["backbone"]:
        raise ValueError("the profile requires the accepted Stage-3 V2 head and base")
    if (proof["checkpoint"]["sha256"], proof["backbone"]["sha256"]) != (MODEL_SHA, BACKBONE_SHA):
        raise ValueError("accepted head/base changed from router policy")
    configure_fp16()
    architecture._can_flex = lambda _: False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    native.device_amp_dtype = lambda _: torch.float16
    architecture.IsoFormer.compile_hot_blocks = lambda _: None
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., 8.5 * 2**30 / total))
    out.mkdir(parents=True)
    q = bound_queries()
    old = pl.read_parquet(GATE)
    sample, cutoff = _selection(old, q)
    q = q.join(sample, on="qid", how="semi")
    sample.write_parquet(out / "sample.parquet")
    table = PAIR / "shared"
    score_report, predictions = {}, {}
    for name in ("four", "five"):
        sample_slate = (pl.read_parquet(PAIR / f"evidence/{name}/lists_s3.parquet")
                        .join(sample, on="qid", how="semi")
                        .filter("ok").sort("qid", "rank"))
        selected = out / f"{name}-slate.parquet"
        sample_slate.select("qid", "ik14").write_parquet(selected)
        destination = out / f"{name}-fp16.parquet"
        score_report[name] = score_packed(
            HEAD, table, destination, slate=selected, backbone=BASE, workers=2,
            backbone_sha=BACKBONE_SHA, max_units=1, compile_iso=False,
        )
        predictions[name] = probabilities(pl.read_parquet(destination))
        print({name: score_report[name]}, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    local = out / "native"
    local.mkdir()
    q.select(bag_id=pl.col("qid"), spectra=pl.col("spectra")).write_parquet(local / "bags.parquet")
    (pl.read_parquet(PAIR / "evidence/four/lists_s3.parquet").join(sample, on="qid", how="semi")
     .filter("ok").sort("qid", "rank").write_parquet(local / "lists_s3.parquet"))
    began = time.monotonic()
    native.score_bags(
        HEAD, local, {"default": table}, out / "four-native-fp16.parquet",
        cands=128, ctx_k=32, p_max_override=160, hits=32, backbone_ckpt=BASE,
        backbone_sha256=BACKBONE_SHA,
    )
    native_p = (pl.read_parquet(out / "four-native-fp16.parquet")
                .select("qid", "p_absent").unique("qid"))
    stats = {
        "stage_seconds": score_report, "native_wall_s": time.monotonic() - began,
        "native_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "four_shared_vs_native_fp16": _delta(predictions["four"], native_p, cutoff),
        "four_shared_vs_archived_norag": _delta(predictions["four"], old.join(sample, on="qid", how="semi"), cutoff),
        "five_shared_vs_four_shared_fp16": _delta(predictions["five"], predictions["four"], cutoff),
    }
    write(out / "profile.json", receipt({"head": HEAD, "base": BASE, "gate": GATE, "ref": REF}, stats))
    print(stats, flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
