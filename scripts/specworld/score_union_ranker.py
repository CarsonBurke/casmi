"""Score a label-free fixed union slate with a plateau-qualified ranker."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import PackedRows, compile_objective
from casmi.specworld.union_ranker import UnionRanker
from scripts.specworld.pack_union_ranker import FIT_FOLDS, FORMAT, _numeric, _score_values
from scripts.specworld.train_union_ranker import BATCH_QUERIES, BUCKETS, plans, visits


def score_features(rows: pl.DataFrame, transforms: dict) -> np.ndarray:
    names = transforms["raw_features"]
    ranks = set(transforms["rank_features"])
    present = transforms["membership_ranks"]
    feature = np.empty((len(rows), len(names) + len(present)), dtype=np.float16)
    for j, name in enumerate(names):
        feature[:, j] = _score_values(_numeric(rows[name].to_arrow(), name), name, name in ranks)
    for j, name in enumerate(present, start=len(names)):
        feature[:, j] = np.isfinite(feature[:, names.index(name)])
    return feature


@torch.inference_mode()
def score(checkpoint: Path, slate: Path, out: Path) -> dict:
    started = time.perf_counter()
    checkpoint, slate, out = map(check_unsealed, (checkpoint, slate, out))
    plateau = json.loads(check_unsealed(checkpoint.parent / "plateau.json").read_text())
    digest = receipt.file_digest(checkpoint)
    if digest != plateau["checkpoint"]:
        raise ValueError("the union ranker checkpoint differs from its plateau receipt")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (payload["format"] != FORMAT or payload["held_fold"] is not None or payload["pack"] != plateau["pack"]
            or tuple(payload.get("fit_folds", FIT_FOLDS)) != FIT_FOLDS):
        raise ValueError("external replay requires the final crossfit ranker")
    names = payload["transforms"]["raw_features"]
    rows = pl.read_parquet(slate, columns=["qid", "metric_key", *names]).sort("qid", "metric_key")
    if (rows.is_empty() or rows["qid"].null_count()
            or not rows["metric_key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
            or rows.select("qid", "metric_key").is_duplicated().any()):
        raise ValueError("union inference slate must have unique exact metric keys and query IDs")
    features = score_features(rows, payload["transforms"])
    widths = rows.group_by("qid", maintain_order=True).len()["len"].to_numpy().astype(np.int64)
    if widths.max() > BUCKETS[-1] or len(payload["feature_names"]) != features.shape[1]:
        raise ValueError("serving slate differs from the admitted ranker geometry")
    offsets = np.r_[0, widths.cumsum()]
    prepare_s = time.perf_counter() - started
    if not torch.cuda.is_available():
        raise RuntimeError("union serving replay requires CUDA")
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    model = UnionRanker(features.shape[1]).eval().to(device)
    model.load_state_dict(payload["model"])
    resident = PackedRows.upload(offsets, (features,), device)
    alleligible = np.ones(len(widths), dtype=bool)
    plan = plans(widths, alleligible, ~alleligible, ~alleligible)

    def predict(batch, axis):
        valid, (values,) = resident.bucket(batch, axis)
        return model(values, valid)

    run = compile_objective(predict, buckets=len(plan))
    logits = np.empty(len(rows), dtype=np.float32)
    replay_started = time.perf_counter()
    with torch.autocast("cuda", dtype=dtype, cache_enabled=False):
        for cap, (indices, _, _) in plan.items():
            axis = torch.arange(cap, device=device)
            batches = visits(indices, BATCH_QUERIES, device)
            for block, batch in enumerate(batches):
                values = run(batch, axis).cpu().numpy()
                active = indices[block * BATCH_QUERIES:(block + 1) * BATCH_QUERIES]
                for index, row in zip(active, values[:len(active)], strict=True):
                    begin, end = offsets[index:index + 2]
                    logits[begin:end] = row[:end - begin]
    replay_s = time.perf_counter() - replay_started
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite replay logits")
    rows.select("qid", "metric_key").with_columns(score=pl.Series(logits)).write_parquet(out)
    report = {"checkpoint": digest, "slate": receipt.file_digest(slate), "output": receipt.file_digest(out),
              "queries_with_candidates": len(widths), "candidates": len(rows), "device": torch.cuda.get_device_name(),
              "precision": str(dtype), "prepare_s": prepare_s, "replay_s_including_compile": replay_s,
              "wall_s": time.perf_counter() - started, "scope": "fixed-slate ranker only"}
    receipt.write(out.with_suffix(".json"), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "slate", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.checkpoint, args.slate, args.out), indent=2), flush=True)


if __name__ == "__main__":
    main()
