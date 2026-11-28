"""Export signed AR samples to the shared SpecWorld Judge rollout schema."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch

from casmi import receipt, usage
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.forward.refit import signed
from casmi.specworld.data import check_unsealed
from scripts.specworld.evaluate_generator import (
    FORMAT,
    LEDGER,
    SCHEMA,
    STAMP,
    TRAIN_SPLITS,
    Query,
    _judge_training_rows,
    _rows,
    _take_training,
)

DRAWS = 48
ISSUE_CAP = 24
SEED = 2603
QUERY_BUDGETS = {"fit": 4096, "source-calibration": 512}


def write_draws(writer, split, queries, rollout, *, draws=DRAWS, issue_cap=ISSUE_CAP, blocked=frozenset()):
    """Keep every attempt in sampler order and cap only the issued unique keys."""
    rows = list(_rows(split, queries, rollout, issue_cap, blocked))
    for i, query in enumerate(queries):
        observed = rows[i * draws:(i + 1) * draws]
        if [row[1:3] for row in observed] != [(query.qid, j) for j in range(draws)]:
            raise ValueError(f"{split}/{query.qid}: sampler omitted or reordered draws")
    if len(rows) != len(queries) * draws:
        raise ValueError(f"{split}: sampler added unwanted draws")
    frame = pl.DataFrame(rows, schema=SCHEMA, orient="row")
    writer.write_table(frame.to_arrow())
    return int(frame["issued"].sum())


def parquet_writer(path):
    return pq.ParquetWriter(path, pl.DataFrame(schema=SCHEMA).to_arrow().schema, compression="zstd")


def read_run(root: Path, manifest: str, product: str):
    root = check_unsealed(root)
    stamp = check_unsealed(root / manifest)
    proof = json.loads(stamp.read_text())
    ledger = signed(check_unsealed(root / LEDGER), proof["outputs"][product])
    return stamp, ledger, proof


def training_splits(roles, judge_plan, seed):
    for split in TRAIN_SPLITS:
        if judge_plan is None:
            yield split, _take_training(roles, split, QUERY_BUDGETS[split], seed), {}
        else:
            rows, _, files = _judge_training_rows(judge_plan, roles, split)
            yield split, rows, {f"{split}_judge_{name}": path for name, path in files.items()}


@torch.inference_mode()
def export(args, out, scope):
    from scripts.specworld.evaluate_generator_ar import (
        BLIND_FORMAT,
        BLIND_STAMP,
        ARServing,
        training_contexts,
    )

    blind_stamp, blind, proof = read_run(args.blind_run, BLIND_STAMP, "blind_draws")
    if proof["config"]["format"] != BLIND_FORMAT or proof["config"]["draws"] != DRAWS:
        raise ValueError("expected the complete frozen AR blind draw ledger")
    provider = ARServing.open(args.checkpoint, dtype=torch.bfloat16)
    inputs = provider.inputs | {"ar_blind_receipt": blind_stamp, "ar_blind_draws": blind}
    if (proof["inputs"]["generator_checkpoint"] != receipt.file_digest(inputs["generator_checkpoint"])
            or proof["config"]["fit_binding"] != provider.fit_binding):
        raise ValueError("blind samples and signed rollout fit use different AR weights or data")
    judge_plan = check_unsealed(args.judge_plan) if args.judge_plan is not None else None
    if judge_plan:
        inputs["judge_plan"] = judge_plan
    rng = torch.Generator(device=provider.device).manual_seed(SEED)
    ledger = out / LEDGER
    roster = []
    statistics: dict[str, Any] = {}
    with parquet_writer(ledger) as writer:
        # Keep blind draw bytes unchanged. The Judge already joins exact labels to this tape.
        for chunk in pq.ParquetFile(blind).iter_batches(batch_size=32768):
            writer.write_batch(chunk)
        data = provider.data
        eligible = data.flow.owners[np.r_[data.targets, data.selection_targets]]
        signed_roles = data.roles.filter(pl.col("owner").is_in(eligible.tolist()))
        for split, rows, files in training_splits(signed_roles, judge_plan, SEED):
            inputs |= files
            rows = rows.with_columns(pl.col("scans").list.head(provider.max_scans))
            roles = training_contexts(provider, rows)
            roster.append(rows.select("split", "qid", "owner", "scans", "formula", "key"))
            issued = 0
            for part in batched(roles, args.batch_size):
                rollout = provider.sample(part, DRAWS, rng, arm="full")
                issued += write_draws(writer, split, [Query(r.qid, r.scans, r.formulas) for r in part],
                                      rollout, blocked=provider.blocked_keys)
            statistics[split] = {"queries": len(roles), "issued": issued}
            print(json.dumps({split: statistics[split]}), flush=True)
    role_path = out / "training-queries.parquet"
    pl.concat(roster).write_parquet(role_path)
    config = {
        "format": FORMAT, "generator": "ar", "fit_binding": provider.fit_binding, "draws": DRAWS,
        "issue_cap": ISSUE_CAP, "seed": SEED, "fit_queries": statistics["fit"]["queries"],
        "calibration_queries": statistics["source-calibration"]["queries"],
        "deduplicated_against_judge_catalogue": False,
    }
    stamp = receipt.receipt(inputs, config)
    stamp["outputs"] = {
        "generator_rollouts": receipt.file_digest(ledger), "training_queries": receipt.file_digest(role_path),
    }
    receipt.write(out / STAMP, stamp)
    training = pl.scan_parquet(ledger).filter(pl.col("issued") & pl.col("split").is_in(TRAIN_SPLITS)).join(
        pl.scan_parquet(role_path).select("split", "qid", truth=pl.col("key")),
        on=["split", "qid"], how="inner", validate="m:1",
    )
    exact = training.filter(pl.col("key") == pl.col("truth")).group_by("split").agg(
        exact_queries=pl.col("qid").n_unique(),
    ).collect()
    for split, count in exact.iter_rows():
        statistics[split]["exact_queries"] = count
    receipt.write(out / "rollout-report.json", {"training": statistics, "scope": scope.report()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--blind-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge-plan", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    use_expandable_segments()
    if "MLQ_JOB_ID" not in os.environ or not torch.cuda.is_available():
        parser.error("rollout export requires an admitted mlq GPU job")
    use_blocking_sync()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir()
        export(args, result, scope)
        result.rename(out)


if __name__ == "__main__":
    main()
