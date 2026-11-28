"""Weight a complete issued-answer W1 comparison using the archived public probes.

The probes constrain the source and PubChem-presence mixture around the .510
release. The same chemistry model can be used as a sensitivity analysis for
another nearby release. The archive's latent zero-score rates inform the
mixture likelihood. The new comparison supplies its own misses as zero RR.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.receipt import file_digest
from scripts.kaggle.population_posterior import N_BOARD, OBSERVED, POOLS, SEED, cells, frame, sample

CELL_KEYS = tuple((pool, absent) for pool in POOLS for absent in (True, False))
TRANSFER_SE = 0.156
RUN_JITTER = 0.002


def paired_cells(panel: pl.DataFrame, ranks: pl.DataFrame) -> list[pl.DataFrame]:
    """Bind both arms to every frozen W1 query, including misses."""
    if ranks.height != panel.height or ranks["qid"].n_unique() != panel.height:
        raise ValueError("paired ranks must cover the frozen W1 roster exactly once")
    joined = panel.join(ranks.select("qid", "control_rr", "candidate_rr"), on="qid", how="left", validate="1:1")
    if not joined.select(
        pl.all_horizontal(pl.col("control_rr", "candidate_rr").is_between(0, 1).fill_null(False)).all()
    ).item():
        raise ValueError("every frozen W1 query needs two reciprocal ranks in [0, 1]")
    joined = joined.with_columns(delta=pl.col("candidate_rr") - pl.col("control_rr")).sort("qid")
    strata = [joined.filter((pl.col("pool") == p) & (pl.col("absent") == a)) for p, a in CELL_KEYS]
    if any(rows.is_empty() for rows in strata) or sum(rows.height for rows in strata) != panel.height:
        raise ValueError("the frozen panel needs all six chemistry strata")
    return strata


def quantiles(values: np.ndarray, weights: np.ndarray) -> list[float]:
    order = np.argsort(values)
    return np.interp([0.05, 0.5, 0.95], np.cumsum(weights[order]), values[order]).tolist()


def forecast(
    panel: pl.DataFrame,
    ranks: pl.DataFrame,
    control_score: float,
    *,
    resamples: int = 8,
    draws: int = 60_000,
) -> tuple[dict, pl.DataFrame]:
    strata = paired_cells(panel, ranks)
    rng = np.random.default_rng(SEED)
    # The historical .498→.510 contrast is omitted. The other probes use .510.
    reads = {"T": OBSERVED["T"], "A": OBSERVED["A"], "N": 0.390}
    masses, means, unweighted, noise, weights = [], [], [], [], []
    for _ in range(resamples):
        boot = [rows[rng.integers(rows.height, size=rows.height)] for rows in strata]
        observed = sample(reads, cells(pl.concat(boot)), draws, rng, include_floor=False)
        d = observed["derived"]
        source = np.column_stack([d["w_pub"], d["w_np"], d["e_w_e180"]])
        presence = np.column_stack([d["a"], 1 - d["a"]])
        mass = (source[:, :, None] * presence[:, None, :]).reshape(draws, len(CELL_KEYS))
        cell_means = np.array([rows["delta"].mean() for rows in boot])
        mean = mass @ cell_means
        second = mass @ np.array([np.square(rows["delta"].to_numpy()).mean() for rows in boot])
        sd = np.sqrt(np.maximum(second - mean**2, 0) / N_BOARD + 2 * RUN_JITTER**2)
        likelihood = observed["loglik"]
        weight = np.exp(likelihood - likelihood.max())
        weights.append(weight / weight.sum() / resamples)
        masses.append(mass)
        means.append(mean)
        uniform_mean = cell_means @ (np.array([rows.height for rows in strata]) / panel.height)
        unweighted.append(np.full(draws, uniform_mean))
        noise.append(sd)

    weight = np.concatenate(weights)
    ess = float(1 / np.square(weight).sum())
    if ess < 500:
        raise ValueError(f"insufficient posterior effective sample size for a forecast ({ess:.0f})")
    mass = np.concatenate(masses)
    mean = np.concatenate(means)
    sd = np.concatenate(noise)
    slope = rng.uniform(0.2, 0.3, len(weight)) + rng.normal(0, TRANSFER_SE, len(weight))
    scatter = rng.normal(0, sd)
    predicted = control_score + slope * np.concatenate(unweighted) + scatter
    uniform_delta = float(np.concatenate([rows["delta"].to_numpy() for rows in strata]).mean())
    panel_weights = pl.concat([
        rows.select("qid", "pool", "absent").with_columns(weight=pl.lit(float(weight @ m) / rows.height))
        for rows, m in zip(strata, mass.T, strict=True)
    ]).sort("qid")
    report = {
        "queries": panel.height,
        "public_queries": N_BOARD,
        "posterior_ess": ess,
        "source_probe_scores": reads,
        "control_public_score": control_score,
        "transfer_range": [0.2, 0.3],
        "historical_transfer_se": TRANSFER_SE,
        "unweighted_dev_delta": uniform_delta,
        "chemistry_weighted_dev_delta_p05_p50_p95": quantiles(mean, weight),
        "board_delta_at_historical_transfer": {str(s): s * uniform_delta for s in (0.2, 0.25, 0.3)},
        "historical_transfer_board_score_p05_p50_p95": quantiles(np.clip(predicted, 0, 1), weight),
        "chemistry_mix_full_transfer_score_p05_p50_p95": quantiles(
            np.clip(control_score + mean + scatter, 0, 1), weight
        ),
        "board_pair_sd_p05_p50_p95": quantiles(sd, weight),
        "cells": {
            f"{p}/{('absent' if a else 'present')}": {
                "queries": rows.height,
                "dev_delta": rows["delta"].mean(),
                "board_weight_p05_p50_p95": quantiles(m, weight),
            }
            for (p, a), rows, m in zip(CELL_KEYS, strata, mass.T, strict=True)
        },
    }
    return report, panel_weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="Parquet with qid, control_rr and candidate_rr")
    parser.add_argument("--control-public", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.control_public <= 1:
        parser.error("--control-public must lie in [0, 1]")
    panel = frame().sort("qid")
    report, weights = forecast(panel, pl.read_parquet(args.pairs), args.control_public)
    args.out.mkdir(parents=True, exist_ok=True)
    weights_path = args.out / "query_weights.parquet"
    weights.write_parquet(weights_path)
    script = Path(__file__)
    panel_bytes = panel.write_ipc(None).getbuffer()
    report["inputs"] = {
        "paired_ranks": file_digest(args.pairs),
        "forecaster": file_digest(script),
        "population_model": file_digest(script.with_name("population_posterior.py")),
        "calibration_frame_ipc": {"sha256": hashlib.sha256(panel_bytes).hexdigest(), "bytes": len(panel_bytes)},
    }
    report["outputs"] = {"query_weights": file_digest(weights_path)}
    (args.out / "forecast.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
