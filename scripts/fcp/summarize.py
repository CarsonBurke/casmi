"""Paired development screen for matched FCP arms, run through mlq.

    .venv/bin/python scripts/fcp/summarize.py --control data/tmp/fcp/control_best \
        --query data/tmp/fcp/query_best --out data/tmp/fcp/development_comparison

Intervals describe this reused, checkpoint-selected development population;
selection bias is not corrected. This is not an outer/deployment or W1 result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.forward.ranking import CELLS, sha256


def summarize(control: pl.DataFrame, query: pl.DataFrame, replicates: int = 10000) -> dict:
    for name, frame in (("control", control), ("query", query)):
        if frame["qid"].n_unique() != frame.height:
            raise ValueError(f"{name} contains duplicate query identities")
        if set(frame["cell"]) != set(CELLS):
            raise ValueError(f"{name} does not contain exactly the four development cells")
    if not control.select("qid", "cell").sort("qid").equals(query.select("qid", "cell").sort("qid")):
        raise ValueError("arms have different frozen query identities/cells")
    paired = control.join(query, on=["qid", "cell"], suffix="_query", validate="1:1").sort("qid")
    rng = np.random.default_rng(0)
    # One query resample per cell, reused across both metrics and both arms.
    per_cell: dict[str, dict] = {}
    samples: dict[str, dict[str, np.ndarray]] = {}
    for cell in CELLS:
        rows = paired.filter(pl.col("cell") == cell)
        n = rows.height
        index = rng.integers(0, n, size=(replicates, n))
        cell_result = {"n": n}
        samples[cell] = {}
        for metric in ("rr25", "top1"):
            before = rows[metric].to_numpy()
            after = rows[f"{metric}_query"].to_numpy()
            difference = after - before
            bootstrap = difference[index].mean(axis=1)
            label = "mrr25" if metric == "rr25" else metric
            cell_result[label] = {"control": float(before.mean()), "query": float(after.mean()),
                                  "delta": float(difference.mean()),
                                  "paired_90pct_interval": np.quantile(bootstrap, [.05, .95]).tolist()}
            samples[cell][label] = bootstrap
        for arm, suffix in (("control", ""), ("query", "_query")):
            cell_result[arm + "_failures"] = {name: int(rows[name + suffix].sum())
                                              for name in ("missing_truth", "unusable_truth", "invalid_truth")}
        old, new = rows["rr25"].to_numpy(), rows["rr25_query"].to_numpy()
        cell_result["rescues"] = int(((old == 0) & (new > 0)).sum())
        cell_result["losses"] = int(((old > 0) & (new == 0)).sum())
        cell_result["rank_improvements"] = int((new > old).sum())
        cell_result["rank_regressions"] = int((new < old).sum())
        per_cell[cell] = cell_result
    aggregates = {}
    for label, cells in (("macro", CELLS), ("np", ("npC2", "npC3")), ("pub", ("pubC2", "pubC3"))):
        aggregates[label] = {}
        for metric in ("mrr25", "top1"):
            bootstrap = np.mean([samples[cell][metric] for cell in cells], axis=0)
            aggregates[label][metric] = {
                arm: float(np.mean([per_cell[cell][metric][arm] for cell in cells]))
                for arm in ("control", "query", "delta")}
            aggregates[label][metric]["paired_90pct_interval"] = np.quantile(bootstrap, [.05, .95]).tolist()
    macro, np_delta, pub_delta = (aggregates[name]["mrr25"]["delta"] for name in ("macro", "np", "pub"))
    gate = {"macro_gain_at_least_0.015": macro >= .015,
            "np_regression_no_worse_than_minus_0.01": np_delta >= -.01,
            "pub_regression_no_worse_than_minus_0.01": pub_delta >= -.01}
    gate["passes"] = all(gate.values())
    return {"per_cell": per_cell, "aggregates": aggregates, "continuation_gate": gate,
            "uncertainty": {"replicates": replicates, "unit": "query; paired and stratified by fixed cell",
                            "interval": "percentile 90%; diagnostic; no checkpoint-selection correction",
                            "aggregates": "equal cell means, not prevalence-weighted query means",
                            "limitations": ["Development identities were previously inspected.",
                                            "Both best checkpoints were selected on this population.",
                                            "One deterministic training per arm; no neural-training replication.",
                                            "No outer, W1, deployment or leaderboard conclusion."]}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    args = parser.parse_args()
    if args.bootstrap_replicates < 1000:
        raise ValueError("use at least 1000 paired bootstrap replicates")
    control_metrics = json.loads((args.control / "metrics.json").read_text())
    query_metrics = json.loads((args.query / "metrics.json").read_text())
    if control_metrics["protocol_sha256"] != query_metrics["protocol_sha256"]:
        raise ValueError("arms used different frozen protocols")
    control_provenance, query_provenance = (metrics["provenance"] for metrics in (control_metrics, query_metrics))
    if control_provenance["source_hashes"] != query_provenance["source_hashes"]:
        raise ValueError("arms were scored with different executing source files")
    configurations = []
    for arm, provenance in (("control", control_provenance), ("query", query_provenance)):
        config = json.loads(json.dumps(provenance["configuration"]))
        config.pop("run_dir")
        treatment = config["model"].pop("fragment_query_pooling")
        if treatment != (arm == "query"):
            raise ValueError(f"{arm} checkpoint has wrong pooling treatment")
        if provenance["selection_metric"] != "ranking_macro_mrr25":
            raise ValueError(f"{arm} was not selected on frozen development ranking")
        configurations.append(config)
    if configurations[0] != configurations[1]:
        raise ValueError("training configurations differ beyond pooling treatment and run directory")
    result = summarize(pl.read_parquet(args.control / "query_ranks.parquet"),
                       pl.read_parquet(args.query / "query_ranks.parquet"), args.bootstrap_replicates)
    result["provenance"] = {
        "protocol_sha256": control_metrics["protocol_sha256"],
        "control": {"checkpoint_sha256": control_metrics["checkpoint_sha256"],
                    **control_metrics["provenance"]},
        "query": {"checkpoint_sha256": query_metrics["checkpoint_sha256"],
                  **query_metrics["provenance"]},
        "exports": {f"{arm}/{name}": sha256(folder / name)
                    for arm, folder in (("control", args.control), ("query", args.query))
                    for name in ("metrics.json", "query_ranks.parquet", "scores.parquet")},
        "summarizer_sha256": sha256(Path(__file__)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Fragment-conditioned pooling: development screen", "",
             "Both checkpoints were selected on these development queries. Paired intervals are diagnostic",
             "and do not correct selection bias. This is not an outer, W1 or deployment result.", "",
             "| Cell | n | Control MRR25 | Query MRR25 | Delta [paired 90%] | Rescues / losses |", "|---|---:|---:|---:|---|---:|"]
    for cell, values in result["per_cell"].items():
        metric = values["mrr25"]
        lo, hi = metric["paired_90pct_interval"]
        lines.append(f"| {cell} | {values['n']} | {metric['control']:.4f} | {metric['query']:.4f} | "
                     f"{metric['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {values['rescues']} / {values['losses']} |")
    lines.extend(["", "| Aggregate (equal cells) | MRR25 delta [paired 90%] | Top-1 delta [paired 90%] |", "|---|---|---|"])
    for label, values in result["aggregates"].items():
        columns = []
        for metric in ("mrr25", "top1"):
            value = values[metric]
            lo, hi = value["paired_90pct_interval"]
            columns.append(f"{value['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        lines.append(f"| {label} | {' | '.join(columns)} |")
    lines.extend(["", "Continuation gate: **" + ("passes" if result["continuation_gate"]["passes"] else "does not pass") + "**.",
                  "Requires macro MRR25 ≥ +0.015 and neither NP nor PUB equal-cell aggregate below −0.01.", "",
                  f"Frozen protocol SHA256: `{result['provenance']['protocol_sha256']}`.",
                  "Exact checkpoint/config/source hashes, selection history and failure counts are in comparison.json."])
    (args.out / "comparison.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result["continuation_gate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
