"""Pair one treatment's raw exact-key recall against the frozen v1 SFT tapes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt  # noqa: E402
from casmi.aligned.specrefine.admission import GUARD, PACK  # noqa: E402
from casmi.aligned.specrefine.eval import paired_difference, round_robin  # noqa: E402
from casmi.chem import KEY, keys_sharing, metric_keys  # noqa: E402
from casmi.compile_cache import pool_size  # noqa: E402
from casmi.denovo.tokens import Vocab  # noqa: E402
from scripts.specrefine.eval_blind import signed_panel, w1  # noqa: E402


def exact_hits(vocab, ids, done, qids, targets, keys, workers):
    spellings = [vocab.decode(row) if complete else None for row, complete in
                 zip(ids.reshape(-1, ids.shape[-1]), done.ravel(), strict=True)]
    if not np.array_equal(metric_keys(targets, workers=workers), keys) or np.any(keys == b""):
        raise ValueError("the registered truth spellings disagree with the frozen label keys")
    found = keys_sharing(
        spellings, targets, workers=workers, groups=np.repeat(qids, ids.shape[1]), target_groups=qids,
    ).reshape(done.shape)
    return (found == keys[:, None]) & done


def verify_blind_pair(control, treatment, *, is_w1):
    manifests = [path.parent / "blind.json" for path in (control, treatment)]
    sft, grpo = [json.loads(path.read_bytes()) for path in manifests]
    input_pairs = [{k: v for k, v in item["inputs"].items() if k != "checkpoint"} for item in (sft, grpo)]
    if sft["config"] != grpo["config"] or input_pairs[0] != input_pairs[1]:
        raise ValueError("control and treatment blind recipes or inputs differ")
    if is_w1:
        summaries = [path.parent / "decode_summary.json" for path in (control, treatment)]
        first, second = [json.loads(path.read_bytes()) for path in summaries]
        if first["q_batch"] != second["q_batch"] or any(d["oracle_extra_queries"] for d in (first, second)):
            raise ValueError("W1 batch geometry or blind-only scope changed")
        manifests += summaries
    return manifests


def evaluate(control, treatment, vocab, workers):
    results = {}
    inputs = {
        "vocabulary": PACK / "vocab.json", "np_truths": GUARD / "truths.parquet",
        "np_roster_manifest": GUARD / "panels.json",
    }
    rng = np.random.default_rng(0)
    for panel in ("w1", "np500", "z_np"):
        is_w1 = panel == "w1"
        archive = "w1_rescue_draws.npz" if is_w1 else "draws.npz"
        old, new = control / panel / "sft" / archive, treatment / panel / "grpo" / archive
        inputs[f"{panel}_control_draws"], inputs[f"{panel}_treatment_draws"] = old, new
        inputs[f"{panel}_blind_bindings"] = verify_blind_pair(old, new, is_w1=is_w1)
        prefix = control / panel / "sft/blind_top3_prefix.parquet"
        inputs[f"{panel}_control_prefix"] = prefix
        baseline = pl.read_parquet(prefix)
        if is_w1:
            label_file = control / panel / "sft/w1_rescue_meta.parquet"
            inputs["w1_labels"] = label_file
            labels = pl.read_parquet(label_file, columns=["qid", "truth_smiles", "truth_key"]).select(
                "qid", pl.col("truth_smiles").alias("smiles"), pl.col("truth_key").str.slice(0, 14).alias("mkey"),
            )
        else:
            labels = signed_panel(panel, labels=True)
        with np.load(old, allow_pickle=is_w1) as sft, np.load(new, allow_pickle=is_w1) as treatment_draw:
            fields = ("qids", "slice_formula_strs", "draws_per_slice") if is_w1 else ("qids", "formulas", "routes")
            if any(not np.array_equal(sft[k], treatment_draw[k]) for k in fields):
                raise ValueError(f"{panel} treatment and SFT use different prompt allocations")
            qids = sft["qids"]
            if qids.tolist() != labels["qid"].to_list() or qids.tolist() != baseline["qid"].to_list():
                raise ValueError(f"{panel} truth, baseline and draw rosters differ")
            budgets = (16, 48) if is_w1 else (16, 48, 100)
            order = (round_robin(w1.TOP3_SLICES, int(sft["draws_per_slice"]), 48) if is_w1 else np.arange(100))
            ids, done = treatment_draw["ids"], treatment_draw["done"]
            if ids.shape[:2] != done.shape or len(ids) != len(qids) or order.max() >= ids.shape[1]:
                raise ValueError(f"{panel} treatment draw tape has the wrong shape")
        targets, keys = labels["smiles"].to_list(), np.asarray(labels["mkey"], dtype=KEY)
        hit = exact_hits(vocab, ids[:, order], done[:, order], qids, targets, keys, workers)
        masks = {panel: np.ones(len(qids), dtype=bool)}
        if is_w1:
            parent = (baseline["cohort"] == "parent_absent").to_numpy()
            masks = {"w1_disjoint": parent & baseline["disjoint"].to_numpy(), "w1_strict": parent}
        for label, mask in masks.items():
            results[label] = {
                "n": int(mask.sum()),
                **{f"recall_{k}": paired_difference(baseline[f"recall_{k}"].to_numpy()[mask],
                                                  hit[mask, :k].any(1), rng) for k in budgets},
            }
    require_kill = results["w1_disjoint"]["recall_16"]
    results["kill"] = require_kill["treatment"] < require_kill["control"]
    return results, inputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--treatment", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    vocab = Vocab(tuple(json.loads((PACK / "vocab.json").read_text())["tokens"]))
    metrics, inputs = evaluate(args.control, args.treatment, vocab, pool_size(args.workers))
    receipt.write(args.out, receipt.receipt(inputs, {"prefixes": [16, 48, 100]}) | {"metrics": metrics})
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
