"""Compare redundant wrong-key draws on paired blind W1 and NP500 prefixes."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt, usage  # noqa: E402
from casmi.aligned.specrefine.admission import GUARD, PACK  # noqa: E402
from casmi.aligned.specrefine.eval import paired_difference, round_robin  # noqa: E402
from casmi.aligned.specrefine.rewards import describe  # noqa: E402
from casmi.chem import KEY, key_duplicates, keys_sharing, metric_keys  # noqa: E402
from casmi.compile_cache import pool_size  # noqa: E402
from casmi.denovo.tokens import Vocab  # noqa: E402
from casmi.inverse.annotate import formula_counts  # noqa: E402
from scripts.specrefine.read_recall import signed_panel, verify_blind_pair, w1  # noqa: E402

BUDGETS = (16, 48)


def describe_formula(smiles):
    """Use the reward resolver's RDKit parse while deferring metric identity."""
    return describe(smiles, key=b"", bits=None, dense=False)[0]


def measure(vocab, ids, done, formulas, qids, targets, truth, workers, counts):
    """Mark formula-admissible draws and subsequent occurrences of wrong keys."""
    flat = np.ascontiguousarray(ids[done])
    raw = flat.view(np.dtype((np.void, flat.shape[-1] * flat.dtype.itemsize))).ravel()
    _, first, remap = np.unique(raw, return_index=True, return_inverse=True)
    spellings = [vocab.decode(row) for row in flat[first]]
    missing = list(dict.fromkeys(smi for smi in spellings if smi not in counts))
    if workers == 1:
        counts.update((smi, describe_formula(smi)) for smi in missing)
    elif missing:
        with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as pool:
            counts.update(zip(missing, pool.map(describe_formula, missing, chunksize=64), strict=True))

    same_formula = np.fromiter(
        (np.array_equal(counts[spellings[i]], formula)
         for i, formula in zip(remap, formulas[done], strict=True)),
        dtype=bool, count=len(remap),
    )
    admissible = done.copy()
    admissible[done] = same_formula
    wrong_repeats = np.zeros_like(done)
    if same_formula.any():
        eligible = [spellings[i] for i in remap[same_formula]]
        owners = np.nonzero(admissible)[0]
        repeats = key_duplicates(eligible, qids[owners], workers)
        if repeats.any():
            repeat_keys = keys_sharing(
                [eligible[i] for i in np.flatnonzero(repeats)], targets, workers,
                groups=qids[owners[repeats]], target_groups=qids,
            )
            repeats[repeats] = repeat_keys != truth[owners[repeats]]
        wrong_repeats[admissible] = repeats
    return admissible, wrong_repeats


def read_panel(args, vocab, panel, workers, rng, counts):
    is_w1 = panel == "w1"
    filename = "w1_rescue_draws.npz" if is_w1 else "draws.npz"
    control, treatment = [root / panel / "grpo" / filename for root in (args.control, args.treatment)]
    bindings = verify_blind_pair(control, treatment, is_w1=is_w1)
    inputs = {f"{panel}_draws": [control, treatment], f"{panel}_blind_bindings": bindings}
    if is_w1:
        meta = args.sft / panel / "sft/w1_rescue_meta.parquet"
        prefix = args.sft / panel / "sft/blind_top3_prefix.parquet"
        inputs.update({"w1_labels": meta, "w1_scope": prefix})
        labels = pl.read_parquet(meta, columns=["qid", "truth_smiles", "truth_key"]).select(
            "qid", pl.col("truth_smiles").alias("smiles"), pl.col("truth_key").str.slice(0, 14).alias("mkey"),
        )
        scope = pl.read_parquet(prefix, columns=["qid", "cohort", "disjoint"])
        if not scope["qid"].equals(labels["qid"]):
            raise ValueError("W1 scope and labels have different orders")
        mask = ((scope["cohort"] == "parent_absent") & scope["disjoint"]).to_numpy()
        if mask.sum() != 439:
            raise ValueError("the W1 disjoint parent-absent population changed")
    else:
        labels = signed_panel(panel, labels=True)
        mask = np.ones(labels.height, dtype=bool)
        inputs.update({"np_truths": GUARD / "truths.parquet", "np_manifest": GUARD / "panels.json"})

    qids = labels["qid"].to_numpy()
    targets, truth = labels["smiles"].filter(mask).to_list(), np.asarray(labels["mkey"].filter(mask), dtype=KEY)
    if np.any(truth == b"") or not np.array_equal(metric_keys(targets, workers), truth):
        raise ValueError("the registered truth spellings disagree with the frozen metric keys")

    with np.load(control, allow_pickle=is_w1) as old, np.load(treatment, allow_pickle=is_w1) as new:
        fields = ("qids", "slice_formula_strs", "draws_per_slice") if is_w1 else ("qids", "formulas", "routes")
        if any(not np.array_equal(old[k], new[k]) for k in fields) or not np.array_equal(old["qids"], qids):
            raise ValueError(f"{panel} draw tapes disagree on the roster or prompt allocation")
        if is_w1:
            width = int(old["draws_per_slice"])
            order = round_robin(w1.TOP3_SLICES, width, max(BUDGETS))
            routes, menu = order // width, old["slice_formula_strs"][:, mask]
        else:
            order = np.arange(max(BUDGETS))
            routes, menu = old["routes"][order], old["formulas"][:, mask]
        formulas = formula_counts(menu.ravel().tolist()).reshape(*menu.shape, -1)[routes].transpose(1, 0, 2)
        readings = []
        for archive in (old, new):
            ids, done = archive["ids"], archive["done"]
            if ids.shape[:2] != done.shape or len(ids) != len(qids) or order.max() >= ids.shape[1]:
                raise ValueError(f"{panel} draw tape has the wrong shape")
            readings.append(measure(vocab, ids[mask][:, order], done[mask][:, order], formulas,
                                    qids[mask], targets, truth, workers, counts))

    values = {"n": int(mask.sum())}
    for budget in BUDGETS:
        for i, name in enumerate(("formula_valid_rate", "extra_wrong_duplicates")):
            before, after = [item[i][:, :budget].sum(1) for item in readings]
            scale = budget if i == 0 else 1
            values[f"{name}_{budget}"] = paired_difference(before / scale, after / scale, rng)
    return values, inputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sft", type=Path, required=True, help="frozen SFT evaluation root for the W1 scope")
    ap.add_argument("--control", type=Path, required=True, help="V2 evaluation root")
    ap.add_argument("--treatment", type=Path, required=True, help="V3 evaluation root")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    vocab_path = PACK / "vocab.json"
    vocab = Vocab(tuple(json.loads(vocab_path.read_text())["tokens"]))
    workers = pool_size(args.workers)
    rng = np.random.default_rng(0)
    results, inputs = {}, {"vocabulary": vocab_path}
    counts = {}
    with usage.Scope() as scope:
        for panel in ("w1", "np500"):
            results[panel], path_inputs = read_panel(args, vocab, panel, workers, rng, counts)
            inputs.update(path_inputs)
            print(json.dumps({panel: results[panel]}, indent=2), flush=True)
    report = receipt.receipt(inputs, {"prefixes": BUDGETS, "workers": workers})
    receipt.write(args.out, report | {"metrics": results, "scope": scope.report()})


if __name__ == "__main__":
    main()
