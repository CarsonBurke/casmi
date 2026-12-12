"""Measure how declared positive aliases change the Arm A dev rival audit.

Run `python -m scripts.v33.dev_bias_aliases` under cpujob for counts. The
trainer retains only the aggregate bias. An independent dev replay can pass
an in-memory callback to `audit` returning the evaluator's full_scores_out.
All definitions use the same physical scores and candidate slots. There is
no path to the original validation shards, a confirmation claim or a release.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from casmi.usage import process
from scripts.v33.blind_split import FORWARD, SLATES, Owner, _bags, _forward_population, _require
from scripts.v33.confirm_pair import COVERAGE, ROOT, _verified_split
from scripts.v33.verify_blind_split import ARM_A_SHA256, TRAIN, TRUTHS, _check_hash

if TYPE_CHECKING:
    from casmi.v33.joint_forward_pairformer import JointBagSpec


def _positive_sets(split: dict) -> tuple[set[str], set[str]]:
    """Use the split builder's Forward population and only *retained* ranker positives."""
    from scripts.v33.train_joint_v33 import collect_train_truth_ik14s

    inputs = split["inputs_sha256"]
    roster = SLATES / "owners_selected.parquet"
    queries = sorted(
        Path(p) for p in inputs if Path(p).parent == SLATES / "queries" and p.endswith("-f1.parquet")
    )
    for path in [roster, *queries]:
        _check_hash(path, inputs[str(path)])
    owners = (
        pl.scan_parquet(roster)
        .filter(pl.col("fold_id") == 1)
        .select("fold_id", "mol_id", "key", "train_ik14s", "formula", "regime", "bag_scan_ids")
        .collect()
        .join(
            pl.read_parquet(queries, columns=["owner_id", "truth_aliases"]),
            left_on="mol_id",
            right_on="owner_id",
            how="left",
            validate="1:1",
        )
    )
    read = {}
    skeletons, forward, _ = _forward_population(owners, read)
    _require(all(inputs.get(k) == v for k, v in read.items()), "different Forward population")
    source = {
        r["mol_id"]: Owner(
            r["key"],
            frozenset([r["key"], *r["train_ik14s"], *r["truth_aliases"]]),
            r["formula"],
            int(sk),
            r["regime"],
            tuple(r["bag_scan_ids"]),
        )
        for r, sk in zip(owners.iter_rows(named=True), skeletons, strict=True)
    }
    joint, aliases = set(), set()
    train = {p: sha for p, sha in inputs.items() if Path(p).parent == TRAIN}
    n = 0
    for i, b, _ in _bags(TRAIN, train, 1, source):
        n += 1
        joint.add(b["cand_ik14"][b["target"]])
        aliases.update(source[i].aliases)
    _require(n == split["counts"]["train_retained"] > 0, "incomplete fit roster")
    registered, _ = collect_train_truth_ik14s(joint, [], extra_file=str(TRUTHS), forward_ckpt_path=FORWARD)

    def clean(keys):
        return {str(k).strip().upper()[:14] for k in keys if k and str(k).strip()}

    return clean(registered), clean(registered | aliases | forward)


def sensitivity(
    bags: Sequence[JointBagSpec],
    meta: Sequence[dict],
    registered: set[str],
    expanded: set[str],
    scores: Mapping[str, np.ndarray] | None = None,
) -> dict:
    """Count same-formula non-target rivals and compare mean within-bag differences."""
    _require(bool(bags) and registered <= expanded, "empty roster or lost registered positives")
    sizes = np.array([len(b.cand_mc_rows) for b in bags])
    valid = np.arange(sizes.max())[None, :] < sizes[:, None]
    same = np.zeros_like(valid)
    masks = {name: np.zeros_like(valid) for name in ("registered", "expanded", "expanded_both_keys")}
    for i, (bag, m) in enumerate(zip(bags, meta, strict=True)):
        t = bag.target
        raw = bag.cand_ik14
        keys = m["metric_keys"]
        _require(
            0 <= t < sizes[i]
            and raw is not None
            and len(raw) == len(keys) == sizes[i]
            and np.array_equal(np.flatnonzero(m["is_true"]), [t]),
            "inconsistent dev slot metadata",
        )
        fids = np.asarray(bag.formula_ids)
        same[i, : sizes[i]] = fids == fids[t]
        same[i, t] = False
        for j in np.flatnonzero(same[i]):
            ik = str(raw[j]).strip().upper()[:14]
            mk = str(keys[j]).strip().upper()[:14]
            masks["registered"][i, j] = ik in registered
            masks["expanded"][i, j] = ik in expanded
            masks["expanded_both_keys"][i, j] = ik in expanded or mk in expanded

    values = None
    if scores is not None:
        physical = np.asarray(scores["cleared_ll_phys"], dtype=np.float64)
        _require(
            physical.shape == valid.shape
            and np.array_equal(scores["cand_valid"], valid)
            and np.isfinite(physical[valid]).all(),
            "different or incomplete dev slots",
        )
        values = np.where(valid, physical, 0)

    matched = {k: seen.any(1) & (same & ~seen).any(1) for k, seen in masks.items()}
    common = np.logical_and.reduce(list(matched.values()))
    result = {}
    for name, seen in masks.items():
        use = matched[name]
        unseen = same & ~seen
        row = {
            "all_seen_instances": int(seen.sum()),
            "n_compared_bags": int(use.sum()),
            "n_seen_rivals": int(seen[use].sum()),
            "n_unseen_rivals": int(unseen[use].sum()),
            "bags_with_added_seen_rivals": int((seen & ~masks["registered"]).any(1).sum()),
        }
        if values is not None:
            for label, subset in (("mean_bag_bias_nats", use), ("common_bias_nats", common)):
                if not subset.any():
                    row[label] = None
                    continue
                v = values[subset]
                a, b = seen[subset], unseen[subset]
                row[label] = float(((v * a).sum(1) / a.sum(1) - (v * b).sum(1) / b.sum(1)).mean())
        result[name] = row
    return dict(
        n_bags=len(bags),
        n_same_formula_rivals=int(same.sum()),
        n_common_bags=int(common.sum()),
        n_registered_keys=len(registered),
        n_expanded_keys=len(expanded),
        definitions=result,
    )


def audit(score_dev: Callable[[list[JointBagSpec]], Mapping[str, np.ndarray]] | None = None) -> dict:
    from scripts.v33.eval_joint_v33_panel import load_bags_and_meta, validate_panel_bags

    split = _verified_split()
    registered, expanded = _positive_sets(split)
    dev = ROOT / "dev"
    bags, meta = load_bags_and_meta(sorted(dev / name for name in split["dev_sha256"]))
    validate_panel_bags(bags, meta, k_cap=128)
    expected = {i for i in split["retained_owners"] if split["roles"][str(i)] == "dev"}
    _require(
        len(expected) == len(bags) == COVERAGE["development"][1]
        and {int(b.owner_id) for b in bags} == expected
        and all(
            b.fold_id == 0 and int(b.owner_id) == int(m["owner_id"]) for b, m in zip(bags, meta, strict=True)
        ),
        "different development cohort",
    )
    scores = None
    if score_dev is not None:
        hidden = [replace(b, target=-1, owner_id="", fold_id=-1, bag_formula="", weight=1.0) for b in bags]
        scores = score_dev(hidden)
        _require(scores is not None, "missing dev scores")
    return {
        "split_sha256": ARM_A_SHA256,
        "scope": "Arm A retained development only. Declared keys and aliases only.",
        "allow_promotion": False,
        "sensitivity": sensitivity(bags, meta, registered, expanded, scores),
        "usage": process(),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
