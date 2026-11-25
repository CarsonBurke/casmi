"""Verify the realized V4 joint tape against signed physical identity and acquisition roles."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from casmi.omni import data as odata
from casmi.omni import startup, train
from scripts.omni_np.assemble import recipe
from scripts.omni_np.fitrows import CORPUS_KEYS, CORPUS_KEYS_SHA, bound

JOINT_OVERLAP = dict.fromkeys(("copy_scans", "positive_keys", "negative_keys", "wrong_owner", "wrong_source"), 0)


def audit(corpus: Path, recipe_path: Path, archive_root: Path, pack_pairs: int) -> dict:
    cfg = recipe(recipe_path)
    cfg = replace(cfg, unit_pair_budget=cfg.unit_pair_budget or cfg.rank_pairs, rank_pairs=pack_pairs)
    fit = train.fit_binding(cfg)
    joint = json.loads(Path(cfg.sealed_fit).read_text())
    manifest_path = corpus / "manifest.json"
    positive = json.loads(manifest_path.read_text())
    if receipt.file_digest(manifest_path) != joint["likelihood_parent"]["corpus"]:
        raise ValueError("the joint tape points to another likelihood training corpus")
    forbidden_path = signed(corpus / "blocked-copy-scans.npy", joint["likelihood_parent"]["copy_closure"])
    blocked_keys = signed(corpus / "blocked-keys.parquet", positive["outputs"]["blocked-keys.parquet"])
    forbidden = np.load(forbidden_path, allow_pickle=False)
    blocked = pl.read_parquet(blocked_keys)["metric_key"]
    cache = startup.Cache(archive_root, cfg)
    archive_path = cache.path / "manifest.json"
    archive = receipt.file_digest(archive_path)
    plan = cache.load_plan()
    groups, lists = train.training_lists(cfg)
    meta_path = Path("data/corpus/spectra_store/meta.parquet")
    meta = pl.read_parquet(meta_path, columns=["mol_id", "lib"])
    owners = meta["mol_id"].to_numpy()
    synth = (meta["lib"] == "enveda-180").to_numpy()
    rank, solo = plan.rank, plan.nll
    if rank.matched is None:
        raise ValueError("the V4 archive requires its signed matched donor lane")
    admitted = np.zeros(len(meta), dtype=bool)
    admitted[groups.spec] = True
    for label, scans in (("solo", solo.spec), ("rank", rank.spec)):
        if not admitted[scans].all() or np.isin(scans, forbidden).any():
            raise ValueError(f"an acquisition in {label} does not match the current positive embargo")
    solo_owner = np.searchsorted(groups.mol_id, owners[solo.spec])
    rank_owner = np.repeat(rank.member, np.diff(rank.spec_off))
    if (not np.array_equal(groups.mol_id[solo_owner], owners[solo.spec])
            or not np.array_equal(groups.row[solo_owner], np.repeat(solo.item, np.diff(solo.spec_off)))
            or not np.array_equal(groups.mol_id[rank_owner], owners[rank.spec])):
        raise ValueError("a realized scan points to another signed training owner or drawing")
    if (not np.array_equal(groups.e180[solo_owner], synth[solo.spec])
            or not np.array_equal(groups.e180[rank_owner], synth[rank.spec])):
        raise ValueError("a realized acquisition contradicts its audited source class")

    roles = np.repeat(rank.c_off[:-1], rank.k) + rank.truth
    truths = rank.col[roles]
    if not np.array_equal(lists.owner[truths], groups.mol_id[rank.member]) or (lists.kind[truths] != odata.TRUTH).any():
        raise ValueError("a native donor target points to the wrong signed truth")
    used = np.unique(rank.col)
    genuine = used[lists.kind[used] == odata.TRUTH]
    corrected_path = bound(Path("data") / CORPUS_KEYS, CORPUS_KEYS_SHA)
    corrected = pl.read_parquet(corrected_path, columns=["mol_id", "metric_key"])
    drawn = corrected.select(pl.all().gather(pl.Series(lists.owner[genuine], dtype=pl.UInt32)))
    if not np.array_equal(drawn["mol_id"], lists.owner[genuine]) or drawn["metric_key"].is_in(blocked.implode()).any():
        raise ValueError("a real donor column is an embargoed metric key")
    negative = used[lists.kind[used] != odata.TRUTH]
    by_column = np.repeat(np.arange(len(lists.g_off) - 1), np.diff(lists.g_off))
    candidate_ids = pl.DataFrame({"group": by_column[negative], "row": lists.row[negative]})
    files = pl.read_parquet(cfg.mined, columns=["group", "row", "key"])
    resolved = candidate_ids.join(files, on=["group", "row"], how="left", validate="1:1")
    if (resolved["key"].null_count() or resolved["key"].str.len_bytes().min() != 14
            or resolved["key"].str.len_bytes().max() != 14 or resolved["key"].is_in(blocked.implode()).any()):
        raise ValueError("a realized negative lacks an independent unembargoed exact key")
    archive_steps = len(solo.ends)
    if archive_steps != len(rank.ends):
        raise ValueError("both optimization lanes must cover the signed archive")
    profile_start = next((start for start in range(archive_steps - 49)
                          if len(np.unique(plan.comb_bucket[start:start + 50])) == len(plan.comb_shapes)), None)
    if profile_start is None:
        raise ValueError("there is no representative 50-update native profile window")
    ordinary = ~rank.matched
    columns = np.diff(rank.c_off)
    scans_per_member = np.diff(rank.spec_off)
    scans_per_unit = np.add.reduceat(scans_per_member, np.r_[0, np.cumsum(rank.k)[:-1]])
    likelihood = len(solo.spec) + int(scans_per_unit[ordinary].sum())
    if plan.nll_per_batch != likelihood / archive_steps:
        raise ValueError("the matched lane changed the registered NLL normalization")
    return {
        "format": "omni-v4-joint-plan-v1", "archive": archive, "archive_path": str(archive_path),
        "fit_binding": fit, "parent_corpus": joint["likelihood_parent"]["corpus"],
        "overlap": JOINT_OVERLAP,
        "steps": archive_steps, "profile_start": profile_start,
        "shapes": [asdict(shape) for shape in plan.comb_shapes],
        "shape_counts": np.bincount(plan.comb_bucket).tolist(),
        "rank_slots": len(rank.col), "rank_members": len(rank.member), "negative_roles": len(negative),
        "ordinary_width_histogram": np.bincount(columns[ordinary], minlength=cfg.cands + 1).tolist(),
        "ordinary_units": int(ordinary.sum()), "candidate_scan_cells": int(columns @ scans_per_unit),
        "matched_units": int(rank.matched.sum()), "likelihood_scans": likelihood,
        "solo_scans": len(solo.spec), "rank_scans": len(rank.spec),
        "source_scans": {"solo_e180": int(synth[solo.spec].sum()), "rank_e180": int(synth[rank.spec].sum())},
        "inputs": {str(path): receipt.file_digest(path) for path in
                   (manifest_path, forbidden_path, blocked_keys, corrected_path, meta_path, recipe_path, Path(cfg.mined))},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "recipe", "cache", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--pack-pairs", type=int, required=True)
    args = ap.parse_args()
    with usage.Scope() as scope:
        result = audit(args.corpus, args.recipe, args.cache, args.pack_pairs)
    receipt.write(args.out, result | {"usage": scope.report()})
    print(json.dumps({k: v for k, v in result.items() if k not in ("shapes", "inputs")}))


if __name__ == "__main__":
    main()
