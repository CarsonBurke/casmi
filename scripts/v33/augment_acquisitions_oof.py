"""Identify exposure to training sources using only the registered fold-1 roster."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.eval.replay import require
from casmi.oof_folds import OOF_HASH_SPEC, oof_folds_for_skel_and_ik14, resolve_ik14_to_skel
from casmi.usage import process
from scripts.v33 import augment_acquisitions as acq
from scripts.v33 import training_slates as train
from scripts.v33.blind_split import Owner, _bags, _forward_population
from scripts.v33.verify_blind_split import TRAIN, TRUTHS


def _aliases(panel):
    return {
        row["owner_id"]: frozenset(
            [row["key"], row["truth_ik14"], *row["train_ik14s"], *row["truth_aliases"]]
        )
        for row in panel.select("owner_id", "key", "truth_ik14", "train_ik14s", "truth_aliases").iter_rows(
            named=True
        )
    }


def audit():
    split, panel, spec = acq._original()
    inputs = split["inputs_sha256"]
    read = {}
    skeletons, fit, _ = _forward_population(panel, read)
    require(all(inputs.get(k) == v for k, v in read.items()), "different fit population")
    aliases = _aliases(panel)
    owners = {
        r["owner_id"]: Owner(
            r["key"], aliases[r["owner_id"]], r["formula"], int(sk), r["regime"], tuple(r["scan_ids"])
        )
        for r, sk in zip(
            panel.select("owner_id", "key", "formula", "regime", "scan_ids").iter_rows(named=True),
            skeletons,
            strict=True,
        )
    }
    registered = {p: sha for p, sha in inputs.items() if Path(p).parent == TRAIN}
    retained = {i for i, _, _ in _bags(TRAIN, dict(registered), 1, owners)}
    require(
        len(retained) == split["counts"]["train_retained"]
        and {str(p) for p in TRAIN.glob("bags_shard_*.pt")} == set(registered),
        "missing training shards",
    )
    primary = set(TRUTHS.read_text().splitlines())
    other = (
        pl.scan_parquet(acq.STORE.parent / "structures.parquet")
        .filter(pl.col("key").is_in(primary))
        .select("key", "train_ik14s")
        .collect()
    )
    base = primary | set(other["train_ik14s"].explode(empty_as_null=False))

    def count(target):
        hits = {i for i, k in aliases.items() if k & target}
        key = {i for i, o in owners.items() if o.key in target}
        return dict(
            keys=len(target & set.union(*map(set, aliases.values()))),
            owners=len(hits),
            retained=len(hits & retained),
            primary=len(key),
            primary_retained=len(key & retained),
        )

    ckpt = torch.load(spec, map_location="meta", weights_only=False)
    args = ckpt["args"]
    result = dict(
        n_train=len(retained),
        all_fit=count(fit),
        base_primary=count(primary),
        base_alias=count(base),
        external_only=count(fit - base),
        spec_metadata=ckpt["oof_meta"],
        spec_sources={k: v for k, v in args.items() if "resume" in k or "cache" in k or "gems" in k},
        allow_promotion=False,
    )
    train._write(acq.ROOT / "oof.json", result)
    return result


def _spec_sources(path):
    """Verify every resume link. GeMS rows are an upper bound before the trainer's exclusions."""
    ckpt = torch.load(path, map_location="meta", weights_only=False)
    cfg = ckpt["args"]
    meta = ckpt["oof_meta"]
    require(
        meta["hash_spec"] == OOF_HASH_SPEC and meta["oof_fold"] == 1 and meta["oof_n_folds"] == 4,
        "unexpected retriever fold",
    )
    hashes = {}
    while True:
        args = ckpt["args"]
        require(
            ckpt["oof_meta"] == meta
            and not args.get("resume_v3_ckpt")
            and all(
                args.get(k) == cfg.get(k)
                for k in ("oof_fold", "cache_dir", "gems_harvest_dir", "gems_weight")
            ),
            "retriever training lineage changed",
        )
        hashes[str(path)] = train._sha(path)
        if not args.get("resume_v4_ckpt"):
            break
        path = Path(args["resume_v4_ckpt"])
        require(path.is_file() and str(path) not in hashes, "missing or cyclic retriever checkpoint")
        previous = torch.load(path, map_location="meta", weights_only=False)
        # Checkpoint steps restart at zero for each continuation.
        require(
            0 < previous["step"] <= previous["args"]["steps"] and 0 < ckpt["step"] <= args["steps"],
            "invalid resume step",
        )
        ckpt = previous
    cache = Path(cfg["cache_dir"])
    candidates = Path(cfg["gems_harvest_dir"]) / "gems_timstof_np_dual_margin.parquet"
    dkeys = Path("data/cache/specembed_ann_v3_distill_coconut_lotus_v4h2clean/keys.parquet")
    for f in (
        candidates,
        dkeys,
        cache / "real_owner_ik14.npy",
        cache / "distill_ik14.npy",
        cache / "distill_mol_idx.npy",
    ):
        hashes[str(f)] = train._sha(f)
    real = np.load(cache / "real_owner_ik14.npy")
    distill = np.load(cache / "distill_ik14.npy")
    idx = np.load(cache / "distill_mol_idx.npy")
    metric = pl.DataFrame({"mol_idx": idx}).join(
        pl.read_parquet(dkeys, columns=["mol_idx", "key"]),
        on="mol_idx",
        validate="1:1",
        maintain_order="left",
    )
    require(
        len(metric) == len(distill) and metric["key"].null_count() == 0, "missing distillation metric key"
    )
    gems = pl.read_parquet(candidates, columns=["top1_ik14", "top1_store_row"])
    gem_ids = gems["top1_ik14"].to_numpy().astype("S14")
    store_rows = gems["top1_store_row"].to_numpy()
    db = Path("data/e2s/isomers")
    columns = {k: np.load(db / f"{k}.npy", mmap_mode="r") for k in ("ik14", "key", "key_rows")}
    require(np.array_equal(columns["ik14"][store_rows], gem_ids), "GeMS identities changed")
    at = np.searchsorted(columns["key_rows"], store_rows)
    stored = at < len(columns["key_rows"])
    stored[stored] = columns["key_rows"][at[stored]] == store_rows[stored]
    alternate = gem_ids.copy()
    alternate[stored] = columns["key"][at[stored]]
    return (real, distill, gem_ids), metric["key"].to_numpy().astype("S14"), alternate, meta, hashes


def quarantine(panel, fit, path):
    """Separate observed Forward positives from eligibility under the other source pools."""
    aliases = _aliases(panel)
    keys = set().union(*aliases.values())
    ids, dist_mk, gem_mk, meta, hashes = _spec_sources(path)
    arrays = [*ids, np.array(sorted(keys), dtype="S14")]
    real, dist, gems, own = [
        oof_folds_for_skel_and_ik14(k, s, 4)
        for k, s in zip(arrays, resolve_ik14_to_skel(arrays), strict=True)
    ]
    for name, f in (("real", real), ("distill", dist)):
        require(
            (f == 1).sum() == meta[f"n_{name}_heldout"] and (f != 1).sum() == meta[f"n_{name}_train"],
            "incompatible retriever positivity counts",
        )
    require(
        (gems == 1).sum() >= meta["n_gems_heldout"] and (gems != 1).sum() >= meta["n_gems_train"],
        "incomplete GeMS identities",
    )

    def keep(x):
        return set(np.unique(x).astype(str)) & keys

    real_key = set(ids[0][real != 1].astype(str).tolist())
    frame = (
        pl.scan_parquet(acq.STORE.parent / "structures.parquet")
        .filter(pl.col("key").is_in(real_key))
        .select("key", "train_ik14s")
        .collect()
    )
    require(len(frame) == len(real_key), "duplicate or missing real training identity")
    hazards = {
        "forward_alias": fit & keys,
        "spec_real": keys & (real_key | set(frame["train_ik14s"].explode(empty_as_null=False))),
        "spec_distill": keep(ids[1][dist != 1]) | keep(dist_mk[dist != 1]),
        "possible_gems": keep(ids[2][gems != 1]) | keep(gem_mk[gems != 1]),
        "any_alias_outside_fold": keep(arrays[-1][own != 1]),
    }
    quarantine = {
        str(i): [name for name, bad in hazards.items() if names & bad] for i, names in aliases.items()
    }
    quarantine = {i: v for i, v in quarantine.items() if v}
    return dict(
        version=1,
        allow_promotion=False,
        plan_sha256=acq.PLAN,
        n_owners=len(panel),
        n_eligible=len(panel) - len(quarantine),
        n_by_reason={k: sum(k in reasons for reasons in quarantine.values()) for k in hazards},
        n_fit_union=sum(
            any(k in reasons for k in ("forward_alias", "spec_real", "spec_distill"))
            for reasons in quarantine.values()
        ),
        spec_sources_sha256=hashes,
        excluded=quarantine,
    )


def guard():
    split, panel, spec = acq._original()
    read = {}
    _, fit, _ = _forward_population(panel, read)
    require(all(split["inputs_sha256"].get(k) == v for k, v in read.items()), "different fit population")
    table = quarantine(panel, fit, spec)
    out = acq.ROOT / "quarantine.json"
    train._write(out, table)
    return dict({k: v for k, v in table.items() if k != "excluded"}, sha256=train._sha(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["audit", "guard"], nargs="?", default="audit")
    print(
        json.dumps(
            dict({"audit": audit, "guard": guard}[parser.parse_args().stage](), usage=process()), indent=2
        )
    )
