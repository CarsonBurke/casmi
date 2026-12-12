"""Freeze the Arm A fold-0 ranking check before selecting a joint checkpoint.

Only development bags are materialized. The confirmation roster is fixed on
source owners, *including retrieval misses*. Each later read must account for
missing bags separately. This is a conditional ranking comparison. The
upstream retriever used cross-fitting, so this cannot certify a blind test of
the whole system.

Run from the main tree via cpujob with --out-dir data/tmp/v33_blind_20261211.
Use OUT/dev for --val-bags. Do not pass the original val directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.oof_folds import OOF_SPLIT_MODE, oof_folds_for_skel_and_ik14, resolve_ik14_to_skel

BAGS = Path("data/tmp/v33_joint_bags_20261211")
SLATES = Path("data/tmp/pretrain_slates_20261211")
EPOCH = Path("data/cache/forward_v6_libopen2_epoch_v3_clean_b4")
FORWARD = Path("runs/forward_v10_oof2fold/full/foldA/stage1/ema_best.pt")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha(path: Path) -> str:
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


@dataclass(frozen=True)
class Owner:
    key: str
    aliases: frozenset[str]
    formula: str
    skeleton: int
    regime: str
    scans: tuple[int, ...]


def _forward_population(
    owners: pl.DataFrame, inputs: dict[str, str]
) -> tuple[np.ndarray, set[str], set[str]]:
    """Reconstruct membership, including external scans, from the fixed-step checkpoint."""
    ckpt = torch.load(FORWARD, map_location="meta", weights_only=False)
    cfg = ckpt["config"]
    config = FORWARD.with_name("config.json")
    _require(json.loads(config.read_text()) == json.loads(json.dumps(cfg)), "Forward configs differ")
    _require(
        ckpt["step"] == cfg["fixed_steps"] and not cfg.get("init_ckpt"), "unexpected initialization or step"
    )
    exclusion = cfg["oof_exclusion"]
    _require(
        exclusion["split_mode"] == OOF_SPLIT_MODE
        and exclusion["excluded_folds"] == [0, 1]
        and exclusion["n_skeleton_folds"] == 4
        and not exclusion["exclude_eval_panels"],
        "requires the foldA stage-1 checkpoint",
    )
    structure_path = Path("data/library_open_v2/structures.parquet")
    epoch_manifest = EPOCH / "epoch/manifest.json"
    scan_path = EPOCH / "scan_meta.parquet"
    roster_path = EPOCH / "epoch/roster.npy"
    external = Path(cfg["extra_clean_spectra"]["path"])
    truth_path = BAGS / "foldA_pretrain_truth_ik14.txt"
    for path in (
        FORWARD,
        config,
        structure_path,
        epoch_manifest,
        scan_path,
        roster_path,
        external,
        truth_path,
    ):
        inputs[str(path)] = _sha(path)
    _require(
        inputs[str(structure_path)] == cfg["audit"]["library_structures_sha256"], "library hash mismatch"
    )
    _require(inputs[str(epoch_manifest)] == cfg["epoch_tape"]["sha256"], "wrong Forward epoch")
    scan = pl.read_parquet(scan_path, columns=["mol_id", "scan_id"])
    roster = np.load(roster_path, mmap_mode="r")[:, 1]
    _require(np.array_equal(np.sort(roster), np.sort(scan["scan_id"].to_numpy())), "epoch scans differ")
    base = pl.read_parquet(structure_path, columns=["mol_id", "key", "formula", "train_ik14s"]).join(
        scan.select("mol_id").unique(), on="mol_id", how="semi"
    )
    _require(base.height == cfg["fit_owners"], "missing Forward owners")
    extra = pl.read_parquet(external, columns=["ik14", "metric_key", "key", "formula"])
    keys = [
        frame[col].to_numpy().astype("S14")
        for frame, col in ((base, "key"), (extra, "ik14"), (owners, "key"))
    ]
    skeletons = resolve_ik14_to_skel(keys)
    base_fold, ext_fold, owner_fold = (
        oof_folds_for_skel_and_ik14(k, s, 4) for k, s in zip(keys, skeletons, strict=True)
    )
    _require(np.array_equal(owner_fold, owners["fold_id"].to_numpy()), "source fold disagrees with skeleton")
    base = base.filter(base_fold >= 2)
    extra = extra.filter(ext_fold >= 2)
    _require(base.height == exclusion["kept_owners"], "wrong Forward owner count")
    _require(set(base["key"]) == set(truth_path.read_text().splitlines()), "Forward truth list mismatch")
    _require(extra.height == cfg["extra_clean_spectra"]["n_kept"], "wrong external scan count")
    aliases = set(base["key"]) | set(base["train_ik14s"].explode(empty_as_null=False))
    for name in ("ik14", "key", "metric_key"):
        aliases.update(extra[name])
    return skeletons[2], aliases, set(base["formula"]) | set(extra["formula"])


def _source(inputs: dict[str, str]) -> tuple[dict[int, Owner], dict[int, Owner], set[str], set[str]]:
    roster = SLATES / "owners_selected.parquet"
    inputs[str(roster)] = _sha(roster)
    owners = pl.read_parquet(roster).filter(pl.col("fold_id").is_in([0, 1]))
    query_files = sorted(SLATES.glob("queries/*-f[01].parquet"))
    for path in query_files:
        inputs[str(path)] = _sha(path)
    queries = pl.read_parquet(
        query_files,
        columns=[
            "owner_id",
            "truth_aliases",
            "truth_key",
            "truth_formula",
            "scan_ids",
            "spec2fp_ckpt",
            "spec2fp_step",
        ],
    )
    owners = owners.join(queries, left_on="mol_id", right_on="owner_id", how="inner", validate="1:1")
    _require(owners.height == queries.height and owners.height == 13760, "expected all source queries")
    _require(
        owners.filter(
            (pl.col("key") != pl.col("truth_key"))
            | (pl.col("formula") != pl.col("truth_formula"))
            | (pl.col("bag_scan_ids") != pl.col("scan_ids"))
        ).is_empty(),
        "source identity or acquisition mismatch",
    )
    _require(owners["scan_ids"].explode(empty_as_null=False).is_unique().all(), "duplicate acquisition")
    for fold, path, step in owners.select("fold_id", "spec2fp_ckpt", "spec2fp_step").unique().iter_rows():
        inputs[path] = _sha(Path(path))
        ckpt = torch.load(path, map_location="meta", weights_only=False)
        meta = ckpt["oof_meta"]
        _require(
            meta["oof_fold"] == fold
            and meta["oof_n_folds"] == 4
            and meta["oof_split_mode"] == OOF_SPLIT_MODE
            and ckpt["step"] == step,
            "wrong retrieval checkpoint",
        )
    skels, fwd_aliases, formulas = _forward_population(owners, inputs)
    by_fold: tuple[dict[int, Owner], dict[int, Owner]] = ({}, {})
    for row, sk in zip(owners.iter_rows(named=True), skels, strict=True):
        key = row["key"]
        family = f"skel:{sk}" if sk else f"ik14:{key}"
        _require(row["family_id"] == family, "invalid family")
        aliases = frozenset((key, *row["train_ik14s"], *row["truth_aliases"]))
        _require(all(len(v) == 14 and v.isalpha() for v in aliases), "malformed source alias")
        by_fold[row["fold_id"]][row["mol_id"]] = Owner(
            key, aliases, row["formula"], int(sk), row["regime"], tuple(row["scan_ids"])
        )
    return *by_fold, fwd_aliases, formulas


def _bags(
    directory: Path, inputs: dict[str, str], fold: int, source: dict[int, Owner]
) -> Iterator[tuple[int, dict, dict]]:
    """Use both canonical and raw candidate keys. Never load all shards together."""
    seen: set[int] = set()
    for path in sorted(directory.glob("bags_shard_*.pt")):
        digest = _sha(path)
        _require(inputs.setdefault(str(path), digest) == digest, "shard changed during split")
        shard = torch.load(path, map_location="cpu", weights_only=False)
        for b, m in zip(shard["bags"], shard["bag_meta"], strict=True):
            i = int(b["owner_id"])
            _require(
                i not in seen and i in source and int(m["owner_id"]) == i, "duplicate or unexpected owner"
            )
            seen.add(i)
            o = source[i]
            _require(
                m["fold_id"] == b["fold_id"] == fold and m["regime"] == o.regime, "bag metadata mismatch"
            )
            target = b["target"]
            _require(
                len(m["metric_keys"]) == len(b["cand_ik14"]) == len(b["cand_mc_rows"])
                and 0 <= target < len(m["metric_keys"])
                and m["metric_keys"][target] == o.key
                and m["truth_ik14"] == o.key
                and np.array_equal(np.flatnonzero(m["is_true"]), [target]),
                "incorrect target identity or candidate ordering",
            )
            yield i, b, m
        del shard


def _components(owners: dict[int, Owner]) -> Iterable[set[int]]:
    """Transitive closure across formulas, skeletons, aliases and acquisitions."""
    index: dict[tuple[str, object], list[int]] = defaultdict(list)
    for i, owner in owners.items():
        index["formula", owner.formula].append(i)
        if owner.skeleton:
            index["skel", owner.skeleton].append(i)
        for alias in owner.aliases:
            index["key", alias].append(i)
        for scan in owner.scans:
            index["scan", scan].append(i)
    edges: dict[int, set[int]] = defaultdict(set)
    for group in index.values():
        first = group[0]
        edges[first].update(group)
        for i in group:
            edges[i].add(first)
    remaining = set(owners)
    while remaining:
        todo = [remaining.pop()]
        component = set()
        while todo:
            i = todo.pop()
            component.add(i)
            todo.extend(edges[i] & remaining)
            remaining.difference_update(edges[i])
        yield component


def partition(
    owners: dict[int, Owner],
    *,
    forward_keys: set[str],
    forward_formulas: set[str],
    train_keys: set[str],
    train_formulas: set[str],
    dev_candidates: dict[int, set[str]],
    inconsistent: set[int],
) -> dict[int, str]:
    """Allocate on the unfiltered owner roster. Retrieval success never selects a confirmation owner."""
    roles: dict[int, str] = {}
    for i, owner in owners.items():
        if owner.aliases & forward_keys:
            roles[i] = "exclude:forward_alias"
        elif owner.aliases & train_keys:
            roles[i] = "exclude:ranker_candidate"
        elif not owner.skeleton:
            roles[i] = "exclude:unresolved_skeleton"
        elif i in inconsistent:
            roles[i] = "exclude:unverified_identity"
    for component in _components(owners):
        formulas = {owners[i].formula for i in component}
        role = "dev"
        if not (formulas & train_formulas):
            # One deterministic quarter of the remaining connected formula groups.
            token = ("v33/arm-a/1/" + "/".join(sorted(formulas))).encode("ascii")
            if not (formulas & forward_formulas):
                role = "confirm:novel_formula"
            elif hashlib.sha256(token).digest()[0] < 64:
                role = "confirm:seen_by_forward"
        for i in component:
            roles.setdefault(i, role)
    held = {a for i, o in owners.items() if roles[i].startswith("confirm:") for a in o.aliases}
    for i, keys in dev_candidates.items():
        if roles[i] == "dev" and keys & held:
            roles[i] = "exclude:dev_rival"
    return roles


def _emit_dev(out: Path, bags: Iterator[tuple[int, dict, dict]], ids: set[int]) -> dict[str, str]:
    dev = out / "dev"
    dev.mkdir()
    hashes = {}
    selected = ((b, m) for i, b, m in bags if i in ids)
    for chunk in batched(selected, 512):
        path = dev / f"bags_shard_{len(hashes):04d}.pt"
        rows, meta = zip(*chunk, strict=True)
        torch.save({"bags": rows, "bag_meta": meta}, path)
        hashes[path.name] = _sha(path)
    return hashes


def build(out: Path) -> dict:
    inputs = {}
    val, train, forward_keys, forward_formulas = _source(inputs)
    alias_scope = {a for o in val.values() for a in o.aliases}
    train_keys = {a for o in train.values() for a in o.aliases}
    train_formulas = {o.formula for o in train.values()}
    train_dir, val_dir = BAGS / "pretrain_25k_fold1_only/train", BAGS / "pretrain_25k/val"
    for path in sorted((BAGS / "pretrain_25k/spectra").glob("*.npy")):
        inputs[str(path)] = _sha(path)
    train_scans: set[int] = set()
    train_count = 0
    for _, b, m in _bags(train_dir, inputs, 1, train):
        train_scans.update(b["scan_ids"])
        train_keys.update(alias_scope.intersection(b["cand_ik14"]))
        train_keys.update(alias_scope.intersection(m["metric_keys"]))
        train_formulas.update(m["formulas"])
        train_count += 1
    val_scans: set[int] = set()
    candidates: dict[int, set[str]] = {}
    inconsistent: set[int] = set()
    for i, b, m in _bags(val_dir, inputs, 0, val):
        _require(not train_scans.intersection(b["scan_ids"]), "train/val packed scans overlap")
        _require(not val_scans.intersection(b["scan_ids"]), "duplicate packed validation scan")
        val_scans.update(b["scan_ids"])
        candidates[i] = alias_scope.intersection(b["cand_ik14"]) | alias_scope.intersection(m["metric_keys"])
        if val[i].formula != b["bag_formula"] or b["cand_ik14"][b["target"]] not in val[i].aliases:
            inconsistent.add(i)
    _require(train_count == 5355 and len(candidates) == 5332, "incomplete Arm A input")
    roles = partition(
        val,
        forward_keys=forward_keys,
        forward_formulas=forward_formulas,
        train_keys=train_keys,
        train_formulas=train_formulas,
        dev_candidates=candidates,
        inconsistent=inconsistent,
    )
    dev = {i for i in candidates if roles[i] == "dev"}
    confirm = {i for i in roles if roles[i].startswith("confirm:")}
    _require(bool(dev and confirm.intersection(candidates)), "empty dev or confirmation set")
    for group in _components(val):
        _require(not (group & dev and group & confirm), "split family")
    held = {a for i in confirm for a in val[i].aliases}
    _require(
        held.isdisjoint(train_keys | forward_keys) and all(held.isdisjoint(candidates[i]) for i in dev),
        "exposed confirmation truth",
    )
    dev_hashes = _emit_dev(out, _bags(val_dir, inputs, 0, val), dev)
    check = {i for i, _, _ in _bags(out / "dev", {}, 0, val)}
    _require(check == dev, "development readback mismatch")
    counts = {
        "train_retained": train_count,
        "source": len(roles),
        "retained": len(candidates),
        "by_role": dict(Counter(roles.values())),
        "retained_by_role": dict(Counter(roles[i] for i in candidates)),
        "confirmation_by_regime": dict(Counter(val[i].regime for i in confirm)),
        "confirmation_retained_by_regime": dict(
            Counter(val[i].regime for i in confirm.intersection(candidates))
        ),
    }
    manifest = {
        "version": 1,
        "counts": counts,
        "inputs_sha256": inputs,
        "dev_sha256": dev_hashes,
        "generator_sha256": _sha(Path(__file__)),
        "roles": roles,
        "retained_owners": sorted(candidates),
        "end_to_end_blind": False,
        "scope": "Fold A Forward and fold 1 ranker only. Earlier panel use, acquisition copies, templates "
        "and non-nested retrieval are not certified. Missing source owners are not ranked.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    out = parser.parse_args().out_dir.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to replace {out}")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.") as tmp:
        counts = build(Path(tmp))
        os.rename(tmp, out)
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
