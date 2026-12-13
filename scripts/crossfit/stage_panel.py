from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import OUT, folds, panel, roster

SEED = 20261212
BATCH = 400
MAX_WEIGHT_RATIO = 5.0
FULL_CELLS = (
    "present|np|timstof",
    "absent|np|orbitrap",
    "absent|np|qtof",
    "present|synth|timstof",
    "present|synth|itft",
    "absent|other|itft",
)
SAMPLED_CELLS = {
    "present|other|timstof": 300,
    "absent|other|timstof": 300,
}
DEFAULT_N = 100


def _allocate_capped(sizes: dict[str, int], target: int, max_ratio: float = MAX_WEIGHT_RATIO) -> dict[str, int]:
    total = sum(sizes.values())
    if target >= total:
        return dict(sizes)
    keys = sorted(sizes)
    raw = {k: max(1, int(round(target * sizes[k] / total))) for k in keys}
    raw = {k: min(raw[k], sizes[k]) for k in keys}
    while sum(raw.values()) > target:
        drop = max((k for k in keys if raw[k] > 1), key=lambda k: raw[k] / sizes[k])
        raw[drop] -= 1
    while sum(raw.values()) < target:
        add = max((k for k in keys if raw[k] < sizes[k]), key=lambda k: sizes[k] / max(raw[k], 1))
        raw[add] += 1
    for _ in range(target * 2):
        weights = {k: sizes[k] / raw[k] for k in keys if raw[k] > 0}
        hi_k = max(weights, key=weights.__getitem__)
        lo_k = min(weights, key=weights.__getitem__)
        if weights[hi_k] <= max_ratio * weights[lo_k]:
            break
        if raw[hi_k] < sizes[hi_k] and raw[lo_k] > 1:
            raw[hi_k] += 1
            raw[lo_k] -= 1
        else:
            break
    return raw


def _pick_cluster_diverse(frame: pl.DataFrame, n: int, rng: np.random.Generator) -> pl.DataFrame:
    if n >= frame.height:
        return frame
    by_clu: dict[int, list[int]] = {}
    for row_i, clu in enumerate(frame["cluster"].to_list()):
        by_clu.setdefault(int(clu), []).append(row_i)
    order = list(by_clu)
    rng.shuffle(order)
    queues = []
    for c in order:
        idxs = by_clu[c]
        rng.shuffle(idxs)
        queues.append(idxs)
    picked: list[int] = []
    pos = 0
    while len(picked) < n:
        progressed = False
        for q in queues:
            if pos < len(q):
                picked.append(q[pos])
                progressed = True
                if len(picked) == n:
                    break
        if not progressed:
            break
        pos += 1
    return frame[np.sort(np.array(picked, dtype=np.int64))]


def sample_cell_balanced(
    frame: pl.DataFrame,
    n: int,
    rng: np.random.Generator,
    stratum_col: str | None = None,
    max_weight_ratio: float = MAX_WEIGHT_RATIO,
) -> pl.DataFrame:
    if n >= frame.height:
        return frame.with_columns(stratum=pl.lit("all"), design_weight=pl.lit(1.0))
    if stratum_col is None or stratum_col not in frame.columns:
        chosen = _pick_cluster_diverse(frame, n, rng)
        return chosen.with_columns(stratum=pl.lit("all"), design_weight=pl.lit(float(frame.height) / float(chosen.height)))
    parts_by = {str(k[0]): g for k, g in frame.partition_by(stratum_col, as_dict=True).items()}
    alloc = _allocate_capped({k: g.height for k, g in parts_by.items()}, n, max_ratio=max_weight_ratio)
    out = []
    for k in sorted(parts_by):
        take = alloc[k]
        if take <= 0:
            continue
        g = parts_by[k]
        chosen = _pick_cluster_diverse(g, take, rng)
        out.append(chosen.with_columns(stratum=pl.lit(k), design_weight=pl.lit(float(g.height) / float(chosen.height))))
    return pl.concat(out)


def stage_panel(
    table: pl.DataFrame | None = None,
    out_dir: Path | None = None,
    seed: int = SEED,
    max_weight_ratio: float = MAX_WEIGHT_RATIO,
) -> tuple[pl.DataFrame, dict]:
    table = roster.load() if table is None else table
    rng = np.random.default_rng(seed)
    t = roster.judged(table).with_columns(roster.cell(roster.judged(table)))
    parts = []
    for (cell,), g in sorted(t.partition_by("cell", as_dict=True).items()):
        if cell in FULL_CELLS:
            parts.append(g.with_columns(stratum=pl.lit("all"), design_weight=pl.lit(1.0)))
        else:
            parts.append(sample_cell_balanced(g, SAMPLED_CELLS.get(cell, DEFAULT_N), rng, stratum_col="fold", max_weight_ratio=max_weight_ratio))
    staged = pl.concat(parts, how="diagonal_relaxed").sort("bag")
    salt = hashlib.sha256(f"casmi-panel-{folds.generation()}-{seed}".encode()).digest()[:16]
    ids = {b: "m_" + hashlib.sha256(salt + int(b).to_bytes(8, "little")).hexdigest()[:8] for b in staged["bag"].to_list()}
    assert len(set(ids.values())) == len(ids)
    staged = staged.with_columns(molecule_id=pl.col("bag").replace_strict(ids, return_dtype=pl.String))
    first = staged.filter(pl.col("cell") == "present|np|timstof")
    rest = staged.filter(pl.col("cell") != "present|np|timstof")
    rest = rest[rng.permutation(rest.height)]
    nb = 1 + int(np.ceil(max(0, rest.height - (BATCH - first.height)) / BATCH))
    batch = np.empty(rest.height, np.int64)
    used = [set(first["mol_id"].to_list())] + [set() for _ in range(nb - 1)]
    fill = [first.height] + [0] * (nb - 1)
    for i, m in enumerate(rest["mol_id"].to_list()):
        j = next(k for k in sorted(range(nb), key=lambda k: fill[k]) if m not in used[k])
        batch[i] = j
        used[j].add(m)
        fill[j] += 1
    staged = pl.concat([first.with_columns(batch=pl.lit(0, pl.Int64)), rest.with_columns(batch=pl.Series(batch))]).sort("bag")
    cell_stats = {}
    for (cell,), g in sorted(staged.group_by("cell"), key=lambda x: x[0]):
        w = g["design_weight"].to_numpy()
        cw = g.group_by("cluster").agg(pl.col("design_weight").sum())["design_weight"].to_numpy()
        cell_stats[cell] = {
            "bags": g.height,
            "clusters": int(g["cluster"].n_unique()),
            "ess_bag": float(w.sum() ** 2 / (w**2).sum()),
            "ess_cluster": float(cw.sum() ** 2 / (cw**2).sum()),
            "weight_ratio": float(w.max() / max(w.min(), 1e-12)),
        }
    summary = {
        "fold_generation": folds.generation(),
        "bags": staged.height,
        "batches": nb,
        "max_weight_ratio": max_weight_ratio,
        "cells": cell_stats,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        staged.drop("scans", "all_scans", "neutrals", strict=False).write_parquet(out_dir / "staged_bags.parquet")
        labelled = panel.removal(staged, table)
        full = labelled.with_columns(staged["cell"], staged["batch"], staged["mol_id"], staged["molecule_id"], staged["design_weight"])
        union = panel.batch_union(labelled, staged["batch"])
        check = panel.verify(full, union, table)
        summary["store_check"] = check
        full.write_parquet(out_dir / "removal.parquet")
        union.write_parquet(out_dir / "removal_by_batch.parquet")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if not check["ok"]:
            raise SystemExit("rows of judged molecules survive the mask")
    return staged, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT / f"panel_{folds.generation()}")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-weight-ratio", type=float, default=MAX_WEIGHT_RATIO)
    args = parser.parse_args()
    _, summary = stage_panel(out_dir=args.out, seed=args.seed, max_weight_ratio=args.max_weight_ratio)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
