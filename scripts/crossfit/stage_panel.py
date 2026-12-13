from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import OUT, catalogue, folds, panel, roster

SEED = 20261212
BATCH = 400
MAX_WEIGHT_RATIO = 5.0
POP_NP_NOT_PUBCHEM = "np not in PubChem"
POP_TIMSTOF_NP_OTHER = "other instrument of a class 1 np timstof molecule"
MIRROR_DOMAINS = ("qtof", "orbitrap", "itft")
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
    "absent|other|timstof": 250,
}
PAIRED_SAMPLE_TARGETS = {
    "present|other|timstof": 300,
    "absent|other|timstof": 160,
}
DEFAULT_N = 100


def _allocate_capped(sizes: dict[str, int], target: int, max_ratio: float = MAX_WEIGHT_RATIO) -> dict[str, int]:
    pos = {k: v for k, v in sizes.items() if v > 0}
    if target <= 0 or not pos:
        return dict.fromkeys(sizes, 0)
    total = sum(pos.values())
    if target >= total:
        return dict(sizes)
    keys = sorted(pos)
    if target < len(keys):
        top = sorted(keys, key=lambda k: (-pos[k], k))[:target]
        return {k: (1 if k in top else 0) for k in sizes}
    raw = {k: max(1, int(round(target * pos[k] / total))) for k in keys}
    raw = {k: min(raw[k], pos[k]) for k in keys}
    while sum(raw.values()) > target:
        drop = max((k for k in keys if raw[k] > 1), key=lambda k: raw[k] / pos[k])
        raw[drop] -= 1
    while sum(raw.values()) < target:
        add = max((k for k in keys if raw[k] < pos[k]), key=lambda k: pos[k] / max(raw[k], 1))
        raw[add] += 1
    for _ in range(target * 2):
        weights = {k: pos[k] / raw[k] for k in keys}
        hi_k = max(weights, key=weights.__getitem__)
        donors = [k for k in keys if raw[k] > 1 and k != hi_k and weights[k] < weights[hi_k]]
        if not donors:
            break
        lo_k = min(donors, key=lambda k: weights[k])
        if weights[hi_k] <= max_ratio * min(weights.values()):
            break
        if raw[hi_k] < pos[hi_k]:
            new_hi = pos[hi_k] / (raw[hi_k] + 1)
            new_lo = pos[lo_k] / (raw[lo_k] - 1)
            if max(new_hi, new_lo) >= weights[hi_k]:
                break
            raw[hi_k] += 1
            raw[lo_k] -= 1
        else:
            break
    return {k: raw.get(k, 0) for k in sizes}


def _pick_uniform(frame: pl.DataFrame, n: int, rng: np.random.Generator) -> pl.DataFrame:
    if n <= 0:
        return frame.head(0)
    if n >= frame.height:
        return frame
    idx = np.sort(rng.choice(frame.height, size=n, replace=False))
    return frame[idx]


def sample_cell_balanced(
    frame: pl.DataFrame,
    n: int,
    rng: np.random.Generator,
    stratum_col: str | None = None,
    max_weight_ratio: float = MAX_WEIGHT_RATIO,
) -> pl.DataFrame:
    if n <= 0:
        return frame.head(0).with_columns(stratum=pl.lit("all"), design_weight=pl.lit(1.0))
    if n >= frame.height:
        return frame.with_columns(stratum=pl.lit("all"), design_weight=pl.lit(1.0))
    if stratum_col is None or stratum_col not in frame.columns:
        chosen = _pick_uniform(frame, n, rng)
        return chosen.with_columns(stratum=pl.lit("all"), design_weight=pl.lit(float(frame.height) / float(chosen.height)))
    parts_by = {str(k[0]): g for k, g in frame.partition_by(stratum_col, as_dict=True).items()}
    alloc = _allocate_capped({k: g.height for k, g in parts_by.items()}, n, max_ratio=max_weight_ratio)
    out = []
    for k in sorted(parts_by):
        take = alloc[k]
        if take <= 0:
            continue
        g = parts_by[k]
        chosen = _pick_uniform(g, take, rng)
        out.append(chosen.with_columns(stratum=pl.lit(k), design_weight=pl.lit(float(g.height) / float(chosen.height))))
    return pl.concat(out)


def _np_not_pubchem_mask(frame: pl.DataFrame) -> np.ndarray:
    if not frame.height or "truth_row" not in frame.columns:
        return np.zeros(frame.height, dtype=bool)
    cat = catalogue.Catalogue()
    names = cat.manifest["prior"]
    tr = frame["truth_row"].to_numpy()
    have = np.flatnonzero((tr >= 0) & (tr < cat.n))
    if not have.size:
        return np.zeros(frame.height, dtype=bool)
    order = np.argsort(tr[have])
    prior = np.zeros((frame.height, len(names)), np.float32)
    prior[have[order]] = np.asarray(cat.prior[tr[have][order]])
    in_pc = prior[:, names.index("in_pubchem")] > 0
    in_np = (prior[:, names.index("in_coconut")] > 0) | (prior[:, names.index("in_lotus")] > 0)
    return (tr >= 0) & (tr < cat.n) & in_np & (~in_pc)


def mirror_batch_union(full: pl.DataFrame) -> pl.DataFrame:
    sub = full.filter(pl.col("population") == POP_TIMSTOF_NP_OTHER)
    if not sub.height:
        return pl.DataFrame(schema={"batch": pl.Int64, "remove_rows_keep_timstof": pl.List(pl.UInt32), "remove_rows_keep_other_instruments": pl.List(pl.UInt32)})
    per = sub.with_columns(
        keep_tims=pl.col("reference_rows").list.set_union("copy_rows").list.set_difference("timstof_rows"),
        keep_other=pl.col("timstof_rows").list.set_union("query_rows").list.set_union("copy_rows"),
    )
    return per.group_by("batch").agg(
        pl.col("keep_tims").list.explode(keep_nulls=False, empty_as_null=False).unique().sort().alias("remove_rows_keep_timstof"),
        pl.col("keep_other").list.explode(keep_nulls=False, empty_as_null=False).unique().sort().alias("remove_rows_keep_other_instruments"),
    ).sort("batch")


def _flat_ids(frame: pl.DataFrame, col: str) -> set[int]:
    return set(frame.select(pl.col(col).list.explode(keep_nulls=False, empty_as_null=False)).to_series().to_list())


def verify_mirror(full: pl.DataFrame, mirror: pl.DataFrame) -> dict:
    sub = full.filter(pl.col("population") == POP_TIMSTOF_NP_OTHER)
    if not sub.height:
        return {"ok": True, "batches": 0}
    m_batches = set(mirror["batch"].to_list())
    sub_batches = set(sub["batch"].to_list())
    pure = full.filter(pl.col("batch").is_in(list(m_batches))).height == sub.height
    copy_hits_tims = int(sub.select(pl.col("copy_rows").list.set_intersection("timstof_rows").list.len().sum()).item())
    keep_tims_missing_ref = 0
    keep_tims_removed_tims = 0
    keep_other_missing_tims = 0
    keep_other_missing_query = 0
    keep_other_missing_copy = 0
    for row in mirror.iter_rows(named=True):
        b = row["batch"]
        g = sub.filter(pl.col("batch") == b)
        kt = set(row["remove_rows_keep_timstof"])
        ko = set(row["remove_rows_keep_other_instruments"])
        tims = _flat_ids(g, "timstof_rows")
        ref = _flat_ids(g, "reference_rows")
        qry = _flat_ids(g, "query_rows")
        cpy = _flat_ids(g, "copy_rows")
        keep_tims_missing_ref += len(ref - kt)
        keep_tims_removed_tims += len(tims & kt)
        keep_other_missing_tims += len(tims - ko)
        keep_other_missing_query += len(qry - ko)
        keep_other_missing_copy += len(cpy - ko)
    ok = (
        pure
        and m_batches == sub_batches
        and keep_tims_missing_ref == 0
        and keep_tims_removed_tims == 0
        and keep_other_missing_tims == 0
        and keep_other_missing_query == 0
        and keep_other_missing_copy == 0
    )
    return {
        "ok": ok,
        "batches": len(m_batches),
        "pure_batches": pure,
        "copy_rows_overlapping_timstof": copy_hits_tims,
        "keep_timstof_missing_reference_rows": keep_tims_missing_ref,
        "keep_timstof_removed_timstof_rows": keep_tims_removed_tims,
        "keep_other_missing_timstof_rows": keep_other_missing_tims,
        "keep_other_missing_query_rows": keep_other_missing_query,
        "keep_other_missing_copy_rows": keep_other_missing_copy,
    }


def _write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp)
    os.replace(tmp, path)


def _write_text_atomic(text: str, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _cell_stats(frame: pl.DataFrame) -> dict:
    w = frame["design_weight"].to_numpy()
    cw = frame.group_by("cluster").agg(pl.col("design_weight").sum())["design_weight"].to_numpy()
    return {
        "bags": frame.height,
        "clusters": int(frame["cluster"].n_unique()),
        "ess_bag": float(w.sum() ** 2 / (w**2).sum()),
        "ess_cluster": float(cw.sum() ** 2 / (cw**2).sum()),
        "weight_ratio": float(w.max() / max(w.min(), 1e-12)),
    }


def stage_panel(
    table: pl.DataFrame | None = None,
    out_dir: Path | None = None,
    seed: int = SEED,
    max_weight_ratio: float = MAX_WEIGHT_RATIO,
    include_special_populations: bool = True,
) -> tuple[pl.DataFrame, dict]:
    table = roster.load() if table is None else table
    rng = np.random.default_rng(seed)
    t = roster.judged(table).with_columns(roster.cell(roster.judged(table)))
    public_mols = t.filter(pl.col("domain") != "timstof")["mol_id"].unique()
    np_timstof_bags = t.filter(pl.col("cell") == "present|np|timstof").select("mol_id", timstof_bag=pl.col("bag"))
    np_not_pc = _np_not_pubchem_mask(t) if include_special_populations else np.zeros(t.height, dtype=bool)
    t = t.join(np_timstof_bags, on="mol_id", how="left").with_columns(
        paired=(pl.col("domain") == "timstof") & pl.col("mol_id").is_in(public_mols.implode()),
        np_not_pubchem=pl.Series(np_not_pc),
        timstof_np_other=(pl.lit(include_special_populations) & (pl.col("domain") != "timstof") & pl.col("timstof_bag").is_not_null()),
    ).with_columns(
        timstof_bag=pl.when(pl.col("timstof_np_other")).then(pl.col("timstof_bag")).otherwise(pl.lit(None, dtype=pl.UInt32)),
    )
    cell_totals = {c: n for c, n in t.group_by("cell").len().iter_rows()}
    parts = []
    for (cell,), g in sorted(t.partition_by("cell", as_dict=True).items()):
        if cell in FULL_CELLS:
            parts.append(g.with_columns(stratum=pl.lit("all"), design_weight=pl.lit(1.0), population=pl.lit(None, dtype=pl.String)))
            continue
        g_not_pc = g.filter("np_not_pubchem")
        g_tims_other = g.filter(~pl.col("np_not_pubchem") & pl.col("timstof_np_other"))
        g_rest = g.filter(~pl.col("np_not_pubchem") & ~pl.col("timstof_np_other"))
        if g_not_pc.height:
            parts.append(g_not_pc.with_columns(stratum=pl.lit("np_not_pubchem"), design_weight=pl.lit(1.0), population=pl.lit(POP_NP_NOT_PUBCHEM)))
        if g_tims_other.height:
            parts.append(g_tims_other.with_columns(stratum=pl.lit("timstof_np_other"), design_weight=pl.lit(1.0), population=pl.lit(POP_TIMSTOF_NP_OTHER)))
        if not g_rest.height:
            continue
        if cell in PAIRED_SAMPLE_TARGETS:
            g_paired = g_rest.filter("paired")
            g_unpaired = g_rest.filter(~pl.col("paired"))
            if g_paired.height:
                parts.append(
                    sample_cell_balanced(g_paired, PAIRED_SAMPLE_TARGETS[cell], rng, stratum_col="fold", max_weight_ratio=max_weight_ratio)
                    .with_columns(stratum=pl.format("paired|{}", "stratum"), population=pl.lit(None, dtype=pl.String))
                )
            if g_unpaired.height:
                parts.append(
                    sample_cell_balanced(g_unpaired, SAMPLED_CELLS[cell], rng, stratum_col="fold", max_weight_ratio=max_weight_ratio)
                    .with_columns(stratum=pl.format("unpaired|{}", "stratum"), population=pl.lit(None, dtype=pl.String))
                )
        else:
            parts.append(
                sample_cell_balanced(g_rest, SAMPLED_CELLS.get(cell, DEFAULT_N), rng, stratum_col="fold", max_weight_ratio=max_weight_ratio)
                .with_columns(population=pl.lit(None, dtype=pl.String))
            )
    staged = pl.concat(parts, how="diagonal_relaxed").drop("np_not_pubchem", "timstof_np_other").sort("bag")
    assert staged["bag"].n_unique() == staged.height
    for cell, expected_total in cell_totals.items():
        got_total = float(staged.filter(pl.col("cell") == cell)["design_weight"].sum())
        assert abs(got_total - expected_total) < 1e-6, f"cell {cell}: weight sum {got_total} != {expected_total}"
    salt = hashlib.sha256(f"casmi-panel-{folds.generation()}-{seed}".encode()).digest()[:16]
    ids = {b: "m_" + hashlib.sha256(salt + int(b).to_bytes(8, "little")).hexdigest()[:8] for b in staged["bag"].to_list()}
    assert len(set(ids.values())) == len(ids)
    staged = staged.with_columns(molecule_id=pl.col("bag").replace_strict(ids, return_dtype=pl.String))
    is_mirror = pl.col("population") == POP_TIMSTOF_NP_OTHER
    base = staged.filter(pl.col("population").is_null() | ~is_mirror)
    mirror_rows = staged.filter(pl.col("population").is_not_null() & is_mirror)
    first = base.filter(pl.col("cell") == "present|np|timstof")
    rest = base.filter(pl.col("cell") != "present|np|timstof")
    rest = rest[rng.permutation(rest.height)]
    max_mult = int(base.group_by("mol_id").len()["len"].max()) if base.height else 1
    nb_base = max(max_mult, 1 + int(np.ceil(max(0, rest.height - max(0, BATCH - first.height)) / BATCH)))
    batch = np.empty(rest.height, np.int64)
    used = [set(first["mol_id"].to_list())] + [set() for _ in range(nb_base - 1)]
    fill = [first.height] + [0] * (nb_base - 1)
    for i, m in enumerate(rest["mol_id"].to_list()):
        j = next(k for k in sorted(range(nb_base), key=lambda k: fill[k]) if m not in used[k])
        batch[i] = j
        used[j].add(m)
        fill[j] += 1
    batched = [first.with_columns(batch=pl.lit(0, pl.Int64)), rest.with_columns(batch=pl.Series(batch))]
    mirror_batches = []
    next_batch = nb_base
    other_domains = [d for d in MIRROR_DOMAINS if mirror_rows.filter(pl.col("domain") == d).height]
    extra_domains = sorted(set(mirror_rows["domain"].unique().to_list()) - set(other_domains))
    for dom in [*other_domains, *extra_domains]:
        g_dom = mirror_rows.filter(pl.col("domain") == dom).sort("bag")
        if not g_dom.height:
            continue
        batched.append(g_dom.with_columns(batch=pl.lit(next_batch, pl.Int64)))
        mirror_batches.append({"batch": next_batch, "domain": dom, "bags": g_dom.height, "clusters": int(g_dom["cluster"].n_unique())})
        next_batch += 1
    nb = next_batch
    staged = pl.concat(batched).sort("bag")
    assert int(staged.group_by("batch", "mol_id").len()["len"].max()) == 1
    cell_stats = {cell: _cell_stats(g) for (cell,), g in sorted(staged.group_by("cell"), key=lambda x: x[0])}
    base_cell_stats = {
        cell: _cell_stats(g)
        for (cell,), g in sorted(staged.filter(pl.col("population").is_null()).group_by("cell"), key=lambda x: x[0])
    }
    pop_stats = {
        pop: _cell_stats(g)
        for (pop,), g in sorted(staged.filter(pl.col("population").is_not_null()).group_by("population"), key=lambda x: x[0])
    }
    summary = {
        "fold_generation": folds.generation(),
        "bags": staged.height,
        "batches": nb,
        "base_batches": nb_base,
        "mirror_batches": mirror_batches,
        "max_weight_ratio": max_weight_ratio,
        "cells": cell_stats,
        "base_cells": base_cell_stats,
        "populations": pop_stats,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        labelled = panel.removal(staged, table).sort("bag")
        assert labelled["bag"].to_list() == staged["bag"].to_list()
        full = labelled.join(
            staged.select("bag", "cell", "batch", "mol_id", "molecule_id", "design_weight", "population", "timstof_bag"),
            on="bag",
            how="left",
            maintain_order="left",
        )
        union = panel.batch_union(labelled, full["batch"])
        check = panel.verify(full, union, table)
        mirror = mirror_batch_union(full)
        m_check = verify_mirror(full, mirror)
        summary["store_check"] = check
        summary["mirror_check"] = m_check
        if not check["ok"]:
            raise SystemExit("rows of judged molecules survive the mask")
        if not m_check["ok"]:
            raise SystemExit(f"mirror mask check failed: {m_check}")
        _write_parquet_atomic(staged.drop("scans", "all_scans", "neutrals", strict=False), out_dir / "staged_bags.parquet")
        _write_parquet_atomic(full, out_dir / "removal.parquet")
        _write_parquet_atomic(union, out_dir / "removal_by_batch.parquet")
        _write_parquet_atomic(mirror, out_dir / "removal_mirror_by_batch.parquet")
        summary["sha256"] = {
            name: hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
            for name in ("staged_bags.parquet", "removal.parquet", "removal_by_batch.parquet", "removal_mirror_by_batch.parquet")
        }
        _write_text_atomic(json.dumps(summary, indent=2) + "\n", out_dir / "summary.json")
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
