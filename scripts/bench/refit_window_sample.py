"""Freeze weighted off-formula catalogue rows without materializing the mass window."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.bench.refit_reference import checked


def draw(lo: int, hi: int, truth: int, qid: int, offsets: np.ndarray, reps: np.ndarray,
         first_row: np.ndarray) -> tuple[int, np.ndarray]:
    """Sample ceil(N/10) identities with equal inclusion probability in a measured window."""
    plan_start = int(offsets[lo])
    inside = lo <= truth < hi
    excluded = int(reps[truth]) if inside else 0
    n = int(offsets[hi]) - plan_start - excluded
    if n <= 0:
        return 0, np.empty(0, np.uint32)
    size = (n + 9) // 10
    label = f"roster-v2-off-formula:{qid}".encode()
    seed = int.from_bytes(hashlib.blake2b(label, digest_size=8).digest(), "little")
    selected = np.random.default_rng(seed).choice(n, size, replace=False, shuffle=False) + plan_start
    if inside:
        selected[selected >= offsets[truth]] += excluded
    selected.sort()
    groups = np.searchsorted(offsets, selected, side="right") - 1
    rows = first_row[groups] + selected - offsets[groups]
    return n, rows.astype(np.uint32)


def build(data: Path, parent: Path, out: Path) -> dict:
    plan_path = parent / "manifest.json"
    plan = json.loads(plan_path.read_text())
    roster = json.loads(checked(parent / "roster.json", plan["roster"]).read_text())
    files = data / "e2s/isomers"
    meta_path = files / "meta.json"
    if json.loads(meta_path.read_text())["build"] != plan["isomer_build"]:
        raise ValueError("the off-formula sample requires the frozen isomer rows")
    release = checked(data / "roster/v2/queries.parquet", roster["outputs"]["queries.parquet"])
    query_info = checked(parent / "queries.parquet", plan["outputs"]["queries.parquet"])
    panel = pl.read_parquet(query_info, columns=["qid", "pop", "local", "input_qid"])
    windows = (pl.scan_parquet(release).select("qid", "win_lo", "win_hi", "tgroup", "n_scans")
               .join(panel.lazy(), on="qid", how="inner", validate="1:1").sort("qid").collect())
    if len(windows) != len(panel):
        raise ValueError("the off-formula sample is missing query windows")
    reps = np.load(files / "group_rep.npy", mmap_mode="r")
    first = np.load(files / "group_off.npy", mmap_mode="r")
    offsets = np.r_[0, np.cumsum(reps, dtype=np.int64)]
    sides, samples = [], []
    cursor = 0
    for row in windows.iter_rows(named=True):
        n, chosen = draw(row["win_lo"], row["win_hi"], row["tgroup"], row["qid"], offsets, reps, first)
        m = len(chosen)
        sides.append({"qid": row["qid"], "pop": row["pop"], "local": row["local"], "input_qid": row["input_qid"],
                      "n_scans": row["n_scans"], "population": n, "sample_size": m, "start": cursor,
                      "stop": cursor + m, "log_inclusion_probability": math.log(m / n) if m else None})
        samples.append(chosen)
        cursor += m
    lookup = pl.DataFrame(sides).with_columns(pl.col("qid", "local", "input_qid").cast(pl.UInt32))
    lookup.write_parquet(out / "queries.parquet")
    np.save(out / "isomer_rows.npy", np.concatenate(samples), allow_pickle=False)
    counts = (lookup.group_by("pop").agg(pl.len().alias("queries"), pl.col("population").sum(),
                                        pl.col("sample_size").sum(),
                                        (pl.col("sample_size") * pl.col("n_scans")).sum().alias("candidate_scan_pairs"))
              .sort("pop").to_dicts())
    return {"truth_formula_plan": receipt.file_digest(plan_path), "isomer_meta": receipt.file_digest(meta_path),
            "roster": plan["roster"], "counts": counts, "method": "stratified uniform without replacement",
            "fraction": 0.1, "rounding": "ceiling", "stratum": "query", "role": "catalogue_only"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "truth-plan", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{a.out.name}-", dir=a.out.parent) as temporary:
        stage = Path(temporary)
        with usage.Scope(whole=True) as meter:
            result = build(a.data, a.truth_plan, stage)
        outputs = {p.name: receipt.file_digest(p) for p in stage.iterdir()}
        receipt.write(stage / "manifest.json", result | {"format": 1, "outputs": outputs, "scope": meter.report()})
        stage.rename(a.out)


if __name__ == "__main__":
    main()
