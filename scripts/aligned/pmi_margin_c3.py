"""Read fixed-pool discrimination or end-to-end C3 on the v4 portfolio protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.metric import grouped_rr
from scripts.aligned.stage1_guided_eval import _boot_ci, _c3_mrr25, _summarize

KEY = ["qid", "ik14"]
SCORES = ("writer_canon", "writer_pmi", "writer_frozen_pmi")
PANELS = {"np500": "np500_db.parquet", "clean_z": "clean_z.parquet"}


def frozen_prior(frame: pl.DataFrame, parent: pl.DataFrame) -> pl.DataFrame:
    """Join by drawing and exact formula, with any unsupported score propagated."""
    cols = [*KEY, "formula"]
    result = frame.join(parent.select(*cols, frozen_p=pl.col("writer_prior")), on=cols,
                        how="left", validate="1:1")
    return result.with_columns(writer_frozen_pmi=pl.col("writer_canon") - pl.col("frozen_p")).drop("frozen_p")



def db_scores(path: Path, meta: pl.DataFrame) -> pl.DataFrame:
    """The clean_z DB tape contains only the query's native single formula."""
    rows = pl.read_parquet(path)
    if "formula" in rows.columns:
        return rows
    truth_formula = meta.select(pl.col("qid").cast(rows.schema["qid"]), "formula")
    return rows.join(truth_formula, on="qid", how="left", validate="m:1")

def self_rank(rows: pl.DataFrame, meta: pl.DataFrame, score: str) -> np.ndarray:
    labels = meta.select(pl.col("qid").cast(pl.Int64), truth=pl.col("key"))
    ordered = (rows.with_columns(pl.col("qid").cast(pl.Int64))
               .join(labels, on="qid", validate="m:1")
               .sort("qid"))
    ids = ordered["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]]) if len(ids) else np.empty(0, dtype=int)
    values = ordered[score].cast(pl.Float64).to_numpy()
    keys = ordered["ik14"].to_numpy()
    rr = grouped_rr(starts, keys == ordered["truth"].to_numpy(), values, keys) if len(starts) else np.empty(0)
    full = np.zeros(len(labels), dtype=np.float64)
    full[np.searchsorted(labels["qid"].sort().to_numpy(), ids[starts])] = np.nan_to_num(rr, nan=0.)
    return full


def compare(parent: Path, treatment: Path, parent_db: Path, treated_db: Path, fixed: bool,
            panels: tuple[str, ...] = tuple(PANELS), generated_null: Path | None = None) -> tuple[dict, dict]:
    result, files = {}, {}
    for panel in panels:
        filename = PANELS[panel]
        meta_file = parent / f"{panel}_meta.parquet"
        meta = pl.read_parquet(meta_file)
        a_file = parent / f"{panel}_w0p00_canon.parquet"
        b_file = treatment / f"{panel}_w0p00_canon.parquet"
        a_reach_file = parent / f"{panel}_w0p00_reach.parquet"
        b_reach_file = (parent if fixed else treatment) / f"{panel}_w0p00_reach.parquet"
        a_db_file, b_db_file = parent_db / filename, treated_db / filename
        files[panel] = [meta_file, a_file, b_file, a_reach_file, b_reach_file, a_db_file, b_db_file]
        if not fixed:
            b_meta_file = treatment / meta_file.name
            b_meta = pl.read_parquet(b_meta_file)
            files[panel].append(b_meta_file)
            identity = ["qid", "key", "pool", "formula"]
            if not meta.select(identity).sort("qid").equals(b_meta.select(identity).sort("qid")):
                raise ValueError(f"{panel} generation changed the query population or truth formula")
        same_draws, same_db = a_file.samefile(b_file), a_db_file.samefile(b_db_file)
        a = pl.read_parquet(a_file)
        b = a if same_draws else pl.read_parquet(b_file)
        x = db_scores(a_db_file, meta)
        y = x if same_db else db_scores(b_db_file, meta)
        if fixed and not a.select(KEY).sort(*KEY).equals(b.select(KEY).sort(*KEY)):
            raise ValueError(f"{panel} fixed-pool treatment changed generated identities")
        x = frozen_prior(x, x)
        y = x if same_db else frozen_prior(y, x)
        a = frozen_prior(a, a)
        if fixed:
            b = a if same_draws else frozen_prior(b, a)
        elif generated_null is not None:
            null_file = generated_null / b_file.name
            null = pl.read_parquet(null_file)
            identity = [*KEY, "formula"]
            if not b.select(identity).sort(identity).equals(null.select(identity).sort(identity)):
                raise ValueError(f"{panel} the parent null scores address different generated drawings")
            b = frozen_prior(b, null)
            files[panel].append(null_file)
        reach = _summarize(pl.read_parquet(a_reach_file))
        treatment_reach = reach if fixed else _summarize(pl.read_parquet(b_reach_file))
        result[panel] = {
            "queries": len(meta), "fixed_pool": fixed,
            "parent_reach": reach, "treatment_reach": treatment_reach,
            "self_rank": {}, "with_db_rivals": {},
        }
        for score in SCORES if fixed or generated_null is not None else SCORES[:2]:
            self_a = self_rank(a, meta, score)
            self_b = self_a if same_draws else self_rank(b, meta, score)
            result[panel]["self_rank"][score] = {
                "parent": _boot_ci(self_a), "treatment": _boot_ci(self_b), "delta": _boot_ci(self_b - self_a)}
            db_a = _c3_mrr25(a, x, meta, score)
            db_b = db_a if same_draws and same_db else _c3_mrr25(b, y, meta, score)
            result[panel]["with_db_rivals"][score] = {
                split: {"parent": _boot_ci(db_a[split]), "treatment": _boot_ci(db_b[split]),
                        "delta": _boot_ci(db_b[split] - db_a[split])}
                for split in db_a
            }
    return result, files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--parent-db", type=Path, required=True)
    parser.add_argument("--treatment-db", type=Path, required=True)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--generated-null", type=Path,
                        help="Untouched parent canonical score tape on the treatment's regenerated candidates")
    parser.add_argument("--panel", choices=tuple(PANELS), action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result, files = compare(args.parent, args.treatment, args.parent_db, args.treatment_db, args.fixed,
                            tuple(args.panel or PANELS), args.generated_null)
    receipt.write(args.out, receipt.receipt(files, result))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
