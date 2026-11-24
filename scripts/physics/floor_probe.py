"""Inventory a 1%-of-base peak perturbation on the frozen N0 ranking rosters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.cache import random_access
from casmi.receipt import file_digest

EVAL = Path("data/eval_lists/v1")
TEST = Path("data/test")
REHEARSAL = Path("data/tmp/aligned_20261116/agents/submit2/kout_latest/writer")
F0 = EVAL / "f0_step4737"


def kept_above_floor(intensity):
    return intensity >= np.float32(.01) * intensity.max() if len(intensity) else np.zeros(0, bool)


class FlooredSpectra:
    """Read-only peak projection for the experiment's existing spectrum readers."""

    def __init__(self, original):
        self.original = original
        off = original.peak_off
        keep = np.empty(len(original.intensity), bool)
        lengths = np.empty(len(off) - 1, np.int64)
        for i, (a, b) in enumerate(zip(off[:-1], off[1:], strict=True)):
            mask = kept_above_floor(original.intensity[a:b])
            keep[a:b] = mask
            lengths[i] = np.count_nonzero(mask)
        self.peak_off = np.r_[0, np.cumsum(lengths)]
        self.mz = original.mz[keep]
        self.intensity = original.intensity[keep]
        for array in (self.peak_off, self.mz, self.intensity):
            array.flags.writeable = False

    def __getattr__(self, name):
        return getattr(self.original, name)

    def peaks(self, row):
        a, b = self.peak_off[row:row + 2]
        return self.mz[a:b], self.intensity[a:b]


def counts(root, rows):
    off = np.load(root / "peak_off.npy", mmap_mode="r")
    intensity = np.load(root / "intensity.npy", mmap_mode="r")
    random_access(intensity)
    rows = np.asarray(rows, dtype=np.int64)
    if (rows < 0).any() or (rows >= len(off) - 1).any():
        raise ValueError("Unknown physical spectrum row")
    before = off[rows + 1] - off[rows]
    after = np.empty(len(rows), np.int32)
    for k, (a, b) in enumerate(zip(off[rows], off[rows + 1], strict=True)):
        after[k] = kept_above_floor(intensity[a:b]).sum()
    return pl.DataFrame({"spectrum_row": rows, "original": before, "floored": after}).with_columns(
        c2_changed=pl.col("floored") < pl.col("original").clip(upper_bound=64),
        f_changed=pl.col("floored") < pl.col("original").clip(upper_bound=128),
        raw_changed=pl.col("floored") < pl.col("original"),
    )


def readers_by_bag(q, spec, links):
    links = links.explode("spectrum_row", empty_as_null=False).cast({"spectrum_row": pl.Int64})
    bound = links.join(spec, on="spectrum_row", how="left", validate="m:1")
    if bound["original"].null_count():
        raise ValueError("Query contains an unbound physical scan")
    return q.join(bound.group_by("qid").agg(pl.col("c2_changed", "f_changed", "raw_changed").any()),
                  on="qid", how="left", validate="1:1").with_columns(
        pl.col("c2_changed", "f_changed", "raw_changed").fill_null(False),
    )


def panel(q, readers, root, out, name):
    ids = q["spectra"].explode(empty_as_null=False).unique().sort().to_numpy()
    spectra = counts(root, ids)
    native = readers_by_bag(q.select("qid", "pool"), spectra, q.select("qid", spectrum_row="spectra"))
    c2 = readers_by_bag(q.select("qid", "pool"), spectra, q.select("qid", spectrum_row="q_spectra"))
    bags = (native.drop("c2_changed").join(c2.select("qid", "c2_changed"), on="qid", validate="1:1")
            .join(readers, on="qid", how="left", validate="1:1")
            .with_columns(pl.col("rows", "writer_rows").fill_null(0)))
    spectra.write_parquet(out / f"{name}_scans.parquet")
    bags.write_parquet(out / f"{name}_bags.parquet")
    return bags.group_by("pool").agg(
        bags=pl.len(), rows=pl.col("rows").sum(), writer_rows=pl.col("writer_rows").sum(),
        raw_bags=pl.col("raw_changed").sum(), f_bags=pl.col("f_changed").sum(), c2_bags=pl.col("c2_changed").sum(),
        f_rows=pl.col("rows").filter(pl.col("f_changed")).sum(),
        c2_rows=pl.col("writer_rows").filter(pl.col("c2_changed")).sum(),
    ).sort("pool").to_dicts()


def run(out):
    eval_query = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "pool", "spectra", "q_spectra"])
    eval_counts = (pl.scan_parquet(EVAL / "rows.parquet").group_by("qid").agg(
        rows=pl.len(), writer_rows=pl.col("q_cond").is_finite().sum()).collect())
    test_root = TEST / "spectra_store"
    test_query = pl.read_parquet(TEST / "queries.parquet", columns=["spectra"]).with_row_index("qid")
    test_meta = pl.read_parquet(test_root / "meta.parquet", columns=["adduct_id"]).with_row_index("spectrum_row")
    eligible = test_meta.filter(pl.col("adduct_id") >= 0)["spectrum_row"]
    test_query = test_query.with_columns(
        pool=pl.lit("placeholder"), q_spectra=pl.col("spectra").list.eval(
            pl.element().filter(pl.element().is_in(eligible.implode()))).list.head(9),
    )
    test_counts = (pl.scan_parquet(REHEARSAL / "ranked.parquet").with_columns(pl.len().over("qid", "formula").alias("n"))
                   .group_by("qid").agg(rows=pl.len(), writer_rows=(pl.col("n") > 1).sum()).collect())
    eval_root = Path("data/corpus/spectra_store")
    summary = {"eval": panel(eval_query, eval_counts, eval_root, out, "eval"),
               "placeholder": panel(test_query, test_counts, test_root, out, "placeholder")}
    specs = pl.scan_parquet(out / "eval_scans.parquet")
    view = pl.scan_parquet(F0 / "view_ll.parquet").select(pl.col("spectrum_row").cast(pl.Int64))
    table = view.join(specs, on="spectrum_row", how="left", validate="m:1")
    summary["f0_eval"] = table.select(views=pl.len(), changed=pl.col("f_changed").sum(),
                                      missing=pl.col("f_changed").null_count()).collect().row(0, named=True)
    if summary["f0_eval"]["missing"]:
        raise ValueError("Some release f0 views have no native scans")
    paths = [EVAL / "queries.parquet", EVAL / "rows.parquet", F0 / "view_ll.parquet", TEST / "queries.parquet",
             REHEARSAL / "ranked.parquet", test_root / "meta.parquet"]
    paths.extend(root / name for root in (eval_root, test_root) for name in ("intensity.npy", "peak_off.npy"))
    # The intensity stores are mmap input; their source generation is bound by stat without rereading every peak.
    summary["inputs"] = {str(path): (file_digest(path) if path.name != "intensity.npy"
                         else {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}) for path in paths}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        summary = run(args.out)
    summary.update(scope=scope.report(), main=usage.process())
    (args.out / "scope.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "inputs"}, indent=2))


if __name__ == "__main__":
    main()
