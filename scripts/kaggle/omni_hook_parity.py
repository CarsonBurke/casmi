"""Does the S2o overlay's omni hook reproduce omni's archived channels, run as the kernel runs it? (GPU, via mlq.)

`run` (under PYTHONPATH=TREE/src, the working directory TREE: a kernel-like tree whose src is the patched frozen W1
and whose data/models/omni is the omni release) calls the overlay's `submit.omni_channels` on a sample of whole eval
queries, their stage-1 top-500 rows (omni-full's readout frame) with W1's SMILES, read through the corpus spectrum
store, and writes the channels. `compare` pairs them with the archived ones in that frame (omni-full's read of
omni-kin2): per channel the max |difference| and Spearman, the share of queries whose omni_total top row agrees, and
the rows scored in one and not the other.

    python scripts/kaggle/omni_hook_parity.py run --tree TREE [--queries 120]
    python scripts/kaggle/omni_hook_parity.py compare
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
CANDS = DATA / "tmp/omnifull_20261120/readout/cands_omni-kin2.parquet"
SHORTLIST = DATA / "eval_v2g/shortlist_v3_frag_nosid_f.parquet"  # e2s.evaluate.W1_SHORT
QUERIES = DATA / "splits/queries.parquet"
OUT = DATA / "tmp/kaggle_20261121/omni_hook"
CHANNELS = ("omni_total", "omni_ll", "omni_r_cell", "omni_r_list", "omni_spec_max", "omni_spec_mean", "omni_spec_min")
SEED = 20261121


def run(tree: Path, n: int, workers: int) -> None:
    from casmi import submit
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    if not Path(submit.__file__).resolve().is_relative_to(tree.resolve()):
        raise SystemExit(f"casmi.submit imported from {submit.__file__}, not {tree}")
    keep = pl.scan_parquet(CANDS).select("qid").unique().sort("qid").collect().sample(n, seed=SEED)
    rows = pl.scan_parquet(CANDS).select("qid", "ik14").join(keep.lazy(), on="qid", how="semi").collect()
    smiles = pl.read_parquet(SHORTLIST, columns=["qid", "ik14", "smiles"]).with_columns(pl.col("qid").cast(rows["qid"].dtype))
    table = rows.join(smiles, on=["qid", "ik14"], how="left", validate="1:1")
    assert table["smiles"].null_count() == 0, "a readout row without W1's SMILES"
    queries = read_queries(QUERIES).with_columns(pl.col("qid").cast(rows["qid"].dtype)).join(keep, on="qid", how="semi")
    start = time.monotonic()
    channels = submit.omni_channels(tree / "data/models/omni", table, queries, SpectrumStore(DATA / "corpus/spectra_store"),
                                    workers, tree / "work/omni")
    OUT.mkdir(parents=True, exist_ok=True)
    channels.write_parquet(OUT / "channels.parquet")
    print(json.dumps({"rows": table.height, "queries": n, "seconds": time.monotonic() - start}))


def compare() -> None:
    got = pl.read_parquet(OUT / "channels.parquet")
    ref = pl.scan_parquet(CANDS).select("qid", "ik14", *CHANNELS, "spec_n").join(
        got.lazy().select("qid", "ik14"), on=["qid", "ik14"], how="semi").collect()
    j = ref.join(got, on=["qid", "ik14"], how="full", suffix="_hook", coalesce=True, validate="1:1")
    report = {"rows": j.height, "queries": j["qid"].n_unique(),
              "scored_ref_only": int((j["omni_total"].is_not_null() & j["omni_total_hook"].is_null()).sum()),
              "scored_hook_only": int((j["omni_total"].is_null() & j["omni_total_hook"].is_not_null()).sum()),
              "spec_n_equal": bool((j["spec_n"].cast(pl.Float64) == j["spec_n_hook"]).fill_null(True).all())}
    both = j.filter(pl.col("omni_total").is_not_null() & pl.col("omni_total_hook").is_not_null())
    for c in CHANNELS:
        a, b = both[c].to_numpy(), both[f"{c}_hook"].to_numpy()
        report[c] = {"max_abs": float(np.nanmax(np.abs(a - b))), "p999_abs": float(np.nanquantile(np.abs(a - b), 0.999)),
                     "spearman": float(both.select(pl.corr(c, f"{c}_hook", method="spearman")).item())}
    top = (both.sort("omni_total", descending=True).group_by("qid", maintain_order=True).first().select("qid", "ik14")
           .join(both.sort("omni_total_hook", descending=True).group_by("qid", maintain_order=True).first()
                 .select("qid", ik14_hook="ik14"), on="qid"))
    report["top1_agree"] = float((top["ik14"] == top["ik14_hook"]).mean())
    (OUT / "compare.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("run", "compare"))
    ap.add_argument("--tree", type=Path)
    ap.add_argument("--queries", type=int, default=120)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.tree, a.queries, a.workers) if a.stage == "run" else compare()


if __name__ == "__main__":
    main()
