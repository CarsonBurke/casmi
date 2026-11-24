"""Build canonical-spelling candidate stores ONCE on CPU for the lossless writer A/B panels (`np500_db` and `h1`).

    scripts/host/cpujob --mem 4G --threads 3 --name writer-eval-cands -- \\
        .venv/bin/python scripts/aligned/prep_eval_cands.py \\
        --out data/tmp/writer_lossless_20261123/cands --workers 3
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import polars as pl

from casmi import usage
from casmi.aligned.pack import vocab
from casmi.aligned.score import write_candidates

ROOT = Path(__file__).resolve().parents[2]
NP500_ROWS = ROOT / "data/tmp/verifier_20261122/np500/rows.parquet"
H1_TRUTH = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/stage_loss/transfer/components/h1_ranked.parquet"
H1_STAGE2 = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/w1/stage2/ranked.parquet"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    args = ap.parse_args()

    t0 = time.monotonic()
    tokens = vocab().tokens
    report = {}
    with usage.Scope() as scope:
        # 1. np500 DB rows (303,162 rows across 500 queries, same formula per query)
        np_out = args.out / "np500_db"
        if not (np_out / "build.json").exists():
            np_rows = pl.read_parquet(NP500_ROWS).filter(pl.col("pool") == "db").sort("qid", maintain_order=True)
            np_out.mkdir(parents=True, exist_ok=True)
            np_rows.select("qid", "ik14", "is_true", "formula").write_parquet(np_out / "table.parquet")
            w = write_candidates(np_out, np_rows.select("ik14", "smiles", "formula"), tokens, random=0,
                                 workers=args.workers, formulas=True)
            (np_out / "build.json").write_text(json.dumps(w, indent=1) + "\n")
            report["np500_db"] = w

        # 2. H1 (CASMI 2022) ranked candidates (52,119 rows across 105 queries)
        h1_out = args.out / "h1"
        if not (h1_out / "build.json").exists():
            ht = pl.read_parquet(H1_TRUTH)
            rk = pl.read_parquet(H1_STAGE2, columns=["qid", "ik14", "smiles"])
            h1_rows = ht.join(rk, on=["qid", "ik14"], how="left", maintain_order="left").sort("qid", maintain_order=True)
            assert h1_rows["smiles"].null_count() == 0, "missing H1 SMILES"
            h1_out.mkdir(parents=True, exist_ok=True)
            h1_rows.select("qid", "ik14", "positive", "formula", "stage2", "q", "fused").write_parquet(h1_out / "table.parquet")
            w = write_candidates(h1_out, h1_rows.select("ik14", "smiles", "formula"), tokens, random=0,
                                 workers=args.workers, formulas=True)
            (h1_out / "build.json").write_text(json.dumps(w, indent=1) + "\n")
            report["h1"] = w

    report["seconds"] = time.monotonic() - t0
    report["scope"] = scope.report()
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
