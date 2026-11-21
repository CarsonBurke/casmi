"""Pack a stage-2 shortlist for omni's read: `casmi.omni.evaluate.pack` on a test's own spectrum store, as its panel
builds pack a panel's (`pack_panel`). Run from omni's release tree (PYTHONPATH its `src`, the working directory the
run's tree), where `casmi.omni.evaluate score --out OUT` then reads OUT.

Each query keeps the spectra omni can read (`readable_spectra` under fwd-v2's resolution rule); the rows' records come
from the shared molecule cache (`kgroups.records`, featurising only what it lacks), and build.json records the store,
whose peak counts the read takes. A test has no truths: every row is `is_true` false. The store's adduct ids must
index the network's adduct vocabulary (`--ckpt`'s `omni.adducts`), which its read emits peaks under.

    python omni_pack.py --table T.parquet --queries Q.parquet --spectra STORE --ckpt CKPT --out OUT [--workers 4]

T: qid, ik14, smiles (one row per (qid, ik14)). Q: qid, spectra (rows of STORE).
"""

import argparse
from pathlib import Path

import polars as pl
import torch

from casmi.e2s.kgroups import FWD_V2
from casmi.forward.score import load_model
from casmi.omni import evaluate
from casmi.spectra import SpectrumStore


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("table", "queries", "spectra", "ckpt", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    t = pl.read_parquet(args.table, columns=["qid", "ik14", "smiles"])
    if t.select(pl.struct("qid", "ik14").is_duplicated().any()).item():
        raise ValueError("the table repeats a (qid, ik14)")
    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    store = SpectrumStore(args.spectra)
    vocabulary = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False)["omni"]["adducts"]
    if (args.spectra / "adducts.txt").read_text().split() != list(vocabulary):
        raise ValueError(f"{args.spectra}'s adducts are not the network's vocabulary")
    usable = evaluate.readable_spectra(store, fwd_cfg.high_res_only)
    q = pl.read_parquet(args.queries, columns=["qid", "spectra"]).filter(pl.col("qid").is_in(t["qid"].unique().implode()))
    q = q.select(pl.col("qid").cast(t.schema["qid"]),
                 spectra=pl.Series([sorted(int(s) for s in sp if usable[s]) for sp in q["spectra"].to_list()],
                                   dtype=pl.List(pl.Int64)))
    evaluate.pack(args.out, t.with_columns(is_true=pl.lit(False)), q, store, fwd_cfg,
                  {"table": args.table, "queries": args.queries, "store": store.path / "meta.parquet"}, args.workers)


if __name__ == "__main__":
    main()
