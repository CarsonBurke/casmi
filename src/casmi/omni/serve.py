"""omni's serve call: a candidate table scored by one omni checkpoint, packed and read in one process, every input
an argument (nothing read relative to the working directory). The molecule records are the shared molecule
cache's, featurised into it where absent (`kgroups.records`, as `evaluate.pack` takes them), and stay there for a
later stage to find; their pack in `--work` is deleted once read, leaving the read's scores.

    python -m casmi.omni.serve --table T.parquet --queries Q.parquet --spectra STORE --ckpt ema_2822.pt \
        --work DIR --out C.parquet [--precision fp16] [--workers 4]

T: qid, ik14, smiles, one row per (qid, ik14). Q: qid, spectra (rows of the `SpectrumStore` at STORE). C: per row of
T in its order, `casmi.omni.evaluate.channels` (qid, ik14, score, ll, r_cell, r_list, prior, spec_max, spec_mean,
spec_min, n_spec), null where unscored (a structure without a record, a query without a readable spectrum).

The table is built and read exactly as the W1 evaluation's (`casmi.omni.evaluate`): each query read through its
readable spectra (`readable_spectra`: known singly charged adducts, high resolution as fwd-v2 trained), all of
them; the spectra packed with fwd-v2's peak cut and intensity power (`FWD_V2_PACKING`, fixed here so the call needs
no fwd-v2 checkpoint; a test holds them to it); the records the molecule cache's (`kgroups.records`,
`evaluate.pack`); the network rebuilt from its checkpoint alone (`evaluate.network`) and read at `--precision`
(`evaluate.score`; fp16 by default, the evaluation's and the T4's). STORE's adduct vocabulary must be the network's,
whose ids the emission reads: a store that orders them otherwise is refused, not misread.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import torch

from casmi import compile_cache
from casmi.omni import evaluate as ev

# fwd-v2's spectrum handling (`casmi.e2s.kgroups.FWD_V2`'s config), which every omni network was trained and
# evaluated under.
FWD_V2_PACKING = {"max_peaks": 128, "intensity_power": 0.5, "high_res_only": True}
NAME = "omni"


def readable_queries(queries: pl.DataFrame, spectra, qid_dtype) -> pl.DataFrame:
    """(qid, spectra): each query's readable spectra (`evaluate.readable_spectra`), sorted; empty where none."""
    usable = ev.readable_spectra(spectra, FWD_V2_PACKING["high_res_only"])
    keep = [sorted(int(s) for s in sp if usable[s]) for sp in queries["spectra"].to_list()]
    return queries.select(pl.col("qid").cast(qid_dtype), spectra=pl.Series(keep, dtype=pl.List(pl.Int64)))


def serve(table: Path, queries: Path, store: Path, ckpt: Path, work: Path, out: Path, amp: torch.dtype,
          workers: int) -> dict:
    """`out`: `table`'s rows' channels under `ckpt` (module docstring); `work` holds the pack and the read."""
    from casmi.spectra import SpectrumStore

    t0 = time.monotonic()
    spectra = SpectrumStore(store)
    adducts = tuple(torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)["omni"]["adducts"])
    if tuple(spectra.adducts.names) != adducts:
        raise ValueError(f"{store}'s adduct vocabulary is not the network's: its ids would index other adducts")
    t = pl.read_parquet(table, columns=[*ev.KEYS, "smiles"])
    if t.select(pl.struct(ev.KEYS).is_duplicated().any()).item():
        raise ValueError(f"{table} repeats a (qid, ik14)")
    q = pl.read_parquet(queries, columns=["qid", "spectra"])
    if q["qid"].is_duplicated().any():
        raise ValueError(f"{queries} repeats a qid")
    if missing := t["qid"].unique().filter(~t["qid"].unique().is_in(q["qid"].cast(t.schema["qid"]).implode())).len():
        raise ValueError(f"{missing} of {table}'s queries are not in {queries}")
    ids = q["spectra"].explode(empty_as_null=False)
    if len(ids) and (ids.min() < 0 or ids.max() >= len(spectra)):
        raise ValueError(f"{queries} names spectra outside {store}")
    q = readable_queries(q, spectra, t.schema["qid"])
    ev.pack(work, t, q, spectra, SimpleNamespace(**FWD_V2_PACKING), {"table": table, "queries": queries}, workers)
    try:
        ev.score([work], [ev.Read(NAME, ckpt, False, amp)])
    finally:
        shutil.rmtree(work / "packed")  # a copy of the cache's records, as large as the table
    channels = pl.read_parquet(work / "scores" / f"{NAME}_channels.parquet")
    if not channels.select(ev.KEYS).equals(t.select(ev.KEYS)):
        raise AssertionError("the channels' rows are not the table's, in its order")
    out.parent.mkdir(parents=True, exist_ok=True)
    channels.write_parquet(out)
    read = json.loads((work / "scores" / f"{NAME}.json").read_text())
    return {"rows": t.height, "scored": int(channels["score"].is_not_null().sum()), "precision": read["precision"],
            "read_seconds": read["seconds"], "seconds": time.monotonic() - t0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", type=Path, required=True, help="qid, ik14, smiles")
    ap.add_argument("--queries", type=Path, required=True, help="qid, spectra (rows of --spectra)")
    ap.add_argument("--spectra", type=Path, required=True, dest="store", help="the queries' SpectrumStore directory")
    ap.add_argument("--ckpt", type=Path, required=True, help="an omni run's ema_<step>.pt")
    ap.add_argument("--work", type=Path, required=True, help="a directory for the pack and the read")
    ap.add_argument("--out", type=Path, required=True, help="the channels parquet")
    ap.add_argument("--precision", choices=tuple(ev.PRECISIONS), default="fp16")
    ap.add_argument("--workers", type=int, default=compile_cache.SERVE_WORKERS,
                    help="processes featurising the records: at most the CPU grant, and "
                         f"{compile_cache.SERVE_WORKERS} without the lead's approval (CASMI_LEAD_APPROVED)")
    args = ap.parse_args()
    paths = {k: getattr(args, k).resolve() for k in ("table", "queries", "store", "ckpt", "work", "out")}
    workers = compile_cache.pool_size(args.workers, most=compile_cache.SERVE_WORKERS)
    print(json.dumps(serve(**paths, amp=ev.PRECISIONS[args.precision], workers=workers), default=float))


if __name__ == "__main__":
    main()
