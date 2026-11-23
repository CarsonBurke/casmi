"""omni's serve call: a candidate table scored by one omni checkpoint, packed and read in one process, every input
an argument (nothing read relative to the working directory). The molecule records are the shared molecule
cache's, featurised into it where absent (`kgroups.records`, as `evaluate.pack` takes them), and stay there for a
later stage to find; their pack in `--work` is deleted once read, leaving the read's scores.

    python -m casmi.omni.serve --table T.parquet --queries Q.parquet --spectra STORE --ckpt ema_2822.pt \
        --work DIR --out C.parquet [--precision fp16] [--workers 4] [--shapes FAMILY.json]

The CLI is one call of `OmniServer`, the path held in a process (gen's beam holds one and calls it a round): the
network on the GPU, its graphs compiled and captured once, its tables read in one shape family
(`casmi.omni.shapes`: `--shapes`, default the cache's), so no call after the first compiles while the family holds
its table.

T: qid, ik14, smiles, one row per (qid, ik14). Q: qid, spectra (rows of the `SpectrumStore` at STORE). C: per row of
T in its order, `casmi.omni.evaluate.channels` (qid, ik14, score, ll, r_cell, r_list, prior, spec_max, spec_mean,
spec_min, n_spec), null where unscored (a structure without a record, a query without a readable spectrum).

The table is built and read exactly as the W1 evaluation's (`casmi.omni.evaluate`): each query read through its
readable spectra (`readable_spectra`: known singly charged adducts, high resolution as fwd-v2 trained), all of
them; the spectra packed with fwd-v2's peak cut and intensity power (`FWD_V2_PACKING`, fixed here so the call needs
no fwd-v2 checkpoint; a test holds them to it); the records the molecule cache's (`kgroups.records`,
`evaluate.pack`); the network rebuilt from its checkpoint alone (`evaluate.network`) and read at `--precision`
(`evaluate.TableReader`, as `evaluate.score` reads; fp16 by default, the evaluation's and the T4's). STORE's adduct vocabulary must be the network's,
whose ids the emission reads: a store that orders them otherwise is refused, not misread.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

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


def check_vocabulary(ckpt: Path, spectra) -> tuple[str, ...]:
    """The network's adduct vocabulary (its checkpoint memory-mapped, its weights unread), which `spectra`'s ids must
    index: a store that orders them otherwise is refused, not misread."""
    adducts = tuple(torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)["omni"]["adducts"])
    if tuple(spectra.adducts.names) != adducts:
        raise ValueError(f"{spectra.path if hasattr(spectra, 'path') else 'the store'}'s adduct vocabulary is not "
                         "the network's: its ids would index other adducts")
    return adducts


def checked(t: pl.DataFrame, q: pl.DataFrame, spectra, names: tuple = ("the table", "the queries")
            ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(table, queries) as read: the table's (qid, ik14, smiles), the queries' readable spectra (`readable_queries`);
    refuses a repeated (qid, ik14) or qid, a table query without its query, and spectra outside the store. `names`:
    the two's, for the refusals."""
    t = t.select(*ev.KEYS, "smiles")
    if t.select(pl.struct(ev.KEYS).is_duplicated().any()).item():
        raise ValueError(f"{names[0]} repeats a (qid, ik14)")
    q = q.select("qid", "spectra")
    if q["qid"].is_duplicated().any():
        raise ValueError(f"{names[1]} repeats a qid")
    if missing := t["qid"].unique().filter(~t["qid"].unique().is_in(q["qid"].cast(t.schema["qid"]).implode())).len():
        raise ValueError(f"{missing} of {names[0]}'s queries are not in {names[1]}")
    ids = q["spectra"].explode(empty_as_null=False)
    if len(ids) and (ids.min() < 0 or ids.max() >= len(spectra)):
        raise ValueError(f"{names[1]} names spectra outside the store")
    return t, readable_queries(q, spectra, t.schema["qid"])


class OmniServer:
    """omni's serve path held in one process: the network on the GPU, its read graphs compiled and captured once and
    kept, and its shape family (`casmi.omni.shapes`), so each `score` after the first pays its tables' pack, count
    and read and no compile, as long as the family holds them (a table that it does not hold grows it, compiling
    the shapes it changed alone). What gen's beam calls once a round and the CLI (`serve`) once. `shapes`: the
    family file (default the cache's for the network's read config); `workers`: the processes featurising records
    and collating batches."""

    def __init__(self, ckpt: Path, store: Path, amp: torch.dtype = torch.float16, shapes: Path | None = None,
                 workers: int = 4, device: torch.device | None = None, log=None):
        from casmi.omni import shapes as oshapes
        from casmi.omni import train as otrain
        from casmi.spectra import SpectrumStore

        self.spectra = SpectrumStore(store)
        self.adducts = check_vocabulary(ckpt, self.spectra)
        self.device = device or torch.device("cuda")
        self.amp, self.shapes_file, self.workers = amp, shapes, workers
        t0 = time.monotonic()
        self.log = log or (lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True))
        if amp == torch.float32:
            ev.require_fp32_matmul(self.device)
        otrain._Bypasses.installed()  # before any compile
        self.cfg, net, self.record = ev.network(ckpt, None)
        self.cfg = replace(self.cfg, workers=workers)
        self.net = net.to(self.device)
        self.family = oshapes.load(self.cfg, shapes)
        self.saved = self.family
        self.pool = torch.cuda.graph_pool_handle()
        self.reader = None
        self.calls = 0

    def score(self, table: pl.DataFrame, queries: pl.DataFrame, work: Path) -> pl.DataFrame:
        """`table`'s rows' channels (module docstring; T and Q as frames), in its order; `work` holds the call's pack,
        whose records are deleted once read. `self.last`: the call's seconds by stage and what it compiled."""
        from casmi.e2s.ktrain import keys_of
        from casmi.omni import data as odata
        from casmi.omni import shapes as oshapes
        from casmi.omni import train as otrain

        s0 = time.monotonic()
        seconds = {}

        def lap(name):
            nonlocal s0
            seconds[name] = time.monotonic() - s0
            s0 = time.monotonic()

        t, q = checked(table, queries, self.spectra)
        self.last = None  # set when the call returns
        work.mkdir(parents=True, exist_ok=True)
        compiled, layout, waited = {}, None, 0.0
        c0 = otrain.compile_record()
        try:
            ev.pack(work, t, q, self.spectra, SimpleNamespace(**FWD_V2_PACKING), {}, self.workers)
            lap("pack")
            got = ev.load_table(work)
            if isinstance(got, pl.DataFrame):  # no cell to read: every row unscored
                channels = ev.channels(got, np.zeros(0, np.int64), ev.nothing_read())
            else:
                tab, cells, _, store, spectra, raw, _ = got
                rs = odata.QueryReadSet(str(work), store, spectra, cells, self.cfg.cands)
                held = [self.family]
                counted = ev.count(work, self.cfg, self.net.cfg.adducts, np.unique(keys_of(rs.i_mol, rs.i_spec)),
                                   self.log, None, held)
                lap("count")
                sets = {"table": (rs, work / "edges.npz", raw)}
                if self.reader is None:
                    self.reader = ev.TableReader(self.cfg, counted["widest"], self.device, sets, held[0])
                else:
                    self.reader.retable(sets, counted["widest"], held[0])
                self.family = self.reader.family
                if self.family != self.saved:
                    self.saved = self.family = oshapes.save(self.family, self.shapes_file)
                lap("layout")
                self.reader.graphs(self.net, lambda: self.pool, self.amp)
                otrain.prewarm(self.reader.warm_inputs())
                lap("graphs")
                r = self.reader("table")
                if r["over"]:
                    raise AssertionError("a read batch overflowed")
                channels = ev.channels(tab, rs.i_cell, r)
                lap("read")
                layout, waited = self.reader.layout, r["loader_wait_s"]
            compiled = otrain.compile_record(c0)  # the count's and the graphs'
        finally:
            shutil.rmtree(work / "packed", ignore_errors=True)  # a copy of the cache's records, as large as the table
        if not channels.select(ev.KEYS).equals(t.select(ev.KEYS)):
            raise AssertionError("the channels' rows are not the table's, in its order")
        self.calls += 1
        self.last = {"seconds": seconds, "compile": compiled, "rows": t.height,
                     "scored": int(channels["score"].is_not_null().sum()), "layout": layout, "loader_wait_s": waited}
        return channels


def serve(table: Path, queries: Path, store: Path, ckpt: Path, work: Path, out: Path, amp: torch.dtype,
          workers: int, shapes: Path | None = None) -> dict:
    """`out`: `table`'s rows' channels under `ckpt` (module docstring), by one `OmniServer` call; `work` holds the
    pack and the read. Every input is checked before the network is built or anything packed."""
    from casmi.spectra import SpectrumStore

    t0 = time.monotonic()
    check_vocabulary(ckpt, SpectrumStore(store))
    t = pl.read_parquet(table, columns=[*ev.KEYS, "smiles"])
    q = pl.read_parquet(queries, columns=["qid", "spectra"])
    checked(t, q, SpectrumStore(store), (table, queries))
    server = OmniServer(ckpt, store, amp, shapes, workers)
    channels = server.score(t, q, work)
    out.parent.mkdir(parents=True, exist_ok=True)
    channels.write_parquet(out)
    return {"rows": t.height, "scored": server.last["scored"], "precision": str(amp).removeprefix("torch."),
            "read_seconds": server.last["seconds"], "compile": server.last["compile"],
            "seconds": time.monotonic() - t0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", type=Path, required=True, help="qid, ik14, smiles")
    ap.add_argument("--queries", type=Path, required=True, help="qid, spectra (rows of --spectra)")
    ap.add_argument("--spectra", type=Path, required=True, dest="store", help="the queries' SpectrumStore directory")
    ap.add_argument("--ckpt", type=Path, required=True, help="an omni run's ema_<step>.pt")
    ap.add_argument("--work", type=Path, required=True, help="a directory for the pack and the read")
    ap.add_argument("--out", type=Path, required=True, help="the channels parquet")
    ap.add_argument("--precision", choices=tuple(ev.PRECISIONS), default="fp16")
    ap.add_argument("--workers", type=int, default=4, help="processes featurising the records")
    ap.add_argument("--shapes", type=Path, help="the shape family file (`casmi.omni.shapes`; default the cache's)")
    args = ap.parse_args()
    paths = {k: getattr(args, k).resolve() for k in ("table", "queries", "store", "ckpt", "work", "out")}
    print(json.dumps(serve(**paths, amp=ev.PRECISIONS[args.precision], workers=args.workers,
                           shapes=args.shapes.resolve() if args.shapes else None), default=float))


if __name__ == "__main__":
    main()
