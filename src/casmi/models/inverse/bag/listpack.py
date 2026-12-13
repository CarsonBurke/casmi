"""A held-out fold's list molecules copied out of the shared caches into one file set in id order: every catalogue
store row inside a judged bag's window, every extension row and every library row, each with its count fingerprint,
graph record and Morgan bits. Judging then reads a batch's rows as one sequential span instead of ~10^4 random rows
per bag.

    uv run python -m casmi.models.inverse.bag.listpack --held 0
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl

from .molecules import Molecules
from .rows import DIR

CHUNK = 1 << 17
NAMES = ("fp_idx", "fp_val", "g_data")


def path(held: int):
    return DIR / f"listpack_f{held}"


def list_ids(held: int) -> np.ndarray:
    from casmi.pipeline.crossfit import folds, lists, roster

    f = folds.load().sort("mol_id")
    fit_mask = folds.fit_mask(f["fold"].to_numpy(), f["buffer"].to_numpy(), (held,))
    table = roster.load()
    fit_bags = np.flatnonzero(fit_mask[table["mol_id"].to_numpy()])
    L = lists.Lists(lists.instrument_ppm(table, fit_bags), table)
    t = roster.judged(L.table.filter(pl.Series(L.usable))).filter(pl.col("fold") == held)
    _, mass = L.view(t["bag"].to_numpy(), None)
    c = L.cat
    s_lo, s_hi, _, _ = c.window(np.sort(mass), roster.WINDOW_PPM)
    lo, hi = lists._merge(s_lo, s_hi)
    store = np.concatenate([np.arange(a, b) for a, b in zip(lo.tolist(), hi.tolist(), strict=True)])
    return np.r_[store, c.n + np.arange(c.x)].astype(np.int64)


def _read(mols: Molecules, ids: np.ndarray):
    mols.prefetch(ids)
    off, idx, val = mols.fingerprints(ids)
    data, goff = mols.graphs(ids)
    return np.diff(off), idx, val, np.diff(goff), data, mols.morgan(ids)


def build(held: int, threads: int) -> dict:
    start = time.time()
    ids = list_ids(held)
    out = path(held)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    mols = Molecules()
    mols._pool = ThreadPoolExecutor(max(threads, 4))
    n = len(ids)
    fp_len = np.zeros(n, np.int64)
    g_len = np.zeros(n, np.int64)
    morgan = np.lib.format.open_memmap(tmp / "morgan.npy", "w+", np.uint64, (n, 32))
    chunks = [np.arange(a, min(a + CHUNK, n)) for a in range(0, n, CHUNK)]
    with contextlib.ExitStack() as stack, ThreadPoolExecutor(threads) as pool:
        files = {k: stack.enter_context(open(tmp / f"{k}.bin", "wb")) for k in NAMES}
        pending = {}
        for k, at in enumerate(chunks):
            pending[k] = pool.submit(_read, mols, ids[at])
            if k >= 2 * threads:
                _write(chunks, k - 2 * threads, pending.pop(k - 2 * threads).result(), fp_len, g_len, morgan, files)
        for k in sorted(pending):
            _write(chunks, k, pending[k].result(), fp_len, g_len, morgan, files)
    morgan.flush()
    np.save(tmp / "ids.npy", ids)
    np.save(tmp / "fp_off.npy", np.r_[0, np.cumsum(fp_len)])
    np.save(tmp / "g_off.npy", np.r_[0, np.cumsum(g_len)])
    from casmi.pipeline.crossfit import folds

    info = {"held": held, "fold_generation": folds.generation(), "ids": n, "fp_entries": int(fp_len.sum()),
            "graph_bytes": int(g_len.sum()), "seconds": time.time() - start}
    (tmp / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    return info


def _write(chunks, k, got, fp_len, g_len, morgan, files) -> None:
    at = chunks[k]
    fl, idx, val, gl, data, mg = got
    fp_len[at], g_len[at], morgan[at] = fl, gl, mg
    files["fp_idx"].write(idx.tobytes())
    files["fp_val"].write(val.tobytes())
    files["g_data"].write(data.tobytes())
    if k % 50 == 0:
        print(json.dumps({"chunk": k, "of": len(chunks)}), flush=True)


def is_current(held: int) -> bool:
    from casmi.pipeline.crossfit import folds

    p = path(held) / "info.json"
    if not p.exists():
        return False
    info = json.loads(p.read_text())
    return info.get("fold_generation") == folds.generation()


class ListPack:
    def __init__(self, held: int):
        from casmi.pipeline.crossfit import folds

        p = path(held)
        info = json.loads((p / "info.json").read_text())
        gen = info.get("fold_generation", "s1")
        active = folds.generation()
        assert gen == active, f"listpack_f{held} generation {gen!r} != {active!r}"
        self.ids = np.load(p / "ids.npy")
        self.fp_off = np.load(p / "fp_off.npy")
        self.g_off = np.load(p / "g_off.npy")
        self.morgan = np.load(p / "morgan.npy", mmap_mode="r")
        self.fp_idx = np.asarray(np.memmap(p / "fp_idx.bin", np.uint16, "r"))
        self.fp_val = np.asarray(np.memmap(p / "fp_val.bin", np.uint8, "r"))
        self.g_data = np.asarray(np.memmap(p / "g_data.bin", np.uint8, "r"))

    def find(self, ids: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(self.ids, ids)
        assert (pos < len(self.ids)).all() and (self.ids[pos] == ids).all(), "an id outside the fold's lists"
        return pos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    print(json.dumps(build(a.held, a.threads)), flush=True)


if __name__ == "__main__":
    main()
