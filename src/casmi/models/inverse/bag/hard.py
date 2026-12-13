from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.pipeline.crossfit import ROOT, catalogue, folds, roster

SCHEMA = "hard_isomers.v1"
DIR = ROOT / "data/tmp/inverse_base"
TOP_K = 64


@njit(cache=True)
def _popcnt64(x: np.uint64) -> np.int32:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int32((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True, parallel=True)
def _mine_group(q_fps, q_pop, q_rows, q_idents, c_fps, c_pop, c_rows, out_rows, k):
    nq = len(q_rows)
    nc = len(c_rows)
    for qi in prange(nq):
        qp = q_pop[qi]
        qr = q_rows[qi]
        qid = q_idents[qi]
        top_s = np.full(k, -1.0, np.float32)
        top_r = np.full(k, -1, np.int64)
        min_pos = 0
        min_val = np.float32(-1.0)
        for ci in range(nc):
            cr = c_rows[ci]
            if cr in (qr, qid):
                continue
            inter = np.int32(0)
            for w in range(32):
                inter += _popcnt64(q_fps[qi, w] & c_fps[ci, w])
            denom = qp + c_pop[ci] - inter
            s = np.float32(inter / denom) if denom > 0 else np.float32(0.0)
            if s > min_val:
                top_s[min_pos] = s
                top_r[min_pos] = cr
                mp = 0
                mv = top_s[0]
                for j in range(1, k):
                    if top_s[j] < mv:
                        mv = top_s[j]
                        mp = j
                min_pos = mp
                min_val = mv
        order = np.argsort(-top_s)
        for j in range(k):
            out_rows[qi, j] = top_r[order[j]]


@njit(cache=True, parallel=True)
def _popcounts(fps):
    n = fps.shape[0]
    out = np.empty(n, np.int32)
    for i in prange(n):
        s = np.int32(0)
        for w in range(32):
            s += _popcnt64(fps[i, w])
        out[i] = s
    return out


def path_of(held: int) -> Path:
    return DIR / f"hard_isomers_f{held}"


def is_current(held: int, k: int = TOP_K) -> bool:
    d = path_of(held)
    meta_p = d / "meta.json"
    if not (meta_p.is_file() and (d / "keys.npy").is_file() and (d / "hard.npy").is_file()):
        return False
    meta = json.loads(meta_p.read_text())
    store_build = json.loads((catalogue.DIR / "manifest.json").read_text())["store_build"]
    return (
        meta.get("schema") == SCHEMA
        and meta.get("held") == held
        and meta.get("k", 0) >= k
        and meta.get("fold_generation") == folds.generation()
        and meta.get("store_build") == store_build
    )


def build(held: int, k: int = TOP_K) -> dict:
    t0 = time.time()
    cat = catalogue.Catalogue()
    t = roster.load()
    f = folds.load().sort("mol_id")
    mask = folds.fit_mask(f["fold"].to_numpy(), f["buffer"].to_numpy(), (held,))
    t_fit = t.filter(pl.col("mass_ok") & (pl.col("truth_row") >= 0) & (pl.col("truth_row") < cat.n) & pl.Series(mask[t["mol_id"].to_numpy()]))
    assert not t_fit["fold"].is_in([held]).any()
    keys = np.unique(t_fit["truth_row"].to_numpy().astype(np.int64))
    groups = np.searchsorted(cat.group_off, keys, "right") - 1
    order = np.argsort(groups, kind="stable")
    keys_o = keys[order]
    groups_o = groups[order]
    ug, g_start, g_cnt = np.unique(groups_o, return_index=True, return_counts=True)

    hard_o = np.full((len(keys_o), k), -1, np.int64)
    for gi, st, cnt in zip(ug.tolist(), g_start.tolist(), g_cnt.tolist(), strict=True):
        a, b = int(cat.group_off[gi]), int(cat.group_off[gi + 1])
        if b - a <= 1:
            continue
        q_rows = keys_o[st:st + cnt]
        q_idents = np.asarray(cat.ident[q_rows], np.int64)
        q_fps = np.asarray(cat.fp[q_rows], np.uint64)
        s_rows = np.arange(a, b, dtype=np.int64)
        canon = np.asarray(cat.ident[a:b], np.int64) == s_rows
        c_rows = s_rows[canon]
        if len(c_rows) <= 1:
            continue
        c_fps = np.asarray(cat.fp[a:b], np.uint64)[canon]
        q_pop = _popcounts(q_fps)
        c_pop = _popcounts(c_fps)
        buf = np.full((cnt, k), -1, np.int64)
        _mine_group(q_fps, q_pop, q_rows, q_idents, c_fps, c_pop, c_rows, buf, k)
        hard_o[st:st + cnt] = buf

    inv = np.argsort(order)
    hard = hard_o[inv]
    d = path_of(held)
    d.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    meta_p = d / "meta.json"
    if meta_p.exists():
        meta_p.unlink()
    keys_tmp = d / f"keys.{pid}.tmp.npy"
    hard_tmp = d / f"hard.{pid}.tmp.npy"
    meta_tmp = d / f"meta.{pid}.tmp.json"
    np.save(keys_tmp, keys)
    np.save(hard_tmp, hard)
    os.replace(keys_tmp, d / "keys.npy")
    os.replace(hard_tmp, d / "hard.npy")
    meta = {
        "schema": SCHEMA,
        "held": held,
        "fold_generation": folds.generation(),
        "store_build": cat.manifest["store_build"],
        "k": k,
        "molecules": int(len(keys)),
        "non_empty": int((hard[:, 0] >= 0).sum()),
        "seconds": time.time() - t0,
    }
    meta_tmp.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(meta_tmp, meta_p)
    return meta


class HardBank:
    def __init__(self, held: int, min_k: int = 1):
        d = path_of(held)
        meta = json.loads((d / "meta.json").read_text())
        store_build = json.loads((catalogue.DIR / "manifest.json").read_text())["store_build"]
        assert meta.get("schema") == SCHEMA
        assert meta.get("held") == held
        assert meta.get("k", 0) >= min_k
        assert meta.get("fold_generation") == folds.generation()
        assert meta.get("store_build") == store_build
        self.keys = np.load(d / "keys.npy", mmap_mode="r")
        self.hard = np.load(d / "hard.npy", mmap_mode="r")

    def get(self, truth_row: int) -> np.ndarray:
        pos = int(np.searchsorted(self.keys, truth_row))
        if pos < len(self.keys) and int(self.keys[pos]) == truth_row:
            arr = np.asarray(self.hard[pos], np.int64)
            return arr[arr >= 0]
        return np.zeros(0, np.int64)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--held", type=int, default=0)
    ap.add_argument("--k", type=int, default=TOP_K)
    a = ap.parse_args()
    print(json.dumps(build(a.held, a.k), indent=2), flush=True)
