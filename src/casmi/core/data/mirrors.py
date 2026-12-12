from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

import casmi
from casmi.core.cache import file_arrays

ROOT = Path(casmi.__file__).resolve().parents[2]
LIBRARY_STORE = ROOT / "data/library/spectra_store"
MIRRORS = ROOT / "data/library/mirrors"
TOL = 1e-3
TOL_BUILD = 5e-3
ICOS = 0.99
N_MIN = 4
PROCESSED_MIN_PEAKS = 8
PREC = 1.5
VERSION = 1


@njit(cache=True)
def subset_copy(ma, mb, tol=TOL):
    if len(ma) > len(mb):
        ma, mb = mb, ma
    if len(ma) < PROCESSED_MIN_PEAKS:
        return False
    j = 0
    for x in ma:
        while j < len(mb) and mb[j] < x - tol:
            j += 1
        if j == len(mb) or mb[j] > x + tol:
            return False
    return True


@njit(cache=True)
def _pairs(mz, intensity, off, order, key, tol):
    cap = 1 << 20
    a = np.empty(cap, np.int64)
    b = np.empty(cap, np.int64)
    dmz = np.empty(cap, np.float32)
    icos = np.empty(cap, np.float32)
    k = 0
    m = len(order)
    for p in range(m):
        i = order[p]
        lo_i, hi_i = off[i], off[i + 1]
        q = p + 1
        while q < m and key[q] - key[p] <= tol:
            j = order[q]
            lo_j = off[j]
            worst = 0.0
            ok = True
            for t in range(hi_i - lo_i):
                d = abs(mz[lo_i + t] - mz[lo_j + t])
                if d > tol:
                    ok = False
                    break
                if d > worst:
                    worst = d
            if ok:
                s_ab = 0.0
                s_aa = 0.0
                s_bb = 0.0
                for t in range(hi_i - lo_i):
                    x = float(intensity[lo_i + t])
                    y = float(intensity[lo_j + t])
                    s_ab += x * y
                    s_aa += x * x
                    s_bb += y * y
                if k == len(a):
                    a = np.concatenate((a, np.empty(len(a), np.int64)))
                    b = np.concatenate((b, np.empty(len(b), np.int64)))
                    dmz = np.concatenate((dmz, np.empty(len(dmz), np.float32)))
                    icos = np.concatenate((icos, np.empty(len(icos), np.float32)))
                a[k] = min(i, j)
                b[k] = max(i, j)
                dmz[k] = worst
                icos[k] = s_ab / np.sqrt(max(s_aa * s_bb, 1e-300))
                k += 1
            q += 1
    return a[:k], b[:k], dmz[:k], icos[:k]


def candidate_pairs(mz: np.ndarray, intensity: np.ndarray, off: np.ndarray, tol: float = TOL_BUILD) -> dict[str, np.ndarray]:
    n = np.diff(off)
    if len(n) and n.min() < 1:
        raise ValueError("a spectrum without peaks has no copy rule")
    largest = mz[off[1:] - 1].astype(np.float64)
    if len(largest) and largest.max() >= 1e5:
        raise ValueError("the sort key assumes m/z below 1e5")
    order = np.lexsort((largest, n))
    key = n[order].astype(np.float64) * 1e5 + largest[order]
    a, b, dmz, icos = _pairs(mz, intensity, off, order, key, tol)
    s = np.lexsort((b, a))
    return {"a": a[s], "b": b[s], "dmz": dmz[s], "icos": icos[s]}


def groups(n_rows: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n_rows, n_rows))
    _, label = connected_components(g, directed=False)
    first = np.full(label.max() + 1, n_rows, np.int64)
    np.minimum.at(first, label, np.arange(n_rows, dtype=np.int64))
    return first[label]


def is_copy(pairs: dict[str, np.ndarray], tol: float = TOL, icos: float = ICOS, n_min: int = N_MIN,
            prec: float = PREC) -> np.ndarray:
    return ((pairs["dmz"] <= tol) & (pairs["icos"] >= icos) & (pairs["n"] >= n_min) & (pairs["dprec"] <= prec)
            & pairs["same_mode"])


def annotate(pairs: dict[str, np.ndarray], off: np.ndarray, precursor_mz: np.ndarray, mode: np.ndarray) -> dict[str, np.ndarray]:
    a, b = pairs["a"], pairs["b"]
    return pairs | {"n": np.diff(off)[a].astype(np.int16),
                    "dprec": np.abs(precursor_mz[a] - precursor_mz[b]).astype(np.float32),
                    "same_mode": mode[a] == mode[b]}


def pairs_with(store, mz: np.ndarray, intensity: np.ndarray, off: np.ndarray, precursor_mz: np.ndarray,
               mode: np.ndarray, tol: float = TOL_BUILD) -> dict[str, np.ndarray]:
    n_new, n_ref = np.diff(off), np.diff(store.peak_off)
    if not len(n_new):
        return {"a": np.zeros(0, np.int64), "b": np.zeros(0, np.int64), "dmz": np.zeros(0, np.float32),
                "icos": np.zeros(0, np.float32), "n": np.zeros(0, np.int16), "dprec": np.zeros(0, np.float32),
                "same_mode": np.zeros(0, bool)}
    if n_new.min() < 1:
        raise ValueError("a spectrum without peaks has no copy rule")
    new_key = np.sort(n_new.astype(np.float64) * 1e5 + mz[off[1:] - 1])
    ref_key = n_ref.astype(np.float64) * 1e5 + np.asarray(store.mz[store.peak_off[1:] - 1], np.float64)
    at = np.searchsorted(new_key, ref_key - tol)
    near = (at < len(new_key)) & (new_key[np.minimum(at, len(new_key) - 1)] <= ref_key + tol)
    rows = np.flatnonzero(near & (n_ref > 0))
    starts, stops = store.peak_off[rows], store.peak_off[rows + 1]
    take = np.concatenate([np.arange(a, b) for a, b in zip(starts, stops, strict=True)]) if len(rows) else \
        np.zeros(0, np.int64)
    both_off = np.concatenate([[0], np.cumsum(stops - starts), np.cumsum(n_new) + (stops - starts).sum()])
    both_mz = np.concatenate([np.asarray(store.mz[take], np.float64), mz.astype(np.float64)])
    both_in = np.concatenate([np.asarray(store.intensity[take], np.float32), intensity.astype(np.float32)])
    pairs = candidate_pairs(both_mz, both_in, both_off.astype(np.int64), tol)
    precursor = np.concatenate([store.precursor_mz[rows], precursor_mz]).astype(np.float64)
    modes = np.concatenate([store.meta["mode"].to_numpy()[rows], np.asarray(mode)])
    pairs = annotate(pairs, both_off, precursor, modes)
    index = np.concatenate([rows, len(store) + np.arange(len(n_new))]).astype(np.int64)
    keep = pairs["b"] >= len(rows)
    return {k: (index[v[keep]] if k in ("a", "b") else v[keep]) for k, v in pairs.items()}


def copies_in(store, mz: np.ndarray, intensity: np.ndarray, off: np.ndarray, precursor_mz: np.ndarray,
              mode: np.ndarray, n_min: int = N_MIN) -> np.ndarray:
    keep = np.diff(off) > 0
    if not keep.any():
        return np.zeros(0, np.int64)
    if not keep.all():
        take = np.concatenate([np.arange(off[i], off[i + 1]) for i in np.flatnonzero(keep)])
        mz, intensity = mz[take], intensity[take]
        off = np.concatenate([[0], np.cumsum(np.diff(off)[keep])])
        precursor_mz, mode = np.asarray(precursor_mz)[keep], np.asarray(mode)[keep]
    pairs = pairs_with(store, np.asarray(mz, np.float64), np.asarray(intensity, np.float32), off, precursor_mz, mode)
    copy = is_copy(pairs, n_min=n_min) & (pairs["a"] < len(store))
    return np.unique(pairs["a"][copy])


def copies_of(store, rows: np.ndarray, n_min: int = N_MIN) -> np.ndarray:
    rows = np.unique(np.asarray(rows, np.int64))
    rows = rows[np.diff(store.peak_off)[rows] > 0]
    if not len(rows):
        return np.zeros(0, np.int64)
    starts, stops = store.peak_off[rows], store.peak_off[rows + 1]
    take = np.concatenate([np.arange(a, b) for a, b in zip(starts, stops, strict=True)])
    off = np.concatenate([[0], np.cumsum(stops - starts)])
    found = copies_in(store, store.mz[take], store.intensity[take], off, store.precursor_mz[rows],
                      store.meta["mode"].to_numpy()[rows], n_min)
    return np.setdiff1d(found, rows)


def _compute(store: Path) -> dict[str, np.ndarray]:
    from casmi.core.spectra import SpectrumStore

    s = SpectrumStore(store)
    pairs = annotate(candidate_pairs(s.mz, s.intensity, s.peak_off), s.peak_off, s.precursor_mz,
                     s.meta["mode"].to_numpy())
    keep = is_copy(pairs)
    return pairs | {"group": groups(len(s), pairs["a"][keep], pairs["b"][keep])}


@dataclass(frozen=True)
class Mirrors:
    group: np.ndarray
    a: np.ndarray
    b: np.ndarray
    dmz: np.ndarray
    icos: np.ndarray
    n: np.ndarray
    dprec: np.ndarray
    same_mode: np.ndarray

    @classmethod
    def open(cls, store: Path = LIBRARY_STORE, root: Path = MIRRORS) -> Mirrors:
        name = f"v{VERSION}_build{TOL_BUILD:g}_tol{TOL:g}_icos{ICOS:g}_n{N_MIN}_prec{PREC:g}"
        arrays = file_arrays(root / name, store / "mz.npy", lambda: _compute(store))
        return cls(**{k: arrays[k] for k in cls.__dataclass_fields__})

    def copies(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, np.int64)
        return np.isin(self.group, self.group[rows])

    def pairs(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in ("a", "b", "dmz", "icos", "n", "dprec", "same_mode")}

    def copy_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        keep = is_copy(self.pairs())
        return self.a[keep], self.b[keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, default=LIBRARY_STORE)
    ap.add_argument("--root", type=Path, default=MIRRORS)
    args = ap.parse_args()
    m = Mirrors.open(args.store, args.root)
    a, _ = m.copy_pairs()
    size = np.bincount(m.group)[m.group]
    print(json.dumps({"rows": len(m.group), "candidate_pairs": len(m.a), "copy_pairs": len(a),
                      "rows_with_copy": int((size > 1).sum()), "groups_with_copy": int(((size > 1) & (m.group == np.arange(len(m.group)))).sum())}))


if __name__ == "__main__":
    main()
