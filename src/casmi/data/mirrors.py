"""Mirror copies: one deposited peak list held as several records of the reference library.

Public libraries re-deposit each other's records (GNPS, MoNA, MassBank, RIKEN and MS-DIAL share entries), so the
same acquisition can sit in the library store under several spec ids, usually under one structure and sometimes
under another. A record and its copy are not two acquisitions: excluding a query's own record by row while its copy
stays leaves the query able to match itself.

Rule (`is_copy`): equal peak count of at least `N_MIN`, every m/z in sorted order within `TOL` Da, intensities
aligned peak by peak at cosine `ICOS` or more, the same polarity, and precursor m/z within `PREC` Da. Measured on the
2026-11-19 store (`data/tmp/mirror_20261120/NOTES.md`): cross-library copies (gnps|mona, massbank|mona,
gnps|pluskal_ms2) sit at m/z differences of 1e-4 or less with intensity cosine >= .99 in 99.6-99.9% of pairs, RIKEN's
(3 decimals) at 5e-4 or less; same-compound pairs at larger differences pass the intensity test about half the time
(other collision energies, replicate scans). `PREC` is wide because some libraries store a nominal or recomputed
precursor for a copied record (MS-DIAL of RIKEN: 0.01-1.5 Da); it still separates MSn spectra of one fragment ion
under different parents (Pluskal, tens of Da). Below `N_MIN` peaks a copy cannot be told from an independent
acquisition of the same ion (one to three peaks agree within 1 mDa by chance or by chemistry), and it reads the same.

Copies are found with an exact index, not by comparing pairs: the store's spectra sorted by (peak count, largest
m/z), and each one compared with the spectra after it whose largest m/z lies within `TOL_BUILD`, which no pair under
the rule can fall outside. Every pair passing the m/z test at `TOL_BUILD` is kept with its largest m/z difference
(`dmz`), aligned intensity cosine (`icos`), peak count (`n`), precursor difference (`dprec`) and polarity agreement
(`same_mode`), so a stricter or looser rule (down to `TOL_BUILD`) is a filter of the stored pairs.

`group` gives each store row its copy group: the smallest row of its connected component under the rule (`TOL` and
`ICOS`), the row itself when it has no copy. Groups are closed under the relation: every row of a group copies some
other row of it, so "every copy of any of these rows" is `Mirrors.copies` (one `isin` over the store).

    uv run python -m casmi.data.mirrors          # builds data/library/mirrors (about 20 s, one process)

Built once per version of the library store's `mz.npy` (`casmi.cache.file_arrays`, keyed by its size and mtime); the
corpus store's rows are the library store's first rows, so the same map serves both.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from casmi.cache import file_arrays

ROOT = Path(__file__).resolve().parents[3]
LIBRARY_STORE = ROOT / "data/library/spectra_store"
MIRRORS = ROOT / "data/library/mirrors"
TOL = 1e-3  # Da: every m/z of a copy, in sorted order
TOL_BUILD = 5e-3  # Da: what the stored candidate pairs pass; a looser rule than TOL can be read off them
ICOS = 0.99  # aligned intensity cosine of a copy (rescaled or rounded intensities keep it near 1)
N_MIN = 4  # peaks
PREC = 1.5  # Da: precursor m/z of a copy
VERSION = 1  # of the pair search and rule; part of the cache directory's name


@njit(cache=True)
def _pairs(mz, intensity, off, order, key, tol):
    """Candidate pairs (store rows a < b) along `order` (sorted by `key` = peak count * 1e5 + largest m/z) whose
    sorted m/z all agree within `tol`; with their largest m/z difference and aligned intensity cosine."""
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
    """Every pair of spectra (CSR `mz`/`intensity` by `off`, each spectrum's m/z sorted ascending) with equal peak count
    and all sorted m/z within `tol`: rows `a` < `b`, `dmz`, `icos` (see the module docstring), sorted by (a, b)."""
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
    """Per row, the smallest row of its connected component under the edges (a, b)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n_rows, n_rows))
    _, label = connected_components(g, directed=False)
    first = np.full(label.max() + 1, n_rows, np.int64)
    np.minimum.at(first, label, np.arange(n_rows, dtype=np.int64))
    return first[label]


def is_copy(pairs: dict[str, np.ndarray], tol: float = TOL, icos: float = ICOS, n_min: int = N_MIN,
            prec: float = PREC) -> np.ndarray:
    """Which stored candidate pairs (with `n`, `dprec`, `same_mode`) are copies under the rule's parameters."""
    return ((pairs["dmz"] <= tol) & (pairs["icos"] >= icos) & (pairs["n"] >= n_min) & (pairs["dprec"] <= prec)
            & pairs["same_mode"])


def annotate(pairs: dict[str, np.ndarray], off: np.ndarray, precursor_mz: np.ndarray, mode: np.ndarray) -> dict[str, np.ndarray]:
    """`pairs` with each pair's peak count, precursor difference and polarity agreement."""
    a, b = pairs["a"], pairs["b"]
    return pairs | {"n": np.diff(off)[a].astype(np.int16),
                    "dprec": np.abs(precursor_mz[a] - precursor_mz[b]).astype(np.float32),
                    "same_mode": mode[a] == mode[b]}


def _compute(store: Path) -> dict[str, np.ndarray]:
    from casmi.spectra import SpectrumStore

    s = SpectrumStore(store)
    pairs = annotate(candidate_pairs(s.mz, s.intensity, s.peak_off), s.peak_off, s.precursor_mz,
                     s.meta["mode"].to_numpy())
    keep = is_copy(pairs)
    return pairs | {"group": groups(len(s), pairs["a"][keep], pairs["b"][keep])}


@dataclass(frozen=True)
class Mirrors:
    """The copy map of a spectrum store: `group` per row; the candidate pairs `a`, `b` with `dmz`, `icos`, `n`,
    `dprec`, `same_mode`."""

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
        """The map of `store`, built on first use for this version of its peaks."""
        name = f"v{VERSION}_build{TOL_BUILD:g}_tol{TOL:g}_icos{ICOS:g}_n{N_MIN}_prec{PREC:g}"
        arrays = file_arrays(root / name, store / "mz.npy", lambda: _compute(store))
        return cls(**{k: arrays[k] for k in cls.__dataclass_fields__})

    def copies(self, rows: np.ndarray) -> np.ndarray:
        """Mask over the store: every row that is one of `rows` or a copy of one (same group)."""
        rows = np.asarray(rows, np.int64)
        return np.isin(self.group, self.group[rows])

    def pairs(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in ("a", "b", "dmz", "icos", "n", "dprec", "same_mode")}

    def copy_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """The pairs (a, b) the groups were built from."""
        keep = is_copy(self.pairs())
        return self.a[keep], self.b[keep]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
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
