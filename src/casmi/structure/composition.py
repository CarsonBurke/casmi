"""A structure's heavy-atom composition and its skeleton's ring count, read from the SMILES text, with no parse.

Both are functions of the skeleton (`casmi.structure.skeleton`: heavy atoms by element, bonds to a metal cut), so two
structures of one metric key share them. They are a necessary condition only, a coarser one than the skeleton, at
about a three-hundredth of its cost (a numba scan of the text: ~.3 us a structure against the skeleton's ~100 us), so
a gate that keys only the structures whose skeleton is a target's (`casmi.chem.keys_sharing`) reads them first and
draws skeletons only for the structures they leave.

`composition_rings(smiles)` gives per SMILES:
  composition  a 64-bit digest of the counts of its non-hydrogen atoms by atomic number (a dummy `*` is 0), as
               RDKit counts them parsing the SMILES; 0: unknown (text outside the subset read: any character or
               bracket atom it does not know), which matches every composition
  rings        the cyclomatic number E - V + C of the skeleton graph; -1: unknown, which matches every count. In a
               SMILES the chain and branch bonds form a spanning tree of each dot-separated part, so the ring-closure
               bonds number E - V + C. Unknown where that does not hold of the skeleton: the text holds a hydrogen
               atom of its own or an atom whose bonds the skeleton cuts (a metal, a dummy), or a ring-closure bond
               spans a dot (`C1.C1` is ethane)

Read: the organic subset (B C N O P S F Cl Br I, aromatic b c n o p s, `*`), bracket atoms (`[` isotope, an element
symbol RDKit knows or aromatic b c n o p s se as te, then anything up to `]`), bond and branch symbols `-=#$:/\\.()`,
and ring-closure labels (a digit, `%nn`, `%(n...)`). An element symbol followed by another lowercase letter is not
read. A digest equal for two different compositions only lets a pair through to the skeleton: never a wrong answer.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit
from rdkit import Chem

from casmi.structure.certify import METAL

UNKNOWN_RINGS = -1

_TABLE = Chem.GetPeriodicTable()
ONE = np.zeros(128, np.int64)  # an ASCII uppercase letter -> atomic number of that one-letter symbol (0: none)
TWO = np.zeros(128 * 128, np.int64)  # uppercase * 128 + lowercase -> atomic number of that two-letter symbol (0: none)
for _z in range(1, 119):
    _symbol = _TABLE.GetElementSymbol(_z)
    if len(_symbol) == 1:
        ONE[ord(_symbol)] = _z
    else:
        TWO[ord(_symbol[0]) * 128 + ord(_symbol[1])] = _z
AROMATIC = np.zeros(128, np.int64)  # lowercase letter -> atomic number of that one-letter aromatic symbol
for _symbol, _z in (("b", 5), ("c", 6), ("n", 7), ("o", 8), ("p", 15), ("s", 16)):
    AROMATIC[ord(_symbol)] = _z
AROMATIC_TWO = np.zeros(128 * 128, np.int64)  # bracket-only two-letter aromatic symbols
for _symbol, _z in (("se", 34), ("as", 33), ("te", 52)):
    AROMATIC_TWO[ord(_symbol[0]) * 128 + ord(_symbol[1])] = _z
ORGANIC = np.zeros(128, np.int64)  # one-letter organic-subset symbols outside brackets
for _symbol in "BCNOPSFI":
    ORGANIC[ord(_symbol)] = ONE[ord(_symbol)]
DUMMY = 128  # the counts' slot for `*` (atomic number 0)
LABELS = 100_000  # ring-closure labels: a digit, %nn and %(n) (up to 5 digits) name the integer n alike


@njit(cache=True, inline="always")
def _lower(c: int) -> bool:
    return 97 <= c <= 122


@njit(cache=True, inline="always")
def _digit(c: int) -> bool:
    return 48 <= c <= 57


@njit(cache=True, inline="always")
def _mix(h: np.uint64, v: np.uint64) -> np.uint64:
    """splitmix64 of `h` xor `v`."""
    x = (h ^ v) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def _scan(heap: np.ndarray, off: np.ndarray, one: np.ndarray, two: np.ndarray, aromatic: np.ndarray,
          aromatic_two: np.ndarray, organic: np.ndarray, metal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(off) - 1
    composition = np.zeros(n, np.uint64)
    rings = np.full(n, UNKNOWN_RINGS, np.int32)
    counts = np.zeros(DUMMY + 1, np.int64)
    is_open = np.zeros(LABELS, np.bool_)
    opened = np.empty(LABELS, np.int64)  # labels opened in this structure, to reset `is_open` after it
    for r in range(n):
        lo, hi = off[r], off[r + 1]
        counts[:] = 0
        n_open, n_opened, closures, ok, known = 0, 0, 0, True, True
        i = lo
        while i < hi and ok:
            c = heap[i]
            z = -1  # an atom read: its atomic number (0: dummy)
            if c == 91:  # [
                i += 1
                while i < hi and _digit(heap[i]):  # isotope
                    i += 1
                if i >= hi:
                    ok = False
                    break
                c = heap[i]
                nxt = heap[i + 1] if i + 1 < hi else 0
                if c == 42:  # *
                    z, i = 0, i + 1
                elif 65 <= c <= 90:
                    if _lower(nxt):
                        z, i = two[c * 128 + nxt], i + 2
                        if z == 0:
                            ok = False
                            break
                    else:
                        z, i = one[c], i + 1
                elif _lower(c):
                    if _lower(nxt) and aromatic_two[c * 128 + nxt]:
                        z, i = aromatic_two[c * 128 + nxt], i + 2
                    else:
                        z, i = aromatic[c], i + 1
                if z <= 0 and c != 42:
                    ok = False
                    break
                if i < hi and _lower(heap[i]):
                    ok = False
                    break
                while i < hi and heap[i] != 93 and heap[i] != 91:  # up to ]
                    i += 1
                if i >= hi or heap[i] != 93:
                    ok = False
                    break
                i += 1
            elif c == 42:  # *
                z, i = 0, i + 1
            elif c == 66 and i + 1 < hi and heap[i + 1] == 114:  # Br
                z, i = 35, i + 2
            elif c == 67 and i + 1 < hi and heap[i + 1] == 108:  # Cl
                z, i = 17, i + 2
            elif c < 128 and organic[c]:
                z, i = organic[c], i + 1
            elif c < 128 and aromatic[c]:
                z, i = aromatic[c], i + 1
            elif _digit(c) or c == 37:  # a ring-closure label
                if c != 37:
                    label, i = c - 48, i + 1
                elif i + 2 < hi and _digit(heap[i + 1]) and _digit(heap[i + 2]):
                    label, i = (heap[i + 1] - 48) * 10 + heap[i + 2] - 48, i + 3
                elif i + 1 < hi and heap[i + 1] == 40:  # %(n)
                    j, label = i + 2, 0
                    while j < hi and _digit(heap[j]) and j - i - 2 < 5:
                        label = label * 10 + heap[j] - 48
                        j += 1
                    if j == i + 2 or j >= hi or heap[j] != 41:
                        ok = False
                        break
                    i = j + 1
                else:
                    ok = False
                    break
                if is_open[label]:
                    is_open[label] = False
                    n_open -= 1
                    closures += 1
                elif n_opened < LABELS:
                    is_open[label] = True
                    opened[n_opened] = label
                    n_open += 1
                    n_opened += 1
                else:
                    ok = False
                    break
                continue
            elif c == 46:  # . : a ring-closure bond open across it joins two parts
                if n_open:
                    known = False
                i += 1
                continue
            elif c == 45 or c == 61 or c == 35 or c == 36 or c == 58 or c == 47 or c == 92 or c == 40 or c == 41:
                i += 1
                continue
            else:
                ok = False
                break
            if z == 1:
                known = False
            elif z == 0:
                counts[DUMMY] += 1
                known = False
            else:
                counts[z] += 1
                if metal[z]:
                    known = False
        for k in range(n_opened):
            is_open[opened[k]] = False
        if n_open:  # a ring-closure label left open: not a SMILES RDKit reads
            ok = False
        if not ok:
            continue
        h = np.uint64(0xC0FFEE)
        for z in range(DUMMY + 1):
            if counts[z]:
                h = _mix(h, np.uint64(z) << np.uint64(32) | np.uint64(counts[z]))
        composition[r] = h if h != 0 else np.uint64(1)
        if known:
            rings[r] = closures
    return composition, rings


def composition_rings(smiles: pl.Series) -> tuple[np.ndarray, np.ndarray]:
    """(composition (n,) u64, rings (n,) i32) of each of `smiles` (module docstring); a null is unknown (0, -1)."""
    arrow = smiles.cast(pl.String).rechunk().to_arrow().cast("large_string")
    _, offsets, data = arrow.buffers()
    off = np.frombuffer(offsets, np.int64, len(arrow) + 1, arrow.offset * 8)
    heap = np.frombuffer(data, np.uint8) if data is not None else np.zeros(0, np.uint8)
    composition, rings = _scan(heap, off, ONE, TWO, AROMATIC, AROMATIC_TWO, ORGANIC, METAL)
    if smiles.null_count():
        null = smiles.is_null().to_numpy()
        composition[null], rings[null] = 0, UNKNOWN_RINGS
    return composition, rings
