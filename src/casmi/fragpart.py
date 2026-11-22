"""Fragment parts: a set of molecules' bond-cleavage fragments, stored compactly, in the one layout both molecule stores
keep them in (omni's packed stores, `casmi.e2s.kpack.PackedStore`; the inverse model's molecule parts).

A fragment is a set of a molecule's atoms, a bitmask: the low word holds atoms 0-63, the high word atoms 64-127.
Only molecules of more than `WIDE_ATOMS` atoms ever have a nonzero high word (0.4% of the NP store's molecules, 1.8%
of its fragments), so the high words are kept for those molecules alone. A part is a directory, CSR over its
molecules:

  f_off           (M + 1,) int64     molecule i's fragments are rows f_off[i]:f_off[i + 1]
  f_lo            (F,) uint64        each fragment's low word
  f_hi_off        (M,) int64         a wide molecule's first row in f_hi (its fragments' high words follow in order),
                                     or `NARROW` (-1) for a molecule of at most `WIDE_ATOMS` atoms
  f_hi            (H,) uint64        the wide molecules' high words, one a fragment
  f_cut_bonds     (F, K) int8        the bonds each fragment cuts, molecule-local, `NO_BOND` (-1) past its cuts (int16
                                     if a bond index passes 127); a fragment's cut count is its entries >= 0
  or f_cuts       (F,) uint8         the cut counts alone, for a part that keeps no cut bonds

and, where a store keeps the fragments' formulas (omni's), CSR on `formula_off`:

  formula_off     (M + 1,) int64
  formulas        (U, n_elements) uint8   each molecule's distinct fragment formulas (int16 if a count passes 255)
  formula_mass    (U,) float64            their masses, stored: a recompute is bit-exact for 75% of them only
  frag_formula    (F,) uint16             each fragment's formula, molecule-local (at most 65,536 a molecule)

`fragpart.json` holds the `Layout`: the format, the column dtypes, and the `Producer`: the enumerator that made the
fragments, its code digest (a store keyed on the fragments includes it), the order of a molecule's fragments, and the
largest cut count K. Within a molecule, fragments keep the producer's order; a reader asking for K' < K
(`max_cuts`) gets the subsequence of fragments of at most K' cuts.

Readers gather a batch's molecules back into the dense columns a store of the full columns holds
(`casmi.molstore.GROUPS`: zeros for a narrow molecule's high words, int16 cut bonds, int32 fragment formulas),
byte for byte: `Part.gather` (every field at once, into the caller's arrays, e.g. a pinned staging ring), or one
column at a time (`gather_hi`, `gather_cuts`, `copy_rows`). Every kernel is numba `nogil`, so a gather runs in a
thread beside a training loop. `write` makes a part from dense columns, losslessly or not at all.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numba import njit

FORMAT = 1
WIDE_ATOMS = 64
NARROW = -1
NO_BOND = -1
MANIFEST = "fragpart.json"
PART_FILES = ("f_off", "f_lo", "f_hi_off", "f_hi", "f_cut_bonds", "f_cuts", "formula_off", "formulas", "formula_mass",
              "frag_formula")
# Each narrowed column's dtypes, narrowest first: `write` takes the first that holds the part's values.
NARROWED = {"f_cut_bonds": (np.int8, np.int16), "formulas": (np.uint8, np.int16), "frag_formula": (np.uint16, np.int32)}
# The dense columns a reader gathers back to (`casmi.molstore.GROUPS`' dtypes).
DENSE = {"lo": np.uint64, "hi": np.uint64, "cuts": np.int8, "cut_bonds": np.int16, "frag_formula": np.int32,
         "formulas": np.int16}


@dataclass(frozen=True)
class Producer:
    """What made a part's fragments: the enumerator (a qualified name), its code digest (None: not recorded where the
    fragments were made), the order of a molecule's fragments (e.g. "mass-ascending", or "enumeration": the
    enumerator's own), and the largest cut count K it enumerated to."""

    enumerator: str
    digest: str | None
    order: str
    max_cuts: int


@dataclass(frozen=True)
class Layout:
    """A part's format and column dtypes: `cut_bonds` the dtype of f_cut_bonds (None: the part keeps f_cuts),
    `formulas` and `frag_formula` those of the formula part's (None: no formula part)."""

    format: int
    producer: Producer
    cut_bonds: str | None
    formulas: str | None = None
    frag_formula: str | None = None

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: Path) -> Layout:
        meta = json.loads(Path(path).read_text())
        if meta.get("format") != FORMAT:
            raise ValueError(f"fragment part {path} is format {meta.get('format')}; this reader reads {FORMAT}")
        return cls(**(meta | {"producer": Producer(**meta["producer"])}))


def narrowest(lo: int, hi: int, dtypes) -> np.dtype:
    """The first of `dtypes` that holds every value in [lo, hi]."""
    for dtype in map(np.dtype, dtypes):
        info = np.iinfo(dtype)
        if info.min <= lo and hi <= info.max:
            return dtype
    raise ValueError(f"no dtype of {[np.dtype(d).name for d in dtypes]} holds [{lo}, {hi}]")


def hi_offsets(f_off: np.ndarray, atoms: np.ndarray) -> np.ndarray:
    """`f_hi_off` (M,): each wide molecule's (more than `WIDE_ATOMS` atoms, `atoms` one a molecule) first row in f_hi,
    `NARROW` for the rest."""
    n = np.diff(np.asarray(f_off, np.int64))
    wide = np.asarray(atoms) > WIDE_ATOMS
    start = np.cumsum(np.where(wide, n, 0)) - np.where(wide, n, 0)
    return np.where(wide, start, NARROW).astype(np.int64)


def high_words(f_hi_off: np.ndarray, f_off: np.ndarray) -> int:
    """H, the number of high words a part with these offsets holds."""
    n = np.diff(np.asarray(f_off, np.int64))
    return int(n[np.asarray(f_hi_off) != NARROW].sum())


# ------------------------------------------------------------------------------------------------------- kernels


@njit(cache=True, nogil=True)
def split_hi(frag_hi, frag_off, hi_off, out):
    """The dense high words `frag_hi` of molecules 0, 1, ... (rows from frag_off[0], offsets `frag_off`, M + 1) into
    `out` at the f_hi rows `hi_off` (M, relative to `out`); returns how many of the narrow molecules' high words are
    nonzero (a lossless split has none)."""
    bad = 0
    base = frag_off[0]
    for i in range(len(hi_off)):
        a, b = frag_off[i] - base, frag_off[i + 1] - base
        h = hi_off[i]
        if h != NARROW:
            for k in range(b - a):
                out[h + k] = frag_hi[a + k]
        else:
            for k in range(a, b):
                if frag_hi[k] != 0:
                    bad += 1
    return bad


@njit(cache=True, nogil=True)
def count_cuts(cut_bonds, out):
    """Each fragment's cut count (its cut bonds >= 0) into `out`."""
    for f in range(cut_bonds.shape[0]):
        c = 0
        for k in range(cut_bonds.shape[1]):
            if cut_bonds[f, k] >= 0:
                c += 1
        out[f] = c


@njit(cache=True, nogil=True)
def gather_hi(dst, f_hi, hi_off, f_off, rows):
    """The dense high words of molecules `rows`, in order, into dst[:fragments]: a wide molecule's from `f_hi`, zeros
    for a narrow one's."""
    pos = 0
    for i in range(len(rows)):
        r = rows[i]
        n = f_off[r + 1] - f_off[r]
        h = hi_off[r]
        if h != NARROW:
            for k in range(n):
                dst[pos + k] = f_hi[h + k]
        else:
            for k in range(n):
                dst[pos + k] = 0
        pos += n


@njit(cache=True, nogil=True)
def gather_cuts(dst, cut_bonds, f_off, rows):
    """The cut counts of molecules `rows`' fragments, in order, into dst[:fragments]: each its cut bonds >= 0."""
    pos = 0
    for i in range(len(rows)):
        r = rows[i]
        for f in range(f_off[r], f_off[r + 1]):
            c = 0
            for k in range(cut_bonds.shape[1]):
                if cut_bonds[f, k] >= 0:
                    c += 1
            dst[pos] = c
            pos += 1


@njit(cache=True, nogil=True)
def copy_rows(dst, src, offsets, rows, width):
    """CSR rows `rows` of flat column `src` (`width` scalars an entry) into flat `dst`, in order, each value cast to
    dst's dtype: `casmi.e2s.kpack._copy_rows` for a column stored narrower than the batch holds it."""
    pos = 0
    for i in range(len(rows)):
        a, b = offsets[rows[i]] * width, offsets[rows[i] + 1] * width
        for k in range(a, b):
            dst[pos] = src[k]
            pos += 1


@njit(cache=True, nogil=True)
def _kept(f_off, cut_bonds, cuts, rows, max_cuts, keep_bonds):
    """Per molecule of `rows`, its fragments of at most `max_cuts` cuts."""
    out = np.zeros(len(rows), np.int64)
    for i in range(len(rows)):
        r = rows[i]
        n = 0
        for f in range(f_off[r], f_off[r + 1]):
            if keep_bonds:
                c = 0
                for k in range(cut_bonds.shape[1]):
                    if cut_bonds[f, k] >= 0:
                        c += 1
            else:
                c = cuts[f]
            if c <= max_cuts:
                n += 1
        out[i] = n
    return out


@njit(cache=True, nogil=True)
def _gather(f_off, f_lo, f_hi, hi_off, cut_bonds, cuts, frag_formula, rows, start, max_cuts, keep_bonds,
            o_lo, o_hi, o_cuts, o_bonds, o_formula):
    """`Part.gather`'s kernel: molecules `rows` (any order) to their output rows from `start` (per molecule, the
    prefix of the kept counts), read in ascending row order so reads coalesce. An output of length 0 is not
    written."""
    w_hi, w_cuts, w_bonds, w_formula = len(o_hi) > 0, len(o_cuts) > 0, len(o_bonds) > 0, len(o_formula) > 0
    zero = np.uint64(0)
    order = np.argsort(rows, kind="mergesort")
    for j in range(len(order)):
        i = order[j]
        r = rows[i]
        pos = start[i]
        h = hi_off[r]
        a = f_off[r]
        for f in range(a, f_off[r + 1]):
            if keep_bonds:
                c = 0
                for k in range(cut_bonds.shape[1]):
                    if cut_bonds[f, k] >= 0:
                        c += 1
            else:
                c = np.int64(cuts[f])
            if c > max_cuts:
                continue
            o_lo[pos] = f_lo[f]
            if w_hi:
                if h != NARROW:  # never a conditional expression: numba would unify uint64 and 0 as float64
                    o_hi[pos] = f_hi[h + f - a]
                else:
                    o_hi[pos] = zero
            if w_cuts:
                o_cuts[pos] = c
            if w_bonds:
                for k in range(cut_bonds.shape[1]):
                    o_bonds[pos, k] = cut_bonds[f, k]
            if w_formula:
                o_formula[pos] = frag_formula[f]
            pos += 1


# ---------------------------------------------------------------------------------------------------------- part


class Part:
    """A part on disk (module docstring), memory-mapped read-only. Columns are plain ndarray views of their maps
    (`casmi.molstore.MolStore`'s reason); the maps stay in `mapped` for page-cache advice."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.layout = lay = Layout.load(self.path / MANIFEST)
        want = {"f_off": "int64", "f_lo": "uint64", "f_hi_off": "int64", "f_hi": "uint64"}
        want |= {"f_cut_bonds": lay.cut_bonds} if lay.cut_bonds else {"f_cuts": "uint8"}
        if lay.formulas is not None:
            want |= {"formula_off": "int64", "formulas": lay.formulas, "formula_mass": "float64",
                     "frag_formula": lay.frag_formula}
        self.mapped = {n: _load(self.path / f"{n}.npy") for n in want}
        for name, array in self.mapped.items():
            if array.dtype != np.dtype(want[name]):
                raise ValueError(f"{self.path}: {name} is {array.dtype}, its layout says {want[name]}")
            setattr(self, name, np.asarray(array))
        m, f = len(self.f_off) - 1, int(self.f_off[-1])
        k = lay.producer.max_cuts
        if len(self.f_hi_off) != m or len(self.f_lo) != f or len(self.f_hi) != high_words(self.f_hi_off, self.f_off):
            raise ValueError(f"{self.path}: column lengths disagree with f_off")
        if lay.cut_bonds is None:
            self.f_cut_bonds = np.zeros((0, k), np.int8)
            if len(self.f_cuts) != f:
                raise ValueError(f"{self.path}: f_cuts holds {len(self.f_cuts)} fragments of {f}")
        else:
            self.f_cuts = np.zeros(0, np.uint8)
            if self.f_cut_bonds.shape != (f, k):
                raise ValueError(f"{self.path}: f_cut_bonds is {self.f_cut_bonds.shape}, not ({f}, {k})")
        if lay.formulas is None:
            self.frag_formula = np.zeros(0, np.uint16)
        elif len(self.frag_formula) != f or len(self.formula_off) != m + 1:
            raise ValueError(f"{self.path}: the formula part's lengths disagree with f_off")

    def __len__(self) -> int:
        return len(self.f_off) - 1

    @property
    def producer(self) -> Producer:
        return self.layout.producer

    @property
    def digest(self) -> str | None:
        """The producer's code digest, for a store keyed on these fragments."""
        return self.layout.producer.digest

    @property
    def keeps_cut_bonds(self) -> bool:
        return self.layout.cut_bonds is not None

    def cuts(self, rows: np.ndarray | None = None) -> np.ndarray:
        """The cut counts (uint8) of every fragment, or of molecules `rows`' fragments in order, either way the part
        is kept."""
        if rows is None:
            if not self.keeps_cut_bonds:
                return np.asarray(self.f_cuts, np.uint8)
            out = np.empty(len(self.f_lo), np.uint8)
            count_cuts(self.f_cut_bonds, out)
            return out
        rows = np.asarray(rows, np.int64)
        n = int((self.f_off[rows + 1] - self.f_off[rows]).sum())
        out = np.empty(n, np.uint8)
        if self.keeps_cut_bonds:
            gather_cuts(out, self.f_cut_bonds, self.f_off, rows)
        else:
            copy_rows(out, self.f_cuts, self.f_off, rows, 1)
        return out

    def counts(self, rows: np.ndarray, max_cuts: int | None = None) -> np.ndarray:
        """Per molecule of `rows`, its fragments (of at most `max_cuts` cuts)."""
        rows = np.asarray(rows, np.int64)
        if max_cuts is None or max_cuts >= self.producer.max_cuts:
            return (self.f_off[rows + 1] - self.f_off[rows]).astype(np.int64)
        return _kept(self.f_off, self.f_cut_bonds, self.f_cuts, rows, int(max_cuts), self.keeps_cut_bonds)

    def gather(self, rows: np.ndarray, *, lo: np.ndarray, hi: np.ndarray | None = None,
               cuts: np.ndarray | None = None, cut_bonds: np.ndarray | None = None,
               frag_formula: np.ndarray | None = None, max_cuts: int | None = None) -> np.ndarray:
        """Molecules `rows`' fragments, molecule after molecule in `rows`' order, each its fragments in the part's
        order (only those of at most `max_cuts` cuts, given), into the caller's arrays from row 0: `lo` (F',) and,
        where given, `hi` (F',) (zeros for a narrow molecule), `cuts` (F',), `cut_bonds` (F', K) and `frag_formula`
        (F',). The masks are 64-bit (uint64 or int64, the same bits); the rest of any integer dtype that holds
        them (`DENSE`, the dense store's, say). Reads in ascending row order. Returns each molecule's fragment
        count; rows past the total are left as they are.

        With `max_cuts`, `frag_formula` still indexes the molecule's whole formula table (formula_off), which also
        holds formulas only fragments of more cuts have: a fresh enumeration to `max_cuts` would number a smaller
        table."""
        rows = np.asarray(rows, np.int64)
        if len(rows) and (rows.min() < 0 or rows.max() >= len(self)):
            raise IndexError(f"rows outside the part's {len(self)} molecules")
        if cut_bonds is not None and not self.keeps_cut_bonds:
            raise ValueError(f"{self.path} keeps cut counts, not cut bonds")
        if frag_formula is not None and self.layout.formulas is None:
            raise ValueError(f"{self.path} has no formula part")
        k = self.producer.max_cuts if max_cuts is None else int(max_cuts)
        n = self.counts(rows, k)
        total = int(n.sum())
        for name, x, ndim in (("lo", lo, 1), ("hi", hi, 1), ("cuts", cuts, 1), ("cut_bonds", cut_bonds, 2),
                              ("frag_formula", frag_formula, 1)):
            if x is None:
                continue
            if x.ndim != ndim or len(x) < total:
                raise ValueError(f"{name} is {x.shape}: it must be {ndim}-D, holding the molecules' {total} fragments")
            if x.dtype.kind not in "iu" or (name in ("lo", "hi") and x.dtype.itemsize != 8):
                raise ValueError(f"{name} is {x.dtype}: {'a 64-bit mask' if name in ('lo', 'hi') else 'an integer'}")
        if cut_bonds is not None and cut_bonds.shape[1] != self.f_cut_bonds.shape[1]:
            raise ValueError(f"cut_bonds holds {cut_bonds.shape[1]} bonds a fragment, the part {self.f_cut_bonds.shape[1]}")
        start = np.cumsum(n) - n
        none = np.zeros(0, np.uint64)
        _gather(self.f_off, self.f_lo, self.f_hi, self.f_hi_off, self.f_cut_bonds, self.f_cuts, self.frag_formula,
                rows, start, k, self.keeps_cut_bonds, lo.view(np.uint64), none if hi is None else hi.view(np.uint64),
                np.zeros(0, np.uint8) if cuts is None else cuts,
                np.zeros((0, self.f_cut_bonds.shape[1]), np.int16) if cut_bonds is None else cut_bonds,
                np.zeros(0, np.int32) if frag_formula is None else frag_formula)
        return n


# ------------------------------------------------------------------------------------------------------- writing


def write(out: Path, columns: dict, atoms: np.ndarray, producer: Producer, *, links: dict | None = None,
          files: dict | None = None, chunk: int = 16384, before_chunk=None) -> Layout:
    """A part at `out` (which must not exist) from dense columns, the full store's names (`casmi.molstore.GROUPS`):
    `frag_off`, `frag_lo`, `frag_hi`, and `frag_cut_bonds` (and `frag_cuts`, checked against it, if given) or
    `frag_cuts` alone; with `formula_off`, `formulas`, `formula_mass` and `frag_formula` for a formula part. `atoms`:
    each molecule's atom count, which decides the wide ones. Arrays may be memory maps: they are read a chunk of
    molecules at a time (`before_chunk(c0, c1)` is called before molecules [c0, c1) are read: a store's read-ahead).
    `links`: a column's existing .npy file (an unchanged column: f_off, f_lo, formula_off, formula_mass), cloned
    instead of written; any other name clones a file the directory holds besides the part (a store's other columns,
    as `<name>.npy`). A clone is a reflink where the filesystem has them (btrfs: shared extents, no bytes copied),
    else a copy: never a hard link, which a writer of the source in place would rewrite under the part. `files`:
    other files' text by name (a store's manifest).

    Lossless or ValueError: every narrowed value is checked to round-trip, every narrow molecule's high words to be
    zero and every given cut count to be its cut bonds'. A column whose values outgrow its dtype is widened where
    it stands (`NARROWED`: what is written so far is cast to the next dtype), not written again from the start.
    Built beside `out` (a dead build's leftovers there are removed), synced, renamed into place."""
    out = Path(out)
    if out.exists():
        raise ValueError(f"{out} exists")
    if producer.max_cuts < 1:
        raise ValueError(f"max_cuts {producer.max_cuts}")
    for stale in out.parent.glob(f".{out.name}.tmp*"):
        pid = stale.name.rsplit(".tmp", 1)[1]
        if not pid.isdigit() or not _alive(int(pid)):
            shutil.rmtree(stale, ignore_errors=True)
    tmp = out.with_name(f".{out.name}.tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        return _write(tmp, out, columns, np.asarray(atoms), producer, links or {}, files or {}, chunk, before_chunk)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


class _Column:
    """A narrowed column being written: its file, widened where it stands when a value outgrows it."""

    def __init__(self, path: Path, name: str, shape: tuple, dtype=None):
        self.path, self.name, self.shape = path, name, shape
        self.dtype = np.dtype(dtype or NARROWED[name][0])
        self.array = _open(path, self.dtype, shape)
        self.done = 0  # rows written

    def put(self, a: int, b: int, values: np.ndarray) -> None:
        cast = values.astype(self.dtype)
        while not np.array_equal(cast, values):
            self._widen()
            cast = values.astype(self.dtype)
        self.array[a:b] = cast
        self.done = b

    def _widen(self) -> None:
        options = [np.dtype(d) for d in NARROWED[self.name]]
        if options.index(self.dtype) + 1 == len(options):
            raise ValueError(f"{self.name} holds values no dtype of {[d.name for d in options]} does")
        wider = options[options.index(self.dtype) + 1]
        part = self.path.with_suffix(".wider.npy")
        array = _open(part, wider, self.shape)
        for a in range(0, self.done, 1 << 24):
            array[a:min(self.done, a + (1 << 24))] = self.array[a:min(self.done, a + (1 << 24))]
        self.flush()
        del self.array
        os.replace(part, self.path)
        self.array, self.dtype = array, wider

    def flush(self) -> None:
        if isinstance(self.array, np.memmap):
            self.array.flush()


def _write(tmp: Path, out: Path, columns: dict, atoms: np.ndarray, producer: Producer, links: dict, files: dict,
           chunk: int, before_chunk) -> Layout:
    f_off = np.asarray(columns["frag_off"], np.int64)
    m = len(f_off) - 1
    if len(atoms) != m:
        raise ValueError(f"{len(atoms)} atom counts for {m} molecules")
    keep_bonds = "frag_cut_bonds" in columns
    has_formulas = "formulas" in columns
    same = {"f_off": "frag_off", "f_lo": "frag_lo"}
    if has_formulas:
        same |= {"formula_off": "formula_off", "formula_mass": "formula_mass"}
    for name, source in same.items():
        if name in links:
            _clone(links[name], tmp / f"{name}.npy")
        else:
            np.save(tmp / f"{name}.npy", np.asarray(columns[source]))
    for name, path in links.items():
        if name not in same and name not in PART_FILES:
            _clone(path, tmp / f"{name}.npy")
    for name, text in files.items():
        if name == MANIFEST:
            raise ValueError(f"{MANIFEST} is the part's own")
        (tmp / name).write_text(text)
    hi_off = hi_offsets(f_off, atoms)
    np.save(tmp / "f_hi_off.npy", hi_off)
    f_hi = _open(tmp / "f_hi.npy", np.uint64, (high_words(hi_off, f_off),))
    written = {}  # name: (source column, offsets group, column)
    if keep_bonds:
        shape = np.shape(columns["frag_cut_bonds"])
        if shape != (int(f_off[-1]), producer.max_cuts):
            raise ValueError(f"cut bonds of shape {shape}, not ({int(f_off[-1])}, K = {producer.max_cuts})")
        written["f_cut_bonds"] = ("frag_cut_bonds", "frag", _Column(tmp / "f_cut_bonds.npy", "f_cut_bonds", shape))
        cut_counts = None
    else:
        cut_counts = _open(tmp / "f_cuts.npy", np.uint8, (int(f_off[-1]),))
    if has_formulas:
        u_off = np.asarray(columns["formula_off"], np.int64)
        written["formulas"] = ("formulas", "formula", _Column(tmp / "formulas.npy", "formulas", np.shape(columns["formulas"])))
        written["frag_formula"] = ("frag_formula", "frag", _Column(tmp / "frag_formula.npy", "frag_formula",
                                                                   (int(f_off[-1]),)))
    for c0 in range(0, m, chunk):
        c1 = min(m, c0 + chunk)
        if before_chunk is not None:
            before_chunk(c0, c1)
        fa, fb = int(f_off[c0]), int(f_off[c1])
        span = {"frag": (fa, fb)}
        if has_formulas:
            span["formula"] = (int(u_off[c0]), int(u_off[c1]))
        for source, group, column in written.values():
            a, b = span[group]
            column.put(a, b, np.asarray(columns[source][a:b]))
        h0 = hi_off[c0:c1]
        wide = h0[h0 != NARROW]
        base = int(wide[0]) if len(wide) else 0
        n_hi = int(np.diff(f_off[c0:c1 + 1])[h0 != NARROW].sum())
        rel = np.where(h0 != NARROW, h0 - base, NARROW)
        if split_hi(np.asarray(columns["frag_hi"][fa:fb]), f_off[c0:c1 + 1], rel, f_hi[base:base + n_hi]):
            raise ValueError(f"a molecule of at most {WIDE_ATOMS} atoms has fragments with high words")
        if keep_bonds:
            bonds = np.asarray(columns["frag_cut_bonds"][fa:fb])
            if (bonds < NO_BOND).any() or (np.diff((bonds >= 0).astype(np.int8), axis=1) > 0).any():
                raise ValueError("cut bonds are not each fragment's bonds then -1 padding")
            if "frag_cuts" in columns:
                cuts = np.empty(fb - fa, np.uint8)
                count_cuts(bonds, cuts)
                if not np.array_equal(cuts, np.asarray(columns["frag_cuts"][fa:fb])):
                    raise ValueError("a fragment's cut count is not its cut bonds'")
        else:
            values = np.asarray(columns["frag_cuts"][fa:fb])
            if ((values < 0) | (values > producer.max_cuts)).any():
                raise ValueError(f"a cut count outside [0, {producer.max_cuts}]")
            cut_counts[fa:fb] = values
    for array in (f_hi, cut_counts):
        if isinstance(array, np.memmap):
            array.flush()
    for _, _, column in written.values():
        column.flush()
    dtypes = {name: column.dtype.name for name, (_, _, column) in written.items()}
    del f_hi, cut_counts, written
    layout = Layout(FORMAT, producer, dtypes.get("f_cut_bonds"), dtypes.get("formulas"), dtypes.get("frag_formula"))
    layout.save(tmp / MANIFEST)
    for file in tmp.iterdir():
        with open(file, "rb") as f:
            os.fsync(f.fileno())
    _fsync(tmp)
    os.replace(tmp, out)
    _fsync(out.parent)
    return layout


def _clone(src: Path, dst: Path) -> None:
    """`dst` a copy of `src`: a reflink where the filesystem has them, else bytes."""
    subprocess.run(["cp", "--reflink=auto", "--", str(src), str(dst)], check=True)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _load(path: Path) -> np.ndarray:
    """A part's column, memory-mapped (an empty one, which cannot be mapped, read whole)."""
    try:
        return np.load(path, mmap_mode="r")
    except ValueError:
        array = np.load(path)
        if array.size:
            raise
        return array


def _open(path: Path, dtype, shape) -> np.ndarray:
    """A new .npy file of `shape` to fill, memory-mapped (an empty one, which cannot be mapped, saved whole)."""
    if 0 in shape:
        np.save(path, np.zeros(shape, dtype))
        return np.zeros(shape, dtype)
    return np.lib.format.open_memmap(path, "w+", dtype, shape)


def _fsync(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
