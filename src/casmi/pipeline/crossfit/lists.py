"""Batches of bags with their whole mass windows: the list a bag is scored against is everything a server could list
within `WINDOW_PPM` of its measured mass, never a learned shortlist and never edited for the answer.

A list has three contiguous slices of the batch's rows: catalogue store rows, catalogue extension rows, and library
rows: structures of measured molecules that no catalogue holds, which a server lists because it owns their spectra.
Bags of one batch are neighbours in mass, so the batch reads one merged row range per slice (`rows`), encoded once.
Tautomeric duplicate rows (`ident != row`) are masked: one outcome per identity.

Two per-row fold bitmasks say what a bag may not see, by the bag's fold alone:

  hide   library rows of the bag's own fold and of that fold's buffer. A judged molecule is unmeasured as far as its
         fold's model knows, so neither it nor its relatives have a library row; fit bags are shown the same thing
         (their own fold's library rows hidden), so "in no catalogue" means "not listed" in training as in judging.
         Library rows of folds held out of the fit are not loaded at all (`library`).
  skel   catalogue rows whose heavy-atom skeleton is the skeleton of a molecule of that fold. Applied only to bags
         marked `withheld`: simulated absence. The rule removes a fold's skeletons wholesale, so the list does not
         depend on which of the fold's molecules is the answer. Families never cross folds, so a skeleton has one fold.

`Batch.target` is the batch row of the truth if the bag may see it, or -1: "the truth is not listed" (in no
catalogue, outside the window, or withheld). That is the only place a label is read.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import numpy as np
import polars as pl

from casmi.crossfit import catalogue, folds, pack, roster

WINDOW_PPM = roster.WINDOW_PPM
MAX_SCANS = max(roster.TEST_SPECTRA_COUNTS)
DOMAINS = ("timstof", "orbitrap", "qtof", "itft")


@dataclass
class Batch:
    bag: np.ndarray        # (B,) roster bag ids, ascending query mass
    scans: np.ndarray      # (B, MAX_SCANS) pack rows, -1 padded
    mass: np.ndarray       # (B,) float64 query neutral mass
    domain: np.ndarray     # (B,) index into DOMAINS
    bit: np.ndarray        # (B,) uint8 1 << fold of the bag (0: a served query, nothing hidden)
    withheld: np.ndarray   # (B,) bool: the bag's fold's skeletons are withheld from its list
    fp: np.ndarray         # (R, 32) uint64 packed Morgan bits of the batch's rows
    prior: np.ndarray      # (R, P) float16
    formula: np.ndarray    # (R, 16) int16
    row_mass: np.ndarray   # (R,) float64
    valid: np.ndarray      # (R,) bool: an identity's representative, readable
    hide: np.ndarray       # (R,) uint8 folds whose bags never see the row
    skel: np.ndarray       # (R,) uint8 folds whose withheld bags do not see the row
    rows: np.ndarray       # (R,) row ids: store rows, N + extension index, N + X + library index
    lo: np.ndarray         # (B, 3) start of the bag's store, extension and library slices, in batch rows
    hi: np.ndarray         # (B, 3)
    target: np.ndarray     # (B,) batch row of the truth, -1: not listed
    truth_fp: np.ndarray   # (B, 32) uint64 the truth's fingerprint (fit only: the auxiliary target)

    def seen(self) -> np.ndarray:
        """(B, R) bool: the rows of each bag's list."""
        at = np.arange(len(self.rows))
        inside = ((at >= self.lo[:, :, None]) & (at < self.hi[:, :, None])).any(axis=1)
        gone = (self.hide & self.bit[:, None]) | np.where(self.withheld[:, None], self.skel & self.bit[:, None], 0)
        return inside & self.valid & (gone == 0)


def _ranges(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.concatenate([np.arange(a, b) for a, b in zip(lo, hi, strict=True)]) if len(lo) else np.zeros(0, np.int64)


def _ext_skeletons(cat: catalogue.Catalogue) -> np.ndarray:
    path = catalogue.DIR / "ext_skel.npy"
    if not path.exists():
        from casmi.structure.digests import skeletons

        np.save(path, skeletons(cat.ext["smiles"].to_list(), 4, extend=False))
    return np.load(path)


def _merge(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merged intervals of [lo, hi) given in ascending lo."""
    if not len(lo):
        return lo[:0], hi[:0]
    reach = np.maximum.accumulate(hi)
    start = np.r_[True, lo[1:] > reach[:-1]]
    return lo[start], reach[np.r_[start[1:], True]]


def _locate(x: np.ndarray, m_lo: np.ndarray, m_hi: np.ndarray, base: int) -> np.ndarray:
    """Batch-row coordinate of catalogue positions `x` lying in the merged intervals (or at an interval's end)."""
    offset = base + np.r_[0, np.cumsum(m_hi - m_lo)[:-1]]
    i = np.clip(np.searchsorted(m_lo, x, "right") - 1, 0, max(len(m_lo) - 1, 0))
    return offset[i] + (x - m_lo[i]) if len(m_lo) else np.full(len(x), base)


class Lists:
    """Builds `Batch`es for bags of the roster. Fit mode samples scans and masses; judge mode reads the judged view.

    `library`: per molecule, whether its library row may be listed (a fit's `folds.fit_mask`; None: all, as served).
    """

    def __init__(self, table: pl.DataFrame | None = None, library: np.ndarray | None = None):
        from casmi.chem import formula_vector, parse_formula

        self.cat = c = catalogue.Catalogue()
        self.table = t = roster.load() if table is None else table
        p = pack.load()
        self.row_of, self.neutral = np.asarray(p["row_of"]), np.asarray(p["neutral"])
        assert t["bag"].to_numpy().tolist() == list(range(t.height)), "bag is the roster row"
        self.judged_scans = [self.row_of[np.asarray(s)] for s in t["scans"].to_list()]
        self.all_scans = [self.row_of[np.asarray(s)] for s in t["all_scans"].to_list()]
        self.query_mass = t["query_mass"].to_numpy()
        self.true_mass = t["mass"].to_numpy()
        self.truth_row = t["truth_row"].to_numpy().copy()
        self.domain = np.array([DOMAINS.index(d) for d in t["domain"].to_list()])
        self.fold = t["fold"].to_numpy().astype(np.int64)
        self.mol_id = t["mol_id"].to_numpy()
        self.take = np.repeat(list(roster.TEST_SPECTRA_COUNTS), list(roster.TEST_SPECTRA_COUNTS.values()))
        rel = folds.relations()
        self.mol_fp = rel["bits"]
        # skeleton -> the one fold that owns it
        f = folds.load().sort("mol_id")
        mol_fold, mol_buffer = f["fold"].to_numpy(), f["buffer"].to_numpy()
        has = rel["skeleton"] != 0
        self.skel_key, first = np.unique(rel["skeleton"][has], return_index=True)
        self.skel_fold = mol_fold[has][first].astype(np.int64)
        assert (self.skel_fold[np.searchsorted(self.skel_key, rel["skeleton"][has])] == mol_fold[has]).all(), "a skeleton crosses folds"
        self.store_skel = np.load(catalogue.STORE / "skel.npy", mmap_mode="r")
        self.ext_skel_bit = self._skel_bit(_ext_skeletons(c))
        # library rows: measured molecules in no catalogue, ascending mass
        mols = t.filter(pl.col("truth_row") < 0).unique("mol_id").sort("mass", "mol_id")
        ids = mols["mol_id"].to_numpy()
        formula = np.zeros((len(ids), 16), np.int16)
        ok = self.mol_fp[ids].any(axis=1) & (np.ones(len(ids), bool) if library is None else library[ids])
        for i, text in enumerate(mols["formula"].to_list()):
            try:
                formula[i] = formula_vector(parse_formula(text.split("+")[0].split("-")[0]))
            except Exception:  # noqa: BLE001  an element outside the store's 16
                ok[i] = False
        self.lib_mol, self.lib_mass, self.lib_formula, self.lib_ok = ids, mols["mass"].to_numpy(), formula, ok
        self.lib_hide = ((1 << mol_fold[ids]) | mol_buffer[ids]).astype(np.uint8)
        self.lib_prior = np.zeros((len(ids), c.prior.shape[1]), np.float16)
        self.lib_prior[:, c.manifest["prior"].index("atoms")] = mols["n_heavy"].to_numpy() / 32.0
        at = np.full(int(self.mol_id.max()) + 1, -1, np.int64)
        at[ids] = c.n + c.x + np.arange(len(ids))
        self.library_row = at[self.mol_id]  # per bag: its molecule's library row, -1 if catalogued

    def _skel_bit(self, skel: np.ndarray) -> np.ndarray:
        at = np.minimum(np.searchsorted(self.skel_key, skel), len(self.skel_key) - 1)
        return np.where(self.skel_key[at] == skel, 1 << self.skel_fold[at], 0).astype(np.uint8)

    def view(self, bags: np.ndarray, rng: np.random.Generator | None, withheld: np.ndarray | None = None,
             ppm_pool: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Per bag: pack rows of the scans read (padded) and the query mass. `rng` None: the judged view. Otherwise a
        fit view: a random scan subset of the test's size distribution (never a scan of the bag's judged view where
        `withheld`), and for instruments whose recorded precursors are theoretical a mass drawn around the truth with
        the test instrument's errors (`ppm_pool`)."""
        scans = np.full((len(bags), MAX_SCANS), -1, np.int32)
        mass = np.empty(len(bags))
        for i, b in enumerate(bags.tolist()):
            if rng is None:
                rows = self.judged_scans[b]
            else:
                rows = self.all_scans[b]
                if withheld is not None and withheld[i]:
                    rows = np.setdiff1d(rows, self.judged_scans[b])
                rows = rng.permutation(rows)[: self.take[rng.integers(len(self.take))]]
            scans[i, : len(rows)] = rows
            mass[i] = np.median(self.neutral[rows])
            if rng is not None and self.domain[b] != 0 and ppm_pool is not None:
                mass[i] = self.true_mass[b] * (1 + ppm_pool[rng.integers(len(ppm_pool))] * 1e-6)
        return scans, mass

    def batch(self, bags: np.ndarray, scans: np.ndarray, mass: np.ndarray, fit: bool, withheld: np.ndarray | None = None,
              served: bool = False) -> Batch:
        order = np.argsort(mass, kind="stable")
        bags, scans, mass = bags[order], scans[order], mass[order]
        withheld = np.zeros(len(bags), bool) if withheld is None else withheld[order]
        c = self.cat
        s_lo, s_hi, e_lo, e_hi = c.window(mass, WINDOW_PPM)
        l_lo = np.searchsorted(self.lib_mass, mass * (1 - WINDOW_PPM * 1e-6), "left")
        l_hi = np.searchsorted(self.lib_mass, mass * (1 + WINDOW_PPM * 1e-6), "right")
        merged = [_merge(s_lo, s_hi), _merge(e_lo, e_hi), _merge(l_lo, l_hi)]
        store, ext, lib = (_ranges(a, b) for a, b in merged)
        spans = list(zip(*merged[0], strict=True))
        group = np.searchsorted(c.group_off, store, "right") - 1
        fp = np.concatenate([*(np.asarray(c.fp[a:b]) for a, b in spans), c.ext_fp[ext], self.mol_fp[self.lib_mol[lib]]])
        prior = np.concatenate([*(np.asarray(c.prior[a:b]) for a, b in spans), np.asarray(c.prior[c.n + ext]), self.lib_prior[lib]])
        ident = np.concatenate([np.asarray(c.ident[a:b]) for a, b in spans]) if spans else np.zeros(0, np.uint32)
        store_skel = np.concatenate([np.asarray(self.store_skel[a:b]) for a, b in spans]) if spans else np.zeros(0, np.uint64)
        formula = np.concatenate([c.group_formula[group], c.ext_formula[ext], self.lib_formula[lib]])
        row_mass = np.concatenate([c.group_mass[group], c.ext_mass[ext], self.lib_mass[lib]])
        valid = np.concatenate([ident == store, c.ext_ok[ext], self.lib_ok[lib]])
        skel = np.concatenate([self._skel_bit(store_skel), self.ext_skel_bit[ext], np.zeros(len(lib), np.uint8)])
        hide = np.concatenate([np.zeros(len(store) + len(ext), np.uint8), self.lib_hide[lib]])
        rows = np.concatenate([store, c.n + ext, c.n + c.x + lib])
        base = np.cumsum([0, len(store), len(ext)])
        lo = np.stack([_locate(x, *m, int(o)) for x, m, o in zip((s_lo, e_lo, l_lo), merged, base, strict=True)], axis=1)
        hi = lo + np.stack([s_hi - s_lo, e_hi - e_lo, l_hi - l_lo], axis=1)
        bit = np.zeros(len(bags), np.uint8) if served else (1 << self.fold[bags]).astype(np.uint8)
        truth = np.where(self.truth_row[bags] >= 0, self.truth_row[bags], self.library_row[bags])
        start = np.stack([s_lo, c.n + e_lo, c.n + c.x + l_lo], axis=1)
        inside = (truth[:, None] >= start) & (truth[:, None] < start + (hi - lo))
        target = np.where(inside.any(axis=1), (lo + truth[:, None] - start)[np.arange(len(bags)), inside.argmax(axis=1)], -1)
        at = np.maximum(target, 0)
        gone = (hide[at] & bit) | np.where(withheld, skel[at] & bit, 0)
        target = np.where((target >= 0) & valid[at] & (gone == 0), target, -1)
        truth_fp = self.mol_fp[self.mol_id[bags]] if fit else np.zeros((len(bags), 32), np.uint64)
        return Batch(bags, scans, mass, self.domain[bags], bit, withheld, fp, prior, formula, row_mass, valid, hide, skel,
                     rows, lo, hi, target, truth_fp)

    def plan(self, bags: np.ndarray, mass: np.ndarray, max_bags: int, max_rows: int) -> list[np.ndarray]:
        """Split bags (positions into `bags`) into mass-contiguous batches of at most `max_bags` bags whose merged
        store range is at most about `max_rows` rows."""
        order = np.argsort(mass, kind="stable")
        s_lo, s_hi, _, _ = self.cat.window(mass[order], WINDOW_PPM)
        out, start = [], 0
        while start < len(order):
            stop = min(start + max_bags, len(order))
            reach = np.maximum.accumulate(s_hi[start:stop])
            gap = np.r_[0, np.maximum(s_lo[start + 1:stop] - reach[:-1], 0)]
            size = reach - s_lo[start] - np.cumsum(gap)
            stop = start + max(1, int(np.searchsorted(size, max_rows, "right")))
            out.append(order[start:stop])
            start = stop
        return out


def prefetch(make, items, workers: int = 3, depth: int = 6):
    """`make(item)` for each item, in order, computed ahead on threads (memmap reads release the GIL)."""
    slots: queue.Queue = queue.Queue(depth)

    def work(item, box):
        try:
            box.append(make(item))
        except BaseException as e:  # noqa: BLE001  surfaced to the consumer
            box.append(e)

    def feed():
        sem = threading.Semaphore(workers)
        for item in items:
            box: list = []
            sem.acquire()
            t = threading.Thread(target=lambda item=item, box=box: (work(item, box), sem.release()), daemon=True)
            t.start()
            slots.put((t, box))
        slots.put(None)

    threading.Thread(target=feed, daemon=True).start()
    while (got := slots.get()) is not None:
        t, box = got
        t.join()
        if isinstance(box[0], BaseException):
            raise box[0]
        yield box[0]
