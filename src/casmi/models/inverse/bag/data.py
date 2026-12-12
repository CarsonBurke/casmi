"""Training batches from fit bags only (`casmi.pipeline.crossfit.folds.fit_mask`), each a fit view of its bag (a scan
subset of the test's size distribution, and for instruments with theoretical precursors a mass drawn with the test
instrument's errors) and candidates of its own mass window:

  positive  the truth's catalogue row when the window lists it, else its corpus structure
  same      `same` catalogue rows of the truth's formula in the window, fresh each epoch
  other     `other` catalogue rows of other formulas in the window
  library   every library row the window lists for the bag (fit molecules in no catalogue, its own fold's hidden),
            in place of drawn rows of its stratum

Negatives carry log(stratum size / drawn), so a softmax over them estimates the one over the whole window. A
negative is never the truth's identity (`ident`); tautomer duplicates are never drawn.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass
from multiprocessing import shared_memory

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import folds, roster

from . import sparse
from .batch import Shape, fill_molecules, fill_pairs
from .molecules import Molecules
from .spectra import MAX_SCANS, Spectra, units

WINDOW_PPM = roster.WINDOW_PPM
TAKE = np.repeat(list(roster.TEST_SPECTRA_COUNTS), list(roster.TEST_SPECTRA_COUNTS.values()))


@dataclass
class Recipe:
    same: int = 15
    other: int = 16
    single_scan: bool = False
    multi: bool = True
    total_peaks: int = 384
    p_top: float = 0.5
    p_floor: float = 0.25
    cuts: int = 2
    cross: bool = True

    @property
    def cands(self) -> int:
        return 1 + self.same + self.other


class Fit:
    """The fit bags of a held-out fold and their sampling."""

    def __init__(self, held: int, table: pl.DataFrame | None = None):
        t = roster.load() if table is None else table
        f = folds.load().sort("mol_id")
        mask = folds.fit_mask(f["fold"].to_numpy(), f["buffer"].to_numpy(), (held,))
        t = t.filter(pl.col("mass_ok") & pl.Series(mask[t["mol_id"].to_numpy()]))
        assert not t["fold"].is_in([held]).any()
        self.table = t
        self.bag = t["bag"].to_numpy()
        self.mol_id = t["mol_id"].to_numpy()
        self.timstof = (t["domain"] == "timstof").to_numpy()
        self.true_mass = t["mass"].to_numpy()
        self.truth_row = t["truth_row"].to_numpy()
        self.all_scans = t["all_scans"].to_list()
        self.ppm_pool = t.filter(pl.col("domain") == "timstof")["ppm"].to_numpy()
        self.allowed = mask
        self.fold = t["fold"].to_numpy().astype(np.int64)
        lib = roster.load().filter(pl.col("truth_row") < 0).unique("mol_id").sort("mass", "mol_id")
        self.lib_mol, self.lib_mass = lib["mol_id"].to_numpy(), lib["mass"].to_numpy()
        self.lib_hide = ((1 << f["fold"].to_numpy()[self.lib_mol]) | f["buffer"].to_numpy()[self.lib_mol]).astype(np.int64)
        self.lib_ok = mask[self.lib_mol] & folds.relations()["bits"][self.lib_mol].any(axis=1)


class Sampler:
    def __init__(self, fit: Fit, recipe: Recipe, shape: Shape, seed: int):
        self.fit, self.recipe, self.shape = fit, recipe, shape
        self.spectra = Spectra()
        self.mols = Molecules()
        self.cat = self.mols.cat
        self.row_of = np.asarray(_pack_row_of())
        self.seed = seed
        assert np.array_equal(self.mols.lib_mol, fit.lib_mol), "library order differs from the molecule index"
        self.lib_ok = fit.lib_ok & self.mols.mol_formula[fit.lib_mol].any(axis=1)

    def view(self, i: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        f = self.fit
        rows = self.row_of[np.asarray(f.all_scans[i])]
        k = 1 if self.recipe.single_scan else int(TAKE[rng.integers(len(TAKE))])
        rows = rng.permutation(rows)[:k]
        out = np.full(MAX_SCANS, -1, np.int32)
        out[: len(rows)] = rows
        if f.timstof[i]:
            mass = float(np.median(self.spectra.neutral[rows]))
        else:
            mass = float(f.true_mass[i] * (1 + f.ppm_pool[rng.integers(len(f.ppm_pool))] * 1e-6))
        return out, mass

    def candidates(self, i: int, mass: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """(ids, log weights) of the unit's positive then negatives (-1 padded to `cands`)."""
        r, c, m = self.recipe, self.cat, self.mols
        C = r.cands
        ids = np.full(C, -1, np.int64)
        logw = np.zeros(C, np.float32)
        s_lo, s_hi, e_lo, e_hi = (int(a[0]) for a in c.window(np.array([mass]), WINDOW_PPM))
        truth = int(self.fit.truth_row[i])
        rows = np.r_[np.arange(s_lo, s_hi), c.n + np.arange(e_lo, e_hi)]
        valid = np.r_[np.asarray(c.ident[s_lo:s_hi]) == np.arange(s_lo, s_hi), c.ext_ok[e_lo:e_hi]]
        if 0 <= truth < c.n:
            valid &= (rows != truth) & (rows != int(c.ident[truth]))
        elif truth >= c.n:
            valid &= rows != truth
        listed = truth >= 0 and (s_lo <= truth < s_hi or c.n + e_lo <= truth < c.n + e_hi)
        ids[0] = truth if listed else m.mol0 + self.fit.mol_id[i]
        formula = m.formula(np.array([ids[0]]))[0]
        rf = m.formula(rows)
        same = valid & (rf == formula).all(1)
        other = valid & ~same
        lib = np.arange(np.searchsorted(self.fit.lib_mass, mass * (1 - WINDOW_PPM * 1e-6), "left"),
                        np.searchsorted(self.fit.lib_mass, mass * (1 + WINDOW_PPM * 1e-6), "right"))
        lib = lib[self.lib_ok[lib] & ((self.fit.lib_hide[lib] >> self.fit.fold[i]) & 1 == 0)]
        lib_same = (m.formula(c.n + c.x + lib) == formula).all(1)
        lib = np.r_[lib[lib_same][: r.same], lib[~lib_same][: r.other]]
        n_same = min(r.same, int(lib_same.sum()))
        at = 1
        ids[at:at + len(lib)] = c.n + c.x + lib
        at += len(lib)
        for pool, k in ((np.flatnonzero(same), r.same - n_same), (np.flatnonzero(other), r.other - (len(lib) - n_same))):
            if k == 0 or len(pool) == 0:
                continue
            pick = pool if len(pool) <= k else rng.choice(pool, k, replace=False)
            ids[at:at + len(pick)] = rows[pick]
            logw[at:at + len(pick)] = np.log(len(pool) / len(pick))
            at += len(pick)
        return ids, logw

    def batch(self, items: np.ndarray, step: int, out: np.ndarray) -> dict:
        rng = np.random.default_rng((self.seed, step))
        r, sh = self.recipe, self.shape
        out[:] = 0
        v = sh.views(out)
        U, C = sh.units.units, r.cands
        scans = np.full((len(items), MAX_SCANS), -1, np.int32)
        mass = np.zeros(len(items))
        ids = np.full((len(items), C), -1, np.int64)
        logw = np.zeros((len(items), C), np.float32)
        for j, i in enumerate(items.tolist()):
            scans[j], mass[j] = self.view(i, rng)
            ids[j], logw[j] = self.candidates(i, mass[j], rng)
        self.mols.prefetch(ids[ids >= 0], sh.graph_rows > 0)
        if sh.sparse:
            cross = sparse.fill(self.spectra, v, scans)
        else:
            cross = units(self.spectra, sh.units, v, scans, mass, r.multi, r.total_peaks, rng, r.p_top, r.p_floor)
        present = ids >= 0
        present[~cross["fit"]] = False
        slot_u, slot_c = np.nonzero(present)
        slots = slot_u * C + slot_c
        flat = ids[slot_u, slot_c]
        ok, graphs = fill_molecules(v, self.mols, flat, slots)
        valid = np.zeros((U, C), bool)
        valid[slot_u[ok], slot_c[ok]] = True
        valid[~valid[:, 0]] = False
        v["u_valid"][:] &= valid[:, 0]
        v["cand_valid"][:] = valid
        v["cand_logw"][: len(items)] = logw
        formula = self.mols.formula(flat)
        v["cand_formula"][slot_u, slot_c] = formula
        v["cand_ppm"][slot_u, slot_c] = (mass[slot_u] - self.mols.mass(flat)) / self.mols.mass(flat).clip(1) * 1e6
        if r.cross:
            pick = np.flatnonzero(valid[slot_u, slot_c])
            fill_pairs(v, self.mols, graphs, pick, slot_u[pick], slots[pick], formula[pick], cross, r.cuts)
            assert len(pick) <= sh.pairs
        return {"units": int(valid[:, 0].sum()), "cands": int(valid.sum())}


def _pack_row_of():
    from casmi.pipeline.crossfit import pack

    return pack.load()["row_of"]


_WORKER: dict = {}


def _init(held: int, recipe: Recipe, shape: Shape, seed: int, names: list[str]) -> None:
    _WORKER["sampler"] = Sampler(Fit(held), recipe, shape, seed)
    _WORKER["slots"] = [shared_memory.SharedMemory(name=n) for n in names]


def _work(task):
    step, slot, items = task
    buf = np.ndarray(_WORKER["slots"][slot].size, np.uint8, _WORKER["slots"][slot].buf)
    stats = _WORKER["sampler"].batch(items, step, buf[: _WORKER["sampler"].shape.layout()[1]])
    return step, slot, stats


class Loader:
    """Training batches built by worker processes into shared-memory slots, yielded in step order."""

    def __init__(self, held: int, recipe: Recipe, shape: Shape, seed: int, workers: int, depth: int | None = None):
        self.shape = shape
        nbytes = shape.layout()[1]
        self.depth = depth or 2 * workers
        self.shm = [shared_memory.SharedMemory(create=True, size=nbytes) for _ in range(self.depth)]
        os.environ["NUMBA_NUM_THREADS"] = "2"
        ctx = mp.get_context("forkserver")
        self.pool = ctx.Pool(workers, _init, (held, recipe, shape, seed, [s.name for s in self.shm]))

    def __call__(self, plan: list[np.ndarray], start: int = 0):
        free = list(range(self.depth))
        pending = {}
        tasks = iter(enumerate(plan[start:], start))
        results = {}
        nxt = start

        def submit():
            try:
                step, items = next(tasks)
            except StopIteration:
                return False
            slot = free.pop()
            pending[step] = self.pool.apply_async(_work, ((step, slot, items),))
            return True

        while free and submit():
            pass
        while pending:
            step, slot, stats = pending.pop(nxt).get()
            results[step] = stats
            yield step, np.ndarray(self.shm[slot].size, np.uint8, self.shm[slot].buf)[: self.shape.layout()[1]], stats
            free.append(slot)
            submit()
            nxt += 1

    def close(self) -> None:
        self.pool.terminate()
        for s in self.shm:
            s.close()
            s.unlink()
