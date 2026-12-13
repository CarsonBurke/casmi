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

from . import hard, sparse
from .batch import Shape, fill_molecules, fill_pairs, fill_words
from .molecules import Molecules
from .spectra import MAX_SCANS, Spectra, units

WINDOW_PPM = roster.WINDOW_PPM
TAKE = np.repeat(list(roster.TEST_SPECTRA_COUNTS), list(roster.TEST_SPECTRA_COUNTS.values()))


@dataclass
class Recipe:
    same: int = 15
    other: int = 16
    hard: int = 0
    single_scan: bool = False
    multi: bool = True
    total_peaks: int = 384
    p_top: float = 0.5
    p_floor: float = 0.5
    p_ce_drop: float = 0.25
    ce_jitter: float = 2.0
    p_peak_drop: float = 0.0
    inten_jitter: float = 0.0
    p_single_scan: float = 0.25
    cuts: int = 2
    cross: bool = True
    cross_cands: int = 0

    @property
    def cands(self) -> int:
        return 1 + self.hard + self.same + self.other


class Fit:
    """The fit bags of a held-out fold and their sampling."""

    def __init__(self, held: int, table: pl.DataFrame | None = None):
        from casmi.pipeline.crossfit import pack

        t = roster.load() if table is None else table
        f = folds.load().sort("mol_id")
        mask = folds.fit_mask(f["fold"].to_numpy(), f["buffer"].to_numpy(), (held,))
        t = t.filter(pl.col("mass_ok") & pl.Series(mask[t["mol_id"].to_numpy()]))
        assert not t["fold"].is_in([held]).any()
        p = pack.load()
        row_of = np.asarray(p["row_of"])
        clean = ~np.asarray(p["shared"]) if "shared" in p else np.ones(len(p["count"]), bool)
        raw_scans = [row_of[np.asarray(s)] for s in t["all_scans"].to_list()]
        clean_rows = [r[clean[r]] for r in raw_scans]
        keep = np.array([len(r) > 0 for r in clean_rows], bool)
        t = t.filter(pl.Series(keep))
        self.table = t
        self.held = held
        self.bag = t["bag"].to_numpy()
        self.mol_id = t["mol_id"].to_numpy()
        self.timstof = (t["domain"] == "timstof").to_numpy()
        self.natural = roster.natural(t).to_numpy()
        self.synth = t["synth"].to_numpy()
        self.true_mass = t["mass"].to_numpy()
        self.truth_row = t["truth_row"].to_numpy()
        self.all_rows = [r for r, k in zip(clean_rows, keep.tolist(), strict=True) if k]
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
        self.seed = seed
        self.hard_bank = hard.HardBank(fit.held, min_k=recipe.hard) if recipe.hard > 0 else None
        assert np.array_equal(self.mols.lib_mol, fit.lib_mol), "library order differs from the molecule index"
        self.lib_ok = fit.lib_ok & self.mols.mol_formula[fit.lib_mol].any(axis=1)

    def view(self, i: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        f = self.fit
        all_r = f.all_rows[i]
        if self.recipe.single_scan or len(all_r) == 1:
            rows = all_r[rng.integers(len(all_r)) :][:1]
        else:
            k = int(TAKE[rng.integers(len(TAKE))])
            draw = rng.random()
            if draw < self.recipe.p_single_scan:
                rows = all_r[rng.integers(len(all_r)) :][:1]
            elif draw < 0.75:
                adds = self.spectra.adduct[all_r]
                chosen = adds[rng.integers(len(adds))]
                pool = all_r[adds == chosen]
                rows = rng.permutation(pool)[: min(k, MAX_SCANS)]
            else:
                rows = rng.permutation(all_r)[: min(k, MAX_SCANS)]
        out = np.full(MAX_SCANS, -1, np.int32)
        out[: len(rows)] = rows
        if f.timstof[i]:
            mass = float(np.median(self.spectra.neutral[rows]))
        else:
            mass = float(f.true_mass[i] * (1 + f.ppm_pool[rng.integers(len(f.ppm_pool))] * 1e-6))
        return out, mass

    def candidates(self, i: int, mass: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        r, c, m = self.recipe, self.cat, self.mols
        C = r.cands
        ids = np.full(C, -1, np.int64)
        logw = np.zeros(C, np.float32)
        lo_m, hi_m = mass * (1 - WINDOW_PPM * 1e-6), mass * (1 + WINDOW_PPM * 1e-6)
        g_lo = int(np.searchsorted(c.group_mass, lo_m, "left"))
        g_hi = int(np.searchsorted(c.group_mass, hi_m, "right"))
        s_lo, s_hi = int(c.group_off[g_lo]), int(c.group_off[g_hi])
        e_lo = int(np.searchsorted(c.ext_mass, lo_m, "left"))
        e_hi = int(np.searchsorted(c.ext_mass, hi_m, "right"))
        ns = s_hi - s_lo
        ne = e_hi - e_lo
        truth = int(self.fit.truth_row[i])
        listed = truth >= 0 and (s_lo <= truth < s_hi or c.n + e_lo <= truth < c.n + e_hi)
        ids[0] = truth if listed else m.mol0 + self.fit.mol_id[i]
        formula = m.formula(np.array([ids[0]]))[0]
        rows = np.empty(ns + ne, np.int64)
        valid = np.empty(ns + ne, np.bool_)
        same = np.zeros(ns + ne, np.bool_)
        if ns:
            s_rows = np.arange(s_lo, s_hi, dtype=np.int64)
            rows[:ns] = s_rows
            valid[:ns] = np.asarray(c.ident[s_lo:s_hi]) == s_rows
            if g_lo < g_hi:
                match = np.flatnonzero((c.group_formula[g_lo:g_hi] == formula).all(1))
                for k_g in match.tolist():
                    g = g_lo + k_g
                    a = int(c.group_off[g]) - s_lo
                    b = int(c.group_off[g + 1]) - s_lo
                    same[a:b] = True
        if ne:
            rows[ns:] = c.n + np.arange(e_lo, e_hi, dtype=np.int64)
            valid[ns:] = c.ext_ok[e_lo:e_hi]
            same[ns:] = (c.ext_formula[e_lo:e_hi] == formula).all(1)
        if 0 <= truth < c.n:
            if s_lo <= truth < s_hi:
                valid[truth - s_lo] = False
            ti = int(c.ident[truth])
            if s_lo <= ti < s_hi:
                valid[ti - s_lo] = False
        elif truth >= c.n:
            if c.n + e_lo <= truth < c.n + e_hi:
                valid[ns + truth - c.n - e_lo] = False
        same_mask = valid & same
        other_mask = valid & ~same
        h_pos = np.zeros(0, np.int64)
        if r.hard > 0 and self.hard_bank is not None and 0 <= truth < c.n and ns:
            h_rows = self.hard_bank.get(truth)
            if len(h_rows):
                h_in = h_rows[(h_rows >= s_lo) & (h_rows < s_hi)]
                cand_h = h_in - s_lo
                h_pos = cand_h[same_mask[cand_h]]
                if len(h_pos):
                    same_mask[h_pos] = False
        lib = np.arange(np.searchsorted(self.fit.lib_mass, lo_m, "left"),
                        np.searchsorted(self.fit.lib_mass, hi_m, "right"))
        lib = lib[self.lib_ok[lib] & ((self.fit.lib_hide[lib] >> self.fit.fold[i]) & 1 == 0)]
        lib_same = (self.mols.mol_formula[self.fit.lib_mol[lib]] == formula).all(1) if len(lib) else np.zeros(0, bool)
        lib_s_pool = lib[lib_same]
        lib_o_pool = lib[~lib_same]
        cap_ls = max(0, r.same - (1 if same_mask.any() else 0)) if r.hard > 0 else r.same
        cap_lo = max(0, r.other - (1 if other_mask.any() else 0)) if r.hard > 0 else r.other
        at = 1
        n_ls = 0
        if len(lib_s_pool) and cap_ls:
            pick_ls = lib_s_pool if len(lib_s_pool) <= cap_ls else rng.choice(lib_s_pool, cap_ls, replace=False)
            n_ls = len(pick_ls)
            ids[at:at + n_ls] = c.n + c.x + pick_ls
            if len(lib_s_pool) > n_ls:
                logw[at:at + n_ls] = np.log(len(lib_s_pool) / n_ls)
            at += n_ls
        n_lo = 0
        if len(lib_o_pool) and cap_lo:
            pick_lo = lib_o_pool if len(lib_o_pool) <= cap_lo else rng.choice(lib_o_pool, cap_lo, replace=False)
            n_lo = len(pick_lo)
            ids[at:at + n_lo] = c.n + c.x + pick_lo
            if len(lib_o_pool) > n_lo:
                logw[at:at + n_lo] = np.log(len(lib_o_pool) / n_lo)
            at += n_lo
        rem_same = r.same - n_ls + r.hard
        if len(h_pos):
            k_h = min(r.hard, len(h_pos))
            pick_h = h_pos if len(h_pos) <= k_h else rng.choice(h_pos, k_h, replace=False)
            ids[at:at + len(pick_h)] = rows[pick_h]
            logw[at:at + len(pick_h)] = np.log(len(h_pos) / len(pick_h))
            at += len(pick_h)
            rem_same -= len(pick_h)
        for pool, k in ((np.flatnonzero(same_mask), rem_same), (np.flatnonzero(other_mask), r.other - n_lo)):
            if k == 0 or len(pool) == 0:
                continue
            pick = pool if len(pool) <= k else rng.choice(pool, k, replace=False)
            ids[at:at + len(pick)] = rows[pick]
            logw[at:at + len(pick)] = np.log(len(pool) / len(pick))
            at += len(pick)
        return ids, logw

    def candidates_with_cross(self, i: int, mass: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r, c, m = self.recipe, self.cat, self.mols
        C, K = r.cands, r.cross_cands
        assert 6 <= K <= C
        ids = np.full(C, -1, np.int64)
        logw = np.zeros(C, np.float32)
        xlogw = np.zeros(K, np.float32)
        lo_m, hi_m = mass * (1 - WINDOW_PPM * 1e-6), mass * (1 + WINDOW_PPM * 1e-6)
        g_lo = int(np.searchsorted(c.group_mass, lo_m, "left"))
        g_hi = int(np.searchsorted(c.group_mass, hi_m, "right"))
        s_lo, s_hi = int(c.group_off[g_lo]), int(c.group_off[g_hi])
        e_lo = int(np.searchsorted(c.ext_mass, lo_m, "left"))
        e_hi = int(np.searchsorted(c.ext_mass, hi_m, "right"))
        ns = s_hi - s_lo
        ne = e_hi - e_lo
        truth = int(self.fit.truth_row[i])
        listed = truth >= 0 and (s_lo <= truth < s_hi or c.n + e_lo <= truth < c.n + e_hi)
        ids[0] = truth if listed else m.mol0 + self.fit.mol_id[i]
        formula = m.formula(np.array([ids[0]]))[0]
        rows = np.empty(ns + ne, np.int64)
        valid = np.empty(ns + ne, np.bool_)
        same = np.zeros(ns + ne, np.bool_)
        if ns:
            s_rows = np.arange(s_lo, s_hi, dtype=np.int64)
            rows[:ns] = s_rows
            valid[:ns] = np.asarray(c.ident[s_lo:s_hi]) == s_rows
            if g_lo < g_hi:
                match = np.flatnonzero((c.group_formula[g_lo:g_hi] == formula).all(1))
                for k_g in match.tolist():
                    g = g_lo + k_g
                    a = int(c.group_off[g]) - s_lo
                    b = int(c.group_off[g + 1]) - s_lo
                    same[a:b] = True
        if ne:
            rows[ns:] = c.n + np.arange(e_lo, e_hi, dtype=np.int64)
            valid[ns:] = c.ext_ok[e_lo:e_hi]
            same[ns:] = (c.ext_formula[e_lo:e_hi] == formula).all(1)
        if 0 <= truth < c.n:
            if s_lo <= truth < s_hi:
                valid[truth - s_lo] = False
            ti = int(c.ident[truth])
            if s_lo <= ti < s_hi:
                valid[ti - s_lo] = False
        elif truth >= c.n:
            if c.n + e_lo <= truth < c.n + e_hi:
                valid[ns + truth - c.n - e_lo] = False
        same_mask = valid & same
        other_mask = valid & ~same
        h_pos = np.zeros(0, np.int64)
        if r.hard > 0 and self.hard_bank is not None and 0 <= truth < c.n and ns:
            h_rows = self.hard_bank.get(truth)
            if len(h_rows):
                h_in = h_rows[(h_rows >= s_lo) & (h_rows < s_hi)]
                cand_h = h_in - s_lo
                h_pos = cand_h[same_mask[cand_h]]
                if len(h_pos):
                    same_mask[h_pos] = False
        lib = np.arange(np.searchsorted(self.fit.lib_mass, lo_m, "left"),
                        np.searchsorted(self.fit.lib_mass, hi_m, "right"))
        lib = lib[self.lib_ok[lib] & ((self.fit.lib_hide[lib] >> self.fit.fold[i]) & 1 == 0)]
        lib_same = (self.mols.mol_formula[self.fit.lib_mol[lib]] == formula).all(1) if len(lib) else np.zeros(0, bool)
        lib_s_pool = lib[lib_same]
        lib_o_pool = lib[~lib_same]
        cap_ls = max(0, r.same - (1 if same_mask.any() else 0)) if r.hard > 0 else r.same
        cap_lo = max(0, r.other - (1 if other_mask.any() else 0)) if r.hard > 0 else r.other
        n_ls = min(len(lib_s_pool), cap_ls)
        n_lo = min(len(lib_o_pool), cap_lo)
        k_h = min(len(h_pos), r.hard)
        rem_same = r.same - n_ls + r.hard - k_h
        same_idx = np.flatnonzero(same_mask)
        other_idx = np.flatnonzero(other_mask)

        def _draw(pool_ids: np.ndarray, k: int) -> np.ndarray:
            if k <= 0 or len(pool_ids) == 0:
                return np.zeros(0, np.int64)
            if len(pool_ids) <= k:
                return rng.permutation(pool_ids)
            return rng.choice(pool_ids, k, replace=False)

        strata = [
            ("hard", len(h_pos), _draw(rows[h_pos], k_h)),
            ("same", len(same_idx), _draw(rows[same_idx], rem_same)),
            ("lib_s", len(lib_s_pool), _draw(c.n + c.x + lib_s_pool, n_ls)),
            ("other", len(other_idx), _draw(rows[other_idx], r.other - n_lo)),
            ("lib_o", len(lib_o_pool), _draw(c.n + c.x + lib_o_pool, n_lo)),
        ]
        alloc = [1 if len(pick) > 0 else 0 for _, _, pick in strata]
        rem_x = (K - 1) - sum(alloc)
        for s_idx, (_, _, pick) in enumerate(strata):
            if rem_x <= 0:
                break
            add = min(rem_x, len(pick) - alloc[s_idx])
            if add > 0:
                alloc[s_idx] += add
                rem_x -= add
        ax = 1
        as1 = K
        for s_idx, (_, total_n, pick) in enumerate(strata):
            ns_d = len(pick)
            if ns_d == 0:
                continue
            nx = alloc[s_idx]
            lw_s1 = float(np.log(total_n / ns_d))
            lw_x = float(np.log(total_n / nx))
            ids[ax : ax + nx] = pick[:nx]
            logw[ax : ax + nx] = lw_s1
            xlogw[ax : ax + nx] = lw_x
            ax += nx
            tail = ns_d - nx
            if tail > 0:
                ids[as1 : as1 + tail] = pick[nx:]
                logw[as1 : as1 + tail] = lw_s1
                as1 += tail
        return ids, logw, xlogw

    def batch(self, items: np.ndarray, step: int, out: np.ndarray) -> dict:
        rng = np.random.default_rng((self.seed, step))
        r, sh = self.recipe, self.shape
        out[:] = 0
        v = sh.views(out)
        U, C = sh.units.units, r.cands
        K = r.cross_cands
        scans = np.full((len(items), MAX_SCANS), -1, np.int32)
        mass = np.zeros(len(items))
        ids = np.full((len(items), C), -1, np.int64)
        logw = np.zeros((len(items), C), np.float32)
        xlogw = np.zeros((len(items), K), np.float32) if K else None
        for j, i in enumerate(items.tolist()):
            scans[j], mass[j] = self.view(i, rng)
            if K:
                ids[j], logw[j], xlogw[j] = self.candidates_with_cross(i, mass[j], rng)
            else:
                ids[j], logw[j] = self.candidates(i, mass[j], rng)
        if K:
            x_ids = ids[:, :K]
            s_ids = ids[:, K:]
            self.mols.prefetch(x_ids[x_ids >= 0], sh.graph_rows > 0)
            self.mols.prefetch(s_ids[s_ids >= 0], False)
        else:
            self.mols.prefetch(ids[ids >= 0], sh.graph_rows > 0)
        if sh.sparse:
            cross = sparse.fill(self.spectra, v, scans)
        else:
            cross = units(self.spectra, sh.units, v, scans, mass, r.multi, r.total_peaks, rng,
                          r.p_top, r.p_floor, r.p_ce_drop, r.ce_jitter, r.p_peak_drop, r.inten_jitter)
        present = ids >= 0
        present[~cross["fit"]] = False
        slot_u, slot_c = np.nonzero(present)
        flat = ids[slot_u, slot_c]
        if K:
            off_all, idx_all, val_all = fill_words(v, self.mols, flat, slot_u * C + slot_c)
            is_x = slot_c < K
            xu, xc = slot_u[is_x], slot_c[is_x]
            x_flat = flat[is_x]
            x_slots = xu * K + xc
            lens_all = np.diff(off_all)
            keep_e = np.repeat(is_x, lens_all)
            x_fp = (np.r_[0, np.cumsum(lens_all[is_x])].astype(np.int64), idx_all[keep_e], val_all[keep_e])
            ok_x, graphs = fill_molecules(v, self.mols, x_flat, x_slots, fp_in=x_fp, write_words=False)
            valid = np.zeros((U, C), bool)
            valid[slot_u, slot_c] = True
            valid[xu[~ok_x], xc[~ok_x]] = False
            valid[~valid[:, 0]] = False
            v["u_valid"][:] &= valid[:, 0]
            v["cand_valid"][:] = valid
            v["cand_logw"][: len(items)] = logw
            v["cand_cross_logw"][: len(items)] = xlogw
            formula = self.mols.formula(flat)
            v["cand_formula"][slot_u, slot_c] = formula
            v["cand_ppm"][slot_u, slot_c] = (mass[slot_u] - self.mols.mass(flat)) / self.mols.mass(flat).clip(1) * 1e6
            if r.cross:
                x_formula = formula[is_x]
                pick = np.flatnonzero(valid[xu, xc])
                fill_pairs(v, self.mols, graphs, pick, xu[pick], x_slots[pick], x_formula[pick], cross, r.cuts)
                assert len(pick) <= sh.pairs
            return {"units": int(valid[:, 0].sum()), "cands": int(valid.sum())}
        slots = slot_u * C + slot_c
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
        os.environ["NUMBA_NUM_THREADS"] = "1"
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
