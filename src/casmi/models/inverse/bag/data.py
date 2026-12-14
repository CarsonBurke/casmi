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

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import polars as pl
from numba import njit

from casmi.pipeline.crossfit import folds, roster

from . import hard, mine_s1_hard, sparse
from .batch import FragmentCache, Shape, fill_molecules, fill_pairs, fill_words
from .molecules import Molecules
from .spectra import MAX_SCANS, Spectra, units

WINDOW_PPM = roster.WINDOW_PPM
TAKE = np.repeat(list(roster.TEST_SPECTRA_COUNTS), list(roster.TEST_SPECTRA_COUNTS.values()))


@njit(cache=True, nogil=True)
def _rng_next(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    x = state
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    return x, x * np.uint64(2685821657736338717)


@njit(cache=True, nogil=True)
def _rng_int(state: np.uint64, bound: np.int64) -> tuple[np.uint64, np.int64]:
    state, r = _rng_next(state)
    return state, np.int64(((r >> np.uint64(32)) * np.uint64(bound)) >> np.uint64(32))


@njit(cache=True, nogil=True)
def _shuffle_small(arr: np.ndarray, n: np.int64, state: np.uint64) -> np.uint64:
    for i in range(n - 1, 0, -1):
        state, j = _rng_int(state, i + 1)
        tmp = arr[i]
        arr[i] = arr[j]
        arr[j] = tmp
    return state


@njit(cache=True, nogil=True)
def _formula_eq(a: np.ndarray, b: np.ndarray) -> bool:
    eq = True
    for k in range(16):
        if a[k] != b[k]:
            eq = False
            break
    return eq


@njit(cache=True, nogil=True)
def _in_small(val: np.int64, arr: np.ndarray, n: np.int64) -> bool:
    found = False
    for i in range(n):
        if arr[i] == val:
            found = True
            break
    return found


@njit(cache=True, nogil=True)
def _sample_window_cands(
    s_lo: np.int64,
    s_hi: np.int64,
    g_lo: np.int64,
    g_hi: np.int64,
    e_lo: np.int64,
    e_hi: np.int64,
    cat_n: np.int64,
    cat_x: np.int64,
    truth: np.int64,
    truth_ident: np.int64,
    formula: np.ndarray,
    group_off: np.ndarray,
    group_formula: np.ndarray,
    ident: np.ndarray,
    ext_ok: np.ndarray,
    ext_formula: np.ndarray,
    s1_rows: np.ndarray,
    h_rows: np.ndarray,
    lib_lo: np.int64,
    lib_hi: np.int64,
    lib_ok: np.ndarray,
    lib_hide: np.ndarray,
    lib_mol: np.ndarray,
    mol_formula: np.ndarray,
    bag_fold: np.int64,
    r_s1_hard: np.int64,
    r_hard: np.int64,
    r_same: np.int64,
    r_other: np.int64,
    K: np.int64,
    id0: np.int64,
    seed: np.uint64,
    ids_out: np.ndarray,
    logw_out: np.ndarray,
    xlogw_out: np.ndarray,
) -> np.uint64:
    state = seed if seed != np.uint64(0) else np.uint64(0x9E3779B97F4A7C15)
    C = len(ids_out)
    for j in range(C):
        ids_out[j] = -1
        logw_out[j] = 0.0
    for j in range(len(xlogw_out)):
        xlogw_out[j] = 0.0
    ids_out[0] = id0

    n_g = g_hi - g_lo
    g_same = np.zeros(n_g, np.bool_)
    for gi in range(n_g):
        if _formula_eq(group_formula[g_lo + gi], formula):
            g_same[gi] = True

    n_s1_valid = np.int64(0)
    s1_valid = np.empty(len(s1_rows), np.int64)
    if r_s1_hard > 0 and len(s1_rows) > 0 and 0 <= truth < cat_n and s_hi > s_lo:
        for i in range(len(s1_rows)):
            sr = s1_rows[i]
            if sr < s_lo or sr >= s_hi or sr in (truth, truth_ident):
                continue
            if np.int64(ident[sr]) != sr:
                continue
            lo_g = np.int64(0)
            hi_g = n_g
            while lo_g + 1 < hi_g:
                mid = (lo_g + hi_g) >> 1
                if np.int64(group_off[g_lo + mid]) <= sr:
                    lo_g = mid
                else:
                    hi_g = mid
            if g_same[lo_g] and not _in_small(sr, s1_valid, n_s1_valid):
                s1_valid[n_s1_valid] = sr
                n_s1_valid += 1

    n_h_valid = np.int64(0)
    h_valid = np.empty(len(h_rows), np.int64)
    if r_hard > 0 and len(h_rows) > 0 and 0 <= truth < cat_n and s_hi > s_lo:
        for i in range(len(h_rows)):
            hr = h_rows[i]
            if hr < s_lo or hr >= s_hi or hr in (truth, truth_ident):
                continue
            if np.int64(ident[hr]) != hr:
                continue
            if n_s1_valid > 0 and _in_small(hr, s1_valid, n_s1_valid):
                continue
            lo_g = np.int64(0)
            hi_g = n_g
            while lo_g + 1 < hi_g:
                mid = (lo_g + hi_g) >> 1
                if np.int64(group_off[g_lo + mid]) <= hr:
                    lo_g = mid
                else:
                    hi_g = mid
            if g_same[lo_g] and not _in_small(hr, h_valid, n_h_valid):
                h_valid[n_h_valid] = hr
                n_h_valid += 1

    n_lib_s = np.int64(0)
    n_lib_o = np.int64(0)
    lib_s_cap = max(r_same, np.int64(1))
    lib_o_cap = max(r_other, np.int64(1))
    lib_s_res = np.empty(lib_s_cap, np.int64)
    lib_o_res = np.empty(lib_o_cap, np.int64)
    for l_idx in range(lib_lo, lib_hi):
        if not lib_ok[l_idx]:
            continue
        if ((lib_hide[l_idx] >> bag_fold) & np.int64(1)) != 0:
            continue
        row_id = cat_n + cat_x + l_idx
        if _formula_eq(mol_formula[lib_mol[l_idx]], formula):
            if n_lib_s < lib_s_cap:
                lib_s_res[n_lib_s] = row_id
            else:
                state, pos = _rng_int(state, n_lib_s + 1)
                if pos < lib_s_cap:
                    lib_s_res[pos] = row_id
            n_lib_s += 1
        else:
            if n_lib_o < lib_o_cap:
                lib_o_res[n_lib_o] = row_id
            else:
                state, pos = _rng_int(state, n_lib_o + 1)
                if pos < lib_o_cap:
                    lib_o_res[pos] = row_id
            n_lib_o += 1

    k_s1 = n_s1_valid if n_s1_valid < r_s1_hard else r_s1_hard
    s1_pick = np.empty(max(k_s1, np.int64(1)), np.int64)
    if k_s1 > 0:
        if n_s1_valid <= k_s1:
            for i in range(k_s1):
                s1_pick[i] = s1_valid[i]
        else:
            for i in range(n_s1_valid):
                if i < k_s1:
                    s1_pick[i] = s1_valid[i]
                else:
                    state, pos = _rng_int(state, i + 1)
                    if pos < k_s1:
                        s1_pick[pos] = s1_valid[i]
        state = _shuffle_small(s1_pick, k_s1, state)

    h_quota = r_hard + (r_s1_hard - k_s1) if r_hard > 0 else np.int64(0)
    k_h = n_h_valid if n_h_valid < h_quota else h_quota
    h_pick = np.empty(max(k_h, np.int64(1)), np.int64)
    if k_h > 0:
        if n_h_valid <= k_h:
            for i in range(k_h):
                h_pick[i] = h_valid[i]
        else:
            for i in range(n_h_valid):
                if i < k_h:
                    h_pick[i] = h_valid[i]
                else:
                    state, pos = _rng_int(state, i + 1)
                    if pos < k_h:
                        h_pick[pos] = h_valid[i]
        state = _shuffle_small(h_pick, k_h, state)

    max_same_draw = r_same + r_s1_hard + r_hard - k_s1 - k_h
    max_other_draw = r_other
    same_res = np.empty(max(max_same_draw, np.int64(1)), np.int64)
    other_res = np.empty(max(max_other_draw, np.int64(1)), np.int64)
    n_same = np.int64(0)
    n_other = np.int64(0)

    for gi in range(n_g):
        a = np.int64(group_off[g_lo + gi])
        b = np.int64(group_off[g_lo + gi + 1])
        if g_same[gi]:
            for r in range(a, b):
                if r in (truth, truth_ident) or np.int64(ident[r]) != r:
                    continue
                if n_s1_valid > 0 and _in_small(r, s1_valid, n_s1_valid):
                    continue
                if n_h_valid > 0 and _in_small(r, h_valid, n_h_valid):
                    continue
                if max_same_draw > 0:
                    if n_same < max_same_draw:
                        same_res[n_same] = r
                    else:
                        state, pos = _rng_int(state, n_same + 1)
                        if pos < max_same_draw:
                            same_res[pos] = r
                n_same += 1
        else:
            for r in range(a, b):
                if r in (truth, truth_ident) or np.int64(ident[r]) != r:
                    continue
                if max_other_draw > 0:
                    if n_other < max_other_draw:
                        other_res[n_other] = r
                    else:
                        state, pos = _rng_int(state, n_other + 1)
                        if pos < max_other_draw:
                            other_res[pos] = r
                n_other += 1

    for e in range(e_lo, e_hi):
        if not ext_ok[e]:
            continue
        row_id = cat_n + e
        if row_id == truth:
            continue
        if _formula_eq(ext_formula[e], formula):
            if max_same_draw > 0:
                if n_same < max_same_draw:
                    same_res[n_same] = row_id
                else:
                    state, pos = _rng_int(state, n_same + 1)
                    if pos < max_same_draw:
                        same_res[pos] = row_id
            n_same += 1
        else:
            if max_other_draw > 0:
                if n_other < max_other_draw:
                    other_res[n_other] = row_id
                else:
                    state, pos = _rng_int(state, n_other + 1)
                    if pos < max_other_draw:
                        other_res[pos] = row_id
            n_other += 1

    any_hard = (r_s1_hard > 0) or (r_hard > 0)
    cap_ls = max(np.int64(0), r_same - (np.int64(1) if n_same > 0 else np.int64(0))) if any_hard else r_same
    cap_lo = max(np.int64(0), r_other - (np.int64(1) if n_other > 0 else np.int64(0))) if any_hard else r_other
    n_ls = n_lib_s if n_lib_s < cap_ls else cap_ls
    n_lo = n_lib_o if n_lib_o < cap_lo else cap_lo
    rem_same = r_same - n_ls + r_s1_hard + r_hard - k_s1 - k_h
    n_s_draw = n_same if n_same < rem_same else rem_same
    rem_other = r_other - n_lo
    n_o_draw = n_other if n_other < rem_other else rem_other

    if n_s_draw > 0:
        same_avail = n_same if n_same < max_same_draw else max_same_draw
        state = _shuffle_small(same_res, same_avail, state)
    if n_ls > 0:
        lib_s_avail = n_lib_s if n_lib_s < lib_s_cap else lib_s_cap
        state = _shuffle_small(lib_s_res, lib_s_avail, state)
    if n_o_draw > 0:
        other_avail = n_other if n_other < max_other_draw else max_other_draw
        state = _shuffle_small(other_res, other_avail, state)
    if n_lo > 0:
        lib_o_avail = n_lib_o if n_lib_o < lib_o_cap else lib_o_cap
        state = _shuffle_small(lib_o_res, lib_o_avail, state)

    if K > 0:
        totals = np.array([n_s1_valid, n_h_valid, n_same, n_lib_s, n_other, n_lib_o], np.int64)
        draws = np.array([k_s1, k_h, n_s_draw, n_ls, n_o_draw, n_lo], np.int64)
        alloc = np.zeros(6, np.int64)
        used = np.int64(0)
        for s_idx in range(6):
            if draws[s_idx] > 0:
                alloc[s_idx] = 1
                used += 1
        rem_x = (K - 1) - used
        for s_idx in range(6):
            if rem_x <= 0:
                break
            add = draws[s_idx] - alloc[s_idx]
            if add > rem_x:
                add = rem_x
            if add > 0:
                alloc[s_idx] += add
                rem_x -= add
        ax = np.int64(1)
        as1 = K
        for s_idx in range(6):
            ns_d = draws[s_idx]
            if ns_d == 0:
                continue
            nx = alloc[s_idx]
            tot_n = totals[s_idx]
            lw_s1 = np.float32(np.log(np.float64(tot_n) / np.float64(ns_d)))
            lw_x = np.float32(np.log(np.float64(tot_n) / np.float64(nx))) if nx > 0 else np.float32(0.0)
            if s_idx == 0:
                src = s1_pick
            elif s_idx == 1:
                src = h_pick
            elif s_idx == 2:
                src = same_res
            elif s_idx == 3:
                src = lib_s_res
            elif s_idx == 4:
                src = other_res
            else:
                src = lib_o_res
            for j in range(nx):
                ids_out[ax] = src[j]
                logw_out[ax] = lw_s1
                xlogw_out[ax] = lw_x
                ax += 1
            for j in range(nx, ns_d):
                ids_out[as1] = src[j]
                logw_out[as1] = lw_s1
                as1 += 1
    else:
        at = np.int64(1)
        if n_ls > 0:
            lw = np.float32(np.log(np.float64(n_lib_s) / np.float64(n_ls)))
            for j in range(n_ls):
                ids_out[at] = lib_s_res[j]
                logw_out[at] = lw
                at += 1
        if n_lo > 0:
            lw = np.float32(np.log(np.float64(n_lib_o) / np.float64(n_lo)))
            for j in range(n_lo):
                ids_out[at] = lib_o_res[j]
                logw_out[at] = lw
                at += 1
        if k_s1 > 0:
            lw = np.float32(np.log(np.float64(n_s1_valid) / np.float64(k_s1)))
            for j in range(k_s1):
                ids_out[at] = s1_pick[j]
                logw_out[at] = lw
                at += 1
        if k_h > 0:
            lw = np.float32(np.log(np.float64(n_h_valid) / np.float64(k_h)))
            for j in range(k_h):
                ids_out[at] = h_pick[j]
                logw_out[at] = lw
                at += 1
        if n_s_draw > 0:
            lw = np.float32(np.log(np.float64(n_same) / np.float64(n_s_draw)))
            for j in range(n_s_draw):
                ids_out[at] = same_res[j]
                logw_out[at] = lw
                at += 1
        if n_o_draw > 0:
            lw = np.float32(np.log(np.float64(n_other) / np.float64(n_o_draw)))
            for j in range(n_o_draw):
                ids_out[at] = other_res[j]
                logw_out[at] = lw
                at += 1
    return state


@dataclass
class Recipe:
    same: int = 15
    other: int = 16
    hard: int = 0
    s1_hard: int = 0
    s1_hard_pool: int = 32
    s1_hard_dir: str = ""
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
    p_single_adduct: float = 0.50
    cuts: int = 2
    cross: bool = True
    cross_cands: int = 0
    raw_iso: bool = False
    raw_iso_m2: bool = False
    p_iso_drop: float = 0.0
    ppm_jitter_heavy: float = 0.0
    p_cal_jitter: float = 0.0
    window_ppm: float = WINDOW_PPM
    unique_adduct_sample: bool = False
    p_rare_adduct: float = 0.0
    balanced_cross_pool: bool = False
    count_bits: bool = False
    clean_scan_ppm: float = 0.0
    sort_by_glen: bool = False

    def __post_init__(self):
        assert not self.p_rare_adduct or self.unique_adduct_sample

    @property
    def cands(self) -> int:
        return 1 + self.s1_hard + self.hard + self.same + self.other


class Fit:
    def __init__(
        self,
        held: int,
        table: pl.DataFrame | None = None,
        clean_scan_ppm: float = 0.0,
        held_extra: tuple[int, ...] = (),
    ):
        from casmi.pipeline.crossfit import pack

        held_tuple = tuple(sorted({int(held), *(int(h) for h in held_extra)}))
        t = roster.load() if table is None else table
        f = folds.load().sort("mol_id")
        mask = folds.fit_mask(f["fold"].to_numpy(), f["buffer"].to_numpy(), held_tuple)
        t = t.filter(pl.col("mass_ok") & pl.Series(mask[t["mol_id"].to_numpy()]))
        assert not t["fold"].is_in(list(held_tuple)).any()
        p = pack.load()
        row_of = np.asarray(p["row_of"])
        clean = ~np.asarray(p["shared"]) if "shared" in p else np.ones(len(p["count"]), bool)
        raw_scans = [row_of[np.asarray(s)] for s in t["all_scans"].to_list()]
        clean_rows = [r[clean[r]] for r in raw_scans]
        if clean_scan_ppm > 0.0:
            neutral_all = np.asarray(p["neutral"], np.float64)
            tm_all = t["mass"].to_numpy()
            filtered = []
            for r, tm in zip(clean_rows, tm_all.tolist(), strict=True):
                if len(r) > 1 and tm > 1.0:
                    ok_ppm = np.abs(neutral_all[r] - tm) / tm * 1e6 <= clean_scan_ppm
                    filtered.append(r[ok_ppm] if ok_ppm.any() else r)
                else:
                    filtered.append(r)
            clean_rows = filtered
        keep = np.array([len(r) > 0 for r in clean_rows], bool)
        t = t.filter(pl.Series(keep))
        self.table = t
        self.held = held
        self.held_extra = tuple(int(h) for h in held_extra)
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
    def __init__(self, fit: Fit, recipe: Recipe, shape: Shape, seed: int, frag_cache_cap: int = 32768):
        self.fit, self.recipe, self.shape = fit, recipe, shape
        self.spectra = Spectra()
        if recipe.raw_iso_m2:
            self.spectra.ensure_iso_sidecar()
        self.mols = Molecules()
        self.cat = self.mols.cat
        self._ident = np.asarray(self.cat.ident)
        self.seed = seed
        self.hard_bank = hard.HardBank(fit.held, min_k=recipe.hard) if recipe.hard > 0 else None
        self.s1_hard_bank = (
            mine_s1_hard.S1HardBank(
                fit.held, min_k=max(recipe.s1_hard, recipe.s1_hard_pool), path=recipe.s1_hard_dir or None
            )
            if recipe.s1_hard > 0
            else None
        )
        self.frag_cache = FragmentCache(frag_cache_cap) if (recipe.cross and recipe.cuts) else None
        assert np.array_equal(self.mols.lib_mol, fit.lib_mol), "library order differs from the molecule index"
        self.lib_ok = fit.lib_ok & self.mols.mol_formula[fit.lib_mol].any(axis=1)
        self._empty_h = np.zeros(0, np.int64)
        self._empty_xw = np.zeros(0, np.float32)
        self._local_batches = 0
        self._rare_adduct = np.array([n not in ("[M+H]+", "[M-H]-") for n in self.spectra.names], dtype=np.bool_)

    def _pick_adduct_pool(self, all_r: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        adds = self.spectra.adduct[all_r]
        u_adds = np.unique(adds)
        if self.recipe.p_rare_adduct > 0.0 and len(u_adds) > 1:
            is_rare = self._rare_adduct[u_adds]
            rare = u_adds[is_rare]
            if 0 < len(rare) < len(u_adds):
                if rng.random() < self.recipe.p_rare_adduct:
                    chosen = rare[rng.integers(len(rare))]
                else:
                    common = u_adds[~is_rare]
                    chosen = common[rng.integers(len(common))]
                return all_r[adds == chosen]
        chosen = u_adds[rng.integers(len(u_adds))]
        return all_r[adds == chosen]

    def _view_with_cal(self, i: int, rng: np.random.Generator) -> tuple[np.ndarray, float, float]:
        f = self.fit
        all_r = f.all_rows[i]
        if self.recipe.single_scan or len(all_r) == 1:
            rows = all_r[rng.integers(len(all_r)) :][:1]
        else:
            k = int(TAKE[rng.integers(len(TAKE))])
            draw = rng.random()
            if draw < self.recipe.p_single_scan:
                pool = self._pick_adduct_pool(all_r, rng) if self.recipe.p_rare_adduct > 0.0 else all_r
                rows = pool[rng.integers(len(pool)) :][:1]
            elif draw < self.recipe.p_single_scan + self.recipe.p_single_adduct:
                if self.recipe.unique_adduct_sample:
                    pool = self._pick_adduct_pool(all_r, rng)
                else:
                    adds = self.spectra.adduct[all_r]
                    chosen = adds[rng.integers(len(adds))]
                    pool = all_r[adds == chosen]
                rows = rng.permutation(pool)[: min(k, MAX_SCANS)]
            else:
                rows = rng.permutation(all_r)[: min(k, MAX_SCANS)]
        out = np.full(MAX_SCANS, -1, np.int32)
        out[: len(rows)] = rows
        cal_scale = 1.0
        win_cap = max(self.recipe.window_ppm - 0.5, 1.0)
        if self.recipe.p_cal_jitter > 0.0 and rng.random() < self.recipe.p_cal_jitter:
            cap_ppm = min(10.0, win_cap)
            raw_ppm = float(rng.standard_t(3.0) * 2.5)
            if f.timstof[i]:
                base_mass = float(np.median(self.spectra.neutral[rows]))
                base_ppm = (base_mass - float(f.true_mass[i])) / max(float(f.true_mass[i]), 1.0) * 1e6
                if abs(base_ppm) < win_cap:
                    lo_ppm = max(-cap_ppm, -win_cap - base_ppm)
                    hi_ppm = min(cap_ppm, win_cap - base_ppm)
                    cal_ppm = float(np.clip(raw_ppm, lo_ppm, hi_ppm))
                    cal_scale = 1.0 + cal_ppm * 1e-6
                mass = float(base_mass * cal_scale)
            else:
                cal_ppm = float(np.clip(raw_ppm, -cap_ppm, cap_ppm))
                cal_scale = 1.0 + cal_ppm * 1e-6
                mass = float(f.true_mass[i] * cal_scale)
        elif f.timstof[i]:
            mass = float(np.median(self.spectra.neutral[rows]))
        else:
            if self.recipe.ppm_jitter_heavy > 0.0 and rng.random() < self.recipe.ppm_jitter_heavy:
                ppm_e = float(np.clip(rng.standard_t(3.0) * 3.5, -win_cap, win_cap))
            else:
                ppm_e = float(f.ppm_pool[rng.integers(len(f.ppm_pool))])
            mass = float(f.true_mass[i] * (1 + ppm_e * 1e-6))
        return out, mass, cal_scale

    def view(self, i: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        out, mass, _ = self._view_with_cal(i, rng)
        return out, mass

    def _draw_cands_into(self, i: int, mass: float, rng: np.random.Generator, K: int,
                         ids_out: np.ndarray, logw_out: np.ndarray, xlogw_out: np.ndarray) -> None:
        r, c, m = self.recipe, self.cat, self.mols
        assert len(ids_out) >= r.cands and len(logw_out) >= r.cands
        min_k = 7 if r.s1_hard > 0 else 6
        assert K == 0 or (min_k <= K <= len(ids_out) and len(xlogw_out) >= K)
        w_ppm = r.window_ppm
        lo_m, hi_m = mass * (1 - w_ppm * 1e-6), mass * (1 + w_ppm * 1e-6)
        g_lo = int(np.searchsorted(c.group_mass, lo_m, "left"))
        g_hi = int(np.searchsorted(c.group_mass, hi_m, "right"))
        s_lo, s_hi = int(c.group_off[g_lo]), int(c.group_off[g_hi])
        e_lo = int(np.searchsorted(c.ext_mass, lo_m, "left"))
        e_hi = int(np.searchsorted(c.ext_mass, hi_m, "right"))
        truth = int(self.fit.truth_row[i])
        listed = truth >= 0 and (s_lo <= truth < s_hi or c.n + e_lo <= truth < c.n + e_hi)
        id0 = truth if listed else m.mol0 + int(self.fit.mol_id[i])
        if id0 < c.n:
            g0 = int(np.searchsorted(c.group_off, id0, "right")) - 1
            formula = c.group_formula[g0]
        elif id0 < c.n + c.x:
            formula = c.ext_formula[id0 - c.n]
        else:
            formula = m.mol_formula[self.fit.mol_id[i]]
        truth_ident = int(self._ident[truth]) if 0 <= truth < c.n else -1
        s1_rows = (
            self.s1_hard_bank.get(int(self.fit.bag[i]), limit=r.s1_hard_pool)
            if (r.s1_hard > 0 and self.s1_hard_bank is not None and 0 <= truth < c.n and s_hi > s_lo)
            else self._empty_h
        )
        h_rows = (
            self.hard_bank.get(truth)
            if (r.hard > 0 and self.hard_bank is not None and 0 <= truth < c.n and s_hi > s_lo)
            else self._empty_h
        )
        lib_lo = int(np.searchsorted(self.fit.lib_mass, lo_m, "left"))
        lib_hi = int(np.searchsorted(self.fit.lib_mass, hi_m, "right"))
        sub_seed = np.uint64(rng.integers(1, (1 << 63) - 1, dtype=np.int64))
        _sample_window_cands(
            s_lo, s_hi, g_lo, g_hi, e_lo, e_hi, c.n, c.x, truth, truth_ident,
            formula, c.group_off, c.group_formula, self._ident, c.ext_ok, c.ext_formula,
            s1_rows, h_rows, lib_lo, lib_hi, self.lib_ok, self.fit.lib_hide, self.fit.lib_mol,
            m.mol_formula, int(self.fit.fold[i]), r.s1_hard, r.hard, r.same, r.other, K, id0, sub_seed,
            ids_out, logw_out, xlogw_out,
        )

    def candidates(self, i: int, mass: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        C = self.recipe.cands
        ids = np.empty(C, np.int64)
        logw = np.empty(C, np.float32)
        self._draw_cands_into(i, mass, rng, 0, ids, logw, self._empty_xw)
        return ids, logw

    def candidates_with_cross(self, i: int, mass: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        C, K = self.recipe.cands, self.recipe.cross_cands
        min_k = 7 if self.recipe.s1_hard > 0 else 6
        assert min_k <= K <= C
        ids = np.empty(C, np.int64)
        logw = np.empty(C, np.float32)
        xlogw = np.empty(K, np.float32)
        self._draw_cands_into(i, mass, rng, K, ids, logw, xlogw)
        return ids, logw, xlogw

    def batch(self, items: np.ndarray, step: int, out: np.ndarray, *, zero: bool = True) -> dict:
        rng = np.random.default_rng((self.seed, step))
        r, sh = self.recipe, self.shape
        if zero:
            out[:] = 0
        v = sh.views(out)
        U, C = sh.units.units, r.cands
        K = r.cross_cands
        scans = np.full((len(items), MAX_SCANS), -1, np.int32)
        mass = np.zeros(len(items))
        cal_scale = np.ones(len(items), np.float64)
        ids = np.full((len(items), C), -1, np.int64)
        logw = np.zeros((len(items), C), np.float32)
        xlogw = np.zeros((len(items), K), np.float32) if K else None
        for j, i in enumerate(items.tolist()):
            scans[j], mass[j], cal_scale[j] = self._view_with_cal(i, rng)
            if K:
                self._draw_cands_into(i, mass[j], rng, K, ids[j], logw[j], xlogw[j])
            else:
                self._draw_cands_into(i, mass[j], rng, 0, ids[j], logw[j], self._empty_xw)
        if K:
            x_ids = ids[:, :K]
            s_ids = ids[:, K:]
            self.mols.prefetch(x_ids[x_ids >= 0], sh.graph_rows > 0, want_val=True, threaded=False)
            self.mols.prefetch(s_ids[s_ids >= 0], False, want_val=r.count_bits, threaded=False)
        else:
            self.mols.prefetch(ids[ids >= 0], sh.graph_rows > 0, threaded=False)
        if sh.sparse:
            cross = sparse.fill(self.spectra, v, scans)
        else:
            cross = units(self.spectra, sh.units, v, scans, mass, r.multi, r.total_peaks, rng,
                          r.p_top, r.p_floor, r.p_ce_drop, r.ce_jitter, r.p_peak_drop, r.inten_jitter,
                          raw_iso=r.raw_iso, raw_iso_m2=r.raw_iso_m2, p_iso_drop=r.p_iso_drop,
                          cal_scale=cal_scale, balanced_cross_pool=r.balanced_cross_pool)
        present = ids >= 0
        present[~cross["fit"]] = False
        slot_u, slot_c = np.nonzero(present)
        flat = ids[slot_u, slot_c]
        if K:
            is_x = slot_c < K
            xu, xc = slot_u[is_x], slot_c[is_x]
            x_flat = flat[is_x]
            x_slots = xu * K + xc
            x_fp = self.mols.fingerprints(x_flat)
            fill_words(v, self.mols, x_flat, xu * C + xc, fp_in=x_fp, count_bits=r.count_bits)
            s_mask = ~is_x
            if s_mask.any():
                fill_words(v, self.mols, flat[s_mask], slot_u[s_mask] * C + slot_c[s_mask], count_bits=r.count_bits)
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
                fill_pairs(v, self.mols, graphs, pick, xu[pick], x_slots[pick], x_formula[pick], cross, r.cuts,
                           mol_ids=x_flat, frag_cache=self.frag_cache, cache_mask=(xc <= 5),
                           sort_by_glen=r.sort_by_glen)
                assert len(pick) <= sh.pairs
            self._local_batches += 1
            if (self._local_batches & 15) == 0:
                self.mols.release_cache(evict=((step & 31) == 0 and step > 0))
            return {"units": int(valid[:, 0].sum()), "cands": int(valid.sum())}
        slots = slot_u * C + slot_c
        ok, graphs = fill_molecules(v, self.mols, flat, slots, count_bits=r.count_bits)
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
            fill_pairs(v, self.mols, graphs, pick, slot_u[pick], slots[pick], formula[pick], cross, r.cuts,
                       sort_by_glen=r.sort_by_glen)
            assert len(pick) <= sh.pairs
        self._local_batches += 1
        if (self._local_batches & 15) == 0:
            self.mols.release_cache(evict=((step & 31) == 0 and step > 0))
        return {"units": int(valid[:, 0].sum()), "cands": int(valid.sum())}


class Loader:
    def __init__(self, held: int, recipe: Recipe, shape: Shape, seed: int, workers: int,
                 depth: int | None = None, fit: Fit | None = None):
        self.shape = shape
        nbytes = shape.layout()[1]
        self.depth = depth or 2 * workers
        self.bufs = [np.zeros(nbytes, np.uint8) for _ in range(self.depth)]
        self.sampler = Sampler(Fit(held, clean_scan_ppm=recipe.clean_scan_ppm) if fit is None else fit, recipe, shape, seed)
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def _work(self, step: int, slot: int, items: np.ndarray):
        stats = self.sampler.batch(items, step, self.bufs[slot])
        return step, slot, stats

    def __call__(self, plan: list[np.ndarray], start: int = 0):
        free = list(range(self.depth))
        pending = {}
        tasks = iter(enumerate(plan[start:], start))
        nxt = start

        def submit():
            try:
                step, items = next(tasks)
            except StopIteration:
                return False
            slot = free.pop()
            pending[step] = self.pool.submit(self._work, step, slot, items)
            return True

        while free and submit():
            pass
        while pending:
            step, slot, stats = pending.pop(nxt).result()
            yield step, self.bufs[slot], stats
            free.append(slot)
            submit()
            nxt += 1

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
