from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.core.molgraph import MAX_ATOMS
from casmi.models.inverse.annotate import N_ANN
from casmi.models.inverse.bag.batch import FragmentCache, Shape, fill_molecules
from casmi.models.inverse.bag.data import Fit, Recipe, Sampler
from casmi.models.inverse.bag.molecules import WORDS_COUNT, annotate_keys, match_keys_core
from casmi.models.inverse.bag.spectra import CROSS_PEAKS, MAX_SCANS, UnitShape, units
from casmi.models.inverse.fragments import N_FRAGMENT_STATS, molecule_fragments
from casmi.nn import batchbuf

A_EFF_BUCKETS: tuple[int, ...] = (32, 48, 80, MAX_ATOMS)


def bucket_a_eff(max_a: int) -> int:
    for b in A_EFF_BUCKETS:
        if max_a <= b:
            return b
    return MAX_ATOMS


@dataclass
class ListwiseShape:
    units: UnitShape
    mols: int
    entries: int
    graph_rows: int
    cands: int
    words: int = WORDS_COUNT
    cross_peaks: int = CROSS_PEAKS

    def _base(self) -> Shape:
        return Shape(
            units=self.units,
            mols=self.mols,
            entries=self.entries,
            graph_rows=self.graph_rows,
            pairs=self.units.units * self.cands,
            cands=self.cands,
            cross=True,
            sparse=False,
            word_cands=self.mols,
            cross_cands=0,
            words=self.words,
            cross_peaks=self.cross_peaks,
        )

    def fields(self) -> dict:
        f = self._base().fields()
        f["target_idx"] = (np.int64, (self.units.units,))
        f["a_eff"] = (np.int32, (1,))
        return f

    def layout(self):
        return batchbuf.layout(self.fields())

    def views(self, buf):
        return batchbuf.views(buf, self.layout()[0])

    def empty(self) -> np.ndarray:
        return np.zeros(self.layout()[1], np.uint8)


def fill_pairs_aligned(
    v: dict,
    graphs: tuple,
    mol_index: np.ndarray,
    pair_unit: np.ndarray,
    pair_slot: np.ndarray,
    formulas: np.ndarray,
    cross: dict,
    cuts: int,
    mol_ids: np.ndarray | None = None,
    frag_cache: FragmentCache | None = None,
    cache_mask: np.ndarray | None = None,
) -> None:
    cap = v["pair_unit"].shape[0]
    q1 = v["x_ann"].shape[1]
    u_n, k_n = v["cand_valid"].shape
    assert cap == u_n * k_n
    v["pair_unit"][:] = np.repeat(np.arange(u_n, dtype=np.int32), k_n)
    v["pair_mol"][:] = v["mol_valid"].shape[0] - 1
    v["x_ann"][:] = 0
    v["x_frag"][:] = 0
    v["x_fmask"][:] = 0
    v["x_fcore"][:] = 0
    v["x_fstat"][:] = 0
    p_len = len(pair_unit)
    if p_len == 0:
        return
    v["pair_unit"][pair_slot] = pair_unit
    v["pair_mol"][pair_slot] = pair_slot
    key = pair_unit.astype(np.int64) * (1 << 40)
    uniq_f, f_of = np.unique(formulas, axis=0, return_inverse=True)
    key = key + f_of.ravel()
    keys, inv = np.unique(key, return_inverse=True)
    ann = np.zeros((len(keys), q1, N_ANN), np.int16)
    annotate_keys(
        uniq_f.astype(np.int64),
        (keys >> 40).astype(np.int64),
        (keys & ((1 << 40) - 1)).astype(np.int64),
        cross["x_mz"],
        cross["x_delta"],
        cross["x_len"],
        ann,
    )
    v["x_ann"][pair_slot] = ann[inv.ravel()]
    if cuts:
        data, goff = graphs
        if frag_cache is not None and mol_ids is not None:
            frag_off, masses, cut, masks = frag_cache.fragments(mol_ids, data, goff, cuts, cache_mask=cache_mask)
        else:
            frag_off, masses, cut, masks = molecule_fragments(data, goff, cuts)
        code = np.zeros((p_len, q1), np.uint8)
        mask = np.zeros((p_len, q1, 2), np.uint64)
        core = np.zeros((p_len, q1, 2), np.uint64)
        stat = np.zeros((p_len, q1, N_FRAGMENT_STATS), np.float32)
        match_keys_core(
            frag_off,
            masses,
            cut,
            masks,
            mol_index.astype(np.int64),
            pair_unit.astype(np.int64),
            cross["x_mz"],
            cross["x_len"],
            cross["x_delta"],
            code,
            mask,
            core,
            stat,
        )
        v["x_frag"][pair_slot] = code
        v["x_fmask"][pair_slot] = mask.view(np.int64)
        v["x_fcore"][pair_slot] = core.view(np.int64)
        v["x_fstat"][pair_slot] = stat


class ListwiseSampler(Sampler):
    def __init__(
        self,
        fit: Fit,
        recipe: Recipe,
        shape: ListwiseShape,
        seed: int = 0,
        frag_cache_cap: int = 16384,
        min_k_eff: int = 4,
    ):
        super().__init__(fit, recipe, shape, seed, frag_cache_cap=frag_cache_cap)
        self.min_k_eff = int(min_k_eff)

    def batch(self, items: np.ndarray, step: int, out: np.ndarray, *, zero: bool = True) -> dict:
        rng = np.random.default_rng((self.seed, step))
        r, sh = self.recipe, self.shape
        if zero:
            out[:] = 0
        v = sh.views(out)
        u_n, c_n = sh.units.units, r.cands
        n_it = len(items)
        scans = np.full((n_it, MAX_SCANS), -1, np.int32)
        mass = np.zeros(n_it, np.float64)
        cal_scale = np.ones(n_it, np.float64)
        ids = np.full((n_it, c_n), -1, np.int64)
        logw = np.zeros((n_it, c_n), np.float32)
        top_cache = np.zeros((n_it, c_n), np.bool_)
        target_idx = np.zeros(u_n, np.int64)

        for j, i in enumerate(items.tolist()):
            scans[j], mass[j], cal_scale[j] = self._view_with_cal(i, rng)
            self._draw_cands_into(i, mass[j], rng, 0, ids[j], logw[j], self._empty_xw)
            top_cache[j, : min(5, c_n)] = True
            if c_n > 1:
                neg_perm = 1 + rng.permutation(c_n - 1)
                ids[j, 1:] = ids[j, neg_perm]
                logw[j, 1:] = logw[j, neg_perm]
                top_cache[j, 1:] = top_cache[j, neg_perm]
            if self.min_k_eff < c_n:
                k_eff = int(rng.integers(self.min_k_eff, c_n + 1))
                if k_eff < c_n:
                    ids[j, k_eff:] = -1
                    top_cache[j, k_eff:] = False
            perm = rng.permutation(c_n)
            ids[j] = ids[j, perm]
            logw[j] = logw[j, perm]
            top_cache[j] = top_cache[j, perm]
            target_idx[j] = int(np.flatnonzero(perm == 0)[0])

        self.mols.prefetch(ids[ids >= 0], sh.graph_rows > 0, want_val=True, threaded=False)
        cross = units(
            self.spectra,
            sh.units,
            v,
            scans,
            mass,
            r.multi,
            r.total_peaks,
            rng,
            r.p_top,
            r.p_floor,
            r.p_ce_drop,
            r.ce_jitter,
            r.p_peak_drop,
            r.inten_jitter,
            raw_iso=r.raw_iso,
            raw_iso_m2=r.raw_iso_m2,
            p_iso_drop=r.p_iso_drop,
            cal_scale=cal_scale,
            balanced_cross_pool=r.balanced_cross_pool,
        )
        present = ids >= 0
        present[~cross["fit"]] = False
        slot_u, slot_c = np.nonzero(present)
        flat = ids[slot_u, slot_c]
        slots = slot_u * c_n + slot_c

        ok, graphs = fill_molecules(v, self.mols, flat, slots, write_words=True, count_bits=True)
        valid = np.zeros((u_n, c_n), np.bool_)
        valid[slot_u[ok], slot_c[ok]] = True
        truth_ok = valid[np.arange(u_n), target_idx]
        valid[~truth_ok] = False
        v["u_valid"][:] &= truth_ok
        v["cand_valid"][:] = valid
        v["cand_logw"][:n_it] = logw
        v["target_idx"][:] = target_idx

        formula = self.mols.formula(flat)
        v["cand_formula"][slot_u, slot_c] = formula
        v["cand_ppm"][slot_u, slot_c] = (mass[slot_u] - self.mols.mass(flat)) / self.mols.mass(flat).clip(1) * 1e6

        pick = np.flatnonzero(valid[slot_u, slot_c])
        cache_m = top_cache[slot_u, slot_c]
        fill_pairs_aligned(
            v,
            graphs,
            pick,
            slot_u[pick],
            slots[pick],
            formula[pick],
            cross,
            r.cuts,
            mol_ids=flat,
            frag_cache=self.frag_cache,
            cache_mask=cache_m,
        )
        self._local_batches += 1
        if (self._local_batches & 15) == 0:
            self.mols.release_cache(evict=((step & 31) == 0 and step > 0))
        max_a = int(v["g_len"][: u_n * c_n].max()) if len(pick) else 16
        a_eff = bucket_a_eff(max_a)
        v["a_eff"][0] = a_eff
        return {"units": int(truth_ok.sum()), "cands": int(valid.sum()), "a_eff": a_eff}


__all__ = ["A_EFF_BUCKETS", "Fit", "ListwiseSampler", "ListwiseShape", "Recipe", "bucket_a_eff", "fill_pairs_aligned"]
