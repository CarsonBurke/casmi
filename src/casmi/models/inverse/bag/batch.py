"""Static batch layouts and their host collation: units (`spectra`), molecule slots (count fingerprints, graphs, bits)
and pairs of a unit and a slot (annotations against the slot's formula, fragment matches)."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from casmi.core.molgraph import _fill as fill_graphs
from casmi.core.molgraph import graph_fields, reset_graphs
from casmi.models.inverse.annotate import N_ANN
from casmi.models.inverse.fragments import N_FRAGMENT_STATS, molecule_fragments
from casmi.models.inverse.model import TOWER_TOKENS
from casmi.nn import batchbuf

from . import sparse
from .molecules import (
    WORDS,
    WORDS_COUNT,
    Molecules,
    annotate_keys,
    bit_words,
    bit_words_count,
    match_keys_core,
)
from .spectra import CROSS_PEAKS, UnitShape, _first_fit

GRAPH_ROW = 136


@dataclass
class Shape:
    units: UnitShape
    mols: int
    entries: int
    graph_rows: int
    pairs: int
    cands: int = 0
    cross: bool = True
    sparse: bool = False
    word_cands: int = 0
    cross_cands: int = 0
    words: int = WORDS
    cross_peaks: int = CROSS_PEAKS

    def fields(self) -> dict:
        M = self.mols
        W = self.word_cands or M
        q1 = self.cross_peaks + 1
        f = sparse.fields(self.units.units) if self.sparse else dict(self.units.fields())
        f |= {
            "fp_idx": (np.int16, (self.entries,)),
            "fp_val": (np.uint8, (self.entries,)),
            "fp_row": (np.int32, (self.entries,)),
            "mol_valid": (np.bool_, (M,)),
            "words": (np.int64, (W, self.words)),
        }
        if self.graph_rows:
            f |= graph_fields(self.graph_rows, GRAPH_ROW, M, TOWER_TOKENS)
        if self.cross:
            P = self.pairs
            f |= {
                "pair_unit": (np.int32, (P,)),
                "pair_mol": (np.int32, (P,)),
                "x_ann": (np.int16, (P, q1, N_ANN)),
                "x_frag": (np.uint8, (P, q1)),
                "x_fstat": (np.float16, (P, q1, N_FRAGMENT_STATS)),
                "x_fmask": (np.int64, (P, q1, 2)),
                "x_fcore": (np.int64, (P, q1, 2)),
            }
        if self.cands:
            U, C = self.units.units, self.cands
            f |= {
                "cand_logw": (np.float32, (U, C)),
                "cand_valid": (np.bool_, (U, C)),
                "cand_formula": (np.int16, (U, C, 16)),
                "cand_ppm": (np.float32, (U, C)),
            }
            if self.cross_cands:
                f["cand_cross_logw"] = (np.float32, (U, self.cross_cands))
        return f

    def layout(self):
        return batchbuf.layout(self.fields())

    def views(self, buf):
        return batchbuf.views(buf, self.layout()[0])

    def empty(self) -> np.ndarray:
        return np.zeros(self.layout()[1], np.uint8)


def fill_words(v: dict, mols: Molecules, ids: np.ndarray, slots: np.ndarray,
               fp_idx_in: tuple[np.ndarray, np.ndarray] | None = None,
               fp_in: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
               count_bits: bool = False) -> None:
    if len(ids) == 0:
        return
    if count_bits:
        off, idx, val = mols.fingerprints(ids) if fp_in is None else fp_in
        words = np.zeros((len(ids), WORDS_COUNT), np.uint64)
        bit_words_count(mols.morgan(ids), off, idx, val, words)
    else:
        if fp_in is not None:
            off, idx = fp_in[0], fp_in[1]
        elif fp_idx_in is not None:
            off, idx = fp_idx_in
        else:
            off, idx = mols.fingerprint_indices(ids)
        words = np.zeros((len(ids), WORDS), np.uint64)
        bit_words(mols.morgan(ids), off, idx, words)
    v["words"][slots] = words.view(np.int64)


class FragmentCache:
    def __init__(self, cap: int = 65536):
        self.cap = cap
        self._store: OrderedDict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._lock = threading.Lock()

    def fragments(self, mol_ids: np.ndarray, data: np.ndarray, goff: np.ndarray, cuts: int,
                  cache_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(mol_ids)
        ids_list = mol_ids.tolist()
        hit_entries: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None] * n
        miss_pos: list[int] = []
        miss_ids: list[int] = []
        seen_miss: dict[int, int] = {}
        with self._lock:
            store = self._store
            for i, mid in enumerate(ids_list):
                e = store.get(mid)
                if e is not None:
                    store.move_to_end(mid)
                    hit_entries[i] = e
                elif mid not in seen_miss:
                    seen_miss[mid] = len(miss_pos)
                    miss_pos.append(i)
                    miss_ids.append(mid)
        computed: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if miss_pos:
            m_parts = [data[goff[i] : goff[i + 1]] for i in miss_pos]
            m_off = np.r_[0, np.cumsum([len(p) for p in m_parts])].astype(np.int64)
            m_data = np.concatenate(m_parts) if m_parts else np.zeros(0, np.uint8)
            fo, ms, cs, ks = molecule_fragments(m_data, m_off, cuts)
            want_save = cache_mask.tolist() if cache_mask is not None else None
            to_save: list[tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
            for j, mid in enumerate(miss_ids):
                a, b = int(fo[j]), int(fo[j + 1])
                entry = (ms[a:b], cs[a:b], ks[a:b])
                computed[mid] = entry
                if want_save is None or want_save[miss_pos[j]]:
                    to_save.append((mid, entry))
            if to_save:
                with self._lock:
                    for mid, entry in to_save:
                        self._store[mid] = entry
                        self._store.move_to_end(mid)
                    while len(self._store) > self.cap:
                        self._store.popitem(last=False)
        entries = [hit_entries[i] if hit_entries[i] is not None else computed[ids_list[i]] for i in range(n)]
        lens = np.array([len(e[0]) for e in entries], np.int64)
        frag_off = np.zeros(n + 1, np.int64)
        np.cumsum(lens, out=frag_off[1:])
        total = int(frag_off[-1])
        masses = np.empty(total, np.float64)
        cut = np.empty(total, np.uint8)
        masks = np.empty((total, 2), np.uint64)
        for i, (ms_i, cs_i, ks_i) in enumerate(entries):
            a, b = int(frag_off[i]), int(frag_off[i + 1])
            if a < b:
                masses[a:b] = ms_i
                cut[a:b] = cs_i
                masks[a:b] = ks_i
        return frag_off, masses, cut, masks


def fill_molecules(v: dict, mols: Molecules, ids: np.ndarray, slots: np.ndarray,
                   fp_in: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
                   write_words: bool = True, count_bits: bool = False) -> tuple[np.ndarray, tuple]:
    M = v["mol_valid"].shape[0]
    E = v["fp_idx"].shape[0]
    ok = np.ones(len(ids), bool)
    off, idx, val = mols.fingerprints(ids) if fp_in is None else fp_in
    lens = np.diff(off)
    over = np.cumsum(lens) > E
    ok &= ~over
    keep = np.repeat(ok, lens)
    n = int(keep.sum())
    v["fp_idx"][:n] = idx[keep].astype(np.int16)
    v["fp_val"][:n] = val[keep]
    v["fp_row"][:n] = np.repeat(slots, lens)[keep]
    v["fp_row"][n:] = M - 1
    v["fp_idx"][n:] = 0
    v["fp_val"][n:] = 0
    data = goff = None
    if "g_bond" in v:
        data, goff = mols.graphs(ids)
        reset_graphs(v, M - 1)
        glens = np.diff(goff)
        ok &= glens >= 3
        safe_off = np.minimum(goff[:-1], max(len(data) - 3, 0))
        if len(data) >= 3:
            heads = np.asarray(data[safe_off], np.int64)
            bonds = np.asarray(data[safe_off + 1], np.int64) + 256 * np.asarray(data[safe_off + 2], np.int64)
        else:
            heads = np.zeros(len(ids), np.int64)
            bonds = np.zeros(len(ids), np.int64)
        ok &= heads > 0
        bond_cap = int(v["g_bond"].shape[1])
        ok &= bonds <= bond_cap
        b_div = max(bond_cap // GRAPH_ROW, 1)
        req_len = np.maximum(1 + heads, (bonds + b_div - 1) // b_div)
        sizes = np.where(ok, req_len, GRAPH_ROW + 1)
        rows = v["g_bond"].shape[0]
        row, start = _first_fit(sizes, GRAPH_ROW, rows)
        over = fill_graphs(data, goff[:-1].astype(np.int64), np.asarray(slots, np.int64), row, start, GRAPH_ROW,
                           v["g_feat"], v["g_kind"], v["g_mol"], v["g_bond_pos"], v["g_bond"], v["g_mol_tok"], v["g_tok"],
                           v["g_len"])
        assert over < 0, "a token row's bond slots overflowed"
        ok &= row >= 0
    if write_words:
        if count_bits:
            words = np.zeros((len(ids), WORDS_COUNT), np.uint64)
            bit_words_count(mols.morgan(ids), off, idx, val, words)
        else:
            words = np.zeros((len(ids), WORDS), np.uint64)
            bit_words(mols.morgan(ids), off, idx, words)
        v["words"][slots] = words.view(np.int64)
    v["mol_valid"][:] = False
    v["mol_valid"][slots[ok]] = True
    return ok, (data, goff)


def fill_pairs(v: dict, mols: Molecules, graphs: tuple, mol_index: np.ndarray, pair_unit: np.ndarray,
               pair_slot: np.ndarray, formulas: np.ndarray, cross: dict, cuts: int,
               mol_ids: np.ndarray | None = None, frag_cache: FragmentCache | None = None,
               cache_mask: np.ndarray | None = None, sort_by_glen: bool = False) -> None:
    P = len(pair_unit)
    cap = v["pair_unit"].shape[0]
    q1 = v["x_ann"].shape[1]
    assert cap >= P
    if sort_by_glen and "g_len" in v:
        if P > 1:
            order = np.argsort(v["g_len"][pair_slot], kind="stable")
            mol_index = mol_index[order]
            pair_unit = pair_unit[order]
            pair_slot = pair_slot[order]
            formulas = formulas[order]
        pad = cap - P
        sl_real = slice(pad, cap)
        sl_pad = slice(0, pad)
    else:
        sl_real = slice(0, P)
        sl_pad = slice(P, cap)
    v["pair_unit"][sl_real] = pair_unit
    v["pair_mol"][sl_real] = pair_slot
    v["pair_unit"][sl_pad] = pair_unit[0] if P > 0 else 0
    v["pair_mol"][sl_pad] = v["mol_valid"].shape[0] - 1
    key = pair_unit.astype(np.int64) * (1 << 40)
    uniq_f, f_of = np.unique(formulas, axis=0, return_inverse=True)
    key = key + f_of.ravel()
    keys, inv = np.unique(key, return_inverse=True)
    ann = np.zeros((len(keys), q1, N_ANN), np.int16)
    annotate_keys(uniq_f.astype(np.int64), (keys >> 40).astype(np.int64), (keys & ((1 << 40) - 1)).astype(np.int64),
                  cross["x_mz"], cross["x_delta"], cross["x_len"], ann)
    v["x_ann"][sl_real] = ann[inv.ravel()]
    v["x_ann"][sl_pad] = 0
    if cuts:
        data, goff = graphs
        if frag_cache is not None and mol_ids is not None:
            frag_off, masses, cut, masks = frag_cache.fragments(mol_ids, data, goff, cuts, cache_mask=cache_mask)
        else:
            frag_off, masses, cut, masks = molecule_fragments(data, goff, cuts)
        code = np.zeros((P, q1), np.uint8)
        mask = np.zeros((P, q1, 2), np.uint64)
        core = np.zeros((P, q1, 2), np.uint64)
        stat = np.zeros((P, q1, N_FRAGMENT_STATS), np.float32)
        match_keys_core(frag_off, masses, cut, masks, mol_index.astype(np.int64), pair_unit.astype(np.int64),
                        cross["x_mz"], cross["x_len"], cross["x_delta"], code, mask, core, stat)
        v["x_frag"][sl_real], v["x_fmask"][sl_real], v["x_fcore"][sl_real], v["x_fstat"][sl_real] = (
            code, mask.view(np.int64), core.view(np.int64), stat
        )
        v["x_frag"][sl_pad] = 0
        v["x_fmask"][sl_pad] = 0
        v["x_fcore"][sl_pad] = 0
        v["x_fstat"][sl_pad] = 0
