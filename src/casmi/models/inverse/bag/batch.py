"""Static batch layouts and their host collation: units (`spectra`), molecule slots (count fingerprints, graphs, bits)
and pairs of a unit and a slot (annotations against the slot's formula, fragment matches)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.core.molgraph import _fill as fill_graphs
from casmi.core.molgraph import graph_fields, reset_graphs
from casmi.models.inverse.annotate import N_ANN
from casmi.models.inverse.fragments import N_FRAGMENT_STATS, molecule_fragments
from casmi.models.inverse.model import TOWER_TOKENS
from casmi.nn import batchbuf

from . import sparse
from .molecules import WORDS, Molecules, annotate_keys, bit_words, match_keys_core
from .spectra import CROSS_PEAKS, UnitShape, _first_fit

Q1 = CROSS_PEAKS + 1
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

    def fields(self) -> dict:
        M = self.mols
        W = self.word_cands or M
        f = sparse.fields(self.units.units) if self.sparse else dict(self.units.fields())
        f |= {
            "fp_idx": (np.int16, (self.entries,)),
            "fp_val": (np.uint8, (self.entries,)),
            "fp_row": (np.int32, (self.entries,)),
            "mol_valid": (np.bool_, (M,)),
            "words": (np.int64, (W, WORDS)),
        }
        if self.graph_rows:
            f |= graph_fields(self.graph_rows, GRAPH_ROW, M, TOWER_TOKENS)
        if self.cross:
            P = self.pairs
            f |= {
                "pair_unit": (np.int32, (P,)),
                "pair_mol": (np.int32, (P,)),
                "x_ann": (np.int16, (P, Q1, N_ANN)),
                "x_frag": (np.uint8, (P, Q1)),
                "x_fstat": (np.float16, (P, Q1, N_FRAGMENT_STATS)),
                "x_fmask": (np.int64, (P, Q1, 2)),
                "x_fcore": (np.int64, (P, Q1, 2)),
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


def fill_words(v: dict, mols: Molecules, ids: np.ndarray, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    off, idx, val = mols.fingerprints(ids)
    words = np.zeros((len(ids), WORDS), np.uint64)
    bit_words(mols.morgan(ids), off, idx, words)
    v["words"][slots] = words.view(np.int64)
    return off, idx, val


def fill_molecules(v: dict, mols: Molecules, ids: np.ndarray, slots: np.ndarray,
                   fp_in: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
                   write_words: bool = True) -> tuple[np.ndarray, tuple]:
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
        ok &= glens > 0
        heads = np.asarray(data[np.minimum(goff[:-1], max(len(data) - 1, 0))], np.int64) if len(data) else np.zeros(len(ids), np.int64)
        sizes = np.where(ok, 1 + heads, GRAPH_ROW + 1)
        rows = v["g_bond"].shape[0]
        row, start = _first_fit(sizes, GRAPH_ROW, rows)
        over = fill_graphs(data, goff[:-1].astype(np.int64), np.asarray(slots, np.int64), row, start, GRAPH_ROW,
                           v["g_feat"], v["g_kind"], v["g_mol"], v["g_bond_pos"], v["g_bond"], v["g_mol_tok"], v["g_tok"],
                           v["g_len"])
        assert over < 0, "a token row's bond slots overflowed"
        ok &= row >= 0
    if write_words:
        words = np.zeros((len(ids), WORDS), np.uint64)
        bit_words(mols.morgan(ids), off, idx, words)
        v["words"][slots] = words.view(np.int64)
    v["mol_valid"][:] = False
    v["mol_valid"][slots[ok]] = True
    return ok, (data, goff)


def fill_pairs(v: dict, mols: Molecules, graphs: tuple, mol_index: np.ndarray, pair_unit: np.ndarray,
               pair_slot: np.ndarray, formulas: np.ndarray, cross: dict, cuts: int) -> None:
    """Writes pairs (unit, molecule slot) into views `v`: their annotations by the slot molecule's formula
    (`formulas` per pair) and fragment matches (`mol_index`: each pair's molecule in `graphs`, as gathered)."""
    P = len(pair_unit)
    cap = v["pair_unit"].shape[0]
    assert cap >= P
    v["pair_unit"][:P] = pair_unit
    v["pair_mol"][:P] = pair_slot
    v["pair_unit"][P:] = pair_unit[0] if P > 0 else 0
    v["pair_mol"][P:] = v["mol_valid"].shape[0] - 1
    key = pair_unit.astype(np.int64) * (1 << 40)
    uniq_f, f_of = np.unique(formulas, axis=0, return_inverse=True)
    key = key + f_of.ravel()
    keys, inv = np.unique(key, return_inverse=True)
    ann = np.zeros((len(keys), Q1, N_ANN), np.int16)
    annotate_keys(uniq_f.astype(np.int64), (keys >> 40).astype(np.int64), (keys & ((1 << 40) - 1)).astype(np.int64),
                  cross["x_mz"], cross["x_delta"], cross["x_len"], ann)
    v["x_ann"][:P] = ann[inv.ravel()]
    v["x_ann"][P:] = 0
    if cuts:
        data, goff = graphs
        frag_off, masses, cut, masks = molecule_fragments(data, goff, cuts)
        code = np.zeros((P, Q1), np.uint8)
        mask = np.zeros((P, Q1, 2), np.uint64)
        core = np.zeros((P, Q1, 2), np.uint64)
        stat = np.zeros((P, Q1, N_FRAGMENT_STATS), np.float32)
        match_keys_core(frag_off, masses, cut, masks, mol_index.astype(np.int64), pair_unit.astype(np.int64),
                        cross["x_mz"], cross["x_len"], cross["x_delta"], code, mask, core, stat)
        v["x_frag"][:P], v["x_fmask"][:P], v["x_fcore"][:P], v["x_fstat"][:P] = (
            code, mask.view(np.int64), core.view(np.int64), stat
        )
        v["x_frag"][P:] = 0
        v["x_fmask"][P:] = 0
        v["x_fcore"][P:] = 0
        v["x_fstat"][P:] = 0
