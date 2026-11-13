"""Peak-by-atom membership: E2S's dense auxiliary target (the distogram analog).

For an observed peak of a spectrum and a heavy atom of a molecule: is the atom in a fragment that explains the
peak. The explanations of a peak are its alternatives: the enumerated fragments (`casmi.fragments`: connected atom
sets freed by at most three cuts) one of whose ion items (`casmi.forward.data.item_table`: hydrogen shift -3..+3,
up to two water losses, (de)protonation or the adduct's own carrier) lies within the forward model's tolerance of
the peak (`MATCH_PPM`, `MATCH_ABS`) and is not heavier than the precursor. The alternatives are the label, with
their noise: fragments of one formula are indistinguishable by mass, so a loss should be multiple-instance over
them (`Alternatives`). The soft target, the weighted share of a peak's alternatives that hold an atom, is a view
of them (`Alternatives.soft`; uniform weights unless given, e.g. a forward model's posterior over the
alternatives). A peak without alternatives is unexplained: masked, not zero. A peak matched by more than
`MAX_ALTERNATIVES` fragments keeps the best of them, whole classes of equally good ones (so the kept set does not
depend on the atom or enumeration order), and is flagged (`Alternatives.capped`): its kept set is a truncation,
which a multiple-instance loss must know.

Reused, not reimplemented: fragment enumeration and formulas (`casmi.fragments.mol_graph`, `fragment`,
`casmi.molstore.unique_formulas`: the steps of `casmi.molstore.process_smiles`, so the fragments of an as-stored
SMILES are that record's, index for index, and the on-disk `MolStore`'s as a set of atom masks: the stores hold
them in another order, so anything indexed by a store's fragments joins to the alternatives by mask,
`fragment_rows`), the forward model's item table, tolerance and matcher (`item_table`, `match_peaks`), its
precursor cap (`casmi.forward.data.Collator.match`) and adduct carriers (`casmi.chem.adduct_carrier`), the
split files and binding of `casmi.holdout`, and the standalone metric of `casmi.studies.fgate_standalone`.

Atom order. Atom a is atom a of `casmi.e2s.graphs.graph_mol(smiles)`: the stored SMILES as drawn, stereo removed,
atoms in RDKit's parse order of that string, which is also `MolStore`'s order. The fragments are enumerated on
that graph, so they are `MolStore`'s fragments of the same string. A structure E2S has no graph for has no
targets. The store records each molecule's elements and hydrogen counts (`MembershipStore.atoms`), which a
loader can check against its tensors (`MembershipStore.check_graphs`), and the reading (`meta.json` "graph",
`casmi.e2s.graphs.READING`): a store of another reading, or built before the record (on canonical tautomers),
is refused.

A water loss is not localised: an alternative that is a fragment less water still lists every atom of the
fragment, the lost oxygen among them.

Store layout (`MembershipStore`; every array a .npy to memory-map), molecules by corpus mol id, spectra of one
molecule adjacent ("slots"):
  mol_status (M,) int8             0 ok, 1 fragments truncated to fewer cuts, 2 no fragments (unusable molecule)
  atom_off (M+1,), atom_element, atom_hs (A,) int8
  frag_off (M+1,), frag_mask (F, 2) uint64, frag_cuts (F,) uint8    only the fragments some peak matched
  slot_of_spec (S,) int32          a spectrum's slot; -1 without targets (adduct outside the forward model's, or
                                   its molecule unusable)
  spec_id, spec_mol (slots,) int32      the slot's spectrum (its row of the spectrum store, as the splits index
                                   spectra; not the corpus's `spec_id` column) and molecule
  row_off (slots+1,)               a slot's explained peaks ("rows")
  row_peak (R,) uint16             index of the peak among the spectrum's stored peaks (`SpectrumStore.peaks`)
  row_matches (R,) uint16          its matching fragments; more than its stored alternatives where capped
  alt_off (R+1,)                   a row's stored alternatives, best first (fewest cuts + |shift| + losses, then
                                   mass error; equally good ones in enumeration order)
  alt_frag (N,) uint16             index among the molecule's stored fragments
  alt_item (N,) uint8              the forward model's item (`item_fields`)
  alt_error (N,) int8              mass error over the tolerance, in 1/127

    python -m casmi.e2s.membership build --out data/e2s/membership/corpus      # chunked, resumable
    python -m casmi.e2s.membership coverage --store data/e2s/membership/corpus
    python -m casmi.e2s.membership candidates / discriminate                   # the network-free signal test
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl
from numba import njit, prange
from rdkit import Chem

from casmi.chem import adduct_carrier, formula_mass, parse_adduct
from casmi.e2s import graphs
from casmi.forward.data import (
    I_H,
    I_O,
    ITEMS,
    MATCH_ABS,
    MATCH_PPM,
    N_CARRIER,
    N_LOSS,
    item_table,
    match_peaks,
)
from casmi.fragments import fragment, mol_graph
from casmi.molstore import MAX_FRAGMENTS, MAX_K, unique_formulas
from casmi.usage import Scope, Workers, process

ROOT = Path(__file__).resolve().parents[3]
STORE = ROOT / "data/e2s/membership/corpus"
SCRATCH = ROOT / "data/tmp/e2s_20261109/membership"
SPLITS = ROOT / "data/splits"
MAX_ALTERNATIVES = 64
H_OFFSET = 3  # item hydrogen shift = index - H_OFFSET (`casmi.forward.data.H_SHIFTS`)


def graph_mol(smiles: str) -> Chem.Mol | None:
    """The molecule whose atoms index the targets: E2S's graph of the SMILES (`casmi.e2s.graphs.graph_mol`: as
    drawn, stereo removed, atoms in parse order). None where E2S has no graph (unparsable, unsupported element,
    more than `casmi.e2s.graphs.MAX_ATOMS` heavy atoms), so no targets either."""
    mol = graphs.graph_mol(smiles)
    return None if isinstance(mol, str) else mol


class FragmentTable(NamedTuple):
    """A molecule's fragments ready for matching: atom masks and cuts per fragment, the fragments of each
    unique formula (`by_formula[formula_start[u] : formula_start[u + 1]]`), and per formula its mass, hydrogens
    and oxygens with the mass order `match_peaks` searches. `status` as `casmi.molstore.MolRecord`'s."""

    status: int
    element: np.ndarray
    hs: np.ndarray
    masks: np.ndarray
    cuts: np.ndarray
    by_formula: np.ndarray
    formula_start: np.ndarray
    mass: np.ndarray
    hydrogens: np.ndarray
    oxygens: np.ndarray
    order: np.ndarray

    @property
    def n_atoms(self) -> int:
        return len(self.element)

    @classmethod
    def of(cls, mol: Chem.Mol | None, max_k: int = MAX_K, max_fragments: int = MAX_FRAGMENTS) -> FragmentTable | None:
        """The table of a molecule, by the steps of `casmi.molstore.process_smiles` (fewer cuts when there are
        more than `max_fragments`); None for a molecule without a fragment graph."""
        graph = None if mol is None else mol_graph(mol)
        if graph is None:
            return None
        status = 0
        frags = fragment(graph, max_k, max_fragments)
        if frags.overflowed:
            frags, status = fragment(graph, max_k - 1, max_fragments), 1
            if frags.overflowed:
                return None
        formulas, inverse = unique_formulas(frags.formulas)
        return cls.build(status, graph.elements, graph.hydrogens, np.stack([frags.lo, frags.hi], 1), frags.n_cuts,
                         inverse.ravel(), formulas.astype(np.int64), frags.masses[np.unique(inverse, return_index=True)[1]])

    @classmethod
    def from_store(cls, store, i: int) -> FragmentTable | None:
        """Molecule i of a `casmi.molstore.MolStore` (its as-stored graph)."""
        if store.status[i] == 2:
            return None
        lo, hi, cuts, _, formula = store.fragments(i)
        formulas, mass = store.formula_table(i)
        atoms = store.atoms(i)
        return cls.build(int(store.status[i]), atoms[:, 0], atoms[:, 2], np.stack([lo, hi], 1), cuts, formula,
                         formulas.astype(np.int64), mass)

    @classmethod
    def build(cls, status, element, hs, masks, cuts, formula, formulas, mass) -> FragmentTable:
        by_formula = np.argsort(formula, kind="stable")
        start = np.searchsorted(formula[by_formula], np.arange(len(formulas) + 1))
        mass = np.ascontiguousarray(mass, np.float64)
        return cls(status, np.asarray(element, np.int8), np.asarray(hs, np.int8), np.ascontiguousarray(masks, np.uint64),
                   np.asarray(cuts, np.uint8), by_formula.astype(np.int64), start.astype(np.int64), mass,
                   np.ascontiguousarray(formulas[:, I_H]), np.ascontiguousarray(formulas[:, I_O]),
                   np.argsort(mass, kind="stable"))


class Ion(NamedTuple):
    """What the forward model's item table needs of an adduct: charge (+-1), the neutral mass of its own
    carrier (NaN for plain (de)protonation) and the carrier's hydrogens."""

    charge: int
    carrier_mass: float
    carrier_h: int

    @classmethod
    def of(cls, adduct: str) -> Ion | None:
        """None for an adduct the forward model does not match (unparsable, multimer, multiply charged)."""
        parsed = parse_adduct(adduct)
        if parsed is None or parsed.n_mol != 1 or abs(parsed.charge) != 1:
            return None
        _, carrier = adduct_carrier(adduct)
        if carrier is None:
            return cls(parsed.charge, np.nan, 0)
        return cls(parsed.charge, formula_mass(carrier), carrier.get("H", 0))


def item_fields(item: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hydrogen shift, water losses, carrier: 0 (de)protonation, 1 the adduct's own) of forward item indices."""
    item = np.asarray(item, np.int64)
    return item // (N_LOSS * N_CARRIER) - H_OFFSET, item // N_CARRIER % N_LOSS, item % N_CARRIER


@njit(cache=True)
def _alternatives(pk, item, err, mz, tol_ppm, tol_abs, formula_start, by_formula, cuts, cap):
    """Matches (peak, flat item, error; grouped by ascending peak, as `match_peaks` returns them) as alternatives:
    per explained peak its index, the number of matching fragments and the best of them, best first (cuts +
    |shift| + losses, then |error| in the stored 1/127 of the tolerance; equally good ones in enumeration order).
    More than `cap` are cut after the class of those as good as the cap-th, so that the kept set depends on the
    molecule and not on the order its atoms or fragments come in. A fragment several of whose formula's items
    match is listed once, under its best item."""
    U = len(formula_start) - 1
    stamp = np.full(U, -1, np.int64)
    best_item = np.zeros(U, np.int64)
    best_pen = np.zeros(U, np.int64)
    best_err = np.zeros(U, np.float64)
    touched = np.empty(U, np.int64)
    size = max(len(pk), 16)
    row_peak = np.empty(size, np.int64)
    row_matches = np.empty(size, np.int64)
    row_alt = np.empty(size, np.int64)
    acap = 4 * size
    alt_frag = np.empty(acap, np.int64)
    alt_item = np.empty(acap, np.int64)
    alt_err = np.empty(acap, np.float64)
    rows = n = 0
    a = 0
    while a < len(pk):
        p = pk[a]
        b = a
        nt = 0
        while b < len(pk) and pk[b] == p:
            u, j = item[b] // ITEMS, item[b] % ITEMS
            pen = abs(j // (N_LOSS * N_CARRIER) - H_OFFSET) + j // N_CARRIER % N_LOSS
            e = abs(err[b])
            if stamp[u] != p:
                stamp[u] = p
                touched[nt] = u
                nt += 1
                best_item[u], best_pen[u], best_err[u] = j, pen, err[b]
            elif pen < best_pen[u] or (pen == best_pen[u] and e < abs(best_err[u])):
                best_item[u], best_pen[u], best_err[u] = j, pen, err[b]
            b += 1
        a = b
        total = 0
        for t in range(nt):
            total += formula_start[touched[t] + 1] - formula_start[touched[t]]
        if total == 0:
            continue
        tol = max(tol_ppm * 1e-6 * mz[p], tol_abs)
        frag = np.empty(total, np.int64)
        key = np.empty(total, np.int64)
        src = np.empty(total, np.int64)
        k = 0
        for t in range(nt):
            u = touched[t]
            for x in range(formula_start[u], formula_start[u + 1]):
                f = by_formula[x]
                frag[k], src[k] = f, u
                key[k] = 128 * (cuts[f] + best_pen[u]) + np.int64(np.rint(127 * min(abs(best_err[u]) / tol, 1.0)))
                k += 1
        # Enumeration order breaks ties: sort by fragment first, then stably by the key.
        first = np.argsort(frag, kind="mergesort")
        order = first[np.argsort(key[first], kind="mergesort")]
        keep = min(total, cap)
        while keep < total and key[order[keep]] == key[order[keep - 1]]:
            keep += 1
        if n + keep > acap:
            acap = max(2 * acap, n + keep)
            alt_frag = np.concatenate((alt_frag[:n], np.empty(acap - n, np.int64)))
            alt_item = np.concatenate((alt_item[:n], np.empty(acap - n, np.int64)))
            alt_err = np.concatenate((alt_err[:n], np.empty(acap - n, np.float64)))
        for t in range(keep):
            x = order[t]
            alt_frag[n], alt_item[n], alt_err[n] = frag[x], best_item[src[x]], best_err[src[x]] / tol
            n += 1
        row_peak[rows], row_matches[rows], row_alt[rows] = p, total, keep
        rows += 1
    return row_peak[:rows], row_matches[:rows], row_alt[:rows], alt_frag[:n], alt_item[:n], alt_err[:n]


@njit(cache=True)
def _soft(alt_off, masks, weights, n_atoms, out):
    """out[r, a] = weighted share of row r's alternatives (masks (n, 2) uint64) that hold atom a."""
    one = np.uint64(1)
    for r in range(len(alt_off) - 1):
        total = 0.0
        for x in range(alt_off[r], alt_off[r + 1]):
            w = weights[x]
            total += w
            for a in range(n_atoms):
                if (masks[x, a >> 6] >> np.uint64(a & 63)) & one:
                    out[r, a] += w
        if total > 0:
            for a in range(n_atoms):
                out[r, a] /= total


@dataclass(frozen=True)
class Alternatives:
    """A spectrum's explained peaks against one molecule. Row r is peak `peak[r]`, matched by `matches[r]`
    fragments, of which the best are alternatives `off[r] : off[r + 1]`: atom mask words `masks`, `cuts`, the
    forward `item` (`item_fields`) and the mass `error` (peak - ion) over the tolerance (-1..1)."""

    n_peaks: int
    n_atoms: int
    peak: np.ndarray
    matches: np.ndarray
    off: np.ndarray
    masks: np.ndarray
    cuts: np.ndarray
    item: np.ndarray
    error: np.ndarray

    def atoms(self) -> np.ndarray:
        """(alternatives, n_atoms) bool: the atoms of each alternative."""
        bits = np.unpackbits(np.ascontiguousarray(self.masks).view(np.uint8), axis=-1, bitorder="little")
        return bits[:, : self.n_atoms].astype(bool)

    @property
    def capped(self) -> np.ndarray:
        """(rows,) bool: the peaks whose alternatives are the best of more matching fragments."""
        return np.diff(self.off) < self.matches

    def penalty(self) -> np.ndarray:
        """Cuts + |hydrogen shift| + water losses of each alternative: what they are ordered by."""
        shift, loss, _ = item_fields(self.item)
        return self.cuts.astype(np.int64) + np.abs(shift) + loss

    def soft(self, weights: np.ndarray | None = None) -> np.ndarray:
        """(rows, n_atoms) float32: per explained peak, the share of its alternatives (weighted by `weights`,
        one per alternative; uniform when None) that hold each atom."""
        out = np.zeros((len(self.peak), self.n_atoms), np.float64)
        w = np.ones(len(self.item)) if weights is None else np.ascontiguousarray(weights, np.float64)
        assert len(w) == len(self.item)
        _soft(self.off, np.ascontiguousarray(self.masks), w, self.n_atoms, out)
        return out.astype(np.float32)

    def targets(self, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """((n_peaks, n_atoms) float32 soft targets, (n_peaks,) bool explained): rows of unexplained peaks are
        zero and must be masked."""
        targets = np.zeros((self.n_peaks, self.n_atoms), np.float32)
        explained = np.zeros(self.n_peaks, bool)
        targets[self.peak] = self.soft(weights)
        explained[self.peak] = True
        return targets, explained


def fragment_rows(alts: Alternatives, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Each alternative's row in another fragment table of the same molecule and atom order, given as its mask
    words (`MolStore.fragments(i)[:2]`), by atom mask; -1 for one the table lacks. How per-fragment values of a
    store (a forward model's fragment posterior, say) become the `weights` of `Alternatives.soft`."""
    table = np.stack([lo, hi], 1).astype(np.uint64)
    _, inverse = np.unique(np.concatenate([table, alts.masks]), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    rows = np.full(inverse.max(initial=-1) + 1, -1, np.int64)
    rows[inverse[: len(table)]] = np.arange(len(table))
    return rows[inverse[len(table) :]]


def match(mz: np.ndarray, precursor_mz: float, ion: Ion, table: FragmentTable, *, tol_ppm: float = MATCH_PPM,
          tol_abs: float = MATCH_ABS, max_alternatives: int = MAX_ALTERNATIVES) -> tuple[Alternatives, np.ndarray]:
    """The alternatives of every peak `mz` of a spectrum of precursor m/z `precursor_mz` and ion type `ion`
    against a molecule's fragments, by the forward model's matcher (`casmi.forward.data.Collator.match`), and
    each alternative's fragment index in `table`."""
    mz = np.ascontiguousarray(mz, np.float64)
    item_mz, valid = item_table(table.mass, table.hydrogens, table.oxygens, ion.charge, float(ion.carrier_mass),
                                int(ion.carrier_h), N_LOSS - 1)
    # A fragment ion cannot be heavier than its precursor (H-shifted items can be, nominally).
    valid &= item_mz <= precursor_mz + max(tol_ppm * 1e-6 * precursor_mz, tol_abs)
    pk, item, err = match_peaks(item_mz, valid, table.mass, table.order, mz, tol_ppm, tol_abs)
    peak, matches, kept, frag, item, error = _alternatives(pk, item, err, mz, tol_ppm, tol_abs, table.formula_start,
                                                           table.by_formula, table.cuts, max_alternatives)
    return Alternatives(len(mz), table.n_atoms, peak, matches, np.r_[0, np.cumsum(kept)], table.masks[frag],
                        table.cuts[frag], item.astype(np.uint8), error.astype(np.float32)), frag


def alternatives(mz: np.ndarray, precursor_mz: float, adduct: str, mol: str | Chem.Mol | FragmentTable,
                 **matching: Any) -> Alternatives:
    """`match` for an adduct name and a molecule given as SMILES (its `graph_mol`), RDKit molecule (as it is)
    or fragment table. Raises ValueError for an adduct or molecule without targets."""
    ion = Ion.of(adduct)
    if ion is None:
        raise ValueError(f"adduct {adduct!r} is not a singly charged single-molecule ion")
    if not isinstance(mol, FragmentTable):
        mol = FragmentTable.of(graph_mol(mol) if isinstance(mol, str) else mol)
    if mol is None:
        raise ValueError("the molecule has no fragment graph (unparsable, unsupported element or too large)")
    return match(mz, precursor_mz, ion, mol, **matching)[0]


def membership_targets(mz: np.ndarray, precursor_mz: float, adduct: str, mol: str | Chem.Mol | FragmentTable, *,
                       weights=None, **matching: Any) -> tuple[np.ndarray, np.ndarray]:
    """((n_peaks, n_atoms) float32, (n_peaks,) bool explained): for each peak and each heavy atom of the molecule
    (in `graph_mol` order), the share of the peak's alternatives that hold the atom; unexplained peaks are zero
    rows to mask. `weights` maps the `Alternatives` to one weight per alternative (None: uniform), e.g. a forward
    model's likelihood of each."""
    alts = alternatives(mz, precursor_mz, adduct, mol, **matching)
    return alts.targets(None if weights is None else weights(alts))


# --- split hygiene ------------------------------------------------------------------------------------

def training_mask(spec_mol: np.ndarray, splits: Path = SPLITS, structures: Path | None = None
                  ) -> tuple[np.ndarray, dict[str, Any]]:
    """(spectra usable as training targets, the split binding a checkpoint trained on them records).

    What `casmi.inverse.train` and `casmi.forward.train` keep from training: the spectra of the split's held-out
    structures (`train_excluded_mols.npy`: C2/C3 query and validation structures) and its withheld spectra
    (`train_excluded_spectra.npy`: C1 query spectra and their mirrors); and, beyond those files, the spectra of
    any other corpus structure with a held-out structure's metric key. The binding is `casmi.holdout`'s for a
    trainer without negatives: a checkpoint must carry it for `require_kept_from` to pass it on."""
    from casmi.holdout import STRUCTURES, split_binding

    structures = STRUCTURES if structures is None else structures
    held_out = np.load(splits / "train_excluded_mols.npy")
    keys = pl.read_parquet(structures, columns=["key"])["key"]
    same_key = keys.is_in(keys.gather(held_out).drop_nulls().implode()).fill_null(False).to_numpy()
    same_key[held_out] = True
    mask = ~same_key[spec_mol]
    mask[np.load(splits / "train_excluded_spectra.npy")] = False
    mask[np.load(splits / "val_spectra.npy")] = False  # spectra of held-out structures already; explicit
    return mask, split_binding(splits, negatives=False, structures=structures)


# --- the store ----------------------------------------------------------------------------------------

ARRAYS = {  # name: (dtype, trailing shape, the count that sizes it)
    "mol_status": (np.int8, (), "mols"), "atom_element": (np.int8, (), "atoms"), "atom_hs": (np.int8, (), "atoms"),
    "frag_mask": (np.uint64, (2,), "frags"), "frag_cuts": (np.uint8, (), "frags"),
    "spec_id": (np.int32, (), "slots"), "spec_mol": (np.int32, (), "slots"),
    "row_peak": (np.uint16, (), "rows"), "row_matches": (np.uint16, (), "rows"),
    "alt_frag": (np.uint16, (), "alts"), "alt_item": (np.uint8, (), "alts"), "alt_error": (np.int8, (), "alts"),
}
LENGTHS = {"mol_atoms": "atom_off", "mol_frags": "frag_off", "slot_rows": "row_off", "row_alts": "alt_off"}
COUNTS = ("mols", "atoms", "frags", "slots", "rows", "alts")


class MembershipStore:
    """Read-only view of a built store (see the module docstring), memory-mapped.

        store = MembershipStore.open(path)
        targets, mask = store.get(spectrum_id)          # (n_peaks, n_atoms) float32, (n_peaks,) bool
        alts = store.alternatives(spectrum_id)          # the multiple-instance label
        train, binding = store.training_mask()          # spectra a trainer may read targets of
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        graphs.check_reading(self.meta.get("graph"), f"the membership store at {self.path}")
        names = (*ARRAYS, *LENGTHS.values(), "slot_of_spec", "n_peaks")
        for name in names:  # plain views of the maps (`casmi.molstore.MolStore`)
            setattr(self, name, np.asarray(np.load(self.path / f"{name}.npy", mmap_mode="r")))

    @classmethod
    def open(cls, path: Path = STORE) -> MembershipStore:
        return cls(path)

    def __len__(self) -> int:
        return len(self.slot_of_spec)

    @property
    def covered(self) -> np.ndarray:
        """(spectra,) bool: the spectra with targets."""
        return self.slot_of_spec >= 0

    def atoms(self, mol: int) -> tuple[np.ndarray, np.ndarray]:
        """(element index, hydrogens) per heavy atom of the graph molecule `mol`'s targets were computed on."""
        s = slice(self.atom_off[mol], self.atom_off[mol + 1])
        return self.atom_element[s], self.atom_hs[s]

    def check_graphs(self, mols: np.ndarray, element: np.ndarray, hs: np.ndarray, atoms: np.ndarray) -> None:
        """Raise unless the padded tensors of `casmi.e2s.graphs.Graphs.dense` (element, hs (len(mols), n_max) and
        atom counts) are the graphs the targets of molecules `mols` were computed on."""
        for k, mol in enumerate(np.asarray(mols).tolist()):
            e, h = self.atoms(mol)
            n = int(atoms[k])
            if n != len(e) or (element[k, :n] != e).any() or (hs[k, :n] != h).any():
                raise ValueError(f"molecule {mol}: the tensors are not the graph its membership targets index")

    def alternatives(self, spectrum_id: int) -> Alternatives | None:
        """A spectrum's explained peaks and their alternatives; None for a spectrum without targets."""
        slot = int(self.slot_of_spec[spectrum_id])
        if slot < 0:
            return None
        mol = int(self.spec_mol[slot])
        r0, r1 = self.row_off[slot], self.row_off[slot + 1]
        off = self.alt_off[r0 : r1 + 1]
        a = slice(off[0], off[-1])
        frag = self.frag_off[mol] + self.alt_frag[a].astype(np.int64)
        return Alternatives(int(self.n_peaks[spectrum_id]), int(self.atom_off[mol + 1] - self.atom_off[mol]),
                            self.row_peak[r0:r1].astype(np.int64), self.row_matches[r0:r1], off - off[0],
                            self.frag_mask[frag], self.frag_cuts[frag], self.alt_item[a],
                            self.alt_error[a].astype(np.float32) / 127)

    def get(self, spectrum_id: int, peaks: np.ndarray | None = None, weights=None) -> tuple[np.ndarray, np.ndarray] | None:
        """((n_peaks, n_atoms) float32 targets, (n_peaks,) bool mask) of a spectrum, peaks in the order of
        `SpectrumStore.peaks` (or the subset `peaks` of them, in that order), atoms in `graph_mol` order;
        `weights` as `membership_targets`. Masked-out rows are zero. None for a spectrum without targets."""
        alts = self.alternatives(spectrum_id)
        if alts is None:
            return None
        targets, mask = alts.targets(None if weights is None else weights(alts))
        return (targets, mask) if peaks is None else (targets[peaks], mask[peaks])

    def training_mask(self, splits: Path = SPLITS) -> tuple[np.ndarray, dict[str, Any]]:
        """`training_mask` of the store's spectra that have targets, and the split binding."""
        spec_mol = pl.read_parquet(ROOT / self.meta["spectra"] / "meta.parquet", columns=["mol_id"])["mol_id"].to_numpy()
        mask, binding = training_mask(spec_mol, splits, ROOT / self.meta["structures"])
        return mask & self.covered, binding


# --- building -----------------------------------------------------------------------------------------

_WORK: dict[str, Any] = {}


def _init_worker(spectra_path: str, cfg: dict) -> None:
    from casmi.spectra import SpectrumStore

    sp = SpectrumStore(Path(spectra_path))
    _WORK.update(spectra=sp, cfg=cfg, ions=[Ion.of(n) for n in sp.adducts.names])


def _top_peaks(intensity: np.ndarray, max_peaks: int) -> np.ndarray | None:
    """Indices of the `max_peaks` strongest peaks in peak order, as `casmi.forward.data.Collator.peaks` keeps
    them, but for equal intensities at the cut: the earlier peaks here (as `_coverage`), any there. None: all."""
    if not max_peaks or len(intensity) <= max_peaks:
        return None
    return np.sort(np.argsort(-intensity, kind="stable")[:max_peaks])


def _chunk(task: tuple[int, Path, np.ndarray, list[str], list[np.ndarray]]) -> tuple[dict[str, int], dict]:
    """One chunk of molecules (ids, SMILES, each one's spectra) to `path`, atomically; its counts and the
    worker's usage so far (`casmi.usage.process`)."""
    index, path, mol_ids, smiles, spectra_of = task
    sp, cfg, ions = _WORK["spectra"], _WORK["cfg"], _WORK["ions"]
    out: dict[str, list] = {name: [] for name in (*ARRAYS, *LENGTHS)}
    for mol_id, smi, specs in zip(mol_ids.tolist(), smiles, spectra_of, strict=True):
        table = FragmentTable.of(graph_mol(smi))
        out["mol_status"].append(2 if table is None else table.status)
        if table is None:
            out["mol_atoms"].append(0)
            out["mol_frags"].append(0)
            continue
        out["mol_atoms"].append(table.n_atoms)
        out["atom_element"].append(table.element)
        out["atom_hs"].append(table.hs)
        used: list[np.ndarray] = []
        first_alt = len(out["alt_frag"])
        for s in specs.tolist():
            ion = ions[sp.adduct_id[s]] if sp.adduct_id[s] >= 0 else None
            if ion is None:
                continue
            mz, intensity = sp.peaks(s)
            keep = _top_peaks(intensity, cfg["max_peaks"])
            alts, frag = match(mz if keep is None else mz[keep], float(sp.precursor_mz[s]), ion, table,
                               tol_ppm=cfg["tol_ppm"], tol_abs=cfg["tol_abs"], max_alternatives=cfg["max_alternatives"])
            out["spec_id"].append(s)
            out["spec_mol"].append(mol_id)
            out["slot_rows"].append(len(alts.peak))
            out["row_peak"].append(alts.peak if keep is None else keep[alts.peak])
            out["row_matches"].append(np.minimum(alts.matches, np.iinfo(np.uint16).max))
            out["row_alts"].append(np.diff(alts.off))
            out["alt_frag"].append(frag)
            out["alt_item"].append(alts.item)
            out["alt_error"].append(np.rint(np.clip(alts.error, -1, 1) * 127))
            used.append(frag)
        # Keep only the fragments some peak matched, renumbered within the molecule.
        kept = np.unique(np.concatenate(used)) if used else np.zeros(0, np.int64)
        for k in range(first_alt, len(out["alt_frag"])):
            out["alt_frag"][k] = np.searchsorted(kept, out["alt_frag"][k])
        out["mol_frags"].append(len(kept))
        out["frag_mask"].append(table.masks[kept])
        out["frag_cuts"].append(table.cuts[kept])
    arrays = {}
    for name, (dtype, shape, _) in ARRAYS.items():
        parts = [np.asarray(x).reshape(-1, *shape) for x in out[name]]
        arrays[name] = np.concatenate(parts).astype(dtype) if parts else np.zeros((0, *shape), dtype)
    for name in LENGTHS:
        parts = [np.atleast_1d(x) for x in out[name]]
        arrays[name] = np.concatenate(parts).astype(np.int64) if parts else np.zeros(0, np.int64)
    counts = {c: int(len(arrays[next(n for n, spec in ARRAYS.items() if spec[2] == c)])) for c in COUNTS}
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, counts=np.array([counts[c] for c in COUNTS], np.int64), **arrays)
    os.replace(tmp, path)
    return counts, process()


def _recorded(path: Path) -> str:
    """A path as the store's meta records it: relative to the repository where it is inside it."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _usage(scope: Scope, workers: Workers | None = None) -> dict:
    """What a stage used (`casmi.usage`): this process, its pool's workers by their own readings, and the job's
    cgroup (workers included; its memory peak counts page cache, its anonymous peak does not)."""
    return {"main": process(), "workers": None if workers is None else workers.report(), "scope": scope.report()}


def build(args) -> None:
    """Chunks of molecules in parallel, each written once (a rerun computes only the missing ones), then
    `merge`. `--limit` builds a prefix of the molecules (a sample store with the same layout)."""
    start = time.monotonic()
    out: Path = args.out
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    cfg = {"graph": graphs.READING, "max_peaks": args.max_peaks, "tol_ppm": args.tol_ppm, "tol_abs": args.tol_abs,
           "max_alternatives": args.max_alternatives, "spectra": _recorded(args.spectra),
           "structures": _recorded(args.structures), "limit": args.limit, "chunk_mols": args.chunk_mols}
    cfg_path = out / "chunks" / "config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != cfg:
        raise SystemExit(f"{out} holds chunks of another configuration; build into a new directory")
    cfg_path.write_text(json.dumps(cfg))
    structures = pl.read_parquet(args.structures, columns=["mol_id", "smiles"])
    assert (structures["mol_id"].to_numpy() == np.arange(structures.height)).all()
    spec_mol = pl.read_parquet(args.spectra / "meta.parquet", columns=["mol_id"])["mol_id"].to_numpy().astype(np.int64)
    n_mols = structures.height if not args.limit else min(args.limit, structures.height)
    order = np.argsort(spec_mol, kind="stable")
    bounds = np.searchsorted(spec_mol[order], np.arange(n_mols + 1))
    smiles = structures["smiles"].to_list()
    tasks = []
    for index, lo in enumerate(range(0, n_mols, args.chunk_mols)):
        hi = min(lo + args.chunk_mols, n_mols)
        path = out / "chunks" / f"chunk_{index:05d}.npz"
        if not path.exists():
            tasks.append((index, path, np.arange(lo, hi), smiles[lo:hi],
                          [order[bounds[m] : bounds[m + 1]] for m in range(lo, hi)]))
    n_chunks = -(-n_mols // args.chunk_mols)
    print(json.dumps({"chunks": n_chunks, "todo": len(tasks), "workers": args.workers}), flush=True)
    done, workers, scope = 0, Workers(), Scope()
    with mp.get_context("forkserver").Pool(args.workers, _init_worker, (str(args.spectra), cfg)) as pool:
        for _, reading in pool.imap_unordered(_chunk, tasks):
            workers.add(reading)
            done += 1
            if done % 20 == 0 or done == len(tasks):
                print(json.dumps({"done": done, "of": len(tasks), "seconds": round(time.monotonic() - start, 1)}),
                      flush=True)
    seconds = time.monotonic() - start
    merge(out, n_chunks, len(spec_mol), cfg, {"build_seconds": round(seconds, 1), "computed_chunks": len(tasks),
                                              "workers": args.workers, "usage": _usage(scope, workers)})


def merge(out: Path, n_chunks: int, n_spectra: int, cfg: dict, timing: dict) -> None:
    """Concatenates the chunks into the store's arrays, streaming into memory maps sized from the chunks' counts."""
    paths = [out / "chunks" / f"chunk_{i:05d}.npz" for i in range(n_chunks)]
    totals = dict(zip(COUNTS, np.sum([np.load(p)["counts"] for p in paths], 0).tolist(), strict=True))
    maps = {name: np.lib.format.open_memmap(out / f"{name}.npy", "w+", dtype, (totals[count], *shape))
            for name, (dtype, shape, count) in ARRAYS.items()}
    sized = {"mol_atoms": "mols", "mol_frags": "mols", "slot_rows": "slots", "row_alts": "rows"}
    offs = {name: np.lib.format.open_memmap(out / f"{LENGTHS[name]}.npy", "w+", np.int64, (totals[count] + 1,))
            for name, count in sized.items()}
    at = dict.fromkeys(COUNTS, 0)
    running = dict.fromkeys(LENGTHS, 0)
    for path in paths:
        with np.load(path) as z:
            for name, (_, _, count) in ARRAYS.items():
                a = z[name]
                maps[name][at[count] : at[count] + len(a)] = a
            for name, count in sized.items():
                lengths = z[name]
                offs[name][at[count] + 1 : at[count] + 1 + len(lengths)] = running[name] + np.cumsum(lengths)
                running[name] += int(lengths.sum())
            for count, n in zip(COUNTS, z["counts"].tolist(), strict=True):
                at[count] += n
    assert at == totals and all(running[n] == totals[c] for n, c in
                                (("mol_atoms", "atoms"), ("mol_frags", "frags"), ("slot_rows", "rows"), ("row_alts", "alts")))
    slot_of_spec = np.full(n_spectra, -1, np.int32)
    slot_of_spec[maps["spec_id"]] = np.arange(totals["slots"], dtype=np.int32)
    np.save(out / "slot_of_spec.npy", slot_of_spec)
    peak_off = np.load(ROOT / cfg["spectra"] / "peak_off.npy")
    np.save(out / "n_peaks.npy", np.diff(peak_off).astype(np.int32))
    for m in (*maps.values(), *offs.values()):
        m.flush()
    nbytes = {p.name: p.stat().st_size for p in sorted(out.glob("*.npy"))}
    meta = cfg | {"counts": totals, "spectra_total": n_spectra, "bytes": nbytes, "total_bytes": sum(nbytes.values()),
                  "items": ITEMS, "atom_order": "casmi.e2s.graphs.graph_mol(smiles)"} | timing
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("counts", "total_bytes", *timing)}), flush=True)


# --- coverage -----------------------------------------------------------------------------------------

STATS = ("n_peaks", "explained", "intensity", "intensity_explained", "matches", "stored", "entropy", "membership",
         "unique", "whole", "top_peaks", "top_explained", "top_intensity", "top_intensity_explained")


@njit(cache=True)
def _entropy_bits(p):
    return 0.0 if p <= 0.0 or p >= 1.0 else -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


@njit(parallel=True, cache=True)
def _coverage(spec_id, spec_mol, row_off, row_peak, row_matches, alt_off, alt_frag, frag_off, frag_mask, atom_off,
              peak_off, intensity, top, out):
    """Per slot, the sums `STATS`: peaks and intensity, explained peaks and intensity (also among the `top`
    strongest peaks), matches and stored alternatives, and over explained peaks the mean per-atom binary entropy
    (bits) and mean membership of the uniform soft target, the peaks with one alternative and those whose
    target is every atom."""
    one = np.uint64(1)
    for slot in prange(len(spec_id)):
        s, mol = spec_id[slot], spec_mol[slot]
        n_atoms = atom_off[mol + 1] - atom_off[mol]
        it = intensity[peak_off[s] : peak_off[s + 1]]
        n = len(it)
        in_top = np.ones(n, np.bool_)
        if n > top:
            in_top[:] = False
            in_top[np.argsort(-it, kind="mergesort")[:top]] = True
        acc = np.zeros(len(STATS))
        acc[0] = n
        for p in range(n):
            acc[2] += it[p]
            if in_top[p]:
                acc[10] += 1
                acc[12] += it[p]
        share = np.zeros(n_atoms)
        for r in range(row_off[slot], row_off[slot + 1]):
            p = row_peak[r]
            k = alt_off[r + 1] - alt_off[r]
            share[:] = 0
            for x in range(alt_off[r], alt_off[r + 1]):
                f = frag_off[mol] + alt_frag[x]
                for a in range(n_atoms):
                    if (frag_mask[f, a >> 6] >> np.uint64(a & 63)) & one:
                        share[a] += 1
            h = m = 0.0
            for a in range(n_atoms):
                h += _entropy_bits(share[a] / k)
                m += share[a] / k
            acc[1] += 1
            acc[3] += it[p]
            acc[4] += row_matches[r]
            acc[5] += k
            acc[6] += h / n_atoms
            acc[7] += m / n_atoms
            acc[8] += row_matches[r] == 1
            acc[9] += m == n_atoms
            if in_top[p]:
                acc[11] += 1
                acc[13] += it[p]
        out[slot] = acc


def coverage_table(store: MembershipStore, threads: int = 16) -> pl.DataFrame:
    """Per covered spectrum, the sums of `_coverage` with its library, adduct, resolution and query pool."""
    import numba

    from casmi.spectra import SpectrumStore

    numba.set_num_threads(threads)
    sp = SpectrumStore(ROOT / store.meta["spectra"])
    out = np.zeros((len(store.spec_id), len(STATS)))
    _coverage(store.spec_id, store.spec_mol, store.row_off, store.row_peak, store.row_matches, store.alt_off,
              store.alt_frag, store.frag_off, store.frag_mask, store.atom_off, sp.peak_off, sp.intensity, 128, out)
    table = pl.DataFrame({"spec_id": store.spec_id} | {name: out[:, j] for j, name in enumerate(STATS)})
    # A spectrum's id here is its row of the spectrum store (what the splits index), not the corpus's `spec_id`.
    meta = sp.meta.select("lib", "adduct", "high_res", "mode").with_row_index("spec_id")
    return table.join(meta.with_columns(pl.col("spec_id").cast(pl.Int32)), on="spec_id", maintain_order="left")


def coverage(args) -> None:
    start, scope = time.monotonic(), Scope()
    store = MembershipStore.open(args.store)
    table = coverage_table(store, args.threads)
    table.write_parquet(args.out / "coverage_spectra.parquet")
    train, _ = store.training_mask()
    queries = pl.read_parquet(SPLITS / "queries.parquet", columns=["pool", "spectra"]).explode("spectra", empty_as_null=True).select(
        pl.col("spectra").cast(pl.Int32).alias("spec_id"), pl.col("pool").alias("query_pool"))
    queries = queries.drop_nulls().unique("spec_id", keep="first", maintain_order=True)
    table = table.with_columns(train=pl.Series(train[table["spec_id"].to_numpy()])).join(
        queries, on="spec_id", how="left", maintain_order="left")

    def summary(by: list[str]) -> list[dict]:
        e = pl.col("explained").sum()
        return table.group_by(by).agg(
            spectra=pl.len(),
            peaks_explained=e / pl.col("n_peaks").sum(),
            intensity_explained=(pl.col("intensity_explained") / pl.col("intensity")).mean(),
            top128_peaks_explained=pl.col("top_explained").sum() / pl.col("top_peaks").sum(),
            top128_intensity_explained=(pl.col("top_intensity_explained") / pl.col("top_intensity")).mean(),
            matches_per_explained=pl.col("matches").sum() / e, stored_per_explained=pl.col("stored").sum() / e,
            entropy_bits=pl.col("entropy").sum() / e, membership=pl.col("membership").sum() / e,
            unique=pl.col("unique").sum() / e, whole=pl.col("whole").sum() / e,
        ).sort("spectra", descending=True).to_dicts()

    table = table.with_columns(all=pl.lit("all"))
    report = {"spectra": len(store), "covered": int(store.covered.sum()), "train_targets": int(train.sum()),
              "mol_status": np.bincount(store.mol_status, minlength=3).tolist(),
              "by": {name: summary(by) for name, by in (("all", ["all"]), ("lib", ["lib"]), ("adduct", ["adduct"]),
                                                       ("high_res", ["high_res"]), ("query_pool", ["query_pool"]),
                                                       ("train", ["train"]))},
              "seconds": round(time.monotonic() - start, 1), "usage": _usage(scope)}
    (args.out / "coverage.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["by"]["all"]), flush=True)


# --- candidate statistics (no network) ------------------------------------------------------------------

CANDIDATE_STATS = ("expl_intensity", "expl_weight", "expl_peaks", "unique_peaks", "unique_best_peaks", "entropy",
                   "unused_atoms", "penalty_score")


@njit(cache=True)
def _candidate_stats(n_atoms, intensity, peak, matches, off, masks, cuts, item, used, out):
    """Adds one spectrum's statistics of a candidate's alternatives to out (`CANDIDATE_STATS`, but for
    unused_atoms, and one more slot: the explained peaks): explained share of intensity, of sqrt-intensity weight
    (the forward model's peak weights) and of peaks; peaks with exactly one matching fragment and peaks whose
    best-penalty alternative is alone; the sum over explained peaks of the per-atom entropy (bits) of their soft
    targets; and the weight-averaged 2^-penalty of each peak's best alternative (0 unexplained). `used` (two
    words) accumulates the atoms of every alternative that is not all of the candidate's atoms."""
    one = np.uint64(1)
    w = np.sqrt(intensity)
    w_total = w.sum()
    share = np.zeros(n_atoms)
    for r in range(len(peak)):
        p = peak[r]
        k = off[r + 1] - off[r]
        out[0] += intensity[p] / intensity.sum()
        out[1] += w[p] / w_total
        out[2] += 1 / len(intensity)
        out[3] += matches[r] == 1
        best = np.int64(255)
        n_best = 0
        share[:] = 0
        for x in range(off[r], off[r + 1]):
            j = np.int64(item[x])
            pen = np.int64(cuts[x]) + abs(j // (N_LOSS * N_CARRIER) - H_OFFSET) + j // N_CARRIER % N_LOSS
            if pen < best:
                best, n_best = pen, 0
            n_best += pen == best
            size = 0
            for a in range(n_atoms):
                if (masks[x, a >> 6] >> np.uint64(a & 63)) & one:
                    share[a] += 1
                    size += 1
            if size < n_atoms:
                used[0] |= masks[x, 0]
                used[1] |= masks[x, 1]
        out[4] += n_best == 1
        h = 0.0
        for a in range(n_atoms):
            h += _entropy_bits(share[a] / k)
        out[5] += h / n_atoms
        out[7] += w[p] / w_total * 2.0 ** (-best)
    out[8] += len(peak)


def _query_candidates(task: tuple[int, list[int], list[str], Path]) -> tuple[int, dict]:
    """Statistics of every candidate SMILES of one query to `path`: the per-spectrum shares and counts averaged
    over the query's spectra, the entropy over all their explained peaks (NaN for a candidate that explains
    none: no table to have an entropy), the unused atoms over all of them. Returns the candidates written and the
    worker's usage so far (`casmi.usage.process`)."""
    qid, specs, smiles, path = task
    sp, cfg, ions = _WORK["spectra"], _WORK["cfg"], _WORK["ions"]
    measured = []
    for s in specs:
        ion = ions[sp.adduct_id[s]] if sp.adduct_id[s] >= 0 else None
        if ion is None:
            continue
        mz, intensity = sp.peaks(s)
        keep = _top_peaks(intensity, cfg["max_peaks"])
        if keep is not None:
            mz, intensity = mz[keep], intensity[keep]
        measured.append((np.ascontiguousarray(mz, np.float64), intensity.astype(np.float64), float(sp.precursor_mz[s]), ion))
    values = np.full((len(smiles), len(CANDIDATE_STATS)), np.nan)
    for i, smi in enumerate(smiles):
        table = FragmentTable.of(graph_mol(smi))
        if table is None or not measured:
            continue
        acc = np.zeros(len(CANDIDATE_STATS) + 1)
        used = np.zeros(2, np.uint64)
        for mz, intensity, precursor, ion in measured:
            alts, _ = match(mz, precursor, ion, table, tol_ppm=cfg["tol_ppm"], tol_abs=cfg["tol_abs"],
                            max_alternatives=cfg["max_alternatives"])
            _candidate_stats(table.n_atoms, intensity, alts.peak, alts.matches, alts.off, alts.masks, alts.cuts,
                             alts.item, used, acc)
        values[i] = acc[:-1] / len(measured)
        values[i, 5] = acc[5] / acc[-1] if acc[-1] else np.nan
        values[i, 6] = 1 - int(np.bitwise_count(used).sum()) / table.n_atoms
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    pl.DataFrame({"qid": np.full(len(smiles), qid, np.uint32), "smiles": smiles}
                 | {name: values[:, j] for j, name in enumerate(CANDIDATE_STATS)}).write_parquet(tmp)
    os.replace(tmp, path)
    return len(smiles), process()


def candidates(args) -> None:
    """Candidate statistics for the truth-present formula groups of the frozen A3 shortlist
    (`casmi.studies.fgate_standalone.rows`), one file per query (a rerun computes only the missing ones)."""
    from casmi.queries import read_queries
    from casmi.studies.fgate_standalone import rows

    start = time.monotonic()
    out: Path = args.out / "candidates"
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"graph": graphs.READING, "max_peaks": args.max_peaks, "tol_ppm": args.tol_ppm, "tol_abs": args.tol_abs,
           "max_alternatives": args.max_alternatives}
    cfg_path = out / "config.json"
    if (cfg_path.exists() or any(out.glob("q*.parquet"))) and (
            not cfg_path.exists() or json.loads(cfg_path.read_text()) != cfg):
        raise SystemExit(f"{out} holds statistics of another configuration")
    cfg_path.write_text(json.dumps(cfg))
    table = rows().select("qid", "smiles").unique(maintain_order=True)
    queries = read_queries(SPLITS / "queries.parquet")
    spectra = {int(q): [int(s) for s in sp] for q, sp in queries.select("qid", "spectra").iter_rows()}
    groups = table.group_by("qid", maintain_order=True).agg("smiles")
    if args.limit:
        groups = groups.head(args.limit)
    tasks = [(int(q), spectra[int(q)], smiles, out / f"q{int(q):05d}.parquet")
             for q, smiles in groups.iter_rows() if not (out / f"q{int(q):05d}.parquet").exists()]
    tasks.sort(key=lambda t: -len(t[2]) * len(t[1]))
    print(json.dumps({"queries": groups.height, "todo": len(tasks), "rows": sum(len(t[2]) for t in tasks)}), flush=True)
    done = n = 0
    workers, scope = Workers(), Scope()
    with mp.get_context("forkserver").Pool(args.workers, _init_worker, (str(args.spectra), cfg)) as pool:
        for k, reading in pool.imap_unordered(_query_candidates, tasks):
            workers.add(reading)
            done, n = done + 1, n + k
            if done % 100 == 0 or done == len(tasks):
                print(json.dumps({"done": done, "of": len(tasks), "rows": n,
                                  "seconds": round(time.monotonic() - start, 1)}), flush=True)
    print(json.dumps({"seconds": round(time.monotonic() - start, 1), "usage": _usage(scope, workers)}), flush=True)


LOWER_IS_BETTER = ("entropy", "unused_atoms")


def _combine(t: pl.DataFrame, features: list[str], likelihood: bool = True, folds: int = 2, steps: int = 300) -> np.ndarray:
    """Cross-fitted a * fwd_ll + sum_k b_k z(feature_k): fit by the listwise softmax over each truth-present
    formula group on the other folds' queries (features z-scored within group, missing as 0), predicted on the
    fold. Unsupported fwd_ll rows take the group's minimum; without `likelihood` the fwd_ll term is left out."""
    import torch

    group = t.select(pl.struct("qid", "formula").rank("dense") - 1).to_series().to_numpy().astype(np.int64)
    def z(c):  # a candidate without the statistic is neutral and does not unmake its group's mean and spread
        x = pl.col(c).fill_nan(None)
        spread = x.std().over("qid", "formula")  # a constant column's is zero, or rounding's
        return pl.when(spread > 1e-9).then((x - x.mean().over("qid", "formula")) / spread).otherwise(0.0).fill_null(0.0)

    ll = pl.col("fwd_ll").fill_nan(None)
    x = t.select(ll.fill_null(ll.min().over("qid", "formula")).fill_null(0.0).alias("fwd_ll"), *[z(c) for c in features])
    x = torch.as_tensor(x.to_numpy().astype(np.float64))
    if not likelihood:
        x[:, 0] = 0.0
    truth = torch.as_tensor(t["is_true"].to_numpy())
    g = torch.as_tensor(group)
    fold = torch.as_tensor(t["qid"].to_numpy().astype(np.int64) % folds)
    n_groups = int(group.max()) + 1
    out = torch.zeros(len(x), dtype=torch.float64)

    def lse(s, index):
        top = torch.full((n_groups,), -torch.inf, dtype=torch.float64).scatter_reduce(0, index, s, "amax")
        return top + torch.log(torch.zeros(n_groups, dtype=torch.float64).index_add_(0, index, torch.exp(s - top[index])))

    for k in range(folds):
        fit = fold != k
        w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=steps, line_search_fn="strong_wolfe")
        present = torch.zeros(n_groups, dtype=torch.bool).index_fill_(0, g[fit], True)

        def loss(fit=fit, w=w, opt=opt, present=present):
            opt.zero_grad()
            s = x[fit] @ w
            value = (lse(s, g[fit]) - lse(s[truth[fit]], g[fit][truth[fit]]))[present].mean()
            value.backward()
            return value

        opt.step(loss)
        out[~fit] = (x[~fit] @ w).detach()
        print(json.dumps({"fold": k, "weights": dict(zip(["fwd_ll", *features], w.detach().round(decimals=4).tolist(),
                                                         strict=True))}), flush=True)
    return out.numpy()


def discriminate(args) -> None:
    """Standalone same-formula RR@25 of each candidate statistic (`casmi.studies.fgate_standalone.standalone`:
    per cell, np/pub and e180 C2/C3 macros, with and without the selection queries) next to fwd_ll and the
    readout on the same rows; each statistic's within-group rank correlation with fwd_ll; and cross-fitted
    combinations with fwd_ll."""
    from casmi.studies.fgate_standalone import rows, selected_queries, standalone
    from casmi.studies.poe import QUERIES, SHORT

    record = args.out / "candidates" / "config.json"
    graphs.check_reading(json.loads(record.read_text()).get("graph") if record.exists() else None,
                         f"the candidate statistics under {record.parent}")
    stats = pl.read_parquet(sorted((args.out / "candidates").glob("q*.parquet")))
    refs = pl.read_parquet(SHORT, columns=["qid", "ik14", "fwd_ll", "fwd_readout", "fwd_explained"])
    t = rows().join(refs, on=["qid", "ik14"], how="left", maintain_order="left").join(
        stats.unique(["qid", "smiles"]), on=["qid", "smiles"], how="inner", maintain_order="left")
    t = t.filter(pl.col("is_true").any().over("qid", "formula"))
    t = t.with_columns((-pl.col(c)).alias(c) for c in LOWER_IS_BETTER)  # stored so that higher is better
    t = t.with_columns((-pl.col(c)).alias(f"{c}_reversed") for c in CANDIDATE_STATS)
    combos = {"fwd+all": list(CANDIDATE_STATS), "fwd+expl_weight": ["expl_weight"], "fwd+penalty_score": ["penalty_score"],
              "membership_only": list(CANDIDATE_STATS)}
    for name, features in combos.items():
        t = t.with_columns(pl.Series(name, _combine(t, features, likelihood=name != "membership_only")))
    meta = pl.read_parquet(QUERIES).select("qid", "pool", "cls")
    scores = ["fwd_ll", "fwd_readout", "fwd_explained", *CANDIDATE_STATS, *[f"{c}_reversed" for c in CANDIDATE_STATS], *combos]
    result = standalone(t, scores, meta, selected_queries())
    rank = lambda c: pl.col(c).fill_nan(None).rank().over("qid", "formula")  # noqa: E731
    big = t.filter(pl.len().over("qid", "formula") >= 20)
    corr = big.group_by("qid", "formula").agg(pl.corr(rank(c), rank("fwd_ll")).alias(c) for c in CANDIDATE_STATS)
    report = {"rows": t.height, "groups": t.select("qid", "formula").unique().height,
              "missing_statistics": int(t["expl_intensity"].is_null().sum() + t["expl_intensity"].is_nan().sum()),
              "rr": result, "spearman_with_fwd_ll": {c: corr[c].fill_nan(None).mean() for c in CANDIDATE_STATS}}
    (args.out / "discrimination.json").write_text(json.dumps(report, indent=1))
    keys = ("all", "headline np/pub C2/C3 macro", "e180 C2/C3 macro", "headline np/pub C2/C3 macro unselected",
            "e180 C2/C3 macro unselected", "np/C2", "np/C3", "pub/C2", "pub/C3", "e180/C2", "e180/C3")
    print("score " + " | ".join(keys))
    for c in scores:
        print(c, " | ".join(f"{result[c][k]['rr25']:.4f}" for k in keys), flush=True)
    print(json.dumps(report["spearman_with_fwd_ll"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    def matching(p):
        p.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
        p.add_argument("--tol-ppm", type=float, default=MATCH_PPM)
        p.add_argument("--tol-abs", type=float, default=MATCH_ABS)
        p.add_argument("--max-alternatives", type=int, default=MAX_ALTERNATIVES)
        p.add_argument("--workers", type=int, default=16)
        p.add_argument("--limit", type=int, default=0)

    p = sub.add_parser("build")
    matching(p)
    p.add_argument("--out", type=Path, default=STORE)
    p.add_argument("--structures", type=Path, default=ROOT / "data/corpus/structures.parquet")
    p.add_argument("--max-peaks", type=int, default=0, help="strongest peaks per spectrum; 0: all")
    p.add_argument("--chunk-mols", type=int, default=512)
    p.set_defaults(run=build)
    p = sub.add_parser("coverage")
    p.add_argument("--store", type=Path, default=STORE)
    p.add_argument("--out", type=Path, default=SCRATCH)
    p.add_argument("--threads", type=int, default=16)
    p.set_defaults(run=coverage)
    p = sub.add_parser("candidates")
    matching(p)
    p.add_argument("--out", type=Path, default=SCRATCH)
    p.add_argument("--max-peaks", type=int, default=128)
    p.set_defaults(run=candidates)
    p = sub.add_parser("discriminate")
    p.add_argument("--out", type=Path, default=SCRATCH)
    p.set_defaults(run=discriminate)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
