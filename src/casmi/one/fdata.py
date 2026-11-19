"""Batches of the forward readout F = p(Q | G, acquisition) (`casmi.one.forward`), from stored arrays only.

Structures come from `casmi.e2s.kpack.PackedStore` records (the shared molecule cache's `molstore_k3` rows re-laid
for kgroups and ksel, docs/data.md): atoms (element, hydrogens, charge), bonds and their type, every bond-cleavage
fragment of at most 3 cuts as an atom mask with its cut bonds and its formula, and the molecule's distinct fragment
formulas. The graph the trunk reads (`casmi.one.trunk.Graph`) is made from the same record, so fragment masks and
trunk atoms share one atom order by construction. Spectra come from `casmi.e2s.kpack.PackedSpectra` (the 128
strongest peaks of a spectrum, weights sqrt(intensity) summing to 1, its adduct, library, domain, energies and
precursor). No RDKit and no SMILES anywhere here.

Items are fwd-v2's (`casmi.forward.data.item_table`): per fragment formula u, hydrogen shift h in -3..+3, water
losses 0..2 and carrier (protonation, or the adduct's own ion), at the ion m/z
mass(u) + h m_H - l m_H2O + carrier - charge m_e (`item_delta` per spectrum: everything after mass(u)), and valid
only up to the precursor m/z (within tolerance; fwd-v2's rule). A peak is matched to every valid item of its
structure within `MATCH_PPM` / `MATCH_ABS` (an edge, with the m/z difference). A formula's items exist only if a
kept fragment has it.

Fragment cap. A structure keeps at most its bucket's `frags` fragments: first one fragment of every distinct formula
(its fewest-cut one), then the rest fewest cuts first. So the item support, and with it what the normalisation is
over, is the whole structure's whenever its formulas fit (always in buckets 0 and 2, all but the largest tails in
1 and 3: `SHAPES`); what a cap drops is extra bond sets of formulas already present.

A batch (`Batch`) is one atom bucket (`SHAPES`): `rows` structures over `atoms` atom slots, each with up to `frags`
fragments (the cap above) and `formulas` formulas, and up to `spectra` (structure,
spectrum) instances with `peaks` peaks each and `edges` (peak, item) edges in all. Shapes are static per bucket so
each compiles once. A structure enters a batch with all of its instances or not at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

from casmi.chem import ELEMENT_INDEX
from casmi.forward.data import ITEMS, MATCH_ABS, MATCH_PPM, N_PEAK_FEATURES, item_table, peak_features

H = ELEMENT_INDEX["H"]
OX = ELEMENT_INDEX["O"]
N_EL = 16  # formula vector length (`casmi.chem.ELEMENTS`)
MAX_WATER = 2
PEAKS = 128
CE_SLOTS = 6  # `casmi.spectra.MAX_CE_VALUES`
MAX_HS = 4  # `casmi.one.graphs.MAX_HS`: the trunk's node classes (hydrogens 0..4, charge -1..+1)


@dataclass(frozen=True)
class Shape:
    atoms: int
    rows: int
    frags: int
    formulas: int
    spectra: int
    edges: int
    peaks: int = PEAKS


# Per atom bucket: rows and fragment slots. Per bucket of kgroups / ksel records, fragments p50/p95/p99 and
# distinct formulas p99/max: 0: 423/609/691, 345/511; 1: 632/1307/2021, 727/1398; 2: 2592/7728/8107, 2313/2939;
# 3: 2211/7104/7979, 2309/3082. `frags` holds every formula of buckets 0 and 2 and the p99 of 1 and 3. A record's
# distinct kept formulas never outnumber its kept fragments, so `formulas` = `frags` never refuses a structure.
SHAPES = (
    Shape(24, 128, 640, 640, 512, 512 * 220),
    Shape(40, 96, 1280, 1280, 384, 384 * 260),
    Shape(64, 48, 3072, 3072, 192, 192 * 320),
    Shape(96, 24, 3072, 3072, 96, 96 * 400),
)


def scaled(scale, shapes: tuple[Shape, ...] = SHAPES) -> tuple[Shape, ...]:
    """The shapes with `scale` (one factor, or one per bucket) x the rows, spectra and edges: the same per-structure
    capacities in bigger batches."""
    scale = [float(scale)] * len(shapes) if np.isscalar(scale) else [float(x) for x in scale]
    return tuple(s if f == 1 else Shape(s.atoms, round(s.rows * f), s.frags, s.formulas, round(s.spectra * f),
                                        round(s.edges * f), s.peaks) for s, f in zip(shapes, scale, strict=True))


def bucket_of(n_atoms: int) -> int:
    for i, s in enumerate(SHAPES):
        if n_atoms <= s.atoms:
            return i
    return -1


@dataclass
class Record:
    """One structure's arrays as the batch needs them (`record`)."""
    element: np.ndarray  # (n,)
    node: np.ndarray  # (n,) node class (`casmi.one.graphs.node_class`)
    bonds: np.ndarray  # (m, 2)
    order: np.ndarray  # (m,) bond class 1..4
    formula: np.ndarray  # (16,) with H
    charge: int
    lo: np.ndarray  # (F,) uint64 atom masks of the kept fragments
    hi: np.ndarray
    cuts: np.ndarray  # (F,) cut count
    cut_in: np.ndarray  # (F, 3) atom inside the fragment of each cut bond (-1 none)
    cut_out: np.ndarray  # (F, 3) the bond's other atom
    frag_u: np.ndarray  # (F,) index into `u_formula`
    u_mass: np.ndarray  # (U,) the kept formulas' masses
    u_h: np.ndarray  # (U,) hydrogens
    u_o: np.ndarray  # (U,) oxygens
    u_formula: np.ndarray  # (U, 16) element counts with H


@njit(cache=True)
def _cut_sides(lo, hi, cut_bonds, bonds, cut_in, cut_out):
    for f in range(len(lo)):
        for k in range(3):
            b = cut_bonds[f, k]
            if b < 0:
                continue
            u, v = bonds[b, 0], bonds[b, 1]
            word = lo[f] if u < 64 else hi[f]
            inside = (word >> np.uint64(u % 64)) & np.uint64(1)
            if inside:
                cut_in[f, k], cut_out[f, k] = u, v
            else:
                cut_in[f, k], cut_out[f, k] = v, u


def record(store, i: int, max_frags: int) -> Record | None:
    """Row i of a `PackedStore` as a `Record`, `max_frags` fragments kept (the module docstring's cap; None: unusable
    record, or an atom outside the trunk's support: more than `MAX_HS` hydrogens or a charge beyond +-1)."""
    if store.status[i] == 2:
        return None
    atoms = store.atoms(i)
    if not len(atoms):
        return None
    element = atoms[:, 0].astype(np.int64)
    hs = atoms[:, 2].astype(np.int64)
    q = atoms[:, 3].astype(np.int64) - 2
    if (hs > MAX_HS).any() or (np.abs(q) > 1).any():
        return None
    bonds, bond_feat = store.bond_arrays(i)
    lo, hi, cuts, cut_bonds, frag_formula = store.fragments(i)
    if len(cuts) > max_frags:
        order = cap_order(np.asarray(cuts, np.int64), np.asarray(frag_formula, np.int64))[:max_frags]
        lo, hi, cuts, cut_bonds, frag_formula = lo[order], hi[order], cuts[order], cut_bonds[order], frag_formula[order]
    lo, hi, cuts, cut_bonds = np.asarray(lo), np.asarray(hi), np.asarray(cuts), np.asarray(cut_bonds)
    frag_formula = np.asarray(frag_formula).astype(np.int64)
    formulas, mass = store.formula_table(i)
    kept, frag_u = np.unique(frag_formula, return_inverse=True)
    cut_in = np.full((len(lo), 3), -1, np.int64)
    cut_out = np.full((len(lo), 3), -1, np.int64)
    _cut_sides(lo.view(np.uint64), hi.view(np.uint64), cut_bonds.astype(np.int64), bonds.astype(np.int64), cut_in, cut_out)
    formula = np.bincount(element, minlength=N_EL)[:N_EL].astype(np.int64)
    formula[H] += hs.sum()
    f = np.asarray(formulas)[kept]
    return Record(element=element, node=(q + 1) * (MAX_HS + 1) + hs, bonds=bonds.astype(np.int64),
                  order=bond_feat[:, 0].astype(np.int64), formula=formula, charge=int(q.sum()),
                  lo=lo.view(np.uint64), hi=hi.view(np.uint64), cuts=cuts.astype(np.int64), cut_in=cut_in,
                  cut_out=cut_out, frag_u=frag_u.ravel().astype(np.int64), u_mass=np.asarray(mass)[kept].astype(np.float64),
                  u_h=f[:, H].astype(np.int64), u_o=f[:, OX].astype(np.int64), u_formula=f.astype(np.int16))


def cap_order(cuts: np.ndarray, formula: np.ndarray) -> np.ndarray:
    """Fragment order under the cap: each formula's fewest-cut fragment (fewest cuts first), then the rest."""
    order = np.lexsort((np.arange(len(cuts)), cuts))
    _, first = np.unique(formula[order], return_index=True)
    lead = np.zeros(len(order), bool)
    lead[first] = True
    return np.r_[order[lead], order[~lead]]


@njit(cache=True)
def match_peaks(peak_mz, item_mz, item_ok, tol_ppm, tol_abs, out_peak, out_item, out_dmz, start):
    """Edges (peak index, flat item index, peak m/z - item m/z) of every valid item within tolerance of each peak,
    written from `start`; returns the new end (or -1 past the output's capacity)."""
    flat_mz = item_mz.ravel()
    flat_ok = item_ok.ravel()
    idx = np.flatnonzero(flat_ok)
    mz = flat_mz[idx]
    order = np.argsort(mz)
    mz, idx = mz[order], idx[order]
    n = start
    for p in range(len(peak_mz)):
        x = peak_mz[p]
        tol = max(tol_ppm * 1e-6 * x, tol_abs)
        a = np.searchsorted(mz, x - tol)
        b = np.searchsorted(mz, x + tol, side="right")
        for j in range(a, b):
            if n >= len(out_peak):
                return -1
            out_peak[n] = p
            out_item[n] = idx[j]
            out_dmz[n] = x - mz[j]
            n += 1
    return n


def item_deltas(mz: np.ndarray, ok: np.ndarray, u_mass: np.ndarray) -> np.ndarray:
    """(ITEMS,) each item's m/z minus its formula's mass (the same for every formula: h shift, water, carrier and
    electrons), from any formula where the item is valid (0 where none is)."""
    d = np.where(ok, mz - u_mass[:, None], -np.inf).max(0) if len(mz) else np.full(ITEMS, -np.inf)
    return np.where(np.isfinite(d), d, 0.0).astype(np.float32)


@dataclass
class Spectrum:
    """One spectrum's arrays (`spectrum`)."""
    mz: np.ndarray
    w: np.ndarray
    feat: np.ndarray
    lib: int
    domain: int
    adduct: int
    ce: np.ndarray
    pmz: float
    charge: int
    carrier_mass: float
    carrier_h: int


class Spectra:
    """A `casmi.e2s.kpack.PackedSpectra`'s columns as plain ndarray views of their maps (indexing a `np.memmap`
    costs microseconds of subclass bookkeeping a call; collation makes several a spectrum)."""

    def __init__(self, packed):
        self.packed = packed
        for k in ("mz", "w", "off", "adduct_id", "lib_id", "domain_id", "ce", "precursor_mz", "charge", "carrier_mass",
                  "carrier_h", "kept"):
            setattr(self, k, np.asarray(getattr(packed, k)))

    def read_ahead(self, ids: np.ndarray) -> None:
        self.packed.read_ahead(ids)


def spectrum(spectra: Spectra, s: int) -> Spectrum:
    a, b = spectra.off[s], spectra.off[s + 1]
    mz, w = np.asarray(spectra.mz[a:b], np.float64)[:PEAKS], np.asarray(spectra.w[a:b], np.float32)[:PEAKS]
    feat = peak_features(mz, w.astype(np.float64) ** 2, float(spectra.precursor_mz[s]))  # intensity up to a scale
    return Spectrum(mz=mz, w=w, feat=feat, lib=int(spectra.lib_id[s]), domain=int(spectra.domain_id[s]),
                    adduct=int(spectra.adduct_id[s]), ce=spectra.ce[s].astype(np.float32),
                    pmz=float(spectra.precursor_mz[s]), charge=int(spectra.charge[s]),
                    carrier_mass=float(spectra.carrier_mass[s]), carrier_h=int(spectra.carrier_h[s]))


def batch_fields(shape: Shape) -> dict[str, tuple[np.dtype, tuple[int, ...], float]]:
    """Every field of a `Batch` of this shape: dtype, shape, fill."""
    B, N, F, U, S, P, E = shape.rows, shape.atoms, shape.frags, shape.formulas, shape.spectra, shape.peaks, shape.edges
    return {
        "element": (np.int64, (B, N), -1), "node": (np.int64, (B, N), 0), "edge": (np.int64, (B, N, N), 0),
        "formula": (np.int64, (B, N_EL), 0), "charge": (np.int64, (B,), 0),
        "frag_lo": (np.int64, (B, F), 0), "frag_hi": (np.int64, (B, F), 0), "frag_cuts": (np.int64, (B, F), 0),
        "frag_valid": (np.bool_, (B, F), False), "cut_in": (np.int64, (B, F, 3), -1), "cut_out": (np.int64, (B, F, 3), -1),
        "frag_u": (np.int64, (B, F), 0), "u_mass": (np.float32, (B, U), 0.0), "u_formula": (np.int16, (B, U, N_EL), 0),
        "item_delta": (np.float32, (S, ITEMS), 0.0),
        "spec_row": (np.int64, (S,), 0), "spec_valid": (np.bool_, (S,), False), "lib": (np.int64, (S,), 0),
        "domain": (np.int64, (S,), 0), "adduct": (np.int64, (S,), 0), "ce": (np.float32, (S, CE_SLOTS), np.nan),
        "pmz": (np.float32, (S,), 0.0), "mode": (np.int64, (S,), 0),
        "item_valid": (np.bool_, (S, U, ITEMS), False),
        "peak_w": (np.float32, (S, P), 0.0), "peak_mz": (np.float32, (S, P), 0.0),
        "peak_feat": (np.float32, (S, P, N_PEAK_FEATURES), 0.0), "peak_valid": (np.bool_, (S, P), False),
        "e_peak": (np.int64, (E,), 0), "e_item": (np.int64, (E,), 0), "e_dmz": (np.float32, (E,), 0.0),
        "e_valid": (np.bool_, (E,), False),
    }


@dataclass
class Batch:
    shape: Shape
    v: dict[str, np.ndarray] = field(default_factory=dict)
    rows: int = 0
    spectra: int = 0
    edges: int = 0
    keys: list = field(default_factory=list)  # per row the caller's key

    @classmethod
    def empty(cls, shape: Shape) -> Batch:
        return cls(shape, {k: np.full(s, fill, dt) for k, (dt, s, fill) in batch_fields(shape).items()})

    def add(self, key, rec: Record, specs: list[Spectrum]) -> bool:
        """Adds a structure and its instances; False (nothing added) when the batch lacks room."""
        sh, v = self.shape, self.v
        if self.rows >= sh.rows or self.spectra + len(specs) > sh.spectra or len(rec.u_mass) > sh.formulas:
            return False
        n = len(rec.element)
        assert n <= sh.atoms
        # Edges first (the only capacity that needs the matching to know).
        S0, E0 = self.spectra, self.edges
        e = E0
        valid = []
        for j, sp in enumerate(specs):
            mz, ok = item_table(rec.u_mass, rec.u_h, rec.u_o, sp.charge, sp.carrier_mass, sp.carrier_h, MAX_WATER)
            ok &= mz <= sp.pmz + max(MATCH_PPM * 1e-6 * sp.pmz, MATCH_ABS)
            end = match_peaks(sp.mz, mz, ok, MATCH_PPM, MATCH_ABS, v["e_peak"], v["e_item"], v["e_dmz"], e)
            if end < 0:
                v["e_valid"][E0:sh.edges] = False
                return False
            v["e_peak"][e:end] += (S0 + j) * sh.peaks
            v["e_item"][e:end] += (S0 + j) * sh.formulas * ITEMS  # (U, ITEMS) of the record -> (S, U_cap, ITEMS)
            e = end
            valid.append((ok, item_deltas(mz, ok, rec.u_mass)))
        v["e_valid"][E0:e] = True
        b = self.rows
        v["element"][b, :n] = rec.element
        v["node"][b, :n] = rec.node
        v["edge"][b, rec.bonds[:, 0], rec.bonds[:, 1]] = rec.order
        v["edge"][b, rec.bonds[:, 1], rec.bonds[:, 0]] = rec.order
        v["formula"][b] = rec.formula
        v["charge"][b] = rec.charge
        F = len(rec.lo)
        v["frag_lo"][b, :F] = rec.lo.view(np.int64)
        v["frag_hi"][b, :F] = rec.hi.view(np.int64)
        v["frag_cuts"][b, :F] = rec.cuts
        v["frag_valid"][b, :F] = True
        v["cut_in"][b, :F] = rec.cut_in
        v["cut_out"][b, :F] = rec.cut_out
        v["frag_u"][b, :F] = rec.frag_u
        U = len(rec.u_mass)
        v["u_mass"][b, :U] = rec.u_mass
        v["u_formula"][b, :U] = rec.u_formula
        for j, (sp, (ok, delta)) in enumerate(zip(specs, valid, strict=True)):
            s = S0 + j
            k = len(sp.mz)
            v["spec_row"][s], v["spec_valid"][s] = b, True
            v["lib"][s], v["domain"][s], v["adduct"][s] = sp.lib, sp.domain, sp.adduct
            v["ce"][s] = sp.ce[:CE_SLOTS]
            v["pmz"][s], v["mode"][s] = sp.pmz, int(sp.charge > 0)
            v["item_valid"][s, :U] = ok
            v["item_delta"][s] = delta
            v["peak_w"][s, :k], v["peak_mz"][s, :k], v["peak_feat"][s, :k] = sp.w, sp.mz, sp.feat
            v["peak_valid"][s, :k] = True
        self.rows += 1
        self.spectra += len(specs)
        self.edges = e
        self.keys.append(key)
        return True

    def padded(self) -> dict[str, np.ndarray]:
        """The fields, with the unused spectrum slots pointing at row 0 (inert: no peaks, masked out)."""
        return self.v
