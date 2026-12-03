"""Masses, formulas, adducts and the metric's structure identity key."""

from __future__ import annotations

import multiprocessing as mp
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.cache import CACHE, FingerprintCache

RDLogger.DisableLog("rdApp.*")

ELECTRON = 0.000548579909065
MONOISOTOPIC = {
    "H": 1.00782503223,
    "C": 12.0,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "F": 18.99840316273,
    "Na": 22.9897692820,
    "Si": 27.97692653465,
    "P": 30.97376199842,
    "S": 31.9720711744,
    "Cl": 34.968852682,
    "K": 38.9637064864,
    "Br": 78.9183376,
    "I": 126.9044719,
    "B": 11.00930536,
    "Se": 79.9165218,
    "As": 74.92159457,
}
PROTON = MONOISOTOPIC["H"] - ELECTRON

# Element order for count vectors used throughout (formulas, fragments).
ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se", "Na", "K", "As")
ELEMENT_INDEX = {e: i for i, e in enumerate(ELEMENTS)}
ELEMENT_MASSES = np.array([MONOISOTOPIC[e] for e in ELEMENTS], dtype=np.float64)

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
_FORMULA_CHARGE = re.compile(r"[+-]\d*$")


def parse_formula(formula: str) -> dict[str, int]:
    """Parse a Hill-style formula such as 'C6H12O6'; a trailing charge ('+', '-2', '+3') is ignored."""
    counts: dict[str, int] = {}
    body = _FORMULA_CHARGE.sub("", formula)
    pos = 0
    for m in _FORMULA_TOKEN.finditer(body):
        if m.start() != pos:
            raise ValueError(f"cannot parse formula {formula!r}")
        pos = m.end()
        counts[m.group(1)] = counts.get(m.group(1), 0) + (int(m.group(2)) if m.group(2) else 1)
    if pos != len(body):
        raise ValueError(f"cannot parse formula {formula!r}")
    return counts


def formula_mass(counts: dict[str, int]) -> float:
    return float(sum(MONOISOTOPIC[e] * n for e, n in counts.items()))


def formula_vector(counts: dict[str, int]) -> np.ndarray:
    v = np.zeros(len(ELEMENTS), dtype=np.int16)
    for e, n in counts.items():
        v[ELEMENT_INDEX[e]] += n
    return v


def hill(counts: dict[str, int]) -> str:
    keys = [k for k in counts if counts[k]]
    order = (["C", "H"] + sorted(k for k in keys if k not in ("C", "H"))) if "C" in keys else sorted(keys)
    return "".join(f"{k}{counts[k] if counts[k] != 1 else ''}" for k in order if k in keys)


@dataclass(frozen=True)
class Adduct:
    """An ion type `[nM + delta]^charge`; `delta` is a neutral-atom formula delta (may be negative)."""

    name: str
    n_mol: int
    delta: tuple[tuple[str, int], ...]
    charge: int

    @property
    def delta_mass(self) -> float:
        return float(sum(MONOISOTOPIC[e] * k for e, k in self.delta))

    def ion_mz(self, neutral_mass: float) -> float:
        return (self.n_mol * neutral_mass + self.delta_mass - self.charge * ELECTRON) / abs(self.charge)

    def neutral_mass(self, mz: float) -> float:
        return (mz * abs(self.charge) + self.charge * ELECTRON - self.delta_mass) / self.n_mol

    @property
    def mode(self) -> str:
        return "positive" if self.charge > 0 else "negative"


_ADDUCT = re.compile(r"^\[(\d*)M((?:[+-]\d*[A-Za-z0-9]+)*)\](\d*)([+-]+)$")
_TERM = re.compile(r"([+-])(\d*)([A-Za-z][A-Za-z0-9]*)")


@lru_cache(maxsize=4096)
def parse_adduct(name: str) -> Adduct | None:
    """Parse adduct strings like '[M+H]+', '[M-2H2O+H]+', '[2M+Na]+', '[M+CH2O2-H]-', '[M]+'.

    Returns None for strings that do not follow the bracket grammar or contain non-formula terms.
    """
    m = _ADDUCT.match(name.strip())
    if not m:
        return None
    n_mol = int(m.group(1)) if m.group(1) else 1
    signs = m.group(4)
    charge_mag = int(m.group(3)) if m.group(3) else len(signs)
    charge = charge_mag if signs[0] == "+" else -charge_mag
    delta: dict[str, int] = {}
    for sign, mult, group in _TERM.findall(m.group(2)):
        k = int(mult) if mult else 1
        try:
            counts = parse_formula(group)
        except ValueError:
            return None
        if any(e not in MONOISOTOPIC for e in counts):
            return None
        for e, c in counts.items():
            delta[e] = delta.get(e, 0) + (k * c if sign == "+" else -k * c)
    return Adduct(name, n_mol, tuple(sorted((e, c) for e, c in delta.items() if c)), charge)


def adduct_carrier(name: str) -> tuple[int, dict[str, int] | None]:
    """Decompose a single-molecule adduct into (water losses, carrier delta).

    The carrier delta is the adduct's net neutral-atom delta once water losses are removed. It is
    None when that equals plain (de)protonation (+H for cations, -H for anions), which fragment ions
    always have available as their default charge carrier.
    """
    m = _ADDUCT.match(name.strip())
    if not m:
        raise ValueError(f"cannot parse adduct {name!r}")
    charge = 1 if m.group(4)[0] == "+" else -1
    water = 0
    net: dict[str, int] = {}
    for sign, mult, group in _TERM.findall(m.group(2)):
        k = int(mult) if mult else 1
        if group == "H2O" and sign == "-":
            water += k
            continue
        for e, c in parse_formula(group).items():
            net[e] = net.get(e, 0) + (k * c if sign == "+" else -k * c)
    net = {e: c for e, c in net.items() if c}
    if net == {"H": charge}:
        return water, None
    return water, net


# The ten adducts that occur in the test set.
TEST_ADDUCTS = (
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
)


# --- structure identity -------------------------------------------------------------------------

_TAUTOMER = rdMolStandardize.TautomerEnumerator()


def metric_key(smiles: str) -> str | None:
    """The competition's identity key: InChIKey14 of the RDKit tautomer-canonical structure."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(_TAUTOMER.Canonicalize(mol))[:14] or None
    except (ValueError, RuntimeError):
        return None



def own_key(smiles: str) -> str | None:
    """A structure's metric key as S2o-nbL-mk's training keyed candidates when withholding their own structure
    (omni-full 17e8d11, `metric_key` since e6b7bea): stereochemistry removed before tautomer canonicalisation. This
    tree's `metric_key` predates e6b7bea and keeps stereo, which 18% of the served database's smiles carry, so the
    withholding keys with this rather than change the release's keys."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        return Chem.MolToInchiKey(_TAUTOMER.Canonicalize(mol))[:14] or None
    except (ValueError, RuntimeError):
        return None


def heavy_composition(smiles: str) -> str | None:
    """The element counts of a structure's non-hydrogen atoms ("C10N1O2", elements sorted). Everything `metric_key`
    ignores (stereo, tautomer, protonation, which the InChI main layer moves out, isotopes) leaves it unchanged, so
    two structures can share a metric key only if they share this. Parsed without sanitising: no valence check."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    counts = Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() != 1)
    return "".join(f"{e}{counts[e]}" for e in sorted(counts))


# Elements whose bonds the standard InChI may disconnect (everything but the non-metals and the noble gases).
_NON_METALS = frozenset({1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54, 85, 86})


def heavy_skeleton(smiles: str) -> str | None:
    """A structure's heavy-atom graph as a canonical SMILES: hydrogens, bond orders, aromaticity, charges, isotopes,
    radicals and stereo dropped, and every bond to a metal cut. Tautomerism and protonation move hydrogens and bond
    orders but not the graph, and the standard InChI disconnects only metal bonds, so two structures can share a
    `metric_key` only if they share this (finer than `heavy_composition`, at about five times its cost and a fortieth
    of the key's). Parsed without sanitising."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    rw = Chem.RWMol(mol)
    for b in list(rw.GetBonds()):
        if b.GetBeginAtom().GetAtomicNum() not in _NON_METALS or b.GetEndAtom().GetAtomicNum() not in _NON_METALS:
            rw.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        else:
            b.SetBondType(Chem.BondType.SINGLE)
            b.SetIsAromatic(False)
    for i in sorted((a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 1), reverse=True):
        rw.RemoveAtom(i)
    for a in rw.GetAtoms():
        a.SetFormalCharge(0)
        a.SetIsAromatic(False)
        a.SetIsotope(0)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(True)
        a.SetNumRadicalElectrons(0)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(out, canonical=True, isomericSmiles=False)

def mol_formula_and_mass(mol: Chem.Mol) -> tuple[str, float]:
    """Neutral formula (Hill, as RDKit writes it, including a trailing charge) and monoisotopic mass
    of the molecule as drawn (a permanently charged structure keeps its charge in the mass)."""
    formula = CalcMolFormula(mol)
    counts = parse_formula(formula)
    mass = formula_mass(counts) - Chem.GetFormalCharge(mol) * ELECTRON
    return formula, mass


MORGAN_BITS = 2048


MORGAN_RADIUS = 2


def _morgan_bits_chunk(smiles: list[str | None]) -> tuple[np.ndarray, None, np.ndarray]:
    """On-bit indices of Morgan bit fingerprints, concatenated, and per-molecule counts (0 when
    unparsable): the CSR form `FingerprintCache` stores."""
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
    parts = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if s is not None else None
        parts.append(np.zeros(0, np.uint16) if mol is None else np.fromiter(gen.GetFingerprint(mol).GetOnBits(), dtype=np.uint16))
    idx = np.concatenate(parts) if parts else np.zeros(0, np.uint16)
    return idx, None, np.array([len(p) for p in parts], np.int64)


def _pack_morgan_numba_fn():
    """Lazy-compiled Numba CSR->uint64 bit packer (8.5x faster than dense bool + np.packbits, bit-equal)."""
    from numba import njit

    @njit(cache=True)
    def _pack_csr(bits, offsets, rows):
        out = np.zeros((len(rows), MORGAN_BITS // 64), np.uint64)
        for i in range(len(rows)):
            r = rows[i]
            for k in range(offsets[r], offsets[r + 1]):
                bit = bits[k]
                shift = 8 * ((bit >> 3) & 7) + 7 - (bit & 7)
                out[i, bit >> 6] |= np.uint64(1) << np.uint64(shift)
        return out

    return _pack_csr


_PACK_MORGAN_NJIT = None


def pack_morgan(idx: np.ndarray, off: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Packed fingerprints (len(rows), MORGAN_BITS / 64) uint64 of CSR rows of on-bit indices."""
    global _PACK_MORGAN_NJIT
    rows_arr = np.asarray(rows, dtype=np.int64)
    if len(rows_arr) == 0:
        return np.zeros((0, MORGAN_BITS // 64), np.uint64)
    if _PACK_MORGAN_NJIT is None:
        _PACK_MORGAN_NJIT = _pack_morgan_numba_fn()
    return _PACK_MORGAN_NJIT(idx, off, rows_arr)


def _morgan_chunk(smiles: list[str | None]) -> np.ndarray:
    idx, _, lens = _morgan_bits_chunk(smiles)
    return pack_morgan(idx, np.concatenate([[0], np.cumsum(lens)]), np.arange(len(smiles)))


def morgan_cache() -> FingerprintCache:
    """Morgan bit fingerprints of candidate structures, cached across runs."""
    return FingerprintCache(CACHE / f"morgan{MORGAN_RADIUS}-{MORGAN_BITS}", _morgan_bits_chunk, val_dtype=None)


def morgan_fingerprints(smiles: list[str], workers: int = 1, chunk: int = 8192) -> np.ndarray:
    """Packed Morgan bit fingerprints, (n, MORGAN_BITS / 64) uint64; unparsable molecules get zero rows. Workers
    are started by a forkserver: a caller may hold CUDA, polars' or duckdb's threads (`casmi.submit`'s guided
    pass), which a forked child inherits locked."""
    if workers <= 1 or len(smiles) <= chunk:
        return _morgan_chunk(smiles)
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver")) as ex:
        return np.concatenate(list(ex.map(_morgan_chunk, parts)))


def _tanimoto_numba_fn():
    """Lazy-compiled Numba popcount Tanimoto kernel (15x faster than 3D NumPy broadcast, bit-equal)."""
    from numba import njit

    @njit(cache=True)
    def _popcnt64(x):
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return np.int32((x * np.uint64(0x0101010101010101)) >> np.uint64(56))

    @njit(cache=True)
    def _tanimoto_u64(a, b):
        na, w = a.shape
        nb = b.shape[0]
        pa = np.empty(na, np.int32)
        for i in range(na):
            s = np.int32(0)
            for k in range(w):
                s += _popcnt64(a[i, k])
            pa[i] = s
        pb = np.empty(nb, np.int32)
        for j in range(nb):
            s = np.int32(0)
            for k in range(w):
                s += _popcnt64(b[j, k])
            pb[j] = s
        out = np.empty((na, nb), np.float64)
        for i in range(na):
            ai = pa[i]
            for j in range(nb):
                inter = np.int32(0)
                for k in range(w):
                    inter += _popcnt64(a[i, k] & b[j, k])
                u = ai + pb[j] - inter
                out[i, j] = inter / (u if u > 1 else 1)
        return out

    return _tanimoto_u64


_TANIMOTO_U64 = None


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)) Tanimoto similarities between packed fingerprints (zero when both are empty)."""
    global _TANIMOTO_U64
    if a.ndim == 2 and b.ndim == 2 and a.dtype == np.uint64 and b.dtype == np.uint64 and a.shape[0] > 0 and b.shape[0] > 0:
        if _TANIMOTO_U64 is None:
            _TANIMOTO_U64 = _tanimoto_numba_fn()
        return _TANIMOTO_U64(np.ascontiguousarray(a), np.ascontiguousarray(b))
    inter = np.bitwise_count(a[:, None, :] & b[None]).sum(-1, dtype=np.int32)
    union = np.bitwise_count(a).sum(1, dtype=np.int32)[:, None] + np.bitwise_count(b).sum(1, dtype=np.int32)[None] - inter
    return inter / np.maximum(union, 1)
