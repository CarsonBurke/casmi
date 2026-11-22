"""Masses, formulas, adducts and the metric's structure identity key."""

from __future__ import annotations

import multiprocessing as mp
import re
import sys
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache, lru_cache, partial
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from tqdm import tqdm

from casmi.cache import CACHE, CSRCache, FingerprintCache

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
    """Competition identity: stereo-free, tautomer-canonical InChIKey14.

    Remove stereochemistry before canonicalization: a stereocentre can otherwise constrain
    tautomer enumeration and produce different connectivity keys for equivalent answers.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        return Chem.MolToInchiKey(_TAUTOMER.Canonicalize(mol))[:14] or None
    except (ValueError, RuntimeError):
        return None


def skeleton_key(smiles: str) -> str | None:
    """The heavy-atom graph as drawn, elements kept and nothing else (bond orders, aromaticity, charges, hydrogens,
    isotopes, stereo): canonical SMILES of it. Two drawings of one `metric_key` share it, since
    tautomer canonicalisation and stereo removal move hydrogens and bond orders, never a heavy atom's neighbours
    (no split among the 3,947 metric-key twin groups of 306 eval-list queries; 0.18 ms a structure against the
    metric key's ~14 ms). A cheap partition to look for metric-key twins within. None where RDKit cannot read it
    (as `metric_key`)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.RWMol(mol)
    for atom in mol.GetAtoms():
        atom.SetIsAromatic(False)
        atom.SetFormalCharge(0)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        atom.SetNumRadicalElectrons(0)
        atom.SetIsotope(0)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in mol.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    return Chem.MolToSmiles(mol)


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


KEY = np.dtype("S14")  # a metric key as stored: ASCII, b"" where `metric_key` gives none


def _key_column(smiles: list[str]) -> np.ndarray:
    return np.array([metric_key(s) or "" for s in smiles], KEY)


def _key_columns(smiles: list[str]) -> tuple[dict, dict]:
    return {"key": _key_column(smiles)}, {}


def _key_task(task: tuple[int, list[str]]) -> tuple[int, np.ndarray]:
    start, smiles = task
    return start, _key_column(smiles)


class MetricKeys(CSRCache):
    """`metric_key` of every SMILES any run has keyed, by the SMILES exactly as given. Keying by structure (a
    canonical SMILES) would be exact only if the key were a function of the structure, which RDKit does not promise
    where enumeration stops at its limits: which tautomers it reaches follows the input's atom order (no case was
    found in 2,089 such molecules respelled once). One S14 column; lookups binary-search the memory-mapped key
    index, so a query costs its own size, not the store's. Missing keys are computed outside the lock in small tasks
    and committed every `COMMIT_ROWS`, so a long job keeps its progress and never blocks another run.

    A key costs about .6 ms of CPU per tautomer RDKit enumerates (90% of `metric_key`): a few ms for most
    catalogue structures, tens of ms for edit, draw and crossover products, and up to a second for peptide-like
    and polycarbonyl ones that reach the enumerator's limits (`scripts/keyfast/profile.py`)."""

    COMMIT_ROWS = 1 << 17

    def __init__(self, root: Path | None = None):
        super().__init__(root or CACHE / "metric_keys_s14", _key_columns, {None: {"key": (KEY, ())}})

    def keys(self, smiles: Sequence[str | None], workers: int = 1, chunk: int = 64) -> np.ndarray:
        """The metric key of each entry of `smiles` (S14; b"" where RDKit gives none, or for a null), computing the
        missing ones with `workers` processes, `chunk` SMILES a task, and caching them."""
        given = pl.Series("smiles", smiles, dtype=pl.String)
        want = given.drop_nulls().unique()
        held = self.held(want)
        todo = want.filter(~want.is_in(held["smiles"].implode())).to_list()
        new = pl.DataFrame({"smiles": todo, "key": self._compute(todo, workers, chunk)}, schema=held.schema)
        table = pl.concat([held, new])
        out = given.to_frame().join(table, on="smiles", how="left", maintain_order="left")["key"].fill_null(b"")
        return out.to_numpy().astype(KEY)

    def held(self, smiles: pl.Series) -> pl.DataFrame:
        """(smiles, key) of the distinct `smiles` the store holds, nothing computed."""
        found = self.found(smiles)
        rows = found["row"].to_numpy()
        order = np.argsort(rows)  # read the memory-mapped column in file order
        keys = np.empty(len(rows), KEY)
        keys[order] = self.columns()["key"][rows[order]]
        return pl.DataFrame({"smiles": found["smiles"], "key": keys}, schema={"smiles": pl.String, "key": pl.Binary})

    def _compute(self, smiles: list[str], workers: int, chunk: int) -> np.ndarray:
        """Keys of `smiles` (none cached), added to the cache every `COMMIT_ROWS`. Tasks are scheduled dynamically
        and collected in completion order: a key's cost spans three orders of magnitude, and an in-order window
        would leave workers idle behind a slow task."""
        out = np.empty(len(smiles), KEY)
        if not smiles:
            return out
        if workers <= 1 or len(smiles) <= chunk:  # one task: a pool would only add its start-up
            out[:] = _key_column(smiles)
            self.add(smiles, {"key": out})
            return out
        tasks = [(i, smiles[i:i + chunk]) for i in range(0, len(smiles), chunk)]
        pending: list[int] = []
        with mp.get_context("forkserver").Pool(min(workers, len(tasks))) as pool:
            for start, keys in tqdm(pool.imap_unordered(_key_task, tasks), total=len(tasks), desc=self.root.name,
                                    disable=len(tasks) < 64, mininterval=10):
                out[start:start + len(keys)] = keys
                pending.append(start)
                if len(pending) * chunk >= self.COMMIT_ROWS:
                    self._commit(smiles, out, pending, chunk)
        self._commit(smiles, out, pending, chunk)
        return out

    def _commit(self, smiles: list[str], keys: np.ndarray, starts: list[int], chunk: int) -> None:
        if starts:
            done = np.concatenate([np.arange(s, min(s + chunk, len(smiles))) for s in starts])
            self.add([smiles[i] for i in done.tolist()], {"key": keys[done]})
            starts.clear()


def metric_keys(smiles: Sequence[str | None], workers: int = 1) -> np.ndarray:
    """`metric_key` of each SMILES, as S14 (b"" where RDKit gives none, or for a null), through the store every
    run shares (`MetricKeys`): a structure is keyed once, project-wide."""
    return MetricKeys().keys(smiles, workers)


_NORMALIZER = rdMolStandardize.Normalizer()
_UNCHARGER = rdMolStandardize.Uncharger()


def tautomer_enumerator(max_tautomers: int | None = None) -> rdMolStandardize.TautomerEnumerator:
    """The metric key's tautomer enumerator, or one that stops at `max_tautomers` tautomers and transforms (RDKit's
    default is 1,000 of each). The metric key itself always uses the full one."""
    if max_tautomers is None:
        return _TAUTOMER
    capped = rdMolStandardize.TautomerEnumerator()
    capped.SetMaxTautomers(max_tautomers)
    capped.SetMaxTransforms(max_tautomers)
    return capped


def canonical_drawing(mol: Chem.Mol, tautomers: rdMolStandardize.TautomerEnumerator | None = None) -> Chem.Mol:
    """One drawing for every source's structure: RDKit's normalisations (one form of each charge-separable group:
    a nitro group as [N+](=O)[O-], a sulfoxide as [S+][O-], ...) then the metric key's canonical tautomer ([nH] position, amide over iminol, pyridone over
    hydroxypyridine). Libraries and databases draw one compound differently (5% of training molecules the isomer
    store holds); a comparison of structures from two sources spells both through this. The molecule as given where
    either step fails. `tautomers`: the enumerator (`tautomer_enumerator`; the full one by default)."""
    try:
        return (tautomers or _TAUTOMER).Canonicalize(_NORMALIZER.normalize(mol))
    except (ValueError, RuntimeError):
        return mol



def structure_smiles(smiles: str | None) -> str | None:
    """The structure `smiles` spells as RDKit's canonical SMILES (stereo kept): one string for every spelling of it.
    None where RDKit cannot read it."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None  # RDKit reads an empty SMILES as a molecule of no atoms
    return Chem.MolToSmiles(mol) if mol is not None else None


@cache
def _enumerator(max_tautomers: int | None) -> rdMolStandardize.TautomerEnumerator:
    return tautomer_enumerator(max_tautomers)


def drawing_smiles(smiles: str | None, max_tautomers: int | None = None) -> str | None:
    """`canonical_drawing` of the structure `smiles` spells, under `tautomer_enumerator(max_tautomers)`, as canonical
    SMILES (stereo kept). Drawn from the structure's canonical SMILES (`structure_smiles`), so the drawing is a
    function of the structure: where enumeration stops at its limits, which tautomers RDKit reaches follows the
    input's atom order. None where RDKit cannot read it."""
    given = Chem.MolFromSmiles(smiles) if smiles else None  # RDKit reads an empty SMILES as a molecule of no atoms
    if given is None:
        return None
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(given)) or given  # RDKit can fail to read back its own SMILES (rare)
    return Chem.MolToSmiles(canonical_drawing(mol, _enumerator(max_tautomers)))


def _drawing_task(task: tuple[int, list[str], int | None]) -> tuple[int, list[str | None]]:
    start, smiles, max_tautomers = task
    return start, [drawing_smiles(s, max_tautomers) for s in smiles]


def _structure_task(task: tuple[int, list[str | None]]) -> tuple[int, list[str | None]]:
    start, smiles = task
    return start, [structure_smiles(s) for s in smiles]


def _drawing_columns(max_tautomers: int | None, smiles: list[str]) -> tuple[dict, dict]:
    drawn = [(drawing_smiles(s, max_tautomers) or "").encode() for s in smiles]
    return {"drawing": np.frombuffer(b"".join(drawn), np.uint8)}, {"off": np.array([len(d) for d in drawn], np.int64)}


class CanonicalDrawings(CSRCache):
    """`drawing_smiles` (one `max_tautomers`) of every structure any run has drawn, by the structure's canonical
    SMILES, so no structure is drawn twice by any line however it was spelled. The drawing is made from that
    canonical SMILES, so it is a function of the key, as `MetricKeys`' keys are of theirs. One store per
    enumerator cap (`canonical_drawings`, `canonical_drawings_t256`, ...): a capped enumeration can stop at another
    tautomer than the full one (3 of 1,000 crossover proposals at 256).

    A drawing costs what its tautomer canonicalisation costs: about 3 ms for most structures, 15 ms a crossover
    proposal on average at a cap of 256 and 40 ms uncapped, up to a second for peptide-like joins (ABLATIONS
    2026-11-21, spelling cost). Missing drawings are computed outside the lock in small tasks, collected as they
    finish, and committed every `COMMIT_ROWS` with a progress line on stderr, so a stopped run keeps its progress
    and never blocks another."""

    COMMIT_ROWS = 1 << 15
    KEY_CHUNK = 4096  # SMILES canonicalised a task

    def __init__(self, max_tautomers: int | None = None, root: Path | None = None):
        name = "canonical_drawings" if max_tautomers is None else f"canonical_drawings_t{max_tautomers}"
        super().__init__(root or CACHE / name, partial(_drawing_columns, max_tautomers),
                         {"off": {"drawing": (np.dtype(np.uint8), ())}})
        self.max_tautomers = max_tautomers

    def drawings(self, smiles: Sequence[str | None], workers: int = 1, chunk: int = 64) -> list[str | None]:
        """The drawing of each entry of `smiles` (None where RDKit cannot read it, or for a null), computing the
        missing ones with `workers` processes, `chunk` structures a task, and caching them."""
        keys = pl.Series("smiles", self._structures(list(smiles), workers), dtype=pl.String)
        want = keys.drop_nulls().unique()
        held = self.held(want)
        todo = want.filter(~want.is_in(held["smiles"].implode())).to_list()
        new = pl.DataFrame({"smiles": todo, "drawing": self._compute(todo, workers, chunk)}, schema=held.schema)
        table = pl.concat([held, new])
        return keys.to_frame().join(table, on="smiles", how="left", maintain_order="left")["drawing"].to_list()

    def held(self, smiles: pl.Series) -> pl.DataFrame:
        """(smiles, drawing) of the distinct canonical `smiles` the store holds, nothing computed."""
        found = self.found(smiles)
        rows = found["row"].to_numpy()
        cols = self.columns() if len(rows) else {}
        drawn: list[str | None] = [None] * len(rows)
        for i in np.argsort(rows).tolist():  # read the memory-mapped column in file order
            r = rows[i]
            drawn[i] = bytes(cols["drawing"][cols["off"][r]:cols["off"][r + 1]]).decode() or None
        return pl.DataFrame({"smiles": found["smiles"], "drawing": drawn}, schema={"smiles": pl.String, "drawing": pl.String})

    def _structures(self, smiles: list[str | None], workers: int) -> list[str | None]:
        if workers <= 1 or len(smiles) <= self.KEY_CHUNK:
            return [structure_smiles(s) for s in smiles]
        tasks = [(i, smiles[i:i + self.KEY_CHUNK]) for i in range(0, len(smiles), self.KEY_CHUNK)]
        out: list[str | None] = [None] * len(smiles)
        with mp.get_context("forkserver").Pool(min(workers, len(tasks))) as pool:
            for start, keys in pool.imap_unordered(_structure_task, tasks):
                out[start:start + len(keys)] = keys
        return out

    def _compute(self, smiles: list[str], workers: int, chunk: int) -> list[str | None]:
        """Drawings of the canonical `smiles` (none cached), added to the store every `COMMIT_ROWS`. Tasks are
        collected in completion order: a drawing's cost spans three orders of magnitude, and an in-order window would
        leave workers idle behind a slow task."""
        out: list[str | None] = [None] * len(smiles)
        if not smiles:
            return out
        tasks = [(i, smiles[i:i + chunk], self.max_tautomers) for i in range(0, len(smiles), chunk)]
        pending: list[int] = []
        start, done = time.monotonic(), 0

        def commit() -> None:
            nonlocal done
            if not pending:
                return
            rows = np.concatenate([np.arange(s, min(s + chunk, len(smiles))) for s in pending]).tolist()
            drawn = [(out[i] or "").encode() for i in rows]
            self.add([smiles[i] for i in rows], {"drawing": np.frombuffer(b"".join(drawn), np.uint8)},
                     {"off": np.array([len(d) for d in drawn], np.int64)})
            done += len(rows)
            pending.clear()
            if len(smiles) > self.COMMIT_ROWS:
                s = time.monotonic() - start
                print(f"{self.root.name}: drew {done:,} of {len(smiles):,} in {s:.0f}s, {done / s:.0f}/s, "
                      f"about {(len(smiles) - done) * s / done:.0f}s left", file=sys.stderr, flush=True)

        if workers <= 1 or len(tasks) == 1:  # one process: a pool would only add its start-up
            results = map(_drawing_task, tasks)
            pool = nullcontext()
        else:
            pool = mp.get_context("forkserver").Pool(min(workers, len(tasks)))
            results = pool.imap_unordered(_drawing_task, tasks)
        with pool:
            for first, drawn in results:
                out[first:first + len(drawn)] = drawn
                pending.append(first)
                if len(pending) * chunk >= self.COMMIT_ROWS:
                    commit()
            commit()
        return out


def canonical_drawings(smiles: Sequence[str | None], max_tautomers: int | None = None, workers: int = 1) -> list[str | None]:
    """`drawing_smiles` of each SMILES through the store every run shares (`CanonicalDrawings`): a structure is drawn
    once, project-wide."""
    return CanonicalDrawings(max_tautomers).drawings(smiles, workers)

def neutral_drawings(mol: Chem.Mol) -> Iterator[Chem.Mol]:
    """Other drawings of a charged `mol` of its metric key, fewest charged atoms first, one at a time: RDKit's
    uncharger (a protonation-state change it makes, a zwitterion's [NH+] and [O-] as the neutral amine and acid, is
    kept only if the key holds) and its resonance forms (the charges elsewhere, or none). A charge-separated
    drawing (an ylide [CH-][N+], [nH+] beside a carboxylate) is one compound drawn so; a vocabulary without those
    charged atoms can spell another form of it. Nothing for an uncharged `mol` or where every form changes the key."""
    def charged(m: Chem.Mol) -> int:
        return sum(a.GetFormalCharge() != 0 for a in m.GetAtoms())

    key, start = metric_key(Chem.MolToSmiles(mol)), charged(mol)
    if key is None or start == 0:
        return
    seen = {Chem.MolToSmiles(mol)}  # the drawing given is not another one
    forms = [_UNCHARGER.uncharge(mol)]
    for r in Chem.ResonanceMolSupplier(mol, Chem.ALLOW_CHARGE_SEPARATION):
        if r is not None:
            forms.append(Chem.Mol(r))
    for m in sorted(forms, key=charged):
        try:
            Chem.SanitizeMol(m)
        except (ValueError, RuntimeError):
            continue
        smiles = Chem.MolToSmiles(m)
        if charged(m) <= start and smiles not in seen and metric_key(smiles) == key:
            seen.add(smiles)
            yield m


def scorer_key(smiles: str) -> str | None:
    """The key the competition's scorer gives a submitted SMILES (docs/history/casmi-mean-reciprocal-rank.ipynb,
    `canonicalize_smiles_to_ik14`): InChIKey14 of the tautomer-canonical structure as drawn, stereo kept.

    It differs from `metric_key` where a drawn stereocentre steers the tautomer canonicalization (139 of 189,612
    drawings of W1's visible-test shortlist). Whatever must agree with the served file's own deduplication (the
    frozen W1 `top_answers` uses this key) uses this one."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(_TAUTOMER.Canonicalize(mol))[:14] or None
    except (ValueError, RuntimeError):
        return None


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
        parts.append(np.zeros(0, np.uint16) if mol is None else np.flatnonzero(gen.GetFingerprintAsNumPy(mol)).astype(np.uint16))
    idx = np.concatenate(parts) if parts else np.zeros(0, np.uint16)
    return idx, None, np.array([len(p) for p in parts], np.int64)


def pack_morgan(idx: np.ndarray, off: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Packed fingerprints (len(rows), MORGAN_BITS / 64) uint64 of CSR rows of on-bit indices."""
    starts = off[rows]
    lens = off[rows + 1] - starts
    out_start = np.cumsum(lens) - lens
    pos = np.arange(int(lens.sum()), dtype=np.int64) + np.repeat(starts - out_start, lens)
    bits = np.zeros((len(rows), MORGAN_BITS), bool)
    bits[np.repeat(np.arange(len(rows)), lens), idx[pos]] = True
    return np.packbits(bits, axis=1).view(np.uint64)


def _morgan_chunk(smiles: list[str | None]) -> np.ndarray:
    idx, _, lens = _morgan_bits_chunk(smiles)
    return pack_morgan(idx, np.concatenate([[0], np.cumsum(lens)]), np.arange(len(smiles)))


def morgan_cache() -> FingerprintCache:
    """Morgan bit fingerprints of candidate structures, cached across runs."""
    return FingerprintCache(CACHE / f"morgan{MORGAN_RADIUS}-{MORGAN_BITS}", _morgan_bits_chunk, val_dtype=None)


def morgan_fingerprints(smiles: list[str], workers: int = 1, chunk: int = 8192) -> np.ndarray:
    """Packed Morgan bit fingerprints, (n, MORGAN_BITS / 64) uint64; unparsable molecules get zero rows."""
    if workers <= 1 or len(smiles) <= chunk:
        return _morgan_chunk(smiles)
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(_morgan_chunk, parts)))


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)) Tanimoto similarities between packed fingerprints (zero when both are empty)."""
    inter = np.bitwise_count(a[:, None, :] & b[None]).sum(-1, dtype=np.int32)
    union = np.bitwise_count(a).sum(1, dtype=np.int32)[:, None] + np.bitwise_count(b).sum(1, dtype=np.int32)[None] - inter
    return inter / np.maximum(union, 1)
