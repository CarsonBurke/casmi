from __future__ import annotations

import hashlib
from collections.abc import Container, Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field
from functools import cache, cached_property, lru_cache
from pathlib import Path
from typing import ClassVar, NamedTuple

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc  # noqa: F401
from numba import njit
from rdkit import Chem

from casmi.core.chem import _TAUTOMER, hill, metric_key, parse_formula
from casmi.models.generate.cuts import HYDROGEN, couple, cut_pieces, sites, standardise
from casmi.models.generate.exchange import Vocabulary, load_vocabulary
from casmi.core.structure.certify import atom_label, certificates, csr_of
from casmi.core.structure.skeleton import skeleton_digest, skeleton_of  # noqa: F401  (this module's API too)

BUDGET = (300, 100, 100)
EXCHANGES = 16

SeedCuts = tuple[tuple[str, str, int, str], ...]


class Product(NamedTuple):
    key: str | None
    skel: int
    ident: int
    seed: int
    depth: int
    sub: str
    cores: int
    rate: float = 0.0
    core: str = ""
    site: int = -1

    @property
    def smiles(self) -> str | None:
        return couple(self.core, (self.sub,))


class Rates:
    def __init__(self, a: Iterable[str], b: Iterable[str], rate: np.ndarray):
        a, b = pl.Series("a", a, dtype=pl.String), pl.Series("b", b, dtype=pl.String)
        subs = pl.concat([a, b]).unique(maintain_order=True)
        self.names = subs
        self.ids = {sub: n for n, sub in enumerate(subs.to_list())}
        index = pl.Enum(subs)
        code = self._code(a.cast(index).to_physical().to_numpy().astype(np.int64), b.cast(index).to_physical().to_numpy().astype(np.int64))
        order = np.argsort(code)
        self.code, self.rate = code[order], np.asarray(rate, np.float32)[order]

    @staticmethod
    def _code(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a << 32 | b

    @classmethod
    def load(cls, path: Path) -> Rates:
        table = pl.read_parquet(path)
        return cls(table["a"], table["b"], table["rate"].to_numpy())

    def of(self, old: list[str], new: list[str]) -> np.ndarray:
        ids = self.ids
        code = self._code(np.fromiter((ids.get(s, -1) for s in old), np.int64, len(old)),
                          np.fromiter((ids.get(s, -1) for s in new), np.int64, len(new)))
        at = np.minimum(np.searchsorted(self.code, code), len(self.code) - 1)
        return np.where(self.code[at] == code, self.rate[at], np.float32(0)) if len(self.code) else np.zeros(len(code), np.float32)


def cuts(smiles: str) -> tuple[str | None, SeedCuts]:
    seed = seed_of(smiles)
    return (None, ()) if seed is None else (seed.key, seed.cuts)


_BOND = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
_OTHER_BOND = 5
_H_SHIFT = 13
_BOND_SINGLE = 1


def graph_arrays(mol: Chem.Mol, skip: Container[int] = ()) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    atoms = [a for a in mol.GetAtoms() if a.GetIdx() not in skip]
    place = {a.GetIdx(): n for n, a in enumerate(atoms)}
    label = atom_label([a.GetAtomicNum() for a in atoms], [a.GetFormalCharge() for a in atoms], [a.GetTotalNumHs() for a in atoms],
                       [a.GetNumRadicalElectrons() for a in atoms], [a.GetIsotope() for a in atoms])
    bonds = [(place[b.GetBeginAtomIdx()], place[b.GetEndAtomIdx()], _BOND.get(b.GetBondType(), _OTHER_BOND)) for b in mol.GetBonds()
             if b.GetBeginAtomIdx() in place and b.GetEndAtomIdx() in place]
    table = np.array(bonds, np.int64).reshape(-1, 3)
    return label, np.array([a.GetAtomicNum() for a in atoms], np.int64), np.ascontiguousarray(table[:, :2]), np.ascontiguousarray(table[:, 2])


def _smiles_digest(smiles: str) -> int:
    return int.from_bytes(hashlib.blake2b(smiles.encode(), digest_size=8).digest(), "little")


def digests(mol: Chem.Mol) -> tuple[int, int]:
    label, element, ends, bond = graph_arrays(mol)
    cert, ident, _, _ = certificates(label, element, ends, bond)
    return int(ident) if len(cert) else _smiles_digest(Chem.MolToSmiles(mol)), skeleton_of(mol)


def database_identities(smiles: str) -> tuple[int, int]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0, 0
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)
    drawn = digests(mol)[0]
    try:
        return drawn, digests(_TAUTOMER.Canonicalize(mol))[0]
    except (ValueError, RuntimeError):
        return drawn, drawn


@njit(cache=True)
def _keeps(n: int, ends: np.ndarray, attach: np.ndarray, lost: np.ndarray) -> np.ndarray:
    off, nbr, _ = csr_of(n, ends, np.zeros(len(ends), np.int64))
    keep = np.ones((len(attach), n), np.bool_)
    stack = np.empty(n, np.int64)
    for c in range(len(attach)):
        if lost[c] < 0:
            continue
        keep[c, lost[c]] = False
        stack[0], top = lost[c], 1
        while top:
            top -= 1
            v = stack[top]
            for e in range(off[v], off[v + 1]):
                w = nbr[e]
                if keep[c, w] and not (v == lost[c] and w == attach[c]):
                    keep[c, w] = False
                    stack[top] = w
                    top += 1
    return keep


@njit(cache=True)
def _assemble(label: np.ndarray, element: np.ndarray, ends: np.ndarray, bond: np.ndarray, keep: np.ndarray, attach: int,
              hydrogens: int, s_label: np.ndarray, s_element: np.ndarray, s_ends: np.ndarray, s_bond: np.ndarray,
              s_end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(label)
    place = np.full(n, -1, np.int64)
    k = 0
    for v in range(n):
        if keep[v]:
            place[v] = k
            k += 1
    size = k + len(s_label)
    out_label, out_element = np.empty(size, np.int64), np.empty(size, np.int64)
    for v in range(n):
        if keep[v]:
            out_label[place[v]], out_element[place[v]] = label[v], element[v]
    out_label[place[attach]] += hydrogens << _H_SHIFT
    out_label[k:], out_element[k:] = s_label, s_element
    m = 0
    for e in range(len(bond)):
        m += keep[ends[e, 0]] and keep[ends[e, 1]]
    m += len(s_bond) + (s_end >= 0)
    out_ends, out_bond = np.empty((m, 2), np.int64), np.empty(m, np.int64)
    m = 0
    for e in range(len(bond)):
        if keep[ends[e, 0]] and keep[ends[e, 1]]:
            out_ends[m, 0], out_ends[m, 1], out_bond[m] = place[ends[e, 0]], place[ends[e, 1]], bond[e]
            m += 1
    for e in range(len(s_bond)):
        out_ends[m, 0], out_ends[m, 1], out_bond[m] = k + s_ends[e, 0], k + s_ends[e, 1], s_bond[e]
        m += 1
    if s_end >= 0:
        out_ends[m, 0], out_ends[m, 1], out_bond[m] = place[attach], k + s_end, _BOND_SINGLE
    return out_label, out_element, out_ends, out_bond


@njit(cache=True)
def _product(label, element, ends, bond, keep, attach, hydrogens, s_label, s_element, s_ends, s_bond, s_end):  # noqa: ANN001, ANN202
    a, b, c, d = _assemble(label, element, ends, bond, keep, attach, hydrogens, s_label, s_element, s_ends, s_bond, s_end)
    return certificates(a, b, c, d)


def product_graph(seed: Seed, site: int, sub: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return _assemble(seed.label, seed.element, seed.ends, seed.bond, seed.keep[site], int(seed.attach[site]),
                     int(sub == HYDROGEN) - int(seed.lost[site] < 0), *substituent(sub))


@dataclass(eq=False)
class Seed:
    key: str | None
    cuts: SeedCuts
    label: np.ndarray
    element: np.ndarray
    ends: np.ndarray
    bond: np.ndarray
    attach: np.ndarray
    lost: np.ndarray
    stored: tuple[SeedGraphs, int] | None = None

    @cached_property
    def plain(self) -> bool:
        return _plain(self.label, self.element)

    @cached_property
    def keep(self) -> np.ndarray:
        return _keeps(len(self.label), self.ends, self.attach, self.lost)

    @cached_property
    def _codes(self) -> dict[int, tuple]:
        return {}

    def code(self, tables: _Tables) -> _Code:
        if self.stored is not None:
            return self.stored[0].code(self.stored[1], tables)
        found = self._codes.get(id(tables))
        if found is None or found[0] is not tables:
            found = self._codes[id(tables)] = (tables, _code_of(self.cuts, tables))
        return found[1]


def seed_of_mol(key: str | None, mol: Chem.Mol) -> Seed:
    bonds, hydrogens = sites(mol)
    found: dict = {}
    for b in bonds:
        bond = mol.GetBondWithIdx(b)
        a, z = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        for c, atoms in cut_pieces(mol, bonds=(b,)):
            found.setdefault(c, (a, z) if a in atoms else (z, a))
    for a in hydrogens:
        for c, _ in cut_pieces(mol, hydrogens=(a,)):
            found.setdefault(c, (a, -1))
    where = np.array(list(found.values()), np.int64).reshape(-1, 2)
    return Seed(key, tuple((c.core, c.subs[0], c.n_core, c.core_formula) for c in found), *graph_arrays(mol),
                np.ascontiguousarray(where[:, 0]), np.ascontiguousarray(where[:, 1]))


@lru_cache(maxsize=8192)
def seed_of(smiles: str) -> Seed | None:
    std = standardise(smiles)
    mol = Chem.MolFromSmiles(std[0]) if std is not None else None
    return None if mol is None else seed_of_mol(std[1], mol)


_ISOTOPE_SHIFT = 21


def _plain(label: np.ndarray, element: np.ndarray) -> bool:
    return not (element == 1).any() and not (label >> _ISOTOPE_SHIFT).any()


_NO_ATOMS = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 2), np.int64), np.zeros(0, np.int64), -1)


@cache
def substituent(sub: str) -> tuple | None:
    if sub == HYDROGEN:
        return _NO_ATOMS
    mol = Chem.MolFromSmiles(sub)
    marks = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0] if mol is not None else []
    if len(marks) != 1 or marks[0].GetDegree() != 1 or len(Chem.GetMolFrags(mol)) != 1:
        return None
    end = marks[0].GetNeighbors()[0].GetIdx()
    return (*graph_arrays(mol, {marks[0].GetIdx()}), end - (end > marks[0].GetIdx()))


@dataclass(frozen=True)
class Order:
    rates: Rates
    library: Rates | None = None
    prior: Mapping[str, float] | None = None

    @classmethod
    def load(cls, vocabulary: Path, rates: Path, library: Path | None = None) -> Order:
        table = pl.read_parquet(vocabulary, columns=["sub", "share"])
        return cls(Rates.load(rates), None if library is None else Rates.load(library), dict(zip(table["sub"].to_list(), table["share"].to_list(), strict=True)))


@lru_cache(maxsize=1 << 16)
def _atoms(formula: str) -> dict[str, int]:
    return parse_formula(formula)


SUBSTITUENTS = "substituents.parquet"
SUB_SCHEMA = {"sub": pl.String, "label": pl.List(pl.Int64), "ends": pl.List(pl.Int16), "bond": pl.List(pl.Int8), "end": pl.Int16}


def substituent_table(subs: Iterable[str]) -> pl.DataFrame:
    rows = [(s, part[0].tolist(), part[2].ravel().tolist(), part[3].tolist(), part[4]) for s in subs if (part := substituent(s)) is not None]
    return pl.DataFrame(rows, schema=SUB_SCHEMA, orient="row")


def write_substituents(tables: Path) -> int:
    subs = pl.read_parquet(tables / "vocabulary.parquet", columns=["sub"])["sub"].unique().sort().to_list()
    table = substituent_table(subs)
    table.write_parquet(tables / f"{SUBSTITUENTS}.tmp")
    (tables / f"{SUBSTITUENTS}.tmp").rename(tables / SUBSTITUENTS)
    return table.height


def _csr(parts: Sequence[np.ndarray], dtype: type, width: int = 0) -> tuple[np.ndarray, np.ndarray]:
    sizes = [len(p) for p in parts]
    values = np.concatenate([np.asarray(p, dtype).reshape(-1, width) if width else np.asarray(p, dtype) for p in parts]) if parts else np.zeros((0, width) if width else 0, dtype)
    return np.r_[0, np.cumsum(sizes, dtype=np.int64)].astype(np.int64), values


class _Tables:
    def __init__(self, vocab: Vocabulary, order: Order, table: pl.DataFrame | None = None):
        self.subs = sorted({sub for entries in vocab.values() for sub, _, _ in entries})
        self.id = {sub: n for n, sub in enumerate(self.subs)}
        formulas = [f for f in vocab if hill(_atoms(f)) == f]
        self.alphabet = {e: n for n, e in enumerate(sorted({e for f in formulas for e in _atoms(f)}))}
        counts = np.array([[_atoms(f).get(e, 0) for e in self.alphabet] for f in formulas], np.int64).reshape(len(formulas), len(self.alphabet))
        self.radix = counts.max(0) + 1 if len(formulas) else np.ones(len(self.alphabet), np.int64)
        if np.log2(self.radix.astype(np.float64)).sum() > 62:
            raise ValueError("the vocabulary's formulas do not fit a 63-bit key")
        self.mult = np.cumprod(np.r_[1, self.radix[:-1]]).astype(np.int64)[:len(self.radix)]
        keys = counts @ self.mult
        order_by = np.argsort(keys, kind="stable")
        self.f_key = keys[order_by]
        entries = [vocab[formulas[i]] for i in order_by.tolist()]
        self.f_off = np.r_[0, np.cumsum([len(e) for e in entries], dtype=np.int64)].astype(np.int64)
        flat = [x for e in entries for x in e]
        self.f_sub = np.array([self.id[sub] for sub, _, _ in flat], np.int64)
        self.f_n = np.array([n for _, n, _ in flat], np.int64)
        self.f_count = np.array([c for _, _, c in flat], np.int64)
        self.rates = [(t, np.array([t.ids.get(s, -1) for s in self.subs], np.int64)) for t in (order.rates, order.library) if t is not None]
        self.prior = None if order.prior is None else np.array([order.prior.get(s, 0.0) for s in self.subs], np.float64)
        self.hydrogen = self.id.get(HYDROGEN, -1)
        self.outside: dict[tuple, int] = {(): 0}
        self._formulas: dict[str, tuple[np.ndarray, int]] = {}
        self.graphs = self._graphs(table)
        self.held = (vocab, order)

    def _graphs(self, table: pl.DataFrame | None) -> tuple:
        parts: dict[str, tuple] = {}
        if table is None:
            parts = {s: part for s in self.subs if (part := substituent(s)) is not None}
        else:
            for s, label, ends, bond, end in table.filter(pl.col("sub").is_in(self.subs)).iter_rows():
                parts[s] = (np.array(label, np.int64), None, np.array(ends, np.int64).reshape(-1, 2), np.array(bond, np.int64), int(end))
        empty = _NO_ATOMS
        got = [parts.get(s, empty) for s in self.subs]
        off, label = _csr([g[0] for g in got], np.int64)
        boff, ends = _csr([g[2] for g in got], np.int64, 2)
        _, bond = _csr([g[3] for g in got], np.int64)
        ok = np.array([s in parts for s in self.subs], np.bool_)
        plain = np.array([s in parts and _plain(g[0], g[0] & 0xFF) for s, g in zip(self.subs, got, strict=True)], np.bool_)
        return (off, label, label & 0xFF, boff, ends, bond, np.array([g[4] for g in got], np.int64), ok, plain)

    def formula(self, formula: str) -> tuple[np.ndarray, int]:
        found = self._formulas.get(formula)
        if found is None:
            vec, other = np.zeros(len(self.alphabet), np.int64), []
            for element, n in _atoms(formula).items():
                at = self.alphabet.get(element)
                if at is None:
                    other.append((element, n))
                else:
                    vec[at] = n
            other = tuple(sorted(other))
            found = self._formulas[formula] = (vec, self.outside.setdefault(other, len(self.outside)))
        return found


_TABLES: dict[tuple[int, int], _Tables] = {}


def _tables(vocab: Vocabulary, order: Order, table: pl.DataFrame | None = None) -> _Tables:
    key = (id(vocab), id(order))
    found = _TABLES.get(key)
    if found is None or found.held[0] is not vocab or found.held[1] is not order:
        found = _TABLES[key] = _Tables(vocab, order, table)
    return found


@dataclass
class _Code:
    space: int | None
    core: np.ndarray
    site: np.ndarray
    old: np.ndarray
    old_rates: list[np.ndarray]
    n: np.ndarray
    vec: np.ndarray
    out: np.ndarray


def _ranges(off: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = off[rows].astype(np.int64)
    sizes = off[rows + 1].astype(np.int64) - lo
    return np.arange(int(sizes.sum()), dtype=np.int64) + np.repeat(lo - (np.cumsum(sizes) - sizes), sizes), sizes


def _first(core: np.ndarray) -> np.ndarray:
    if not len(core):
        return np.zeros(0, np.int64)
    _, first, inverse = np.unique(core, return_index=True, return_inverse=True)
    return first[inverse].astype(np.int64)


def _code_of(cuts: SeedCuts, tables: _Tables) -> _Code:
    cores = [c for c, _, _, _ in cuts]
    places: dict[str, int] = {}
    site = np.array([places.setdefault(c, i) for i, c in enumerate(cores)], np.int64)
    olds = [s for _, s, _, _ in cuts]
    coded = [tables.formula(f) for _, _, _, f in cuts]
    return _Code(None, np.zeros(len(cuts), np.int64), site, np.array([tables.id.get(s, -1) for s in olds], np.int64),
                 [np.array([t.ids.get(s, -1) for s in olds], np.int64) for t, _ in tables.rates], np.array([n for _, _, n, _ in cuts], np.int64),
                 np.array([v for v, _ in coded], np.int64).reshape(len(cuts), len(tables.alphabet)), np.array([o for _, o in coded], np.int64))


@dataclass
class SeedSet:
    seeds: list[Seed | None]
    library: np.ndarray
    cut_seed: np.ndarray
    cut_site: np.ndarray
    cut_core: np.ndarray
    cut_order: np.ndarray
    cut_old: np.ndarray
    cut_rates: list[np.ndarray]
    cut_n: np.ndarray
    cut_vec: np.ndarray
    cut_out: np.ndarray
    excess: np.ndarray | None
    kernel: tuple = field(repr=False)


def _cat_codes(codes: Sequence[_Code], width: int, rates: int) -> _Code:
    def cat(name: str) -> np.ndarray:
        return np.concatenate([getattr(c, name) for c in codes]).astype(np.int64) if codes else np.zeros(0, np.int64)

    spaces = {c.space for c in codes}
    return _Code(spaces.pop() if len(spaces) == 1 else None, cat("core"), cat("site"), cat("old"),
                 [np.concatenate([c.old_rates[k] for c in codes]).astype(np.int64) if codes else np.zeros(0, np.int64) for k in range(rates)],
                 cat("n"), np.concatenate([c.vec for c in codes]).astype(np.int64) if codes else np.zeros((0, width), np.int64), cat("out"))


def _seed_set(seeds: Sequence[Seed | None], library: Sequence[bool], tables: _Tables) -> SeedSet:
    given: set = set()
    counted: list[tuple[int, Seed]] = []
    for rank, seed in enumerate(seeds):
        token = seed.key if seed is not None else None
        if token in given:
            continue
        given.add(token)
        if seed is not None:
            counted.append((rank, seed))
    width = len(tables.alphabet)
    stores = {id(seed.stored[0]) if seed.stored is not None else None for _, seed in counted}
    if len(stores) == 1 and None not in stores:
        code, sizes = counted[0][1].stored[0].codes(np.array([seed.stored[1] for _, seed in counted], np.int64), tables)
    else:
        codes = [seed.code(tables) for _, seed in counted]
        code, sizes = _cat_codes(codes, width, len(tables.rates)), np.array([len(c.core) for c in codes], np.int64)
    position = np.repeat(np.arange(len(counted), dtype=np.int64), sizes)
    carried = code.old >= 0
    carriers = np.bincount(np.unique(position[carried] * len(tables.subs) + code.old[carried]) % max(len(tables.subs), 1), minlength=len(tables.subs))
    excess = None if tables.prior is None else np.maximum(carriers / max(len(given), 1) - tables.prior, 0.0).astype(np.float32)
    if code.space is not None:
        core = order = code.core
    else:
        strings = [cut[0] for _, seed in counted for cut in seed.cuts]
        core = order = np.unique(np.array(strings, dtype=object), return_inverse=True)[1].astype(np.int64) if strings else np.zeros(0, np.int64)
    library = np.array([r < len(library) and bool(library[r]) for r in range(len(seeds))], np.bool_)
    return SeedSet(list(seeds), library, np.repeat(np.array([r for r, _ in counted], np.int64), sizes), code.site, core, order,
                   code.old, code.old_rates, code.n, code.vec, code.out, excess, _kernel_seeds(seeds))


def _kernel_seeds(seeds: Sequence[Seed | None]) -> tuple:
    got = [s for s in seeds]
    off, label = _csr([s.label if s else np.zeros(0) for s in got], np.int64)
    _, element = _csr([s.element if s else np.zeros(0) for s in got], np.int64)
    boff, ends = _csr([s.ends if s else np.zeros((0, 2)) for s in got], np.int64, 2)
    _, bond = _csr([s.bond if s else np.zeros(0) for s in got], np.int64)
    coff, attach = _csr([s.attach if s else np.zeros(0) for s in got], np.int64)
    _, lost = _csr([s.lost if s else np.zeros(0) for s in got], np.int64)
    koff, keep = _csr([s.keep.ravel() if s else np.zeros(0) for s in got], np.bool_)
    plain = np.array([s is not None and s.plain for s in got], np.bool_)
    return off, label, element, boff, ends, bond, coff, attach, lost, koff, keep, plain


def _rates(table: Rates, local: np.ndarray, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    if not len(table.code):
        return np.zeros(len(new), np.float32)
    code = table._code(old, local[new])
    at = np.minimum(np.searchsorted(table.code, code), len(table.code) - 1)
    return np.where(table.code[at] == code, table.rate[at], np.float32(0))


@njit(cache=True)
def _scores(core: np.ndarray, sub: np.ndarray, rank: np.ndarray, rate: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(order)
    first = np.empty(n, np.int64)
    score = np.empty(n, np.float64)
    best = np.empty(n, np.int64)
    k = -1
    i = 0
    while i < n:
        e = order[i]
        if k < 0 or core[e] != core[first[k]] or sub[e] != sub[first[k]]:
            k += 1
            first[k], score[k], best[k] = e, 0.0, rank[e]
        top = 0.0
        j = i
        while j < n and core[order[j]] == core[e] and sub[order[j]] == sub[e] and rank[order[j]] == rank[e]:
            top = max(top, rate[order[j]])
            j += 1
        score[k] += top / (rank[e] + 1)
        i = j
    return first[:k + 1], score[:k + 1], best[:k + 1]


@dataclass
class Exchanges:
    seed: np.ndarray
    site: np.ndarray
    sub: np.ndarray
    score: np.ndarray
    count: np.ndarray
    cut: np.ndarray

    def __len__(self) -> int:
        return len(self.seed)


def _exchanges(seeds: SeedSet, formula: str, tables: _Tables) -> Exchanges:
    vec, out = tables.formula(formula)
    need = vec[None, :] - seeds.cut_vec
    ok = (seeds.cut_out == out) & (need >= 0).all(1) & (need < tables.radix).all(1)
    key = need @ tables.mult
    at = np.minimum(np.searchsorted(tables.f_key, key), max(len(tables.f_key) - 1, 0))
    ok &= (tables.f_key[at] == key) if len(tables.f_key) else False
    cut = np.flatnonzero(ok)
    f = at[cut]
    sizes = tables.f_off[f + 1] - tables.f_off[f]
    cut = np.repeat(cut, sizes)
    entry = np.arange(int(sizes.sum()), dtype=np.int64) + np.repeat(tables.f_off[f] - (np.cumsum(sizes) - sizes), sizes)
    sub = tables.f_sub[entry]
    keep = (tables.f_n[entry] <= seeds.cut_n[cut]) & (sub != seeds.cut_old[cut])
    cut, sub, count = cut[keep], sub[keep], tables.f_count[entry[keep]]
    rank = seeds.cut_seed[cut]
    (main, local), *rest = tables.rates
    rate = _rates(main, local, seeds.cut_rates[0][cut], sub)
    if rest and seeds.library.any():
        (lib, lib_local), = rest
        rate = np.where(seeds.library[rank], _rates(lib, lib_local, seeds.cut_rates[1][cut], sub), rate)
    if seeds.excess is not None:
        rate = rate + seeds.excess[sub]
    core = seeds.cut_core[cut]
    first, score, best = _scores(core, sub, rank, rate.astype(np.float64), np.lexsort((rank, sub, core)))
    c, s = cut[first], sub[first]
    place = np.lexsort((s, seeds.cut_order[c], -count[first], best, -score))
    return Exchanges(best[place], seeds.cut_site[c[place]], s[place], score[place], count[first][place], c[place])


_FULL, _END, _RDKIT, _KEY = 0, 1, 2, 3
_FRESH, _GIVEN, _SKIP, _KEEP, _DROP = 0, 1, 2, 3, 4


@njit(cache=True)
def _member(values: np.ndarray, x: np.uint64) -> bool:
    at = np.searchsorted(values, x)
    return at < len(values) and values[at] == x


@njit(cache=True)
def _insert(seen: np.ndarray, x: np.uint64) -> bool:
    if x == 0:
        new = seen[-1] == 0
        seen[-1] = 1
        return new
    mask = np.uint64(len(seen) - 2)
    at = x & mask
    while seen[at] != 0:
        if seen[at] == x:
            return False
        at = (at + np.uint64(1)) & mask
    seen[at] = x
    return True


@njit(cache=True)
def _make(ex_seed, ex_site, ex_sub, at, stop, want, s_off, s_label, s_element, s_boff, s_ends, s_bond, s_coff, s_attach,  # noqa: ANN001, ANN201, PLR0913
          s_lost, s_koff, s_keep, s_plain, u_off, u_label, u_element, u_boff, u_ends, u_bond, u_end, u_ok, u_plain, hydrogen,
          known, blocked, masks, seen, out_ex, out_skel, out_ident, state, pending):
    while at < stop:
        if state[0] >= want:
            return at, _FULL
        mode = state[3]
        state[3] = _FRESH
        if mode in (_SKIP, _DROP):
            at += 1
            continue
        if mode in (_KEEP, _GIVEN):
            ident, skel = pending[0], pending[1]
        else:
            s, u = ex_seed[at], ex_sub[at]
            if not u_ok[u]:
                at += 1
                continue
            if not (s_plain[s] and u_plain[u]):
                return at, _RDKIT
            site = ex_site[at]
            c = s_coff[s] + site
            a0, a1 = s_off[s], s_off[s + 1]
            k0 = s_koff[s] + site * (a1 - a0)
            hydrogens = (1 if u == hydrogen else 0) - (1 if s_lost[c] < 0 else 0)
            cert, ident, skel, refused = _product(s_label[a0:a1], s_element[a0:a1], s_ends[s_boff[s]:s_boff[s + 1]], s_bond[s_boff[s]:s_boff[s + 1]],
                                                  s_keep[k0:k0 + a1 - a0], s_attach[c], hydrogens, u_label[u_off[u]:u_off[u + 1]],
                                                  u_element[u_off[u]:u_off[u + 1]], u_ends[u_boff[u]:u_boff[u + 1]], u_bond[u_boff[u]:u_boff[u + 1]], u_end[u])
            if len(cert) == 0 or refused:
                return at, _RDKIT
        if mode != _KEEP:
            if not _insert(seen, ident):
                at += 1
                continue
            if _member(known, skel):
                pending[0], pending[1] = ident, skel
                return at, _KEY
        if masks:
            state[1] += 1
            if _member(blocked, skel):
                state[2] += 1
                at += 1
                continue
        n = state[0]
        out_ex[n], out_skel[n], out_ident[n] = at, skel, ident
        state[0] = n + 1
        at += 1
    return at, (_FULL if state[0] >= want else _END)


@dataclass
class Products:
    seeds: SeedSet
    subs: Sequence[str]
    seed: np.ndarray
    site: np.ndarray
    sub: np.ndarray
    depth: np.ndarray
    cores: np.ndarray
    rate: np.ndarray
    skel: np.ndarray
    ident: np.ndarray
    keys: dict[int, str]
    made: int | None = None
    drawing: str | None = None
    short: bool = False
    examined: int = 0
    checked: int = 0
    dropped: int = 0
    rdkit: int = 0
    menu: int = 0

    def __len__(self) -> int:
        return len(self.seed)

    def __getitem__(self, i: int) -> Product:
        seed, site = int(self.seed[i]), int(self.site[i])
        return Product(self.keys.get(i), int(self.skel[i]), int(self.ident[i]), seed, int(self.depth[i]), self.subs[int(self.sub[i])],
                       int(self.cores[i]), float(self.rate[i]), self.seeds.seeds[seed].cuts[site][0], site)

    def __iter__(self) -> Iterator[Product]:
        return (self[i] for i in range(len(self)))


def _rdkit(seed: Seed, site: int, sub: str) -> tuple[str | None, Chem.Mol | None]:
    smiles = couple(seed.cuts[site][0], (sub,))
    return smiles, Chem.MolFromSmiles(smiles) if smiles is not None and "." not in smiles else None


def _products(seeds: SeedSet, formula: str, count: int, tables: _Tables, exchanges: int | None, known: np.ndarray,
              named: Mapping[int, str], truth: str | None, skip: Set[str], blocked: np.ndarray | None) -> Products:
    ex = _exchanges(seeds, formula, tables)
    stop = len(ex) if exchanges is None else min(len(ex), exchanges)
    size = 1 << max(4, int(2 * stop + 1).bit_length())
    seen = np.zeros(size + 1, np.uint64)
    want = min(count, stop)
    out_ex, out_skel, out_ident = np.zeros(want, np.int64), np.zeros(want, np.uint64), np.zeros(want, np.uint64)
    state, pending = np.zeros(4, np.int64), np.zeros(2, np.uint64)
    keys: dict[int, str] = {}
    made, drawing = None, None
    masks = blocked is not None
    blocked = np.zeros(0, np.uint64) if blocked is None else blocked
    at, rdkit = 0, 0
    keyed: tuple[int, int, str] | None = None
    while True:
        at, why = _make(ex.seed, ex.site, ex.sub, at, stop, want, *seeds.kernel, *tables.graphs, tables.hydrogen, known, blocked, masks,
                        seen, out_ex, out_skel, out_ident, state, pending)
        if keyed is not None:
            place, exchange, key = keyed
            if state[0] > place and out_ex[place] == exchange:
                keys[place] = key
            keyed = None
        if why == _RDKIT:
            rdkit += 1
            seed, site, sub = seeds.seeds[int(ex.seed[at])], int(ex.site[at]), tables.subs[int(ex.sub[at])]
            smiles, mol = _rdkit(seed, site, sub)
            if mol is None:
                state[3] = _SKIP
                continue
            cert, ident, _, _ = certificates(*graph_arrays(mol))
            pending[0], pending[1] = int(ident) if len(cert) else _smiles_digest(smiles), skeleton_of(mol)
            state[3] = _GIVEN
        elif why == _KEY:
            key = named.get(int(pending[0]))
            smiles = None
            if key is None:
                rdkit += 1
                smiles, _ = _rdkit(seeds.seeds[int(ex.seed[at])], int(ex.site[at]), tables.subs[int(ex.sub[at])])
                key = metric_key(smiles) if smiles is not None else None
            if key is None:
                state[3] = _DROP
            elif key in skip and key != truth:
                state[1] += masks
                state[2] += masks
                state[3] = _DROP
            elif key == truth:
                if made is None:
                    made = int(state[0])
                    drawing = smiles or couple(seeds.seeds[int(ex.seed[at])].cuts[int(ex.site[at])][0], (tables.subs[int(ex.sub[at])],))
                state[3] = _DROP
            else:
                keyed = (int(state[0]), at, key)
                state[3] = _KEEP
        else:
            break
    n = int(state[0])
    place = out_ex[:n]
    return Products(seeds, tables.subs, ex.seed[place], ex.site[place], ex.sub[place], place, ex.count[place], ex.score[place],
                    out_skel[:n], out_ident[:n], keys, made, drawing, n < count and at < len(ex), at, int(state[1]), int(state[2]), rdkit, len(ex))


@dataclass(frozen=True)
class Generator:
    vocab: Vocabulary
    order: Order
    substituents: pl.DataFrame | None = None

    FILES: ClassVar[tuple[str, ...]] = ("vocabulary.parquet", "rates.parquet", "rates_lib.parquet", SUBSTITUENTS)

    @classmethod
    def load(cls, tables: Path) -> Generator:
        vocabulary, rates, library, substituents = (tables / name for name in cls.FILES)
        return cls(load_vocabulary(vocabulary), Order.load(vocabulary, rates, library), pl.read_parquet(substituents))

    @property
    def tables(self) -> _Tables:
        return _tables(self.vocab, self.order, self.substituents)

    def seeds(self, seeds: Sequence[str | Seed | None], library: Sequence[bool] = ()) -> SeedSet:
        return _seed_set([seed_of(s) if isinstance(s, str) else s for s in seeds], library, self.tables)

    def exchanges(self, seeds: SeedSet | Sequence[str | Seed | None], formula: str, library: Sequence[bool] = ()) -> Exchanges:
        return _exchanges(seeds if isinstance(seeds, SeedSet) else self.seeds(seeds, library), formula, self.tables)

    def products(self, seeds: SeedSet | Sequence[str | Seed | None], formula: str, count: int, *, exchanges: int | None = -1,
                 known: Iterable[int] = (), named: Mapping[int, str] | None = None, truth: str | None = None, skip: Set[str] = frozenset(),
                 blocked: np.ndarray | None = None, library: Sequence[bool] = ()) -> Products:
        tables = self.tables
        made = seeds if isinstance(seeds, SeedSet) else self.seeds(seeds, library)
        limit = EXCHANGES * count if exchanges == -1 else exchanges
        return _products(made, formula, count, tables, limit, np.unique(np.fromiter(known, np.uint64)), named or {}, truth, skip,
                         None if blocked is None else np.asarray(blocked, np.uint64))


def ranked(seeds: Sequence[str | Seed | None], formula: str, vocab: Vocabulary, order: Rates | Order, known: Iterable[int] = (),
           skip: Set[str] = frozenset(), library: Sequence[bool] = ()) -> Iterator[Product]:
    generator = Generator(vocab, order if isinstance(order, Order) else Order(order))
    made = generator.seeds(seeds, library)
    return iter(generator.products(made, formula, len(generator.exchanges(made, formula)), exchanges=None, known=known, skip=skip))


def ordered(seeds: Sequence[str | Seed | None], formula: str, vocab: Vocabulary, order: Rates | Order,
            library: Sequence[bool] = ()) -> list[tuple[tuple[str, str], list]]:
    generator = Generator(vocab, order if isinstance(order, Order) else Order(order))
    made = generator.seeds(seeds, library)
    ex, subs = generator.exchanges(made, formula), generator.tables.subs
    return [((made.seeds[b].cuts[t][0], subs[s]), [x, b, n]) for b, t, s, x, n in
            zip(ex.seed.tolist(), ex.site.tolist(), ex.sub.tolist(), ex.score.tolist(), ex.count.tolist(), strict=True)]


def smiles_hash(smiles: str) -> int:
    return int.from_bytes(hashlib.blake2b(smiles.encode(), digest_size=8).digest(), "little")


CODED = ("core", "sub", "formula")


def encode_structures(table: pa.Table) -> pa.Table:
    table = table.sort_by("hash").combine_chunks()
    for name in CODED:
        column = pa.concat_arrays(table[name].chunks) if table[name].num_chunks else pa.array([], table.schema.field(name).type)
        values = column.flatten()
        values = values.cast(pa.string()) if pa.types.is_dictionary(values.type) else values
        names = pc.unique(values)
        names = names.take(pc.sort_indices(names))
        coded = pa.DictionaryArray.from_arrays(pc.index_in(values, value_set=names).cast(pa.int32()), names)
        offsets = pc.subtract(column.offsets, column.offsets[0]) if len(column) else pa.array([0], pa.int32())
        table = table.set_column(table.schema.get_field_index(name), name, pa.ListArray.from_arrays(offsets, coded))
    return table.combine_chunks()


def _string_buffers(strings: pa.Array) -> tuple[np.ndarray, memoryview]:
    _, off, data = strings.buffers()
    offsets = np.frombuffer(off, np.int32)[strings.offset:strings.offset + len(strings) + 1]
    return offsets, memoryview(data)


class _StoredCuts(Sequence):
    def __init__(self, graphs: SeedGraphs, at: int):
        self.graphs, self.at = graphs, at

    @cached_property
    def cuts(self) -> SeedCuts:
        return self.graphs.cuts(self.at)

    def __len__(self) -> int:
        lo, hi = self.graphs.cut_range(self.at)
        return hi - lo

    def __getitem__(self, i):  # noqa: ANN001, ANN204
        if isinstance(i, slice):
            return self.cuts[i]
        if "cuts" in self.__dict__:
            return self.cuts[i]
        n = len(self)
        if not -n <= i < n:
            raise IndexError(i)
        return self.graphs.cut(self.at, i % n)

    def __eq__(self, other: object) -> bool:
        return tuple(self.cuts) == tuple(other) if isinstance(other, Sequence) else NotImplemented

    __hash__ = None


class SeedGraphs:
    FILES: ClassVar[tuple[str, ...]] = ("structures.arrow",)

    def __init__(self, path: Path):
        self.path = Path(path)
        table = pa.ipc.open_file(pa.memory_map(str(self.path / self.FILES[0]))).read_all()
        self.table = table.combine_chunks() if table.num_rows else table.schema.empty_table()
        if not pa.types.is_dictionary(self.table.schema.field("core").type.value_type):
            raise ValueError(f"{path}: structures.arrow is not in `encode_structures`' form")
        self.hash = self.table["hash"].to_numpy()
        self.lists = {name: self._flat(name) for name in ("label", "ends", "bond", "attach", "lost", "atoms")}
        self.coded = {}
        for name in CODED:
            column = self.table[name].chunk(0)
            self.coded[name] = (column.offsets.to_numpy(), column.values.indices.to_numpy(), column.values.dictionary)
        self._text = {name: _string_buffers(self.coded[name][2]) for name in CODED}
        self._columns = {name: (*_string_buffers(self.table[name].chunk(0)), self.table[name].chunk(0).is_valid().to_numpy(zero_copy_only=False))
                         for name in ("smiles", "key", "std")}
        self._translations: dict[int, tuple] = {}

    def __reduce__(self) -> tuple:
        return _open_graphs, (self.path,)

    def _flat(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        column = self.table[name].chunk(0)
        return column.offsets.to_numpy(), column.values.to_numpy()

    def find(self, smiles: str) -> int:
        return int(self.find_hashes(np.array([smiles_hash(smiles)], np.uint64))[0])

    def find_hashes(self, hashes: np.ndarray) -> np.ndarray:
        at = np.minimum(np.searchsorted(self.hash, hashes), max(len(self.hash) - 1, 0))
        return np.where((self.hash[at] == hashes) if len(self.hash) else False, at, -1).astype(np.int64)

    def _get(self, name: str, at: int) -> np.ndarray:
        off, values = self.lists[name]
        return values[off[at]:off[at + 1]]

    def cut_range(self, at: int) -> tuple[int, int]:
        off = self.coded["core"][0]
        return int(off[at]), int(off[at + 1])

    def _names(self, name: str, lo: int, hi: int) -> list[str]:
        off, data = self._text[name]
        codes = self.coded[name][1][lo:hi]
        return [str(data[a:b], "utf-8") for a, b in zip(off[codes].tolist(), off[codes + 1].tolist(), strict=True)]

    def cuts(self, at: int) -> SeedCuts:
        lo, hi = self.cut_range(at)
        return tuple(zip(self._names("core", lo, hi), self._names("sub", lo, hi), self._get("atoms", at).tolist(),
                         self._names("formula", lo, hi), strict=True))

    def cut(self, at: int, i: int) -> tuple[str, str, int, str]:
        lo = self.cut_range(at)[0] + i
        return (*self._names("core", lo, lo + 1), *self._names("sub", lo, lo + 1), int(self._get("atoms", at)[i]),
                *self._names("formula", lo, lo + 1))

    def _string(self, name: str, at: int) -> str | None:
        off, data, valid = self._columns[name]
        return str(data[off[at]:off[at + 1]], "utf-8") if valid[at] else None

    def key(self, at: int) -> str | None:
        return self._string("key", at)

    def smiles(self, at: int) -> str:
        return self._string("smiles", at)

    def std(self, at: int) -> str | None:
        return self._string("std", at)

    def seed(self, at: int) -> Seed | None:
        key = self.key(at)
        if key is None:
            return None
        label = self._get("label", at).astype(np.int64)
        return Seed(key, _StoredCuts(self, at), label, label & 0xFF, self._get("ends", at).astype(np.int64).reshape(-1, 2),
                    self._get("bond", at).astype(np.int64), self._get("attach", at).astype(np.int64), self._get("lost", at).astype(np.int64),
                    (self, at))

    def _translation(self, tables: _Tables, formulas: np.ndarray) -> tuple:
        found = self._translations.get(id(tables))
        if found is None or found[0] is not tables:
            subs = pl.Series("sub", self.coded["sub"][2].cast(pa.large_string()))
            ids = [subs.replace_strict(pl.Series(names, dtype=pl.String), np.arange(len(names), dtype=np.int64), default=-1, return_dtype=pl.Int64).to_numpy()
                   for names in [tables.subs, *(t.names for t, _ in tables.rates)]]
            n = len(self.coded["formula"][2])
            found = self._translations[id(tables)] = (tables, ids, np.zeros((n, len(tables.alphabet)), np.int64), np.zeros(n, np.int64), np.zeros(n, np.bool_))
        _, _, vec, out, made = found
        names = self.coded["formula"][2]
        for f in np.unique(formulas[~made[formulas]]).tolist():
            vec[f], out[f] = tables.formula(names[f].as_py())
            made[f] = True
        return found

    def code(self, at: int, tables: _Tables) -> _Code:
        return self.codes(np.array([at], np.int64), tables)[0]

    def codes(self, rows: np.ndarray, tables: _Tables) -> tuple[_Code, np.ndarray]:
        at, sizes = _ranges(self.coded["core"][0], rows)
        core = self.coded["core"][1][at].astype(np.int64)
        sub, formula = self.coded["sub"][1][at], self.coded["formula"][1][at]
        _, ids, vec, out, _ = self._translation(tables, np.asarray(formula, np.int64))
        start = np.repeat(np.cumsum(sizes) - sizes, sizes)
        site = _first(np.repeat(np.arange(len(rows), dtype=np.int64), sizes) << 32 | core) - start
        return (_Code(id(self), core, site, ids[0][sub], [i[sub] for i in ids[1:]], self.lists["atoms"][1][_ranges(self.lists["atoms"][0], rows)[0]].astype(np.int64),
                      vec[formula], out[formula]), sizes)


@cache
def _open_graphs(path: Path) -> SeedGraphs:
    return SeedGraphs(path)
