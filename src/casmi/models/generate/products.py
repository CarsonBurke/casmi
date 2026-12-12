"""Generated candidates of one formula in the order a budget cuts them.

`Generator.products` makes a list: every exchange of a substituent of the seeds that gives the formula is scored
before any product is made (the transformation rate of the substituent taken off into the one put on, `Rates`,
over the seed's rank + 1, summed over the seeds that share the core), and products are made best exchange first
until the list holds its count or the exchanges examined reach the work budget (`EXCHANGES` a product the list
may hold). The budget is a number of exchanges, not a time: a list is the same on any machine under any load.

Measured with the seeds a spectrum retrieves (eval C3, `data/tmp/reach_20261111/predictions.md`, M2): the truth
is within the first 25 products about twice as often under the rate order as seed by seed; by 300 products the
orders are within a few points. With seeds picked by the truth (M1) the rates add little: they sort the products
of unrelated seeds down, which retrieved lists are mostly made of.

A product is the seed's atoms its cut keeps and the substituent's, joined by one single bond (`product_graph`),
named by canonical certificates (`casmi.structure.certify`): one product per molecule as drawn (two tautomers of
one compound are two products), its skeleton digest (every drawing and tautomer of one metric key shares it) and
its identity digest. All of that is compiled code over arrays (`_make`): the vocabulary, rates and substituent
graphs are arrays once a process (`_Tables`), a seed's cuts are numbers (`SeedGraphs` stores them so; a seed made
from a SMILES is coded once), and a list is scored with array operations. Python runs per list and per seed,
and per product only where RDKit must: a seed or substituent with a hydrogen atom of its own or an isotope label,
a graph the certificate search refuses, and the metric key of a product whose skeleton the caller names (a
truth's: the key cannot tell apart what the skeleton does not, so every other product needs none).

Nothing here reads a truth. Imports `casmi.generate.cuts`, `casmi.generate.exchange`, `casmi.structure.certify`,
the skeleton digest of `casmi.structure.skeleton`, RDKit, polars, pyarrow, numba and numpy: shippable. Files
(`Generator.FILES`): the vocabulary (`exchange.load_vocabulary`, with `share`), the rate tables (`Rates.load`)
and the vocabulary's substituent graphs (`write_substituents`).
"""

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

from casmi.chem import _TAUTOMER, hill, metric_key, parse_formula
from casmi.generate.cuts import HYDROGEN, couple, cut_pieces, sites, standardise
from casmi.generate.exchange import Vocabulary, load_vocabulary
from casmi.structure.certify import atom_label, certificates, csr_of
from casmi.structure.skeleton import skeleton_digest, skeleton_of  # noqa: F401  (this module's API too)

# Products a list holds of a query's best formula, its second, its third: serving's budget, and the training rows'
# (`casmi.generate.reach`: the owner's formula, then its wrong formulas), so a model trains on the lists it is served.
BUDGET = (300, 100, 100)
# Exchanges a list may examine per product it may hold: its work budget. On the training rows' lists (parts 0-10
# of `casmi.generate.reach`, made under a CPU clock) a full list of 300 examined 358 exchanges at the median,
# 874 at the 99th percentile and 2,098 at most; one of 16 at most 208, one of 100 at most 359.
EXCHANGES = 16

SeedCuts = tuple[tuple[str, str, int, str], ...]  # (core, the substituent on it, core heavy atoms, core formula)


class Product(NamedTuple):
    key: str | None  # its metric key where the caller named its skeleton (`known`), else None
    skel: int  # digest of its heavy-atom skeleton certificate (`skeleton_digest`): every drawing of a key shares it
    ident: int  # digest of its identity certificate: products of one digest are one molecule as drawn
    seed: int  # index into the seeds given: the best-placed seed that makes it
    depth: int  # the place of its exchange among all the list's, scored
    sub: str  # the substituent put on
    cores: int  # that substituent's vocabulary count
    rate: float = 0.0  # its exchange's score
    core: str = ""  # the core it was put on (a canonical SMILES with the mark)
    site: int = -1  # the seed's first cut that core is (`Seed.attach`, `Seed.lost`): the product's graph is the
    # seed's atoms but those the cut takes off, then the substituent's (`product_graph`)

    @property
    def smiles(self) -> str | None:
        """The product as `couple` writes it (RDKit, a quarter of a millisecond: for the few that need it)."""
        return couple(self.core, (self.sub,))


class Rates:
    """How often the world's cores that carry substituent a also carry b at the same mark: rate(a -> b)."""

    def __init__(self, a: Iterable[str], b: Iterable[str], rate: np.ndarray):
        # Coded in polars: a table of millions of pairs is never a list of Python strings.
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
        """A table (a, b, rate): `data/tmp/reach_20261111/scripts/rates.py`'s, `vocab_wide.py`'s."""
        table = pl.read_parquet(path)
        return cls(table["a"], table["b"], table["rate"].to_numpy())

    def of(self, old: list[str], new: list[str]) -> np.ndarray:
        """rate(old[i] -> new[i]); 0 for a pair the world does not show."""
        ids = self.ids
        code = self._code(np.fromiter((ids.get(s, -1) for s in old), np.int64, len(old)),
                          np.fromiter((ids.get(s, -1) for s in new), np.int64, len(new)))
        at = np.minimum(np.searchsorted(self.code, code), len(self.code) - 1)
        return np.where(self.code[at] == code, self.rate[at], np.float32(0)) if len(self.code) else np.zeros(len(code), np.float32)


def cuts(smiles: str) -> tuple[str | None, SeedCuts]:
    """A seed's metric key and its single cuts; (None, ()) for a structure `cuts.standardise` rejects."""
    seed = seed_of(smiles)
    return (None, ()) if seed is None else (seed.key, seed.cuts)


_BOND = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
_OTHER_BOND = 5
_H_SHIFT = 13  # where `certify.atom_label` packs the hydrogen count
_BOND_SINGLE = 1


def graph_arrays(mol: Chem.Mol, skip: Container[int] = ()) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A molecule's atoms but `skip` as arrays: identity labels (`certify.atom_label`), atomic numbers, bonds
    (k, 2) between the atoms kept (renumbered in order) and bond labels (single 1, double 2, triple 3, aromatic 4)."""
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
    """(identity digest, skeleton digest) of a molecule as drawn, as `ranked` gives them a product: a structure
    is compared with products by these. Its identity digest is its drawing's (the certificate's; RDKit's
    canonical SMILES, hashed, where that is refused, as for a product); its skeleton digest is `skeleton_of`."""
    label, element, ends, bond = graph_arrays(mol)
    cert, ident, _, _ = certificates(label, element, ends, bond)
    return int(ident) if len(cert) else _smiles_digest(Chem.MolToSmiles(mol)), skeleton_of(mol)


def database_identities(smiles: str) -> tuple[int, int]:
    """A database structure's identity digests (`digests`) as drawn and as its metric's canonical tautomer, stereo
    and hydrogen atoms of its own removed as the metric removes them: a product (drawn stereo-free, hydrogens
    implicit) is that structure's compound when its identity digest is either. (0, 0): RDKit cannot read it."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0, 0
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)  # an [H] kept for a double bond's stereo is a hydrogen once the stereo is gone
    drawn = digests(mol)[0]
    try:
        return drawn, digests(_TAUTOMER.Canonicalize(mol))[0]
    except (ValueError, RuntimeError):
        return drawn, drawn


@njit(cache=True)
def _keeps(n: int, ends: np.ndarray, attach: np.ndarray, lost: np.ndarray) -> np.ndarray:
    """Per cut, the seed's atoms its core keeps: all but those reached from `lost` without crossing to `attach`."""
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
    """The product's arrays: the seed atoms the cut keeps (in seed order), then the substituent's, joined by one
    single bond from `attach` to `s_end` (none for a hydrogen, `s_end` < 0); `attach` gains `hydrogens` H."""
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
    """`_certificates` of `_assemble`'s product."""
    a, b, c, d = _assemble(label, element, ends, bond, keep, attach, hydrogens, s_label, s_element, s_ends, s_bond, s_end)
    return certificates(a, b, c, d)


def product_graph(seed: Seed, site: int, sub: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A product's arrays (`graph_arrays`' form) from its seed, the seed's cut (`Product.site`) and the substituent
    put on: the seed's atoms the cut keeps, in seed order, then the substituent's but its mark, in its order."""
    return _assemble(seed.label, seed.element, seed.ends, seed.bond, seed.keep[site], int(seed.attach[site]),
                     int(sub == HYDROGEN) - int(seed.lost[site] < 0), *substituent(sub))


@dataclass(eq=False)
class Seed:
    """A seed: its metric key, its single cuts (`SeedCuts`, as `cuts` writes them) and its graph (`graph_arrays`
    of the standardised structure the cuts are made from), with per cut the core atom the substituent was on
    (`attach`) and the first atom of that substituent (`lost`; -1: the cut is at a hydrogen). `stored`: the
    `SeedGraphs` row it was read from, whose numbers code its cuts (`code`)."""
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
        """No hydrogen atom of its own and no isotope label: its products' arrays are what RDKit draws of them."""
        return _plain(self.label, self.element)

    @cached_property
    def keep(self) -> np.ndarray:
        """(cuts, atoms): the atoms each cut's core keeps."""
        return _keeps(len(self.label), self.ends, self.attach, self.lost)

    @cached_property
    def _codes(self) -> dict[int, tuple]:
        return {}

    def code(self, tables: _Tables) -> _Code:
        """Its cuts as `tables`' numbers (`_Code`): read from the store it came from, else coded once."""
        if self.stored is not None:
            return self.stored[0].code(self.stored[1], tables)
        found = self._codes.get(id(tables))
        if found is None or found[0] is not tables:
            found = self._codes[id(tables)] = (tables, _code_of(self.cuts, tables))
        return found[1]


def seed_of_mol(key: str | None, mol: Chem.Mol) -> Seed:
    """The `Seed` of a standardised structure (`cuts.standardise`'s, parsed)."""
    bonds, hydrogens = sites(mol)
    found: dict = {}  # `cuts.single_cuts`' cuts, each distinct one once, first first; and where it is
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
    """The `Seed` of a SMILES; None for a structure `cuts.standardise` rejects."""
    std = standardise(smiles)
    mol = Chem.MolFromSmiles(std[0]) if std is not None else None
    return None if mol is None else seed_of_mol(std[1], mol)


_ISOTOPE_SHIFT = 21  # where `certify.atom_label` packs the isotope


def _plain(label: np.ndarray, element: np.ndarray) -> bool:
    return not (element == 1).any() and not (label >> _ISOTOPE_SHIFT).any()


_NO_ATOMS = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 2), np.int64), np.zeros(0, np.int64), -1)


@cache
def substituent(sub: str) -> tuple | None:
    """(labels, atomic numbers, bonds, bond labels, the atom on the mark) of a substituent without its mark
    (`graph_arrays`); no atoms for a hydrogen; None for one `couple` cannot put on or that is not one piece
    (its products are no molecule `ranked` writes). `_plain` of it says whether its products may be made as
    arrays (`_Identity`)."""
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
    """What an exchange a -> b of a seed is scored by: a rate, and what the seed list itself says of b.

    rates    of a seed with no flag (a database structure)
    library  of a seed flagged as a library structure, where its table differs (`vocab_wide.py`: counted over
             the library's structures alone)
    prior    substituent -> the share of the counted structures that carry it. Given, a rate has the excess of
             b added: the share of the seeds given that carry b less b's prior, not below 0. A share against a
             share, so in the rate's unit; hydrogen and methyl, which every seed list carries, get about nothing.
    Measured (eval C3, `predictions.md`, vocabulary test): truths no database holds within the first 300
    products for .771 with all three against .660 without the excess and .445 under the 2017 world's tables."""
    rates: Rates
    library: Rates | None = None
    prior: Mapping[str, float] | None = None

    @classmethod
    def load(cls, vocabulary: Path, rates: Path, library: Path | None = None) -> Order:
        """The tables `vocab_eval.py` measured: `vocabulary` (`exchange.load_vocabulary`'s, with `share`: the
        prior of each substituent) and the rate tables (a, b, rate) of a database seed and of a library seed."""
        table = pl.read_parquet(vocabulary, columns=["sub", "share"])
        return cls(Rates.load(rates), None if library is None else Rates.load(library), dict(zip(table["sub"].to_list(), table["share"].to_list(), strict=True)))


# --- the generator as arrays --------------------------------------------------------------------------------

@lru_cache(maxsize=1 << 16)
def _atoms(formula: str) -> dict[str, int]:
    return parse_formula(formula)


SUBSTITUENTS = "substituents.parquet"  # `write_substituents`' file, beside the vocabulary
SUB_SCHEMA = {"sub": pl.String, "label": pl.List(pl.Int64), "ends": pl.List(pl.Int16), "bond": pl.List(pl.Int8), "end": pl.Int16}


def substituent_table(subs: Iterable[str]) -> pl.DataFrame:
    """`SUB_SCHEMA` rows of the substituents `substituent` makes graphs of (refused ones are left out)."""
    rows = [(s, part[0].tolist(), part[2].ravel().tolist(), part[3].tolist(), part[4]) for s in subs if (part := substituent(s)) is not None]
    return pl.DataFrame(rows, schema=SUB_SCHEMA, orient="row")


def write_substituents(tables: Path) -> int:
    """`tables`/substituents.parquet: the graph of every substituent of `tables`/vocabulary.parquet (RDKit, once:
    a process reads them, `Generator.load`); the number written."""
    subs = pl.read_parquet(tables / "vocabulary.parquet", columns=["sub"])["sub"].unique().sort().to_list()
    table = substituent_table(subs)
    table.write_parquet(tables / f"{SUBSTITUENTS}.tmp")
    (tables / f"{SUBSTITUENTS}.tmp").rename(tables / SUBSTITUENTS)
    return table.height


def _csr(parts: Sequence[np.ndarray], dtype: type, width: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(offsets, values) of arrays one after another; `width`: rows of that many values each."""
    sizes = [len(p) for p in parts]
    values = np.concatenate([np.asarray(p, dtype).reshape(-1, width) if width else np.asarray(p, dtype) for p in parts]) if parts else np.zeros((0, width) if width else 0, dtype)
    return np.r_[0, np.cumsum(sizes, dtype=np.int64)].astype(np.int64), values


class _Tables:
    """A vocabulary and an `Order` as arrays: substituents by id (their place in the vocabulary's sorted strings,
    so ids compare as the strings do); the vocabulary's formulas (Hill's form: `cuts.complement` writes the
    formula left so) as counts of the elements they have, keyed in a mixed radix, each with its entries
    (substituent, heavy atoms, count, in the vocabulary's order); per rate table each substituent's id in it;
    the prior; and the substituents' graphs (`substituent`, or `table`: `substituent_table`'s)."""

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
        self.outside: dict[tuple, int] = {(): 0}  # the elements of a formula no vocabulary formula has, interned
        self._formulas: dict[str, tuple[np.ndarray, int]] = {}
        self.graphs = self._graphs(table)
        self.held = (vocab, order)  # what the arrays are of: `_tables` keys these by identity

    def _graphs(self, table: pl.DataFrame | None) -> tuple:
        """The kernel's substituent arrays, by id: (offsets, labels, elements, bond offsets, bonds, bond labels,
        the atom on the mark, made, plain)."""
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
        """A formula as (its counts of the alphabet's elements, the id of what it has of other elements)."""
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
    """`_Tables` of a vocabulary and an order, once a process (keyed by the objects)."""
    key = (id(vocab), id(order))
    found = _TABLES.get(key)
    if found is None or found.held[0] is not vocab or found.held[1] is not order:
        found = _TABLES[key] = _Tables(vocab, order, table)
    return found


@dataclass
class _Code:
    """A seed's cuts as `_Tables` numbers: per cut its core (`space`'s number: a rank among one `SeedGraphs`'
    cores, which orders as the strings do, or None: the strings are needed), the first cut of the seed with that
    core (`site`: cuts of one core make one product), the substituent taken off (vocabulary id; per rate table its
    id), the core's heavy atoms and its formula (`_Tables.formula`)."""
    space: int | None
    core: np.ndarray
    site: np.ndarray
    old: np.ndarray
    old_rates: list[np.ndarray]
    n: np.ndarray
    vec: np.ndarray
    out: np.ndarray


def _ranges(off: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The flat indices of the entries of these rows of a list column (offsets `off`), row after row, and each
    row's number of entries."""
    lo = off[rows].astype(np.int64)
    sizes = off[rows + 1].astype(np.int64) - lo
    return np.arange(int(sizes.sum()), dtype=np.int64) + np.repeat(lo - (np.cumsum(sizes) - sizes), sizes), sizes


def _first(core: np.ndarray) -> np.ndarray:
    """Per cut, the first cut with its core."""
    if not len(core):
        return np.zeros(0, np.int64)
    _, first, inverse = np.unique(core, return_index=True, return_inverse=True)
    return first[inverse].astype(np.int64)


def _code_of(cuts: SeedCuts, tables: _Tables) -> _Code:
    """`_Code` of cuts given as strings (a seed made from a SMILES)."""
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
    """A list's seeds coded for one generator (`Generator.seeds`): what every formula's list of them reads.

    seeds     as given (a SMILES made a `Seed`; None: one `cuts.standardise` rejects), by rank
    library   per rank: a library structure, scored by the library's rates
    cut_*     per cut of the seeds that count (a structure given again, by metric key, counts once and keeps its
              rank empty): its seed's rank, the site its product is made at, its core (a number, equal for one
              core string across seeds), the core's place among the list's cores in string order, the
              substituent taken off (vocabulary id; per rate table), the core's heavy atoms and formula
    excess    per vocabulary substituent, the share of the counted seeds carrying it over its prior (None: no
              prior)
    kernel    the seeds' graphs for `_make`, by rank"""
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
    """`_Code`s one after another (one space if all have it, else None)."""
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
    if len(stores) == 1 and None not in stores:  # one `SeedGraphs`' seeds: coded together
        code, sizes = counted[0][1].stored[0].codes(np.array([seed.stored[1] for _, seed in counted], np.int64), tables)
    else:
        codes = [seed.code(tables) for _, seed in counted]
        code, sizes = _cat_codes(codes, width, len(tables.rates)), np.array([len(c.core) for c in codes], np.int64)
    position = np.repeat(np.arange(len(counted), dtype=np.int64), sizes)
    carried = code.old >= 0  # a substituent's carriers: the counted seeds with it on a cut
    carriers = np.bincount(np.unique(position[carried] * len(tables.subs) + code.old[carried]) % max(len(tables.subs), 1), minlength=len(tables.subs))
    excess = None if tables.prior is None else np.maximum(carriers / max(len(given), 1) - tables.prior, 0.0).astype(np.float32)
    if code.space is not None:  # one store's ranks: equal ranks are one core, and order as the strings do
        core = order = code.core
    else:
        strings = [cut[0] for _, seed in counted for cut in seed.cuts]
        core = order = np.unique(np.array(strings, dtype=object), return_inverse=True)[1].astype(np.int64) if strings else np.zeros(0, np.int64)
    library = np.array([r < len(library) and bool(library[r]) for r in range(len(seeds))], np.bool_)
    return SeedSet(list(seeds), library, np.repeat(np.array([r for r, _ in counted], np.int64), sizes), code.site, core, order,
                   code.old, code.old_rates, code.n, code.vec, code.out, excess, _kernel_seeds(seeds))


def _kernel_seeds(seeds: Sequence[Seed | None]) -> tuple:
    """The seeds' graphs as `_make` reads them, by rank (no atoms for None): atom offsets, labels, elements,
    bond offsets, bonds, bond labels, cut offsets, attach, lost, keep offsets, keep (per cut its atoms), plain."""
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
    """`Rates.of` by ids: `old` the table's own ids, `new` vocabulary ids (`local` maps them to the table's)."""
    if not len(table.code):
        return np.zeros(len(new), np.float32)
    code = table._code(old, local[new])
    at = np.minimum(np.searchsorted(table.code, code), len(table.code) - 1)
    return np.where(table.code[at] == code, table.rate[at], np.float32(0))


@njit(cache=True)
def _scores(core: np.ndarray, sub: np.ndarray, rank: np.ndarray, rate: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per (core, substituent), in `order` ((core, substituent, rank) ascending): its first exchange, its score
    (the sum over its seeds, rank ascending, of the seed's best rate, at least 0, over rank + 1) and its
    best-placed seed."""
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
        top = 0.0  # this seed's best way to the exchange
        j = i
        while j < n and core[order[j]] == core[e] and sub[order[j]] == sub[e] and rank[order[j]] == rank[e]:
            top = max(top, rate[order[j]])
            j += 1
        score[k] += top / (rank[e] + 1)
        i = j
    return first[:k + 1], score[:k + 1], best[:k + 1]


@dataclass
class Exchanges:
    """A list's exchanges best first (`Generator.exchanges`): per exchange the best-placed seed (rank), the site
    its product is made at, the substituent put on (vocabulary id), its score, its vocabulary count, and the cut
    of the seed set it is (for its core)."""
    seed: np.ndarray
    site: np.ndarray
    sub: np.ndarray
    score: np.ndarray
    count: np.ndarray
    cut: np.ndarray

    def __len__(self) -> int:
        return len(self.seed)


def _exchanges(seeds: SeedSet, formula: str, tables: _Tables) -> Exchanges:
    """Every exchange of a substituent of the counted seeds that gives `formula` (a Hill formula), scored and
    ordered: by score, then the best-placed seed, the commonest substituent, the core and the substituent in
    string order. A product keeps at least half of its heavy atoms in the core (`cuts.emitted`'s rule)."""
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


# What `_make` stops for, and how the caller resumes it.
_FULL, _END, _RDKIT, _KEY = 0, 1, 2, 3
_FRESH, _GIVEN, _SKIP, _KEEP, _DROP = 0, 1, 2, 3, 4


@njit(cache=True)
def _member(values: np.ndarray, x: np.uint64) -> bool:
    """Whether `x` is in the ascending array `values`."""
    at = np.searchsorted(values, x)
    return at < len(values) and values[at] == x


@njit(cache=True)
def _insert(seen: np.ndarray, x: np.uint64) -> bool:
    """Adds `x` to the open-addressed set `seen` (a power of two slots, then one flag for 0); whether it was new."""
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
    """Products of exchanges `at` .. `stop` - 1 in turn until the list holds `want`: each made from its seed's and
    substituent's arrays and named by its certificates, passed over if no substituent graph is made, if a
    product before it is the same molecule as drawn (`seen`), or (`masks`) if its skeleton is in `blocked`;
    else written to `out_*` (its exchange, skeleton and identity digests). `state`: the list's length, products
    checked by the masks, dropped by them, and how to take exchange `at` (`_FRESH`, or after a stop: `_GIVEN`
    its digests in `pending`, `_SKIP` it, `_KEEP` or `_DROP` it once keyed). Returns (the exchange it stopped at,
    why): `_FULL`, `_END` (`stop` reached), `_RDKIT` (the exchange needs RDKit: a seed or substituent that is
    not plain, or a graph the search refuses) or `_KEY` (its skeleton is in `known`: the caller decides on its
    metric key; its digests are in `pending`)."""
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
    """A list (`Generator.products`), its products in list order as arrays: per product the best-placed seed
    (index into `seeds.seeds`), the site its product is made at (`product_graph`), the substituent put on (id
    into `subs`), its exchange's place among all scored (`depth`), its vocabulary count, its exchange's score,
    skeleton and identity digests; `keys` the metric keys of the products with a named skeleton (by place).

    made      the list's length when the truth was first made (it is not in the list); None: not made
    drawing   the truth as then coupled
    short     the work budget ended the list before it held its count, exchanges left
    examined  exchanges examined; checked, dropped: products the masks checked and dropped (`blocked`, and
              `skip` where there are masks); rdkit: products made through RDKit (not plain, refused, or a
              metric key no name gave)"""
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
    menu: int = 0  # exchanges ranked before the construction limit

    def __len__(self) -> int:
        return len(self.seed)

    def __getitem__(self, i: int) -> Product:
        seed, site = int(self.seed[i]), int(self.site[i])
        return Product(self.keys.get(i), int(self.skel[i]), int(self.ident[i]), seed, int(self.depth[i]), self.subs[int(self.sub[i])],
                       int(self.cores[i]), float(self.rate[i]), self.seeds.seeds[seed].cuts[site][0], site)

    def __iter__(self) -> Iterator[Product]:
        return (self[i] for i in range(len(self)))


def _rdkit(seed: Seed, site: int, sub: str) -> tuple[str | None, Chem.Mol | None]:
    """A product as `couple` writes it and RDKit reads it (None: it makes no single molecule)."""
    smiles = couple(seed.cuts[site][0], (sub,))
    return smiles, Chem.MolFromSmiles(smiles) if smiles is not None and "." not in smiles else None


def _products(seeds: SeedSet, formula: str, count: int, tables: _Tables, exchanges: int | None, known: np.ndarray,
              named: Mapping[int, str], truth: str | None, skip: Set[str], blocked: np.ndarray | None) -> Products:
    """`Generator.products` on a coded seed set."""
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
    keyed: tuple[int, int, str] | None = None  # (place, exchange, key) of a keyed product the masks may yet drop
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
    """The generator serving and the training rows both make lists with: a vocabulary, an `Order`, and the
    substituents' graphs. One path, so the rows a model trains on are the lists it is served."""
    vocab: Vocabulary
    order: Order
    substituents: pl.DataFrame | None = None  # `substituent_table`'s; None: made here from the vocabulary

    FILES: ClassVar[tuple[str, ...]] = ("vocabulary.parquet", "rates.parquet", "rates_lib.parquet", SUBSTITUENTS)  # what `load` reads

    @classmethod
    def load(cls, tables: Path) -> Generator:
        """`tables`/vocabulary.parquet (with `share`), rates.parquet, rates_lib.parquet (`Order.load`'s) and
        substituents.parquet (`write_substituents`)."""
        vocabulary, rates, library, substituents = (tables / name for name in cls.FILES)
        return cls(load_vocabulary(vocabulary), Order.load(vocabulary, rates, library), pl.read_parquet(substituents))

    @property
    def tables(self) -> _Tables:
        return _tables(self.vocab, self.order, self.substituents)

    def seeds(self, seeds: Sequence[str | Seed | None], library: Sequence[bool] = ()) -> SeedSet:
        """Seeds (SMILES, or `Seed`s made earlier; best first; `library` per seed: a library structure, not a
        database row) coded once for every formula's list of them."""
        return _seed_set([seed_of(s) if isinstance(s, str) else s for s in seeds], library, self.tables)

    def exchanges(self, seeds: SeedSet | Sequence[str | Seed | None], formula: str, library: Sequence[bool] = ()) -> Exchanges:
        """The list's exchanges best first (`_exchanges`)."""
        return _exchanges(seeds if isinstance(seeds, SeedSet) else self.seeds(seeds, library), formula, self.tables)

    def products(self, seeds: SeedSet | Sequence[str | Seed | None], formula: str, count: int, *, exchanges: int | None = -1,
                 known: Iterable[int] = (), named: Mapping[int, str] | None = None, truth: str | None = None, skip: Set[str] = frozenset(),
                 blocked: np.ndarray | None = None, library: Sequence[bool] = ()) -> Products:
        """A list of the products of `seeds` with `formula` (a Hill formula, `exchange.normal`): best exchange
        first, one per molecule as drawn, the first `count`, from at most `exchanges` exchanges (default
        `EXCHANGES` * count; None: all). A seed counts once: a structure given again (one metric key) is passed
        over and keeps its rank empty, and the cuts of a symmetric seed that give one exchange twice count as one.
        Two products that are tautomers of each other are two products.

        known    skeleton digests of the structures the caller compares products with by metric key: a product
                 of one carries its key (`named`: identity digest -> key, where the caller knows it; else
                 `metric_key`) and is passed over if it has none or it is in `skip`; one whose key is `truth`
                 is passed over and its place kept (`Products.made`)
        blocked  ascending skeleton digests: a product of one is passed over (`Products.checked`, `dropped`)"""
        tables = self.tables
        made = seeds if isinstance(seeds, SeedSet) else self.seeds(seeds, library)
        limit = EXCHANGES * count if exchanges == -1 else exchanges
        return _products(made, formula, count, tables, limit, np.unique(np.fromiter(known, np.uint64)), named or {}, truth, skip,
                         None if blocked is None else np.asarray(blocked, np.uint64))


def ranked(seeds: Sequence[str | Seed | None], formula: str, vocab: Vocabulary, order: Rates | Order, known: Iterable[int] = (),
           skip: Set[str] = frozenset(), library: Sequence[bool] = ()) -> Iterator[Product]:
    """Every product of `seeds` with `formula`, best exchange first (`Generator.products` with no budget)."""
    generator = Generator(vocab, order if isinstance(order, Order) else Order(order))
    made = generator.seeds(seeds, library)
    return iter(generator.products(made, formula, len(generator.exchanges(made, formula)), exchanges=None, known=known, skip=skip))


def ordered(seeds: Sequence[str | Seed | None], formula: str, vocab: Vocabulary, order: Rates | Order,
            library: Sequence[bool] = ()) -> list[tuple[tuple[str, str], list]]:
    """`ranked`'s exchanges, best first: ((core, substituent put on), [score, best-placed seed, vocabulary count])."""
    generator = Generator(vocab, order if isinstance(order, Order) else Order(order))
    made = generator.seeds(seeds, library)
    ex, subs = generator.exchanges(made, formula), generator.tables.subs
    return [((made.seeds[b].cuts[t][0], subs[s]), [x, b, n]) for b, t, s, x, n in
            zip(ex.seed.tolist(), ex.site.tolist(), ex.sub.tolist(), ex.score.tolist(), ex.count.tolist(), strict=True)]


def smiles_hash(smiles: str) -> int:
    """The 64-bit name of a stored SMILES in `SeedGraphs` (blake2b; `write_structures` checks they are distinct)."""
    return int.from_bytes(hashlib.blake2b(smiles.encode(), digest_size=8).digest(), "little")


CODED = ("core", "sub", "formula")  # structures.arrow's cut columns, dictionary-encoded with sorted dictionaries


def encode_structures(table: pa.Table) -> pa.Table:
    """structures.arrow's table: the cut columns as lists of dictionary indices into their sorted distinct
    strings (a core's index is its place in string order: `SeedSet.cut_order`), sorted by hash, one chunk."""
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
    """A string array's offsets and bytes (`pa.StringArray`'s buffers, its slice offset applied)."""
    _, off, data = strings.buffers()
    offsets = np.frombuffer(off, np.int32)[strings.offset:strings.offset + len(strings) + 1]
    return offsets, memoryview(data)


class _StoredCuts(Sequence):
    """A stored seed's cuts as strings (`SeedCuts`), read when first asked for."""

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
    """`casmi.generate.reach graphs`' structures.arrow (in `path`, `encode_structures`' form), memory-mapped:
    `Seed`s by their stored SMILES without RDKit, their cuts as numbers for a generator's tables (`code`)."""

    FILES: ClassVar[tuple[str, ...]] = ("structures.arrow",)  # what it reads of `path`

    def __init__(self, path: Path):
        self.path = Path(path)
        table = pa.ipc.open_file(pa.memory_map(str(self.path / self.FILES[0]))).read_all()
        self.table = table.combine_chunks() if table.num_rows else table.schema.empty_table()  # one chunk a column
        if not pa.types.is_dictionary(self.table.schema.field("core").type.value_type):
            raise ValueError(f"{path}: structures.arrow is not in `encode_structures`' form")
        self.hash = self.table["hash"].to_numpy()
        self.lists = {name: self._flat(name) for name in ("label", "ends", "bond", "attach", "lost", "atoms")}
        self.coded = {}
        for name in CODED:
            column = self.table[name].chunk(0)
            self.coded[name] = (column.offsets.to_numpy(), column.values.indices.to_numpy(), column.values.dictionary)
        # The dictionaries' strings as (offsets, UTF-8 bytes): one is read without making an Arrow scalar.
        self._text = {name: _string_buffers(self.coded[name][2]) for name in CODED}
        self._columns = {name: (*_string_buffers(self.table[name].chunk(0)), self.table[name].chunk(0).is_valid().to_numpy(zero_copy_only=False))
                         for name in ("smiles", "key", "std")}
        self._translations: dict[int, tuple] = {}

    def __reduce__(self) -> tuple:
        """Pickled as its path: a worker maps the file once (`_open_graphs`), not a copy of it per task."""
        return _open_graphs, (self.path,)

    def _flat(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        column = self.table[name].chunk(0)
        return column.offsets.to_numpy(), column.values.to_numpy()

    def find(self, smiles: str) -> int:
        """The structure's row, -1 if it is not here."""
        return int(self.find_hashes(np.array([smiles_hash(smiles)], np.uint64))[0])

    def find_hashes(self, hashes: np.ndarray) -> np.ndarray:
        """The rows of structures by their `smiles_hash`, -1 where not here."""
        at = np.minimum(np.searchsorted(self.hash, hashes), max(len(self.hash) - 1, 0))
        return np.where((self.hash[at] == hashes) if len(self.hash) else False, at, -1).astype(np.int64)

    def _get(self, name: str, at: int) -> np.ndarray:
        off, values = self.lists[name]
        return values[off[at]:off[at + 1]]

    def cut_range(self, at: int) -> tuple[int, int]:
        off = self.coded["core"][0]
        return int(off[at]), int(off[at + 1])

    def _names(self, name: str, lo: int, hi: int) -> list[str]:
        """The strings of column `name`'s cuts `lo` .. `hi` - 1 (indices into the flat cut lists)."""
        off, data = self._text[name]
        codes = self.coded[name][1][lo:hi]
        return [str(data[a:b], "utf-8") for a, b in zip(off[codes].tolist(), off[codes + 1].tolist(), strict=True)]

    def cuts(self, at: int) -> SeedCuts:
        lo, hi = self.cut_range(at)
        return tuple(zip(self._names("core", lo, hi), self._names("sub", lo, hi), self._get("atoms", at).tolist(),
                         self._names("formula", lo, hi), strict=True))

    def cut(self, at: int, i: int) -> tuple[str, str, int, str]:
        """Cut `i` of row `at` (`cuts(at)[i]`, read alone)."""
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
        """The `Seed` of row `at` (None: rejected)."""
        key = self.key(at)
        if key is None:
            return None
        label = self._get("label", at).astype(np.int64)
        return Seed(key, _StoredCuts(self, at), label, label & 0xFF, self._get("ends", at).astype(np.int64).reshape(-1, 2),
                    self._get("bond", at).astype(np.int64), self._get("attach", at).astype(np.int64), self._get("lost", at).astype(np.int64),
                    (self, at))

    def _translation(self, tables: _Tables, formulas: np.ndarray) -> tuple:
        """Per distinct substituent taken off its vocabulary id and per rate table its id (once per tables); per
        distinct core formula `_Tables.formula`, made when a row first asks for it (`formulas`: their ids)."""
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
        """`_Code` of row `at`'s cuts, from its stored numbers."""
        return self.codes(np.array([at], np.int64), tables)[0]

    def codes(self, rows: np.ndarray, tables: _Tables) -> tuple[_Code, np.ndarray]:
        """The `_Code`s of these rows' cuts one after another (a site is the row's own cut), and per row its
        number of cuts."""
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
    """A process's `SeedGraphs` of `path` (what an unpickled one is)."""
    return SeedGraphs(path)
