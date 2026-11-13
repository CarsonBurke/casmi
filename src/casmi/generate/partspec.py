"""Measured part spectra: candidates recombined from two parts of measured molecules, and a network-free
spectrum for any candidate composed from its parts' measured peaks.

Enveda-180 is combinatorial at the level of single bonds: cut any acyclic single bond of a held-out member and
both halves, attachment atom marked, occur in other members for .95 of the no-database truths (ABLATIONS
2026-11-09, "two-part generator with a network-free composed-spectrum ranker"). The same parents also say what
each half looks like in a spectrum, since a part's ions recur across the molecules that carry it.

1. **Index** (`PartSpectra.build`, once): every acyclic single bond of each source molecule is cut into two
   parts. A part is the fragment with a dummy atom at the attachment, plus the element at the other end of the
   cut bond, so a pair of parts is one exact molecule (`couple`). Per part and collision-energy class
   (`ENERGIES`) its *signature* is the mean sqrt relative intensity, over the parents measured at that energy,
   of each m/z bin at or below the part's own ion. Only [M+H]+ spectra are read.
2. **Join** (`PartSpectra.pairs`, per query): pairs of parts with matching bond ends whose masses sum to a target
   mass and of which one has its ion among the query's peaks.
3. **Score** (`composed_cosine`): the predicted spectrum of a cut is the bin-wise maximum of the two signatures;
   the score is its cosine with the query spectrum at the same energy, averaged over the query's energies. A
   molecule scores as its best cut (`PartSpectra.score_smiles`), so database candidates and generated pairs
   are comparable. `PartSpectra.shortlist` ranks a query's pairs by a separable bound first (`pair_bound`).

`casmi.generate.couple` is the role-typed hydrolysable-bond generator over database parts; this module is the
generic cut restricted to parts that were measured, and the scorer.

    python -m casmi.generate.partspec build --out data/tmp/partspec/index
    python -m casmi.generate.partspec eval --index data/tmp/partspec/index --n 100
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

from casmi.chem import ELECTRON, MONOISOTOPIC
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[3]
CORPUS_STRUCTURES = ROOT / "data/corpus/structures.parquet"

BIN = 0.005  # Da; a query peak also counts in the two neighbouring bins
N_BINS = int(1700 / BIN)
ENERGIES = (20.0, 40.0, 60.0, None)  # single collision energies in eV; None is a merged (multi-energy) spectrum
ADDUCT = "[M+H]+"
MIN_REL = 0.01  # peaks below this share of their spectrum's base peak are noise here
MIN_PART_ATOMS = 4
MAX_PARENTS = 30
MIN_SHARE = 0.3  # with MIN_SHARE_PARENTS or more parents, a signature bin needs this share of them
MIN_SHARE_PARENTS = 4
M_H = MONOISOTOPIC["H"]


# ------------------------------------------------------------------------------------------------ chemistry
def _end(atom: Chem.Atom) -> str:
    return atom.GetSymbol().lower() if atom.GetIsAromatic() else atom.GetSymbol()


def single_bond_cuts(smiles: str) -> list[tuple[str, str, float, str, str, float]]:
    """(part a, a's end, a's mass, part b, b's end, b's mass) for every acyclic single bond with at least
    MIN_PART_ATOMS heavy atoms on both sides. A part is a canonical SMILES with `*` at the attachment; an end is
    the element of the part's own atom on the cut bond (lower case when aromatic). Stereo is dropped: the metric
    ignores it."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    Chem.RemoveStereochemistry(mol)
    out = set()
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        cut = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
        atoms = Chem.GetMolFrags(cut)
        if len(atoms) != 2 or min(len(x) for x in atoms) < MIN_PART_ATOMS + 1:  # the dummy is an atom
            continue
        try:
            pieces = Chem.GetMolFrags(cut, asMols=True)
        except Exception:  # RDKit raises several types for a fragment it cannot sanitise
            continue
        if a.GetIdx() not in atoms[0]:
            a, b = b, a
        out.add((Chem.MolToSmiles(pieces[0]), _end(a), ExactMolWt(pieces[0]),
                 Chem.MolToSmiles(pieces[1]), _end(b), ExactMolWt(pieces[1])))
    return sorted(out)


def couple(a: str, b: str) -> str | None:
    """The molecule two parts make when their attachment atoms are bonded."""
    mols = [Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)]
    if None in mols:
        return None
    for mol in mols:
        dummies = [x for x in mol.GetAtoms() if x.GetAtomicNum() == 0]
        if len(dummies) != 1:
            return None
        dummies[0].SetAtomMapNum(1)
    try:
        out = Chem.molzip(*mols)
        Chem.SanitizeMol(out)
    except Exception:
        return None
    return Chem.MolToSmiles(out)


def _cuts_chunk(smiles: list[str]) -> list[list[tuple]]:
    return [single_bond_cuts(s) for s in smiles]


def cuts_of(smiles: list[str], workers: int) -> list[list[tuple]]:
    if workers <= 1 or len(smiles) < 2000:
        return _cuts_chunk(smiles)
    chunks = [smiles[i:i + 500] for i in range(0, len(smiles), 500)]
    with mp.get_context("fork").Pool(workers) as pool:
        return [cuts for part in pool.imap(_cuts_chunk, chunks) for cuts in part]


def ion_bins(mass: np.ndarray) -> np.ndarray:
    """(2, n) bins of a part's two diagnostic cations: the part itself and the part plus two hydrogens (the cut
    bond's electrons, or a transferred hydrogen and the proton)."""
    return np.stack([np.round((mass - ELECTRON) / BIN), np.round((mass + 2 * M_H - ELECTRON) / BIN)]).astype(np.int64)


def energy_class(ce: np.ndarray) -> int:
    """Index into ENERGIES of a spectrum's collision energies (a NaN-padded row), or -1."""
    values = ce[~np.isnan(ce)]
    if len(values) > 1:
        return len(ENERGIES) - 1
    if len(values) == 1 and float(values[0]) in ENERGIES:
        return ENERGIES.index(float(values[0]))
    return -1


def binned_peaks(store: SpectrumStore, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One peak list for several spectra: sorted bins and, per bin, the largest sqrt relative intensity."""
    bins, values = [], []
    for i in rows:
        mz, intensity = store.peaks(int(i))
        if len(mz) == 0:
            continue
        rel = np.asarray(intensity, np.float64) / float(np.max(intensity))
        keep = (rel >= MIN_REL) & (np.asarray(mz) < N_BINS * BIN - 1)
        bins.append(np.round(np.asarray(mz, np.float64)[keep] / BIN).astype(np.int64))
        values.append(np.sqrt(rel[keep]))
    if not bins:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    return _max_by_bin(np.concatenate(bins), np.concatenate(values))


def _max_by_bin(bins: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(bins) == 0:
        return bins.astype(np.int64), values.astype(np.float32)
    order = np.argsort(bins, kind="stable")
    bins, values = bins[order], values[order]
    first = np.flatnonzero(np.r_[True, bins[1:] != bins[:-1]])
    return bins[first], np.maximum.reduceat(values, first).astype(np.float32)


# ------------------------------------------------------------------------------------------------ queries
@dataclass(frozen=True)
class Query:
    """A query's [M+H]+ spectra per energy class as dense unit vectors over bins, each peak spread to its two
    neighbouring bins, and the bins that hold a peak at any energy."""

    dense: dict[int, np.ndarray]
    peak_bins: np.ndarray

    @classmethod
    def of(cls, store: SpectrumStore, rows) -> Query:
        rows = np.asarray([i for i in rows if store.adducts.names[store.adduct_id[i]] == ADDUCT], np.int64)
        klass = np.array([energy_class(store.ce[i]) for i in rows], np.int64)
        dense, seen = {}, []
        for c in range(len(ENERGIES)):
            bins, values = binned_peaks(store, rows[klass == c])
            if len(bins) == 0:
                continue
            vec = np.zeros(N_BINS, np.float32)
            unit = values / np.linalg.norm(values)
            for shift in (-1, 0, 1):
                np.maximum.at(vec, bins + shift, unit)
            dense[c] = vec
            seen.append(np.flatnonzero(vec))
        return cls(dense, np.unique(np.concatenate(seen)) if seen else np.zeros(0, np.int64))


def composed_cosine(signatures: list[tuple[np.ndarray, np.ndarray]], vec: np.ndarray) -> float:
    """Cosine between a query vector and the bin-wise maximum of the given (bins, values) signatures."""
    bins, values = _max_by_bin(np.concatenate([s[0] for s in signatures]), np.concatenate([s[1] for s in signatures]))
    norm = float(np.sqrt((values.astype(np.float64) ** 2).sum()))
    return float((values * vec[bins]).sum() / norm) if norm else 0.0


def pair_bound(dot_a, norm_a, dot_b, norm_b):
    """The composed cosine of a pair when the two signatures share no bin: separable in the parts, so it can
    be evaluated for every pair of a join. Shared bins make the true value differ in either direction."""
    norm = np.sqrt(norm_a ** 2 + norm_b ** 2)
    return np.divide(dot_a + dot_b, norm, out=np.zeros_like(norm, dtype=np.float64), where=norm > 0)


# ------------------------------------------------------------------------------------------------ the index
def _csr(owner: np.ndarray, value: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(owner, kind="stable")
    off = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(owner, minlength=n), out=off[1:])
    return off, value[order]


class PartSpectra:
    """Parts with their parents and their signatures.

    parts       part (row index), smiles (with `*`), end, partner_end, mass, n_parents
    mols        the source mol_ids; parents and spectra refer to their positions
    part_off / part_mol         CSR: a part's parent molecules, ascending
    mol_off / mol_part          CSR: a molecule's parts (for withholding)
    spec_off / spec_bin / spec_val   CSR over (molecule, energy class): the molecule's binned peaks at that energy
    sig_off / sig_bin / sig_val      CSR over (part, energy class): the part's signature from all its parents
    """

    ARRAYS = ("mols", "part_off", "part_mol", "mol_off", "mol_part", "spec_off", "spec_bin", "spec_val",
              "sig_off", "sig_bin", "sig_val")

    def __init__(self, parts: pl.DataFrame, arrays: dict[str, np.ndarray], max_parents: int = MAX_PARENTS):
        self.parts, self.a, self.max_parents = parts, arrays, max_parents
        self.path: Path | None = None  # set by `load`
        self.mass = parts["mass"].to_numpy()
        self.limit = ion_bins(self.mass)[1] + 2
        self.mol_index = {int(m): i for i, m in enumerate(arrays["mols"])}
        self.part_index = {k: i for i, k in enumerate(zip(parts["smiles"], parts["partner_end"], strict=True))}
        self._by_class, self._norm = {}, {}
        # Join tables: parts grouped by (end, partner_end), ascending in mass.
        self.tables = {}
        for (end, partner), g in parts.group_by("end", "partner_end"):
            order = np.argsort(g["mass"].to_numpy(), kind="stable")
            ids = g["part"].to_numpy()[order]
            self.tables[(end, partner)] = (ids, self.mass[ids], ion_bins(self.mass[ids]))

    # -------------------------------------------------------------------------------------------- build
    @classmethod
    def build(cls, structures: pl.DataFrame, store: SpectrumStore, workers: int = 8,
              max_parents: int = MAX_PARENTS) -> PartSpectra:
        """Index `structures` (mol_id, smiles): molecules without an [M+H]+ spectrum at a known energy class are
        not sources, since they could give a part no signature."""
        adduct = store.adducts.index[ADDUCT]
        wanted = np.isin(store.mol_id, structures["mol_id"].to_numpy()) & (store.adduct_id == adduct)
        rows = np.flatnonzero(wanted)
        klass = np.array([energy_class(store.ce[i]) for i in rows], np.int64)
        rows, klass = rows[klass >= 0], klass[klass >= 0]
        mols = np.unique(store.mol_id[rows])
        slot = np.searchsorted(mols, store.mol_id[rows]) * len(ENERGIES) + klass
        order = np.argsort(slot, kind="stable")
        rows, slot = rows[order], slot[order]
        bounds = np.searchsorted(slot, np.arange(len(mols) * len(ENERGIES) + 1))
        spec_bin, spec_val, spec_off = [], [], np.zeros(len(mols) * len(ENERGIES) + 1, np.int64)
        for s in range(len(mols) * len(ENERGIES)):
            bins, values = binned_peaks(store, rows[bounds[s]:bounds[s + 1]])
            spec_bin.append(bins.astype(np.int32))
            spec_val.append(values)
            spec_off[s + 1] = spec_off[s] + len(bins)

        src = structures.filter(pl.col("mol_id").is_in(mols.tolist())).sort("mol_id")
        index, rows_part, rows_mol, meta = {}, [], [], []
        for m, cuts in enumerate(cuts_of(src["smiles"].to_list(), workers)):
            for a, a_end, a_mass, b, b_end, b_mass in cuts:
                for smiles, end, partner, mass in ((a, a_end, b_end, a_mass), (b, b_end, a_end, b_mass)):
                    part = index.setdefault((smiles, partner), len(index))
                    if part == len(meta):
                        meta.append((smiles, end, partner, mass))
                    rows_part.append(part)
                    rows_mol.append(m)
        pairs = np.unique(np.stack([np.asarray(rows_part, np.int64), np.asarray(rows_mol, np.int64)], 1), axis=0)
        part_off, part_mol = _csr(pairs[:, 0], pairs[:, 1], len(meta))
        mol_off, mol_part = _csr(pairs[:, 1], pairs[:, 0], len(mols))
        parts = pl.DataFrame(meta, schema=["smiles", "end", "partner_end", "mass"], orient="row").with_row_index("part").with_columns(
            pl.col("part").cast(pl.Int64), n_parents=pl.Series(np.diff(part_off), dtype=pl.Int32))
        arrays = {"mols": mols.astype(np.int64), "part_off": part_off, "part_mol": part_mol, "mol_off": mol_off,
                  "mol_part": mol_part, "spec_off": spec_off, "spec_bin": np.concatenate(spec_bin),
                  "spec_val": np.concatenate(spec_val), "sig_off": np.zeros(1, np.int64),
                  "sig_bin": np.zeros(0, np.int32), "sig_val": np.zeros(0, np.float32)}
        self = cls(parts, arrays, max_parents)
        sig_bin, sig_val, sig_off = [], [], np.zeros(len(meta) * len(ENERGIES) + 1, np.int64)
        for part in range(len(meta)):
            for c in range(len(ENERGIES)):
                bins, values = self._signature(part, c, self.parents(part))
                sig_bin.append(bins.astype(np.int32))
                sig_val.append(values)
                s = part * len(ENERGIES) + c
                sig_off[s + 1] = sig_off[s] + len(bins)
        arrays.update(sig_off=sig_off, sig_bin=np.concatenate(sig_bin), sig_val=np.concatenate(sig_val))
        return self

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self.parts.write_parquet(out / "parts.parquet")
        for name in self.ARRAYS:
            np.save(out / f"{name}.npy", self.a[name])
        (out / "partspec.json").write_text(json.dumps({
            "format": "casmi.partspec.v1", "bin": BIN, "energies": ENERGIES, "adduct": ADDUCT, "min_rel": MIN_REL,
            "min_part_atoms": MIN_PART_ATOMS, "max_parents": self.max_parents, "min_share": MIN_SHARE,
            "parts": self.parts.height, "molecules": len(self.a["mols"])}, indent=1))

    @classmethod
    def load(cls, path: Path) -> PartSpectra:
        meta = json.loads((path / "partspec.json").read_text())
        if meta["format"] != "casmi.partspec.v1" or meta["bin"] != BIN or tuple(meta["energies"]) != ENERGIES:
            raise ValueError(f"{path} was built with another layout: {meta}")
        self = cls(pl.read_parquet(path / "parts.parquet"), {n: np.load(path / f"{n}.npy", mmap_mode="r") for n in cls.ARRAYS},
                   meta["max_parents"])
        self.path = path
        return self

    # -------------------------------------------------------------------------------------------- signatures
    def parents(self, part: int) -> np.ndarray:
        return np.asarray(self.a["part_mol"][self.a["part_off"][part]:self.a["part_off"][part + 1]])

    def _signature(self, part: int, c: int, parents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean sqrt intensity per bin at or below the part's ion, over at most `max_parents` of the `parents`
        measured at energy class `c`."""
        off, limit, k = self.a["spec_off"], self.limit[part], len(ENERGIES)
        measured = np.array([m for m in parents if off[int(m) * k + c] < off[int(m) * k + c + 1]], np.int64)
        n = min(len(measured), self.max_parents)
        if n == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        # Evenly spaced: neighbouring mol_ids are often one analogue series.
        bins, values = [], []
        for m in measured[np.linspace(0, len(measured) - 1, n).round().astype(np.int64)]:
            lo, hi = off[int(m) * k + c], off[int(m) * k + c + 1]
            spectrum = self.a["spec_bin"][lo:hi]
            stop = np.searchsorted(spectrum, limit, side="right")
            bins.append(spectrum[:stop])
            values.append(self.a["spec_val"][lo:lo + stop])
        b, inverse, count = np.unique(np.concatenate(bins), return_inverse=True, return_counts=True)
        mean = np.bincount(inverse, weights=np.concatenate(values), minlength=len(b)) / n
        keep = count >= (MIN_SHARE * n if n >= MIN_SHARE_PARENTS else 0)
        return b[keep].astype(np.int64), mean[keep].astype(np.float32)

    def signature(self, part: int, c: int, withheld: frozenset[int] = frozenset()) -> tuple[np.ndarray, np.ndarray]:
        """The part's signature at energy class `c` without the parents in `withheld` (positions in `mols`)."""
        parents = self.parents(part)
        if withheld and any(int(m) in withheld for m in parents):
            return self._signature(part, c, np.array([m for m in parents if int(m) not in withheld], np.int64))
        s = part * len(ENERGIES) + c
        lo, hi = self.a["sig_off"][s], self.a["sig_off"][s + 1]
        return np.asarray(self.a["sig_bin"][lo:hi], np.int64), np.asarray(self.a["sig_val"][lo:hi])

    def withheld(self, mol_ids) -> frozenset[int]:
        return frozenset(self.mol_index[int(m)] for m in mol_ids if int(m) in self.mol_index)

    def _orphans(self, withheld: frozenset[int]) -> np.ndarray:
        """Parts all of whose parents are withheld."""
        touched = {int(p) for m in withheld for p in self.a["mol_part"][self.a["mol_off"][m]:self.a["mol_off"][m + 1]]}
        return np.array(sorted(p for p in touched if all(int(m) in withheld for m in self.parents(p))), np.int64)

    # -------------------------------------------------------------------------------------------- scoring
    def score_cut(self, query: Query, a: int, b: int, withheld: frozenset[int] = frozenset()) -> float:
        """Mean over the query's energy classes of the composed cosine of parts `a` and `b`."""
        if not query.dense:
            return 0.0
        return float(np.mean([composed_cosine([self.signature(a, c, withheld), self.signature(b, c, withheld)], vec)
                              for c, vec in query.dense.items()]))

    def cut_parts(self, cuts: list[tuple], orphans=()) -> list[tuple[int, int]]:
        """The cuts whose parts are both indexed, as part ids."""
        out = []
        for a, a_end, _, b, b_end, _ in cuts:
            pa, pb = self.part_index.get((a, b_end)), self.part_index.get((b, a_end))
            if pa is not None and pb is not None and pa not in orphans and pb not in orphans:
                out.append((pa, pb))
        return out

    def score_smiles(self, query: Query, smiles: list[str], withheld: frozenset[int] = frozenset(),
                     workers: int = 1) -> np.ndarray:
        """Per molecule the best composed cosine over its cuts with both parts indexed; 0 without one."""
        orphans = set(self._orphans(withheld).tolist())
        out = np.zeros(len(smiles), np.float32)
        for i, cuts in enumerate(cuts_of(smiles, workers)):
            pairs = self.cut_parts(cuts, orphans)
            if pairs:
                out[i] = max(self.score_cut(query, a, b, withheld) for a, b in pairs)
        return out

    def _class_signatures(self, c: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(part, bin, value) of every signature entry at energy class `c`, in memory."""
        if c not in self._by_class:
            n, k = self.parts.height, len(ENERGIES)
            length = np.diff(np.asarray(self.a["sig_off"]))
            entries = np.repeat(np.arange(n * k) % k == c, length)
            owner = np.repeat(np.arange(n * k) // k, length)[entries]
            self._by_class[c] = (owner, np.asarray(self.a["sig_bin"])[entries], np.asarray(self.a["sig_val"])[entries])
        return self._by_class[c]

    def part_stats(self, query: Query, withheld: frozenset[int] = frozenset()) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Per energy class of the query, every part's dot product with the query and its signature norm."""
        n = self.parts.height
        touched = sorted({int(p) for m in withheld for p in self.a["mol_part"][self.a["mol_off"][m]:self.a["mol_off"][m + 1]]})
        out = {}
        for c, vec in query.dense.items():
            owner, bins, values = self._class_signatures(c)
            if c not in self._norm:
                self._norm[c] = np.sqrt(np.bincount(owner, weights=values.astype(np.float64) ** 2, minlength=n))
            dot, norm = np.bincount(owner, weights=values * vec[bins], minlength=n), self._norm[c].copy()
            for p in touched:
                b, v = self.signature(p, c, withheld)
                dot[p], norm[p] = float((v * vec[b]).sum()), float(np.sqrt((v.astype(np.float64) ** 2).sum()))
            out[c] = (dot, norm)
        return out

    # -------------------------------------------------------------------------------------------- the join
    def pairs(self, query: Query, masses: list[float], ppm: float = 3.0,
              withheld: frozenset[int] = frozenset()) -> tuple[np.ndarray, np.ndarray]:
        """Part ids (a, b), a < b, of the pairs with matching ends whose masses sum to one of `masses` within `ppm`
        and of which one part has an ion among the query's peaks."""
        orphans = self._orphans(withheld)
        out_a, out_b = [], []
        for (end, partner), (ids, mass, ions) in self.tables.items():
            mate = self.tables.get((partner, end))
            if mate is None:
                continue
            mate_ids, mate_mass, mate_ions = mate
            keyed = np.isin(ions[0], query.peak_bins) | np.isin(ions[1], query.peak_bins)
            mate_keyed = np.isin(mate_ions[0], query.peak_bins) | np.isin(mate_ions[1], query.peak_bins)
            for target in masses:
                lo = np.searchsorted(mate_mass, target * (1 - ppm * 1e-6) - mass)
                hi = np.searchsorted(mate_mass, target * (1 + ppm * 1e-6) - mass)
                rows = np.flatnonzero(hi > lo)
                a = np.repeat(rows, (hi - lo)[rows])
                b = np.concatenate([np.arange(lo[i], hi[i]) for i in rows]) if len(rows) else np.zeros(0, np.int64)
                keep = keyed[a] | mate_keyed[b]
                out_a.append(ids[a[keep]])
                out_b.append(mate_ids[b[keep]])
        a, b = np.concatenate(out_a), np.concatenate(out_b)
        a, b = np.minimum(a, b), np.maximum(a, b)
        keep = (a != b) & ~np.isin(a, orphans) & ~np.isin(b, orphans)
        pair = np.unique(np.stack([a[keep], b[keep]], 1), axis=0)
        return pair[:, 0], pair[:, 1]

    def shortlist(self, query: Query, masses: list[float], k: int = 500, exact: int = 2000, ppm: float = 3.0,
                  withheld: frozenset[int] = frozenset()) -> pl.DataFrame:
        """The query's best `k` pairs: (part_a, part_b, bound, partspec, n_pairs). All pairs are ranked by
        `pair_bound`; the best `exact` are rescored with the composed cosine (`partspec`) and ranked by it."""
        a, b = self.pairs(query, masses, ppm, withheld)
        schema = {"part_a": pl.Int64, "part_b": pl.Int64, "bound": pl.Float32, "partspec": pl.Float32, "n_pairs": pl.Int64}
        if len(a) == 0 or not query.dense:
            return pl.DataFrame(schema=schema)
        stats = self.part_stats(query, withheld)
        bound = np.mean([pair_bound(dot[a], norm[a], dot[b], norm[b]) for dot, norm in stats.values()], axis=0)
        top = np.argsort(-bound, kind="stable")[:exact]
        score = np.array([self.score_cut(query, int(a[i]), int(b[i]), withheld) for i in top], np.float32)
        order = np.argsort(-score, kind="stable")[:k]
        return pl.DataFrame({"part_a": a[top][order], "part_b": b[top][order], "bound": bound[top][order].astype(np.float32),
                             "partspec": score[order], "n_pairs": np.full(len(order), len(a), np.int64)}, schema=schema)

    def products(self, pairs: pl.DataFrame) -> pl.DataFrame:
        """`pairs` as molecules: the coupled SMILES, one row per molecule (its best pair, order kept) with
        `n_cuts`, the number of its pairs; pairs that do not couple are dropped."""
        smiles = self.parts["smiles"]
        out = [couple(smiles[int(a)], smiles[int(b)]) for a, b in zip(pairs["part_a"], pairs["part_b"], strict=True)]
        return (pairs.with_columns(smiles=pl.Series(out, dtype=pl.String)).drop_nulls("smiles")
                .with_columns(n_cuts=pl.len().over("smiles").cast(pl.UInt32))
                .unique("smiles", keep="first", maintain_order=True))


# ------------------------------------------------------------------------------------------------ CLI
def e180_structures(exclude: np.ndarray | None = None) -> pl.DataFrame:
    out = (pl.scan_parquet(CORPUS_STRUCTURES).filter(pl.col("libs").cast(pl.List(pl.String)).list.contains("enveda-180"))
           .select("mol_id", "smiles").collect())
    return out if exclude is None else out.filter(~pl.col("mol_id").is_in(exclude.tolist()))


def evaluate(index: PartSpectra, queries: pl.DataFrame, store: SpectrumStore, pool: Path, n: int, db_cap: int,
             workers: int, seed: int = 0) -> pl.DataFrame:
    """e180 samples. C3: is the truth among the shortlisted pairs, and where. C2: the truth's rank among the
    served database rows under `score_smiles`. The query's own molecule is withheld from the index."""
    sample = pl.concat([queries.filter((pl.col("pool") == "e180") & (pl.col("cls") == c)).sample(n, seed=seed) for c in ("C2", "C3")])
    db = (pl.scan_parquet(pool).filter(pl.col("qid").is_in(sample["qid"].to_list()) & ~pl.col("generated"))
          .select("qid", "smiles", "is_true").collect())
    rows = []
    for r in sample.iter_rows(named=True):
        query = Query.of(store, r["spectra"])
        if not query.dense:
            continue
        withheld = index.withheld([r["mol_id"]])
        row = {"qid": r["qid"], "cls": r["cls"]}
        if r["cls"] == "C3":
            truth = set(index.cut_parts(single_bond_cuts(r["smiles"])))
            truth |= {(b, a) for a, b in truth}
            flat = Chem.MolFromSmiles(r["smiles"])
            Chem.RemoveStereochemistry(flat)
            flat = Chem.MolToSmiles(flat)
            a, b = index.pairs(query, [r["mass"]], withheld=withheld)
            short = index.products(index.shortlist(query, [r["mass"]], k=2000, exact=2000, withheld=withheld))
            hit = (short["smiles"] == flat).to_numpy()
            score = short["partspec"].to_numpy()
            by_bound = short.sort("bound", descending=True, maintain_order=True).unique("smiles", keep="first", maintain_order=True)
            at = np.flatnonzero((by_bound["smiles"] == flat).to_numpy())
            row |= {"n_pairs": len(a), "n_molecules": short.height,
                    "joined": any((int(x), int(y)) in truth for x, y in zip(a, b, strict=True)),
                    "shortlisted": bool(hit.any()),
                    "rank": float(1 + (score[~hit] > score[hit].max()).sum() + 0.5 * (score[~hit] == score[hit].max()).sum()) if hit.any() else None,
                    "rank_bound": float(at[0] + 1) if len(at) else None}
        else:
            d = db.filter(pl.col("qid") == r["qid"])
            if not d["is_true"].any():
                continue
            if d.height > db_cap:
                d = pl.concat([d.filter("is_true"), d.filter(~pl.col("is_true")).sample(db_cap, seed=0)])
            score, is_true = index.score_smiles(query, d["smiles"].to_list(), withheld, workers), d["is_true"].to_numpy()
            best = score[is_true].max()
            row |= {"n_pairs": d.height, "rank": float(1 + (score[~is_true] > best).sum() + 0.5 * (score[~is_true] == best).sum())}
        rows.append(row)
    return pl.DataFrame(rows)


def query_masses(store: SpectrumStore, rows) -> list[float]:
    """Neutral masses the query's [M+H]+ precursors imply, one per distinct value at 1 mDa."""
    mz = [float(store.precursor_mz[i]) for i in rows if store.adducts.names[store.adduct_id[i]] == ADDUCT]
    return sorted({round(m - (M_H - ELECTRON), 3) for m in mz})


_SHARED: tuple[PartSpectra, SpectrumStore, int, float] | None = None  # per worker process


def _share(index: Path, store: Path, k: int, ppm: float) -> None:
    global _SHARED
    _SHARED = (PartSpectra.load(index), SpectrumStore(path=store), k, ppm)


def _rows_one(r: dict) -> pl.DataFrame | None:
    index, store, k, ppm = _SHARED
    query = Query.of(store, r["spectra"])
    masses = r.get("masses") or query_masses(store, r["spectra"])
    if not query.dense or not masses:
        return None
    withheld = index.withheld([r["mol_id"]] if r.get("mol_id") is not None else [])
    rows = index.products(index.shortlist(query, masses, k=4 * k, ppm=ppm, withheld=withheld)).head(k)
    return rows.with_columns(qid=pl.lit(r["qid"], dtype=pl.Int64))


def candidate_rows(index: PartSpectra, queries: pl.DataFrame, store: SpectrumStore, k: int, ppm: float,
                   workers: int = 1) -> pl.DataFrame:
    """(qid, smiles, part_a, part_b, bound, partspec, n_pairs, n_cuts): each query's best `k` recombined molecules,
    best first, at its `masses` (a list column) or else the masses its own precursors imply. A query's own
    molecule (`mol_id`, when the table has one) is withheld."""
    global _SHARED
    tasks = queries.select([c for c in ("qid", "spectra", "mol_id", "masses") if c in queries.columns]).to_dicts()
    if workers > 1:  # spawned, each with its own memory map of the index: polars does not survive a fork
        with mp.get_context("spawn").Pool(workers, _share, (index.path, store.path, k, ppm)) as pool:
            out = list(pool.imap(_rows_one, tasks, chunksize=4))
    else:
        _SHARED = (index, store, k, ppm)
        out = [_rows_one(t) for t in tasks]
    return pl.concat([o for o in out if o is not None]).select(
        "qid", "smiles", "part_a", "part_b", "bound", "partspec", "n_pairs", "n_cuts")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="index the enveda-180 structures outside the eval pools")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet",
                   help="eval queries whose molecules are left out; pass an empty path to index everything")
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--max-parents", type=int, default=MAX_PARENTS)
    e = sub.add_parser("eval", help="reach, shortlist recall and rank on e180 samples")
    e.add_argument("--index", type=Path, required=True)
    e.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    e.add_argument("--pool", type=Path, default=ROOT / "data/eval/pool.parquet")
    e.add_argument("--n", type=int, default=100)
    e.add_argument("--seed", type=int, default=0, help="of the query sample")
    e.add_argument("--db-cap", type=int, default=2000)
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--out", type=Path)
    r = sub.add_parser("rows", help="write each query's best recombined molecules")
    r.add_argument("--index", type=Path, required=True)
    r.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    r.add_argument("--store", type=Path, help="spectrum store of the queries; the corpus store by default")
    r.add_argument("--pool", help="only this eval pool's queries")
    r.add_argument("--k", type=int, default=500)
    r.add_argument("--ppm", type=float, default=5.0)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    store = SpectrumStore(path=args.store) if getattr(args, "store", None) else SpectrumStore()
    if args.cmd == "build":
        exclude = read_queries(args.queries)["mol_id"].to_numpy() if args.queries.is_file() else None
        index = PartSpectra.build(e180_structures(exclude), store, args.workers, args.max_parents)
        index.save(args.out)
        print(f"{index.parts.height} parts of {len(index.a['mols'])} molecules; {len(index.a['sig_bin'])} signature bins")
        return
    index = PartSpectra.load(args.index)
    if args.cmd == "rows":
        queries = read_queries(args.queries)
        rows = candidate_rows(index, queries.filter(pl.col("pool") == args.pool) if args.pool else queries, store, args.k, args.ppm, args.workers)
        rows.write_parquet(args.out)
        print(f"{rows.height} rows for {rows['qid'].n_unique()} queries -> {args.out}")
        return
    result = evaluate(index, read_queries(args.queries), store, args.pool, args.n, args.db_cap, args.workers, args.seed)
    if args.out:
        result.write_parquet(args.out)
    for (cls,), g in result.sort("cls").group_by("cls", maintain_order=True):
        rank = g["rank"].fill_null(np.inf).to_numpy()
        line = f"e180 {cls} n={g.height}: MRR@25 {np.where(rank <= 25, 1 / rank, 0).mean():.3f}, top-1 {(rank <= 1).mean():.3f}, top-25 {(rank <= 25).mean():.3f}"
        if cls == "C3":
            by_bound = g["rank_bound"].fill_null(np.inf).to_numpy()
            line += (f"; joined {g['joined'].mean():.3f}, in the bound's top 2000 {g['shortlisted'].mean():.3f}, "
                     f"MRR@25 by bound alone {np.where(by_bound <= 25, 1 / by_bound, 0).mean():.3f}, median pairs {g['n_pairs'].median():.0f}, "
                     f"median molecules among the 2000 {g['n_molecules'].median():.0f}")
        print(line)


if __name__ == "__main__":
    main()
