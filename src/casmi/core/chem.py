"""Masses, formulas, adducts and the metric's structure identity key."""

from __future__ import annotations

import multiprocessing as mp
import re
import sys
import time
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


ADDUCT_KINDS = ("protonated", "sodium", "ammonium", "other_carrier", "water", "unknown")


@lru_cache(maxsize=4096)
def adduct_kind(name: str | None) -> str:
    """The ion chemistry an adduct puts on its fragments (`ADDUCT_KINDS`): plain (de)protonation; a sodium,
    ammonium or other retained carrier (K, Cl, formate, acetate); a protonated precursor that already lost water;
    or unknown (missing, multimer, multiply charged or unparseable). Every served spectral reader reads protonated
    precursors at about three times the within-shortlist accuracy of the others
    (docs/experiments/2026-11-28_serve-errors_failure-mode-ranking.md), so a ranker blending them needs this."""
    if not name:
        return "unknown"
    ad = parse_adduct(name)
    if ad is None or ad.n_mol != 1 or abs(ad.charge) != 1:
        return "unknown"
    water, carrier = adduct_carrier(name)
    if carrier is None:
        return "water" if water else "protonated"
    if carrier == {"Na": 1}:
        return "sodium"
    if carrier == {"N": 1, "H": 4}:
        return "ammonium"
    return "other_carrier"


ADDUCT_MIX = ("ad_protonated", "ad_sodium", "ad_ammonium", "ad_other_carrier", "ad_water", "ad_negative")


def adduct_mix(scans: pl.DataFrame, key: str = "qid", adduct: str = "adduct") -> pl.DataFrame:
    """Per query (`key`), the share of its scans of each adduct kind (`adduct_kind`) and of negative mode: one row a
    query, columns `ADDUCT_MIX` (Float32). Unknown scans count in the denominator, so the shares can sum below one."""
    kinds = {n: adduct_kind(n) for n in scans[adduct].drop_nulls().unique().to_list()}
    negative = {n for n in kinds if (p := parse_adduct(n)) is not None and p.charge < 0}
    kind = pl.col(adduct).replace_strict(kinds, default="unknown", return_dtype=pl.String).fill_null("unknown")
    return scans.group_by(key, maintain_order=True).agg(
        *[(kind == k).mean().cast(pl.Float32).alias(f"ad_{k}") for k in ADDUCT_KINDS[:-1]],
        pl.col(adduct).is_in(list(negative)).fill_null(False).mean().cast(pl.Float32).alias("ad_negative"),
    )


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
    return metric_key_mol(mol) if mol is not None else None


def metric_key_mol(mol: Chem.Mol) -> str | None:
    """The metric key of a parsed molecule. Removes stereochemistry from the input."""
    Chem.RemoveStereochemistry(mol)
    try:
        return Chem.MolToInchiKey(_TAUTOMER.Canonicalize(mol))[:14] or None
    except (ValueError, RuntimeError):
        return None


def truth_tautomers(smiles: str) -> list[Chem.Mol]:
    """The truth and every tautomer the metric key's enumerator reaches from it, all stereo removed (the truth
    first): drawings of the truth's key, though not every drawing of it (the enumeration is not symmetric and stops at
    its transform limit; `TruthMatch` decides identity). Empty where RDKit cannot read it."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return []
    Chem.RemoveStereochemistry(mol)
    try:
        return [mol, *_TAUTOMER.Enumerate(mol)]
    except (ValueError, RuntimeError):
        return [mol]


class TruthMatch:
    """Whether a structure is a query's truth: the one hit test for every reach, rank and exclusion that compares
    structures with a truth. A structure is the truth exactly when its `metric_key` is the truth's (stereo-free,
    tautomer-canonical), never by SMILES or full InChIKey: a product written without stereo is the truth drawn with
    it, and a tautomer of the truth is the truth.

    A key costs 13-36 ms: a search prefilters by what every drawing of the truth shares, its heavy-atom skeleton
    (`casmi.generate.switch.skeleton_hash`), not by an enumeration of the truth's tautomers (RDKit's enumeration is
    not symmetric and stops at its transform limit: a drawing it misses can still carry the truth's key). Keys are
    cached per instance."""

    def __init__(self, truth: str):
        self.key = metric_key(truth) if truth else None
        self._keys: dict[str, str | None] = {}

    def __call__(self, smiles: str | None) -> bool:
        if self.key is None or not smiles:
            return False
        if smiles not in self._keys:
            self._keys[smiles] = metric_key(smiles)
        return self._keys[smiles] == self.key


KEY = np.dtype("S14")  # a metric key as stored: ASCII, b"" where `metric_key` gives none


def _key_column(smiles: list[str]) -> np.ndarray:
    return np.array([metric_key(s) or "" for s in smiles], KEY)


def _value_task(task: tuple[type[StructureValues], int, list[str]]) -> tuple[int, np.ndarray]:
    cls, start, smiles = task
    return start, cls.column(smiles)


class StructureValues(CSRCache):
    """One fixed-size value (`DTYPE`) of every SMILES any run has asked for, by the SMILES exactly as given: a
    function of a structure computed once project-wide (`column` of a chunk of SMILES). Keying by structure (a
    canonical SMILES) would be exact only if the value were a function of the structure, which RDKit does not promise
    for the metric key where enumeration stops at its limits: which tautomers it reaches follows the input's atom
    order (no case was found in 2,089 such molecules respelled once). Lookups binary-search the memory-mapped key
    index, so a query costs its own size, not the store's. Missing values are computed outside the lock in small
    tasks and committed every `COMMIT_ROWS`, so a long job keeps its progress and never blocks another run."""

    NAME: str  # the store's directory under `CACHE`
    DTYPE: np.dtype
    COLUMN = "value"  # the store's one column
    COMMIT_ROWS = 1 << 17
    CHUNK = 64  # SMILES a task

    def __init__(self, root: Path | None = None):
        super().__init__(root or CACHE / self.NAME, self._columns, {None: {self.COLUMN: (self.DTYPE, ())}})

    @staticmethod
    def column(smiles: list[str]) -> np.ndarray:
        """The values of `smiles` (none null), computed."""
        raise NotImplementedError

    @classmethod
    def _columns(cls, smiles: list[str]) -> tuple[dict, dict]:
        return {cls.COLUMN: cls.column(smiles)}, {}

    def values(self, smiles: Sequence[str | None], workers: int = 1, chunk: int | None = None, *,
               counts: dict[str, int] | None = None, require_cached: bool = False) -> np.ndarray:
        """The value of each entry of `smiles` (zero, which is b"" for bytes, for a null), computing the missing
        ones with `workers` processes, `chunk` SMILES a task, and caching them."""
        given = pl.Series("smiles", smiles, dtype=pl.String)
        want = given.drop_nulls().unique()
        held = self.held(want)
        todo = want.filter(~want.is_in(held["smiles"].implode())).to_list()
        if counts is not None:
            counts.update(hits=held.height, misses=len(todo))
        if require_cached and todo:
            raise ValueError(f"{self.root.name}: {len(todo)} drawings were not precomputed")
        table = pl.concat([held, self._frame(todo, self._compute(todo, workers, chunk or self.CHUNK))])
        out = given.to_frame().join(table.with_row_index("at"), on="smiles", how="left", maintain_order="left")["at"]
        values = np.zeros(len(given), self.DTYPE)
        found = out.is_not_null().to_numpy()
        values[found] = table[self.COLUMN].to_numpy().astype(self.DTYPE)[out.drop_nulls().to_numpy()]
        return values

    def held(self, smiles: pl.Series) -> pl.DataFrame:
        """(smiles, `COLUMN`) of the distinct `smiles` the store holds, nothing computed."""
        found = self.found(smiles)
        rows = found["row"].to_numpy()
        order = np.argsort(rows)  # read the memory-mapped column in file order
        values = np.empty(len(rows), self.DTYPE)
        values[order] = self.columns()[self.COLUMN][rows[order]] if len(rows) else values[:0]
        return self._frame(found["smiles"], values)

    def _frame(self, smiles, values: np.ndarray) -> pl.DataFrame:
        kind = pl.Binary if self.DTYPE.kind == "S" else pl.Series(values[:0]).dtype
        return pl.DataFrame({"smiles": smiles, self.COLUMN: values}, schema={"smiles": pl.String, self.COLUMN: kind})

    def _compute(self, smiles: list[str], workers: int, chunk: int) -> np.ndarray:
        """Values of `smiles` (none cached), added to the cache every `COMMIT_ROWS`. Tasks are scheduled dynamically
        and collected in completion order: a value's cost can span orders of magnitude (a metric key's three), and an
        in-order window would leave workers idle behind a slow task."""
        out = np.empty(len(smiles), self.DTYPE)
        if not smiles:
            return out
        if workers <= 1 or len(smiles) <= chunk:  # one task: a pool would only add its start-up
            out[:] = type(self).column(smiles)
            self.add(smiles, {self.COLUMN: out})
            return out
        tasks = [(type(self), i, smiles[i:i + chunk]) for i in range(0, len(smiles), chunk)]
        pending: list[int] = []
        with mp.get_context("forkserver").Pool(min(workers, len(tasks))) as pool:
            for start, values in tqdm(pool.imap_unordered(_value_task, tasks), total=len(tasks), desc=self.root.name,
                                      disable=len(tasks) < 64, mininterval=10):
                out[start:start + len(values)] = values
                pending.append(start)
                if len(pending) * chunk >= self.COMMIT_ROWS:
                    self._commit(smiles, out, pending, chunk)
        self._commit(smiles, out, pending, chunk)
        return out

    def _commit(self, smiles: list[str], values: np.ndarray, starts: list[int], chunk: int) -> None:
        if starts:
            done = np.concatenate([np.arange(s, min(s + chunk, len(smiles))) for s in starts])
            self.add([smiles[i] for i in done.tolist()], {self.COLUMN: values[done]})
            starts.clear()


class MetricKeys(StructureValues):
    """`metric_key` of every SMILES any run has keyed (S14, b"" where it gives none), by the SMILES exactly as given.

    A key costs about .4-.6 ms of CPU per tautomer RDKit enumerates (98% of `metric_key`): 1.5 ms at the median, a
    mean of 13 ms for mined and 30 ms for generated decoys, up to a second for peptide-like and polycarbonyl ones that
    reach the enumerator's limits (the 5% that do take over half the CPU; `scripts/keyfast/profile.py`,
    data/tmp/cpufast_20261121). Where a key only has to be compared with others', key the rows whose skeleton could
    share one (`keys_sharing`)."""

    NAME = "metric_keys_s14"
    DTYPE = KEY
    COLUMN = "key"

    @staticmethod
    def column(smiles: list[str]) -> np.ndarray:
        return _key_column(smiles)

    def keys(self, smiles: Sequence[str | None], workers: int = 1, chunk: int = 64, *,
             counts: dict[str, int] | None = None, require_cached: bool = False) -> np.ndarray:
        """The metric key of each entry of `smiles` (S14; b"" where RDKit gives none, or for a null), computing the
        missing ones with `workers` processes, `chunk` SMILES a task, and caching them. Optional `counts`
        records hits and misses for distinct non-null spellings at lookup time, including cached empty keys.
        With `require_cached`, any miss fails before computing a key."""
        return self.values(smiles, workers, chunk, counts=counts, require_cached=require_cached)


def _skeleton_column(smiles: list[str]) -> np.ndarray:
    from casmi.structure.skeleton import skeleton_digest

    return np.array([skeleton_digest(s) for s in smiles], np.uint64)


class Skeletons(StructureValues):
    """`casmi.structure.skeleton.skeleton_digest` of every SMILES any run has asked for (u64, 0 where RDKit cannot
    read it), by the SMILES exactly as given: two structures can share a metric key only if they share it, at about
    .1 ms a structure against the key's 13-30 ms. One store per skeleton definition (`SKELETON` in its name)."""

    DTYPE = np.dtype(np.uint64)
    COLUMN = "skeleton"
    CHUNK = 4096

    def __init__(self, root: Path | None = None):
        from casmi.structure.skeleton import SKELETON

        super().__init__(root or CACHE / f"skeletons_{SKELETON}")

    @staticmethod
    def column(smiles: list[str]) -> np.ndarray:
        return _skeleton_column(smiles)


def skeletons(smiles: Sequence[str | None], workers: int = 1) -> np.ndarray:
    """The skeleton digest of each SMILES (u64; 0 where RDKit cannot read it, or for a null), through the store every
    run shares (`Skeletons`)."""
    return Skeletons().values(smiles, workers)


def _held_keys(smiles: pl.Series) -> np.ndarray:
    """The metric key of each of `smiles` the shared store holds (S14), b"" for the others and for nulls; nothing
    computed."""
    held = MetricKeys().held(smiles.drop_nulls().unique())
    return smiles.to_frame().join(held, on="smiles", how="left", maintain_order="left")["key"].fill_null(b"").to_numpy().astype(KEY)


def _key_rows(smiles: pl.Series, keys: np.ndarray, rows: np.ndarray, workers: int) -> np.ndarray:
    """`keys` with `rows` keyed through `metric_keys` (the rows the store already answered are not asked again)."""
    rows = rows[keys[rows] == b""]
    keys[rows] = metric_keys(smiles.gather(rows), workers)
    return keys


def _texts(smiles: pl.Series, groups) -> pl.DataFrame:
    """(i, group, comp, rings) of `smiles`: `casmi.structure.composition` read from the text (comp 0, rings -1:
    unknown, which matches anything); group 0 for all where `groups` is None."""
    from casmi.structure.composition import composition_rings

    comp, rings = composition_rings(smiles)
    group = pl.Series(np.asarray(groups)) if groups is not None else pl.repeat(0, len(smiles), eager=True)
    return pl.DataFrame({"comp": comp, "rings": rings, "group": group}).with_row_index("i")


def _may_match(rows: pl.DataFrame, targets: pl.DataFrame) -> pl.DataFrame:
    """The `rows` (`_texts`) whose composition and ring count can be a target's of their group: either unknown, or
    equal."""
    t = targets.select("group", "comp", "rings").unique()
    loose = t.filter(pl.col("comp") == 0).select("group").unique()
    t = t.filter(pl.col("comp") != 0)
    known = rows.filter(pl.col("comp") != 0)
    return pl.concat([
        rows.filter(pl.col("comp") == 0),
        known.join(loose, on="group", how="semi"),
        known.filter(pl.col("rings") >= 0).join(t.filter(pl.col("rings") >= 0), on=["group", "comp", "rings"], how="semi"),
        known.join(t.filter(pl.col("rings") < 0), on=["group", "comp"], how="semi"),
        known.filter(pl.col("rings") < 0).join(t, on=["group", "comp"], how="semi"),
    ]).unique("i")


def keys_sharing(smiles: Sequence[str | None], targets: Sequence[str | None], workers: int = 1, *,
                 groups: Sequence | np.ndarray | None = None,
                 target_groups: Sequence | np.ndarray | None = None) -> np.ndarray:
    """The metric key (S14, as `metric_keys`) of each of `smiles` that could share one with a target, b"" where none
    can: a key the shared store holds (`MetricKeys`) is read, whatever the row; of the rest, only a row whose skeleton
    is a target's (within its group where `groups`, one per row, and `target_groups`, one per target, are given) is
    keyed. Two structures of one key share a skeleton (`casmi.structure.skeleton`), so a row left b"" has a key equal
    to no target's, and wherever keys are compared with the targets' (a negative mask, a withheld or held-out
    structure, a query's truth or analogs) this answers as `metric_keys` does, while computing keys only for the rows
    that can match: typically a percent or less of a candidate pool (omni-full, d343f66 and c3f132b: 20k of 1.25M
    structures against an empty store). A target without a key (b"") matches nothing: compare non-empty keys only,
    as with `metric_keys`.

    Three stages, each a necessary condition of the next: composition and ring count read from the SMILES text
    (`casmi.structure.composition`, a numba scan, after kaggle fa8e6557), then the skeleton (from its shared store,
    `skeletons`, drawn only for the rows the text leaves and the targets), then the key (new keys go to
    `MetricKeys`)."""
    if (groups is None) != (target_groups is None):
        raise ValueError("give groups for both the rows and the targets, or for neither")
    smiles = pl.Series("smiles", smiles, dtype=pl.String)
    keys = _held_keys(smiles)
    miss = _texts(smiles, groups).filter(pl.Series(keys == b"") & smiles.is_not_null())
    if miss.is_empty():
        return keys
    targets = pl.Series("smiles", targets, dtype=pl.String)
    theirs = _texts(targets, target_groups).filter(targets.is_not_null())
    miss = _may_match(miss, theirs)
    if miss.is_empty():
        return keys
    skel = skeletons(pl.concat([smiles.gather(miss["i"]), targets.gather(theirs["i"])]), workers)
    mine = miss.select("i", "group", skel=pl.Series(skel[:miss.height]))
    theirs = theirs.select("group", skel=pl.Series(skel[miss.height:]))
    need = mine.filter(pl.col("skel") != 0).join(theirs.filter(pl.col("skel") != 0).unique(), on=["group", "skel"],
                                                 how="semi")
    return _key_rows(smiles, keys, need["i"].to_numpy().astype(np.int64), workers)


def key_duplicates(smiles: Sequence[str | None], groups: Sequence | np.ndarray, workers: int = 1) -> np.ndarray:
    """Whether each row's metric key is held by an earlier row of its group (`groups`, one per row; rows in the given
    order): the rows to drop to deduplicate each group by key. A row without a key (b"") duplicates nothing. Keys read
    from the shared store where it holds them; of the rest, only the rows whose composition, ring count and then
    skeleton another row of their group shares are keyed (as in `keys_sharing`): a row alone on its skeleton in its
    group can hold no other row's key."""
    smiles = pl.Series("smiles", smiles, dtype=pl.String)
    keys = _held_keys(smiles)
    frame = _texts(smiles, groups)
    loose = pl.col("comp") == 0
    n_loose = loose.sum().over("group")  # rows of unknown composition in the group
    by_comp = pl.len().over("group", "comp")
    unknown_rings = (pl.col("rings") < 0).sum().over("group", "comp")
    partner = pl.when(loose).then(pl.len().over("group") > 1).otherwise(
        (n_loose > 0)
        | pl.when(pl.col("rings") < 0).then(by_comp > 1)
        .otherwise(pl.len().over("group", "comp", "rings") + unknown_rings > 1))
    near = frame.filter(smiles.is_not_null()).filter(partner)
    skel = pl.Series(skeletons(smiles.gather(near["i"]), workers))
    shared = near.with_columns(skel=skel).filter((pl.col("skel") != 0) & (pl.len().over("group", "skel") > 1))
    keys = _key_rows(smiles, keys, shared["i"].to_numpy().astype(np.int64), workers)
    keyed = frame.with_columns(key=pl.Series(keys, dtype=pl.Binary)).filter(pl.col("key") != b"")
    dup = keyed.filter(pl.col("i").rank("ordinal").over("group", "key") > 1)["i"].to_numpy()
    out = np.zeros(frame.height, bool)
    out[dup] = True
    return out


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
    with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as ex:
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


def _validate_smiles_inchikey_chunk(smiles: list[str]) -> list[bool]:
    """Torch-free worker: verify each SMILES parses in RDKit and yields a non-empty InChIKey."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    out: list[bool] = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is None:
            out.append(False)
            continue
        try:
            out.append(bool(Chem.MolToInchiKey(mol)))
        except (ValueError, RuntimeError):
            out.append(False)
    return out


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
