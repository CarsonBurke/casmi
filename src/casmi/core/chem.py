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

from casmi.core.cache import CACHE, CSRCache, FingerprintCache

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

ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se", "Na", "K", "As")
ELEMENT_INDEX = {e: i for i, e in enumerate(ELEMENTS)}
ELEMENT_MASSES = np.array([MONOISOTOPIC[e] for e in ELEMENTS], dtype=np.float64)

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
_FORMULA_CHARGE = re.compile(r"[+-]\d*$")


def parse_formula(formula: str) -> dict[str, int]:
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
CANONICAL_ADDUCTS: tuple[str, ...] = (
    "[M+2Na-H]+",
    "[M+C2H4N]+",
    "[M+C2H4O2-H]-",
    "[M+CH2O2-H]-",
    "[M+CH5O]+",
    "[M+Cl]-",
    "[M+H]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Na]+",
    "[M-2H2O+H]+",
    "[M-2H]-",
    "[M-C3H6NO2]-",
    "[M-CH3]-",
    "[M-H2N]+",
    "[M-H2O+H]+",
    "[M-H2O-H]-",
    "[M-H2O]+",
    "[M-H5O3]+",
    "[M-H]-",
    "[M]+",
    "[M]-",
)
_ADDUCT_ALIASES = {
    "M+H": "[M+H]+",
    "[M+H]": "[M+H]+",
    "M+H+": "[M+H]+",
    "M-H": "[M-H]-",
    "[M-H]": "[M-H]-",
    "M-H-": "[M-H]-",
    "M+Na": "[M+Na]+",
    "[M+Na]": "[M+Na]+",
    "M+Na+": "[M+Na]+",
    "M+K": "[M+K]+",
    "[M+K]": "[M+K]+",
    "M+K+": "[M+K]+",
    "M+NH4": "[M+NH4]+",
    "[M+NH4]": "[M+NH4]+",
    "M+NH4+": "[M+NH4]+",
    "M+Cl": "[M+Cl]-",
    "[M+Cl]": "[M+Cl]-",
    "M+Cl-": "[M+Cl]-",
    "M-H2O+H": "[M-H2O+H]+",
    "M+H-H2O": "[M-H2O+H]+",
    "M-H2O-H": "[M-H2O-H]-",
    "M-H-H2O": "[M-H2O-H]-",
    "M+2H": "[M+2H]2+",
    "M+2H2+": "[M+2H]2+",
    "M+2H++": "[M+2H]2+",
    "M-2H": "[M-2H]2-",
    "M-2H2-": "[M-2H]2-",
    "M-2H--": "[M-2H]2-",
    "M+2Na2+": "[M+2Na]2+",
    "M+H+Na2+": "[M+H+Na]2+",
    "M+H+NH42+": "[M+H+NH4]2+",
    "2M+H": "[2M+H]+",
    "2M+Na": "[2M+Na]+",
    "2M-H": "[2M-H]-",
    "M+FA-H": "[M+CH2O2-H]-",
    "M+HAc-H": "[M+C2H4O2-H]-",
    "M+Hac-H": "[M+C2H4O2-H]-",
    "M+ACN+H": "[M+C2H4N]+",
    "M+MeCN+H": "[M+C2H4N]+",
    "M+ACN+Na": "[M+C2H3N+Na]+",
    "M+MeOH+H": "[M+CH5O]+",
}
_ADDUCT_NEUTRAL_ALIASES = {
    "FA": "CH2O2",
    "HAc": "C2H4O2",
    "Hac": "C2H4O2",
    "HAC": "C2H4O2",
    "AcOH": "C2H4O2",
    "ACN": "C2H3N",
    "MeCN": "C2H3N",
    "MeOH": "CH4O",
    "DMSO": "C2H6OS",
    "TFA": "C2HF3O2",
    "IsoProp": "C3H8O",
    "IPA": "C3H8O",
}
_ADDUCT_NEUTRAL_RE = re.compile(
    rf"(?<=[+-])(\d*)({'|'.join(sorted(_ADDUCT_NEUTRAL_ALIASES, key=len, reverse=True))})(?=[+\-\]]|$)"
)
_BARE_SIGNED_ADDUCT_RE = re.compile(r"^(\d*M(?:[+-]\d*[A-Za-z0-9]+)*)([+-]+)$")
_AMBIGUOUS_CHARGE_END_RE = re.compile(r"[0-9][+-]$")


@lru_cache(maxsize=4096)
def parse_adduct(name: str) -> Adduct | None:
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


def _build_canonical_adduct_map(
    adducts: Sequence[str],
) -> dict[tuple[int, tuple[tuple[str, int], ...], int], str]:
    out: dict[tuple[int, tuple[tuple[str, int], ...], int], str] = {}
    for name in adducts:
        pa = parse_adduct(name)
        if pa is not None:
            out.setdefault((pa.n_mol, pa.delta, pa.charge), name)
    return out


_CANONICAL_ADDUCT_BY_ION = _build_canonical_adduct_map(CANONICAL_ADDUCTS)


def _canonicalize_parsed_adduct(name: str) -> str | None:
    pa = parse_adduct(name)
    if pa is None:
        return None
    return _CANONICAL_ADDUCT_BY_ION.get((pa.n_mol, pa.delta, pa.charge), name)


@lru_cache(maxsize=4096)
def normalize_adduct_alias(name: str | None) -> str:
    if not name:
        return ""
    s = str(name).strip()
    if not s:
        return ""
    direct = _ADDUCT_ALIASES.get(s)
    if direct is not None:
        return _canonicalize_parsed_adduct(direct) or direct
    canon = _canonicalize_parsed_adduct(s)
    if canon is not None:
        return canon
    sub = _ADDUCT_NEUTRAL_RE.sub(lambda m: f"{m.group(1)}{_ADDUCT_NEUTRAL_ALIASES[m.group(2)]}", s)
    if sub != s:
        direct_sub = _ADDUCT_ALIASES.get(sub)
        if direct_sub is not None:
            return _canonicalize_parsed_adduct(direct_sub) or direct_sub
        canon_sub = _canonicalize_parsed_adduct(sub)
        if canon_sub is not None:
            return canon_sub
    if not _AMBIGUOUS_CHARGE_END_RE.search(sub):
        m_bare = _BARE_SIGNED_ADDUCT_RE.match(sub)
        if m_bare:
            cand = f"[{m_bare.group(1)}]{m_bare.group(2)}"
            canon_cand = _canonicalize_parsed_adduct(cand)
            if canon_cand is not None:
                return canon_cand
    return s


def adduct_carrier(name: str) -> tuple[int, dict[str, int] | None]:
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
    kinds = {n: adduct_kind(n) for n in scans[adduct].drop_nulls().unique().to_list()}
    negative = {n for n in kinds if (p := parse_adduct(n)) is not None and p.charge < 0}
    kind = pl.col(adduct).replace_strict(kinds, default="unknown", return_dtype=pl.String).fill_null("unknown")
    return scans.group_by(key, maintain_order=True).agg(
        *[(kind == k).mean().cast(pl.Float32).alias(f"ad_{k}") for k in ADDUCT_KINDS[:-1]],
        pl.col(adduct).is_in(list(negative)).fill_null(False).mean().cast(pl.Float32).alias("ad_negative"),
    )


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


_TAUTOMER = rdMolStandardize.TautomerEnumerator()


def metric_key(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return metric_key_mol(mol) if mol is not None else None


def metric_key_mol(mol: Chem.Mol) -> str | None:
    Chem.RemoveStereochemistry(mol)
    try:
        return Chem.MolToInchiKey(_TAUTOMER.Canonicalize(mol))[:14] or None
    except (ValueError, RuntimeError):
        return None


def truth_tautomers(smiles: str) -> list[Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return []
    Chem.RemoveStereochemistry(mol)
    try:
        return [mol, *_TAUTOMER.Enumerate(mol)]
    except (ValueError, RuntimeError):
        return [mol]


class TruthMatch:
    def __init__(self, truth: str):
        self.key = metric_key(truth) if truth else None
        self._keys: dict[str, str | None] = {}

    def __call__(self, smiles: str | None) -> bool:
        if self.key is None or not smiles:
            return False
        if smiles not in self._keys:
            self._keys[smiles] = metric_key(smiles)
        return self._keys[smiles] == self.key


KEY = np.dtype("S14")


def _key_column(smiles: list[str]) -> np.ndarray:
    return np.array([metric_key(s) or "" for s in smiles], KEY)


def _value_task(task: tuple[type[StructureValues], int, list[str]]) -> tuple[int, np.ndarray]:
    cls, start, smiles = task
    return start, cls.column(smiles)


class StructureValues(CSRCache):
    NAME: str
    DTYPE: np.dtype
    COLUMN = "value"
    COMMIT_ROWS = 1 << 17
    CHUNK = 64

    def __init__(self, root: Path | None = None):
        super().__init__(root or CACHE / self.NAME, self._columns, {None: {self.COLUMN: (self.DTYPE, ())}})

    @staticmethod
    def column(smiles: list[str]) -> np.ndarray:
        raise NotImplementedError

    @classmethod
    def _columns(cls, smiles: list[str]) -> tuple[dict, dict]:
        return {cls.COLUMN: cls.column(smiles)}, {}

    def values(self, smiles: Sequence[str | None], workers: int = 1, chunk: int | None = None, *,
               counts: dict[str, int] | None = None, require_cached: bool = False) -> np.ndarray:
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
        found = self.found(smiles)
        rows = found["row"].to_numpy()
        order = np.argsort(rows)
        values = np.empty(len(rows), self.DTYPE)
        values[order] = self.columns()[self.COLUMN][rows[order]] if len(rows) else values[:0]
        return self._frame(found["smiles"], values)

    def _frame(self, smiles, values: np.ndarray) -> pl.DataFrame:
        kind = pl.Binary if self.DTYPE.kind == "S" else pl.Series(values[:0]).dtype
        return pl.DataFrame({"smiles": smiles, self.COLUMN: values}, schema={"smiles": pl.String, self.COLUMN: kind})

    def _compute(self, smiles: list[str], workers: int, chunk: int) -> np.ndarray:
        out = np.empty(len(smiles), self.DTYPE)
        if not smiles:
            return out
        if workers <= 1 or len(smiles) <= chunk:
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
    NAME = "metric_keys_s14"
    DTYPE = KEY
    COLUMN = "key"

    @staticmethod
    def column(smiles: list[str]) -> np.ndarray:
        return _key_column(smiles)

    def keys(self, smiles: Sequence[str | None], workers: int = 1, chunk: int = 64, *,
             counts: dict[str, int] | None = None, require_cached: bool = False) -> np.ndarray:
        return self.values(smiles, workers, chunk, counts=counts, require_cached=require_cached)


def _skeleton_column(smiles: list[str]) -> np.ndarray:
    from casmi.core.structure.skeleton import skeleton_digest

    return np.array([skeleton_digest(s) for s in smiles], np.uint64)


class Skeletons(StructureValues):
    DTYPE = np.dtype(np.uint64)
    COLUMN = "skeleton"
    CHUNK = 4096

    def __init__(self, root: Path | None = None):
        from casmi.core.structure.skeleton import SKELETON

        super().__init__(root or CACHE / f"skeletons_{SKELETON}")

    @staticmethod
    def column(smiles: list[str]) -> np.ndarray:
        return _skeleton_column(smiles)


def skeletons(smiles: Sequence[str | None], workers: int = 1) -> np.ndarray:
    return Skeletons().values(smiles, workers)


def _held_keys(smiles: pl.Series) -> np.ndarray:
    held = MetricKeys().held(smiles.drop_nulls().unique())
    return smiles.to_frame().join(held, on="smiles", how="left", maintain_order="left")["key"].fill_null(b"").to_numpy().astype(KEY)


def _key_rows(smiles: pl.Series, keys: np.ndarray, rows: np.ndarray, workers: int) -> np.ndarray:
    rows = rows[keys[rows] == b""]
    keys[rows] = metric_keys(smiles.gather(rows), workers)
    return keys


def _texts(smiles: pl.Series, groups) -> pl.DataFrame:
    from casmi.core.structure.composition import composition_rings

    comp, rings = composition_rings(smiles)
    group = pl.Series(np.asarray(groups)) if groups is not None else pl.repeat(0, len(smiles), eager=True)
    return pl.DataFrame({"comp": comp, "rings": rings, "group": group}).with_row_index("i")


def _may_match(rows: pl.DataFrame, targets: pl.DataFrame) -> pl.DataFrame:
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
    smiles = pl.Series("smiles", smiles, dtype=pl.String)
    keys = _held_keys(smiles)
    frame = _texts(smiles, groups)
    loose = pl.col("comp") == 0
    n_loose = loose.sum().over("group")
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
    return MetricKeys().keys(smiles, workers)


def metric_keys_chunk(smis: list[str]) -> list[str]:
    RDLogger.DisableLog("rdApp.*")
    out: list[str] = []
    for smi in smis:
        if not smi:
            out.append("")
            continue
        mk = metric_key(smi)
        if isinstance(mk, bytes):
            out.append(mk.decode("utf-8"))
        else:
            out.append(mk or smi)
    return out


_NORMALIZER = rdMolStandardize.Normalizer()
_UNCHARGER = rdMolStandardize.Uncharger()


def tautomer_enumerator(max_tautomers: int | None = None) -> rdMolStandardize.TautomerEnumerator:
    if max_tautomers is None:
        return _TAUTOMER
    capped = rdMolStandardize.TautomerEnumerator()
    capped.SetMaxTautomers(max_tautomers)
    capped.SetMaxTransforms(max_tautomers)
    return capped


def canonical_drawing(mol: Chem.Mol, tautomers: rdMolStandardize.TautomerEnumerator | None = None) -> Chem.Mol:
    try:
        return (tautomers or _TAUTOMER).Canonicalize(_NORMALIZER.normalize(mol))
    except (ValueError, RuntimeError):
        return mol


def structure_smiles(smiles: str | None) -> str | None:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(mol) if mol is not None else None


@cache
def _enumerator(max_tautomers: int | None) -> rdMolStandardize.TautomerEnumerator:
    return tautomer_enumerator(max_tautomers)


def drawing_smiles(smiles: str | None, max_tautomers: int | None = None) -> str | None:
    given = Chem.MolFromSmiles(smiles) if smiles else None
    if given is None:
        return None
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(given)) or given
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
    COMMIT_ROWS = 1 << 15
    KEY_CHUNK = 4096

    def __init__(self, max_tautomers: int | None = None, root: Path | None = None):
        name = "canonical_drawings" if max_tautomers is None else f"canonical_drawings_t{max_tautomers}"
        super().__init__(root or CACHE / name, partial(_drawing_columns, max_tautomers),
                         {"off": {"drawing": (np.dtype(np.uint8), ())}})
        self.max_tautomers = max_tautomers

    def drawings(self, smiles: Sequence[str | None], workers: int = 1, chunk: int = 64) -> list[str | None]:
        keys = pl.Series("smiles", self._structures(list(smiles), workers), dtype=pl.String)
        want = keys.drop_nulls().unique()
        held = self.held(want)
        todo = want.filter(~want.is_in(held["smiles"].implode())).to_list()
        new = pl.DataFrame({"smiles": todo, "drawing": self._compute(todo, workers, chunk)}, schema=held.schema)
        table = pl.concat([held, new])
        return keys.to_frame().join(table, on="smiles", how="left", maintain_order="left")["drawing"].to_list()

    def held(self, smiles: pl.Series) -> pl.DataFrame:
        found = self.found(smiles)
        rows = found["row"].to_numpy()
        cols = self.columns() if len(rows) else {}
        drawn: list[str | None] = [None] * len(rows)
        for i in np.argsort(rows).tolist():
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

        if workers <= 1 or len(tasks) == 1:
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
    return CanonicalDrawings(max_tautomers).drawings(smiles, workers)

def neutral_drawings(mol: Chem.Mol) -> Iterator[Chem.Mol]:
    def charged(m: Chem.Mol) -> int:
        return sum(a.GetFormalCharge() != 0 for a in m.GetAtoms())

    key, start = metric_key(Chem.MolToSmiles(mol)), charged(mol)
    if key is None or start == 0:
        return
    seen = {Chem.MolToSmiles(mol)}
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
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(_TAUTOMER.Canonicalize(mol))[:14] or None
    except (ValueError, RuntimeError):
        return None


def mol_formula_and_mass(mol: Chem.Mol) -> tuple[str, float]:
    formula = CalcMolFormula(mol)
    counts = parse_formula(formula)
    mass = formula_mass(counts) - Chem.GetFormalCharge(mol) * ELECTRON
    return formula, mass


MORGAN_BITS = 2048


MORGAN_RADIUS = 2


def _morgan_bits_chunk(smiles: list[str | None]) -> tuple[np.ndarray, None, np.ndarray]:
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
    parts = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if s is not None else None
        parts.append(np.zeros(0, np.uint16) if mol is None else np.flatnonzero(gen.GetFingerprintAsNumPy(mol)).astype(np.uint16))
    idx = np.concatenate(parts) if parts else np.zeros(0, np.uint16)
    return idx, None, np.array([len(p) for p in parts], np.int64)


def pack_morgan(idx: np.ndarray, off: np.ndarray, rows: np.ndarray) -> np.ndarray:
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
    return FingerprintCache(CACHE / f"morgan{MORGAN_RADIUS}-{MORGAN_BITS}", _morgan_bits_chunk, val_dtype=None)


def morgan_fingerprints(smiles: list[str], workers: int = 1, chunk: int = 8192) -> np.ndarray:
    if workers <= 1 or len(smiles) <= chunk:
        return _morgan_chunk(smiles)
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as ex:
        return np.concatenate(list(ex.map(_morgan_chunk, parts)))


def _tanimoto_numba_fn():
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
    global _TANIMOTO_U64
    if a.ndim == 2 and b.ndim == 2 and a.dtype == np.uint64 and b.dtype == np.uint64 and a.shape[0] > 0 and b.shape[0] > 0:
        if _TANIMOTO_U64 is None:
            _TANIMOTO_U64 = _tanimoto_numba_fn()
        return _TANIMOTO_U64(np.ascontiguousarray(a), np.ascontiguousarray(b))
    inter = np.bitwise_count(a[:, None, :] & b[None]).sum(-1, dtype=np.int32)
    union = np.bitwise_count(a).sum(1, dtype=np.int32)[:, None] + np.bitwise_count(b).sum(1, dtype=np.int32)[None] - inter
    return inter / np.maximum(union, 1)
