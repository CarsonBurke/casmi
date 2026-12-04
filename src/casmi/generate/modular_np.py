"""Parts-Not-Wholes modular natural-product & conjugate de novo assembler.

Two orthogonal, strictly leak-free CPU lanes bounded to ``<= 32`` unique ``metric_key``
proposals per query (zero NIST, zero ``pc_sids``, strict truth/embargo exclusion):

1. **Lane 1 (Neutral-Loss Ladder + Core Lookup + Site-Constrained Tailoring):**
   Detects 1-step and 2-step exact biosynthetic neutral losses, adduct-independent core
   ions (``M_target - delta +/- H+``), hydrated/radical losses, and diagnostic appendage
   reporter ions (``<= 15 ppm``), plus sub-spectrum library analogs whose formula differs
   from a target precursor formula by 1 or 2 canonical tailoring blocks (hexose,
   deoxyhexose, pentose, glucuronide, coumaroyl, caffeoyl, feruloyl, sinapoyl, galloyl,
   benzoyl, acetyl, malonyl, prenyl, methyl, sulfate, phosphate, hexosamine,
   N-acetylhexosamine). Ranks inferred cores via direct + shifted (modified) sub-spectrum
   cosine against strictly V4-clean ``library_open_v2`` donors plus NP/literature prior,
   and enumerates chemoselective, symmetry-deduplicated regioisomeric attachments
   (including disaccharides and 6''-O-acylated glycosides).

2. **Lane 2 (Two-Donor Complementary Piece Completion for Amide/Ester/Acetal Conjugates):**
   Combines two discovery paths:
     - *Path 2A (Sub-Spectrum Library Anchor):* retrieves top sub-spectrum matching V4-clean
       donors ``A``, computes the exact complementary formula ``F_B = T - F_A + H2O``, and
       pairs ``A`` with complementary-role donors ``B`` (whole molecules + V4-clean hydrolyzed
       building-block parts).
     - *Path 2B (Cleavage Ion / Neutral-Loss Pair Scan):* maps dominant query peaks across
       available polarities to protonated/deprotonated, acylium (``-H2O``), and neutral-loss
       piece hypotheses via ``O(log N)`` mass lookup, infers ``F_B = T - F_A + H2O``, awards
       a complementary-pair bonus when both halves appear in the MS2 spectrum, and forms
       exact-formula amide (including imide fallback), ester, or glycosidic bonds.
"""

from __future__ import annotations

import functools
import math
import multiprocessing
import threading
import warnings
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.aligned.analog_store import N_CARRIERS, carrier_of_adduct
from casmi.chem import ELEMENTS, MONOISOTOPIC, MetricKeys, formula_mass, hill, metric_key, parse_formula

RDLogger.DisableLog("rdApp.*")

if TYPE_CHECKING:
    from casmi.generate.donor_retriever import DonorEmbeddingBank

_POS_CARRIER_SLOTS: tuple[int, ...] = tuple(
    sorted({carrier_of_adduct("[M+H]+"), carrier_of_adduct("[M+Na]+"), carrier_of_adduct("[M+K]+")})
)
_NEG_CARRIER_SLOTS: tuple[int, ...] = (carrier_of_adduct("[M-H]-"),)


def _carrier_slots_for_polarity(polarity: int) -> tuple[int, ...]:
    """Map scan polarity (+1 / -1) to shared carrier CSR slots (`pos_H/Na/K` vs `neg_H`)."""
    return _POS_CARRIER_SLOTS if polarity >= 0 else _NEG_CARRIER_SLOTS

PROTON = 1.007276467
M_H2O = 2.0 * MONOISOTOPIC["H"] + MONOISOTOPIC["O"]
M_H = MONOISOTOPIC["H"]

# Reactive role bitmask (fast integer filtering without RDKit at retrieval time)
ROLE_ACID = 1 << 0
ROLE_AMINE = 1 << 1
ROLE_OH = 1 << 2
ROLE_PHENOL = 1 << 3
ROLE_GLYCOSYL = 1 << 4
ROLE_ACT_AROM = 1 << 5
ROLE_AMIDE_NH = 1 << 6

_ELEM_LIST = tuple(ELEMENTS)
_ELEM_IDX = {e: i for i, e in enumerate(_ELEM_LIST)}
_N_ELEM = len(_ELEM_LIST)


@functools.lru_cache(maxsize=65536)
def _cached_metric_key(canonical_smiles: str) -> str | None:
    return metric_key(canonical_smiles)


@functools.lru_cache(maxsize=65536)
def formula_to_vec(formula: str) -> tuple[int, ...] | None:
    """Parse a Hill formula string into a fixed-length tuple over ``ELEMENTS``."""
    parsed = parse_formula(formula)
    if not parsed:
        return None
    vec = [0] * _N_ELEM
    for el, cnt in parsed.items():
        idx = _ELEM_IDX.get(el)
        if idx is None or cnt < 0:
            return None
        vec[idx] = int(cnt)
    return tuple(vec)


def vec_to_hill(vec: Sequence[int]) -> str | None:
    """Convert an element-count vector back to a Hill formula string (None if any count < 0)."""
    counts: dict[str, int] = {}
    for el, cnt in zip(_ELEM_LIST, vec, strict=True):
        c = int(cnt)
        if c < 0:
            return None
        if c > 0:
            counts[el] = c
    if not counts:
        return None
    return hill(counts)


def vec_sub(a: Sequence[int], b: Sequence[int]) -> tuple[int, ...] | None:
    """Return ``a - b`` if every count is non-negative, else None."""
    out = [int(x) - int(y) for x, y in zip(a, b, strict=True)]
    if any(v < 0 for v in out):
        return None
    return tuple(out)


def vec_add(a: Sequence[int], b: Sequence[int]) -> tuple[int, ...]:
    """Return element-wise ``a + b``."""
    return tuple(int(x) + int(y) for x, y in zip(a, b, strict=True))


_H2O_VEC = formula_to_vec("H2O")
assert _H2O_VEC is not None


# ---------------------------------------------------------------------------
# Canonical biosynthetic tailoring blocks (Lane 1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TailoringBlock:
    """One canonical biosynthetic appendage added to a core scaffold.

    ``attach_smiles`` has a single dummy atom ``[*]`` marking the bond formed to the core
    atom (replacing one implicit H on the core attachment site, so net added formula equals
    ``delta_formula`` exactly).
    """

    name: str
    delta_formula: str
    delta_vec: tuple[int, ...]
    delta_mass: float
    attach_smiles: str
    kind: str  # "glycosyl", "acyl", "methyl", "prenyl", "inorganic"
    alt_nl_masses: tuple[float, ...] = ()
    pos_reporter_mzs: tuple[float, ...] = ()
    neg_reporter_mzs: tuple[float, ...] = ()
    prior_weight: float = 1.0
    specificity: float = 1.0  # Higher for larger/more diagnostic neutral losses


def _mk_block(
    name: str,
    delta_dict: Mapping[str, int],
    attach_smiles: str,
    kind: str,
    *,
    alt_nl: tuple[float, ...] = (),
    pos_rep: tuple[float, ...] = (),
    neg_rep: tuple[float, ...] = (),
    prior_weight: float = 1.0,
    specificity: float = 1.0,
) -> TailoringBlock:
    fm = hill(dict(delta_dict))
    vec = formula_to_vec(fm)
    assert vec is not None, f"Invalid tailoring formula for {name}: {fm}"
    dm = float(formula_mass(dict(delta_dict)))
    return TailoringBlock(
        name=name,
        delta_formula=fm,
        delta_vec=vec,
        delta_mass=dm,
        attach_smiles=attach_smiles,
        kind=kind,
        alt_nl_masses=alt_nl,
        pos_reporter_mzs=pos_rep,
        neg_reporter_mzs=neg_rep,
        prior_weight=prior_weight,
        specificity=specificity,
    )


TAILORING_BLOCKS: tuple[TailoringBlock, ...] = (
    # Glycosyl appendages
    _mk_block(
        "hexose",
        {"C": 6, "H": 10, "O": 5},
        "[*]C1OC(CO)C(O)C(O)C1O",
        "glycosyl",
        alt_nl=(180.06339, 120.04226, 144.04226),
        prior_weight=1.40,
        specificity=1.35,
    ),
    _mk_block(
        "deoxyhexose",
        {"C": 6, "H": 10, "O": 4},
        "[*]C1OC(C)C(O)C(O)C1O",
        "glycosyl",
        alt_nl=(164.06847, 128.04734),
        prior_weight=1.25,
        specificity=1.30,
    ),
    _mk_block(
        "pentose",
        {"C": 5, "H": 8, "O": 4},
        "[*]C1OCC(O)C(O)C1O",
        "glycosyl",
        alt_nl=(150.05282, 114.03169),
        prior_weight=1.20,
        specificity=1.25,
    ),
    _mk_block(
        "glucuronide",
        {"C": 6, "H": 8, "O": 6},
        "[*]C1OC(C(=O)O)C(O)C(O)C1O",
        "glycosyl",
        alt_nl=(194.04265, 158.02152),
        prior_weight=1.25,
        specificity=1.35,
    ),
    _mk_block(
        "hexosamine",
        {"C": 6, "H": 11, "N": 1, "O": 4},
        "[*]C1OC(CO)C(O)C(O)C1N",
        "glycosyl",
        alt_nl=(179.07937,),
        pos_rep=(162.07608,),
        prior_weight=0.90,
        specificity=1.20,
    ),
    _mk_block(
        "n_acetyl_hexosamine",
        {"C": 8, "H": 13, "N": 1, "O": 5},
        "[*]C1OC(CO)C(O)C(O)C1NC(C)=O",
        "glycosyl",
        alt_nl=(221.08994,),
        pos_rep=(204.08665,),
        prior_weight=0.95,
        specificity=1.30,
    ),
    # Phenolic / aliphatic acyl appendages
    _mk_block(
        "coumaroyl",
        {"C": 9, "H": 6, "O": 2},
        "[*]C(=O)C=Cc1ccc(O)cc1",
        "acyl",
        alt_nl=(164.04734,),
        pos_rep=(147.04406,),
        neg_rep=(163.04007, 145.02950),
        prior_weight=1.18,
        specificity=1.25,
    ),
    _mk_block(
        "caffeoyl",
        {"C": 9, "H": 6, "O": 3},
        "[*]C(=O)C=Cc1ccc(O)c(O)c1",
        "acyl",
        alt_nl=(180.04226,),
        pos_rep=(163.03897,),
        neg_rep=(179.03498, 161.02442),
        prior_weight=1.18,
        specificity=1.30,
    ),
    _mk_block(
        "feruloyl",
        {"C": 10, "H": 8, "O": 3},
        "[*]C(=O)C=Cc1ccc(O)c(OC)c1",
        "acyl",
        alt_nl=(194.05791,),
        pos_rep=(177.05462,),
        neg_rep=(193.05063, 175.04007),
        prior_weight=1.18,
        specificity=1.30,
    ),
    _mk_block(
        "sinapoyl",
        {"C": 11, "H": 10, "O": 4},
        "[*]C(=O)C=Cc1cc(OC)c(O)c(OC)c1",
        "acyl",
        alt_nl=(224.06847,),
        pos_rep=(207.06519,),
        neg_rep=(223.06120, 205.05063),
        prior_weight=1.08,
        specificity=1.30,
    ),
    _mk_block(
        "galloyl",
        {"C": 7, "H": 4, "O": 4},
        "[*]C(=O)c1cc(O)c(O)c(O)c1",
        "acyl",
        alt_nl=(170.02152,),
        pos_rep=(153.01824,),
        neg_rep=(169.01425,),
        prior_weight=1.22,
        specificity=1.30,
    ),
    _mk_block(
        "benzoyl",
        {"C": 7, "H": 4, "O": 1},
        "[*]C(=O)c1ccccc1",
        "acyl",
        alt_nl=(122.03678,),
        pos_rep=(105.03349,),
        neg_rep=(121.02950,),
        prior_weight=1.00,
        specificity=1.10,
    ),
    _mk_block(
        "acetyl",
        {"C": 2, "H": 2, "O": 1},
        "[*]C(C)=O",
        "acyl",
        alt_nl=(60.02113,),
        prior_weight=1.22,
        specificity=0.95,
    ),
    _mk_block(
        "malonyl",
        {"C": 3, "H": 2, "O": 3},
        "[*]C(=O)CC(=O)O",
        "acyl",
        alt_nl=(104.01096, 43.98983),
        prior_weight=1.10,
        specificity=1.10,
    ),
    # Small / terpenoid / inorganic tailoring
    _mk_block(
        "prenyl",
        {"C": 5, "H": 8},
        "[*]CC=C(C)C",
        "prenyl",
        alt_nl=(56.06260,),
        prior_weight=1.05,
        specificity=0.95,
    ),
    _mk_block(
        "methyl",
        {"C": 1, "H": 2},
        "[*]C",
        "methyl",
        alt_nl=(15.02348, 32.02621),
        prior_weight=1.20,
        specificity=0.80,
    ),
    _mk_block(
        "sulfate",
        {"S": 1, "O": 3},
        "[*]S(=O)(=O)O",
        "inorganic",
        alt_nl=(97.96738,),
        neg_rep=(96.96010,),
        prior_weight=1.15,
        specificity=1.30,
    ),
    _mk_block(
        "phosphate",
        {"P": 1, "H": 1, "O": 3},
        "[*]P(=O)(O)O",
        "inorganic",
        alt_nl=(97.97690,),
        neg_rep=(96.96962, 78.95905),
        prior_weight=0.95,
        specificity=1.25,
    ),
)

BLOCK_BY_NAME: dict[str, TailoringBlock] = {b.name: b for b in TAILORING_BLOCKS}

# Precomputed 1-step and 2-step tailoring delta lookup: delta_vec -> list[tuple[TailoringBlock, ...]]
_DELTA_TO_PATHS: dict[tuple[int, ...], list[tuple[TailoringBlock, ...]]] = defaultdict(list)
for _b in TAILORING_BLOCKS:
    _DELTA_TO_PATHS[_b.delta_vec].append((_b,))

_TWO_STEP_FIRST = ("hexose", "deoxyhexose", "pentose", "glucuronide", "methyl", "acetyl")
_TWO_STEP_SECOND = (
    "hexose",
    "deoxyhexose",
    "pentose",
    "glucuronide",
    "coumaroyl",
    "caffeoyl",
    "feruloyl",
    "sinapoyl",
    "galloyl",
    "benzoyl",
    "acetyl",
    "malonyl",
    "methyl",
    "sulfate",
)
_TWO_STEP_PAIRS: list[tuple[TailoringBlock, TailoringBlock]] = []
_seen_pair_names: set[tuple[str, str]] = set()
for _n1 in _TWO_STEP_FIRST:
    for _n2 in _TWO_STEP_SECOND:
        _key = tuple(sorted((_n1, _n2)))
        if _key in _seen_pair_names:
            continue
        _seen_pair_names.add(_key)
        _b1, _b2 = BLOCK_BY_NAME[_n1], BLOCK_BY_NAME[_n2]
        _TWO_STEP_PAIRS.append((_b1, _b2))
        _dv = vec_add(_b1.delta_vec, _b2.delta_vec)
        _DELTA_TO_PATHS[_dv].append((_b1, _b2))


# ---------------------------------------------------------------------------
# RDKit SMARTS & Chemoselective Site Enumeration / Coupling
# ---------------------------------------------------------------------------

_PATT_ACID = Chem.MolFromSmarts("[CX3](=[OX1])[OX2H1]")
_PATT_AMINE_PRI = Chem.MolFromSmarts("[NX3H2;!$([NX3][CX3]=[OX1,SX1,NX2]);!$([NX3]S=O)]")
_PATT_AMINE_SEC = Chem.MolFromSmarts("[NX3H1;!$([NX3][CX3]=[OX1,SX1,NX2]);!$([NX3]S=O)]")
_PATT_AMIDE_NH = Chem.MolFromSmarts("[NX3H1,NX3H2;$([NX3][CX3]=O)]")
_PATT_PHENOL_OH = Chem.MolFromSmarts("[OX2H1][c]")
_PATT_ALIPH_OH_PRI = Chem.MolFromSmarts("[OX2H1][CH2][#6;!$([#6]=O)]")
_PATT_ALIPH_OH_ANY = Chem.MolFromSmarts("[OX2H1][CX4;!$([CX4]([OX2])[OX2])]")
_PATT_ENOL_OH = Chem.MolFromSmarts("[OX2H1][CX3]=[CX3]")
_PATT_HEMIACETAL = Chem.MolFromSmarts("[CX4]([OX2H1])[OX2][#6]")
_PATT_ACT_AROM_CH = Chem.MolFromSmarts("[cH1;$(c:c[OX2H1,OX2C])]")
_PATT_CHELATED_5OH = Chem.MolFromSmarts("[OX2H1]c:c[CX3]=O")
# Sugar ring OHs (6'-CH2OH and 2'-OH next to anomeric carbon) for disaccharides & acylated glycosides
_PATT_SUGAR_6OH = Chem.MolFromSmarts("[OX2H1][CH2][CX4]1[OX2][CX4]([OX2])[CX4][CX4][CX4]1")
_PATT_SUGAR_2OH = Chem.MolFromSmarts("[OX2H1][CX4]1[CX4]([OX2])[OX2][CX4][CX4][CX4]1")

_BLOCK_MOL_CACHE: dict[str, tuple[Chem.Mol, int]] = {}
_BLOCK_MOL_LOCK = threading.Lock()


def _block_template(block: TailoringBlock) -> tuple[Chem.Mol, int]:
    """Return ``(mol_without_dummy, attach_atom_idx)`` cached per block (thread-safe)."""
    cached = _BLOCK_MOL_CACHE.get(block.name)
    if cached is not None:
        return cached
    with _BLOCK_MOL_LOCK:
        cached = _BLOCK_MOL_CACHE.get(block.name)
        if cached is not None:
            return cached
        mol = Chem.MolFromSmiles(block.attach_smiles)
        assert mol is not None, f"Failed to parse tailoring template {block.name}: {block.attach_smiles}"
        Chem.RemoveStereochemistry(mol)
        dummy_idx = -1
        nbr_idx = -1
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                dummy_idx = atom.GetIdx()
                nbrs = atom.GetNeighbors()
                assert len(nbrs) == 1
                nbr_idx = nbrs[0].GetIdx()
                break
        assert dummy_idx >= 0 and nbr_idx >= 0
        rw = Chem.RWMol(mol)
        rw.RemoveAtom(dummy_idx)
        if nbr_idx > dummy_idx:
            nbr_idx -= 1
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        res = (out, nbr_idx)
        _BLOCK_MOL_CACHE[block.name] = res
        return res


def compute_role_mask(mol: Chem.Mol) -> int:
    """Fast reactive-role bitmask for a molecule."""
    mask = 0
    if mol.HasSubstructMatch(_PATT_ACID):
        mask |= ROLE_ACID
    if mol.HasSubstructMatch(_PATT_AMINE_PRI) or mol.HasSubstructMatch(_PATT_AMINE_SEC):
        mask |= ROLE_AMINE
    if mol.HasSubstructMatch(_PATT_AMIDE_NH):
        mask |= ROLE_AMIDE_NH
    if mol.HasSubstructMatch(_PATT_PHENOL_OH):
        mask |= ROLE_PHENOL | ROLE_OH
    elif mol.HasSubstructMatch(_PATT_ALIPH_OH_ANY) or mol.HasSubstructMatch(_PATT_ENOL_OH):
        mask |= ROLE_OH
    if mol.HasSubstructMatch(_PATT_HEMIACETAL):
        mask |= ROLE_GLYCOSYL
    if mol.HasSubstructMatch(_PATT_ACT_AROM_CH):
        mask |= ROLE_ACT_AROM
    return mask


def _canonical_sym_classes(mol: Chem.Mol) -> list[int]:
    return list(Chem.CanonicalRankAtoms(mol, breakTies=False))


def _ranked_tailoring_sites(
    mol: Chem.Mol,
    block: TailoringBlock,
    *,
    allow_c_glycoside: bool = False,
    prefer_sugar_oh: bool = False,
    max_sites: int = 8,
) -> list[tuple[int, float]]:
    """Return symmetry-deduplicated ``(atom_idx, site_priority)`` sites on ``mol`` for ``block``."""
    sym = _canonical_sym_classes(mol)
    chelated = {m[0] for m in mol.GetSubstructMatches(_PATT_CHELATED_5OH)}
    acid_oh = {m[2] for m in mol.GetSubstructMatches(_PATT_ACID)}
    candidates: list[tuple[int, float]] = []

    def _add(patt: Chem.Mol, pos: int, prio: float, *, skip: set[int] | None = None) -> None:
        for m in mol.GetSubstructMatches(patt):
            idx = m[pos]
            if skip and idx in skip:
                continue
            p = prio - (0.35 if idx in chelated else 0.0)
            candidates.append((idx, p))

    if block.kind == "glycosyl":
        if prefer_sugar_oh:
            # Disaccharide formation: 6'-OH (rutinose/gentiobiose) & 2'-OH (sophorose/neohesperidose)
            _add(_PATT_SUGAR_6OH, 0, 1.15, skip=acid_oh)
            _add(_PATT_SUGAR_2OH, 0, 1.08, skip=acid_oh)
        _add(_PATT_ENOL_OH, 0, 1.05, skip=acid_oh)
        _add(_PATT_PHENOL_OH, 0, 1.00, skip=acid_oh)
        _add(_PATT_ALIPH_OH_PRI, 0, 0.96, skip=acid_oh)
        _add(_PATT_ALIPH_OH_ANY, 0, 0.90, skip=acid_oh)
        _add(_PATT_ACID, 2, 0.72)
        _add(_PATT_AMINE_PRI, 0, 0.55)
        _add(_PATT_AMINE_SEC, 0, 0.50)
        if allow_c_glycoside or not candidates:
            _add(_PATT_ACT_AROM_CH, 0, 0.85 if allow_c_glycoside else 0.45)
    elif block.kind == "acyl":
        if prefer_sugar_oh:
            # 6''-O-acylated glycosides (acetyl/malonyl/coumaroyl/caffeoyl/feruloyl/galloyl)
            _add(_PATT_SUGAR_6OH, 0, 1.15, skip=acid_oh)
            _add(_PATT_SUGAR_2OH, 0, 1.04, skip=acid_oh)
        _add(_PATT_AMINE_PRI, 0, 1.05)
        _add(_PATT_ALIPH_OH_PRI, 0, 1.02, skip=acid_oh)
        _add(_PATT_PHENOL_OH, 0, 0.96, skip=acid_oh)
        _add(_PATT_ALIPH_OH_ANY, 0, 0.92, skip=acid_oh)
        _add(_PATT_AMINE_SEC, 0, 0.88)
        _add(_PATT_ENOL_OH, 0, 0.82, skip=acid_oh)
    elif block.kind == "methyl":
        _add(_PATT_PHENOL_OH, 0, 1.05, skip=acid_oh)
        _add(_PATT_ACID, 2, 0.92)
        _add(_PATT_ALIPH_OH_ANY, 0, 0.85, skip=acid_oh)
        _add(_PATT_ENOL_OH, 0, 0.82, skip=acid_oh)
        _add(_PATT_AMINE_PRI, 0, 0.72)
        _add(_PATT_AMINE_SEC, 0, 0.68)
        _add(_PATT_AMIDE_NH, 0, 0.50)
    elif block.kind == "prenyl":
        _add(_PATT_ACT_AROM_CH, 0, 1.05)
        _add(_PATT_PHENOL_OH, 0, 0.95, skip=acid_oh)
        _add(_PATT_ALIPH_OH_ANY, 0, 0.70, skip=acid_oh)
        _add(_PATT_AMINE_SEC, 0, 0.65)
    else:  # inorganic (sulfate, phosphate)
        _add(_PATT_PHENOL_OH, 0, 1.05, skip=acid_oh)
        _add(_PATT_ALIPH_OH_PRI, 0, 1.00, skip=acid_oh)
        _add(_PATT_ALIPH_OH_ANY, 0, 0.92, skip=acid_oh)
        _add(_PATT_AMINE_PRI, 0, 0.60)

    best_by_sym: dict[int, tuple[int, float]] = {}
    for idx, prio in candidates:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetTotalNumHs() < 1:
            continue
        sc = sym[idx]
        cur = best_by_sym.get(sc)
        if cur is None or prio > cur[1]:
            best_by_sym[sc] = (idx, prio)

    ordered = sorted(best_by_sym.values(), key=lambda x: (-x[1], x[0]))
    return ordered[:max_sites]


def attach_tailoring_block(core_mol: Chem.Mol, site_idx: int, block: TailoringBlock) -> Chem.Mol | None:
    """Attach ``block`` to ``core_mol`` at ``site_idx`` (replacing 1 H on ``site_idx``)."""
    frag_mol, frag_attach_idx = _block_template(block)
    n_core = core_mol.GetNumAtoms()
    combo = Chem.CombineMols(core_mol, frag_mol)
    rw = Chem.RWMol(combo)
    core_atom = rw.GetAtomWithIdx(site_idx)
    if core_atom.GetNumExplicitHs() > 0:
        core_atom.SetNumExplicitHs(core_atom.GetNumExplicitHs() - 1)
    rw.AddBond(site_idx, n_core + frag_attach_idx, Chem.BondType.SINGLE)
    try:
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        Chem.RemoveStereochemistry(out)
        return out
    except Exception:
        return None


def enumerate_tailoring_products(
    core_smiles: str,
    blocks: Sequence[TailoringBlock],
    target_formula: str,
    *,
    allow_c_glycoside: bool = False,
    max_products: int = 8,
    compute_metric_key: bool = True,
) -> list[tuple[str, str, float]]:
    """Enumerate 1-step or 2-step tailored products matching ``target_formula`` exactly.

    Returns list of ``(canonical_smiles, metric_key_str, site_priority)``. When
    ``compute_metric_key=False``, skips RDKit ``TautomerEnumerator`` during inner
    enumeration (deduplicating by canonical SMILES and returning ``""`` for the key so
    callers can resolve exact ``metric_key`` only for the surviving top candidates).
    For 2-step ladders involving a glycosyl block, step 2 prioritizes sugar 6'-OH/2'-OH
    alongside remaining core hydroxyls (unlocking disaccharides & 6''-O-acylated glycosides).
    """
    core_mol = Chem.MolFromSmiles(core_smiles)
    if core_mol is None:
        return []
    Chem.RemoveStereochemistry(core_mol)
    n_steps = len(blocks)
    if n_steps == 0 or n_steps > 2:
        return []

    results: list[tuple[str, str, float]] = []
    seen_key: set[str] = set()

    if n_steps == 1:
        b0 = blocks[0]
        has_sugar = core_mol.HasSubstructMatch(_PATT_SUGAR_6OH)
        sites = _ranked_tailoring_sites(
            core_mol,
            b0,
            allow_c_glycoside=allow_c_glycoside,
            prefer_sugar_oh=has_sugar and b0.kind in ("glycosyl", "acyl"),
            max_sites=max_products + 4,
        )
        for s_idx, prio in sites:
            prod = attach_tailoring_block(core_mol, s_idx, b0)
            if prod is None or CalcMolFormula(prod) != target_formula:
                continue
            smi = Chem.MolToSmiles(prod, isomericSmiles=False, canonical=True)
            if compute_metric_key:
                mk = _cached_metric_key(smi)
                if not mk or mk in seen_key:
                    continue
                seen_key.add(mk)
                results.append((smi, mk, prio))
            else:
                if smi in seen_key:
                    continue
                seen_key.add(smi)
                results.append((smi, "", prio))
            if len(results) >= max_products:
                break
        return results

    # 2-step ladder: attach glycosyl first so step 2 sees BOTH sugar OHs and core OHs
    b0, b1 = blocks[0], blocks[1]
    if b1.kind == "glycosyl" and b0.kind != "glycosyl":
        b0, b1 = b1, b0

    sites0 = _ranked_tailoring_sites(
        core_mol, b0, allow_c_glycoside=allow_c_glycoside, max_sites=4
    )
    for s0, p0 in sites0:
        mid = attach_tailoring_block(core_mol, s0, b0)
        if mid is None:
            continue
        sites1 = _ranked_tailoring_sites(
            mid,
            b1,
            allow_c_glycoside=False,
            prefer_sugar_oh=(b0.kind == "glycosyl" and b1.kind in ("glycosyl", "acyl")),
            max_sites=5,
        )
        for s1, p1 in sites1:
            prod = attach_tailoring_block(mid, s1, b1)
            if prod is None or CalcMolFormula(prod) != target_formula:
                continue
            smi = Chem.MolToSmiles(prod, isomericSmiles=False, canonical=True)
            if compute_metric_key:
                mk = _cached_metric_key(smi)
                if not mk or mk in seen_key:
                    continue
                seen_key.add(mk)
                results.append((smi, mk, 0.5 * (p0 + p1)))
            else:
                if smi in seen_key:
                    continue
                seen_key.add(smi)
                results.append((smi, "", 0.5 * (p0 + p1)))
            if len(results) >= max_products:
                return results
    return results


def _electrophile_sites(mol: Chem.Mol, bond_kind: str, max_sites: int = 3) -> list[tuple[int, int, float]]:
    """Return ``(e_carbon_idx, leaving_oh_idx, prio)`` for amide/ester (carboxylic acid) or acetal (hemiacetal)."""
    sym = _canonical_sym_classes(mol)
    out: dict[int, tuple[int, int, float]] = {}
    if bond_kind in ("amide", "ester"):
        for m in mol.GetSubstructMatches(_PATT_ACID):
            c_idx, oh_idx = m[0], m[2]
            sc = sym[c_idx]
            if sc not in out:
                out[sc] = (c_idx, oh_idx, 1.0)
    elif bond_kind == "acetal":
        for m in mol.GetSubstructMatches(_PATT_HEMIACETAL):
            c_idx, oh_idx = m[0], m[1]
            sc = sym[c_idx]
            if sc not in out:
                out[sc] = (c_idx, oh_idx, 1.0)
    return list(out.values())[:max_sites]


def _nucleophile_sites(mol: Chem.Mol, bond_kind: str, max_sites: int = 5) -> list[tuple[int, float]]:
    """Return ``(n_atom_idx, prio)`` for amide (amine + imide fallback), ester, or acetal."""
    sym = _canonical_sym_classes(mol)
    acid_oh = {m[2] for m in mol.GetSubstructMatches(_PATT_ACID)}
    chelated = {m[0] for m in mol.GetSubstructMatches(_PATT_CHELATED_5OH)}
    raw: list[tuple[int, float]] = []
    if bond_kind == "amide":
        for m in mol.GetSubstructMatches(_PATT_AMINE_PRI):
            raw.append((m[0], 1.05))
        for m in mol.GetSubstructMatches(_PATT_AMINE_SEC):
            raw.append((m[0], 0.90))
        # Fallback for N-acyl imides / di-acylated amines (common in z_np conjugates)
        for m in mol.GetSubstructMatches(_PATT_AMIDE_NH):
            raw.append((m[0], 0.55))
    else:  # ester or acetal
        if bond_kind == "acetal":
            for m in mol.GetSubstructMatches(_PATT_SUGAR_6OH):
                if m[0] not in acid_oh:
                    raw.append((m[0], 1.12))
            for m in mol.GetSubstructMatches(_PATT_SUGAR_2OH):
                if m[0] not in acid_oh:
                    raw.append((m[0], 1.05))
        for m in mol.GetSubstructMatches(_PATT_ALIPH_OH_PRI):
            if m[0] not in acid_oh:
                raw.append((m[0], 1.02))
        for m in mol.GetSubstructMatches(_PATT_PHENOL_OH):
            if m[0] not in acid_oh:
                raw.append((m[0], 0.96 - (0.30 if m[0] in chelated else 0.0)))
        for m in mol.GetSubstructMatches(_PATT_ALIPH_OH_ANY):
            if m[0] not in acid_oh:
                raw.append((m[0], 0.90))
        for m in mol.GetSubstructMatches(_PATT_ENOL_OH):
            if m[0] not in acid_oh:
                raw.append((m[0], 0.82))

    best: dict[int, tuple[int, float]] = {}
    for idx, prio in raw:
        if mol.GetAtomWithIdx(idx).GetTotalNumHs() < 1:
            continue
        sc = sym[idx]
        if sc not in best or prio > best[sc][1]:
            best[sc] = (idx, prio)
    return sorted(best.values(), key=lambda x: (-x[1], x[0]))[:max_sites]


def couple_donors(
    e_smiles: str,
    n_smiles: str,
    bond_kind: str,
    target_formula: str,
    *,
    e_site_hint: int | None = None,
    n_site_hint: int | None = None,
    max_products: int = 4,
    compute_metric_key: bool = True,
) -> list[tuple[str, str, float]]:
    """Condense electrophile donor ``e_smiles`` (losing ``-OH``) with nucleophile ``n_smiles``
    (losing ``-H``) via ``amide``, ``ester``, or ``acetal`` bond to match ``target_formula``."""
    e_mol = Chem.MolFromSmiles(e_smiles)
    n_mol = Chem.MolFromSmiles(n_smiles)
    if e_mol is None or n_mol is None:
        return []
    Chem.RemoveStereochemistry(e_mol)
    Chem.RemoveStereochemistry(n_mol)

    e_sites = _electrophile_sites(e_mol, bond_kind, max_sites=3)
    if e_site_hint is not None and 0 <= e_site_hint < e_mol.GetNumAtoms():
        e_sites = sorted(e_sites, key=lambda x: (0 if x[0] == e_site_hint else 1, -x[2]))
    n_sites = _nucleophile_sites(n_mol, bond_kind, max_sites=5)
    if n_site_hint is not None and 0 <= n_site_hint < n_mol.GetNumAtoms():
        n_sites = sorted(n_sites, key=lambda x: (0 if x[0] == n_site_hint else 1, -x[1]))

    if not e_sites or not n_sites:
        return []

    n_e = e_mol.GetNumAtoms()
    results: list[tuple[str, str, float]] = []
    seen_key: set[str] = set()
    for c_idx, oh_idx, ep in e_sites:
        for nu_idx, np_prio in n_sites:
            combo = Chem.CombineMols(e_mol, n_mol)
            rw = Chem.RWMol(combo)
            nu_shifted = n_e + nu_idx
            nu_atom = rw.GetAtomWithIdx(nu_shifted)
            if nu_atom.GetNumExplicitHs() > 0:
                nu_atom.SetNumExplicitHs(nu_atom.GetNumExplicitHs() - 1)
            rw.AddBond(c_idx, nu_shifted, Chem.BondType.SINGLE)
            rw.RemoveAtom(oh_idx)
            try:
                out = rw.GetMol()
                Chem.SanitizeMol(out)
                Chem.RemoveStereochemistry(out)
            except Exception:
                continue
            if CalcMolFormula(out) != target_formula:
                continue
            smi = Chem.MolToSmiles(out, isomericSmiles=False, canonical=True)
            if compute_metric_key:
                mk = _cached_metric_key(smi)
                if not mk or mk in seen_key:
                    continue
                seen_key.add(mk)
                results.append((smi, mk, 0.5 * (ep + np_prio)))
            else:
                if smi in seen_key:
                    continue
                seen_key.add(smi)
                results.append((smi, "", 0.5 * (ep + np_prio)))
            if len(results) >= max_products:
                return results
    return results


# ---------------------------------------------------------------------------
# Fast Vectorized CPU Sub-Spectrum & Modified-Cosine Inverted Peak Index
# ---------------------------------------------------------------------------

_PEAK_BIN_DA = 0.01
_MAX_BIN = 160000  # 1600.00 Da


class SpectralDonorIndex:
    """Compact CSR inverted peak index over strictly V4-clean ``library_open_v2`` donors.

    Uses vectorized numpy accumulation (``np.add.at``) with thread-local score buffers
    for thread-safe ``< 3 ms / query`` CPU sub-spectrum retrieval across 380k donors,
    plus vectorized exact direct & shifted (modified) cosine scoring.
    """

    def __init__(
        self,
        donor_ik14: list[str],
        donor_mass: np.ndarray,
        cc_off: np.ndarray,
        cc_mz: np.ndarray,
        cc_w: np.ndarray,
        *,
        donor_metric_key: Sequence[str] | None = None,
        top_k_index: int = 16,
    ) -> None:
        self.donor_ik14 = list(donor_ik14)
        self.donor_metric_key = (
            list(donor_metric_key) if donor_metric_key is not None else list(donor_ik14)
        )
        if len(self.donor_metric_key) != len(self.donor_ik14):
            raise ValueError("donor_metric_key length must match donor_ik14 length")
        self.donor_mass = np.asarray(donor_mass, dtype=np.float64)
        self.cc_off = np.asarray(cc_off, dtype=np.int64)
        self.cc_mz = np.asarray(cc_mz, dtype=np.float32)
        self.cc_w = np.asarray(cc_w, dtype=np.float32)
        self.ik14_to_didx: dict[str, int] = {}
        for i, (ik, mk) in enumerate(zip(self.donor_ik14, self.donor_metric_key, strict=True)):
            if mk and mk not in self.ik14_to_didx:
                self.ik14_to_didx[mk] = i
            if ik and ik not in self.ik14_to_didx:
                self.ik14_to_didx[ik] = i

        self._inv: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._tls = threading.local()
        self._build_inverted(top_k_index=top_k_index)

    def _get_thread_score_buf(self) -> np.ndarray:
        n_donors = len(self.donor_ik14)
        buf = getattr(self._tls, "score_buf", None)
        if buf is None or len(buf) != n_donors:
            buf = np.zeros(n_donors, dtype=np.float32)
            self._tls.score_buf = buf
        return buf

    def _merged_donor_peaks(self, didx: int, polarity: int) -> tuple[np.ndarray, np.ndarray]:
        """Return merged (mz, l2_norm_sqrt_w) for donor ``didx`` in ``polarity`` (+1 or -1).

        Uses the shared ``casmi.aligned.analog_store`` carrier mapping so ``pos_H/Na/K``
        (slots 0, 1, 2) stay positive and only ``neg_H`` (slot 3) is negative.
        """
        mzs = []
        ws = []
        for c in _carrier_slots_for_polarity(polarity):
            slot = didx * N_CARRIERS + c
            if slot + 1 < len(self.cc_off):
                a = int(self.cc_off[slot])
                b = int(self.cc_off[slot + 1])
                if b > a:
                    mzs.append(self.cc_mz[a:b])
                    ws.append(self.cc_w[a:b])
        if not mzs:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
        mz = mzs[0] if len(mzs) == 1 else np.concatenate(mzs)
        w = ws[0] if len(ws) == 1 else np.concatenate(ws)
        sw = np.sqrt(np.maximum(w, 0.0))
        norm = float(np.linalg.norm(sw))
        if norm > 0.0:
            sw = (sw / norm).astype(np.float32)
        return mz, sw

    def _build_inverted(self, *, top_k_index: int = 16) -> None:
        n_donors = len(self.donor_ik14)
        if n_donors == 0 or len(self.cc_mz) == 0:
            empty_off = np.zeros(_MAX_BIN + 1, dtype=np.int64)
            empty_i = np.empty(0, dtype=np.int32)
            empty_w = np.empty(0, dtype=np.float32)
            self._inv[1] = (empty_off, empty_i, empty_w)
            self._inv[-1] = (empty_off, empty_i, empty_w)
            return

        for pol in (1, -1):
            slots_c = _carrier_slots_for_polarity(pol)
            d_ids_parts: list[np.ndarray] = []
            bins_parts: list[np.ndarray] = []
            ws_parts: list[np.ndarray] = []
            for c in slots_c:
                s_idx = np.arange(n_donors, dtype=np.int64) * N_CARRIERS + c
                starts = self.cc_off[s_idx]
                ends = self.cc_off[s_idx + 1]
                lens = ends - starts
                nz = np.flatnonzero(lens > 0)
                if len(nz) == 0:
                    continue
                total_take = int(np.minimum(lens[nz], top_k_index).sum())
                d_arr = np.empty(total_take, dtype=np.int32)
                b_arr = np.empty(total_take, dtype=np.int32)
                w_arr = np.empty(total_take, dtype=np.float32)
                pos = 0
                for di in nz:
                    a = int(starts[di])
                    b = int(ends[di])
                    pmz = self.cc_mz[a:b]
                    pw = self.cc_w[a:b]
                    if b - a > top_k_index:
                        top = np.argpartition(pw, -top_k_index)[-top_k_index:]
                        pmz = pmz[top]
                        pw = pw[top]
                    sw = np.sqrt(np.maximum(pw, 0.0))
                    nrm = float(np.linalg.norm(sw))
                    if nrm <= 0.0:
                        continue
                    sw = (sw / nrm).astype(np.float32)
                    pb = np.clip(np.rint(pmz / _PEAK_BIN_DA).astype(np.int32), 0, _MAX_BIN - 1)
                    k = len(pb)
                    d_arr[pos : pos + k] = int(di)
                    b_arr[pos : pos + k] = pb
                    w_arr[pos : pos + k] = sw
                    pos += k
                d_ids_parts.append(d_arr[:pos])
                bins_parts.append(b_arr[:pos])
                ws_parts.append(w_arr[:pos])

            if not d_ids_parts:
                empty_off = np.zeros(_MAX_BIN + 1, dtype=np.int64)
                self._inv[pol] = (empty_off, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))
                continue

            all_d = np.concatenate(d_ids_parts)
            all_b = np.concatenate(bins_parts)
            all_w = np.concatenate(ws_parts)
            order = np.argsort(all_b, kind="mergesort")
            all_b = all_b[order]
            all_d = all_d[order]
            all_w = all_w[order]
            counts = np.bincount(all_b, minlength=_MAX_BIN)
            off = np.zeros(_MAX_BIN + 1, dtype=np.int64)
            np.cumsum(counts, out=off[1:])
            self._inv[pol] = (off, all_d, all_w)

    def retrieve_subspectrum_donors(
        self,
        q_mz: np.ndarray,
        q_w: np.ndarray,
        polarity: int,
        *,
        max_donor_mass: float,
        exclude_ik14s: set[str] | frozenset[str],
        global_exclude_keys: frozenset[str] = frozenset(),
        top_k: int = 64,
        max_peaks_q: int = 36,
    ) -> list[tuple[int, float]]:
        """Thread-safe vectorized sparse inverted-index retrieval (< 3 ms / query on CPU)."""
        if len(q_mz) == 0 or len(self.donor_ik14) == 0:
            return []
        pol = 1 if polarity >= 0 else -1
        off, inv_d, inv_w = self._inv[pol]
        if len(inv_d) == 0:
            return []

        if len(q_mz) > max_peaks_q:
            sel = np.argpartition(q_w, -max_peaks_q)[-max_peaks_q:]
            q_mz = q_mz[sel]
            q_w = q_w[sel]
        sw = np.sqrt(np.maximum(q_w, 0.0))
        nrm = float(np.linalg.norm(sw))
        if nrm <= 0.0:
            return []
        sw = (sw / nrm).astype(np.float32)

        buf = self._get_thread_score_buf()
        touched_slices: list[np.ndarray] = []
        try:
            for mz_val, w_val in zip(q_mz.tolist(), sw.tolist(), strict=True):
                if mz_val < 40.0 or mz_val > max_donor_mass + 25.0:
                    continue
                b0 = int(round(mz_val / _PEAK_BIN_DA))
                for db, decay in ((0, 1.0), (-1, 0.85), (1, 0.85)):
                    b = b0 + db
                    if b < 0 or b >= _MAX_BIN:
                        continue
                    s0 = int(off[b])
                    s1 = int(off[b + 1])
                    n_post = s1 - s0
                    if n_post <= 0 or n_post > 25000:
                        continue
                    ds = inv_d[s0:s1]
                    np.add.at(buf, ds, inv_w[s0:s1] * np.float32(w_val * decay))
                    touched_slices.append(ds)

            if not touched_slices:
                return []

            cand_d = np.unique(np.concatenate(touched_slices))
            cand_sc = buf[cand_d].copy()
        finally:
            if touched_slices:
                for ds in touched_slices:
                    buf[ds] = 0.0

        # Vectorized mass & score threshold filter
        keep = (cand_sc >= 0.03) & (self.donor_mass[cand_d] <= max_donor_mass)
        cand_d = cand_d[keep]
        cand_sc = cand_sc[keep]
        if len(cand_d) == 0:
            return []

        def _is_donor_excluded(di: int) -> bool:
            ik = self.donor_ik14[di]
            mk = self.donor_metric_key[di]
            if exclude_ik14s and (ik in exclude_ik14s or mk in exclude_ik14s):
                return True
            return bool(global_exclude_keys and (ik in global_exclude_keys or mk in global_exclude_keys))

        # Partial top-K selection before Python exclude filter; fall back to full sort if needed
        k_pre = min(len(cand_d), top_k + len(exclude_ik14s) + 16)
        if len(cand_d) > k_pre:
            top_idx = np.argpartition(cand_sc, -k_pre)[-k_pre:]
            sub_d = cand_d[top_idx]
            sub_sc = cand_sc[top_idx]
        else:
            sub_d = cand_d
            sub_sc = cand_sc
        ord_idx = np.argsort(-sub_sc, kind="mergesort")
        out: list[tuple[int, float]] = []
        for i in ord_idx.tolist():
            di = int(sub_d[i])
            if _is_donor_excluded(di):
                continue
            out.append((di, float(sub_sc[i])))
            if len(out) >= top_k:
                break
        if len(out) < top_k and len(cand_d) > k_pre:
            ord_all = np.argsort(-cand_sc, kind="mergesort")
            out = []
            for i in ord_all.tolist():
                di = int(cand_d[i])
                if _is_donor_excluded(di):
                    continue
                out.append((di, float(cand_sc[i])))
                if len(out) >= top_k:
                    break
        return out

    def score_donor_cosine(
        self,
        ik14: str,
        q_mz_sorted: np.ndarray,
        q_sw_sorted: np.ndarray,
        polarity: int,
        *,
        mass_shift: float = 0.0,
        tol_da: float = 0.015,
    ) -> tuple[float, float]:
        """Vectorized ``(direct_cosine, shifted_cosine)`` between sorted query and donor ``ik14``."""
        didx = self.ik14_to_didx.get(ik14)
        if didx is None or len(q_mz_sorted) == 0:
            return 0.0, 0.0
        d_mz, d_sw = self._merged_donor_peaks(didx, polarity)
        if len(d_mz) == 0:
            return 0.0, 0.0

        nq = len(q_mz_sorted)

        def _dot_at_shift(shift: float) -> float:
            tm = d_mz.astype(np.float64) + shift
            idx = np.searchsorted(q_mz_sorted, tm)
            idx_r = np.minimum(idx, nq - 1)
            idx_l = np.maximum(idx - 1, 0)
            diff_r = np.abs(q_mz_sorted[idx_r] - tm)
            diff_l = np.abs(q_mz_sorted[idx_l] - tm)
            wr = np.where(diff_r <= tol_da, q_sw_sorted[idx_r], 0.0)
            wl = np.where(diff_l <= tol_da, q_sw_sorted[idx_l], 0.0)
            best = np.maximum(wr, wl)
            return min(1.0, float(np.dot(best, d_sw)))

        cos_dir = _dot_at_shift(0.0)
        cos_shift = _dot_at_shift(mass_shift) if abs(mass_shift) > 1.0 else 0.0
        return cos_dir, cos_shift


# ---------------------------------------------------------------------------
# ModularNPIndex: Unified Formula, Mass, Role, Hydrolyzed-Part, & Spectral Index
# ---------------------------------------------------------------------------


def load_v4_embargo_keys(data_dir: Path | str = Path("data")) -> set[str]:
    """Load the verified V4 embargo canonical ``metric_key`` set (NEVER touches sealed H2).

    Raises ``FileNotFoundError`` if any required V4 embargo artifact is missing.
    """
    data_path = Path(data_dir)
    data_root = data_path.parent if data_path.name == "data" else data_path

    req_files = {
        "analog_store_forbidden": data_path / "tmp/writer_analog_20261124/analog_store_v4_clean/forbidden_keys.npy",
        "wpack_molecules": data_path / "tmp/writer_analog_20261124/wpack2_p128_guarded/molecules.parquet",
        "omni_v4_blocked": data_path / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet",
        "splits_queries": data_path / "splits/queries.parquet",
        "z_np_meta": data_path / "tmp/c3_writer_next_20261129/phase1_v2/z_np_meta.parquet",
    }
    missing = [f"{name}: {p}" for name, p in req_files.items() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required V4 embargo asset(s) for V4-clean ModularNPIndex load: "
            + "; ".join(missing)
        )

    embargo: set[str] = set()
    embargo.update(
        str(k)[:14]
        for k in np.load(req_files["analog_store_forbidden"], allow_pickle=True).astype(str).tolist()
        if k
    )
    mols = pl.read_parquet(req_files["wpack_molecules"], columns=["key", "train"])
    embargo.update(str(k)[:14] for k in mols.filter(~pl.col("train"))["key"].drop_nulls().to_list() if k)
    embargo.update(
        str(k)[:14]
        for k in pl.read_parquet(req_files["omni_v4_blocked"], columns=["metric_key"])["metric_key"]
        .drop_nulls()
        .to_list()
        if k
    )
    embargo.update(
        str(k)[:14]
        for k in pl.read_parquet(req_files["splits_queries"], columns=["key"])["key"].drop_nulls().to_list()
        if k
    )
    embargo.update(
        str(k)[:14]
        for k in pl.read_parquet(req_files["z_np_meta"], columns=["key"])["key"].drop_nulls().to_list()
        if k
    )

    h1_path = data_path / "splits/panel_policy_fresh.parquet"
    if h1_path.is_file():
        h1 = pl.read_parquet(h1_path, columns=["key", "strict_family"])
        embargo.update(str(k)[:14] for k in h1["key"].drop_nulls().to_list() if k)
        embargo.update(str(k)[:14] for k in h1["strict_family"].drop_nulls().to_list() if k)

    wfsr_path = data_path / "bench/series-guard/wfsr-tuebingen-v2/held-keys.parquet"
    if wfsr_path.is_file():
        embargo.update(
            str(k)[:14]
            for k in pl.read_parquet(wfsr_path, columns=["key"])["key"].drop_nulls().to_list()
            if k
        )

    np500_meta = data_path / "tmp/c3_writer_next_20261129/phase1_v2/np500_meta.parquet"
    if np500_meta.is_file():
        embargo.update(
            str(k)[:14]
            for k in pl.read_parquet(np500_meta, columns=["key"])["key"].drop_nulls().to_list()
            if k
        )

    np500_q = data_path / "tmp/verifier_20261122/np500/queries.parquet"
    if np500_q.is_file():
        cols = pl.scan_parquet(np500_q).collect_schema().names()
        kcol = "key" if "key" in cols else ("ik14" if "ik14" in cols else None)
        if kcol is not None:
            embargo.update(
                str(k)[:14]
                for k in pl.read_parquet(np500_q, columns=[kcol])[kcol].drop_nulls().to_list()
                if k
            )

    if (data_root / "data/corpus").is_dir():
        try:
            from casmi.treecross.bienc import _build_strict_v4_blocked

            strict_bk, _, _, _, _ = _build_strict_v4_blocked(data_root)
            embargo.update(str(k)[:14] for k in strict_bk if k)
        except Exception:
            pass

    try:
        import casmi.holdout

        ho = casmi.holdout.held_out_keys()
        if ho:
            embargo.update(str(k)[:14] for k in ho if k)
    except Exception:
        pass

    embargo.discard("")
    if not embargo:
        raise ValueError(f"Loaded empty V4 embargo set from {data_path}")
    return embargo


def _lookup_held_metric_keys(smiles_series: pl.Series) -> dict[str, str]:
    """Read cached canonical ``metric_key`` values from the shared ``MetricKeys`` store."""
    uniq = smiles_series.drop_nulls().unique()
    if uniq.len() == 0:
        return {}
    held = MetricKeys().held(uniq)
    if held.height == 0:
        return {}
    out: dict[str, str] = {}
    for smi, key_bytes in held.iter_rows():
        if key_bytes:
            out[smi] = key_bytes.decode("ascii") if isinstance(key_bytes, bytes) else str(key_bytes)
    return out


@dataclass(frozen=True)
class DonorRecord:
    """One candidate core or building-block donor (strictly zero ``pc_sids``)."""

    ik14: str
    smiles: str
    formula: str
    formula_vec: tuple[int, ...]
    mass: float
    prior: float
    in_lib: bool
    is_np: bool
    metric_key: str = ""
    role_mask: int = -1
    e_site_hint: int | None = None
    n_site_hint: int | None = None
    is_hydro_part: bool = False
    only_parent_ik14: str | None = None
    parent_mkeys: frozenset[str] = frozenset()
    hydro_min_parents: int = 1


class ModularNPIndex:
    """Indexed open core & building-block store for Lane 1 and Lane 2 assembly."""

    def __init__(
        self,
        records: Sequence[DonorRecord],
        spectral_index: SpectralDonorIndex | None = None,
        *,
        donor_bank: DonorEmbeddingBank | None = None,
        max_per_formula: int = 96,
        global_exclude_keys: set[str] | frozenset[str] | None = None,
        global_exclude_formulas: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.spectral_index = spectral_index
        self.donor_bank = donor_bank
        self.by_formula: dict[str, list[DonorRecord]] = defaultdict(list)
        self.by_ik14: dict[str, DonorRecord] = {}
        self._role_cache: dict[str, int] = {}
        self._mk_cache: dict[str, str] = {}
        self._cache_lock = threading.Lock()
        self._global_exclude_keys: frozenset[str] = frozenset(
            str(k)[:14] for k in (global_exclude_keys or ()) if k
        )
        self._global_exclude_formulas: frozenset[str] | None = (
            frozenset(global_exclude_formulas) if global_exclude_formulas is not None else None
        )

        dedup: dict[str, DonorRecord] = {}
        for r in records:
            dkey = r.metric_key or r.ik14
            cur = dedup.get(dkey)
            if (
                cur is None
                or (cur.is_hydro_part and not r.is_hydro_part)
                or (
                    cur.is_hydro_part == r.is_hydro_part
                    and (r.prior > cur.prior or (r.prior == cur.prior and r.smiles < cur.smiles))
                )
            ):
                dedup[dkey] = r

        for r in dedup.values():
            if r.metric_key:
                self.by_ik14[r.metric_key] = r
            self.by_ik14[r.ik14] = r
            self.by_formula[r.formula].append(r)

        all_kept: list[DonorRecord] = []
        for fm, lst in list(self.by_formula.items()):
            lst.sort(key=lambda x: (-x.prior, x.metric_key or x.ik14, x.smiles))
            kept = lst[:max_per_formula]
            self.by_formula[fm] = kept
            all_kept.extend(kept)

        all_kept.sort(key=lambda x: (x.mass, -x.prior, x.metric_key or x.ik14, x.smiles))
        self.mass_sorted_records: list[DonorRecord] = all_kept
        self.mass_sorted_vals: np.ndarray = np.asarray([r.mass for r in all_kept], dtype=np.float64)

        # Pre-strip global embargo keys from hydrolysis parents once at init so per-query
        # `_hydro_parent_counts` is O(len(exclude_keys)) instead of scanning 95k global keys.
        self._hydro_surviving: dict[int, tuple[int, frozenset[str]]] = {}
        g_excl = self._global_exclude_keys
        for r in all_kept:
            if r.is_hydro_part and (r.parent_mkeys or r.only_parent_ik14 is not None):
                pks = r.parent_mkeys
                if r.only_parent_ik14 is not None:
                    pks = pks | {r.only_parent_ik14} if pks else frozenset((r.only_parent_ik14,))
                n_orig = len(pks)
                surv = frozenset(k for k in pks if k not in g_excl) if g_excl else pks
                self._hydro_surviving[id(r)] = (n_orig, surv)

    def get_metric_key(self, rec: DonorRecord) -> str:
        """Return canonical tautomer ``metric_key`` for ``rec`` (cached / lazy RDKit)."""
        if rec.metric_key:
            return rec.metric_key
        cached = self._mk_cache.get(rec.smiles)
        if cached is not None:
            return cached
        mk = _cached_metric_key(rec.smiles) or rec.ik14
        with self._cache_lock:
            self._mk_cache[rec.smiles] = mk
        return mk

    def bank_key(self, rec: DonorRecord) -> str:
        """Key used to address ``rec`` in ``DonorEmbeddingBank`` without lazy RDKit calls."""
        return rec.metric_key or rec.ik14

    def _hydro_parent_counts(
        self,
        rec: DonorRecord,
        exclude_keys: set[str] | frozenset[str],
    ) -> tuple[int, int]:
        """Return ``(original_parent_count, remaining_non_excluded_parent_count)`` for a hydrolysis part."""
        pre = self._hydro_surviving.get(id(rec))
        if pre is not None:
            n_orig, surv = pre
            if not surv or not exclude_keys:
                return n_orig, len(surv)
            if len(exclude_keys) <= len(surv):
                n_hit = sum(1 for k in exclude_keys if k in surv)
            else:
                n_hit = sum(1 for k in surv if k in exclude_keys)
            return n_orig, max(0, len(surv) - n_hit)
        pks = rec.parent_mkeys
        if rec.only_parent_ik14 is not None:
            pks = pks | {rec.only_parent_ik14} if pks else frozenset((rec.only_parent_ik14,))
        n_orig = len(pks)
        if n_orig == 0:
            return 0, 0
        n_hit = 0
        if exclude_keys:
            if len(exclude_keys) <= n_orig:
                n_hit += sum(1 for k in exclude_keys if k in pks)
            else:
                n_hit += sum(1 for k in pks if k in exclude_keys)
        if self._global_exclude_keys:
            if len(self._global_exclude_keys) <= n_orig:
                n_hit += sum(
                    1 for k in self._global_exclude_keys if k in pks and k not in exclude_keys
                )
            else:
                n_hit += sum(
                    1 for k in pks if k in self._global_exclude_keys and k not in exclude_keys
                )
        return n_orig, max(0, n_orig - n_hit)

    def is_excluded(
        self,
        rec: DonorRecord,
        exclude_keys: set[str] | frozenset[str],
        *,
        exclude_formulas: frozenset[str] | None = None,
    ) -> bool:
        """Check whether ``rec`` is excluded by canonical ``metric_key``, raw ``ik14``, or
        exhausted/ineligible hydrolysis parents.

        Uses exact formula conservation under tautomerization so uncached records whose
        formula cannot match any excluded molecule avoid redundant RDKit tautomerization.
        """
        g_excl = self._global_exclude_keys
        if exclude_keys and rec.ik14 in exclude_keys:
            return True
        if g_excl and rec.ik14 in g_excl:
            return True
        if exclude_keys or g_excl:
            if rec.metric_key:
                mk = rec.metric_key
                if (exclude_keys and mk in exclude_keys) or (g_excl and mk in g_excl):
                    return True
            else:
                need_excl = bool(exclude_keys) and (
                    exclude_formulas is None or rec.formula in exclude_formulas
                )
                need_g = bool(g_excl) and (
                    self._global_exclude_formulas is None
                    or rec.formula in self._global_exclude_formulas
                )
                if need_excl or need_g:
                    mk = self.get_metric_key(rec)
                    if (exclude_keys and mk in exclude_keys) or (g_excl and mk in g_excl):
                        return True
        if rec.is_hydro_part and (rec.parent_mkeys or rec.only_parent_ik14 is not None):
            _, n_rem = self._hydro_parent_counts(rec, exclude_keys)
            if n_rem == 0 or n_rem < max(1, rec.hydro_min_parents):
                return True
        return False

    def effective_prior(
        self,
        rec: DonorRecord,
        exclude_keys: set[str] | frozenset[str],
    ) -> float:
        """Prior of ``rec`` after removing excluded parents from hydrolysis parts."""
        if rec.is_hydro_part and (rec.parent_mkeys or rec.only_parent_ik14 is not None):
            n_orig, n_rem = self._hydro_parent_counts(rec, exclude_keys)
            if n_rem < n_orig:
                return 0.65 + 0.22 * math.log1p(float(max(n_rem, 0)))
        return rec.prior

    def get_role_mask(self, rec: DonorRecord) -> int:
        if rec.role_mask >= 0:
            return rec.role_mask
        ckey = rec.metric_key or rec.ik14
        cached = self._role_cache.get(ckey)
        if cached is not None:
            return cached
        mol = Chem.MolFromSmiles(rec.smiles)
        mask = compute_role_mask(mol) if mol is not None else 0
        with self._cache_lock:
            self._role_cache[ckey] = mask
        return mask

    def lookup_formula(
        self,
        formula: str,
        *,
        exclude_ik14s: set[str] | frozenset[str],
        exclude_formulas: frozenset[str] | None = None,
        limit: int = 24,
    ) -> list[DonorRecord]:
        lst = self.by_formula.get(formula, ())
        if not lst or limit <= 0:
            return []
        # Exact branch-and-bound: `lst` is sorted by `-r.prior` and `effective_prior <= r.prior`.
        survivors: list[tuple[float, DonorRecord]] = []
        min_kept_prior = -math.inf
        any_reweighted = False
        for r in lst:
            if len(survivors) >= limit and r.prior < min_kept_prior:
                break
            if self.is_excluded(r, exclude_ik14s, exclude_formulas=exclude_formulas):
                continue
            ep = self.effective_prior(r, exclude_ik14s)
            if ep < r.prior:
                any_reweighted = True
            survivors.append((ep, r))
            if len(survivors) == limit:
                if any_reweighted:
                    survivors.sort(
                        key=lambda item: (-item[0], item[1].metric_key or item[1].ik14, item[1].smiles)
                    )
                min_kept_prior = survivors[-1][0]
            elif len(survivors) > limit:
                survivors.sort(
                    key=lambda item: (-item[0], item[1].metric_key or item[1].ik14, item[1].smiles)
                )
                del survivors[limit:]
                min_kept_prior = survivors[-1][0]
        if not survivors:
            return []
        if any_reweighted:
            survivors.sort(key=lambda item: (-item[0], item[1].metric_key or item[1].ik14, item[1].smiles))
        return [r for _, r in survivors[:limit]]

    def lookup_mass_window(
        self,
        target_mass: float,
        *,
        ppm: float = 15.0,
        min_da: float = 0.008,
        exclude_ik14s: set[str] | frozenset[str],
        exclude_formulas: frozenset[str] | None = None,
        complement_target_vec: tuple[int, ...] | None = None,
        limit: int = 24,
    ) -> list[DonorRecord]:
        if len(self.mass_sorted_vals) == 0 or target_mass < 30.0 or limit <= 0:
            return []
        tol = max(min_da, target_mass * ppm * 1e-6)
        lo = int(np.searchsorted(self.mass_sorted_vals, target_mass - tol, side="left"))
        hi = int(np.searchsorted(self.mass_sorted_vals, target_mass + tol, side="right"))
        if hi <= lo:
            return []
        # Pre-filter by exact O(1) complementary-formula availability BEFORE sorting or
        # calling `is_excluded` (eliminates ~98.5% of dead-end PubChem rows & RDKit work!).
        raw_slice = self.mass_sorted_records[lo:hi]
        if complement_target_vec is not None:
            valid_fms: dict[str, bool] = {}
            by_fm = self.by_formula
            filtered: list[DonorRecord] = []
            for r in raw_slice:
                ok = valid_fms.get(r.formula)
                if ok is None:
                    bv = vec_sub(complement_target_vec, r.formula_vec)
                    bfm = vec_to_hill(bv) if bv is not None else None
                    ok = bfm is not None and bfm in by_fm
                    valid_fms[r.formula] = ok
                if ok:
                    filtered.append(r)
            if not filtered:
                return []
            raw_slice = filtered
        # Sort window by upper-bound prior FIRST so branch-and-bound inspects only top candidates
        window = sorted(
            raw_slice,
            key=lambda r: (-r.prior, r.metric_key or r.ik14, r.smiles),
        )
        survivors: list[tuple[float, DonorRecord]] = []
        min_kept_prior = -math.inf
        any_reweighted = False
        for r in window:
            if len(survivors) >= limit and r.prior < min_kept_prior:
                break
            if self.is_excluded(r, exclude_ik14s, exclude_formulas=exclude_formulas):
                continue
            ep = self.effective_prior(r, exclude_ik14s)
            if ep < r.prior:
                any_reweighted = True
            survivors.append((ep, r))
            if len(survivors) == limit:
                if any_reweighted:
                    survivors.sort(
                        key=lambda item: (-item[0], item[1].metric_key or item[1].ik14, item[1].smiles)
                    )
                min_kept_prior = survivors[-1][0]
            elif len(survivors) > limit:
                survivors.sort(
                    key=lambda item: (-item[0], item[1].metric_key or item[1].ik14, item[1].smiles)
                )
                del survivors[limit:]
                min_kept_prior = survivors[-1][0]
        if not survivors:
            return []
        if any_reweighted:
            survivors.sort(key=lambda item: (-item[0], item[1].metric_key or item[1].ik14, item[1].smiles))
        return [r for _, r in survivors[:limit]]

    @classmethod
    def load_default(
        cls,
        data_dir: Path | str = Path("data"),
        *,
        min_pc_lit: int = 2,
        include_hydro_parts: bool = True,
        max_per_formula: int = 96,
        v4_clean: bool = True,
        v4_embargo_keys: set[str] | frozenset[str] | None = None,
        global_exclude_keys: set[str] | frozenset[str] | None = None,
        global_exclude_ik14s: set[str] | frozenset[str] | None = None,
        allow_degraded: bool = False,
        donor_store_dir: Path | str | None = None,
        library_structures_path: Path | str | None = None,
        db_structures_path: Path | str | None = None,
        hydrolysis_dir: Path | str | None = None,
        donor_bank_dir: Path | str | None = None,
    ) -> ModularNPIndex:
        """Load open curated DB (COCONUT|LOTUS|pc_literature>=min_pc_lit, ZERO pc_sids)
        + strictly V4-clean ``library_open_v2`` donor store (379,638 keys + peak CSR)
        + optional V4-clean hydrolyzed building-block parts.

        By default (``v4_clean=True``), loads and verifies the full V4 embargo set BEFORE
        indexing any library/DB structures or deriving hydrolysis parts, and raises
        ``FileNotFoundError`` on missing required assets unless ``allow_degraded=True``.
        Optional explicit path overrides (`donor_store_dir`, `library_structures_path`,
        `db_structures_path`, `hydrolysis_dir`, `donor_bank_dir`) support localized Kaggle
        live serving without hardcoded repository paths.
        """
        data_path = Path(data_dir)
        excl: set[str] = set()
        if v4_clean:
            if v4_embargo_keys is None:
                embargo = load_v4_embargo_keys(data_path)
            else:
                embargo = {str(k)[:14] for k in v4_embargo_keys if k}
                if not embargo:
                    raise ValueError("v4_clean=True requires a non-empty verified V4 embargo set")
            excl.update(embargo)
        if global_exclude_keys:
            excl.update(str(k)[:14] for k in global_exclude_keys if k)
        if global_exclude_ik14s:
            excl.update(str(k)[:14] for k in global_exclude_ik14s if k)

        dstore = Path(donor_store_dir) if donor_store_dir is not None else (data_path / "cache/specgen_v4_donor_store_v4clean")
        dstore_req = (
            dstore / "donor_keys.parquet",
            dstore / "donor_cc_off.npy",
            dstore / "donor_cc_mz.npy",
            dstore / "donor_cc_w.npy",
            dstore / "donor_mass.npy",
        )
        lib_st_path = (
            Path(library_structures_path)
            if library_structures_path is not None
            else (data_path / "library_open_v2/structures.parquet")
        )
        db_path = (
            Path(db_structures_path)
            if db_structures_path is not None
            else (data_path / "db/structures.parquet")
        )
        hyd_dir = (
            Path(hydrolysis_dir)
            if hydrolysis_dir is not None
            else (data_path / "cache/rdkit-2026.03.3/hydrolysis_11c0c43a7547")
        )
        hyd_files = sorted(hyd_dir.glob("*.parquet")) if hyd_dir.is_dir() else []

        missing_assets: list[str] = []
        dstore_ok = dstore.is_dir() and all(p.is_file() for p in dstore_req)
        if not dstore_ok:
            missing_assets.append(f"donor_store ({dstore})")
        if not lib_st_path.is_file():
            missing_assets.append(f"library_structures ({lib_st_path})")
        if not db_path.is_file():
            missing_assets.append(f"curated_db ({db_path})")
        if include_hydro_parts and not hyd_files:
            missing_assets.append(f"hydrolysis_cache ({hyd_dir})")

        if missing_assets:
            if not allow_degraded:
                raise FileNotFoundError(
                    "Missing required ModularNPIndex asset(s) (pass allow_degraded=True to opt in): "
                    + ", ".join(missing_assets)
                )
            warnings.warn(
                "ModularNPIndex.load_default running in degraded mode; missing: "
                + ", ".join(missing_assets),
                RuntimeWarning,
                stacklevel=2,
            )

        records: list[DonorRecord] = []
        spec_index: SpectralDonorIndex | None = None
        v4_keys: set[str] = set()
        parent_smiles_to_mk: dict[str, str] = {}
        resolve_small_db = False

        if dstore_ok and lib_st_path.is_file():
            dk = pl.read_parquet(dstore / "donor_keys.parquet", columns=["donor_idx", "key", "mass"]).sort(
                "donor_idx"
            )
            lib_st = pl.read_parquet(
                lib_st_path, columns=["key", "smiles", "formula", "mass", "n_spectra"]
            ).unique("key", keep="first")
            joined = dk.join(lib_st, on="key", how="left", suffix="_lib")
            held_lib_mk = _lookup_held_metric_keys(joined["smiles"])

            raw_keys = [str(k)[:14] for k in joined["key"].to_list()]
            smiles_list = joined["smiles"].to_list()
            donor_mk_list: list[str] = []
            for rk, smi in zip(raw_keys, smiles_list, strict=True):
                mk_val = held_lib_mk.get(smi, "") if smi else ""
                if not mk_val and smi and len(raw_keys) <= 2000:
                    mk_val = _cached_metric_key(smi) or rk
                donor_mk_list.append(mk_val or rk)

            # Mask excluded donors in spectral index by setting their key/ik14 to excluded markers
            # AND filtering at retrieval time via global_exclude_keys.
            cc_off = np.load(dstore / "donor_cc_off.npy", mmap_mode="r")
            cc_mz = np.load(dstore / "donor_cc_mz.npy", mmap_mode="r")
            cc_w = np.load(dstore / "donor_cc_w.npy", mmap_mode="r")
            d_mass = np.load(dstore / "donor_mass.npy", mmap_mode="r")
            spec_index = SpectralDonorIndex(
                donor_ik14=raw_keys,
                donor_metric_key=donor_mk_list,
                donor_mass=d_mass,
                cc_off=cc_off,
                cc_mz=cc_mz,
                cc_w=cc_w,
            )

            for r, mk_val in zip(joined.iter_rows(named=True), donor_mk_list, strict=True):
                smi = r["smiles"]
                fm = r["formula"]
                if not smi or not fm:
                    continue
                ik = str(r["key"])[:14]
                if ik in excl or mk_val in excl:
                    continue
                v4_keys.add(ik)
                v4_keys.add(mk_val)
                parent_smiles_to_mk[smi] = mk_val
                fv = formula_to_vec(fm)
                if fv is None:
                    continue
                ns = int(r["n_spectra"] or 1)
                prior = 1.45 + 0.15 * math.log1p(ns)
                records.append(
                    DonorRecord(
                        ik14=ik,
                        smiles=smi,
                        formula=fm,
                        formula_vec=fv,
                        mass=float(r["mass"]),
                        prior=prior,
                        in_lib=True,
                        is_np=False,
                        metric_key=mk_val,
                    )
                )

        if db_path.is_file():
            db_df = (
                pl.scan_parquet(db_path)
                .filter(
                    pl.col("in_coconut")
                    | pl.col("in_lotus")
                    | (pl.col("pc_literature").fill_null(0) >= min_pc_lit)
                )
                .select(
                    [
                        "ik14",
                        "smiles",
                        "formula",
                        "mono",
                        "in_coconut",
                        "in_lotus",
                        "np_likeness",
                        "coconut_organisms",
                        "lotus_organisms",
                        "pc_literature",
                        "pc_synonyms",
                    ]
                )
                .collect()
            )
            held_db_mk = _lookup_held_metric_keys(db_df["smiles"])
            resolve_small_db = db_df.height <= 2000

            for r in db_df.iter_rows(named=True):
                ik = str(r["ik14"])[:14]
                if not ik or ik in excl:
                    continue
                smi = r["smiles"]
                fm = r["formula"]
                if not smi or not fm:
                    continue
                mk_val = held_db_mk.get(smi, "")
                if not mk_val and resolve_small_db:
                    mk_val = _cached_metric_key(smi) or ik
                if mk_val and mk_val in excl:
                    continue
                is_np = bool(r["in_coconut"] or r["in_lotus"])
                if is_np:
                    parent_smiles_to_mk[smi] = mk_val  # empty "" resolved before hydrolysis below
                fv = formula_to_vec(fm)
                if fv is None:
                    continue
                lit = float(r["pc_literature"] or 0)
                syn = float(r["pc_synonyms"] or 0)
                org = float(r["coconut_organisms"] or 0) + float(r["lotus_organisms"] or 0)
                npl = float(r["np_likeness"] or 0.0)
                in_lib = (ik in v4_keys) or (bool(mk_val) and mk_val in v4_keys)
                prior = (
                    (1.50 if is_np else 0.40)
                    + (0.75 if in_lib else 0.0)
                    + 0.25 * math.log1p(org)
                    + 0.18 * math.log1p(lit)
                    + 0.08 * math.log1p(syn)
                    + 0.12 * max(-1.0, min(2.0, npl))
                )
                records.append(
                    DonorRecord(
                        ik14=ik,
                        smiles=smi,
                        formula=fm,
                        formula_vec=fv,
                        mass=float(r["mono"]),
                        prior=prior,
                        in_lib=in_lib,
                        is_np=is_np,
                        metric_key=mk_val,
                    )
                )

        if include_hydro_parts and hyd_files and parent_smiles_to_mk:
            hyd_raw = pl.read_parquet(hyd_files[0]).filter(
                (pl.col("kind").list.len() > 0) & pl.col("smiles").is_in(list(parent_smiles_to_mk.keys()))
            )
            if hyd_raw.height > 0:
                # Only allow parents with verified canonical metric_key (zero unkeyed tautomer
                # leakage into hydrolysis). Small fixtures (<= 2000 rows) resolve via RDKit;
                # production loads use the shared MetricKeys cache (99.2% coverage) with 0 RDKit wait.
                valid_parent_map: dict[str, str] = {}
                for psmi_parent in hyd_raw["smiles"].unique().to_list():
                    pmk = parent_smiles_to_mk.get(psmi_parent, "")
                    if not pmk and resolve_small_db:
                        pmk = _cached_metric_key(psmi_parent) or ""
                    if pmk and pmk not in excl:
                        valid_parent_map[psmi_parent] = pmk

                if valid_parent_map:
                    pmap_df = pl.DataFrame(
                        {
                            "smiles": list(valid_parent_map.keys()),
                            "parent_mk": list(valid_parent_map.values()),
                        }
                    )
                    hyd = hyd_raw.join(pmap_df, on="smiles", how="inner")
                    e_pairs = (
                        hyd.select(pl.col("parent_mk"), pl.col("e_smiles").alias("psmi"))
                        .explode("psmi", empty_as_null=True)
                        .drop_nulls()
                    )
                    n_pairs = (
                        hyd.select(pl.col("parent_mk"), pl.col("n_smiles").alias("psmi"))
                        .explode("psmi", empty_as_null=True)
                        .drop_nulls()
                    )
                    existing_smiles = {r.smiles for r in records}
                    existing_mkeys = {r.metric_key for r in records if r.metric_key}
                    top_parts = (
                        pl.concat([e_pairs, n_pairs])
                        .filter(~pl.col("psmi").is_in(list(existing_smiles)))
                        .unique(subset=["psmi", "parent_mk"])
                        .group_by("psmi")
                        .agg(
                            pl.col("parent_mk").sort().alias("parent_mkeys"),
                            pl.len().alias("n_parents"),
                        )
                        .filter(pl.col("n_parents") >= 2)
                        .sort(["n_parents", "psmi"], descending=[True, False])
                        .head(20000)
                    )
                    held_part_mk = _lookup_held_metric_keys(top_parts["psmi"])
                    resolve_small_parts = top_parts.height <= 2000
                    for psmi, parent_mkeys_list, n_parents in top_parts.iter_rows():
                        mol = Chem.MolFromSmiles(psmi)
                        if mol is None:
                            continue
                        Chem.RemoveStereochemistry(mol)
                        fm = CalcMolFormula(mol)
                        fv = formula_to_vec(fm)
                        if fv is None:
                            continue
                        ik = Chem.MolToInchiKey(mol)[:14]
                        if not ik or ik in excl:
                            continue
                        mk_val = held_part_mk.get(psmi, "")
                        if not mk_val and resolve_small_parts:
                            mk_val = _cached_metric_key(psmi) or ik
                        if mk_val and (mk_val in excl or mk_val in existing_mkeys):
                            continue
                        mass = float(ExactMolWt(mol))
                        if mass < 32.0 or mass > 850.0:
                            continue
                        pmk_set = frozenset(parent_mkeys_list)
                        records.append(
                            DonorRecord(
                                ik14=ik,
                                smiles=psmi,
                                formula=fm,
                                formula_vec=fv,
                                mass=mass,
                                prior=0.65 + 0.22 * math.log1p(float(n_parents)),
                                in_lib=False,
                                is_np=True,
                                metric_key=mk_val,
                                is_hydro_part=True,
                                parent_mkeys=pmk_set,
                                hydro_min_parents=2,
                            )
                        )

        idx = cls(
            records,
            spectral_index=spec_index,
            max_per_formula=max_per_formula,
            global_exclude_keys=excl,
        )
        if donor_bank_dir is not None:
            from casmi.generate.donor_retriever import DonorEmbeddingBank

            idx.donor_bank = DonorEmbeddingBank.load(Path(donor_bank_dir))
        return idx


# ---------------------------------------------------------------------------
# Query Spectrum Summary + Lane 1 & Lane 2 Assembly
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryScan:
    """One MS2 scan of a query molecule."""

    precursor_mz: float
    polarity: int  # +1 or -1
    mz: np.ndarray
    intensity: np.ndarray
    adduct: str = ""


@dataclass(frozen=True)
class ModularCandidate:
    """One assembled exact-formula candidate structure."""

    smiles: str
    metric_key: str
    ik14: str
    formula: str
    score: float
    lane: str  # "lane1_nl", "lane1_analog", "lane2_analog", "lane2_cleavage"
    detail: str


@dataclass(frozen=True)
class ModularNPConfig:
    """Configuration for bounded modular NP assembly."""

    max_candidates: int = 32
    nl_ppm: float = 15.0
    nl_min_da: float = 0.008
    min_rel_peak: float = 0.005
    max_sites_per_core_1step: int = 4
    max_sites_per_core_2step: int = 4
    max_cores_per_nl_path: int = 4
    max_sites_per_pair: int = 3
    lane1_quota: int = 16
    lane2_quota: int = 16
    top_subspec_donors: int = 64
    top_retriever_donors: int = 128
    top_cleavage_peaks: int = 24
    max_formulas: int = 3
    min_formula_prob: float = 0.08
    confident_top1_prob: float = 0.85
    resolve_output_metric_key: bool = True


def _merge_query_scans(scans: Sequence[QueryScan], polarity: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge scans of the requested polarity into sorted ``(mz, max_rel_intensity, l2_norm_sqrt_w)``."""
    bins: dict[int, tuple[float, float]] = {}
    for sc in scans:
        if sc.polarity != polarity or len(sc.mz) == 0:
            continue
        mx = float(sc.intensity.max())
        if mx <= 0.0:
            continue
        rel = sc.intensity / mx
        for m, r in zip(sc.mz.tolist(), rel.tolist(), strict=True):
            if r < 0.002 or m < 35.0:
                continue
            b = int(round(m / 0.008))
            cur = bins.get(b)
            if cur is None or r > cur[1]:
                bins[b] = (m, r)
    if not bins:
        empty64 = np.empty(0, dtype=np.float64)
        empty32 = np.empty(0, dtype=np.float32)
        return empty64, empty32, empty32
    items = sorted(bins.values(), key=lambda x: x[0])
    mz = np.asarray([x[0] for x in items], dtype=np.float64)
    rel = np.asarray([x[1] for x in items], dtype=np.float32)
    sw = np.sqrt(np.maximum(rel, 0.0))
    nrm = float(np.linalg.norm(sw))
    if nrm > 0.0:
        sw = (sw / nrm).astype(np.float32)
    return mz, rel, sw


def _match_peak_rel(mz: np.ndarray, rel: np.ndarray, target_mz: float, ppm: float, min_da: float) -> float:
    if len(mz) == 0 or target_mz < 35.0:
        return 0.0
    tol = max(min_da, target_mz * ppm * 1e-6)
    lo = int(np.searchsorted(mz, target_mz - tol, side="left"))
    hi = int(np.searchsorted(mz, target_mz + tol, side="right"))
    if hi <= lo:
        return 0.0
    return float(rel[lo:hi].max())


def _detect_nl_ladders(
    scans: Sequence[QueryScan],
    target_mass: float,
    cfg: ModularNPConfig,
) -> dict[tuple[str, ...], tuple[float, bool]]:
    """Detect 1-step and 2-step biosynthetic neutral losses, adduct-independent core ions
    (``target_mass - delta +/- H+``), and diagnostic reporter ions."""
    evidence: dict[tuple[str, ...], tuple[float, bool]] = {}

    def _update(path: tuple[str, ...], sc: float, c_glyc: bool = False) -> None:
        cur = evidence.get(path)
        if cur is None or sc > cur[0]:
            evidence[path] = (sc, (cur[1] if cur is not None else False) or c_glyc)

    for scan in scans:
        if len(scan.mz) == 0:
            continue
        mx = float(scan.intensity.max())
        if mx <= 0.0:
            continue
        ord_i = np.argsort(scan.mz)
        mz = scan.mz[ord_i].astype(np.float64)
        rel = (scan.intensity[ord_i] / mx).astype(np.float32)
        pmz = float(scan.precursor_mz)
        pol = scan.polarity
        core_ref_mz = target_mass + (PROTON if pol >= 0 else -PROTON)

        for blk in TAILORING_BLOCKS:
            best_sc = 0.0
            c_glyc_flag = False
            # Primary neutral loss from precursor OR adduct-independent core ion [M_core +/- H]
            r_main = max(
                _match_peak_rel(mz, rel, pmz - blk.delta_mass, cfg.nl_ppm, cfg.nl_min_da),
                _match_peak_rel(mz, rel, core_ref_mz - blk.delta_mass, cfg.nl_ppm, cfg.nl_min_da),
            )
            if r_main >= cfg.min_rel_peak:
                best_sc = max(best_sc, 1.0 + 1.6 * math.sqrt(r_main))
            # Alternate losses (hydrated NL+H2O, radical CH3, ortho-prenyl, C-glyc 120)
            alt_min_rel = 0.025 if blk.name == "methyl" else cfg.min_rel_peak
            for alt_m in blk.alt_nl_masses:
                r_alt = max(
                    _match_peak_rel(mz, rel, pmz - alt_m, cfg.nl_ppm, cfg.nl_min_da),
                    _match_peak_rel(mz, rel, core_ref_mz - alt_m, cfg.nl_ppm, cfg.nl_min_da),
                )
                if r_alt >= alt_min_rel:
                    w_alt = 0.72 if blk.name == "methyl" else 0.88
                    best_sc = max(best_sc, w_alt * (0.85 + 1.4 * math.sqrt(r_alt)))
                    if blk.name == "hexose" and abs(alt_m - 120.04226) < 0.01:
                        c_glyc_flag = True
            # Diagnostic reporter ions
            reps = blk.pos_reporter_mzs if pol >= 0 else blk.neg_reporter_mzs
            for rep_mz in reps:
                r_rep = _match_peak_rel(mz, rel, rep_mz, cfg.nl_ppm, cfg.nl_min_da)
                if r_rep >= cfg.min_rel_peak:
                    best_sc = max(best_sc, 1.05 + 1.6 * math.sqrt(r_rep))
            if best_sc > 0.0:
                best_sc *= blk.prior_weight * blk.specificity
                _update((blk.name,), best_sc, c_glyc_flag)

        # 2-step ladders (cumulative loss + optional intermediate ladder bonus)
        for b1, b2 in _TWO_STEP_PAIRS:
            tot_loss = b1.delta_mass + b2.delta_mass
            if core_ref_mz - tot_loss < 80.0:
                continue
            r_cum = max(
                _match_peak_rel(mz, rel, pmz - tot_loss, cfg.nl_ppm, cfg.nl_min_da),
                _match_peak_rel(mz, rel, core_ref_mz - tot_loss, cfg.nl_ppm, cfg.nl_min_da),
            )
            if r_cum < cfg.min_rel_peak:
                continue
            r_s1 = max(
                _match_peak_rel(mz, rel, pmz - b1.delta_mass, cfg.nl_ppm, cfg.nl_min_da),
                _match_peak_rel(mz, rel, core_ref_mz - b1.delta_mass, cfg.nl_ppm, cfg.nl_min_da),
            )
            r_s2 = max(
                _match_peak_rel(mz, rel, pmz - b2.delta_mass, cfg.nl_ppm, cfg.nl_min_da),
                _match_peak_rel(mz, rel, core_ref_mz - b2.delta_mass, cfg.nl_ppm, cfg.nl_min_da),
            )
            sc2 = 0.95 + 1.6 * math.sqrt(r_cum)
            if r_s1 >= cfg.min_rel_peak or r_s2 >= cfg.min_rel_peak:
                sc2 += 0.90 + 0.65 * math.sqrt(max(r_s1, r_s2))
            sc2 *= 0.5 * (b1.prior_weight * b1.specificity + b2.prior_weight * b2.specificity)
            _update((b1.name, b2.name), sc2, False)

    return evidence


def assemble_lane1_tailoring(
    scans: Sequence[QueryScan],
    target_formula: str,
    formula_prob: float,
    index: ModularNPIndex,
    *,
    exclude_ik14s: set[str],
    exclude_formulas: frozenset[str] | None = None,
    subspec_hits: list[tuple[int, float]],
    q_mz_sorted: np.ndarray,
    q_sw_sorted: np.ndarray,
    primary_pol: int,
    cfg: ModularNPConfig,
    ret_nuc_hits: Sequence[tuple[str, float]] = (),
    z_nuc: np.ndarray | None = None,
) -> list[ModularCandidate]:
    """Lane 1: Neutral-Loss Ladder + Sub-Spectrum / Cross-Modal Retriever Core Lookup + Tailoring."""
    t_vec = formula_to_vec(target_formula)
    if t_vec is None:
        return []
    t_mass = float(formula_mass(parse_formula(target_formula) or {}))

    nl_evidence = _detect_nl_ladders(scans, t_mass, cfg)
    spec_idx = index.spectral_index
    bank = index.donor_bank if z_nuc is not None else None

    scored_plans: list[tuple[DonorRecord, tuple[TailoringBlock, ...], float, str, bool]] = []
    seen_plan: set[tuple[str, tuple[str, ...]]] = set()

    # Path 1A-Ret: Cross-modal Conjugate-MS2 -> Free-Core retriever hits matching T - delta(1..2 blocks)
    if bank is not None and ret_nuc_hits:
        for mk_ret, ret_sc in ret_nuc_hits:
            if ret_sc <= 0.05:
                continue
            rec = index.by_ik14.get(mk_ret)
            if rec is None or rec.is_hydro_part or index.is_excluded(rec, exclude_ik14s):
                continue
            diff = vec_sub(t_vec, rec.formula_vec)
            if diff is None:
                continue
            paths = _DELTA_TO_PATHS.get(diff)
            if not paths:
                continue
            rkey = index.bank_key(rec)
            cos_d = cos_s = 0.0
            if spec_idx is not None and rec.in_lib:
                cos_d, cos_s = spec_idx.score_donor_cosine(
                    rkey, q_mz_sorted, q_sw_sorted, primary_pol, mass_shift=t_mass - rec.mass
                )
            eff_prior = index.effective_prior(rec, exclude_ik14s)
            for blk_tuple in paths[:2]:
                pnames = tuple(b.name for b in blk_tuple)
                if (rkey, pnames) in seen_plan:
                    continue
                seen_plan.add((rkey, pnames))
                nl_sc, c_flag = nl_evidence.get(pnames, (0.0, False))
                total_sc = (
                    4.2 * max(0.0, ret_sc)
                    + 2.6 * (cos_d + 0.85 * cos_s)
                    + 0.85 * nl_sc
                    + 0.25 * eff_prior
                    + 0.5 * math.log(max(formula_prob, 1e-4))
                )
                scored_plans.append((rec, blk_tuple, total_sc, "lane1_retriever", c_flag))

    # Path 1A: Sub-spectrum library analog directly matches T - delta(1 or 2 tailoring blocks)
    if spec_idx is not None and subspec_hits:
        for didx, sub_sc in subspec_hits:
            mk = spec_idx.donor_metric_key[didx]
            ik = spec_idx.donor_ik14[didx]
            rec = index.by_ik14.get(mk) or index.by_ik14.get(ik)
            if rec is None or rec.is_hydro_part or index.is_excluded(rec, exclude_ik14s):
                continue
            diff = vec_sub(t_vec, rec.formula_vec)
            if diff is None:
                continue
            paths = _DELTA_TO_PATHS.get(diff)
            if not paths:
                continue
            rkey = index.bank_key(rec)
            cos_d, cos_s = spec_idx.score_donor_cosine(
                rkey, q_mz_sorted, q_sw_sorted, primary_pol, mass_shift=t_mass - rec.mass
            )
            ret_bonus = 3.6 * max(0.0, bank.score_key(z_nuc, rkey)) if (bank is not None and z_nuc is not None) else 0.0
            eff_prior = index.effective_prior(rec, exclude_ik14s)
            for blk_tuple in paths[:2]:
                pnames = tuple(b.name for b in blk_tuple)
                if (rkey, pnames) in seen_plan:
                    continue
                seen_plan.add((rkey, pnames))
                nl_sc, c_flag = nl_evidence.get(pnames, (0.0, False))
                total_sc = (
                    3.2 * (cos_d + 0.85 * cos_s)
                    + 1.3 * sub_sc
                    + ret_bonus
                    + 0.80 * nl_sc
                    + 0.30 * eff_prior
                    + 0.5 * math.log(max(formula_prob, 1e-4))
                )
                scored_plans.append((rec, blk_tuple, total_sc, "lane1_analog", c_flag))

    # Path 1B: Observed neutral-loss ladders -> core formula lookup in open DB + library
    ranked_nl = sorted(nl_evidence.items(), key=lambda x: -x[1][0])[:16]
    core_limit = 48 if bank is not None else 24
    for pnames, (nl_sc, c_flag) in ranked_nl:
        blks = tuple(BLOCK_BY_NAME[n] for n in pnames)
        delta_v = blks[0].delta_vec if len(blks) == 1 else vec_add(blks[0].delta_vec, blks[1].delta_vec)
        core_vec = vec_sub(t_vec, delta_v)
        if core_vec is None:
            continue
        core_formula = vec_to_hill(core_vec)
        if core_formula is None:
            continue
        cores = index.lookup_formula(
            core_formula, exclude_ik14s=exclude_ik14s, exclude_formulas=exclude_formulas, limit=core_limit
        )
        if not cores:
            continue
        core_ret_scores = (
            bank.score_keys(z_nuc, [index.bank_key(r) for r in cores])
            if (bank is not None and z_nuc is not None)
            else None
        )
        path_scored: list[tuple[DonorRecord, float]] = []
        for c_i, rec in enumerate(cores):
            if rec.is_hydro_part or rec.mass < 90.0:
                continue
            rkey = index.bank_key(rec)
            if (rkey, pnames) in seen_plan:
                continue
            cos_d = cos_s = 0.0
            if spec_idx is not None and rec.in_lib:
                cos_d, cos_s = spec_idx.score_donor_cosine(
                    rkey, q_mz_sorted, q_sw_sorted, primary_pol, mass_shift=t_mass - rec.mass
                )
            ret_sc = float(core_ret_scores[c_i]) if core_ret_scores is not None else 0.0
            eff_prior = index.effective_prior(rec, exclude_ik14s)
            total_sc = (
                3.0 * (cos_d + 0.85 * cos_s)
                + 3.6 * max(0.0, ret_sc)
                + 0.85 * nl_sc
                + 0.38 * eff_prior
                + 0.5 * math.log(max(formula_prob, 1e-4))
            )
            path_scored.append((rec, total_sc))
        path_scored.sort(key=lambda x: (-x[1], x[0].metric_key or x[0].ik14, x[0].smiles))
        # Soft-cap per NL path so one noisy loss cannot crowd out other ladders
        for rec, total_sc in path_scored[: cfg.max_cores_per_nl_path]:
            seen_plan.add((index.bank_key(rec), pnames))
            scored_plans.append((rec, blks, total_sc, "lane1_nl", c_flag))

    scored_plans.sort(key=lambda x: -x[2])

    out: list[ModularCandidate] = []
    seen_smi: set[str] = set()
    for rec, blks, plan_sc, lane_lbl, c_flag in scored_plans[:24]:
        cap = cfg.max_sites_per_core_1step if len(blks) == 1 else cfg.max_sites_per_core_2step
        prods = enumerate_tailoring_products(
            rec.smiles,
            blks,
            target_formula,
            allow_c_glycoside=c_flag,
            max_products=cap,
            compute_metric_key=False,
        )
        pstr = "+".join(b.name for b in blks)
        for smi, _, sprio in prods:
            if smi in seen_smi:
                continue
            seen_smi.add(smi)
            out.append(
                ModularCandidate(
                    smiles=smi,
                    metric_key="",
                    ik14="",
                    formula=target_formula,
                    score=plan_sc + 0.25 * sprio,
                    lane=lane_lbl,
                    detail=f"core={rec.ik14}({rec.formula})+{pstr}",
                )
            )
            if len(out) >= cfg.max_candidates:
                return out
    return out


def _match_peak_with_mz(
    mz: np.ndarray, rel: np.ndarray, target_mz: float, ppm: float, min_da: float
) -> tuple[float, float]:
    """Return ``(max_rel_intensity, matched_peak_mz)`` within tolerance, or ``(0.0, 0.0)``."""
    if len(mz) == 0 or target_mz < 35.0:
        return 0.0, 0.0
    tol = max(min_da, target_mz * ppm * 1e-6)
    lo = int(np.searchsorted(mz, target_mz - tol, side="left"))
    hi = int(np.searchsorted(mz, target_mz + tol, side="right"))
    if hi <= lo:
        return 0.0, 0.0
    best_i = lo + int(np.argmax(rel[lo:hi]))
    return float(rel[best_i]), float(mz[best_i])


def _cleavage_evidence_peaks(
    scans_sorted: Sequence[tuple[np.ndarray, np.ndarray, float, int]],
    target_mass: float,
    piece_mass: float,
    cfg: ModularNPConfig,
) -> list[tuple[float, int, float]]:
    """Measure MS2 cleavage ion or neutral-loss support with observed peak identities.

    Returns deduplicated ``(score, polarity, matched_mz)`` entries so complementary pieces
    can verify distinct observed peak support instead of double-counting one peak.
    """
    by_peak: dict[tuple[int, int], tuple[float, int, float]] = {}
    for mz, rel, pmz, pol in scans_sorted:
        ref_pmz = target_mass + (PROTON if pol >= 0 else -PROTON)
        if pol >= 0:
            targets = (
                (piece_mass + PROTON, 1.0),
                (piece_mass - M_H2O + PROTON, 1.0),
                (ref_pmz - (piece_mass - M_H2O), 0.95),
                (pmz - (piece_mass - M_H2O), 0.92),
                (ref_pmz - piece_mass, 0.85),
            )
        else:
            targets = (
                (piece_mass - PROTON, 1.0),
                (piece_mass - M_H2O - PROTON, 0.95),
                (ref_pmz - (piece_mass - M_H2O), 0.95),
                (pmz - (piece_mass - M_H2O), 0.92),
                (ref_pmz - piece_mass, 0.85),
            )
        for tmz, w in targets:
            r, matched_mz = _match_peak_with_mz(mz, rel, tmz, cfg.nl_ppm, cfg.nl_min_da)
            if r >= cfg.min_rel_peak:
                sc = w * (0.8 + 1.5 * math.sqrt(r))
                pk_key = (pol, int(round(matched_mz / 0.01)))
                cur = by_peak.get(pk_key)
                if cur is None or sc > cur[0]:
                    by_peak[pk_key] = (sc, pol, matched_mz)
    return sorted(by_peak.values(), key=lambda x: -x[0])


def _peaks_are_distinct(
    pol_a: int, mz_a: float, pol_b: int, mz_b: float, cfg: ModularNPConfig
) -> bool:
    """Return True iff two matched peaks represent distinct observed ions."""
    if pol_a != pol_b:
        return True
    tol = 2.0 * max(cfg.nl_min_da, max(mz_a, mz_b) * cfg.nl_ppm * 1e-6)
    return abs(mz_a - mz_b) > tol


def _resolve_pair_cleavage_support(
    ev_a: Sequence[tuple[float, int, float]],
    ev_b: Sequence[tuple[float, int, float]],
    cfg: ModularNPConfig,
) -> tuple[float, float, bool]:
    """Resolve ``(cl_a, cl_b, has_distinct_two_piece_support)`` for a complementary pair.

    Requires distinct observed peak support for both pieces before setting
    ``has_distinct_two_piece_support=True`` and avoids double-counting a single shared peak.
    """
    best_pair_obj = -1.0
    best_pair = (0.0, 0.0)
    for sc_a, pol_a, mz_a in ev_a:
        for sc_b, pol_b, mz_b in ev_b:
            if _peaks_are_distinct(pol_a, mz_a, pol_b, mz_b, cfg):
                obj = 0.45 * sc_a + 0.75 * sc_b
                if obj > best_pair_obj:
                    best_pair_obj = obj
                    best_pair = (sc_a, sc_b)
    if best_pair_obj >= 0.0:
        return best_pair[0], best_pair[1], True

    best_a = ev_a[0][0] if ev_a else 0.0
    best_b = ev_b[0][0] if ev_b else 0.0
    if best_a > 0.0 and best_b > 0.0:
        # Both pieces only matched the exact same observed ion; credit it once, never twice.
        return best_a, 0.0, False
    return best_a, best_b, False


def assemble_lane2_conjugates(
    scans: Sequence[QueryScan],
    target_formula: str,
    formula_prob: float,
    index: ModularNPIndex,
    *,
    exclude_ik14s: set[str],
    exclude_formulas: frozenset[str] | None = None,
    subspec_hits: list[tuple[int, float]],
    merged_by_pol: Mapping[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    primary_pol: int,
    cfg: ModularNPConfig,
    ret_elec_hits: Sequence[tuple[str, float]] = (),
    ret_nuc_hits: Sequence[tuple[str, float]] = (),
    z_elec: np.ndarray | None = None,
    z_nuc: np.ndarray | None = None,
) -> list[ModularCandidate]:
    """Lane 2: Two-Donor Complementary Piece Completion for Amide / Ester / Acetal Conjugates."""
    t_vec = formula_to_vec(target_formula)
    if t_vec is None:
        return []
    t_plus_h2o = vec_add(t_vec, _H2O_VEC)
    t_mass = float(formula_mass(parse_formula(target_formula) or {}))
    spec_idx = index.spectral_index
    bank = index.donor_bank if (z_elec is not None and z_nuc is not None) else None
    q_mz_p, _, q_sw_p = merged_by_pol[primary_pol]

    # Pre-sort scan arrays once per query for fast cleavage-evidence lookup
    scans_sorted: list[tuple[np.ndarray, np.ndarray, float, int]] = []
    for sc in scans:
        if len(sc.mz) == 0:
            continue
        mx = float(sc.intensity.max())
        if mx <= 0.0:
            continue
        ord_i = np.argsort(sc.mz)
        scans_sorted.append(
            (sc.mz[ord_i].astype(np.float64), (sc.intensity[ord_i] / mx).astype(np.float32), float(sc.precursor_mz), sc.polarity)
        )

    anchor_by_src: dict[str, dict[str, tuple[DonorRecord, float, str]]] = {
        "lane2_analog": {},
        "lane2_cleavage": {},
        "lane2_retriever": {},
    }

    def _add_anchor(rec: DonorRecord, sc: float, src: str) -> None:
        if rec.mass < 32.0 or rec.mass >= t_mass - 25.0:
            return
        # O(1) dead-end veto BEFORE `is_excluded`: anchor MUST have a complementary formula in index
        b_v = vec_sub(t_plus_h2o, rec.formula_vec)
        if b_v is None:
            return
        b_fm = vec_to_hill(b_v)
        if b_fm is None or b_fm not in index.by_formula:
            return
        if index.is_excluded(rec, exclude_ik14s, exclude_formulas=exclude_formulas):
            return
        rkey = index.bank_key(rec)
        bucket = anchor_by_src[src]
        cur = bucket.get(rkey)
        if cur is None or sc > cur[1]:
            bucket[rkey] = (rec, sc, src)

    subspec_map: dict[str, float] = {}
    cos_cache: dict[str, float] = {}
    ret_e_cache: dict[str, float] = {}
    ret_n_cache: dict[str, float] = {}

    def _ret_scores(rkey: str) -> tuple[float, float]:
        if bank is None or z_elec is None or z_nuc is None:
            return 0.0, 0.0
        re_v = ret_e_cache.get(rkey)
        if re_v is None:
            re_v = bank.score_key(z_elec, rkey)
            rn_v = bank.score_key(z_nuc, rkey)
            ret_e_cache[rkey] = re_v
            ret_n_cache[rkey] = rn_v
        else:
            rn_v = ret_n_cache[rkey]
        return re_v, rn_v

    def _cos_cached(rec: DonorRecord) -> float:
        if spec_idx is None or not rec.in_lib:
            return 0.0
        rkey = index.bank_key(rec)
        v = cos_cache.get(rkey)
        if v is None:
            cd, cs = spec_idx.score_donor_cosine(
                rkey, q_mz_p, q_sw_p, primary_pol, mass_shift=t_mass - rec.mass
            )
            v = cd + 0.6 * cs
            cos_cache[rkey] = v
        return v

    # Path 2A-Ret: Cross-modal Conjugate-MS2 -> Free-Donor anchors (both E and N halves!)
    if bank is not None:
        for hits_ret in (ret_nuc_hits, ret_elec_hits):
            for mk_ret, ret_sc in hits_ret:
                if ret_sc <= 0.05:
                    continue
                rec = index.by_ik14.get(mk_ret)
                if rec is None:
                    continue
                _add_anchor(rec, 3.0 * max(0.0, ret_sc), "lane2_retriever")

    # Path 2A: Sub-spectrum matching V4-clean library donors A
    if spec_idx is not None and subspec_hits:
        for didx, sub_sc in subspec_hits:
            mk = spec_idx.donor_metric_key[didx]
            ik = spec_idx.donor_ik14[didx]
            rec = index.by_ik14.get(mk) or index.by_ik14.get(ik)
            if rec is None or vec_sub(t_plus_h2o, rec.formula_vec) is None:
                continue
            rkey = index.bank_key(rec)
            if sub_sc > subspec_map.get(rkey, 0.0):
                subspec_map[rkey] = float(sub_sc)
            cos_a = _cos_cached(rec)
            _add_anchor(rec, 2.8 * cos_a + 1.2 * sub_sc, "lane2_analog")

    # Path 2B: Dominant cleavage peaks across ALL available polarities (exact target_mass +/- H+ reference!)
    for pol, (qm, qr, _) in merged_by_pol.items():
        if len(qm) == 0:
            continue
        top_idx = np.argsort(-qr)[: cfg.top_cleavage_peaks]
        ref_pmz = t_mass + (PROTON if pol >= 0 else -PROTON)
        for pi in top_idx.tolist():
            pm = float(qm[pi])
            pr = float(qr[pi])
            if pr < cfg.min_rel_peak:
                continue
            hyp_masses = (
                (pm - PROTON, 1.0) if pol >= 0 else (pm + PROTON, 1.0),
                (pm + M_H2O - PROTON, 1.0) if pol >= 0 else (pm + M_H2O + PROTON, 0.9),
                ((ref_pmz - pm) + M_H2O, 0.98),
                (ref_pmz - pm, 0.80),
            )
            for hm, hw in hyp_masses:
                if hm < 32.0 or hm >= t_mass - 25.0:
                    continue
                hits_m = index.lookup_mass_window(
                    hm,
                    ppm=cfg.nl_ppm,
                    min_da=cfg.nl_min_da,
                    exclude_ik14s=exclude_ik14s,
                    exclude_formulas=exclude_formulas,
                    complement_target_vec=t_plus_h2o,
                    limit=20 if bank is not None else 8,
                )
                if bank is not None and z_elec is not None and z_nuc is not None and len(hits_m) > 8:
                    m_keys = [index.bank_key(r) for r in hits_m]
                    se_m = bank.score_keys(z_elec, m_keys)
                    sn_m = bank.score_keys(z_nuc, m_keys)
                    for mk_i, ev_s, nv_s in zip(m_keys, se_m.tolist(), sn_m.tolist(), strict=True):
                        ret_e_cache[mk_i] = ev_s
                        ret_n_cache[mk_i] = nv_s
                    m_ord = sorted(
                        range(len(hits_m)),
                        key=lambda idx_m: -(
                            2.4 * max(0.0, float(se_m[idx_m]), float(sn_m[idx_m]))
                            + 0.35 * index.effective_prior(hits_m[idx_m], exclude_ik14s)
                        ),
                    )[:8]
                    hits_m = [hits_m[idx_m] for idx_m in m_ord]
                for rec in hits_m:
                    if vec_sub(t_plus_h2o, rec.formula_vec) is None:
                        continue
                    sc_peak = hw * (0.75 + 1.35 * math.sqrt(pr))
                    _add_anchor(rec, sc_peak, "lane2_cleavage")

    # Stratified anchor quota merge so retriever anchors cannot evict analog/cleavage anchors
    def _rank_bucket(b: dict[str, tuple[DonorRecord, float, str]], cap: int) -> list[tuple[DonorRecord, float, str]]:
        return sorted(
            b.values(),
            key=lambda x: (
                -(x[1] + 0.28 * index.effective_prior(x[0], exclude_ik14s)),
                x[0].metric_key or x[0].ik14,
                x[0].smiles,
            ),
        )[:cap]

    merged_anchors: dict[str, tuple[DonorRecord, float, str]] = {}
    if bank is not None:
        selected_lists = (
            _rank_bucket(anchor_by_src["lane2_analog"], 16),
            _rank_bucket(anchor_by_src["lane2_cleavage"], 16),
            _rank_bucket(anchor_by_src["lane2_retriever"], 22),
        )
    else:
        selected_lists = (
            _rank_bucket(anchor_by_src["lane2_analog"], 36),
            _rank_bucket(anchor_by_src["lane2_cleavage"], 36),
        )
    for sl in selected_lists:
        for rec, sc, src in sl:
            rkey = index.bank_key(rec)
            cur = merged_anchors.get(rkey)
            if cur is None or sc > cur[1]:
                merged_anchors[rkey] = (rec, sc, src)

    if not merged_anchors:
        return []

    n_anchors = 54 if bank is not None else 36
    top_anchors = _rank_bucket(merged_anchors, n_anchors)

    pair_plans: list[tuple[DonorRecord, DonorRecord, str, float, str]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    cleave_cache: dict[str, list[tuple[float, int, float]]] = {}

    def _cleave_cached(rec: DonorRecord) -> list[tuple[float, int, float]]:
        rkey = index.bank_key(rec)
        v = cleave_cache.get(rkey)
        if v is None:
            v = _cleavage_evidence_peaks(scans_sorted, t_mass, rec.mass, cfg)
            cleave_cache[rkey] = v
        return v

    for rec_a, sc_a, src_a in top_anchors:
        b_vec = vec_sub(t_plus_h2o, rec_a.formula_vec)
        if b_vec is None:
            continue
        b_formula = vec_to_hill(b_vec)
        if b_formula is None:
            continue
        role_a = index.get_role_mask(rec_a)
        if role_a == 0:
            continue
        b_cands = index.lookup_formula(
            b_formula,
            exclude_ik14s=exclude_ik14s,
            exclude_formulas=exclude_formulas,
            limit=48 if bank is not None else 16,
        )
        if not b_cands:
            continue
        if bank is not None and z_elec is not None and z_nuc is not None and len(b_cands) > 16:
            b_keys = [index.bank_key(rb) for rb in b_cands]
            se_b = bank.score_keys(z_elec, b_keys)
            sn_b = bank.score_keys(z_nuc, b_keys)
            for bk, ev_s, nv_s in zip(b_keys, se_b.tolist(), sn_b.tolist(), strict=True):
                ret_e_cache[bk] = ev_s
                ret_n_cache[bk] = nv_s
            b_order = sorted(
                range(len(b_cands)),
                key=lambda idx_b: -(
                    3.2 * max(0.0, float(se_b[idx_b]), float(sn_b[idx_b]))
                    + 0.25 * index.effective_prior(b_cands[idx_b], exclude_ik14s)
                ),
            )[:16]
            b_cands = [b_cands[idx_b] for idx_b in b_order]

        ev_a = _cleave_cached(rec_a)
        eff_prior_a = index.effective_prior(rec_a, exclude_ik14s)

        for rec_b in b_cands:
            role_b = index.get_role_mask(rec_b)
            if role_b == 0:
                continue

            couplings: list[tuple[DonorRecord, DonorRecord, str, float]] = []
            if (role_a & ROLE_ACID) and (role_b & (ROLE_AMINE | ROLE_AMIDE_NH)):
                couplings.append((rec_a, rec_b, "amide", 0.22 if (role_b & ROLE_AMINE) else -0.10))
            if (role_b & ROLE_ACID) and (role_a & (ROLE_AMINE | ROLE_AMIDE_NH)):
                couplings.append((rec_b, rec_a, "amide", 0.22 if (role_a & ROLE_AMINE) else -0.10))
            if (role_a & ROLE_ACID) and (role_b & ROLE_OH):
                couplings.append((rec_a, rec_b, "ester", 0.08))
            if (role_b & ROLE_ACID) and (role_a & ROLE_OH):
                couplings.append((rec_b, rec_a, "ester", 0.08))
            if (role_a & ROLE_GLYCOSYL) and (role_b & ROLE_OH):
                couplings.append((rec_a, rec_b, "acetal", 0.20))
            if (role_b & ROLE_GLYCOSYL) and (role_a & ROLE_OH):
                couplings.append((rec_b, rec_a, "acetal", 0.20))
            if not couplings:
                continue

            ev_b = _cleave_cached(rec_b)
            cl_a, cl_b, has_distinct_pair = _resolve_pair_cleavage_support(ev_a, ev_b, cfg)
            eff_prior_b = index.effective_prior(rec_b, exclude_ik14s)
            log_fp = 0.5 * math.log(max(formula_prob, 1e-4))

            if bank is None:
                cos_b = _cos_cached(rec_b)
                comp_bonus = (
                    1.35
                    if has_distinct_pair
                    else (0.80 if (cos_b > 0.10 and sc_a > 0.25) else 0.0)
                )
                pair_base = (
                    sc_a
                    + 2.2 * cos_b
                    + 0.45 * cl_a
                    + 0.75 * cl_b
                    + comp_bonus
                    + 0.25 * (eff_prior_a + eff_prior_b)
                    + log_fp
                )
                for e_rec, n_rec, bkind, kbonus in couplings:
                    e_mk = index.bank_key(e_rec)
                    n_mk = index.bank_key(n_rec)
                    pkey = (e_mk, n_mk, bkind)
                    if pkey in seen_pairs:
                        continue
                    seen_pairs.add(pkey)
                    pair_plans.append((e_rec, n_rec, bkind, pair_base + kbonus, src_a))
            else:
                # Symmetric, zero-double-counting scoring: every pair is evaluated identically
                # on spectral cosine, sub-spectrum match, distinct cleavage, and retriever cosine.
                cos_a = _cos_cached(rec_a)
                cos_b = _cos_cached(rec_b)
                for e_rec, n_rec, bkind, kbonus in couplings:
                    e_mk = index.bank_key(e_rec)
                    n_mk = index.bank_key(n_rec)
                    pkey = (e_mk, n_mk, bkind)
                    if pkey in seen_pairs:
                        continue
                    seen_pairs.add(pkey)
                    ret_e, _ = _ret_scores(e_mk)
                    _, ret_n = _ret_scores(n_mk)
                    cos_e = cos_a if e_rec is rec_a else cos_b
                    cos_n = cos_b if n_rec is rec_b else cos_a
                    sub_pair = max(subspec_map.get(e_mk, 0.0), subspec_map.get(n_mk, 0.0))
                    spec_pair = 2.6 * (cos_e + cos_n) + 1.15 * sub_pair
                    ret_pair = 4.2 * max(0.0, ret_e) + 4.2 * max(0.0, ret_n)
                    if ret_e >= 0.30 and ret_n >= 0.30:
                        ret_pair += 0.90
                    comp_bonus = (
                        1.35
                        if has_distinct_pair
                        else (
                            0.80
                            if ((cos_e > 0.10 or ret_e >= 0.30) and (cos_n > 0.10 or ret_n >= 0.30))
                            else 0.0
                        )
                    )
                    p_score = (
                        spec_pair
                        + ret_pair
                        + 0.55 * (cl_a + cl_b)
                        + comp_bonus
                        + 0.25 * (eff_prior_a + eff_prior_b)
                        + kbonus
                        + log_fp
                    )
                    pair_plans.append((e_rec, n_rec, bkind, p_score, src_a))

    pair_plans.sort(key=lambda x: (-x[3], x[0].smiles, x[1].smiles, x[2]))

    # Stratified materialization: when retriever is active, materialize BOTH top overall plans
    # AND top analog/cleavage plans with full `cfg.max_sites_per_pair` regioisomer coverage.
    sites_cap = cfg.max_sites_per_pair
    if bank is not None:
        chosen_plans: list[tuple[DonorRecord, DonorRecord, str, float, str]] = []
        chosen_ids: set[int] = set()
        for pi_idx, pl_item in enumerate(pair_plans[:24]):
            chosen_plans.append(pl_item)
            chosen_ids.add(pi_idx)
        n_ac = 0
        for pi_idx, pl_item in enumerate(pair_plans):
            if pi_idx in chosen_ids:
                continue
            if pl_item[4] in ("lane2_analog", "lane2_cleavage"):
                chosen_plans.append(pl_item)
                chosen_ids.add(pi_idx)
                n_ac += 1
                if n_ac >= 8:
                    break
    else:
        chosen_plans = pair_plans[:24]

    out: list[ModularCandidate] = []
    seen_smi: set[str] = set()
    for e_rec, n_rec, bkind, p_sc, lane_src in chosen_plans:
        prods = couple_donors(
            e_rec.smiles,
            n_rec.smiles,
            bkind,
            target_formula,
            e_site_hint=e_rec.e_site_hint,
            n_site_hint=n_rec.n_site_hint,
            max_products=sites_cap,
            compute_metric_key=False,
        )
        for smi, _, sprio in prods:
            if smi in seen_smi:
                continue
            seen_smi.add(smi)
            out.append(
                ModularCandidate(
                    smiles=smi,
                    metric_key="",
                    ik14="",
                    formula=target_formula,
                    score=p_sc + 0.20 * sprio,
                    lane=lane_src,
                    detail=f"{bkind}:{e_rec.ik14}({e_rec.formula})+{n_rec.ik14}({n_rec.formula})",
                )
            )
            if len(out) >= cfg.max_candidates + 6:
                break
        if len(out) >= cfg.max_candidates + 6:
            break
    out.sort(key=lambda c: (-c.score, c.smiles))
    return out[: cfg.max_candidates]


def _resolve_metric_key_chunk(smiles_chunk: list[str]) -> list[tuple[str, str]]:
    """Process-pool worker for parallel tautomer-canonical ``metric_key`` resolution (bypasses GIL)."""
    RDLogger.DisableLog("rdApp.*")
    return [(s, metric_key(s) or "") for s in smiles_chunk]


def _merge_lane_candidates(
    l1_all: Sequence[ModularCandidate],
    l2_all: Sequence[ModularCandidate],
    cfg: ModularNPConfig,
) -> list[ModularCandidate]:
    """Merge Lane 1 and Lane 2 proposals with separate quota accounting and global best-score
    representative selection per admitted ``metric_key`` (resolving ``metric_key`` lazily only
    on candidates within the merge window to avoid wasting tautomer canonicalization on
    discarded proposals)."""

    def _pre_dedup_sort(cands: Sequence[ModularCandidate]) -> list[ModularCandidate]:
        best: dict[str, ModularCandidate] = {}
        for c in cands:
            key = c.metric_key or c.smiles
            cur = best.get(key)
            if cur is None or c.score > cur.score:
                best[key] = c
        return sorted(best.values(), key=lambda x: (-x.score, x.metric_key or x.smiles))

    l1_pre = _pre_dedup_sort(l1_all)
    l2_pre = _pre_dedup_sort(l2_all)

    if not cfg.resolve_output_metric_key:
        # Fast defer mode: return lane-balanced candidates keyed by canonical SMILES so
        # `finalize_batch_candidates` can resolve exact `metric_key`s across CPU processes.
        best_by_smi: dict[str, ModularCandidate] = {}
        for c in (*l1_pre, *l2_pre):
            k = c.metric_key or c.smiles
            cur = best_by_smi.get(k)
            if cur is None or c.score > cur.score:
                best_by_smi[k] = c
        admitted_k: list[str] = []
        seen_k: set[str] = set()
        cap_defer = cfg.max_candidates + 6
        q1_defer = cfg.lane1_quota + 3
        q2_defer = cfg.lane2_quota + 3
        p1 = p2 = taken1 = taken2 = 0
        while len(admitted_k) < cap_defer and (p1 < len(l1_pre) or p2 < len(l2_pre)):
            can1 = p1 < len(l1_pre) and (taken1 < q1_defer or p2 >= len(l2_pre))
            can2 = p2 < len(l2_pre) and (taken2 < q2_defer or p1 >= len(l1_pre))
            if not can1 and not can2:
                can1 = p1 < len(l1_pre)
                can2 = p2 < len(l2_pre)
            if can1 and (not can2 or l1_pre[p1].score >= l2_pre[p2].score):
                cand = l1_pre[p1]
                p1 += 1
                k = cand.metric_key or cand.smiles
                if k not in seen_k:
                    seen_k.add(k)
                    admitted_k.append(k)
                    taken1 += 1
            elif can2:
                cand = l2_pre[p2]
                p2 += 1
                k = cand.metric_key or cand.smiles
                if k not in seen_k:
                    seen_k.add(k)
                    admitted_k.append(k)
                    taken2 += 1
        merged_d = [best_by_smi[k] for k in admitted_k]
        merged_d.sort(key=lambda x: (-x.score, x.metric_key or x.smiles))
        return merged_d

    # Resolve exact `metric_key` only within the candidate merge window (at most ~max_candidates+8 per lane)
    win1 = max(cfg.max_candidates + 8, cfg.lane1_quota + 16)
    win2 = max(cfg.max_candidates + 8, cfg.lane2_quota + 16)

    def _resolve_list(cands: Sequence[ModularCandidate], limit: int) -> list[ModularCandidate]:
        best_mk: dict[str, ModularCandidate] = {}
        for c in cands[:limit]:
            mk = c.metric_key
            if not mk:
                mk = _cached_metric_key(c.smiles)
                if not mk:
                    continue
                c = replace(c, metric_key=mk, ik14=mk[:14])
            cur = best_mk.get(mk)
            if cur is None or c.score > cur.score:
                best_mk[mk] = c
        return sorted(best_mk.values(), key=lambda x: (-x.score, x.metric_key))

    l1 = _resolve_list(l1_pre, win1)
    l2 = _resolve_list(l2_pre, win2)

    best_by_mk: dict[str, ModularCandidate] = {}
    for c in (*l1, *l2):
        cur = best_by_mk.get(c.metric_key)
        if cur is None or c.score > cur.score:
            best_by_mk[c.metric_key] = c

    admitted: list[str] = []
    seen: set[str] = set()
    p1 = p2 = 0
    taken1 = taken2 = 0
    while len(admitted) < cfg.max_candidates and (p1 < len(l1) or p2 < len(l2)):
        can1 = p1 < len(l1) and (taken1 < cfg.lane1_quota or p2 >= len(l2))
        can2 = p2 < len(l2) and (taken2 < cfg.lane2_quota or p1 >= len(l1))
        if not can1 and not can2:
            can1 = p1 < len(l1)
            can2 = p2 < len(l2)
        if can1 and (not can2 or l1[p1].score >= l2[p2].score):
            cand = l1[p1]
            p1 += 1
            if cand.metric_key not in seen:
                seen.add(cand.metric_key)
                admitted.append(cand.metric_key)
                taken1 += 1
        elif can2:
            cand = l2[p2]
            p2 += 1
            if cand.metric_key not in seen:
                seen.add(cand.metric_key)
                admitted.append(cand.metric_key)
                taken2 += 1

    merged = [best_by_mk[mk] for mk in admitted]
    merged.sort(key=lambda x: (-x.score, x.metric_key))
    return merged[: cfg.max_candidates]


def finalize_batch_candidates(
    raw_batches: Sequence[Sequence[ModularCandidate]],
    cfg: ModularNPConfig,
    *,
    workers: int = 4,
) -> list[list[ModularCandidate]]:
    """Batch-resolve exact tautomer-canonical ``metric_key``s in parallel across CPU processes
    (bypassing RDKit's GIL during ``TautomerEnumerator`` and checking ``MetricKeys`` cache first),
    then apply exact P2-3 lane-quota + max-score deduplication per query."""
    need_smis: list[str] = []
    seen_s: set[str] = set()
    for batch in raw_batches:
        for c in batch:
            if not c.metric_key and c.smiles not in seen_s:
                seen_s.add(c.smiles)
                need_smis.append(c.smiles)

    smi_to_mk: dict[str, str] = {}
    if need_smis:
        # 1. Zero-RDKit lookup in shared MetricKeys cache
        smi_to_mk.update(_lookup_held_metric_keys(pl.Series("smiles", need_smis, dtype=pl.String)))
        missing = [s for s in need_smis if s not in smi_to_mk]
        # 2. Parallel process pool for remaining novel structures
        if missing:
            if workers > 1 and len(missing) >= 64:
                chunk_sz = max(32, (len(missing) + workers * 4 - 1) // (workers * 4))
                chunks = [missing[i : i + chunk_sz] for i in range(0, len(missing), chunk_sz)]
                mp_ctx = multiprocessing.get_context("forkserver")
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
                    for pairs in ex.map(_resolve_metric_key_chunk, chunks):
                        for s, mk in pairs:
                            if mk:
                                smi_to_mk[s] = mk
            else:
                for s in missing:
                    mk = _cached_metric_key(s)
                    if mk:
                        smi_to_mk[s] = mk

    final_cfg = replace(cfg, resolve_output_metric_key=True)
    out: list[list[ModularCandidate]] = []
    for batch in raw_batches:
        l1: list[ModularCandidate] = []
        l2: list[ModularCandidate] = []
        for c in batch:
            mk = c.metric_key or smi_to_mk.get(c.smiles, "")
            if not mk:
                continue
            rc = c if c.metric_key == mk else replace(c, metric_key=mk, ik14=mk[:14])
            if rc.lane.startswith("lane1"):
                l1.append(rc)
            else:
                l2.append(rc)
        out.append(_merge_lane_candidates(l1, l2, final_cfg))
    return out


def assemble_query(
    scans: Sequence[QueryScan],
    target_formulas: Sequence[tuple[str, float]],
    index: ModularNPIndex,
    *,
    exclude_ik14s: set[str] | None = None,
    exclude_formulas: frozenset[str] | None = None,
    cfg: ModularNPConfig | None = None,
    query_donor_embs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ret_elec_hits: Sequence[tuple[str, float]] | None = None,
    ret_nuc_hits: Sequence[tuple[str, float]] | None = None,
) -> list[ModularCandidate]:
    """Assemble up to ``cfg.max_candidates`` (default ``<= 32``) unique exact-formula proposals
    for a single query by combining Lane 1 (biosynthetic tailoring) and Lane 2 (two-donor
    amide/ester/acetal conjugates), optionally guided by the cross-modal
    ``ConjugateDonorRetriever`` (``query_donor_embs = (z_whole, z_elec, z_nuc)`` +
    ``index.donor_bank``)."""
    if cfg is None:
        cfg = ModularNPConfig()
    excl = exclude_ik14s if exclude_ik14s is not None else set()
    if not scans or not target_formulas:
        return []

    valid_targets: list[tuple[str, float]] = []
    p0 = float(target_formulas[0][1]) if target_formulas else 0.0
    for idx_f, (fm, prob) in enumerate(target_formulas[: cfg.max_formulas]):
        if idx_f > 0 and (p0 >= cfg.confident_top1_prob or prob < cfg.min_formula_prob):
            continue
        if formula_to_vec(fm) is not None:
            valid_targets.append((fm, float(max(prob, 1e-4))))
    if not valid_targets:
        return []

    pols_present = sorted({s.polarity for s in scans})
    merged_by_pol: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        p: _merge_query_scans(scans, p) for p in pols_present
    }
    primary_pol = 1 if (1 in merged_by_pol and len(merged_by_pol[1][0]) > 0) else pols_present[0]
    q_mz, q_rel, q_sw = merged_by_pol[primary_pol]
    max_t_mass = max(float(formula_mass(parse_formula(fm) or {})) for fm, _ in valid_targets)

    # Single shared vectorized sub-spectrum retrieval across all formula targets (< 3 ms)
    subspec_hits: list[tuple[int, float]] = []
    if index.spectral_index is not None and len(q_mz) > 0:
        subspec_hits = index.spectral_index.retrieve_subspectrum_donors(
            q_mz,
            q_rel,
            primary_pol,
            max_donor_mass=max_t_mass - 10.0,
            exclude_ik14s=excl,
            global_exclude_keys=index._global_exclude_keys,
            top_k=cfg.top_subspec_donors,
        )

    # Cross-modal Conjugate-MS2 -> Free-Donor retrieval (shared across all candidate formulas!)
    z_elec = query_donor_embs[1] if query_donor_embs is not None else None
    z_nuc = query_donor_embs[2] if query_donor_embs is not None else None
    resolved_ret_elec: Sequence[tuple[str, float]] = ret_elec_hits or ()
    resolved_ret_nuc: Sequence[tuple[str, float]] = ret_nuc_hits or ()
    if index.donor_bank is not None and z_elec is not None and z_nuc is not None:
        if ret_nuc_hits is None:
            resolved_ret_nuc = index.donor_bank.retrieve_top_k(
                z_nuc,
                max_mass=max_t_mass - 10.0,
                exclude_keys=excl,
                global_exclude_keys=index._global_exclude_keys,
                top_k=cfg.top_retriever_donors,
            )
        if ret_elec_hits is None:
            resolved_ret_elec = index.donor_bank.retrieve_top_k(
                z_elec,
                max_mass=max_t_mass - 10.0,
                exclude_keys=excl,
                global_exclude_keys=index._global_exclude_keys,
                top_k=cfg.top_retriever_donors,
            )

    l1_all: list[ModularCandidate] = []
    l2_all: list[ModularCandidate] = []
    for fm, prob in valid_targets:
        l1_all.extend(
            assemble_lane1_tailoring(
                scans,
                fm,
                prob,
                index,
                exclude_ik14s=excl,
                exclude_formulas=exclude_formulas,
                subspec_hits=subspec_hits,
                q_mz_sorted=q_mz,
                q_sw_sorted=q_sw,
                primary_pol=primary_pol,
                cfg=cfg,
                ret_nuc_hits=resolved_ret_nuc,
                z_nuc=z_nuc,
            )
        )
        l2_all.extend(
            assemble_lane2_conjugates(
                scans,
                fm,
                prob,
                index,
                exclude_ik14s=excl,
                exclude_formulas=exclude_formulas,
                subspec_hits=subspec_hits,
                merged_by_pol=merged_by_pol,
                primary_pol=primary_pol,
                cfg=cfg,
                ret_elec_hits=resolved_ret_elec,
                ret_nuc_hits=resolved_ret_nuc,
                z_elec=z_elec,
                z_nuc=z_nuc,
            )
        )

    return _merge_lane_candidates(l1_all, l2_all, cfg)
