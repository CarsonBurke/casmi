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
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import ELEMENTS, MONOISOTOPIC, formula_mass, hill, metric_key, parse_formula

RDLogger.DisableLog("rdApp.*")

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


def _block_template(block: TailoringBlock) -> tuple[Chem.Mol, int]:
    """Return ``(mol_without_dummy, attach_atom_idx)`` cached per block."""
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
) -> list[tuple[str, str, float]]:
    """Enumerate 1-step or 2-step tailored products matching ``target_formula`` exactly.

    Returns list of ``(canonical_smiles, metric_key_str, site_priority)``.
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
    seen_mk: set[str] = set()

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
            mk = _cached_metric_key(smi)
            if not mk or mk in seen_mk:
                continue
            seen_mk.add(mk)
            results.append((smi, mk, prio))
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
            mk = _cached_metric_key(smi)
            if not mk or mk in seen_mk:
                continue
            seen_mk.add(mk)
            results.append((smi, mk, 0.5 * (p0 + p1)))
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
    seen_mk: set[str] = set()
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
            mk = _cached_metric_key(smi)
            if not mk or mk in seen_mk:
                continue
            seen_mk.add(mk)
            results.append((smi, mk, 0.5 * (ep + np_prio)))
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

    Uses vectorized numpy accumulation (``np.add.at``) for ``< 3 ms / query`` CPU sub-spectrum
    retrieval across 380k donors, plus vectorized exact direct & shifted (modified) cosine scoring.
    """

    def __init__(
        self,
        donor_ik14: list[str],
        donor_mass: np.ndarray,
        cc_off: np.ndarray,
        cc_mz: np.ndarray,
        cc_w: np.ndarray,
        *,
        top_k_index: int = 16,
    ) -> None:
        self.donor_ik14 = donor_ik14
        self.donor_mass = np.asarray(donor_mass, dtype=np.float64)
        self.cc_off = np.asarray(cc_off, dtype=np.int64)
        self.cc_mz = np.asarray(cc_mz, dtype=np.float32)
        self.cc_w = np.asarray(cc_w, dtype=np.float32)
        self.ik14_to_didx: dict[str, int] = {}
        for i, ik in enumerate(donor_ik14):
            if ik and ik not in self.ik14_to_didx:
                self.ik14_to_didx[ik] = i

        self._inv: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._score_buf = np.zeros(len(donor_ik14), dtype=np.float32)
        self._build_inverted(top_k_index=top_k_index)

    def _merged_donor_peaks(self, didx: int, polarity: int) -> tuple[np.ndarray, np.ndarray]:
        """Return merged (mz, l2_norm_sqrt_w) for donor ``didx`` in ``polarity`` (+1 or -1)."""
        c_start = 0 if polarity >= 0 else 2
        mzs = []
        ws = []
        for c in (c_start, c_start + 1):
            slot = didx * 4 + c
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

        for pol, slots_c in ((1, (0, 1)), (-1, (2, 3))):
            d_ids_parts: list[np.ndarray] = []
            bins_parts: list[np.ndarray] = []
            ws_parts: list[np.ndarray] = []
            for c in slots_c:
                s_idx = np.arange(n_donors, dtype=np.int64) * 4 + c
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
        exclude_ik14s: set[str],
        top_k: int = 64,
        max_peaks_q: int = 36,
    ) -> list[tuple[int, float]]:
        """Vectorized sparse inverted-index retrieval (< 3 ms / query on CPU)."""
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

        buf = self._score_buf
        touched_slices: list[np.ndarray] = []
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
        buf[cand_d] = 0.0  # Clean reset for next query!

        # Vectorized mass & score threshold filter
        keep = (cand_sc >= 0.03) & (self.donor_mass[cand_d] <= max_donor_mass)
        cand_d = cand_d[keep]
        cand_sc = cand_sc[keep]
        if len(cand_d) == 0:
            return []

        # Partial top-K selection before Python exclude_ik14s filter
        k_pre = min(len(cand_d), top_k + len(exclude_ik14s) + 16)
        if len(cand_d) > k_pre:
            top_idx = np.argpartition(cand_sc, -k_pre)[-k_pre:]
            cand_d = cand_d[top_idx]
            cand_sc = cand_sc[top_idx]
        ord_idx = np.argsort(-cand_sc)
        out: list[tuple[int, float]] = []
        for i in ord_idx.tolist():
            di = int(cand_d[i])
            if self.donor_ik14[di] in exclude_ik14s:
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
    role_mask: int = -1
    e_site_hint: int | None = None
    n_site_hint: int | None = None
    is_hydro_part: bool = False
    only_parent_ik14: str | None = None


class ModularNPIndex:
    """Indexed open core & building-block store for Lane 1 and Lane 2 assembly."""

    def __init__(
        self,
        records: Sequence[DonorRecord],
        spectral_index: SpectralDonorIndex | None = None,
        *,
        max_per_formula: int = 96,
    ) -> None:
        self.spectral_index = spectral_index
        self.by_formula: dict[str, list[DonorRecord]] = defaultdict(list)
        self.by_ik14: dict[str, DonorRecord] = {}
        self._role_cache: dict[str, int] = {}

        dedup: dict[str, DonorRecord] = {}
        for r in records:
            cur = dedup.get(r.ik14)
            if cur is None or (cur.is_hydro_part and not r.is_hydro_part) or (
                cur.is_hydro_part == r.is_hydro_part and r.prior > cur.prior
            ):
                dedup[r.ik14] = r

        for r in dedup.values():
            self.by_ik14[r.ik14] = r
            self.by_formula[r.formula].append(r)

        all_kept: list[DonorRecord] = []
        for fm, lst in list(self.by_formula.items()):
            lst.sort(key=lambda x: (-x.prior, x.ik14))
            kept = lst[:max_per_formula]
            self.by_formula[fm] = kept
            all_kept.extend(kept)

        all_kept.sort(key=lambda x: x.mass)
        self.mass_sorted_records: list[DonorRecord] = all_kept
        self.mass_sorted_vals: np.ndarray = np.asarray([r.mass for r in all_kept], dtype=np.float64)

    def get_role_mask(self, rec: DonorRecord) -> int:
        if rec.role_mask >= 0:
            return rec.role_mask
        cached = self._role_cache.get(rec.ik14)
        if cached is not None:
            return cached
        mol = Chem.MolFromSmiles(rec.smiles)
        mask = compute_role_mask(mol) if mol is not None else 0
        self._role_cache[rec.ik14] = mask
        return mask

    def lookup_formula(
        self,
        formula: str,
        *,
        exclude_ik14s: set[str],
        limit: int = 24,
    ) -> list[DonorRecord]:
        out: list[DonorRecord] = []
        for r in self.by_formula.get(formula, ()):
            if r.ik14 in exclude_ik14s:
                continue
            if r.only_parent_ik14 is not None and r.only_parent_ik14 in exclude_ik14s:
                continue
            out.append(r)
            if len(out) >= limit:
                break
        return out

    def lookup_mass_window(
        self,
        target_mass: float,
        *,
        ppm: float = 15.0,
        min_da: float = 0.008,
        exclude_ik14s: set[str],
        limit: int = 24,
    ) -> list[DonorRecord]:
        if len(self.mass_sorted_vals) == 0 or target_mass < 30.0:
            return []
        tol = max(min_da, target_mass * ppm * 1e-6)
        lo = int(np.searchsorted(self.mass_sorted_vals, target_mass - tol, side="left"))
        hi = int(np.searchsorted(self.mass_sorted_vals, target_mass + tol, side="right"))
        if hi <= lo:
            return []
        cands = [
            r
            for r in self.mass_sorted_records[lo:hi]
            if r.ik14 not in exclude_ik14s
            and (r.only_parent_ik14 is None or r.only_parent_ik14 not in exclude_ik14s)
        ]
        cands.sort(key=lambda r: -r.prior)
        return cands[:limit]

    @classmethod
    def load_default(
        cls,
        data_dir: Path | str = Path("data"),
        *,
        min_pc_lit: int = 2,
        include_hydro_parts: bool = True,
        max_per_formula: int = 96,
        global_exclude_ik14s: set[str] | None = None,
    ) -> ModularNPIndex:
        """Load open curated DB (COCONUT|LOTUS|pc_literature>=min_pc_lit, ZERO pc_sids)
        + strictly V4-clean ``library_open_v2`` donor store (379,638 keys + peak CSR)
        + optional V4-clean hydrolyzed building-block parts."""
        data_path = Path(data_dir)
        excl = global_exclude_ik14s or set()
        records: list[DonorRecord] = []

        dstore = data_path / "cache/specgen_v4_donor_store_v4clean"
        lib_st_path = data_path / "library_open_v2/structures.parquet"
        spec_index: SpectralDonorIndex | None = None
        v4_ik14s: set[str] = set()
        v4_smiles_set: set[str] = set()

        if dstore.is_dir() and lib_st_path.is_file():
            dk = pl.read_parquet(dstore / "donor_keys.parquet", columns=["donor_idx", "key", "mass"]).sort(
                "donor_idx"
            )
            lib_st = pl.read_parquet(
                lib_st_path, columns=["key", "smiles", "formula", "mass", "n_spectra"]
            ).unique("key", keep="first")
            joined = dk.join(lib_st, on="key", how="left", suffix="_lib")
            donor_ik14_list = [str(k)[:14] for k in joined["key"].to_list()]
            v4_ik14s = set(donor_ik14_list)

            cc_off = np.load(dstore / "donor_cc_off.npy", mmap_mode="r")
            cc_mz = np.load(dstore / "donor_cc_mz.npy", mmap_mode="r")
            cc_w = np.load(dstore / "donor_cc_w.npy", mmap_mode="r")
            d_mass = np.load(dstore / "donor_mass.npy", mmap_mode="r")
            spec_index = SpectralDonorIndex(
                donor_ik14=donor_ik14_list,
                donor_mass=d_mass,
                cc_off=cc_off,
                cc_mz=cc_mz,
                cc_w=cc_w,
            )

            for r in joined.iter_rows(named=True):
                smi = r["smiles"]
                fm = r["formula"]
                if not smi or not fm:
                    continue
                ik = str(r["key"])[:14]
                if ik in excl:
                    continue
                v4_smiles_set.add(smi)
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
                    )
                )

        db_path = data_path / "db/structures.parquet"
        db_np_smiles_set: set[str] = set()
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
            for r in db_df.iter_rows(named=True):
                ik = str(r["ik14"])
                if not ik or ik in excl:
                    continue
                smi = r["smiles"]
                fm = r["formula"]
                if not smi or not fm:
                    continue
                is_np = bool(r["in_coconut"] or r["in_lotus"])
                if is_np:
                    db_np_smiles_set.add(smi)
                fv = formula_to_vec(fm)
                if fv is None:
                    continue
                lit = float(r["pc_literature"] or 0)
                syn = float(r["pc_synonyms"] or 0)
                org = float(r["coconut_organisms"] or 0) + float(r["lotus_organisms"] or 0)
                npl = float(r["np_likeness"] or 0.0)
                in_lib = ik in v4_ik14s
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
                    )
                )

        if include_hydro_parts:
            hyd_dir = data_path / "cache/rdkit-2026.03.3/hydrolysis_11c0c43a7547"
            hyd_files = sorted(hyd_dir.glob("*.parquet")) if hyd_dir.is_dir() else []
            if hyd_files:
                allowed_parents = v4_smiles_set | db_np_smiles_set
                hyd = pl.read_parquet(hyd_files[0]).filter(
                    (pl.col("kind").list.len() > 0) & pl.col("smiles").is_in(list(allowed_parents))
                )
                e_counts = (
                    hyd.select(pl.col("e_smiles").explode().alias("psmi"))
                    .drop_nulls()
                    .group_by("psmi")
                    .len()
                    .filter(pl.col("len") >= 2)
                )
                n_counts = (
                    hyd.select(pl.col("n_smiles").explode().alias("psmi"))
                    .drop_nulls()
                    .group_by("psmi")
                    .len()
                    .filter(pl.col("len") >= 2)
                )
                existing_smiles = {r.smiles for r in records}
                top_parts = (
                    pl.concat([e_counts, n_counts])
                    .group_by("psmi")
                    .agg(pl.col("len").sum().alias("freq"))
                    .filter(~pl.col("psmi").is_in(list(existing_smiles)))
                    .sort("freq", descending=True)
                    .head(20000)
                )
                for psmi, freq in top_parts.iter_rows():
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
                    mass = float(ExactMolWt(mol))
                    if mass < 32.0 or mass > 850.0:
                        continue
                    records.append(
                        DonorRecord(
                            ik14=ik,
                            smiles=psmi,
                            formula=fm,
                            formula_vec=fv,
                            mass=mass,
                            prior=0.65 + 0.22 * math.log1p(float(freq)),
                            in_lib=False,
                            is_np=True,
                            is_hydro_part=True,
                        )
                    )

        return cls(records, spectral_index=spec_index, max_per_formula=max_per_formula)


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
    top_cleavage_peaks: int = 24
    max_formulas: int = 3
    min_formula_prob: float = 0.08
    confident_top1_prob: float = 0.85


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
    subspec_hits: list[tuple[int, float]],
    q_mz_sorted: np.ndarray,
    q_sw_sorted: np.ndarray,
    primary_pol: int,
    cfg: ModularNPConfig,
) -> list[ModularCandidate]:
    """Lane 1: Neutral-Loss Ladder + Sub-Spectrum Analog Core Lookup + Site-Constrained Tailoring."""
    t_vec = formula_to_vec(target_formula)
    if t_vec is None:
        return []
    t_mass = float(formula_mass(parse_formula(target_formula) or {}))

    nl_evidence = _detect_nl_ladders(scans, t_mass, cfg)
    spec_idx = index.spectral_index

    scored_plans: list[tuple[DonorRecord, tuple[TailoringBlock, ...], float, str, bool]] = []
    seen_plan: set[tuple[str, tuple[str, ...]]] = set()

    # Path 1A: Sub-spectrum library analog directly matches T - delta(1 or 2 tailoring blocks)
    if spec_idx is not None and subspec_hits:
        for didx, sub_sc in subspec_hits:
            ik = spec_idx.donor_ik14[didx]
            if ik in exclude_ik14s:
                continue
            rec = index.by_ik14.get(ik)
            if rec is None or rec.is_hydro_part:
                continue
            diff = vec_sub(t_vec, rec.formula_vec)
            if diff is None:
                continue
            paths = _DELTA_TO_PATHS.get(diff)
            if not paths:
                continue
            cos_d, cos_s = spec_idx.score_donor_cosine(
                ik, q_mz_sorted, q_sw_sorted, primary_pol, mass_shift=t_mass - rec.mass
            )
            for blk_tuple in paths[:2]:
                pnames = tuple(b.name for b in blk_tuple)
                if (ik, pnames) in seen_plan:
                    continue
                seen_plan.add((ik, pnames))
                nl_sc, c_flag = nl_evidence.get(pnames, (0.0, False))
                total_sc = (
                    3.2 * (cos_d + 0.85 * cos_s)
                    + 1.3 * sub_sc
                    + 0.80 * nl_sc
                    + 0.30 * rec.prior
                    + 0.5 * math.log(max(formula_prob, 1e-4))
                )
                scored_plans.append((rec, blk_tuple, total_sc, "lane1_analog", c_flag))

    # Path 1B: Observed neutral-loss ladders -> core formula lookup in open DB + library
    ranked_nl = sorted(nl_evidence.items(), key=lambda x: -x[1][0])[:16]
    for pnames, (nl_sc, c_flag) in ranked_nl:
        blks = tuple(BLOCK_BY_NAME[n] for n in pnames)
        delta_v = blks[0].delta_vec if len(blks) == 1 else vec_add(blks[0].delta_vec, blks[1].delta_vec)
        core_vec = vec_sub(t_vec, delta_v)
        if core_vec is None:
            continue
        core_formula = vec_to_hill(core_vec)
        if core_formula is None:
            continue
        cores = index.lookup_formula(core_formula, exclude_ik14s=exclude_ik14s, limit=24)
        if not cores:
            continue
        path_scored: list[tuple[DonorRecord, float]] = []
        for rec in cores:
            if rec.is_hydro_part or rec.mass < 90.0:
                continue
            if (rec.ik14, pnames) in seen_plan:
                continue
            cos_d = cos_s = 0.0
            if spec_idx is not None and rec.in_lib:
                cos_d, cos_s = spec_idx.score_donor_cosine(
                    rec.ik14, q_mz_sorted, q_sw_sorted, primary_pol, mass_shift=t_mass - rec.mass
                )
            total_sc = (
                3.0 * (cos_d + 0.85 * cos_s)
                + 0.85 * nl_sc
                + 0.38 * rec.prior
                + 0.5 * math.log(max(formula_prob, 1e-4))
            )
            path_scored.append((rec, total_sc))
        path_scored.sort(key=lambda x: -x[1])
        # Soft-cap per NL path so one noisy loss cannot crowd out other ladders
        for rec, total_sc in path_scored[: cfg.max_cores_per_nl_path]:
            seen_plan.add((rec.ik14, pnames))
            scored_plans.append((rec, blks, total_sc, "lane1_nl", c_flag))

    scored_plans.sort(key=lambda x: -x[2])

    out: list[ModularCandidate] = []
    seen_mk: set[str] = set()
    for rec, blks, plan_sc, lane_lbl, c_flag in scored_plans[:24]:
        cap = cfg.max_sites_per_core_1step if len(blks) == 1 else cfg.max_sites_per_core_2step
        prods = enumerate_tailoring_products(
            rec.smiles,
            blks,
            target_formula,
            allow_c_glycoside=c_flag,
            max_products=cap,
        )
        pstr = "+".join(b.name for b in blks)
        for smi, mk, sprio in prods:
            if mk in seen_mk:
                continue
            seen_mk.add(mk)
            out.append(
                ModularCandidate(
                    smiles=smi,
                    metric_key=mk,
                    ik14=mk[:14],
                    formula=target_formula,
                    score=plan_sc + 0.25 * sprio,
                    lane=lane_lbl,
                    detail=f"core={rec.ik14}({rec.formula})+{pstr}",
                )
            )
            if len(out) >= cfg.max_candidates:
                return out
    return out


def _cleavage_evidence_score(
    scans_sorted: Sequence[tuple[np.ndarray, np.ndarray, float, int]],
    target_mass: float,
    piece_mass: float,
    cfg: ModularNPConfig,
) -> float:
    """Measure MS2 cleavage ion or neutral-loss support for a hydrolyzed donor of mass ``piece_mass``."""
    best = 0.0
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
            r = _match_peak_rel(mz, rel, tmz, cfg.nl_ppm, cfg.nl_min_da)
            if r >= cfg.min_rel_peak:
                sc = w * (0.8 + 1.5 * math.sqrt(r))
                if sc > best:
                    best = sc
    return best


def assemble_lane2_conjugates(
    scans: Sequence[QueryScan],
    target_formula: str,
    formula_prob: float,
    index: ModularNPIndex,
    *,
    exclude_ik14s: set[str],
    subspec_hits: list[tuple[int, float]],
    merged_by_pol: Mapping[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    primary_pol: int,
    cfg: ModularNPConfig,
) -> list[ModularCandidate]:
    """Lane 2: Two-Donor Complementary Piece Completion for Amide / Ester / Acetal Conjugates."""
    t_vec = formula_to_vec(target_formula)
    if t_vec is None:
        return []
    t_plus_h2o = vec_add(t_vec, _H2O_VEC)
    t_mass = float(formula_mass(parse_formula(target_formula) or {}))
    spec_idx = index.spectral_index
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

    anchor_scores: dict[str, tuple[DonorRecord, float, str]] = {}

    def _add_anchor(rec: DonorRecord, sc: float, src: str) -> None:
        if rec.ik14 in exclude_ik14s or rec.mass < 32.0 or rec.mass >= t_mass - 25.0:
            return
        cur = anchor_scores.get(rec.ik14)
        if cur is None or sc > cur[1]:
            anchor_scores[rec.ik14] = (rec, sc, src)

    # Path 2A: Sub-spectrum matching V4-clean library donors A
    if spec_idx is not None and subspec_hits:
        for didx, sub_sc in subspec_hits:
            ik = spec_idx.donor_ik14[didx]
            rec = index.by_ik14.get(ik)
            if rec is None or vec_sub(t_plus_h2o, rec.formula_vec) is None:
                continue
            cos_d, cos_s = spec_idx.score_donor_cosine(
                ik, q_mz_p, q_sw_p, primary_pol, mass_shift=t_mass - rec.mass
            )
            _add_anchor(rec, 2.8 * (cos_d + 0.6 * cos_s) + 1.2 * sub_sc, "lane2_analog")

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
                    hm, ppm=cfg.nl_ppm, min_da=cfg.nl_min_da, exclude_ik14s=exclude_ik14s, limit=8
                )
                for rec in hits_m:
                    if vec_sub(t_plus_h2o, rec.formula_vec) is None:
                        continue
                    sc_peak = hw * (0.75 + 1.35 * math.sqrt(pr))
                    _add_anchor(rec, sc_peak, "lane2_cleavage")

    if not anchor_scores:
        return []

    top_anchors = sorted(anchor_scores.values(), key=lambda x: -(x[1] + 0.28 * x[0].prior))[:36]

    pair_plans: list[tuple[DonorRecord, DonorRecord, str, float, str]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    cleave_cache: dict[str, float] = {}

    def _cleave_cached(rec: DonorRecord) -> float:
        v = cleave_cache.get(rec.ik14)
        if v is None:
            v = _cleavage_evidence_score(scans_sorted, t_mass, rec.mass, cfg)
            cleave_cache[rec.ik14] = v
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
        b_cands = index.lookup_formula(b_formula, exclude_ik14s=exclude_ik14s, limit=16)
        if not b_cands:
            continue
        cl_a = _cleave_cached(rec_a)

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

            cos_b = 0.0
            if spec_idx is not None and rec_b.in_lib:
                cd_b, cs_b = spec_idx.score_donor_cosine(
                    rec_b.ik14, q_mz_p, q_sw_p, primary_pol, mass_shift=t_mass - rec_b.mass
                )
                cos_b = cd_b + 0.6 * cs_b
            cl_b = _cleave_cached(rec_b)
            comp_bonus = 1.35 if (cl_a > 0.0 and cl_b > 0.0) else (0.80 if (cos_b > 0.10 and sc_a > 0.25) else 0.0)
            pair_base = (
                sc_a
                + 2.2 * cos_b
                + 0.45 * cl_a
                + 0.75 * cl_b
                + comp_bonus
                + 0.25 * (rec_a.prior + rec_b.prior)
                + 0.5 * math.log(max(formula_prob, 1e-4))
            )

            for e_rec, n_rec, bkind, kbonus in couplings:
                pkey = (e_rec.ik14, n_rec.ik14, bkind)
                if pkey in seen_pairs:
                    continue
                seen_pairs.add(pkey)
                pair_plans.append((e_rec, n_rec, bkind, pair_base + kbonus, src_a))

    pair_plans.sort(key=lambda x: -x[3])

    out: list[ModularCandidate] = []
    seen_mk: set[str] = set()
    for e_rec, n_rec, bkind, p_sc, lane_src in pair_plans[:24]:
        prods = couple_donors(
            e_rec.smiles,
            n_rec.smiles,
            bkind,
            target_formula,
            e_site_hint=e_rec.e_site_hint,
            n_site_hint=n_rec.n_site_hint,
            max_products=cfg.max_sites_per_pair,
        )
        for smi, mk, sprio in prods:
            if mk in seen_mk:
                continue
            seen_mk.add(mk)
            out.append(
                ModularCandidate(
                    smiles=smi,
                    metric_key=mk,
                    ik14=mk[:14],
                    formula=target_formula,
                    score=p_sc + 0.20 * sprio,
                    lane=lane_src,
                    detail=f"{bkind}:{e_rec.ik14}({e_rec.formula})+{n_rec.ik14}({n_rec.formula})",
                )
            )
            if len(out) >= cfg.max_candidates:
                return out
    return out


def assemble_query(
    scans: Sequence[QueryScan],
    target_formulas: Sequence[tuple[str, float]],
    index: ModularNPIndex,
    *,
    exclude_ik14s: set[str] | None = None,
    cfg: ModularNPConfig | None = None,
) -> list[ModularCandidate]:
    """Assemble up to ``cfg.max_candidates`` (default ``<= 32``) unique exact-formula proposals
    for a single query by combining Lane 1 (biosynthetic tailoring) and Lane 2 (two-donor
    amide/ester/acetal conjugates)."""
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
            top_k=cfg.top_subspec_donors,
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
                subspec_hits=subspec_hits,
                q_mz_sorted=q_mz,
                q_sw_sorted=q_sw,
                primary_pol=primary_pol,
                cfg=cfg,
            )
        )
        l2_all.extend(
            assemble_lane2_conjugates(
                scans,
                fm,
                prob,
                index,
                exclude_ik14s=excl,
                subspec_hits=subspec_hits,
                merged_by_pol=merged_by_pol,
                primary_pol=primary_pol,
                cfg=cfg,
            )
        )

    def _dedup_sort(cands: list[ModularCandidate]) -> list[ModularCandidate]:
        best: dict[str, ModularCandidate] = {}
        for c in cands:
            cur = best.get(c.metric_key)
            if cur is None or c.score > cur.score:
                best[c.metric_key] = c
        return sorted(best.values(), key=lambda x: (-x.score, x.metric_key))

    l1 = _dedup_sort(l1_all)
    l2 = _dedup_sort(l2_all)

    merged: list[ModularCandidate] = []
    seen: set[str] = set()
    p1 = p2 = 0
    taken1 = taken2 = 0
    while len(merged) < cfg.max_candidates and (p1 < len(l1) or p2 < len(l2)):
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
                merged.append(cand)
                taken1 += 1
        elif can2:
            cand = l2[p2]
            p2 += 1
            if cand.metric_key not in seen:
                seen.add(cand.metric_key)
                merged.append(cand)
                taken2 += 1

    merged.sort(key=lambda x: (-x.score, x.metric_key))
    return merged[: cfg.max_candidates]
