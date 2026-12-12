"""Spectrum-Guided Formula-Partitioned BRICS 2-/3-Synthon Assembler (`brics_synthon_c3`).

Pure-CPU, zero-GPU-contention modular natural-product assembler targeting genuine DB-absent
NPs (especially heavy >=500/550 Da modular moiety swaps: acyl, glycoside, prenyl, alkaloid,
peptide, and ester/ether block swaps).

Core design:
  1. Compact formula-partitioned BRICS synthon index (`BRICSSynthonIndex`) built strictly
     from V4+H2-clean COCONUT+LOTUS NPs + V4+H2-clean `library_open_v2` structures (ZERO NIST,
     pinned SHA-256 H2 embargo mask `43df5992...`, strict LOKO truth exclusion).
  2. Exact additive radical/synthon formula arithmetic over dummy-labeled BRICS fragments
     (`F_product == F_core + F_comp` with zero off-by-one H ambiguity).
  3. Analog-derived 1-cut and 2-cut core extraction from top-8 `SpecAF3AnalogBank` real
     library analogs + top-8 `SpecAF3` Pass-1 DB candidates, with cross-seed consensus.
  4. O(1) hash lookup for 2-synthon (`core + comp`) AND fast bounded 3-synthon assembly:
       - `core + linker + cap` (1-attachment core + frequent 2-attachment linker + O(1) cap)
       - `2-attach-core + cap1 + cap2` (2-attachment core + frequent cap1 + O(1) cap2)
  5. Spectrum-guided scoring using MS/MS fragment peaks and neutral losses (O(log N) binary
     search on sorted peak/NL arrays), analog similarity/consensus, core retention fraction,
     and corpus synthon log-frequency.
  6. Fast direct `Chem.CombineMols` + bond formation (avoiding `BRICSBuild` overhead),
     fail-closed exact `target_formula` verification (100% conservation), and `metric_key`
     deduplication.
"""

from __future__ import annotations

import bisect
import hashlib
import math
import pickle
import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, rdFingerprintGenerator

from casmi.chem import metric_key_mol

RDLogger.DisableLog("rdApp.*")
_MORGAN2_2048_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

PINNED_H2_EMBARGO_MASK_SHA256: str = (
    "43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70"
)
INDEX_FORMAT_VERSION: str = "casmi_brics_synthon_index_v1"

# Ordered element tuple for exact, hashable, additive formula arithmetic
SYNTHON_ELEMENTS: tuple[str, ...] = (
    "C",
    "H",
    "N",
    "O",
    "P",
    "S",
    "F",
    "Cl",
    "Br",
    "I",
    "Si",
    "B",
    "Se",
)
_ELEM_TO_IDX: dict[str, int] = {e: i for i, e in enumerate(SYNTHON_ELEMENTS)}
_Z_TO_IDX: dict[int, int] = {
    6: 0,   # C
    1: 1,   # H
    7: 2,   # N
    8: 3,   # O
    15: 4,  # P
    16: 5,  # S
    9: 6,   # F
    17: 7,  # Cl
    35: 8,  # Br
    53: 9,  # I
    14: 10, # Si
    5: 11,  # B
    34: 12, # Se
}
# Monoisotopic atomic masses aligned with SYNTHON_ELEMENTS
_ELEM_MASS: tuple[float, ...] = (
    12.0000000,   # C
    1.007825032,  # H
    14.003074005, # N
    15.994914620, # O
    30.973761998, # P
    31.972071174, # S
    18.998403163, # F
    34.968852682, # Cl
    78.9183376,   # Br
    126.9044719,  # I
    27.976926535, # Si
    11.00930536,  # B
    79.9165218,   # Se
)
_N_ELEMS: int = len(SYNTHON_ELEMENTS)
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

PROTON_MASS: float = 1.007276466621
H2O_MASS: float = 18.010564684
CO_MASS: float = 27.994914620
NH3_MASS: float = 17.026549101

FormulaTuple = tuple[int, ...]


def _build_brics_compat() -> tuple[
    dict[int, tuple[tuple[int, Chem.BondType], ...]],
    dict[tuple[int, int], Chem.BondType],
]:
    """Derive exact BRICS attachment compatibility pairs directly from RDKit `BRICS.reactionDefs`."""
    pair_bond: dict[tuple[int, int], Chem.BondType] = {}
    for group in BRICS.reactionDefs:
        for a_raw, b_raw, bsym in group:
            ta = int("".join(ch for ch in a_raw if ch.isdigit()))
            tb = int("".join(ch for ch in b_raw if ch.isdigit()))
            btype = Chem.BondType.DOUBLE if bsym == "=" else Chem.BondType.SINGLE
            pair_bond[(ta, tb)] = btype
            pair_bond[(tb, ta)] = btype

    compat_map: dict[int, list[tuple[int, Chem.BondType]]] = defaultdict(list)
    for (ta, tb), btype in sorted(pair_bond.items()):
        compat_map[ta].append((tb, btype))
    return {k: tuple(v) for k, v in compat_map.items()}, pair_bond


BRICS_COMPAT, BRICS_PAIR_BOND = _build_brics_compat()


def parse_formula_tuple(formula: str) -> FormulaTuple | None:
    """Parse a Hill-order or standard chemical formula into an exact `FormulaTuple`."""
    if not formula:
        return None
    s = formula.strip()
    if not s:
        return None
    counts = [0] * _N_ELEMS
    pos = 0
    for m in _FORMULA_RE.finditer(s):
        if m.start() != pos:
            return None
        pos = m.end()
        elem = m.group(1)
        idx = _ELEM_TO_IDX.get(elem)
        if idx is None:
            return None
        cnt = int(m.group(2)) if m.group(2) else 1
        counts[idx] += cnt
    if pos != len(s):
        return None
    return tuple(counts)


def formula_tuple_to_str(f: FormulaTuple) -> str:
    """Format a `FormulaTuple` back into canonical Hill notation."""
    parts: list[str] = []
    if f[0] > 0:
        parts.append(f"C{f[0]}" if f[0] > 1 else "C")
        if f[1] > 0:
            parts.append(f"H{f[1]}" if f[1] > 1 else "H")
        rest_indices = range(2, _N_ELEMS)
    else:
        rest_indices = range(1, _N_ELEMS)
    for i in sorted(rest_indices, key=lambda idx: SYNTHON_ELEMENTS[idx]):
        c = f[i]
        if c > 0:
            e = SYNTHON_ELEMENTS[i]
            parts.append(f"{e}{c}" if c > 1 else e)
    return "".join(parts)


def formula_exact_mass(f: FormulaTuple) -> float:
    """Compute exact monoisotopic mass of a `FormulaTuple`."""
    mass = 0.0
    for c, m in zip(f, _ELEM_MASS):
        if c:
            mass += c * m
    return mass


def formula_heavy_count(f: FormulaTuple) -> int:
    """Total non-hydrogen atom count of a `FormulaTuple`."""
    return f[0] + sum(f[2:])


def formula_sub(a: FormulaTuple, b: FormulaTuple) -> FormulaTuple | None:
    """Exact componentwise subtraction `a - b`; returns `None` if any element becomes negative."""
    out = [0] * _N_ELEMS
    for i in range(_N_ELEMS):
        d = a[i] - b[i]
        if d < 0:
            return None
        out[i] = d
    return tuple(out)


def formula_add(a: FormulaTuple, b: FormulaTuple) -> FormulaTuple:
    """Exact componentwise addition `a + b`."""
    return tuple(a[i] + b[i] for i in range(_N_ELEMS))


def mol_synthon_formula_tuple(mol: Chem.Mol) -> FormulaTuple | None:
    """Compute exact non-dummy formula tuple of a molecule or BRICS synthon.

    Counts all real atoms (`Z > 0`) and their total attached hydrogens (`GetTotalNumHs()`),
    ignoring dummy atoms (`Z == 0`). Because BRICS bond breaking preserves valence/H counts
    on the surviving real atoms, `F(product) == F(synthon_a) + F(synthon_b)` identically.
    """
    counts = [0] * _N_ELEMS
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z == 0:
            continue
        idx = _Z_TO_IDX.get(z)
        if idx is None:
            return None
        counts[idx] += 1
        if z != 1:
            counts[1] += atom.GetTotalNumHs()
    return tuple(counts)


def extract_dummy_types(mol: Chem.Mol) -> tuple[int, ...]:
    """Return sorted tuple of BRICS dummy isotope numbers (`Z == 0`) on a synthon mol."""
    types = [atom.GetIsotope() for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
    if not types or any(t <= 0 for t in types):
        return ()
    types.sort()
    return tuple(types)


def decompose_mol_brics_synthons(
    mol: Chem.Mol,
    *,
    include_1cut: bool = True,
    include_allcut: bool = True,
    max_heavy_mono: int = 40,
    max_heavy_linker: int = 32,
) -> tuple[
    dict[tuple[FormulaTuple, int, str], int],
    dict[tuple[FormulaTuple, int, int, str], int],
]:
    """Decompose one RDKit molecule into unique stereo-free BRICS 1-attachment synthons and 2-attachment linkers.

    Returns per-molecule deduplicated presence dicts (each unique synthon counts at most 1 per molecule):
      - mono_seen: `{(formula_tuple, brics_type, canon_smiles): 1}`
      - linker_seen: `{(formula_tuple, t_min, t_max, canon_smiles): 1}`
    """
    Chem.RemoveStereochemistry(mol)
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() > 0 and atom.GetIsotope() != 0:
            atom.SetIsotope(0)
    bonds = list(BRICS.FindBRICSBonds(mol))
    if not bonds:
        return {}, {}

    mono_seen: dict[tuple[FormulaTuple, int, str], int] = {}
    linker_seen: dict[tuple[FormulaTuple, int, int, str], int] = {}

    def _record_frag(frag: Chem.Mol) -> None:
        d_types = extract_dummy_types(frag)
        n_dum = len(d_types)
        if n_dum not in (1, 2):
            return
        ft = mol_synthon_formula_tuple(frag)
        if ft is None:
            return
        nh = formula_heavy_count(ft)
        if nh < 1:
            return
        if n_dum == 1:
            if nh > max_heavy_mono:
                return
            # Stereo already stripped via Chem.RemoveStereochemistry(mol);
            # isomericSmiles=True is required to preserve BRICS [n*] dummy isotopes!
            smi = Chem.MolToSmiles(frag, isomericSmiles=True)
            mono_seen[(ft, d_types[0], smi)] = 1
        elif n_dum == 2:
            if nh > max_heavy_linker:
                return
            smi = Chem.MolToSmiles(frag, isomericSmiles=True)
            linker_seen[(ft, d_types[0], d_types[1], smi)] = 1

    if include_1cut:
        for b in bonds:
            br = BRICS.BreakBRICSBonds(mol, bonds=[b])
            for frag in Chem.GetMolFrags(br, asMols=True, sanitizeFrags=False):
                _record_frag(frag)

    if include_allcut and len(bonds) >= 2:
        br = BRICS.BreakBRICSBonds(mol, bonds=bonds)
        for frag in Chem.GetMolFrags(br, asMols=True, sanitizeFrags=False):
            _record_frag(frag)

    return mono_seen, linker_seen


# ---------------------------------------------------------------------------
# Compact Formula-Partitioned Synthon Index
# ---------------------------------------------------------------------------

# Entry tuple: (synthon_smiles, frequency, exact_mass)
MonoEntry = tuple[str, int, float]
# Linker entry tuple: (formula_tuple, other_brics_type, linker_smiles, frequency, exact_mass)
LinkerByTypeEntry = tuple[FormulaTuple, int, str, int, float]
# Top cap entry tuple: (formula_tuple, cap_smiles, frequency, exact_mass)
CapByTypeEntry = tuple[FormulaTuple, str, int, float]


@dataclass
class BRICSSynthonIndex:
    """Compact formula-partitioned O(1) BRICS synthon index."""

    # (formula_tuple, brics_type) -> sorted list of (smiles, freq, exact_mass)
    mono_by_fb: dict[tuple[FormulaTuple, int], list[MonoEntry]]
    # t_attach -> top frequent 2-attachment linkers sorted by freq desc:
    #   (formula_tuple, t_other, smiles, freq, exact_mass)
    linkers_by_type: dict[int, list[LinkerByTypeEntry]]
    # t_attach -> top frequent 1-attachment NP caps sorted by freq desc:
    #   (formula_tuple, smiles, freq, exact_mass)
    top_caps_by_type: dict[int, list[CapByTypeEntry]]
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_counts(
        cls,
        mono_counts: dict[tuple[FormulaTuple, int, str], int],
        linker_counts: dict[tuple[FormulaTuple, int, int, str], int],
        *,
        max_per_bucket: int = 64,
        max_top_linkers_per_type: int = 200,
        max_top_caps_per_type: int = 250,
        min_linker_freq: int = 3,
        meta: dict[str, Any] | None = None,
    ) -> BRICSSynthonIndex:
        mono_buckets: dict[tuple[FormulaTuple, int], list[MonoEntry]] = defaultdict(list)
        caps_per_type: dict[int, list[CapByTypeEntry]] = defaultdict(list)

        for (ft, btype, smi), freq in mono_counts.items():
            em = formula_exact_mass(ft)
            mono_buckets[(ft, btype)].append((smi, int(freq), em))
            if freq >= 3 and formula_heavy_count(ft) <= 24:
                caps_per_type[btype].append((ft, smi, int(freq), em))

        mono_by_fb: dict[tuple[FormulaTuple, int], list[MonoEntry]] = {}
        for k, entries in mono_buckets.items():
            entries.sort(key=lambda x: (-x[1], x[0]))
            mono_by_fb[k] = entries[:max_per_bucket]

        top_caps_by_type: dict[int, list[CapByTypeEntry]] = {}
        for btype, entries in caps_per_type.items():
            entries.sort(key=lambda x: (-x[2], x[1]))
            top_caps_by_type[btype] = entries[:max_top_caps_per_type]

        linkers_per_type: dict[int, list[LinkerByTypeEntry]] = defaultdict(list)
        for (ft, t1, t2, smi), freq in linker_counts.items():
            if freq < min_linker_freq:
                continue
            em = formula_exact_mass(ft)
            linkers_per_type[t1].append((ft, t2, smi, int(freq), em))
            if t2 != t1:
                linkers_per_type[t2].append((ft, t1, smi, int(freq), em))

        linkers_by_type: dict[int, list[LinkerByTypeEntry]] = {}
        for btype, entries in linkers_per_type.items():
            entries.sort(key=lambda x: (-x[3], x[2]))
            linkers_by_type[btype] = entries[:max_top_linkers_per_type]

        out_meta = dict(meta or {})
        out_meta.update(
            {
                "format": INDEX_FORMAT_VERSION,
                "n_mono_buckets": len(mono_by_fb),
                "n_mono_entries": sum(len(v) for v in mono_by_fb.values()),
                "n_linker_entries": sum(len(v) for v in linkers_by_type.values()),
                "n_top_caps": sum(len(v) for v in top_caps_by_type.values()),
                "max_per_bucket": int(max_per_bucket),
                "max_top_linkers_per_type": int(max_top_linkers_per_type),
                "max_top_caps_per_type": int(max_top_caps_per_type),
            }
        )
        return cls(
            mono_by_fb=mono_by_fb,
            linkers_by_type=linkers_by_type,
            top_caps_by_type=top_caps_by_type,
            meta=out_meta,
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": INDEX_FORMAT_VERSION,
            "mono_by_fb": self.mono_by_fb,
            "linkers_by_type": self.linkers_by_type,
            "top_caps_by_type": self.top_caps_by_type,
            "meta": self.meta,
        }
        with p.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> BRICSSynthonIndex:
        p = Path(path)
        with p.open("rb") as fh:
            payload = pickle.load(fh)
        if not isinstance(payload, dict) or payload.get("format") != INDEX_FORMAT_VERSION:
            raise ValueError(f"Unsupported BRICSSynthonIndex format at {p}")
        return cls(
            mono_by_fb=payload["mono_by_fb"],
            linkers_by_type=payload["linkers_by_type"],
            top_caps_by_type=payload["top_caps_by_type"],
            meta=payload.get("meta", {}),
        )


# ---------------------------------------------------------------------------
# Fast Direct RDKit Synthon Joining (replaces slow BRICSBuild)
# ---------------------------------------------------------------------------


def _attach_pair_mol(
    mol_a: Chem.Mol,
    mol_b: Chem.Mol,
    type_a: int,
    type_b: int,
    bond_type: Chem.BondType,
) -> Chem.Mol | None:
    """Join `mol_a` (at a dummy atom with isotope `type_a`) to `mol_b` (at isotope `type_b`).

    Returns a new sanitized `Chem.Mol` (still may contain other dummies if `mol_a` or `mol_b`
    had 2+ attachment points), or `None` on failure.
    """
    dum_a = -1
    nbr_a = -1
    for atom in mol_a.GetAtoms():
        if atom.GetAtomicNum() == 0 and atom.GetIsotope() == type_a:
            nbrs = atom.GetNeighbors()
            if len(nbrs) != 1:
                return None
            dum_a = atom.GetIdx()
            nbr_a = nbrs[0].GetIdx()
            break
    if dum_a < 0:
        return None

    dum_b = -1
    nbr_b = -1
    for atom in mol_b.GetAtoms():
        if atom.GetAtomicNum() == 0 and atom.GetIsotope() == type_b:
            nbrs = atom.GetNeighbors()
            if len(nbrs) != 1:
                return None
            dum_b = atom.GetIdx()
            nbr_b = nbrs[0].GetIdx()
            break
    if dum_b < 0:
        return None

    n_a = mol_a.GetNumAtoms()
    combo = Chem.CombineMols(mol_a, mol_b)
    rw = Chem.RWMol(combo)
    rw.AddBond(nbr_a, n_a + nbr_b, bond_type)
    # Remove higher index first to keep lower index valid
    idx1, idx2 = n_a + dum_b, dum_a
    if idx1 > idx2:
        rw.RemoveAtom(idx1)
        rw.RemoveAtom(idx2)
    else:
        rw.RemoveAtom(idx2)
        rw.RemoveAtom(idx1)

    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    return out


def join_2_synthons(
    mol_a: Chem.Mol,
    mol_b: Chem.Mol,
    type_a: int,
    type_b: int,
) -> Chem.Mol | None:
    """Join two 1-attachment BRICS synthons into a complete sanitized molecule."""
    btype = BRICS_PAIR_BOND.get((type_a, type_b))
    if btype is None:
        return None
    return _attach_pair_mol(mol_a, mol_b, type_a, type_b, btype)


def join_3_synthons_chain(
    core_mol: Chem.Mol,
    core_type: int,
    linker_mol: Chem.Mol,
    linker_type_to_core: int,
    linker_type_to_cap: int,
    cap_mol: Chem.Mol,
    cap_type: int,
) -> Chem.Mol | None:
    """Assemble `core + linker + cap` into a complete sanitized molecule."""
    b1 = BRICS_PAIR_BOND.get((core_type, linker_type_to_core))
    b2 = BRICS_PAIR_BOND.get((linker_type_to_cap, cap_type))
    if b1 is None or b2 is None:
        return None
    inter = _attach_pair_mol(core_mol, linker_mol, core_type, linker_type_to_core, b1)
    if inter is None:
        return None
    return _attach_pair_mol(inter, cap_mol, linker_type_to_cap, cap_type, b2)


def join_2attach_core_caps(
    core_mol: Chem.Mol,
    core_t1: int,
    core_t2: int,
    cap1_mol: Chem.Mol,
    cap1_type: int,
    cap2_mol: Chem.Mol,
    cap2_type: int,
) -> Chem.Mol | None:
    """Assemble `2-attach-core + cap1 + cap2` into a complete sanitized molecule."""
    b1 = BRICS_PAIR_BOND.get((core_t1, cap1_type))
    b2 = BRICS_PAIR_BOND.get((core_t2, cap2_type))
    if b1 is None or b2 is None:
        return None
    inter = _attach_pair_mol(core_mol, cap1_mol, core_t1, cap1_type, b1)
    if inter is None:
        return None
    return _attach_pair_mol(inter, cap2_mol, core_t2, cap2_type, b2)


# ---------------------------------------------------------------------------
# Spectrum Peak & Neutral-Loss Matcher (O(log N) lookup)
# ---------------------------------------------------------------------------


class SpectrumMassMatcher:
    """Fast O(log N) MS/MS peak and neutral-loss support scorer for synthon masses."""

    def __init__(
        self,
        peaks: np.ndarray | Sequence[tuple[float, float]] | None = None,
        neutral_losses: np.ndarray | Sequence[tuple[float, float]] | None = None,
        *,
        precursor_mass: float | None = None,
        tol_da: float = 0.015,
    ) -> None:
        self.tol_da = float(tol_da)
        self.peak_mzs: list[float] = []
        self.peak_ints: list[float] = []
        self.nl_masses: list[float] = []
        self.nl_ints: list[float] = []

        if peaks is not None and len(peaks) > 0:
            arr = np.asarray(peaks, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                max_i = float(np.max(arr[:, 1])) if len(arr) > 0 else 1.0
                if max_i <= 0.0:
                    max_i = 1.0
                order = np.argsort(arr[:, 0])
                self.peak_mzs = arr[order, 0].tolist()
                self.peak_ints = (arr[order, 1] / max_i).tolist()

        if neutral_losses is not None and len(neutral_losses) > 0:
            arr = np.asarray(neutral_losses, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                max_i = float(np.max(arr[:, 1])) if len(arr) > 0 else 1.0
                if max_i <= 0.0:
                    max_i = 1.0
                order = np.argsort(arr[:, 0])
                self.nl_masses = arr[order, 0].tolist()
                self.nl_ints = (arr[order, 1] / max_i).tolist()
        elif precursor_mass is not None and precursor_mass > 0.0 and self.peak_mzs:
            # Derive neutral losses from (precursor_mass + H+ - peak_mz) and (precursor_mass - H- - peak_mz)
            nls: list[tuple[float, float]] = []
            pmz_pos = precursor_mass + PROTON_MASS
            for mz, inten in zip(self.peak_mzs, self.peak_ints):
                nl = pmz_pos - mz
                if 12.0 <= nl <= precursor_mass - 20.0:
                    nls.append((nl, inten))
            nls.sort(key=lambda x: x[0])
            self.nl_masses = [x[0] for x in nls]
            self.nl_ints = [x[1] for x in nls]

    @staticmethod
    def _max_int_near(masses: list[float], ints: list[float], target: float, tol: float) -> float:
        if not masses or target <= 0.0:
            return 0.0
        lo = bisect.bisect_left(masses, target - tol)
        hi = bisect.bisect_right(masses, target + tol)
        best = 0.0
        for i in range(lo, hi):
            if ints[i] > best:
                best = ints[i]
        return best

    def score_split(self, core_mass: float, comp_mass: float) -> float:
        """Score MS/MS evidence for a cleavage splitting precursor into `(core_mass, comp_mass)`."""
        if not self.peak_mzs and not self.nl_masses:
            return 0.0
        tol = self.tol_da
        # 1. Neutral loss matching complement mass (M_comp, M_comp +/- H, M_comp - H2O)
        nl_hit = max(
            self._max_int_near(self.nl_masses, self.nl_ints, comp_mass, tol),
            self._max_int_near(self.nl_masses, self.nl_ints, comp_mass + 1.007825, tol),
            self._max_int_near(self.nl_masses, self.nl_ints, comp_mass - 1.007825, tol),
            0.7 * self._max_int_near(self.nl_masses, self.nl_ints, comp_mass - H2O_MASS, tol),
        )
        # 2. Diagnostic fragment ion matching core or complement ([M+H]+, [M-H]-, [M]+)
        ion_core = max(
            self._max_int_near(self.peak_mzs, self.peak_ints, core_mass + PROTON_MASS, tol),
            self._max_int_near(self.peak_mzs, self.peak_ints, core_mass - PROTON_MASS, tol),
            self._max_int_near(self.peak_mzs, self.peak_ints, core_mass + 2.01510, tol),
        )
        ion_comp = max(
            self._max_int_near(self.peak_mzs, self.peak_ints, comp_mass + PROTON_MASS, tol),
            self._max_int_near(self.peak_mzs, self.peak_ints, comp_mass - PROTON_MASS, tol),
            self._max_int_near(self.peak_mzs, self.peak_ints, comp_mass + 2.01510, tol),
        )
        # Concave intensity transform (sqrt) so medium diagnostic peaks matter alongside base peak
        return 1.2 * math.sqrt(nl_hit) + 0.8 * math.sqrt(ion_core) + 0.8 * math.sqrt(ion_comp)


# ---------------------------------------------------------------------------
# Query-Time Core Extraction & Formula-Partitioned Assembly
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnalogSeed:
    """An analog or Pass-1 DB candidate seed providing BRICS cores."""

    smiles: str
    weight: float = 1.0
    source: str = "analog"  # "analog" | "pass1"


@dataclass(frozen=True)
class AssembledProposal:
    """One deduplicated, exact-formula assembled candidate molecule."""

    smiles: str
    metric_key: str
    formula: str
    score: float
    mode: str  # "2syn" | "3syn_chain" | "3syn_2att"
    core_smiles: str
    comp_smiles: str
    spec_support: float
    synthon_freq: int
    n_seed_consensus: int
    spec2fp_score: float = 0.0
    core_retention: float = 0.0


def score_mol_spec2fp_logodds(
    mol: Chem.Mol,
    weights: np.ndarray,
    *,
    base_offset: float = 0.0,
) -> float:
    """Exact big-endian Morgan2-2048 Bayesian Log-Odds score for a parsed RDKit `Chem.Mol`.

    Uses `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)` matching
    `data/e2s/isomers/fp.npy` bit-for-bit (`sum_j b_j * w_j + base_offset`).
    """
    on_bits = list(_MORGAN2_2048_GEN.GetFingerprint(mol).GetOnBits())
    if not on_bits:
        return float(base_offset)
    return float(base_offset) + float(weights[on_bits].sum())


def rerank_proposals_spec2fp_logodds(
    proposals: Sequence[AssembledProposal],
    weights: np.ndarray,
    *,
    base_offset: float = 0.0,
    top_k: int | None = None,
) -> list[AssembledProposal]:
    """Rerank assembled proposals by exact `Spec2FP-LogOdds` Morgan2-2048 score."""
    if not proposals:
        return []
    w = np.asarray(weights, dtype=np.float32).reshape(2048)
    scored: list[AssembledProposal] = []
    for p in proposals:
        m = Chem.MolFromSmiles(p.smiles)
        s_fp = score_mol_spec2fp_logodds(m, w, base_offset=base_offset) if m is not None else -1e9
        scored.append(
            AssembledProposal(
                smiles=p.smiles,
                metric_key=p.metric_key,
                formula=p.formula,
                score=s_fp,
                mode=p.mode,
                core_smiles=p.core_smiles,
                comp_smiles=p.comp_smiles,
                spec_support=p.spec_support,
                synthon_freq=p.synthon_freq,
                n_seed_consensus=p.n_seed_consensus,
                spec2fp_score=s_fp,
            )
        )
    scored.sort(key=lambda x: -x.spec2fp_score)
    return scored[:top_k] if top_k is not None else scored


@dataclass
class _CoreAccum:
    smiles: str
    mol: Chem.Mol
    formula: FormulaTuple
    dummy_types: tuple[int, ...]
    exact_mass: float
    n_heavy: int
    max_weight: float = 0.0
    sum_weight: float = 0.0
    n_seeds: int = 0
    has_analog: bool = False
    has_pass1: bool = False


def extract_query_cores(
    seeds: Sequence[AnalogSeed],
    target_formula: FormulaTuple,
    *,
    min_core_heavy: int = 3,
    enable_2cut: bool = True,
    max_2cut_seeds: int = 6,
    max_2cut_pairs_per_seed: int = 10,
    max_mono_cores: int = 512,
    max_di_cores: int = 48,
    out_seed_canon_smiles: set[str] | None = None,
) -> tuple[list[_CoreAccum], list[_CoreAccum]]:
    """Extract deduplicated 1-attachment and 2-attachment BRICS cores from analog + Pass-1 seeds.

    Every kept core satisfies `F_core <= target_formula` componentwise with at least 1 heavy
    atom remaining (`F_rem = target_formula - F_core`, `n_heavy(F_rem) >= 1`).
    """
    target_heavy = formula_heavy_count(target_formula)
    mono_map: dict[tuple[str, int], _CoreAccum] = {}
    di_map: dict[tuple[str, int, int], _CoreAccum] = {}

    def _add_frag(frag: Chem.Mol, seed: AnalogSeed, seen_in_seed: set[tuple[str, tuple[int, ...]]]) -> None:
        d_types = extract_dummy_types(frag)
        n_dum = len(d_types)
        if n_dum not in (1, 2):
            return
        ft = mol_synthon_formula_tuple(frag)
        if ft is None:
            return
        nh = formula_heavy_count(ft)
        if nh < min_core_heavy or nh >= target_heavy:
            return
        rem = formula_sub(target_formula, ft)
        if rem is None or formula_heavy_count(rem) < (1 if n_dum == 1 else 2):
            return

        # Stereo already stripped via Chem.RemoveStereochemistry(mol);
        # isomericSmiles=True preserves BRICS [n*] dummy isotopes!
        smi = Chem.MolToSmiles(frag, isomericSmiles=True)
        sig = (smi, d_types)
        if sig in seen_in_seed:
            return
        seen_in_seed.add(sig)

        w = float(seed.weight)
        if n_dum == 1:
            k1 = (smi, d_types[0])
            acc = mono_map.get(k1)
            if acc is None:
                acc = _CoreAccum(
                    smiles=smi,
                    mol=frag,
                    formula=ft,
                    dummy_types=d_types,
                    exact_mass=formula_exact_mass(ft),
                    n_heavy=nh,
                )
                mono_map[k1] = acc
        else:
            k2 = (smi, d_types[0], d_types[1])
            acc = di_map.get(k2)
            if acc is None:
                acc = _CoreAccum(
                    smiles=smi,
                    mol=frag,
                    formula=ft,
                    dummy_types=d_types,
                    exact_mass=formula_exact_mass(ft),
                    n_heavy=nh,
                )
                di_map[k2] = acc

        if w > acc.max_weight:
            acc.max_weight = w
        acc.sum_weight += w
        acc.n_seeds += 1
        if seed.source == "analog":
            acc.has_analog = True
        else:
            acc.has_pass1 = True

    ordered_seeds = sorted(seeds, key=lambda s: -float(s.weight))
    for seed_idx, seed in enumerate(ordered_seeds):
        if not seed.smiles:
            continue
        mol = Chem.MolFromSmiles(seed.smiles)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() > 0 and atom.GetIsotope() != 0:
                atom.SetIsotope(0)
        if out_seed_canon_smiles is not None:
            out_seed_canon_smiles.add(Chem.MolToSmiles(mol, isomericSmiles=False))
        bonds = list(BRICS.FindBRICSBonds(mol))
        if not bonds:
            continue

        seen_in_seed: set[tuple[str, tuple[int, ...]]] = set()
        # 1-cuts
        for b in bonds:
            br = BRICS.BreakBRICSBonds(mol, bonds=[b])
            for frag in Chem.GetMolFrags(br, asMols=True, sanitizeFrags=False):
                _add_frag(frag, seed, seen_in_seed)

        # 2-cuts on top seeds (simultaneous 2-site replacement & deeper sub-cores)
        if enable_2cut and seed_idx < max_2cut_seeds and len(bonds) >= 2:
            n_b = len(bonds)
            pairs: list[tuple[int, int]] = []
            for i in range(n_b):
                for j in range(i + 1, n_b):
                    pairs.append((i, j))
            if len(pairs) > max_2cut_pairs_per_seed:
                # Deterministic stride sampling across bond pairs for bounded latency
                step = len(pairs) / float(max_2cut_pairs_per_seed)
                pairs = [pairs[int(k * step)] for k in range(max_2cut_pairs_per_seed)]
            for i, j in pairs:
                br = BRICS.BreakBRICSBonds(mol, bonds=[bonds[i], bonds[j]])
                for frag in Chem.GetMolFrags(br, asMols=True, sanitizeFrags=False):
                    _add_frag(frag, seed, seen_in_seed)

    def _core_rank_key(c: _CoreAccum) -> float:
        return (
            2.0 * c.max_weight
            + 0.35 * math.log1p(c.n_seeds)
            + 1.5 * (c.n_heavy / max(1.0, float(target_heavy)))
        )

    mono_cores = sorted(mono_map.values(), key=_core_rank_key, reverse=True)[:max_mono_cores]
    di_cores = sorted(di_map.values(), key=_core_rank_key, reverse=True)[:max_di_cores]
    return mono_cores, di_cores


def assemble_brics_synthons(
    index: BRICSSynthonIndex,
    target_formula: str,
    seeds: Sequence[AnalogSeed],
    *,
    peaks: np.ndarray | Sequence[tuple[float, float]] | None = None,
    neutral_losses: np.ndarray | Sequence[tuple[float, float]] | None = None,
    top_k: int = 64,
    exclude_keys: set[str] | frozenset[str] | None = None,
    enable_3synthon: bool = True,
    max_comp_per_core_2syn: int = 12,
    max_3syn_per_core: int = 4,
    max_recipes_to_assemble: int = 160,
    max_per_core_emit: int = 4,
    spec_tol_da: float = 0.015,
    use_tautomer_metric_key: bool = False,
    exclude_input_seeds: bool = True,
    spec2fp_weights: np.ndarray | None = None,
    spec2fp_base_offset: float = 0.0,
    pre_rerank_pool: int = 256,
) -> list[AssembledProposal]:
    """Spectrum-guided formula-partitioned 2-/3-synthon assembly for a single query.

    Guarantees:
      - 100% of returned `AssembledProposal` molecules match `target_formula` exactly.
      - Zero `metric_key` duplicates.
      - Zero keys in `exclude_keys` (if provided).
    """
    f_target = parse_formula_tuple(target_formula)
    if f_target is None or not seeds or top_k <= 0:
        return []

    target_heavy = formula_heavy_count(f_target)
    target_mass = formula_exact_mass(f_target)
    canonical_target_formula = formula_tuple_to_str(f_target)
    matcher = SpectrumMassMatcher(
        peaks=peaks,
        neutral_losses=neutral_losses,
        precursor_mass=target_mass,
        tol_da=spec_tol_da,
    )

    seed_canon_smiles: set[str] = set()
    mono_cores, di_cores = extract_query_cores(
        seeds,
        f_target,
        enable_2cut=enable_3synthon,
        out_seed_canon_smiles=seed_canon_smiles if exclude_input_seeds else None,
    )
    if not mono_cores and not di_cores:
        return []

    # Cache spectrum support by rounded (core_mass, comp_mass) to avoid redundant bisect
    spec_cache: dict[tuple[int, int], float] = {}

    def _spec_score(cm: float, rm: float) -> float:
        key = (int(round(cm * 1000.0)), int(round(rm * 1000.0)))
        val = spec_cache.get(key)
        if val is None:
            val = matcher.score_split(cm, rm)
            spec_cache[key] = val
        return val

    # Recipes: (score, mode, core_idx, payload)
    # mode "2syn": payload = (core, comp_smi, comp_type, comp_freq, spec_sup)
    # mode "3syn_chain": payload = (core, lnk_smi, lnk_t_core, lnk_t_cap, cap_smi, cap_t, min_freq, spec_sup)
    # mode "3syn_2att": payload = (di_core, cap1_smi, cap1_t, cap2_smi, cap2_t, min_freq, spec_sup)
    recipes: list[tuple[float, str, str, Any]] = []

    mono_by_fb = index.mono_by_fb
    linkers_by_type = index.linkers_by_type
    top_caps_by_type = index.top_caps_by_type

    # 0. Seed-to-Seed BRICS Crossover (O(1) hash over extracted seed fragments;
    #    recovers rare or >40-heavy moieties directly from another analog/Pass-1 seed!)
    seed_frags_by_fb: dict[tuple[FormulaTuple, int], list[_CoreAccum]] = defaultdict(list)
    for core in mono_cores:
        seed_frags_by_fb[(core.formula, core.dummy_types[0])].append(core)

    seen_2syn_pairs: set[tuple[str, str]] = set()

    # 1. 2-Synthon Assembly: core + comp (O(1) formula-partitioned lookup across ALL cores!)
    for core_idx, core in enumerate(mono_cores):
        f_rem = formula_sub(f_target, core.formula)
        if f_rem is None:
            continue
        rem_mass = target_mass - core.exact_mass
        t_core = core.dummy_types[0]
        compat_types = BRICS_COMPAT.get(t_core, ())
        if not compat_types:
            continue

        core_base = (
            1.8 * core.max_weight
            + 0.45 * math.log1p(core.n_seeds)
            + 1.6 * (core.n_heavy / max(1.0, float(target_heavy)))
            + (0.25 if (core.has_analog and core.has_pass1) else 0.0)
        )
        spec_sup = _spec_score(core.exact_mass, rem_mass)

        core_hits: list[tuple[float, str, int, int]] = []
        seen_comp_for_core: set[str] = set()

        # 1a. 705k corpus formula-partitioned O(1) lookup with within-bucket relative frequency
        #     so real large moieties (freq=5..500, #1 in bucket) aren't crushed by 2-atom -OMe (freq=166k)!
        for t_comp, _btype in compat_types:
            bucket = mono_by_fb.get((f_rem, t_comp))
            if not bucket:
                continue
            bkt_max_log = max(1.0, math.log1p(bucket[0][1]))
            s_peers = seed_frags_by_fb.get((f_rem, t_comp))
            peer_map = {p.smiles: p for p in s_peers} if s_peers else None
            for comp_smi, comp_freq, _comp_mass in bucket[:max_comp_per_core_2syn]:
                if comp_smi in seen_comp_for_core:
                    continue
                seen_comp_for_core.add(comp_smi)
                lf = math.log1p(comp_freq)
                rel_freq = lf / bkt_max_log
                xover_bonus = 0.0
                if peer_map and comp_smi in peer_map:
                    peer = peer_map[comp_smi]
                    xover_bonus = 0.75 * peer.max_weight + 0.25 * math.log1p(peer.n_seeds)
                sc = (
                    core_base
                    + 1.35 * rel_freq
                    + 0.18 * lf
                    + 0.85 * spec_sup
                    + xover_bonus
                )
                core_hits.append((sc, comp_smi, t_comp, comp_freq))

        # 1b. Pure seed-to-seed crossover for complements NOT in 705k corpus (e.g. >40 heavy or rare)
        for t_comp, _btype in compat_types:
            s_peers = seed_frags_by_fb.get((f_rem, t_comp))
            if not s_peers:
                continue
            for peer in s_peers[:4]:
                if peer.smiles in seen_comp_for_core:
                    continue
                pair_sig = (
                    (core.smiles, peer.smiles)
                    if core.smiles <= peer.smiles
                    else (peer.smiles, core.smiles)
                )
                if pair_sig in seen_2syn_pairs:
                    continue
                seen_2syn_pairs.add(pair_sig)
                seen_comp_for_core.add(peer.smiles)
                sc = (
                    core_base
                    + 1.15 * peer.max_weight
                    + 0.35 * math.log1p(peer.n_seeds)
                    + 0.85 * spec_sup
                )
                core_hits.append((sc, peer.smiles, t_comp, max(1, peer.n_seeds)))

        if core_hits:
            core_hits.sort(key=lambda x: -x[0])
            # Within-core rank-decay (-0.85 * r) ensures every matched core's #1 complement
            # is explored before any single core consumes multiple slots!
            for r_i, (sc, comp_smi, t_comp, comp_freq) in enumerate(
                core_hits[:max_comp_per_core_2syn]
            ):
                recipes.append(
                    (
                        sc - 0.85 * r_i,
                        "2syn",
                        core.smiles,
                        (core, comp_smi, t_comp, comp_freq, spec_sup),
                    )
                )

        # 2. 3-Synthon Chain Assembly: core + linker + cap (bounded to top-24 cores, calibrated penalty)
        if enable_3synthon and core_idx < 24 and formula_heavy_count(f_rem) >= 2:
            rem_c, rem_h, rem_o = f_rem[0], f_rem[1], f_rem[3]
            chain_hits: list[tuple[float, str, int, int, str, int, int, float]] = []
            for t_lnk_core, _b1 in compat_types:
                lnks = linkers_by_type.get(t_lnk_core)
                if not lnks:
                    continue
                for f_lnk, t_lnk_cap, lnk_smi, lnk_freq, lnk_mass in lnks[:35]:
                    if f_lnk[0] > rem_c or f_lnk[1] > rem_h or f_lnk[3] > rem_o:
                        continue
                    f_cap = formula_sub(f_rem, f_lnk)
                    if f_cap is None or formula_heavy_count(f_cap) < 1:
                        continue
                    cap_compat = BRICS_COMPAT.get(t_lnk_cap, ())
                    for t_cap, _b2 in cap_compat:
                        cap_bucket = mono_by_fb.get((f_cap, t_cap))
                        if not cap_bucket:
                            continue
                        for cap_smi, cap_freq, cap_mass in cap_bucket[:2]:
                            s_sup = max(spec_sup, 0.8 * _spec_score(target_mass - cap_mass, cap_mass))
                            sc = (
                                core_base
                                - 2.60
                                + 0.25 * math.log1p(lnk_freq)
                                + 0.25 * math.log1p(cap_freq)
                                + 0.85 * s_sup
                            )
                            chain_hits.append(
                                (
                                    sc,
                                    lnk_smi,
                                    t_lnk_core,
                                    t_lnk_cap,
                                    cap_smi,
                                    t_cap,
                                    min(lnk_freq, cap_freq),
                                    s_sup,
                                )
                            )
            if chain_hits:
                chain_hits.sort(key=lambda x: -x[0])
                for r_i, item in enumerate(chain_hits[:max_3syn_per_core]):
                    recipes.append((item[0] - 0.85 * r_i, "3syn_chain", core.smiles, (core, *item[1:])))

    # 3. 3-Synthon 2-Attachment Core Assembly: 2-attach-core + cap1 + cap2 (bounded to top-16 di-cores)
    if enable_3synthon and di_cores:
        for dcore in di_cores[:16]:
            f_rem = formula_sub(f_target, dcore.formula)
            if f_rem is None or formula_heavy_count(f_rem) < 2:
                continue
            rem_c, rem_h, rem_o = f_rem[0], f_rem[1], f_rem[3]
            t1, t2 = dcore.dummy_types
            compat1 = BRICS_COMPAT.get(t1, ())
            compat2 = BRICS_COMPAT.get(t2, ())
            if not compat1 or not compat2:
                continue

            dcore_base = (
                1.8 * dcore.max_weight
                + 0.45 * math.log1p(dcore.n_seeds)
                + 1.6 * (dcore.n_heavy / max(1.0, float(target_heavy)))
                - 2.40
            )
            di_hits: list[tuple[float, str, int, str, int, int, float]] = []
            seen_cap_pairs: set[tuple[str, int, str, int]] = set()
            for tc1, _b1 in compat1:
                caps1 = top_caps_by_type.get(tc1)
                if not caps1:
                    continue
                for f_c1, c1_smi, c1_freq, c1_mass in caps1[:35]:
                    if f_c1[0] > rem_c or f_c1[1] > rem_h or f_c1[3] > rem_o:
                        continue
                    f_c2 = formula_sub(f_rem, f_c1)
                    if f_c2 is None or formula_heavy_count(f_c2) < 1:
                        continue
                    for tc2, _b2 in compat2:
                        c2_bucket = mono_by_fb.get((f_c2, tc2))
                        if not c2_bucket:
                            continue
                        for c2_smi, c2_freq, c2_mass in c2_bucket[:2]:
                            pair_sig = (c1_smi, tc1, c2_smi, tc2)
                            if pair_sig in seen_cap_pairs:
                                continue
                            seen_cap_pairs.add(pair_sig)
                            s_sup = max(
                                _spec_score(target_mass - c1_mass, c1_mass),
                                _spec_score(target_mass - c2_mass, c2_mass),
                            )
                            sc = (
                                dcore_base
                                + 0.25 * math.log1p(c1_freq)
                                + 0.25 * math.log1p(c2_freq)
                                + 0.85 * s_sup
                            )
                            di_hits.append(
                                (sc, c1_smi, tc1, c2_smi, tc2, min(c1_freq, c2_freq), s_sup)
                            )
            if di_hits:
                di_hits.sort(key=lambda x: -x[0])
                for r_i, item in enumerate(di_hits[:max_3syn_per_core]):
                    recipes.append((item[0] - 0.85 * r_i, "3syn_2att", dcore.smiles, (dcore, *item[1:])))

    if not recipes:
        return []

    # Sort recipes globally by score descending
    recipes.sort(key=lambda x: -x[0])

    # Assemble in score order with per-core diversity cap & mol parse cache
    mol_cache: dict[str, Chem.Mol | None] = {}

    def _get_mol(smi: str) -> Chem.Mol | None:
        if smi not in mol_cache:
            mol_cache[smi] = Chem.MolFromSmiles(smi)
        return mol_cache[smi]

    seen_smiles: set[str] = set(seed_canon_smiles) if exclude_input_seeds else set()
    seen_mkeys: set[str] = set(exclude_keys) if exclude_keys else set()
    emitted_per_core: Counter[str] = Counter()
    proposals: list[AssembledProposal] = []
    n_tried = 0

    w_fp: np.ndarray | None = (
        np.asarray(spec2fp_weights, dtype=np.float32).reshape(2048)
        if spec2fp_weights is not None
        else None
    )
    emit_cap = max(int(top_k), int(pre_rerank_pool)) if w_fp is not None else int(top_k)
    recipe_cap = max(int(max_recipes_to_assemble), emit_cap * 2) if w_fp is not None else int(max_recipes_to_assemble)
    per_core_cap = max(int(max_per_core_emit), 8) if w_fp is not None else int(max_per_core_emit)

    for score, mode, core_key, payload in recipes:
        if len(proposals) >= emit_cap or n_tried >= recipe_cap:
            break
        if emitted_per_core[core_key] >= per_core_cap:
            continue
        n_tried += 1

        prod: Chem.Mol | None = None
        core_ret = 0.0
        if mode == "2syn":
            core, comp_smi, t_comp, freq, spec_sup = payload
            rmol = _get_mol(comp_smi)
            if rmol is not None:
                prod = join_2_synthons(core.mol, rmol, core.dummy_types[0], t_comp)
            comp_desc = comp_smi
            n_cons = core.n_seeds
            core_ret = float(core.n_heavy) / max(1.0, float(target_heavy))
        elif mode == "3syn_chain":
            core, lnk_smi, t_lc, t_lp, cap_smi, t_cap, freq, spec_sup = payload
            lmol = _get_mol(lnk_smi)
            pmol = _get_mol(cap_smi)
            if lmol is not None and pmol is not None:
                prod = join_3_synthons_chain(
                    core.mol, core.dummy_types[0], lmol, t_lc, t_lp, pmol, t_cap
                )
            comp_desc = f"{lnk_smi}+{cap_smi}"
            n_cons = core.n_seeds
            core_ret = float(core.n_heavy) / max(1.0, float(target_heavy))
        else:  # "3syn_2att"
            dcore, c1_smi, tc1, c2_smi, tc2, freq, spec_sup = payload
            m1 = _get_mol(c1_smi)
            m2 = _get_mol(c2_smi)
            if m1 is not None and m2 is not None:
                prod = join_2attach_core_caps(
                    dcore.mol, dcore.dummy_types[0], dcore.dummy_types[1], m1, tc1, m2, tc2
                )
            comp_desc = f"{c1_smi}+{c2_smi}"
            n_cons = dcore.n_seeds
            core_ret = float(dcore.n_heavy) / max(1.0, float(target_heavy))

        if prod is None:
            continue

        # Fail-closed exact target-formula conservation check (no stray dummies, exact atoms+H)
        if any(a.GetAtomicNum() == 0 for a in prod.GetAtoms()):
            continue
        if mol_synthon_formula_tuple(prod) != f_target:
            continue

        Chem.RemoveStereochemistry(prod)
        canon_smi = Chem.MolToSmiles(prod, isomericSmiles=False)
        if canon_smi in seen_smiles:
            continue
        seen_smiles.add(canon_smi)

        if use_tautomer_metric_key:
            mk = metric_key_mol(prod)
        else:
            try:
                mk = Chem.MolToInchiKey(prod)[:14] or None
            except (ValueError, RuntimeError):
                mk = None
        if not mk or mk in seen_mkeys:
            continue
        seen_mkeys.add(mk)

        emitted_per_core[core_key] += 1
        s_fp = (
            score_mol_spec2fp_logodds(prod, w_fp, base_offset=spec2fp_base_offset)
            if w_fp is not None
            else 0.0
        )
        proposals.append(
            AssembledProposal(
                smiles=canon_smi,
                metric_key=mk,
                formula=canonical_target_formula,
                score=float(s_fp if w_fp is not None else score),
                mode=mode,
                core_smiles=core_key,
                comp_smiles=comp_desc,
                spec_support=float(spec_sup),
                synthon_freq=int(freq),
                n_seed_consensus=int(n_cons),
                spec2fp_score=float(s_fp),
                core_retention=float(core_ret),
            )
        )

    if w_fp is not None:
        proposals.sort(key=lambda x: -x.spec2fp_score)
        return proposals[:top_k]
    return proposals
