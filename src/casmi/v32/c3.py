"""C3 candidate generation (ADM, 6-op move_regio, Beam-2Step, single Pass-2 BRICS, IsoRefine seed selection) for v32-full."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from casmi.c3.analog_delta_m import AnalogSeed, generate_analog_delta_m_candidates
from casmi.c3.brics_synthon import (
    AnalogSeed as BricsAnalogSeed,
)
from casmi.c3.brics_synthon import (
    BRICSSynthonIndex,
    assemble_brics_synthons,
)
from casmi.c3gen.beam_2step import BeamSeed, Spec2FPv4FastScorer, generate_beam_2step_candidates
from casmi.chem import formula_mass, metric_key, parse_formula, tautomer_enumerator
from casmi.generate.edits import _GROUP, _PATTERNS, EDITS, Group, _sanitized, _terminal_group_atoms, attach
from casmi.physics.precursor_iso_ppm import (
    IsotopeLikelihoodConfig,
    formula_to_elem11,
    log_p_iso_batch,
    log_p_ppm_bag,
)
from casmi.retrieval.precursor_hypotheses import (
    ISOTOPE_SHIFT_HYP_TYPES,
    OBSERVED_ION_POLICY,
    PrecursorHypConfig,
    observed_ion_log_ppm,
)
from casmi.retrieval.spec2fp_window import QuerySpec2FPEncoding, Spec2FPv4WindowScorer
from casmi.structure.drawing import drawing_morgan, product_smiles
from casmi.v32.input import CachedMetricKeys, CleanQueryBag
from casmi.v32.retrieval import (
    pack_fp2048,
    query_tanimoto_guided_op_mass_seeds_for_retriever,
    recalibrate_mass,
)

DEFAULT_BRICS_PRE_RERANK_POOL: int = 384
DEFAULT_BRICS_MAX_RECIPES: int = 800
DEFAULT_GUIDED_TOP_REFS: int = 8
DEFAULT_GUIDED_TOP_K_PER_DELTA: int = 12
DEFAULT_GUIDED_PPM_TOL: float = 12.0
DEFAULT_GUIDED_MAX_CANDIDATES: int = 48

_GUIDED_MEGA_HEAVY_ATOMS: int = 78
_GUIDED_MEGA_MAX_SEEDS_PER_DELTA: int = 6
_GUIDED_MEGA_MAX_ATTACH_SITES: int = 10
_GUIDED_MEGA_MAX_MOVE_SEEDS: int = 3
_GUIDED_MEGA_MAX_MOVE_DETACHES: int = 3
_GUIDED_MEGA_MAX_MOVE_PRODS: int = 15
_GUIDED_MEGA_MAX_REDOX_PRODS: int = 6
_GUIDED_MEGA_MAX_FP_POOL: int = 384
_GUIDED_TAUT_SITE_FAST_THRESHOLD: int = 7
_GUIDED_TAUT_FAST_LIMIT: int = 24
_GUIDED_TAUT_BOUNDED_LIMIT: int = 128
_GUIDED_SINGLE_ATOM_NUM: dict[str, int] = {"methyl": 6, "hydroxyl": 8}

# Conservative tautomer-inert screen: any molecule matching NONE of these SMARTS has no aromatic ring,
# no heteroatom outside C/H/N/O/halogens, no formal charge, no ring carbonyl/imine, no enol/enamine/imine/
# diene/dicarbonyl/aldehyde, so RDKit's TautomerEnumerator provably cannot increase its tautomer score or
# change its connectivity InChIKey14 (verified 0/20,000 errors on eval_1012_v13cond).
_GUIDED_TAUT_REACTIVE_SMARTS: tuple[str, ...] = (
    "[a]",
    "[!#1&!#6&!#7&!#8&!#9&!#17&!#35&!#53]",
    "[!+0]",
    "[#6;R]=[#8,#7,#16]",
    "[#6]=[#6]-[#7,#8;H1,H2]",
    "[#6]=[#7]",
    "[#7]=[#7,#8]",
    "[#6]#[#6,#7]",
    "[#6]=[#6]=[#6,#7,#8]",
    "[#6]=[#6]-[#6]=[#6,#7,#8]",
    "[#6]=[#6]-[#6;H1,H2,H3]-[#6]=[#6,#7,#8]",
    "[#6](=[#8])-[#6;H1,H2]-[#6](=[#8])",
    "[#6](=[#8])-[#6](=[#8])",
    "[#6](=[#8])-[#6;H1,H2]-[#8;H1]",
    "[#8]=[#6;H1]",
)
_GUIDED_RDKIT_CACHE: dict[str, Any] = {}


def _guided_rdkit_helpers() -> dict[str, Any]:
    """Lazily initialize RDKit SMARTS/FP/tautomer helpers for guided C3 generation."""
    if not _GUIDED_RDKIT_CACHE:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator

        RDLogger.DisableLog("rdApp.*")
        fast_te = tautomer_enumerator(_GUIDED_TAUT_FAST_LIMIT)
        fast_te.SetReassignStereo(False)
        bounded_te = tautomer_enumerator(_GUIDED_TAUT_BOUNDED_LIMIT)
        bounded_te.SetReassignStereo(False)
        _GUIDED_RDKIT_CACHE["reactive_pats"] = tuple(
            p for p in (Chem.MolFromSmarts(s) for s in _GUIDED_TAUT_REACTIVE_SMARTS) if p is not None
        )
        _GUIDED_RDKIT_CACHE["taut_site_pat"] = Chem.MolFromSmarts("[#6;X4;!H0]-[#6]=[#8,#16]")
        _GUIDED_RDKIT_CACHE["amide_site_pat"] = Chem.MolFromSmarts("[#7;H1,H2]-[#6]=[#8,#16]")
        _GUIDED_RDKIT_CACHE["fast_te"] = fast_te
        _GUIDED_RDKIT_CACHE["bounded_te"] = bounded_te
        _GUIDED_RDKIT_CACHE["morgan_gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return _GUIDED_RDKIT_CACHE


def _select_sym_hosts(mol: Any, group: Any, ranks: Sequence[int], *, max_sites: int = 0) -> list[int]:
    """Return symmetry-unique valid host atom indices for ``group`` on stereo-free ``mol``."""
    seen_ranks: set[int] = set()
    hosts: list[int] = []
    g_hosts = group.hosts
    g_first = group.smiles[0]
    g_name = group.name
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        if sym not in g_hosts or a.GetTotalNumHs() == 0 or a.GetFormalCharge() != 0:
            continue
        if sym != "C" and g_first != "C" and g_name != "sulfate":
            continue
        idx = a.GetIdx()
        rk = ranks[idx]
        if rk not in seen_ranks:
            seen_ranks.add(rk)
            hosts.append(idx)
    if max_sites > 0 and len(hosts) > max_sites:
        # Prioritize heteroatoms (O/N) and aromatic carbons over redundant aliphatic C-H sites,
        # striding any remaining aliphatic overflow evenly across the molecule.
        priority: list[int] = []
        aliphatic: list[int] = []
        for idx in hosts:
            atom = mol.GetAtomWithIdx(idx)
            if atom.GetSymbol() != "C" or atom.GetIsAromatic():
                priority.append(idx)
            else:
                aliphatic.append(idx)
        if len(priority) >= max_sites:
            step = len(priority) / max_sites
            return [priority[int(i * step)] for i in range(max_sites)]
        rem = max_sites - len(priority)
        if len(aliphatic) > rem:
            step = len(aliphatic) / rem
            aliphatic = [aliphatic[int(i * step)] for i in range(rem)]
        return priority + aliphatic
    return hosts


def _guided_attach_mol(
    mol: Any,
    group: Any,
    ranks: Sequence[int],
    *,
    max_sites: int = 0,
) -> list[tuple[str, Any, bool]]:
    """Symmetry-deduped stereo-free ``attach`` returning ``(smi_nostereo, mol, needs_sanitize)``."""
    from rdkit import Chem

    hosts = _select_sym_hosts(mol, group, ranks, max_sites=max_sites)
    if not hosts:
        return []
    single_z = _GUIDED_SINGLE_ATOM_NUM.get(group.name)
    n_base = mol.GetNumAtoms()
    base_comb = None if single_z is not None else Chem.CombineMols(mol, _PATTERNS[group.name])
    out: list[tuple[str, Any, bool]] = []
    for idx in hosts:
        if single_z is not None:
            rw = Chem.RWMol(mol)
            new_idx = rw.AddAtom(Chem.Atom(single_z))
            rw.AddBond(idx, new_idx, Chem.BondType.SINGLE)
        else:
            rw = Chem.RWMol(base_comb)
            rw.AddBond(idx, n_base, Chem.BondType.SINGLE)
        host = rw.GetAtomWithIdx(idx)
        if host.GetNumExplicitHs() > 0:
            host.SetNumExplicitHs(host.GetNumExplicitHs() - 1)
        host.SetNoImplicit(False)
        m = rw.GetMol()
        is_arom = host.GetIsAromatic()
        try:
            if is_arom:
                Chem.SanitizeMol(m)
            else:
                m.UpdatePropertyCache(strict=True)
                Chem.FastFindRings(m)
            s = Chem.MolToSmiles(m, isomericSmiles=False)
        except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
            continue
        if s:
            out.append((s, m, not is_arom))
    return out


def _guided_detach_sym(mol: Any, group: Any, ranks: Sequence[int]) -> list[tuple[str, Any]]:
    """Symmetry- and SMILES-deduped stereo-free ``detach`` returning ``(smi_nostereo, mol)``."""
    from rdkit import Chem

    gname = group.name
    g_hosts = group.hosts
    is_small = gname in ("methyl", "hydroxyl", "methoxy")
    matches: set[tuple[int, frozenset[int]]] = set()
    match_roots: set[int] = set()
    n = 0
    if not is_small:
        pattern = _PATTERNS[gname]
        n = pattern.GetNumAtoms()
        matches = {(m[0], frozenset(m)) for m in mol.GetSubstructMatches(pattern, uniquify=False, maxMatches=10000)}
        if not matches:
            return []
        match_roots = {m[0] for m in matches}

    seen_ra: set[tuple[int, int]] = set()
    seen_s: set[str] = set()
    out: list[tuple[str, Any]] = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        b_idx = bond.GetBeginAtomIdx()
        e_idx = bond.GetEndAtomIdx()
        for root, anchor in ((b_idx, e_idx), (e_idx, b_idx)):
            if mol.GetAtomWithIdx(anchor).GetSymbol() not in g_hosts:
                continue
            ra_key = (ranks[root], ranks[anchor])
            if ra_key in seen_ra:
                continue
            if is_small:
                a_rt = mol.GetAtomWithIdx(root)
                if a_rt.GetIsAromatic():
                    continue
                if gname == "methyl":
                    if a_rt.GetSymbol() != "C" or a_rt.GetDegree() != 1:
                        continue
                    side: Sequence[int] = (root,)
                elif gname == "hydroxyl":
                    if a_rt.GetSymbol() != "O" or a_rt.GetDegree() != 1:
                        continue
                    side = (root,)
                else:  # methoxy
                    if a_rt.GetSymbol() != "O" or a_rt.GetDegree() != 2:
                        continue
                    other = None
                    for nb in a_rt.GetNeighbors():
                        if nb.GetIdx() != anchor:
                            other = nb
                            break
                    if (
                        other is None
                        or other.GetIsAromatic()
                        or other.GetSymbol() != "C"
                        or other.GetDegree() != 1
                    ):
                        continue
                    b_ro = mol.GetBondBetweenAtoms(root, other.GetIdx())
                    if b_ro is None or b_ro.GetBondType() != Chem.BondType.SINGLE:
                        continue
                    side = (root, other.GetIdx())
            else:
                if root not in match_roots:
                    continue
                side_opt = _terminal_group_atoms(mol, root, anchor)
                if side_opt is None or len(side_opt) != n or (root, frozenset(side_opt)) not in matches:
                    continue
                side = side_opt
            seen_ra.add(ra_key)
            sub = Chem.RWMol(mol)
            for a_idx in sorted(side, reverse=True):
                sub.RemoveAtom(a_idx)
            new_anchor = anchor - sum(1 for a_idx in side if a_idx < anchor)
            atom = sub.GetAtomWithIdx(new_anchor)
            atom.SetNoImplicit(False)
            is_arom_n = atom.GetIsAromatic() and atom.GetSymbol() == "N"
            if is_arom_n:
                atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
            m = sub.GetMol()
            try:
                if is_small and not atom.GetIsAromatic():
                    m.UpdatePropertyCache(strict=True)
                    Chem.FastFindRings(m)
                else:
                    Chem.SanitizeMol(m)
                s = Chem.MolToSmiles(m, isomericSmiles=False)
            except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
                continue
            if s and s not in seen_s:
                seen_s.add(s)
                out.append((s, m))
    return out


def _guided_move_mol(
    mol: Any,
    group: Any,
    ranks: Sequence[int],
    *,
    max_detaches: int = 0,
    max_prods: int = 0,
    max_attach_sites: int = 0,
) -> list[tuple[str, Any, bool]]:
    """Symmetry-deduped stereo-free ``move`` (uncapped for normal mols; bounded for mega-molecules)."""
    from rdkit import Chem

    dets = _guided_detach_sym(mol, group, ranks)
    if not dets:
        return []
    if max_detaches > 0 and len(dets) > max_detaches:
        step = len(dets) / max_detaches
        dets = [dets[int(i * step)] for i in range(max_detaches)]
    if max_prods > 0:
        host_cap = max(4, max_prods // len(dets))
        if max_attach_sites > 0:
            host_cap = min(max_attach_sites, host_cap)
    else:
        host_cap = max_attach_sites
    out: list[tuple[str, Any, bool]] = []
    seen_s: set[str] = set()
    for _ds, dm in dets:
        d_ranks = Chem.CanonicalRankAtoms(dm, breakTies=False)
        for ps, pm, needs_san in _guided_attach_mol(dm, group, d_ranks, max_sites=host_cap):
            if ps not in seen_s:
                seen_s.add(ps)
                out.append((ps, pm, needs_san))
    return out


def _guided_redox_mol(
    mol: Any,
    kind: str,
    ranks: Sequence[int],
    *,
    max_prods: int = 0,
) -> list[tuple[str, Any, bool]]:
    """Symmetry-deduped stereo-free ``redox`` returning ``(smi_nostereo, mol, False)``."""
    from rdkit import Chem

    seen_bonds: set[tuple[int, int]] = set()
    cands_b: list[tuple[int, int, int, Any]] = []
    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            continue
        a = bond.GetBeginAtom()
        b = bond.GetEndAtom()
        ia = a.GetIdx()
        ib = b.GetIdx()
        ra = ranks[ia]
        rb = ranks[ib]
        bkey = (ra, rb) if ra <= rb else (rb, ra)
        if bkey in seen_bonds:
            continue
        btype = bond.GetBondType()
        sa = a.GetSymbol()
        sb = b.GetSymbol()
        new_btype = None
        if kind == "reduce_CC":
            if btype == Chem.BondType.DOUBLE and sa == "C" and sb == "C":
                new_btype = Chem.BondType.SINGLE
        elif kind == "oxidise_CC":
            if btype == Chem.BondType.SINGLE and sa == "C" and sb == "C" and a.GetTotalNumHs() > 0 and b.GetTotalNumHs() > 0:
                new_btype = Chem.BondType.DOUBLE
        elif kind in ("alcohol_to_ketone", "ketone_to_alcohol"):
            c, o = (a, b) if sa == "C" else (b, a)
            if not (c.GetSymbol() == "C" and o.GetSymbol() == "O" and o.GetDegree() == 1):
                continue
            if kind == "alcohol_to_ketone" and btype == Chem.BondType.SINGLE and c.GetTotalNumHs() > 0:
                new_btype = Chem.BondType.DOUBLE
            elif kind == "ketone_to_alcohol" and btype == Chem.BondType.DOUBLE:
                if any(nb.GetSymbol() in ("O", "N") and nb.GetIdx() != o.GetIdx() for nb in c.GetNeighbors()):
                    continue
                new_btype = Chem.BondType.SINGLE
        if new_btype is None:
            continue
        seen_bonds.add(bkey)
        cands_b.append((bond.GetIdx(), ia, ib, new_btype))

    if max_prods > 0 and len(cands_b) > max_prods:
        step = len(cands_b) / max_prods
        cands_b = [cands_b[int(i * step)] for i in range(max_prods)]

    out: list[tuple[str, Any, bool]] = []
    for b_idx, ia, ib, new_btype in cands_b:
        rw = Chem.RWMol(mol)
        rw.GetBondWithIdx(b_idx).SetBondType(new_btype)
        for x in (rw.GetAtomWithIdx(ia), rw.GetAtomWithIdx(ib)):
            x.SetNoImplicit(False)
            if not x.GetIsAromatic():
                x.SetNumExplicitHs(0)
        m = rw.GetMol()
        try:
            Chem.SanitizeMol(m)
            s = Chem.MolToSmiles(m, isomericSmiles=False)
        except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
            continue
        if s:
            out.append((s, m, False))
    return out


def _guided_apply_edit_mol(
    mol: Any,
    edit: Any,
    ranks: Sequence[int],
    *,
    is_mega: bool = False,
) -> list[tuple[str, Any, bool]]:
    """Apply a guided edit on a pre-parsed stereo-free ``mol`` with symmetry deduplication."""
    if edit.kind == "attach":
        return _guided_attach_mol(
            mol,
            _GROUP[edit.target],
            ranks,
            max_sites=_GUIDED_MEGA_MAX_ATTACH_SITES if is_mega else 0,
        )
    if edit.kind == "move":
        return _guided_move_mol(
            mol,
            _GROUP[edit.target],
            ranks,
            max_detaches=_GUIDED_MEGA_MAX_MOVE_DETACHES if is_mega else 0,
            max_prods=_GUIDED_MEGA_MAX_MOVE_PRODS if is_mega else 0,
            max_attach_sites=_GUIDED_MEGA_MAX_ATTACH_SITES if is_mega else 0,
        )
    if edit.kind == "detach":
        return [(s, m, False) for s, m in _guided_detach_sym(mol, _GROUP[edit.target], ranks)]
    return _guided_redox_mol(
        mol,
        edit.target,
        ranks,
        max_prods=_GUIDED_MEGA_MAX_REDOX_PRODS if is_mega else 0,
    )


# RDKit packs bit 0 into the low bit. Spec2FP expects it in the high bit of byte 0.
_REVERSE_BITS = bytes(int(f"{byte:08b}"[::-1], 2) for byte in range(256))


def _pack_fp2048_mols_u8(mols: Sequence[Any]) -> np.ndarray:
    """Pack each fingerprint directly into one row, keeping null rows all zero."""
    from rdkit.DataStructs import BitVectToBinaryText

    packed = np.zeros((len(mols), 256), dtype=np.uint8)
    if len(mols):
        gen = _guided_rdkit_helpers()["morgan_gen"]
        output = memoryview(packed).cast("B")
        for i, mol in enumerate(mols):
            if mol is not None:
                row = BitVectToBinaryText(gen.GetFingerprint(mol))
                output[256 * i : 256 * (i + 1)] = row.translate(_REVERSE_BITS)
    return packed


def _is_standard_metric_key_fn(mk_fn: Any) -> bool:
    """Return True when ``mk_fn`` is ``None``, ``casmi.chem.metric_key``, or ``cached_metric_key_fn``."""
    if mk_fn is None or mk_fn is metric_key or type(mk_fn) is CachedMetricKeys:
        return True
    mod = str(getattr(mk_fn, "__module__", "") or "")
    name = str(getattr(mk_fn, "__name__", "") or "")
    return name == "_lookup" and ("v32.input" in mod or "run_v27_bayesian_serve" in mod)


def _guided_graph_bytes(mol: Any) -> bytes | None:
    """Exact atom-ordered graph of a stereo-free generated product, without cached properties.

    RDKit's default pickle can round coordinates. Never use it for a conformer.
    A failed comparison just leaves the original second InChI computation in place.
    """
    try:
        return None if mol.GetNumConformers() else mol.ToBinary()
    except (ValueError, RuntimeError):
        return None


def _fast_guided_metric_key(
    mol: Any,
    p_smi: str,
    mk_fn: Any,
    *,
    use_fast_mk: bool,
    seen_mk: set[str],
    mk_to_c3_row: Mapping[str, Any],
    seed_mks: set[str],
) -> tuple[str, bool]:
    """Resolve canonical 14-char metric_key quickly; returns ``(mk, skip_immediately)``.

    1. Tautomer-inert molecules (verified 0/20,000 errors): returns stereo-free InChIKey14 (~0.25 ms).
    2. Already-seen non-C3 DB collisions or self-edits: returns ``skip_immediately=True`` before
       running tautomer enumeration.
    3. Heavy/multi-site molecules (``>= 7`` carbonyl/amide sites or ``>= 78`` heavy atoms): uses
       bounded ``tautomer_enumerator(32)`` (~5 ms vs 200-750 ms).
    4. All other tautomerizable molecules: uses ``tautomer_enumerator(128)`` (exact for every molecule
       with < 128 tautomers, verified 84/84 = 100% parity across all eval_1012 guided truth hits,
       8x faster on poly-phenolic anthraquinones).
    """
    if not use_fast_mk:
        mk = (mk_fn(p_smi) or "")[:14]
        return mk, False

    from rdkit import Chem

    try:
        ik14 = (Chem.MolToInchiKey(mol) or "")[:14]
    except (ValueError, RuntimeError):
        return "", True
    if not ik14:
        return "", True
    if (ik14 in seen_mk and ik14 not in mk_to_c3_row) or (len(seed_mks) == 1 and ik14 in seed_mks):
        return ik14, True

    helpers = _guided_rdkit_helpers()
    inert = True
    for pat in helpers["reactive_pats"]:
        if mol.HasSubstructMatch(pat):
            inert = False
            break
    if inert:
        return ik14, False

    n_sites = len(mol.GetSubstructMatches(helpers["taut_site_pat"])) + len(
        mol.GetSubstructMatches(helpers["amide_site_pat"])
    )
    te = (
        helpers["fast_te"]
        if (n_sites >= _GUIDED_TAUT_SITE_FAST_THRESHOLD or mol.GetNumHeavyAtoms() >= _GUIDED_MEGA_HEAVY_ATOMS)
        else helpers["bounded_te"]
    )
    try:
        graph = _guided_graph_bytes(mol)
        canon = te.Canonicalize(mol)
        if graph is not None and _guided_graph_bytes(canon) == graph:
            return ik14, False
        mk_can = (Chem.MolToInchiKey(canon) or "")[:14]
        return (mk_can or ik14), False
    except (ValueError, RuntimeError):
        return ik14, False

_MOVE_REGIO_EDIT_NAMES: tuple[str, ...] = (
    "move:methyl",
    "move:hydroxyl",
    "move:methoxy",
    "move:hexose",
    "move:acetyl",
    "move:prenyl",
)
_MOVE_REGIO_EDITS: tuple[Any, ...] = tuple(e for e in EDITS if e.name in _MOVE_REGIO_EDIT_NAMES)

# All 11 original `casmi.generate.guided` edits + 6 high-yield NP tailoring attach ops (17 edits, 13 unique deltas).
GUIDED_EDIT_NAMES: tuple[str, ...] = (
    "attach:methyl",
    "attach:hydroxyl",
    "attach:methoxy",
    "attach:acetyl",
    "redox:reduce_CC",
    "redox:oxidise_CC",
    "redox:alcohol_to_ketone",
    "redox:ketone_to_alcohol",
    "move:methyl",
    "move:hydroxyl",
    "move:methoxy",
    "attach:hexose",
    "attach:pentose",
    "attach:deoxyhexose",
    "attach:glucuronide",
    "attach:prenyl",
    "attach:malonyl",
)
GUIDED_EDITS: tuple[Any, ...] = tuple(e for e in EDITS if e.name in GUIDED_EDIT_NAMES)
GUIDED_EDITS_BY_DELTA: dict[float, tuple[Any, ...]] = {}
for _ged in GUIDED_EDITS:
    _dk = round(float(_ged.mass), 6)
    GUIDED_EDITS_BY_DELTA[_dk] = (*GUIDED_EDITS_BY_DELTA.get(_dk, ()), _ged)
GUIDED_DELTAS: tuple[float, ...] = tuple(sorted(GUIDED_EDITS_BY_DELTA.keys()))


def sret_to_seed_weight(s_ret: float, *, floor: float = 0.05) -> float:
    """Map unbounded ``Spec2FP-v4`` ``s_ret`` to a monotone positive seed weight in ``[floor, 1.0)``."""
    x = max(-40.0, min(40.0, 0.25 * float(s_ret)))
    return max(float(floor), 1.0 / (1.0 + math.exp(-x)))


def _hybrid_rerank_brics_indices(n: int, s_ret: np.ndarray, k_bud: int) -> list[int]:
    n_i = int(n)
    k = min(max(0, int(k_bud)), n_i)
    if k <= 0:
        return []
    if n_i <= k:
        return list(range(n_i))
    k_heur = min(k, max(1, (k * 3 + 10) // 11))
    selected: list[int] = list(range(k_heur))
    picked: set[int] = set(selected)
    s_arr = np.asarray(s_ret, dtype=np.float64)
    s_order = sorted(
        range(n_i),
        key=lambda idx: (-(s_arr[idx] if math.isfinite(float(s_arr[idx])) else -1e18), idx),
    )
    for idx in s_order:
        if len(selected) >= k:
            break
        if idx not in picked:
            picked.add(idx)
            selected.append(idx)
    return selected


def effective_neutral_masses(
    cands: Sequence[Mapping[str, Any]],
    neutral_mass: float | None,
    *,
    use_alt_mass: bool = False,
) -> np.ndarray:
    """Return candidate neutral masses, using ``charge_adj_mass`` for charged ions when closer to ``neutral_mass``."""
    masses = np.array([float(c.get("exact_mass") or 0.0) for c in cands], dtype=np.float64)
    if neutral_mass is None or not math.isfinite(neutral_mass):
        return masses
    nm = float(neutral_mass)
    for i, c in enumerate(cands):
        cam = c.get("charge_adj_mass")
        if cam is not None:
            cam_f = float(cam)
            target = nm
            if use_alt_mass and c.get("is_alt_precursor_hyp"):
                alt = float(c.get("hyp_neutral_mass") or 0.0)
                if math.isfinite(alt) and alt > 1.0:
                    target = alt
            if math.isfinite(cam_f) and cam_f > 0.0 and abs(cam_f - target) < abs(masses[i] - target):
                masses[i] = cam_f
    return masses


def compute_bag_iso_ppm_scores(
    bag: CleanQueryBag,
    cands: Sequence[Mapping[str, Any]],
    iso_obs: Any,
    *,
    ppm_offset: float = 0.0,
    sigma_ppm: float = 2.0,
    precursor_hyp_cfg: PrecursorHypConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(log_p_iso, log_p_ppm)`` arrays for ``cands`` on ``bag``."""
    n = len(cands)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    formulas = [str(c.get("formula") or "") for c in cands]
    use_ions = precursor_hyp_cfg is not None and precursor_hyp_cfg.precursor_physics == OBSERVED_ION_POLICY
    masses = effective_neutral_masses(cands, bag.neutral_mass, use_alt_mass=use_ions)

    log_p_iso = np.zeros(n, dtype=np.float64)
    if iso_obs is not None and iso_obs.m0_present:
        elem11 = np.zeros((n, 11), dtype=np.float64)
        has_f = np.zeros(n, dtype=np.bool_)
        for i, f in enumerate(formulas):
            if f:
                try:
                    elem11[i] = formula_to_elem11(f)
                    has_f[i] = True
                except Exception:
                    pass
        if has_f.any():
            ad_groups: dict[str, list[int]] = {}
            for i in range(n):
                if not has_f[i]:
                    continue
                htype = str(cands[i].get("precursor_hyp_type") or "declared")
                if htype in ISOTOPE_SHIFT_HYP_TYPES:
                    continue
                eff_ad = str(cands[i].get("hyp_adduct") or bag.adduct)
                ad_groups.setdefault(eff_ad, []).append(i)
            for eff_ad, idxs in ad_groups.items():
                idx_arr = np.asarray(idxs, dtype=np.int64)
                log_p_iso[idx_arr] = log_p_iso_batch(
                    iso_obs, elem11[idx_arr], adduct=eff_ad, cfg=IsotopeLikelihoodConfig()
                )

    log_p_ppm = np.zeros(n, dtype=np.float64)
    pmz_scans = [(float(s.precursor_mz), s.adduct) for s in bag.scans if s.precursor_mz is not None]
    if pmz_scans and bag.neutral_mass is not None:
        pmz_list = [p for p, _ in pmz_scans]
        add_list = [a for _, a in pmz_scans]
        decl_idx = np.asarray(
            [i for i, c in enumerate(cands) if int(c.get("is_alt_precursor_hyp") or 0) == 0 and masses[i] > 0.0],
            dtype=np.int64,
        )
        if decl_idx.size > 0:
            lp = log_p_ppm_bag(
                pmz_list,
                masses[decl_idx],
                add_list,
                delta_ppm_offset=ppm_offset,
                sigma_ppm=sigma_ppm,
            )
            log_p_ppm[decl_idx] = np.asarray(lp, dtype=np.float64)
        if use_ions:
            channels: dict[tuple[str, str], list[int]] = {}
            for i, c in enumerate(cands):
                if int(c.get("is_alt_precursor_hyp") or 0) and masses[i] > 0.0:
                    if not precursor_hyp_cfg.enable_alt_hypotheses:
                        raise ValueError("Alternative precursor in declared-only scoring")
                    channel = (str(c.get("precursor_hyp_type") or ""), str(c.get("hyp_adduct") or ""))
                    channels.setdefault(channel, []).append(i)
            for (kind, adduct), indices in channels.items():
                log_p_ppm[indices] = observed_ion_log_ppm(
                    bag, masses[indices], kind, adduct, ppm_offset=ppm_offset, sigma_ppm=sigma_ppm
                )
            return log_p_iso, log_p_ppm
        sig = max(float(sigma_ppm), 0.5)
        for i, c in enumerate(cands):
            if int(c.get("is_alt_precursor_hyp") or 0) != 0 and masses[i] > 0.0:
                h_nm = float(c.get("hyp_neutral_mass") or 0.0)
                if math.isfinite(h_nm) and h_nm > 1.0:
                    cal_h = recalibrate_mass(h_nm, ppm_offset)
                    ppm_err = (masses[i] - cal_h) / max(cal_h, 1.0) * 1e6
                    log_p_ppm[i] = -2.5 * math.log1p((ppm_err / sig) ** 2 / 4.0)
    return log_p_iso, log_p_ppm


def extract_brics_peaks_and_nls(bag: CleanQueryBag, *, max_peaks: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Extract sorted top-``max_peaks`` MS2 fragment peaks and neutral losses for BRICS scoring."""
    ad_scans = [s for s in bag.scans if s.adduct == bag.adduct and s.clean_mzs.size > 0]
    if not ad_scans:
        ad_scans = [s for s in bag.scans if s.clean_mzs.size > 0]
    if not ad_scans:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    mzs_l: list[np.ndarray] = []
    ints_l: list[np.ndarray] = []
    nls_l: list[np.ndarray] = []
    nl_ints_l: list[np.ndarray] = []
    for sc in ad_scans:
        m = sc.clean_mzs
        y = sc.clean_ints
        mzs_l.append(m)
        ints_l.append(y)
        if sc.precursor_mz is not None and math.isfinite(sc.precursor_mz):
            nl = float(sc.precursor_mz) - m
            ok = nl > 1.0
            if np.any(ok):
                nls_l.append(nl[ok])
                nl_ints_l.append(y[ok])
    p_m = np.concatenate(mzs_l)
    p_y = np.concatenate(ints_l)
    if p_m.size > max_peaks:
        top = np.argpartition(p_y, -max_peaks)[-max_peaks:]
        p_m, p_y = p_m[top], p_y[top]
    ord_p = np.argsort(p_m)
    peaks = np.column_stack((p_m[ord_p], p_y[ord_p])).astype(np.float64)
    if nls_l:
        n_m = np.concatenate(nls_l)
        n_y = np.concatenate(nl_ints_l)
        if n_m.size > max_peaks:
            top_n = np.argpartition(n_y, -max_peaks)[-max_peaks:]
            n_m, n_y = n_m[top_n], n_y[top_n]
        ord_n = np.argsort(n_m)
        nls = np.column_stack((n_m[ord_n], n_y[ord_n])).astype(np.float64)
    else:
        nls = np.zeros((0, 2), dtype=np.float64)
    return peaks, nls


def generate_adm_candidates_for_bag(
    target_mass: float,
    *,
    modcos_seeds: Sequence[AnalogSeed],
    spec2fp_op_donors: Sequence[tuple[str, float]] = (),
    seen_mk: set[str],
    mk_fn: Any = None,
    ppm_tol: float = 20.0,
    c3_max_candidates: int = 48,
    spec2fp_scorer: Spec2FPv4WindowScorer | None = None,
    spec2fp_enc: QuerySpec2FPEncoding | None = None,
    candidate_formulas: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate 0-GPU ``analog_delta_m`` C3 candidates from modcos + equal per-delta Spec2FP-v4 donors."""
    if c3_max_candidates <= 0 or not math.isfinite(float(target_mass)):
        return []
    seeds: list[AnalogSeed] = []
    seen_smi: set[str] = set()
    for sd in modcos_seeds:
        if sd.smiles and sd.smiles not in seen_smi:
            seen_smi.add(sd.smiles)
            seeds.append(sd)
    for smi, s_ret_val in spec2fp_op_donors:
        if smi and smi not in seen_smi:
            seen_smi.add(smi)
            seeds.append(
                AnalogSeed(
                    smiles=smi,
                    sim=sret_to_seed_weight(s_ret_val, floor=0.05),
                    source="spec2fp_op",
                )
            )
    if not seeds:
        return []

    use_s2fp = (spec2fp_scorer is not None) and (spec2fp_enc is not None)
    c3_cands = generate_analog_delta_m_candidates(
        target_mass=float(target_mass),
        seeds=seeds,
        candidate_formulas=candidate_formulas if candidate_formulas else None,
        ppm_tol=ppm_tol,
        max_seeds=len(seeds),
        max_candidates=(0 if use_s2fp else int(c3_max_candidates)),
        max_per_seed_op=(24 if use_s2fp else 32),
        canonicalize_tautomers=(not use_s2fp),
    )
    # These producers already discarded the edited graph. A prefilled
    # key cannot rescue a spelling that would score an all-zero mask.
    novel = [
        c3 for c3 in c3_cands
        if c3.metric_key not in seen_mk and c3.ik14 not in seen_mk and drawing_morgan(c3.smiles) is not None
    ]
    if not novel:
        return []

    s_ret_vals: np.ndarray | None = None
    if use_s2fp:
        assert spec2fp_scorer is not None and spec2fp_enc is not None
        fp_u64, _ = pack_fp2048([c3.smiles for c3 in novel])
        s_ret_vals = spec2fp_scorer.score_fp_u64(spec2fp_enc, fp_u64)
        order = sorted(
            range(len(novel)),
            key=lambda i: (-(float(s_ret_vals[i]) if math.isfinite(float(s_ret_vals[i])) else -1e18), -float(novel[i].score), i),
        )
    else:
        order = list(range(len(novel)))

    out: list[dict[str, Any]] = []
    for idx in order:
        if len(out) >= int(c3_max_candidates):
            break
        c3 = novel[idx]
        mk = (mk_fn(c3.smiles) if mk_fn is not None else c3.metric_key) or c3.metric_key
        mk = str(mk)[:14]
        if not mk or mk in seen_mk:
            continue
        seen_mk.add(mk)
        row: dict[str, Any] = {
            "smiles": str(c3.smiles),
            "metric_key": mk,
            "ik14": str(c3.ik14 or mk)[:14],
            "formula": str(c3.formula or ""),
            "exact_mass": float(c3.exact_mass),
            "route": "analog_delta_m",
            "in_coconut_or_lotus": 0.0,
            "n_curated_dbs": 0.0,
            "pc_lit": 0.0,
            "synonyms": 0.0,
            "n_cids": 0.0,
            "is_c3": 1.0,
            "in_analog_delta_m": 1.0,
            "in_brics": 0.0,
            "in_move_regio": 0.0,
            "in_beam2step": 0.0,
            "in_isorefine": 0.0,
            "in_guided": 0.0,
            "c3_seed_sim": float(c3.seed_sim),
            "c3_op_prior": float(c3.op_prior),
            "c3_n_support": float(c3.n_supporting_seeds),
            "c3_brics_synthon_freq": 0.0,
            "c3_brics_core_retention": 0.0,
            "c3_gen_score": float(c3.score),
            "s_c1": 0.0,
        }
        if s_ret_vals is not None:
            row["s_ret"] = float(s_ret_vals[idx])
        out.append(row)
    return out


def _regio_cores(mol: Any, group: Group, neighbors: Sequence[Sequence[int]]) -> Iterator[str]:
    """Exact detach for a connected group, checking only the matched atoms' boundary.

    A match equals the whole side of a cut iff the root has one external bond
    and no other matched atom has one. This avoids a graph walk per possible cut.
    Retain the same match limit, host, bond, sanitization and stereo as edits.detach.
    """
    from rdkit import Chem

    seen: set[tuple[int, int]] = set()
    for match in mol.GetSubstructMatches(_PATTERNS[group.name], uniquify=False, maxMatches=10000):
        root = match[0]
        side = frozenset(match)
        outside = [nb for nb in neighbors[root] if nb not in side]
        if len(outside) != 1:
            continue
        anchor = outside[0]
        if (root, anchor) in seen or mol.GetAtomWithIdx(anchor).GetSymbol() not in group.hosts:
            continue
        if any(nb not in side for atom in match[1:] for nb in neighbors[atom]):
            continue
        bond = mol.GetBondBetweenAtoms(root, anchor)
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        seen.add((root, anchor))
        sub = Chem.RWMol(mol)
        for idx in sorted(side, reverse=True):
            sub.RemoveAtom(idx)
        atom = sub.GetAtomWithIdx(anchor - sum(idx < anchor for idx in side))
        atom.SetNoImplicit(False)
        if atom.GetIsAromatic() and atom.GetSymbol() == "N":
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
        smi = _sanitized(sub)
        if smi is not None:
            yield smi


def _regio_moves(seed_smi: str, attachments: dict[tuple[str, str], set[str]]) -> list[set[str]]:
    """Match apply_edit for each move, sharing parses and identical cores within a query."""
    from rdkit import Chem

    products = [set() for _ in _MOVE_REGIO_EDITS]
    try:
        mol = Chem.MolFromSmiles(seed_smi)
        if mol is None:
            return products
        canonical = Chem.MolToSmiles(mol)
        neighbors = tuple(tuple(nb.GetIdx() for nb in atom.GetNeighbors()) for atom in mol.GetAtoms())
    except Exception:
        return products
    for edit, out in zip(_MOVE_REGIO_EDITS, products, strict=True):
        group = _GROUP[edit.target]
        try:
            for smi in _regio_cores(mol, group, neighbors):
                key = (group.name, smi)
                if key not in attachments:
                    stripped = Chem.MolFromSmiles(smi)
                    attachments[key] = set(attach(stripped, group)) if stripped is not None else set()
                out.update(attachments[key])
            out.discard(canonical)
        except Exception:
            # Preserve the caller's original per-edit failure boundary.
            out.clear()
    return products


def generate_move_regioisomers_for_bag(
    db_cands: Sequence[Mapping[str, Any]],
    *,
    seen_mk: set[str],
    mk_fn: Any,
    top_seeds: int = 5,
    top_k: int = 16,
    spec2fp_scorer: Spec2FPv4WindowScorer | None = None,
    spec2fp_enc: QuerySpec2FPEncoding | None = None,
    db_pass1_scores: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Generate Δmass=0 6-op ``move:*`` regioisomer C3 candidates from top Pass-1 DB seeds."""
    if top_seeds <= 0 or top_k <= 0 or not db_cands or not _MOVE_REGIO_EDITS:
        return []
    scored_seeds: list[tuple[float, float, str, Mapping[str, Any]]] = []
    for idx_c, c in enumerate(db_cands):
        if float(c.get("is_c3") or 0.0) > 0.5:
            continue
        p1_f = (
            float(db_pass1_scores[idx_c])
            if (db_pass1_scores is not None and idx_c < db_pass1_scores.size and math.isfinite(float(db_pass1_scores[idx_c])))
            else -1e9
        )
        sr = c.get("s_ret")
        sr_f = float(sr) if (sr is not None and math.isfinite(float(sr))) else -1e9
        scored_seeds.append((p1_f, sr_f, str(c.get("metric_key") or ""), c))
    if not scored_seeds:
        return []
    scored_seeds.sort(key=lambda t: (-t[0], -t[1], t[2]))
    seeds = [t[3] for t in scored_seeds[: int(top_seeds)]]

    raw_prods: list[tuple[str, Mapping[str, Any]]] = []
    seen_prod_smi: set[str] = set()
    attachments: dict[tuple[str, str], set[str]] = {}
    for seed in seeds:
        seed_smi = str(seed.get("smiles") or "").strip()
        if not seed_smi:
            continue
        seen_prod_smi.add(seed_smi)
        for prods in _regio_moves(seed_smi, attachments):
            for prod_smi in sorted(prods):
                if not prod_smi or prod_smi in seen_prod_smi:
                    continue
                seen_prod_smi.add(prod_smi)
                raw_prods.append((prod_smi, seed))
    if not raw_prods:
        return []

    s_ret_by_idx: np.ndarray | None = None
    if spec2fp_scorer is not None and spec2fp_enc is not None:
        fp_u64, _ = pack_fp2048([p[0] for p in raw_prods])
        s_ret_by_idx = spec2fp_scorer.score_fp_u64(spec2fp_enc, fp_u64)
        order = sorted(range(len(raw_prods)), key=lambda i: (-float(s_ret_by_idx[i]), raw_prods[i][0]))
    else:
        order = sorted(range(len(raw_prods)), key=lambda i: raw_prods[i][0])

    kept: list[dict[str, Any]] = []
    local_seen: set[str] = set()
    for idx_r in order:
        if len(kept) >= int(top_k):
            break
        prod_smi, seed = raw_prods[idx_r]
        seed_mk = str(seed.get("metric_key") or "")
        mk = (mk_fn(prod_smi) or "")[:14]
        if not mk or mk == seed_mk or mk in seen_mk or mk in local_seen:
            continue
        local_seen.add(mk)
        seen_mk.add(mk)
        sw = sret_to_seed_weight(float(seed.get("s_ret") or 0.0), floor=0.1)
        row_m: dict[str, Any] = {
            "smiles": prod_smi,
            "metric_key": mk,
            "ik14": mk,
            "formula": str(seed.get("formula") or ""),
            "exact_mass": float(seed.get("exact_mass") or 0.0),
            "route": "move_regio",
            "is_c3": 1.0,
            "in_analog_delta_m": 0.0,
            "in_brics": 0.0,
            "in_move_regio": 1.0,
            "in_beam2step": 0.0,
            "in_isorefine": 0.0,
            "in_guided": 0.0,
            "c3_seed_sim": sw,
            "c3_op_prior": 0.85,
            "c3_n_support": 1.0,
            "c3_brics_synthon_freq": 0.0,
            "c3_brics_core_retention": 1.0,
            "c3_gen_score": 0.85 * sw,
            "in_coconut_or_lotus": 0.0,
            "n_curated_dbs": 0.0,
            "pc_lit": 0.0,
            "synonyms": 0.0,
            "n_cids": 0.0,
            "s_c1": 0.0,
        }
        if s_ret_by_idx is not None:
            row_m["s_ret"] = float(s_ret_by_idx[idx_r])
        kept.append(row_m)
    return kept


def generate_beam2step_candidates_for_bag(
    bag: CleanQueryBag,
    *,
    db_cands: Sequence[dict[str, Any]],
    analog_seeds: Sequence[tuple[str, float]],
    top_forms: Sequence[str],
    cands: list[dict[str, Any]],
    seen_mk: set[str],
    mk_fn: Any,
    spec2fp_scorer: Spec2FPv4WindowScorer | None = None,
    spec2fp_enc: QuerySpec2FPEncoding | None = None,
    top_k: int = 32,
    db_pass1_scores: np.ndarray | None = None,
    inter_seeds_out: list[tuple[str, float]] | None = None,
    extra_c3_cands: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Generate formula-exact 2-step biosynthetic beam C3 candidates (``enable_brics_step2=False``)."""
    if top_k <= 0 or spec2fp_scorer is None or spec2fp_enc is None:
        return []
    fast_scorer = Spec2FPv4FastScorer.from_window_scorer(spec2fp_scorer)
    seeds: list[BeamSeed] = []
    seen_smi: set[str] = set()
    scored_db: list[tuple[float, float, str, dict[str, Any]]] = []
    for idx_c, c in enumerate(db_cands):
        if float(c.get("is_c3") or 0.0) > 0.5 or not c.get("smiles"):
            continue
        p1_f = (
            float(db_pass1_scores[idx_c])
            if (db_pass1_scores is not None and idx_c < db_pass1_scores.size and math.isfinite(float(db_pass1_scores[idx_c])))
            else -1e9
        )
        sr = c.get("s_ret")
        sr_f = float(sr) if (sr is not None and math.isfinite(float(sr))) else -1e9
        scored_db.append((p1_f, sr_f, str(c.get("metric_key") or ""), c))
    scored_db.sort(key=lambda t: (-t[0], -t[1], t[2]))

    eff_forms: list[str] = []
    if db_pass1_scores is not None and scored_db:
        best_by_form: dict[str, float] = {}
        for p1_f, sr_f, _mk, c in scored_db:
            fm = str(c.get("formula") or "").strip()
            if fm and fm not in best_by_form:
                best_by_form[fm] = p1_f if p1_f > -1e8 else sr_f
        eff_forms = [f for f, _ in sorted(best_by_form.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
    if not eff_forms:
        eff_forms = [str(f) for f in top_forms[:3] if f]
    if not eff_forms:
        return []

    for p1_f, sr_f, _mk, c in scored_db[:6]:
        smi = str(c["smiles"])
        if smi not in seen_smi:
            seen_smi.add(smi)
            sc = sr_f if sr_f > -1e8 else (p1_f if p1_f > -1e8 else 0.0)
            seeds.append(BeamSeed(smiles=smi, score=sc, source="db"))
    for smi, sim in analog_seeds[:6]:
        if smi and smi not in seen_smi:
            seen_smi.add(smi)
            seeds.append(BeamSeed(smiles=str(smi), score=float(sim), source="analog"))
    if not seeds:
        return []

    peaks_arr, nls_arr = extract_brics_peaks_and_nls(bag)
    try:
        props = generate_beam_2step_candidates(
            seeds=seeds,
            target_formulas=eff_forms,
            scorer=fast_scorer,
            z_spec=spec2fp_enc.z_spec,
            z_rank=spec2fp_enc.z_rank,
            brics_index=None,
            peaks=peaks_arr if peaks_arr.shape[0] > 0 else None,
            neutral_losses=nls_arr if nls_arr.shape[0] > 0 else None,
            top_k=int(top_k),
            enable_brics_step2=False,
            inter_seeds_out=inter_seeds_out,
        )
    except Exception:
        return []

    mk_to_c3_row: dict[str, dict[str, Any]] = {
        str(c["metric_key"])[:14]: c for c in cands if float(c.get("is_c3") or 0.0) > 0.5
    }
    for c_ex in extra_c3_cands:
        if float(c_ex.get("is_c3") or 0.0) > 0.5 and c_ex.get("metric_key"):
            mk_to_c3_row.setdefault(str(c_ex["metric_key"])[:14], c_ex)

    novel: list[dict[str, Any]] = []
    for p in props:
        mk = (str(p.metric_key or "") or (mk_fn(p.smiles) or ""))[:14]
        if not mk:
            continue
        if mk in mk_to_c3_row:
            row_ex = mk_to_c3_row[mk]
            row_ex["in_beam2step"] = 1.0
            row_ex["c3_gen_score"] = max(float(row_ex.get("c3_gen_score") or 0.0), float(p.prior_bonus))
            continue
        if mk in seen_mk:
            continue
        seen_mk.add(mk)
        novel.append(
            {
                "smiles": str(p.smiles),
                "metric_key": mk,
                "ik14": str(p.ik14 or mk)[:14],
                "formula": str(p.formula or ""),
                "exact_mass": float(p.exact_mass),
                "route": "beam2step",
                "in_coconut_or_lotus": 0.0,
                "n_curated_dbs": 0.0,
                "pc_lit": 0.0,
                "synonyms": 0.0,
                "n_cids": 0.0,
                "is_c3": 1.0,
                "in_analog_delta_m": 0.0,
                "in_brics": 0.0,
                "in_move_regio": 0.0,
                "in_beam2step": 1.0,
                "in_isorefine": 0.0,
                "in_guided": 0.0,
                "c3_seed_sim": 0.0,
                "c3_op_prior": float(p.prior_bonus),
                "c3_n_support": 1.0,
                "c3_brics_synthon_freq": 0.0,
                "c3_brics_core_retention": 0.0,
                "c3_gen_score": float(p.prior_bonus),
                "s_ret": float(p.s_ret),
                "s_c1": 0.0,
            }
        )
    return novel


def generate_brics_candidates_for_bag(
    bag: CleanQueryBag,
    *,
    brics_index: BRICSSynthonIndex,
    cands: list[dict[str, Any]],
    seen_mk: set[str],
    adm_mk_to_idx: dict[str, int],
    mk_fn: Any,
    analog_seeds: Sequence[tuple[str, float]],
    spec2fp_brics_seeds: Sequence[tuple[str, float]] = (),
    db_pass1_scores: np.ndarray | None = None,
    top_forms_fallback: Sequence[str] = (),
    brics_max_candidates: int = 64,
    spec2fp_scorer: Spec2FPv4WindowScorer | None = None,
    spec2fp_enc: QuerySpec2FPEncoding | None = None,
    extra_seeds: Sequence[tuple[str, float]] = (),
    extra_c3_cands: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Single Pass-2 BRICS assembly receiving Pass-1 DB seeds + analog seeds + Beam-2Step intermediates."""
    if brics_max_candidates <= 0 or bag.neutral_mass is None:
        return []
    use_s2fp = (spec2fp_scorer is not None) and (spec2fp_enc is not None)

    db_ranked: list[tuple[float, float, str, dict[str, Any]]] = []
    for idx_c, c in enumerate(cands):
        if float(c.get("is_c3") or 0.0) > 0.5:
            continue
        p1_f = (
            float(db_pass1_scores[idx_c])
            if (db_pass1_scores is not None and idx_c < db_pass1_scores.size and math.isfinite(float(db_pass1_scores[idx_c])))
            else -1e9
        )
        sr_f = float(c["s_ret"]) if (c.get("s_ret") is not None and math.isfinite(float(c["s_ret"]))) else -1e9
        db_ranked.append((p1_f, sr_f, str(c.get("metric_key") or ""), c))
    db_ranked.sort(key=lambda t: (-t[0], -t[1], t[2]))

    brics_forms: list[str] = []
    for _, _, _, c in db_ranked:
        fm = str(c.get("formula") or "").strip()
        if fm and fm not in brics_forms:
            brics_forms.append(fm)
            if len(brics_forms) >= 2:
                break
    for fm in top_forms_fallback:
        fms = str(fm or "").strip()
        if fms and fms not in brics_forms:
            brics_forms.append(fms)
            if len(brics_forms) >= 2:
                break
    if not brics_forms:
        return []

    seeds: list[BricsAnalogSeed] = []
    seen_seed_smi: set[str] = set()
    for smi, sim in analog_seeds[:8]:
        if smi and smi not in seen_seed_smi:
            seen_seed_smi.add(smi)
            seeds.append(BricsAnalogSeed(smiles=str(smi), weight=max(0.1, float(sim)), source="clean_lib"))
    for smi, sr in spec2fp_brics_seeds[:8]:
        if smi and smi not in seen_seed_smi:
            seen_seed_smi.add(smi)
            seeds.append(
                BricsAnalogSeed(smiles=str(smi), weight=sret_to_seed_weight(sr, floor=0.25), source="spec2fp_lib")
            )
    for idx_db, (_, _, _, c) in enumerate(db_ranked[:8]):
        smi = str(c.get("smiles") or "").strip()
        if smi and smi not in seen_seed_smi:
            seen_seed_smi.add(smi)
            seeds.append(BricsAnalogSeed(smiles=smi, weight=max(0.25, 1.0 - 0.08 * idx_db), source="db_pass1"))
    for smi, sr in extra_seeds[:12]:
        if smi and smi not in seen_seed_smi:
            seen_seed_smi.add(smi)
            seeds.append(
                BricsAnalogSeed(smiles=str(smi), weight=sret_to_seed_weight(sr, floor=0.25), source="beam_inter")
            )
    if not seeds:
        return []

    peaks_arr, nls_arr = extract_brics_peaks_and_nls(bag)
    mk_to_c3_row: dict[str, dict[str, Any]] = {
        str(c["metric_key"])[:14]: c for c in cands if float(c.get("is_c3") or 0.0) > 0.5
    }
    for c_ex in extra_c3_cands:
        if float(c_ex.get("is_c3") or 0.0) > 0.5 and c_ex.get("metric_key"):
            mk_to_c3_row.setdefault(str(c_ex["metric_key"])[:14], c_ex)

    b1 = min(44, int(brics_max_candidates))
    b2 = max(0, min(20, int(brics_max_candidates) - b1))
    budgets = [b1, b2] if len(brics_forms) >= 2 else [int(brics_max_candidates)]

    new_rows: list[dict[str, Any]] = []
    for fm, k_bud in zip(brics_forms, budgets, strict=False):
        if k_bud <= 0:
            continue
        parsed_f = parse_formula(fm)
        if not parsed_f:
            continue
        em = float(formula_mass(parsed_f))
        asm_pool = max(int(k_bud), DEFAULT_BRICS_PRE_RERANK_POOL) if use_s2fp else int(k_bud)
        asm_recipes = max(int(DEFAULT_BRICS_MAX_RECIPES), asm_pool * 2) if use_s2fp else 120
        assembled = assemble_brics_synthons(
            brics_index,
            target_formula=fm,
            seeds=seeds,
            peaks=peaks_arr if peaks_arr.shape[0] > 0 else None,
            neutral_losses=nls_arr if nls_arr.shape[0] > 0 else None,
            top_k=asm_pool,
            exclude_keys=seen_mk - set(mk_to_c3_row.keys()) - set(adm_mk_to_idx.keys()),
            enable_3synthon=False,
            max_recipes_to_assemble=asm_recipes,
            max_per_core_emit=(8 if use_s2fp else 4),
            use_tautomer_metric_key=(not use_s2fp),
            exclude_input_seeds=True,
            pre_rerank_pool=asm_pool,
        )
        # Filter before the BRICS quota and hybrid rerank, as with ADM.
        assembled = [a for a in assembled if drawing_morgan(a.smiles) is not None]
        if not assembled:
            continue
        s_ret_br: np.ndarray | None = None
        if use_s2fp:
            assert spec2fp_scorer is not None and spec2fp_enc is not None
            fp_u64, _ = pack_fp2048([a.smiles for a in assembled])
            s_ret_br = spec2fp_scorer.score_fp_u64(spec2fp_enc, fp_u64)
            pick_idxs = _hybrid_rerank_brics_indices(len(assembled), s_ret_br, k_bud)
        else:
            pick_idxs = list(range(min(len(assembled), k_bud)))

        added_f = 0
        for idx_a in pick_idxs:
            if added_f >= k_bud:
                break
            a = assembled[idx_a]
            key0 = str(a.metric_key or "")[:14]
            mk = ((mk_fn(str(a.smiles)) or key0)[:14]) if (use_s2fp or not key0) else key0
            if not mk:
                continue
            n_sup = float(getattr(a, "n_seed_consensus", 1.0))
            syn_lf = float(math.log1p(max(0, int(getattr(a, "synthon_freq", 0)))))
            core_ret = float(getattr(a, "core_retention", 0.0))
            gen_sc = core_ret * min(1.0, syn_lf / 5.0)
            if mk in mk_to_c3_row:
                row_ex = mk_to_c3_row[mk]
                row_ex["in_brics"] = 1.0
                row_ex["c3_n_support"] = float(row_ex.get("c3_n_support") or 0.0) + n_sup
                row_ex["c3_brics_synthon_freq"] = max(float(row_ex.get("c3_brics_synthon_freq") or 0.0), syn_lf)
                row_ex["c3_brics_core_retention"] = max(float(row_ex.get("c3_brics_core_retention") or 0.0), core_ret)
                row_ex["c3_gen_score"] = max(float(row_ex.get("c3_gen_score") or 0.0), gen_sc)
                continue
            if mk in adm_mk_to_idx:
                row_ex = cands[adm_mk_to_idx[mk]]
                row_ex["in_brics"] = 1.0
                row_ex["c3_n_support"] = float(row_ex.get("c3_n_support") or 0.0) + n_sup
                row_ex["c3_brics_synthon_freq"] = max(float(row_ex.get("c3_brics_synthon_freq") or 0.0), syn_lf)
                row_ex["c3_brics_core_retention"] = max(float(row_ex.get("c3_brics_core_retention") or 0.0), core_ret)
                continue
            if mk in seen_mk:
                continue
            seen_mk.add(mk)
            row_b: dict[str, Any] = {
                "smiles": str(a.smiles),
                "metric_key": mk,
                "ik14": (key0 or mk)[:14],
                "formula": fm,
                "exact_mass": em,
                "route": "brics",
                "in_coconut_or_lotus": 0.0,
                "n_curated_dbs": 0.0,
                "pc_lit": 0.0,
                "synonyms": 0.0,
                "n_cids": 0.0,
                "is_c3": 1.0,
                "in_analog_delta_m": 0.0,
                "in_brics": 1.0,
                "in_move_regio": 0.0,
                "in_beam2step": 0.0,
                "in_isorefine": 0.0,
                "in_guided": 0.0,
                "c3_seed_sim": 0.0,
                "c3_op_prior": 0.0,
                "c3_n_support": n_sup,
                "c3_brics_synthon_freq": syn_lf,
                "c3_brics_core_retention": core_ret,
                "c3_gen_score": gen_sc,
                "s_c1": 0.0,
            }
            if s_ret_br is not None:
                row_b["s_ret"] = float(s_ret_br[idx_a])
            new_rows.append(row_b)
            mk_to_c3_row[mk] = row_b
            added_f += 1
    return new_rows


def _hybrid_rerank_guided_indices(n: int, s_ret: np.ndarray, k_bud: int) -> list[int]:
    """Reserve top 1/3 slots by Tanimoto seed_sim/support order and rank remaining by Spec2FP s_ret."""
    n_i = int(n)
    if n_i <= 0:
        return []
    k_sim = min(n_i, max(1, (max(1, int(k_bud)) + 2) // 3))
    selected: list[int] = list(range(k_sim))
    picked: set[int] = set(selected)
    s_arr = np.asarray(s_ret, dtype=np.float64)
    s_order = sorted(
        range(n_i),
        key=lambda idx: (-(s_arr[idx] if math.isfinite(float(s_arr[idx])) else -1e18), idx),
    )
    for idx in s_order:
        if idx not in picked:
            picked.add(idx)
            selected.append(idx)
    return selected


def generate_guided_candidates_for_bag(
    bag: CleanQueryBag,
    *,
    retriever: Any,
    cands: list[dict[str, Any]],
    seen_mk: set[str],
    mk_fn: Any,
    db_pass1_scores: np.ndarray | None = None,
    ppm_offset: float = 0.0,
    top_refs: int = DEFAULT_GUIDED_TOP_REFS,
    top_k_per_delta: int = DEFAULT_GUIDED_TOP_K_PER_DELTA,
    ppm_tol: float = DEFAULT_GUIDED_PPM_TOL,
    max_guided_cands: int = DEFAULT_GUIDED_MAX_CANDIDATES,
    exclude_mks: set[str] | None = None,
    spec2fp_scorer: Spec2FPv4WindowScorer | None = None,
    spec2fp_enc: QuerySpec2FPEncoding | None = None,
    extra_c3_cands: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Pass-2 Physics-Guided Tanimoto-Seeded Whole-DB C3 Edits.

    Uses top-``top_refs`` Pass-1 DB candidates (ranked by ``ll_fwd + log_p_iso + log_p_ppm``)
    to find the closest Morgan-2 Tanimoto parent structures in ``WholeDBRetriever`` across each
    guided edit's ``target_neutral_mass - delta ± ppm_tol`` window, applies the exact edit(s),
    merges overlaps into existing C3 rows (setting ``in_guided=1.0``), and returns novel
    ``route="guided"`` C3 candidates up to ``max_guided_cands``.
    """
    if (
        retriever is None
        or getattr(retriever, "fp_u64", None) is None
        or bag.neutral_mass is None
        or not math.isfinite(float(bag.neutral_mass))
        or max_guided_cands <= 0
        or top_refs <= 0
        or top_k_per_delta <= 0
        or not GUIDED_DELTAS
    ):
        return []

    cal_nm = recalibrate_mass(float(bag.neutral_mass), ppm_offset)
    if not math.isfinite(cal_nm) or cal_nm <= 10.0:
        return []

    # 1. Rank Pass-1 DB candidates by ll_fwd + log_p_iso + log_p_ppm (tie-break: s_ret, metric_key)
    scored_db: list[tuple[float, float, str, dict[str, Any]]] = []
    for idx_c, c in enumerate(cands):
        if float(c.get("is_c3") or 0.0) > 0.5:
            continue
        smi = str(c.get("smiles") or "").strip()
        if not smi:
            continue
        p1_f = (
            float(db_pass1_scores[idx_c])
            if (db_pass1_scores is not None and idx_c < db_pass1_scores.size and math.isfinite(float(db_pass1_scores[idx_c])))
            else -1e9
        )
        sr = c.get("s_ret")
        sr_f = float(sr) if (sr is not None and math.isfinite(float(sr))) else -1e9
        scored_db.append((p1_f, sr_f, str(c.get("metric_key") or ""), c))
    if not scored_db:
        return []
    scored_db.sort(key=lambda t: (-t[0], -t[1], t[2]))

    ref_smiles: list[str] = []
    seen_ref: set[str] = set()
    for _, _, _, c in scored_db:
        smi = str(c.get("smiles") or "").strip()
        if smi and smi not in seen_ref:
            seen_ref.add(smi)
            ref_smiles.append(smi)
            if len(ref_smiles) >= int(top_refs):
                break
    if not ref_smiles:
        return []

    # 2. Whole-DB Tanimoto-seeded op-mass window lookup (zero extra dataset bytes!)
    if hasattr(retriever, "query_tanimoto_guided_op_mass_seeds"):
        seeds_by_delta = retriever.query_tanimoto_guided_op_mass_seeds(
            ref_smiles,
            cal_nm,
            GUIDED_DELTAS,
            top_k_per_delta=int(top_k_per_delta),
            ppm_tol=float(ppm_tol),
            exclude_mks=exclude_mks,
            mk_fn=mk_fn,
        )
    else:
        seeds_by_delta = query_tanimoto_guided_op_mass_seeds_for_retriever(
            retriever,
            ref_smiles,
            cal_nm,
            GUIDED_DELTAS,
            top_k_per_delta=int(top_k_per_delta),
            ppm_tol=float(ppm_tol),
            exclude_mks=exclude_mks,
            mk_fn=mk_fn,
        )

    excl_set: set[str] = {str(x).strip()[:14] for x in (exclude_mks or ()) if x and str(x).strip()}
    mass_tol_da = max(1e-4, cal_nm * float(ppm_tol) * 1e-6)

    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")

    # 3. Pre-filter by exact mass, deduplicate stereo-free seeds & symmetry-equivalent reaction sites,
    #    and aggregate unique stereo-free canonical product SMILES (carrying the built RDKit Mol).
    # Map prod_smi -> [best_seed_sim, set_of_(seed_mk, edit_name), set_of_seed_mks, mol, needs_san, is_nonzero_delta]
    prod_agg: dict[str, list[Any]] = {}
    any_mega = False
    for d_key, seeds in seeds_by_delta.items():
        if not seeds:
            continue
        d_round = round(float(d_key), 6)
        edits_for_d = GUIDED_EDITS_BY_DELTA.get(d_round, ())
        if not edits_for_d:
            continue
        is_nz_delta = abs(d_round) > 1e-4

        # Deduplicate seeds that share the exact same stereo-free graph within this delta window
        uniq_seeds: dict[str, list[Any]] = {}
        mega_seed_cap = _GUIDED_MEGA_MAX_SEEDS_PER_DELTA if is_nz_delta else _GUIDED_MEGA_MAX_MOVE_SEEDS
        for seed_smi, seed_mk, seed_sim in seeds:
            if not seed_smi or (excl_set and seed_mk in excl_set):
                continue
            seed_mol = Chem.MolFromSmiles(seed_smi)
            if seed_mol is None:
                continue
            is_mega_s = seed_mol.GetNumHeavyAtoms() >= _GUIDED_MEGA_HEAVY_ATOMS
            Chem.RemoveStereochemistry(seed_mol)
            seed_sf = Chem.MolToSmiles(seed_mol, isomericSmiles=False)
            if not seed_sf:
                continue
            prev_s = uniq_seeds.get(seed_sf)
            if prev_s is None:
                if is_mega_s and len(uniq_seeds) >= mega_seed_cap:
                    continue
                uniq_seeds[seed_sf] = [seed_mol, float(seed_sim), [seed_mk]]
            else:
                if float(seed_sim) > prev_s[1]:
                    prev_s[1] = float(seed_sim)
                if seed_mk not in prev_s[2]:
                    prev_s[2].append(seed_mk)

        seeds_used = 0
        for seed_sf, (seed_mol, seed_sim, seed_mk_list) in uniq_seeds.items():
            is_mega = seed_mol.GetNumHeavyAtoms() >= _GUIDED_MEGA_HEAVY_ATOMS
            if is_mega:
                any_mega = True
                max_sd = _GUIDED_MEGA_MAX_SEEDS_PER_DELTA if is_nz_delta else _GUIDED_MEGA_MAX_MOVE_SEEDS
                if seeds_used >= max_sd:
                    break
            seed_mass = float(rdMolDescriptors.CalcExactMolWt(seed_mol))
            if not math.isfinite(seed_mass):
                continue
            # Pre-filter edits by exact neutral mass BEFORE doing any graph editing
            valid_edits = [
                ed
                for ed in edits_for_d
                if abs((seed_mass + float(ed.mass)) - cal_nm) <= (mass_tol_da + 1e-4)
            ]
            if not valid_edits:
                continue
            seeds_used += 1
            ranks = Chem.CanonicalRankAtoms(seed_mol, breakTies=False)
            for ed in valid_edits:
                try:
                    prods = _guided_apply_edit_mol(seed_mol, ed, ranks, is_mega=is_mega)
                except Exception:
                    continue
                if not prods:
                    continue
                route_keys = [(smk, ed.name) for smk in seed_mk_list]
                for p_smi, p_mol, needs_san in prods:
                    if not p_smi or p_smi == seed_sf:
                        continue
                    prev = prod_agg.get(p_smi)
                    if prev is None:
                        prod_agg[p_smi] = [
                            float(seed_sim),
                            set(route_keys),
                            set(seed_mk_list),
                            p_mol,
                            needs_san,
                            is_nz_delta,
                        ]
                    else:
                        if float(seed_sim) > prev[0]:
                            prev[0] = float(seed_sim)
                        prev[1].update(route_keys)
                        prev[2].update(seed_mk_list)
                        if is_nz_delta:
                            prev[5] = True

    if not prod_agg:
        return []

    # Sort baseline by (-seed_sim, -n_support, prod_smi) before optional Spec2FP rerank
    raw_items: list[tuple[str, float, int, set[str], Any, bool, bool]] = sorted(
        (
            (smi, vals[0], len(vals[1]), vals[2], vals[3], vals[4], vals[5])
            for smi, vals in prod_agg.items()
        ),
        key=lambda t: (-t[1], -t[2], t[0]),
    )

    # Guard against extreme mega-molecule (>= 78 heavy atoms) candidate pools before Morgan-2 FP packing:
    # reserve half the pool for non-zero-delta edits so delta=0 move:* cannot crowd out attach/redox.
    if any_mega and len(raw_items) > _GUIDED_MEGA_MAX_FP_POOL:
        nz_quota = _GUIDED_MEGA_MAX_FP_POOL // 2
        nz_items = [it for it in raw_items if it[6]][:nz_quota]
        picked_smis = {it[0] for it in nz_items}
        rem = _GUIDED_MEGA_MAX_FP_POOL - len(nz_items)
        rest_items: list[tuple[str, float, int, set[str], Any, bool, bool]] = []
        for it in raw_items:
            if len(rest_items) >= rem:
                break
            if it[0] not in picked_smis:
                picked_smis.add(it[0])
                rest_items.append(it)
        raw_items = sorted(nz_items + rest_items, key=lambda t: (-t[1], -t[2], t[0]))

    s_ret_arr: np.ndarray | None = None
    if spec2fp_scorer is not None and spec2fp_enc is not None:
        fp_u8 = _pack_fp2048_mols_u8([it[4] for it in raw_items])
        if hasattr(spec2fp_scorer, "score_fp_u8"):
            s_ret_arr = spec2fp_scorer.score_fp_u8(spec2fp_enc, fp_u8)
        else:
            s_ret_arr = spec2fp_scorer.score_fp_u64(spec2fp_enc, fp_u8.view(np.uint64).reshape(-1, 32))
        order = _hybrid_rerank_guided_indices(len(raw_items), s_ret_arr, int(max_guided_cands))
    else:
        order = list(range(len(raw_items)))

    # 4. Exact mass check (±ppm_tol), canonical metric_key (only on surviving top candidates!),
    #    merge into mk_to_c3_row, emit novel rows.
    mk_to_c3_row: dict[str, dict[str, Any]] = {
        str(c["metric_key"])[:14]: c for c in cands if float(c.get("is_c3") or 0.0) > 0.5 and c.get("metric_key")
    }
    for c_ex in extra_c3_cands:
        if float(c_ex.get("is_c3") or 0.0) > 0.5 and c_ex.get("metric_key"):
            mk_to_c3_row.setdefault(str(c_ex["metric_key"])[:14], c_ex)

    use_fast_mk = _is_standard_metric_key_fn(mk_fn)
    novel: list[dict[str, Any]] = []
    merged_mks: set[str] = set()
    budget = int(max_guided_cands)

    for idx_r in order:
        if len(novel) >= budget:
            break
        p_smi, best_sim, n_sup, seed_mks, mol, needs_san, _is_nz = raw_items[idx_r]
        if mol is None:
            continue
        if needs_san:
            try:
                Chem.SanitizeMol(mol)
            except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
                continue
        em = float(rdMolDescriptors.CalcExactMolWt(mol))
        if not math.isfinite(em) or abs(em - cal_nm) > mass_tol_da:
            continue
        mk, skip_now = _fast_guided_metric_key(
            mol,
            p_smi,
            mk_fn,
            use_fast_mk=use_fast_mk,
            seen_mk=seen_mk,
            mk_to_c3_row=mk_to_c3_row,
            seed_mks=seed_mks,
        )
        if skip_now or not mk:
            continue
        # Reject self-edits (product has same connectivity/tautomer metric_key as its only seed)
        if len(seed_mks) == 1 and mk in seed_mks:
            continue
        if mk in mk_to_c3_row:
            row_ex = mk_to_c3_row[mk]
            row_ex["in_guided"] = 1.0
            row_ex["c3_seed_sim"] = max(float(row_ex.get("c3_seed_sim") or 0.0), float(best_sim))
            if mk not in merged_mks:
                row_ex["c3_n_support"] = float(row_ex.get("c3_n_support") or 0.0) + float(n_sup)
                merged_mks.add(mk)
            row_ex["c3_gen_score"] = max(float(row_ex.get("c3_gen_score") or 0.0), float(best_sim))
            continue
        if mk in seen_mk:
            continue
        p_smi = product_smiles(mol, p_smi, mk, scored_fp=fp_u8[idx_r].tobytes() if s_ret_arr is not None else None)
        if p_smi is None:
            continue
        seen_mk.add(mk)
        fm = str(rdMolDescriptors.CalcMolFormula(mol) or "")
        row_g: dict[str, Any] = {
            "smiles": p_smi,
            "metric_key": mk,
            "ik14": mk,
            "formula": fm,
            "exact_mass": em,
            "route": "guided",
            "in_coconut_or_lotus": 0.0,
            "n_curated_dbs": 0.0,
            "pc_lit": 0.0,
            "synonyms": 0.0,
            "n_cids": 0.0,
            "is_c3": 1.0,
            "in_analog_delta_m": 0.0,
            "in_brics": 0.0,
            "in_move_regio": 0.0,
            "in_beam2step": 0.0,
            "in_isorefine": 0.0,
            "in_guided": 1.0,
            "c3_seed_sim": float(best_sim),
            "c3_op_prior": 0.90,
            "c3_n_support": float(n_sup),
            "c3_brics_synthon_freq": 0.0,
            "c3_brics_core_retention": 0.0,
            "c3_gen_score": float(best_sim),
            "s_c1": 0.0,
        }
        if s_ret_arr is not None:
            row_g["s_ret"] = float(s_ret_arr[idx_r])
        novel.append(row_g)
        mk_to_c3_row[mk] = row_g
        merged_mks.add(mk)

    return novel


def select_isorefine_blind_seeds(
    cands: Sequence[Mapping[str, Any]],
    *,
    pass1_scores: np.ndarray | None = None,
    k_seeds: int = 4,
) -> tuple[str, list[str]]:
    """Select blind top-1 DB formula and up to ``k_seeds`` same-formula DB seed SMILES from Pass-1 ``ll_fwd+iso+ppm``."""
    db_items: list[tuple[float, float, str, str]] = []
    for idx_c, c in enumerate(cands):
        if float(c.get("is_c3") or 0.0) > 0.5:
            continue
        smi = str(c.get("smiles") or "").strip()
        fm = str(c.get("formula") or "").strip()
        if not smi or not fm:
            continue
        rank_v = (
            float(pass1_scores[idx_c])
            if (pass1_scores is not None and idx_c < pass1_scores.size and math.isfinite(float(pass1_scores[idx_c])))
            else -1e9
        )
        sr_v = float(c["s_ret"]) if (c.get("s_ret") is not None and math.isfinite(float(c["s_ret"]))) else -1e9
        db_items.append((rank_v, sr_v, fm, smi))
    if not db_items:
        return "", []
    db_items.sort(key=lambda t: (-t[0], -t[1], t[3]))
    blind_formula = db_items[0][2]
    seeds: list[str] = []
    seen_s: set[str] = set()
    for _, _, fm, smi in db_items:
        if fm != blind_formula or smi in seen_s:
            continue
        seen_s.add(smi)
        seeds.append(smi)
        if len(seeds) >= int(k_seeds):
            break
    return blind_formula, seeds


def run_pass2_c3_for_bag(
    bag: CleanQueryBag,
    *,
    cands: list[dict[str, Any]],
    seen_mk: set[str],
    adm_mk_to_idx: dict[str, int],
    mk_fn: Any,
    pass1_scores: np.ndarray | None,
    analog_seeds: Sequence[tuple[str, float]],
    spec2fp_brics_seeds: Sequence[tuple[str, float]],
    top_forms_fallback: Sequence[str],
    brics_index: BRICSSynthonIndex | None = None,
    spec2fp_scorer: Spec2FPv4WindowScorer | None = None,
    spec2fp_enc: QuerySpec2FPEncoding | None = None,
    retriever: Any = None,
    ppm_offset: float = 0.0,
    max_candidates: int = 512,
    enable_move_regioisomers: bool = True,
    move_top_seeds: int = 5,
    move_top_k: int = 16,
    enable_beam2step: bool = True,
    beam2step_max_candidates: int = 32,
    brics_max_candidates: int = 64,
    enable_guided: bool = True,
    guided_top_refs: int = DEFAULT_GUIDED_TOP_REFS,
    guided_top_k_per_delta: int = DEFAULT_GUIDED_TOP_K_PER_DELTA,
    guided_ppm_tol: float = DEFAULT_GUIDED_PPM_TOL,
    max_guided_cands: int = DEFAULT_GUIDED_MAX_CANDIDATES,
    guided_exclude_mks: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Unified Pass-2 C3 generator (6-op ``move_regio`` + ``Beam-2Step`` + single ``BRICS`` + ``guided``)."""
    new_rows: list[dict[str, Any]] = []
    counts = {"n_move": 0, "n_beam2step": 0, "n_brics": 0, "n_guided": 0}
    if bag.neutral_mass is None:
        return new_rows, counts

    def _room() -> int:
        return max(0, int(max_candidates) - len(cands) - len(new_rows))

    if enable_move_regioisomers and move_top_k > 0:
        room_m = min(int(move_top_k), _room())
        if room_m > 0:
            move_rows = generate_move_regioisomers_for_bag(
                cands,
                seen_mk=seen_mk,
                mk_fn=mk_fn,
                top_seeds=move_top_seeds,
                top_k=room_m,
                spec2fp_scorer=spec2fp_scorer,
                spec2fp_enc=spec2fp_enc,
                db_pass1_scores=pass1_scores,
            )
            if move_rows:
                new_rows.extend(move_rows)
                counts["n_move"] = len(move_rows)

    beam_inter_seeds: list[tuple[str, float]] = []
    if enable_beam2step and beam2step_max_candidates > 0 and spec2fp_scorer is not None and spec2fp_enc is not None:
        room_b2 = min(int(beam2step_max_candidates), _room())
        if room_b2 > 0:
            beam_rows = generate_beam2step_candidates_for_bag(
                bag,
                db_cands=cands,
                analog_seeds=analog_seeds,
                top_forms=top_forms_fallback,
                cands=cands,
                seen_mk=seen_mk,
                mk_fn=mk_fn,
                spec2fp_scorer=spec2fp_scorer,
                spec2fp_enc=spec2fp_enc,
                top_k=room_b2,
                db_pass1_scores=pass1_scores,
                inter_seeds_out=beam_inter_seeds,
                extra_c3_cands=new_rows,
            )
            if beam_rows:
                new_rows.extend(beam_rows)
                counts["n_beam2step"] = len(beam_rows)

    if brics_index is not None and brics_max_candidates > 0:
        room_br = min(int(brics_max_candidates), _room())
        if room_br > 0:
            brics_rows = generate_brics_candidates_for_bag(
                bag,
                brics_index=brics_index,
                cands=cands,
                seen_mk=seen_mk,
                adm_mk_to_idx=adm_mk_to_idx,
                mk_fn=mk_fn,
                analog_seeds=analog_seeds,
                spec2fp_brics_seeds=spec2fp_brics_seeds,
                db_pass1_scores=pass1_scores,
                top_forms_fallback=top_forms_fallback,
                brics_max_candidates=room_br,
                spec2fp_scorer=spec2fp_scorer,
                spec2fp_enc=spec2fp_enc,
                extra_seeds=beam_inter_seeds,
                extra_c3_cands=new_rows,
            )
            if brics_rows:
                new_rows.extend(brics_rows)
                counts["n_brics"] = len(brics_rows)

    if enable_guided and max_guided_cands > 0 and retriever is not None:
        room_g = min(int(max_guided_cands), _room())
        if room_g > 0:
            guided_rows = generate_guided_candidates_for_bag(
                bag,
                retriever=retriever,
                cands=cands,
                seen_mk=seen_mk,
                mk_fn=mk_fn,
                db_pass1_scores=pass1_scores,
                ppm_offset=ppm_offset,
                top_refs=guided_top_refs,
                top_k_per_delta=guided_top_k_per_delta,
                ppm_tol=guided_ppm_tol,
                max_guided_cands=room_g,
                exclude_mks=guided_exclude_mks,
                spec2fp_scorer=spec2fp_scorer,
                spec2fp_enc=spec2fp_enc,
                extra_c3_cands=new_rows,
            )
            if guided_rows:
                new_rows.extend(guided_rows)
                counts["n_guided"] = len(guided_rows)

    return new_rows, counts
