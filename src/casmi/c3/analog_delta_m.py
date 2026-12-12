"""Fast, deterministic RDKit 1-step exact-Δm biosynthetic natural-product C3 editor.

Given a query's target neutral mass (or top-K candidate formulas) and a list of
spectrally matched seed analogs ``(seed_smiles, seed_sim, seed_source)`` — from
either an external spectral library (e.g. ``clean_lib``) or within-batch
``batch_bp`` neighbors — matches ``Δm = target_mass - exact_mass(seed)`` within
``±20 ppm`` against the 22 standard ``±`` biosynthetic 1-step natural-product
transformations, applies single-site RDKit graph edits with symmetry pruning and
strict valence/sanitization checks, deduplicates by canonical ``metric_key``,
and ranks candidates by seed similarity + biosynthetic edit plausibility.

Zero truth leakage, zero forbidden columns, deterministic ordering.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from casmi.chem import (
    MONOISOTOPIC,
    formula_mass,
    metric_key_mol,
    parse_formula,
)

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnalogSeed:
    """A spectrally matched seed structure (external library or within-batch neighbor)."""

    smiles: str
    sim: float
    source: str = "unknown"


@dataclass(frozen=True)
class BiosyntheticOp:
    """One of the 22 standard biosynthetic NP 1-step transformations (unsigned)."""

    name: str
    formula_delta: str
    mass_delta: float
    kind: str  # "group" | "redox" | "water" | "oxygen"
    prior_weight: float
    # For kind == "group": one or more (frag_smiles, allowed_hosts, site_bonus) variants.
    attach_variants: tuple[tuple[str, frozenset[str], float], ...] = ()
    detach_hosts: frozenset[str] = frozenset({"C", "N", "O"})
    delta_counts: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class AnalogDeltaMCandidate:
    """One deduplicated exact-Δm 1-step biosynthetic edit candidate."""

    smiles: str
    metric_key: str
    ik14: str
    formula: str
    exact_mass: float
    score: float
    seed_sim: float
    seed_source: str
    seed_smiles: str
    op_name: str
    delta_ppm: float
    n_supporting_seeds: int = 1
    op_prior: float = 0.0


# ---------------------------------------------------------------------------
# 22 Standard ± Biosynthetic NP 1-Step Operators
# ---------------------------------------------------------------------------


def _make_op(
    name: str,
    formula_delta: str,
    kind: str,
    prior_weight: float,
    attach_variants: tuple[tuple[str, frozenset[str], float], ...] = (),
    detach_hosts: frozenset[str] = frozenset({"C", "N", "O"}),
) -> BiosyntheticOp:
    counts = parse_formula(formula_delta)
    mass = formula_mass(counts)
    return BiosyntheticOp(
        name=name,
        formula_delta=formula_delta,
        mass_delta=mass,
        kind=kind,
        prior_weight=prior_weight,
        attach_variants=attach_variants,
        detach_hosts=detach_hosts,
        delta_counts=tuple(sorted(counts.items())),
    )


_H_C = frozenset({"C"})
_H_O = frozenset({"O"})
_H_ON = frozenset({"O", "N"})
_H_CNO = frozenset({"C", "N", "O"})

BIOSYNTHETIC_OPS: tuple[BiosyntheticOp, ...] = (
    # 1. H2: saturation / unsaturation & ketone <-> alcohol redox
    _make_op("H2", "H2", "redox", 0.95),
    # 2. O: hydroxylation / dehydroxylation & epoxidation / de-epoxidation
    _make_op("O", "O", "oxygen", 1.00, attach_variants=(("O", _H_C, 0.05),), detach_hosts=_H_C),
    # 3. CH2: methylation / demethylation + methylene insertion / excision
    _make_op("CH2", "CH2", "methyl", 1.00, attach_variants=(("C", _H_CNO, 0.05),), detach_hosts=_H_CNO),
    # 4. CH2O: methoxylation (on C) + hydroxymethylation (on C, N, O)
    _make_op(
        "CH2O",
        "CH2O",
        "group",
        0.92,
        attach_variants=(
            ("OC", _H_C, 0.05),
            ("CO", _H_CNO, 0.03),
        ),
        detach_hosts=_H_CNO,
    ),
    # 5. H2O: hydration / dehydration (C=C <-> C(OH)-CH) & lactone hydrolysis
    _make_op("H2O", "H2O", "water", 0.94),
    # 6. C2H2O: acetylation / deacetylation
    _make_op("C2H2O", "C2H2O", "group", 0.92, attach_variants=(("C(=O)C", _H_CNO, 0.05),), detach_hosts=_H_CNO),
    # 7. C2H4: ethylation / deethylation
    _make_op("C2H4", "C2H4", "group", 0.76, attach_variants=(("CC", _H_CNO, 0.02),), detach_hosts=_H_CNO),
    # 8. CO: formylation / deformylation
    _make_op("CO", "CO", "group", 0.76, attach_variants=(("C=O", _H_CNO, 0.02),), detach_hosts=_H_CNO),
    # 9. CO2: carboxylation / decarboxylation
    _make_op("CO2", "CO2", "group", 0.82, attach_variants=(("C(=O)O", _H_C, 0.04),), detach_hosts=_H_CNO),
    # 10. C5H8: prenylation / deprenylation
    _make_op("C5H8", "C5H8", "group", 0.86, attach_variants=(("CC=C(C)C", _H_CNO, 0.04),), detach_hosts=_H_CNO),
    # 11. C6H10O5: hexosylation / dehexosylation
    _make_op(
        "C6H10O5",
        "C6H10O5",
        "group",
        0.93,
        attach_variants=(("C1OC(CO)C(O)C(O)C1O", _H_CNO, 0.05),),
        detach_hosts=_H_CNO,
    ),
    # 12. C5H8O4: pentosylation / depentosylation
    _make_op(
        "C5H8O4",
        "C5H8O4",
        "group",
        0.86,
        attach_variants=(("C1OCC(O)C(O)C1O", _H_CNO, 0.04),),
        detach_hosts=_H_CNO,
    ),
    # 13. C6H10O4: deoxyhexosylation / dedeoxyhexosylation
    _make_op(
        "C6H10O4",
        "C6H10O4",
        "group",
        0.86,
        attach_variants=(("C1OC(C)C(O)C(O)C1O", _H_CNO, 0.04),),
        detach_hosts=_H_CNO,
    ),
    # 14. C6H8O6: glucuronidation / deglucuronidation
    _make_op(
        "C6H8O6",
        "C6H8O6",
        "group",
        0.84,
        attach_variants=(("C1OC(C(=O)O)C(O)C(O)C1O", _H_CNO, 0.04),),
        detach_hosts=_H_CNO,
    ),
    # 15. SO3: sulfation / desulfation
    _make_op("SO3", "SO3", "group", 0.80, attach_variants=(("S(=O)(=O)O", _H_ON, 0.04),), detach_hosts=_H_ON),
    # 16. NH: amination / deamination
    _make_op("NH", "NH", "group", 0.72, attach_variants=(("N", _H_C, 0.02),), detach_hosts=_H_C),
    # 17. CH3N: methylamination / demethylamination
    _make_op(
        "CH3N",
        "CH3N",
        "group",
        0.70,
        attach_variants=(
            ("NC", _H_C, 0.02),
            ("CN", _H_C, 0.01),
        ),
        detach_hosts=_H_C,
    ),
    # 18. galloyl (C7H4O4)
    _make_op(
        "galloyl",
        "C7H4O4",
        "group",
        0.84,
        attach_variants=(("C(=O)c1cc(O)c(O)c(O)c1", _H_ON, 0.04),),
        detach_hosts=_H_ON,
    ),
    # 19. coumaroyl (C9H6O2)
    _make_op(
        "coumaroyl",
        "C9H6O2",
        "group",
        0.84,
        attach_variants=(("C(=O)C=Cc1ccc(O)cc1", _H_ON, 0.04),),
        detach_hosts=_H_ON,
    ),
    # 20. feruloyl (C10H8O3)
    _make_op(
        "feruloyl",
        "C10H8O3",
        "group",
        0.84,
        attach_variants=(("C(=O)C=Cc1ccc(O)c(OC)c1", _H_ON, 0.04),),
        detach_hosts=_H_ON,
    ),
    # 21. caffeoyl (C9H6O3)
    _make_op(
        "caffeoyl",
        "C9H6O3",
        "group",
        0.84,
        attach_variants=(("C(=O)C=Cc1ccc(O)c(O)c1", _H_ON, 0.04),),
        detach_hosts=_H_ON,
    ),
    # 22. benzoyl (C7H4O)
    _make_op(
        "benzoyl",
        "C7H4O",
        "group",
        0.82,
        attach_variants=(("C(=O)c1ccccc1", _H_CNO, 0.03),),
        detach_hosts=_H_CNO,
    ),
    # 23. malonyl (C3H2O3)
    _make_op(
        "malonyl",
        "C3H2O3",
        "group",
        0.85,
        attach_variants=(("C(=O)CC(=O)O", _H_ON, 0.04),),
        detach_hosts=_H_ON,
    ),
)

BIOSYNTHETIC_OP_NAMES: tuple[str, ...] = tuple(op.name for op in BIOSYNTHETIC_OPS)

# Pre-parse fragment Mol objects once at import time (never per-query).
_FRAG_MOLS: dict[str, Chem.Mol] = {}
for _op in BIOSYNTHETIC_OPS:
    for _fsmi, _, _ in _op.attach_variants:
        if _fsmi not in _FRAG_MOLS:
            _fm = Chem.MolFromSmiles(_fsmi)
            if _fm is None:
                raise RuntimeError(f"Failed to parse biosynthetic fragment SMILES {_fsmi!r} for op {_op.name!r}")
            _FRAG_MOLS[_fsmi] = _fm


# ---------------------------------------------------------------------------
# Delta-mass / formula matching
# ---------------------------------------------------------------------------


def _formula_delta_dict(target_counts: dict[str, int], seed_counts: dict[str, int]) -> dict[str, int]:
    elems = set(target_counts) | set(seed_counts)
    out: dict[str, int] = {}
    for e in elems:
        d = target_counts.get(e, 0) - seed_counts.get(e, 0)
        if d != 0:
            out[e] = d
    return out


def match_delta_m_ops(
    delta_mass: float,
    target_mass: float,
    *,
    ppm_tol: float = 20.0,
    min_da_tol: float = 0.005,
    seed_formula_counts: dict[str, int] | None = None,
    target_formula_counts_list: Sequence[dict[str, int]] | None = None,
) -> list[tuple[BiosyntheticOp, int, float]]:
    """Match ``delta_mass = target_mass - seed_mass`` against the 22 ``±`` biosynthetic ops.

    Returns a deterministic list of ``(op, sign, delta_ppm)`` where ``sign`` is ``+1`` or ``-1``
    and ``delta_ppm = (signed_op_mass - delta_mass) / max(target_mass, 1.0) * 1e6``
    (equivalently ``(product_mass - target_mass) / target_mass * 1e6``).

    When ``target_formula_counts_list`` and ``seed_formula_counts`` are provided, an op matches
    iff its signed formula delta exactly equals ``target_formula - seed_formula`` for at least
    one target formula (preventing high-mass isobaric false positives).
    """
    if target_formula_counts_list and seed_formula_counts is not None:
        allowed_deltas: list[tuple[tuple[tuple[str, int], ...], float]] = []
        for tf in target_formula_counts_list:
            diff = _formula_delta_dict(tf, seed_formula_counts)
            if not diff:
                continue
            tf_mass = formula_mass(tf)
            ppm = (tf_mass - target_mass) / max(target_mass, 1.0) * 1e6 if target_mass > 0 else 0.0
            allowed_deltas.append((tuple(sorted(diff.items())), ppm))
        if not allowed_deltas:
            return []
        hits: list[tuple[BiosyntheticOp, int, float]] = []
        for op in BIOSYNTHETIC_OPS:
            pos_key = op.delta_counts
            neg_key = tuple((e, -c) for e, c in op.delta_counts)
            for dkey, ppm in allowed_deltas:
                if dkey == pos_key:
                    hits.append((op, 1, ppm))
                    break
                if dkey == neg_key:
                    hits.append((op, -1, ppm))
                    break
        return hits

    tol = max(abs(target_mass) * float(ppm_tol) * 1e-6, float(min_da_tol))
    denom = max(abs(target_mass), 1.0)
    hits = []
    for op in BIOSYNTHETIC_OPS:
        err_pos = op.mass_delta - delta_mass
        if abs(err_pos) <= tol:
            hits.append((op, 1, err_pos / denom * 1e6))
        err_neg = -op.mass_delta - delta_mass
        if abs(err_neg) <= tol:
            hits.append((op, -1, err_neg / denom * 1e6))
    hits.sort(key=lambda x: (abs(x[2]), -x[0].prior_weight, x[0].name, -x[1]))
    return hits


# ---------------------------------------------------------------------------
# Fast single-site RDKit graph editors with symmetry pruning & sanitization
# ---------------------------------------------------------------------------


def _sanitize_to_smiles(rw: Chem.RWMol) -> tuple[Chem.Mol, str] | None:
    """Sanitize an edited RWMol, verify neutrality/connectedness, and return ``(mol, canon_smiles)``."""
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
        return None
    # Reject disconnected fragments (broken rings/bridges) or unexpected radical electrons
    if len(Chem.GetMolFrags(mol)) != 1:
        return None
    for a in mol.GetAtoms():
        if a.GetNumRadicalElectrons() != 0:
            return None
    Chem.RemoveStereochemistry(mol)
    smi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    if not smi:
        return None
    return mol, smi


def _canonical_ranks(mol: Chem.Mol) -> tuple[int, ...]:
    return tuple(Chem.CanonicalRankAtoms(mol, breakTies=False))


def _site_host_bonus(op_name: str, host_atom: Chem.Atom) -> float:
    """Small biosynthetic site-plausibility bonus (strictly deterministic)."""
    sym = host_atom.GetSymbol()
    if op_name in ("C6H10O5", "C5H8O4", "C6H10O4", "C6H8O6", "C2H2O", "galloyl", "coumaroyl", "feruloyl", "caffeoyl"):
        if sym == "O":
            return 0.04
        if sym == "N":
            return 0.02
        return 0.0
    if op_name == "CH2":
        if sym in ("O", "N"):
            return 0.03
        return 0.01
    if op_name == "O":
        # Prefer aromatic C-H or aliphatic C-H without existing OH (avoid unstable gem-diols)
        has_oh = any(
            nb.GetSymbol() == "O" and nb.GetDegree() == 1
            for nb in host_atom.GetNeighbors()
        )
        if has_oh and not host_atom.GetIsAromatic():
            return -0.04
        return 0.03 if host_atom.GetIsAromatic() else 0.02
    return 0.0


def _attach_group(
    mol: Chem.Mol,
    ranks: tuple[int, ...],
    op: BiosyntheticOp,
) -> Iterator[tuple[Chem.Mol, str, float]]:
    """Attach each fragment variant of ``op`` to symmetry-unique valid host atoms."""
    n_atoms = mol.GetNumAtoms()
    for frag_smi, hosts, var_bonus in op.attach_variants:
        frag = _FRAG_MOLS[frag_smi]
        frag_first_sym = frag.GetAtomWithIdx(0).GetSymbol()
        seen_ranks: set[int] = set()
        for a in mol.GetAtoms():
            sym = a.GetSymbol()
            if sym not in hosts or a.GetTotalNumHs() == 0 or a.GetFormalCharge() != 0:
                continue
            # Avoid rare heteroatom-heteroatom bonds except O-S / N-S sulfation
            if sym != "C" and frag_first_sym != "C" and op.name != "SO3":
                continue
            rk = ranks[a.GetIdx()]
            if rk in seen_ranks:
                continue
            seen_ranks.add(rk)
            idx = a.GetIdx()
            rw = Chem.RWMol(Chem.CombineMols(mol, frag))
            rw.AddBond(idx, n_atoms, Chem.BondType.SINGLE)
            host = rw.GetAtomWithIdx(idx)
            if host.GetNumExplicitHs() > 0:
                host.SetNumExplicitHs(host.GetNumExplicitHs() - 1)
            host.SetNoImplicit(False)
            res = _sanitize_to_smiles(rw)
            if res is not None:
                yield res[0], res[1], var_bonus + _site_host_bonus(op.name, a)


def _terminal_side_atoms(mol: Chem.Mol, root: int, anchor: int) -> list[int] | None:
    """Return sorted atom indices on ``root``'s side of single bond ``(root, anchor)``, or ``None`` if cyclic."""
    seen = {root}
    stack = [root]
    while stack:
        curr = stack.pop()
        for nb in mol.GetAtomWithIdx(curr).GetNeighbors():
            j = nb.GetIdx()
            if j == anchor and curr != root:
                return None
            if j == anchor or j in seen:
                continue
            seen.add(j)
            stack.append(j)
    return sorted(seen)


def _side_formula_delta_counts(mol: Chem.Mol, side: list[int]) -> tuple[tuple[str, int], ...]:
    """Formula delta of detaching ``side`` (i.e. ``formula(side) - H`` since anchor regains 1 H)."""
    counts: dict[str, int] = {}
    h_total = -1  # anchor regains 1 H
    for idx in side:
        a = mol.GetAtomWithIdx(idx)
        sym = a.GetSymbol()
        if sym == "H":
            h_total += 1
        else:
            counts[sym] = counts.get(sym, 0) + 1
            h_total += a.GetTotalNumHs()
    if h_total != 0:
        counts["H"] = h_total
    return tuple(sorted(counts.items()))


def _detach_group(
    mol: Chem.Mol,
    ranks: tuple[int, ...],
    op: BiosyntheticOp,
) -> Iterator[tuple[Chem.Mol, str, float]]:
    """Detach any acyclic terminal group attached by a non-ring single bond whose formula delta equals ``op``."""
    target_counts = op.delta_counts
    # Heavy atom count in the removed side (excluding H)
    target_heavy = sum(c for e, c in target_counts if e != "H")
    n_atoms = mol.GetNumAtoms()
    if target_heavy >= n_atoms:
        return
    seen_bond_sigs: set[tuple[int, int]] = set()
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        i0, i1 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        for root, anchor in ((i0, i1), (i1, i0)):
            anchor_atom = mol.GetAtomWithIdx(anchor)
            if anchor_atom.GetSymbol() not in op.detach_hosts:
                continue
            sig = (ranks[root], ranks[anchor])
            if sig in seen_bond_sigs:
                continue
            side = _terminal_side_atoms(mol, root, anchor)
            if side is None or len(side) != target_heavy:
                continue
            if _side_formula_delta_counts(mol, side) != target_counts:
                continue
            seen_bond_sigs.add(sig)
            rw = Chem.RWMol(mol)
            for a_idx in sorted(side, reverse=True):
                rw.RemoveAtom(a_idx)
            new_anchor = anchor - sum(1 for a_idx in side if a_idx < anchor)
            atom = rw.GetAtomWithIdx(new_anchor)
            atom.SetNoImplicit(False)
            if atom.GetIsAromatic() and atom.GetSymbol() == "N":
                atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
            res = _sanitize_to_smiles(rw)
            if res is not None:
                yield res[0], res[1], 0.04 + _site_host_bonus(op.name, anchor_atom)


def _edit_redox(
    mol: Chem.Mol,
    ranks: tuple[int, ...],
    sign: int,
) -> Iterator[tuple[Chem.Mol, str, float]]:
    """Apply ``+H2`` (sign=+1) or ``-H2`` (sign=-1) on symmetry-unique non-aromatic bonds."""
    seen_bonds: set[tuple[int, int]] = set()
    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            continue
        a = bond.GetBeginAtom()
        b = bond.GetEndAtom()
        ia, ib = a.GetIdx(), b.GetIdx()
        bsig = (min(ranks[ia], ranks[ib]), max(ranks[ia], ranks[ib]))
        if bsig in seen_bonds:
            continue
        sa, sb = a.GetSymbol(), b.GetSymbol()
        bt = bond.GetBondType()
        bonus = 0.0

        if sign == 1:
            # +H2: C=C -> C-C, C=O (ketone/aldehyde) -> C-OH, C=N -> C-NH
            if bt != Chem.BondType.DOUBLE:
                continue
            if sa == "C" and sb == "C":
                bonus = 0.04
            elif (sa == "C" and sb == "O" and b.GetDegree() == 1) or (sb == "C" and sa == "O" and a.GetDegree() == 1):
                c_atom = a if sa == "C" else b
                o_idx = ib if sa == "C" else ia
                # Skip esters / acids / amides (ketones & aldehydes only)
                if any(nb.GetSymbol() in ("O", "N") and nb.GetIdx() != o_idx for nb in c_atom.GetNeighbors()):
                    continue
                bonus = 0.03
            elif (sa == "C" and sb == "N") or (sa == "N" and sb == "C"):
                bonus = 0.02
            else:
                continue
            new_bt = Chem.BondType.SINGLE
        else:
            # -H2: C-C -> C=C, C-OH -> C=O, C-NH -> C=N
            if bt != Chem.BondType.SINGLE:
                continue
            if a.GetTotalNumHs() == 0 or b.GetTotalNumHs() == 0:
                continue
            if sa == "C" and sb == "C":
                bonus = 0.04
            elif (sa == "C" and sb == "O" and b.GetDegree() == 1) or (sb == "C" and sa == "O" and a.GetDegree() == 1):
                bonus = 0.03
            elif (sa == "C" and sb == "N") or (sa == "N" and sb == "C"):
                bonus = 0.02
            else:
                continue
            new_bt = Chem.BondType.DOUBLE

        seen_bonds.add(bsig)
        rw = Chem.RWMol(mol)
        rw.GetBondWithIdx(bond.GetIdx()).SetBondType(new_bt)
        for idx in (ia, ib):
            at = rw.GetAtomWithIdx(idx)
            at.SetNoImplicit(False)
            if not at.GetIsAromatic():
                at.SetNumExplicitHs(0)
        res = _sanitize_to_smiles(rw)
        if res is not None:
            yield res[0], res[1], bonus

    # Also allow +H2 reduction of Kekulized C=C double bonds inside heteroaromatic rings
    # (e.g. flavone -> flavanone, coumarin -> dihydrocoumarin, indole -> indoline),
    # while skipping pure carbocyclic benzene rings.
    if sign == 1:
        kek = Chem.Mol(mol)
        try:
            Chem.Kekulize(kek, clearAromaticFlags=True)
        except (Chem.rdchem.KekulizeException, ValueError, RuntimeError):
            return
        ri = mol.GetRingInfo()
        hetero_ring_atoms: set[int] = set()
        for ring in ri.AtomRings():
            if any(mol.GetAtomWithIdx(i).GetSymbol() != "C" for i in ring):
                hetero_ring_atoms.update(ring)
        if not hetero_ring_atoms:
            return
        for bond in kek.GetBonds():
            if bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            orig_bond = mol.GetBondWithIdx(bond.GetIdx())
            if not orig_bond.GetIsAromatic():
                continue
            ia, ib = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if ia not in hetero_ring_atoms or ib not in hetero_ring_atoms:
                continue
            if kek.GetAtomWithIdx(ia).GetSymbol() != "C" or kek.GetAtomWithIdx(ib).GetSymbol() != "C":
                continue
            bsig = (min(ranks[ia], ranks[ib]), max(ranks[ia], ranks[ib]))
            if bsig in seen_bonds:
                continue
            seen_bonds.add(bsig)
            rw = Chem.RWMol(kek)
            rw.GetBondWithIdx(bond.GetIdx()).SetBondType(Chem.BondType.SINGLE)
            for idx in (ia, ib):
                at = rw.GetAtomWithIdx(idx)
                at.SetNoImplicit(False)
                at.SetNumExplicitHs(0)
            res = _sanitize_to_smiles(rw)
            if res is not None:
                yield res[0], res[1], 0.03


def _edit_oxygen(
    mol: Chem.Mol,
    ranks: tuple[int, ...],
    op: BiosyntheticOp,
    sign: int,
) -> Iterator[tuple[Chem.Mol, str, float]]:
    """Apply ``+O`` (hydroxylation + epoxidation) or ``-O`` (dehydroxylation + de-epoxidation)."""
    if sign == 1:
        yield from _attach_group(mol, ranks, op)
        # Epoxidation of non-aromatic C=C -> C1OC1
        seen_bonds: set[tuple[int, int]] = set()
        for bond in mol.GetBonds():
            if bond.GetIsAromatic() or bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            a, b = bond.GetBeginAtom(), bond.GetEndAtom()
            if a.GetSymbol() != "C" or b.GetSymbol() != "C":
                continue
            ia, ib = a.GetIdx(), b.GetIdx()
            bsig = (min(ranks[ia], ranks[ib]), max(ranks[ia], ranks[ib]))
            if bsig in seen_bonds:
                continue
            seen_bonds.add(bsig)
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(bond.GetIdx()).SetBondType(Chem.BondType.SINGLE)
            o_idx = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(ia, o_idx, Chem.BondType.SINGLE)
            rw.AddBond(ib, o_idx, Chem.BondType.SINGLE)
            for idx in (ia, ib):
                at = rw.GetAtomWithIdx(idx)
                at.SetNoImplicit(False)
                at.SetNumExplicitHs(0)
            res = _sanitize_to_smiles(rw)
            if res is not None:
                yield res[0], res[1], 0.02
    else:
        yield from _detach_group(mol, ranks, op)
        # De-epoxidation: 3-membered C-O-C ring -> C=C
        ri = mol.GetRingInfo()
        seen_o: set[int] = set()
        for ring in ri.AtomRings():
            if len(ring) != 3:
                continue
            o_atoms = [i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "O"]
            c_atoms = [i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "C"]
            if len(o_atoms) != 1 or len(c_atoms) != 2:
                continue
            o_idx = o_atoms[0]
            if ranks[o_idx] in seen_o or mol.GetAtomWithIdx(o_idx).GetDegree() != 2:
                continue
            seen_o.add(ranks[o_idx])
            c0, c1 = c_atoms
            cc_bond = mol.GetBondBetweenAtoms(c0, c1)
            if cc_bond is None or cc_bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            rw = Chem.RWMol(mol)
            rw.GetBondBetweenAtoms(c0, c1).SetBondType(Chem.BondType.DOUBLE)
            rw.RemoveAtom(o_idx)
            res = _sanitize_to_smiles(rw)
            if res is not None:
                yield res[0], res[1], 0.02


def _edit_water(
    mol: Chem.Mol,
    ranks: tuple[int, ...],
    sign: int,
) -> Iterator[tuple[Chem.Mol, str, float]]:
    """Apply ``+H2O`` (C=C hydration + lactone ring-opening) or ``-H2O`` (beta-dehydration)."""
    if sign == 1:
        # 1. C=C hydration -> C(OH)-CH (both regio-orientations when asymmetric)
        seen_oriented: set[tuple[int, int]] = set()
        for bond in mol.GetBonds():
            if bond.GetIsAromatic() or bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            a, b = bond.GetBeginAtom(), bond.GetEndAtom()
            if a.GetSymbol() != "C" or b.GetSymbol() != "C":
                continue
            ia, ib = a.GetIdx(), b.GetIdx()
            for oh_site, h_site in ((ia, ib), (ib, ia)):
                sig = (ranks[oh_site], ranks[h_site])
                if sig in seen_oriented:
                    continue
                seen_oriented.add(sig)
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(bond.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                o_idx = rw.AddAtom(Chem.Atom(8))
                rw.AddBond(oh_site, o_idx, Chem.BondType.SINGLE)
                for idx in (oh_site, h_site):
                    at = rw.GetAtomWithIdx(idx)
                    at.SetNoImplicit(False)
                    at.SetNumExplicitHs(0)
                res = _sanitize_to_smiles(rw)
                if res is not None:
                    yield res[0], res[1], 0.04

        # 2. Cyclic ester (lactone) hydrolysis: ring C(=O)-O -> C(=O)OH + OH
        seen_lactones: set[tuple[int, int]] = set()
        for bond in mol.GetBonds():
            if not bond.IsInRing() or bond.GetIsAromatic() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            a, b = bond.GetBeginAtom(), bond.GetEndAtom()
            c_atom, o_atom = (a, b) if (a.GetSymbol() == "C" and b.GetSymbol() == "O") else (
                (b, a) if (b.GetSymbol() == "C" and a.GetSymbol() == "O") else (None, None)
            )
            if c_atom is None or o_atom is None or o_atom.GetDegree() != 2:
                continue
            # Check carbonyl C=O on c_atom
            has_carbonyl = any(
                nb.GetSymbol() == "O"
                and nb.GetDegree() == 1
                and mol.GetBondBetweenAtoms(c_atom.GetIdx(), nb.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
                for nb in c_atom.GetNeighbors()
            )
            if not has_carbonyl:
                continue
            sig = (ranks[c_atom.GetIdx()], ranks[o_atom.GetIdx()])
            if sig in seen_lactones:
                continue
            seen_lactones.add(sig)
            rw = Chem.RWMol(mol)
            rw.RemoveBond(c_atom.GetIdx(), o_atom.GetIdx())
            new_o = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(c_atom.GetIdx(), new_o, Chem.BondType.SINGLE)
            rw.GetAtomWithIdx(o_atom.GetIdx()).SetNoImplicit(False)
            res = _sanitize_to_smiles(rw)
            if res is not None:
                yield res[0], res[1], 0.03
    else:
        # -H2O: beta-dehydration C(OH)-CH -> C=C
        seen_pairs: set[tuple[int, int]] = set()
        for a in mol.GetAtoms():
            if a.GetSymbol() != "O" or a.GetDegree() != 1 or a.GetTotalNumHs() != 1 or a.GetFormalCharge() != 0:
                continue
            o_idx = a.GetIdx()
            c_oh = a.GetNeighbors()[0]
            if c_oh.GetSymbol() != "C" or c_oh.GetIsAromatic():
                continue
            c_oh_idx = c_oh.GetIdx()
            # Avoid dehydrating carboxylic acids
            is_acid = any(
                nb.GetSymbol() == "O"
                and nb.GetIdx() != o_idx
                and mol.GetBondBetweenAtoms(c_oh_idx, nb.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
                for nb in c_oh.GetNeighbors()
            )
            if is_acid:
                continue
            for nb in c_oh.GetNeighbors():
                if nb.GetIdx() == o_idx or nb.GetSymbol() != "C" or nb.GetIsAromatic():
                    continue
                if nb.GetTotalNumHs() == 0:
                    continue
                cc_bond = mol.GetBondBetweenAtoms(c_oh_idx, nb.GetIdx())
                if cc_bond is None or cc_bond.GetBondType() != Chem.BondType.SINGLE:
                    continue
                sig = (ranks[c_oh_idx], ranks[nb.GetIdx()])
                if sig in seen_pairs:
                    continue
                seen_pairs.add(sig)
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(c_oh_idx, nb.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                rw.RemoveAtom(o_idx)
                for raw_idx in (c_oh_idx, nb.GetIdx()):
                    adj = raw_idx - (1 if o_idx < raw_idx else 0)
                    at = rw.GetAtomWithIdx(adj)
                    at.SetNoImplicit(False)
                    at.SetNumExplicitHs(0)
                res = _sanitize_to_smiles(rw)
                if res is not None:
                    yield res[0], res[1], 0.04


def _edit_methyl(
    mol: Chem.Mol,
    ranks: tuple[int, ...],
    op: BiosyntheticOp,
    sign: int,
) -> Iterator[tuple[Chem.Mol, str, float]]:
    """Apply ``+CH2`` (C/N/O methylation + C-C methylene insertion) or ``-CH2`` (demethylation + CH2 excision)."""
    if sign == 1:
        yield from _attach_group(mol, ranks, op)
        # Methylene insertion into symmetry-unique non-aromatic single C-C bonds (homologation)
        seen_bonds: set[tuple[int, int]] = set()
        for bond in mol.GetBonds():
            if bond.GetIsAromatic() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            a, b = bond.GetBeginAtom(), bond.GetEndAtom()
            if a.GetSymbol() != "C" or b.GetSymbol() != "C":
                continue
            ia, ib = a.GetIdx(), b.GetIdx()
            bsig = (min(ranks[ia], ranks[ib]), max(ranks[ia], ranks[ib]))
            if bsig in seen_bonds:
                continue
            seen_bonds.add(bsig)
            rw = Chem.RWMol(mol)
            rw.RemoveBond(ia, ib)
            c_idx = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(ia, c_idx, Chem.BondType.SINGLE)
            rw.AddBond(c_idx, ib, Chem.BondType.SINGLE)
            res = _sanitize_to_smiles(rw)
            if res is not None:
                yield res[0], res[1], 0.01
    else:
        yield from _detach_group(mol, ranks, op)
        # Methylene excision: remove a -CH2- (degree-2 sp3 C with 2 Hs) and bridge its two neighbors
        seen_c: set[int] = set()
        for a in mol.GetAtoms():
            if (
                a.GetSymbol() != "C"
                or a.GetIsAromatic()
                or a.GetDegree() != 2
                or a.GetTotalNumHs() != 2
                or a.GetFormalCharge() != 0
            ):
                continue
            rk = ranks[a.GetIdx()]
            if rk in seen_c:
                continue
            nbs = a.GetNeighbors()
            if len(nbs) != 2:
                continue
            i0, i1 = nbs[0].GetIdx(), nbs[1].GetIdx()
            if mol.GetBondBetweenAtoms(i0, i1) is not None:
                continue  # already bonded (3-membered ring)
            b0 = mol.GetBondBetweenAtoms(a.GetIdx(), i0)
            b1 = mol.GetBondBetweenAtoms(a.GetIdx(), i1)
            if (
                b0 is None
                or b1 is None
                or b0.GetBondType() != Chem.BondType.SINGLE
                or b1.GetBondType() != Chem.BondType.SINGLE
            ):
                continue
            seen_c.add(rk)
            rw = Chem.RWMol(mol)
            rw.AddBond(i0, i1, Chem.BondType.SINGLE)
            rw.RemoveAtom(a.GetIdx())
            res = _sanitize_to_smiles(rw)
            if res is not None:
                yield res[0], res[1], 0.01


def _apply_signed_op(
    mol: Chem.Mol,
    ranks: tuple[int, ...],
    op: BiosyntheticOp,
    sign: int,
) -> Iterator[tuple[Chem.Mol, str, float]]:
    if op.kind == "redox":
        yield from _edit_redox(mol, ranks, sign)
    elif op.kind == "oxygen":
        yield from _edit_oxygen(mol, ranks, op, sign)
    elif op.kind == "water":
        yield from _edit_water(mol, ranks, sign)
    elif op.kind == "methyl":
        yield from _edit_methyl(mol, ranks, op, sign)
    elif sign == 1:
        yield from _attach_group(mol, ranks, op)
    else:
        yield from _detach_group(mol, ranks, op)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _normalize_seeds(
    seeds: Sequence[AnalogSeed | tuple[str, float, str]],
    min_seed_sim: float,
    max_seeds: int,
) -> list[AnalogSeed]:
    norm: list[AnalogSeed] = []
    for item in seeds:
        if isinstance(item, AnalogSeed):
            s = item
        else:
            smi, sim, src = item
            s = AnalogSeed(smiles=str(smi), sim=float(sim), source=str(src))
        if not s.smiles or not math.isfinite(s.sim) or s.sim < min_seed_sim:
            continue
        norm.append(s)
    # Deterministic sort: highest similarity first, tie-broken by (source, smiles)
    norm.sort(key=lambda x: (-x.sim, x.source, x.smiles))
    if max_seeds > 0:
        norm = norm[:max_seeds]
    return norm


def generate_analog_delta_m_candidates(
    target_mass: float | None,
    seeds: Sequence[AnalogSeed | tuple[str, float, str]],
    *,
    candidate_formulas: Sequence[str] | None = None,
    ppm_tol: float = 20.0,
    min_da_tol: float = 0.005,
    min_seed_sim: float = 0.0,
    max_seeds: int = 16,
    max_candidates: int = 256,
    max_per_seed_op: int = 32,
    exclude_seed_keys: bool = True,
    canonicalize_tautomers: bool = True,
) -> list[AnalogDeltaMCandidate]:
    """Generate exact-Δm 1-step biosynthetic NP candidates from spectrally matched seeds.

    Works identically for external spectral library analogs (``clean_lib``) and
    within-batch ``batch_bp`` neighbors.

    Parameters
    ----------
    target_mass:
        Query neutral monoisotopic mass in Daltons. May be ``None`` if
        ``candidate_formulas`` is provided.
    seeds:
        Sequence of ``AnalogSeed`` or ``(seed_smiles, seed_sim, seed_source)`` tuples.
    candidate_formulas:
        Optional top-K candidate molecular formulas (Hill strings). When provided,
        only edits whose exact formula matches one of ``candidate_formulas`` are
        emitted.
    ppm_tol:
        Mass-matching tolerance in ppm (default ``20.0``).
    min_da_tol:
        Absolute Da floor for mass matching (default ``0.005`` Da).
    min_seed_sim:
        Minimum spectral similarity required to use a seed (default ``0.0``).
    max_seeds:
        Maximum number of top-similarity seeds to expand (default ``16``).
    max_candidates:
        Maximum number of deduplicated ``metric_key`` candidates to return (default ``256``).
    max_per_seed_op:
        Cap on unique products emitted per ``(seed, signed_op)`` pair to bound runtime
        on highly symmetric/large molecules (default ``32``).
    exclude_seed_keys:
        If ``True``, exclude any candidate whose ``metric_key`` matches an input seed.

    Returns
    -------
    list[AnalogDeltaMCandidate]
        Deduplicated by exact ``metric_key``, deterministically sorted descending by
        ``score`` (tie-broken by ``metric_key``).
    """
    norm_seeds = _normalize_seeds(seeds, min_seed_sim=min_seed_sim, max_seeds=max_seeds)
    if not norm_seeds:
        return []

    target_formula_counts: list[dict[str, int]] = []
    if candidate_formulas:
        for fm in candidate_formulas:
            if not fm:
                continue
            try:
                target_formula_counts.append(parse_formula(str(fm)))
            except ValueError:
                continue

    if target_mass is None:
        if not target_formula_counts:
            return []
        eff_target_mass = formula_mass(target_formula_counts[0])
    else:
        eff_target_mass = float(target_mass)
        if not math.isfinite(eff_target_mass) or eff_target_mass <= 0.0:
            return []

    # Cache parsed SMILES -> (metric_key, ik14, formula, exact_mass) across seeds
    # so identical products from multiple seeds only invoke tautomer canonicalization once.
    smi_identity_cache: dict[str, tuple[str, str, str, float] | None] = {}
    seed_keys: set[str] = set()

    # Best candidate per metric_key + supporting seed set
    best_by_mk: dict[str, tuple[float, AnalogDeltaMCandidate]] = {}
    seeds_by_mk: dict[str, set[str]] = {}

    for seed in norm_seeds:
        mol = Chem.MolFromSmiles(seed.smiles)
        if mol is None:
            continue
        seed_mass = float(rdMolDescriptors.CalcExactMolWt(mol))
        seed_formula_str = rdMolDescriptors.CalcMolFormula(mol)
        try:
            seed_fcounts = parse_formula(seed_formula_str)
        except ValueError:
            seed_fcounts = None

        matched = match_delta_m_ops(
            eff_target_mass - seed_mass,
            eff_target_mass,
            ppm_tol=ppm_tol,
            min_da_tol=min_da_tol,
            seed_formula_counts=seed_fcounts,
            target_formula_counts_list=target_formula_counts if target_formula_counts else None,
        )
        if not matched:
            continue

        if exclude_seed_keys and abs(eff_target_mass - seed_mass) <= max(eff_target_mass * ppm_tol * 1e-6, min_da_tol):
            sk = metric_key_mol(Chem.Mol(mol)) if canonicalize_tautomers else (Chem.MolToInchiKey(mol)[:14] or None)
            if sk:
                seed_keys.add(sk)

        ranks = _canonical_ranks(mol)

        for op, sign, delta_ppm in matched:
            op_label = f"{'+' if sign > 0 else '-'}{op.name}"
            seen_local_smi: set[str] = set()
            emitted_local = 0

            for prod_mol, prod_smi, site_bonus in _apply_signed_op(mol, ranks, op, sign):
                if prod_smi in seen_local_smi:
                    continue
                seen_local_smi.add(prod_smi)

                ident = smi_identity_cache.get(prod_smi)
                if ident is None and prod_smi not in smi_identity_cache:
                    ik = Chem.MolToInchiKey(prod_mol)
                    ik14 = ik[:14] if ik else ""
                    mk = metric_key_mol(prod_mol) if canonicalize_tautomers else (ik14 or None)
                    if mk and ik14:
                        pmass = float(rdMolDescriptors.CalcExactMolWt(prod_mol))
                        pform = rdMolDescriptors.CalcMolFormula(prod_mol)
                        ident = (mk, ik14, pform, pmass)
                    else:
                        ident = None
                    smi_identity_cache[prod_smi] = ident

                if ident is None:
                    continue

                mk, ik14, pform, pmass = ident
                if exclude_seed_keys and mk in seed_keys:
                    continue

                actual_ppm = (pmass - eff_target_mass) / max(eff_target_mass, 1.0) * 1e6
                base_score = (
                    float(seed.sim)
                    + 0.15 * float(op.prior_weight)
                    + float(site_bonus)
                    - 0.002 * abs(actual_ppm)
                )

                sup = seeds_by_mk.setdefault(mk, set())
                sup.add(seed.smiles)

                cand = AnalogDeltaMCandidate(
                    smiles=prod_smi,
                    metric_key=mk,
                    ik14=ik14,
                    formula=pform,
                    exact_mass=pmass,
                    score=base_score,
                    seed_sim=float(seed.sim),
                    seed_source=seed.source,
                    seed_smiles=seed.smiles,
                    op_name=op_label,
                    delta_ppm=float(actual_ppm),
                    n_supporting_seeds=1,
                    op_prior=float(op.prior_weight),
                )
                prev = best_by_mk.get(mk)
                if prev is None or base_score > prev[0] or (base_score == prev[0] and prod_smi < prev[1].smiles):
                    best_by_mk[mk] = (base_score, cand)

                emitted_local += 1
                if emitted_local >= max_per_seed_op:
                    break

    # Apply multi-seed consensus bonus and sort deterministically
    final_cands: list[AnalogDeltaMCandidate] = []
    for mk, (base_score, cand) in best_by_mk.items():
        n_sup = len(seeds_by_mk[mk])
        final_score = base_score + 0.05 * math.log1p(n_sup - 1)
        final_cands.append(
            AnalogDeltaMCandidate(
                smiles=cand.smiles,
                metric_key=cand.metric_key,
                ik14=cand.ik14,
                formula=cand.formula,
                exact_mass=cand.exact_mass,
                score=final_score,
                seed_sim=cand.seed_sim,
                seed_source=cand.seed_source,
                seed_smiles=cand.seed_smiles,
                op_name=cand.op_name,
                delta_ppm=cand.delta_ppm,
                n_supporting_seeds=n_sup,
                op_prior=cand.op_prior,
            )
        )

    final_cands.sort(key=lambda c: (-c.score, c.metric_key))
    if max_candidates > 0:
        final_cands = final_cands[:max_candidates]
    return final_cands
