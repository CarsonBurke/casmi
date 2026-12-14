from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, RDLogger

from casmi.core.chem import MONOISOTOPIC
from casmi.models.generate import edits as gen_edits

RDLogger.DisableLog("rdApp.*")


@dataclass(frozen=True)
class ExtendedEdit:
    name: str
    mass: float
    kind: str


def _fmass(counts: dict[str, int]) -> float:
    return float(sum(MONOISOTOPIC[k] * v for k, v in counts.items()))


EXTRA_GROUPS: tuple[gen_edits.Group, ...] = (
    gen_edits.Group("fluoro", "F", frozenset({"C"}), "F"),
    gen_edits.Group("chloro", "Cl", frozenset({"C"}), "Cl"),
    gen_edits.Group("bromo", "Br", frozenset({"C"}), "Br"),
    gen_edits.Group("amino", "N", frozenset({"C"}), "NH"),
    gen_edits.Group("ethyl", "CC", frozenset({"C", "N", "O"}), "C2H4"),
    gen_edits.Group("formyl", "C=O", frozenset({"C", "N", "O"}), "CO"),
    gen_edits.Group("carboxyl", "C(=O)O", frozenset({"C"}), "CO2"),
    gen_edits.Group("cyano", "C#N", frozenset({"C"}), "CN"),
    gen_edits.Group("hydroxymethyl", "CO", frozenset({"C"}), "CH2O"),
    gen_edits.Group("trifluoromethyl", "C(F)(F)F", frozenset({"C"}), "CF3"),
    gen_edits.Group("phosphate", "P(=O)(O)O", frozenset({"O", "N"}), "HPO3"),
    gen_edits.Group("phosphoethanolamine", "P(=O)(O)OCCN", frozenset({"O"}), "C2H6NO3P"),
    gen_edits.Group("phosphocholine", "P(=O)([O-])OCC[N+](C)(C)C", frozenset({"O"}), "C5H12NO3P"),
    gen_edits.Group("tiglyl", "C(=O)C(C)=CC", frozenset({"O", "N"}), "C5H6O"),
    gen_edits.Group("isovaleryl", "C(=O)CC(C)C", frozenset({"O", "N"}), "C5H8O"),
    gen_edits.Group("benzoyl", "C(=O)c1ccccc1", frozenset({"O", "N"}), "C7H4O"),
    gen_edits.Group("feruloyl", "C(=O)C=Cc1ccc(O)c(OC)c1", frozenset({"O", "N"}), "C10H8O3"),
    gen_edits.Group("sinapoyl", "C(=O)C=Cc1cc(OC)c(O)c(OC)c1", frozenset({"O", "N"}), "C11H10O4"),
    gen_edits.Group("glcnac", "C1OC(CO)C(O)C(O)C1NC(C)=O", frozenset({"O", "N"}), "C8H13NO5"),
)

_EXTRA_GROUP_COUNTS: dict[str, dict[str, int]] = {
    "fluoro": {"F": 1, "H": -1},
    "chloro": {"Cl": 1, "H": -1},
    "bromo": {"Br": 1, "H": -1},
    "amino": {"N": 1, "H": 1},
    "ethyl": {"C": 2, "H": 4},
    "formyl": {"C": 1, "O": 1},
    "carboxyl": {"C": 1, "O": 2},
    "cyano": {"C": 1, "N": 1, "H": -1},
    "hydroxymethyl": {"C": 1, "H": 2, "O": 1},
    "trifluoromethyl": {"C": 1, "F": 3, "H": -1},
    "phosphate": {"H": 1, "O": 3, "P": 1},
    "phosphoethanolamine": {"C": 2, "H": 6, "N": 1, "O": 3, "P": 1},
    "phosphocholine": {"C": 5, "H": 12, "N": 1, "O": 3, "P": 1},
    "tiglyl": {"C": 5, "H": 6, "O": 1},
    "isovaleryl": {"C": 5, "H": 8, "O": 1},
    "benzoyl": {"C": 7, "H": 4, "O": 1},
    "feruloyl": {"C": 10, "H": 8, "O": 3},
    "sinapoyl": {"C": 11, "H": 10, "O": 4},
    "glcnac": {"C": 8, "H": 13, "N": 1, "O": 5},
}

_EXTRA_GROUP_MASS: dict[str, float] = {k: _fmass(v) for k, v in _EXTRA_GROUP_COUNTS.items()}

_EXTRA_GROUP_MAP = {g.name: g for g in EXTRA_GROUPS}
_EXTRA_PATTERNS = {g.name: Chem.MolFromSmiles(g.smiles) for g in EXTRA_GROUPS}

_SPECIAL_COUNTS: dict[str, dict[str, int]] = {
    "swap:O_to_NH": {"N": 1, "H": 1, "O": -1},
    "swap:NH_to_O": {"O": 1, "N": -1, "H": -1},
    "swap:CH_to_N": {"N": 1, "C": -1, "H": -1},
    "swap:N_to_CH": {"C": 1, "H": 1, "N": -1},
    "swap:F_to_Cl": {"Cl": 1, "F": -1},
    "swap:Cl_to_F": {"F": 1, "Cl": -1},
    "swap:CH2_to_O": {"O": 1, "C": -1, "H": -2},
    "swap:O_to_CH2": {"C": 1, "H": 2, "O": -1},
    "oxo:CH2_to_CO": {"O": 1, "H": -2},
    "oxo:CO_to_CH2": {"H": 2, "O": -1},
    "hyd:add_H2O": {"H": 2, "O": 1},
    "hyd:rem_H2O": {"H": -2, "O": -1},
}

_SPECIAL_MASSES: tuple[tuple[str, float, str], ...] = (
    *((name, _fmass(cnt), name.split(":", 1)[0]) for name, cnt in _SPECIAL_COUNTS.items()),
    ("move:ring_N", 0.0, "move"),
    ("move:fluoro", 0.0, "move"),
    ("move:chloro", 0.0, "move"),
    ("move:amino", 0.0, "move"),
)


def _sanitized(rw: Chem.RWMol) -> str | None:
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
        return None
    return Chem.MolToSmiles(m)


def _attach_extra(mol: Chem.Mol, g: gen_edits.Group) -> set[str]:
    frag = _EXTRA_PATTERNS[g.name]
    out: set[str] = set()
    for a in mol.GetAtoms():
        if a.GetSymbol() not in g.hosts or a.GetTotalNumHs() == 0 or a.GetFormalCharge() != 0:
            continue
        rw = Chem.RWMol(Chem.CombineMols(mol, frag))
        host_rw = rw.GetAtomWithIdx(a.GetIdx())
        if host_rw.GetNumExplicitHs() > 0:
            host_rw.SetNumExplicitHs(host_rw.GetNumExplicitHs() - 1)
        rw.AddBond(a.GetIdx(), mol.GetNumAtoms(), Chem.BondType.SINGLE)
        s = _sanitized(rw)
        if s:
            out.add(s)
    return out


def _detach_extra(mol: Chem.Mol, g: gen_edits.Group) -> set[str]:
    pat = _EXTRA_PATTERNS[g.name]
    out: set[str] = set()
    for match in mol.GetSubstructMatches(pat, uniquify=False):
        mset = set(match)
        external = [(i, n.GetIdx()) for i in match for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() not in mset]
        if len(external) != 1 or external[0][0] != match[0]:
            continue
        host = mol.GetAtomWithIdx(external[0][1])
        if host.GetSymbol() not in g.hosts:
            continue
        if mol.GetBondBetweenAtoms(*external[0]).GetBondType() != Chem.BondType.SINGLE:
            continue
        anchor = external[0][1]
        rw = Chem.RWMol(mol)
        for idx in sorted(mset, reverse=True):
            rw.RemoveAtom(idx)
        new_anchor = anchor - sum(1 for a in mset if a < anchor)
        atom = rw.GetAtomWithIdx(new_anchor)
        atom.SetNoImplicit(False)
        if atom.GetIsAromatic() and atom.GetSymbol() == "N":
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
        s = _sanitized(rw)
        if s:
            out.add(s)
    return out


def _apply_swap(mol: Chem.Mol, name: str) -> set[str]:
    out: set[str] = set()
    if name == "swap:O_to_NH":
        for a in mol.GetAtoms():
            if a.GetSymbol() == "O" and a.GetFormalCharge() == 0 and all(b.GetBondType() == Chem.BondType.SINGLE for b in a.GetBonds()):
                rw = Chem.RWMol(mol)
                rw.GetAtomWithIdx(a.GetIdx()).SetAtomicNum(7)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    elif name == "swap:NH_to_O":
        for a in mol.GetAtoms():
            if a.GetSymbol() == "N" and a.GetFormalCharge() == 0 and a.GetTotalNumHs() >= 1 and all(b.GetBondType() == Chem.BondType.SINGLE for b in a.GetBonds()):
                rw = Chem.RWMol(mol)
                na = rw.GetAtomWithIdx(a.GetIdx())
                na.SetAtomicNum(8)
                na.SetNumExplicitHs(max(a.GetTotalNumHs() - 1, 0))
                s = _sanitized(rw)
                if s:
                    out.add(s)
    elif name == "swap:CH_to_N":
        for a in mol.GetAtoms():
            if a.GetSymbol() == "C" and a.GetIsAromatic() and a.GetTotalNumHs() == 1 and a.GetFormalCharge() == 0:
                rw = Chem.RWMol(mol)
                na = rw.GetAtomWithIdx(a.GetIdx())
                na.SetAtomicNum(7)
                na.SetNumExplicitHs(0)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    elif name == "swap:N_to_CH":
        for a in mol.GetAtoms():
            if a.GetSymbol() == "N" and a.GetIsAromatic() and a.GetTotalNumHs() == 0 and a.GetFormalCharge() == 0 and a.GetDegree() == 2:
                rw = Chem.RWMol(mol)
                na = rw.GetAtomWithIdx(a.GetIdx())
                na.SetAtomicNum(6)
                na.SetNumExplicitHs(1)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    elif name == "swap:F_to_Cl":
        for a in mol.GetAtoms():
            if a.GetSymbol() == "F" and a.GetDegree() == 1:
                rw = Chem.RWMol(mol)
                rw.GetAtomWithIdx(a.GetIdx()).SetAtomicNum(17)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    elif name == "swap:Cl_to_F":
        for a in mol.GetAtoms():
            if a.GetSymbol() == "Cl" and a.GetDegree() == 1:
                rw = Chem.RWMol(mol)
                rw.GetAtomWithIdx(a.GetIdx()).SetAtomicNum(9)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    elif name == "swap:CH2_to_O":
        for a in mol.GetAtoms():
            if a.GetSymbol() == "C" and not a.GetIsAromatic() and a.GetDegree() == 2 and a.GetTotalNumHs() == 2 and a.GetFormalCharge() == 0:
                rw = Chem.RWMol(mol)
                na = rw.GetAtomWithIdx(a.GetIdx())
                na.SetAtomicNum(8)
                na.SetNumExplicitHs(0)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    elif name == "swap:O_to_CH2":
        for a in mol.GetAtoms():
            if a.GetSymbol() == "O" and not a.GetIsAromatic() and a.GetDegree() == 2 and a.GetFormalCharge() == 0:
                rw = Chem.RWMol(mol)
                na = rw.GetAtomWithIdx(a.GetIdx())
                na.SetAtomicNum(6)
                na.SetNumExplicitHs(2)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    return out


def _apply_oxo_hyd(mol: Chem.Mol, name: str) -> set[str]:
    out: set[str] = set()
    if name == "oxo:CH2_to_CO":
        for a in mol.GetAtoms():
            if a.GetSymbol() == "C" and not a.GetIsAromatic() and a.GetTotalNumHs() >= 2 and a.GetFormalCharge() == 0:
                rw = Chem.RWMol(mol)
                o_idx = rw.AddAtom(Chem.Atom(8))
                rw.AddBond(a.GetIdx(), o_idx, Chem.BondType.DOUBLE)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    elif name == "oxo:CO_to_CH2":
        for b in mol.GetBonds():
            if b.GetBondType() != Chem.BondType.DOUBLE:
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetSymbol() == "C" and a2.GetSymbol() == "O" and a2.GetDegree() == 1:
                o_idx = a2.GetIdx()
            elif a2.GetSymbol() == "C" and a1.GetSymbol() == "O" and a1.GetDegree() == 1:
                o_idx = a1.GetIdx()
            else:
                continue
            rw = Chem.RWMol(mol)
            rw.RemoveAtom(o_idx)
            s = _sanitized(rw)
            if s:
                out.add(s)
    elif name == "hyd:add_H2O":
        for b in mol.GetBonds():
            if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetSymbol() != "C" or a2.GetSymbol() != "C":
                continue
            for host in (a1.GetIdx(), a2.GetIdx()):
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                o_idx = rw.AddAtom(Chem.Atom(8))
                rw.AddBond(host, o_idx, Chem.BondType.SINGLE)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    elif name == "hyd:rem_H2O":
        for a in mol.GetAtoms():
            if a.GetSymbol() != "O" or a.GetDegree() != 1 or a.GetTotalNumHs() != 1:
                continue
            c1 = a.GetNeighbors()[0]
            if c1.GetSymbol() != "C" or c1.GetIsAromatic():
                continue
            for b in c1.GetBonds():
                if b.GetBondType() != Chem.BondType.SINGLE:
                    continue
                c2 = b.GetOtherAtom(c1)
                if c2.GetIdx() == a.GetIdx() or c2.GetSymbol() != "C" or c2.GetIsAromatic() or c2.GetTotalNumHs() < 1:
                    continue
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(c1.GetIdx(), c2.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                rw.RemoveAtom(a.GetIdx())
                s = _sanitized(rw)
                if s:
                    out.add(s)
    return out


def _apply_move_ring_n(mol: Chem.Mol) -> set[str]:
    out: set[str] = set()
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) not in (5, 6):
            continue
        ns = [i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "N" and mol.GetAtomWithIdx(i).GetIsAromatic() and mol.GetAtomWithIdx(i).GetTotalNumHs() == 0 and mol.GetAtomWithIdx(i).GetDegree() == 2]
        cs = [i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "C" and mol.GetAtomWithIdx(i).GetIsAromatic() and mol.GetAtomWithIdx(i).GetTotalNumHs() == 1]
        for ni in ns:
            for ci in cs:
                rw = Chem.RWMol(mol)
                an = rw.GetAtomWithIdx(ni)
                ac = rw.GetAtomWithIdx(ci)
                an.SetAtomicNum(6)
                an.SetNumExplicitHs(1)
                ac.SetAtomicNum(7)
                ac.SetNumExplicitHs(0)
                s = _sanitized(rw)
                if s:
                    out.add(s)
        nh_s = [i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "N" and mol.GetAtomWithIdx(i).GetIsAromatic() and mol.GetAtomWithIdx(i).GetTotalNumHs() == 1]
        for ni in nh_s:
            for ci in cs:
                rw = Chem.RWMol(mol)
                an = rw.GetAtomWithIdx(ni)
                ac = rw.GetAtomWithIdx(ci)
                an.SetAtomicNum(6)
                an.SetNumExplicitHs(1)
                ac.SetAtomicNum(7)
                ac.SetNumExplicitHs(1)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    return out


ALL_EDITS: tuple[ExtendedEdit, ...] = (
    *(ExtendedEdit(e.name, float(e.mass), e.kind) for e in gen_edits.EDITS),
    *(ExtendedEdit(f"attach:{g.name}", _EXTRA_GROUP_MASS[g.name], "attach") for g in EXTRA_GROUPS),
    *(ExtendedEdit(f"detach:{g.name}", -_EXTRA_GROUP_MASS[g.name], "detach") for g in EXTRA_GROUPS),
    *(ExtendedEdit(name, mass, kind) for name, mass, kind in _SPECIAL_MASSES),
)

_BASE_EDIT_MAP = {e.name: e for e in gen_edits.EDITS}
_EDIT_BY_NAME = {e.name: e for e in ALL_EDITS}

TWO_STEP_CORE: tuple[str, ...] = (
    "attach:methyl",
    "detach:methyl",
    "attach:hydroxyl",
    "detach:hydroxyl",
    "redox:oxidise_CC",
    "redox:reduce_CC",
    "attach:fluoro",
    "detach:fluoro",
    "attach:chloro",
    "detach:chloro",
    "swap:CH_to_N",
    "swap:N_to_CH",
    "swap:O_to_NH",
    "swap:NH_to_O",
    "oxo:CH2_to_CO",
    "oxo:CO_to_CH2",
)


def _build_two_step_pairs() -> tuple[tuple[ExtendedEdit, ExtendedEdit, float], ...]:
    edits = [_EDIT_BY_NAME[n] for n in TWO_STEP_CORE]
    pairs: list[tuple[ExtendedEdit, ExtendedEdit, float]] = []
    for e1 in edits:
        for e2 in edits:
            m = e1.mass + e2.mass
            if abs(m) < 0.05:
                continue
            pairs.append((e1, e2, m))
    return tuple(pairs)


TWO_STEP_PAIRS: tuple[tuple[ExtendedEdit, ExtendedEdit, float], ...] = _build_two_step_pairs()


def edit_delta_counts(edit: ExtendedEdit) -> dict[str, int]:
    base = _BASE_EDIT_MAP.get(edit.name)
    if base is not None:
        return dict(base.delta_counts)
    if edit.name in _SPECIAL_COUNTS:
        return dict(_SPECIAL_COUNTS[edit.name])
    kind, _, target = edit.name.partition(":")
    if kind == "attach" and target in _EXTRA_GROUP_COUNTS:
        return dict(_EXTRA_GROUP_COUNTS[target])
    if kind == "detach" and target in _EXTRA_GROUP_COUNTS:
        return {k: -v for k, v in _EXTRA_GROUP_COUNTS[target].items()}
    return {}


def apply_extended_edit(smiles: str, edit: ExtendedEdit) -> set[str]:
    if edit.name in _BASE_EDIT_MAP:
        return gen_edits.apply_edit(smiles, _BASE_EDIT_MAP[edit.name])
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set()
    orig = Chem.MolToSmiles(mol)
    if edit.kind == "attach":
        target = edit.name.split(":", 1)[1]
        out = _attach_extra(mol, _EXTRA_GROUP_MAP[target])
    elif edit.kind == "detach":
        target = edit.name.split(":", 1)[1]
        out = _detach_extra(mol, _EXTRA_GROUP_MAP[target])
    elif edit.kind == "swap":
        out = _apply_swap(mol, edit.name)
    elif edit.kind in ("oxo", "hyd"):
        out = _apply_oxo_hyd(mol, edit.name)
    elif edit.name == "move:ring_N":
        out = _apply_move_ring_n(mol)
    elif edit.kind == "move":
        target = edit.name.split(":", 1)[1]
        g = _EXTRA_GROUP_MAP[target]
        out = set()
        for stripped_s in sorted(_detach_extra(mol, g))[:6]:
            sm = Chem.MolFromSmiles(stripped_s)
            if sm is not None:
                out.update(_attach_extra(sm, g))
    else:
        out = set()
    out.discard(orig)
    return out


def apply_targeted_2edits(
    smiles: str,
    delta_mass: float,
    tol: float,
    *,
    max_mid: int = 16,
    max_out: int = 64,
    max_smi_len: int = 220,
) -> list[tuple[str, str]]:
    if len(smiles) > max_smi_len:
        return []
    out: dict[str, str] = {}
    for e1, e2, m in TWO_STEP_PAIRS:
        if abs(m - delta_mass) > tol:
            continue
        mids = sorted(apply_extended_edit(smiles, e1))[:max_mid]
        tag = f"{e1.name}+{e2.name}"
        for ms in mids:
            for gs in apply_extended_edit(ms, e2):
                if gs != smiles and gs not in out:
                    out[gs] = tag
                    if len(out) >= max_out:
                        return list(out.items())
    return list(out.items())
