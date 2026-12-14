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
    gen_edits.Group("carboxyl", "C(=O)O", frozenset({"C"}), "CO2"),
    gen_edits.Group("cyano", "C#N", frozenset({"C"}), "CN"),
    gen_edits.Group("hydroxymethyl", "CO", frozenset({"C"}), "CH2O"),
    gen_edits.Group("trifluoromethyl", "C(F)(F)F", frozenset({"C"}), "CF3"),
    gen_edits.Group("phosphate", "P(=O)(O)O", frozenset({"O", "N"}), "HPO3"),
    gen_edits.Group("phosphoethanolamine", "P(=O)(O)OCCN", frozenset({"O"}), "C2H6NO3P"),
    gen_edits.Group("phosphocholine", "P(=O)([O-])OCC[N+](C)(C)C", frozenset({"O"}), "C5H12NO3P"),
    gen_edits.Group("isovaleryl", "C(=O)CC(C)C", frozenset({"O", "N"}), "C5H8O"),
    gen_edits.Group("benzoyl", "C(=O)c1ccccc1", frozenset({"O", "N"}), "C7H4O"),
    gen_edits.Group("sinapoyl", "C(=O)C=Cc1cc(OC)c(O)c(OC)c1", frozenset({"O", "N"}), "C11H10O4"),
    gen_edits.Group("glcnac", "C1OC(CO)C(O)C(O)C1NC(C)=O", frozenset({"O", "N"}), "C8H13NO5"),
    gen_edits.Group("oleandrose", "C1CC(OC)C(O)C(C)O1", frozenset({"O"}), "C7H12O3"),
    gen_edits.Group("dideoxyhexose", "C1CCC(O)C(C)O1", frozenset({"O"}), "C6H10O2"),
)

_EXTRA_GROUP_COUNTS: dict[str, dict[str, int]] = {
    "fluoro": {"F": 1, "H": -1},
    "chloro": {"Cl": 1, "H": -1},
    "bromo": {"Br": 1, "H": -1},
    "amino": {"N": 1, "H": 1},
    "carboxyl": {"C": 1, "O": 2},
    "cyano": {"C": 1, "N": 1, "H": -1},
    "hydroxymethyl": {"C": 1, "H": 2, "O": 1},
    "trifluoromethyl": {"C": 1, "F": 3, "H": -1},
    "phosphate": {"H": 1, "O": 3, "P": 1},
    "phosphoethanolamine": {"C": 2, "H": 6, "N": 1, "O": 3, "P": 1},
    "phosphocholine": {"C": 5, "H": 12, "N": 1, "O": 3, "P": 1},
    "isovaleryl": {"C": 5, "H": 8, "O": 1},
    "benzoyl": {"C": 7, "H": 4, "O": 1},
    "sinapoyl": {"C": 11, "H": 10, "O": 4},
    "glcnac": {"C": 8, "H": 13, "N": 1, "O": 5},
    "oleandrose": {"C": 7, "H": 12, "O": 3},
    "dideoxyhexose": {"C": 6, "H": 10, "O": 2},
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
    "ring:md_to_guaiacol": {"H": 2},
    "ring:guaiacol_to_md": {"H": -2},
    "ring:md_to_catechol": {"C": -1},
    "ring:catechol_to_md": {"C": 1},
    "chain:elongate_CH2": {"C": 1, "H": 2},
    "chain:shorten_CH2": {"C": -1, "H": -2},
    "chain:elongate_C2H4": {"C": 2, "H": 4},
    "chain:shorten_C2H4": {"C": -2, "H": -4},
    "chain:elongate_C3H6": {"C": 3, "H": 6},
    "chain:shorten_C3H6": {"C": -3, "H": -6},
    "chain:elongate_C4H8": {"C": 4, "H": 8},
    "chain:shorten_C4H8": {"C": -4, "H": -8},
    "carbox:Me_to_COOH": {"O": 2, "H": -2},
    "carbox:COOH_to_Me": {"H": 2, "O": -2},
    "oxy:add_O": {"O": 1},
    "oxy:rem_O": {"O": -1},
    "carb:add_CO": {"C": 1, "O": 1},
    "carb:rem_CO": {"C": -1, "O": -1},
    "redox:open_epoxide": {"H": 2},
    "redox:reduce_CN": {"H": 2},
    "redox:oxidise_CN": {"H": -2},
    "conj:add_gly": {"C": 2, "H": 3, "N": 1, "O": 1},
    "conj:rem_gly": {"C": -2, "H": -3, "N": -1, "O": -1},
}

_SPECIAL_MASSES: tuple[tuple[str, float, str], ...] = (
    *((name, _fmass(cnt), name.split(":", 1)[0]) for name, cnt in _SPECIAL_COUNTS.items()),
    ("move:ring_N", 0.0, "move"),
    ("move:fluoro", 0.0, "move"),
    ("move:chloro", 0.0, "move"),
    ("move:amino", 0.0, "move"),
    ("move:hydroxymethyl", 0.0, "move"),
    ("move:carboxyl", 0.0, "move"),
    ("move:double_bond", 0.0, "move"),
    ("move:carbonyl", 0.0, "move"),
    ("move:swap_O_groups", 0.0, "move"),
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
            if a.GetSymbol() == "C" and not a.GetIsAromatic() and a.GetFormalCharge() == 0:
                if a.GetDegree() == 2 and a.GetTotalNumHs() == 2:
                    rw = Chem.RWMol(mol)
                    na = rw.GetAtomWithIdx(a.GetIdx())
                    na.SetAtomicNum(8)
                    na.SetNumExplicitHs(0)
                    na.SetNoImplicit(False)
                    s = _sanitized(rw)
                    if s:
                        out.add(s)
                elif a.GetDegree() == 1 and a.GetTotalNumHs() == 3:
                    nb = a.GetNeighbors()[0]
                    if nb.GetSymbol() == "C":
                        rw = Chem.RWMol(mol)
                        na = rw.GetAtomWithIdx(a.GetIdx())
                        na.SetAtomicNum(8)
                        na.SetNumExplicitHs(1)
                        na.SetNoImplicit(False)
                        s = _sanitized(rw)
                        if s:
                            out.add(s)
    elif name == "swap:O_to_CH2":
        for a in mol.GetAtoms():
            if a.GetSymbol() == "O" and not a.GetIsAromatic() and a.GetFormalCharge() == 0:
                if a.GetDegree() == 2:
                    rw = Chem.RWMol(mol)
                    na = rw.GetAtomWithIdx(a.GetIdx())
                    na.SetAtomicNum(6)
                    na.SetNumExplicitHs(2)
                    na.SetNoImplicit(False)
                    s = _sanitized(rw)
                    if s:
                        out.add(s)
                elif a.GetDegree() == 1 and a.GetTotalNumHs() == 1:
                    nb = a.GetNeighbors()[0]
                    if nb.GetSymbol() == "C":
                        rw = Chem.RWMol(mol)
                        na = rw.GetAtomWithIdx(a.GetIdx())
                        na.SetAtomicNum(6)
                        na.SetNumExplicitHs(3)
                        na.SetNoImplicit(False)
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
        ri = mol.GetRingInfo()
        for ring in ri.AtomRings():
            if len(ring) == 3:
                o_atoms = [i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "O" and mol.GetAtomWithIdx(i).GetDegree() == 2]
                c_atoms = [i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "C"]
                if len(o_atoms) == 1 and len(c_atoms) == 2:
                    oi = o_atoms[0]
                    for ci in c_atoms:
                        rw = Chem.RWMol(mol)
                        rw.RemoveBond(oi, ci)
                        new_o = rw.AddAtom(Chem.Atom(8))
                        rw.AddBond(ci, new_o, Chem.BondType.SINGLE)
                        s = _sanitized(rw)
                        if s:
                            out.add(s)
        for b in mol.GetBonds():
            if not b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE or b.GetIsAromatic():
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetSymbol() == "C" and a2.GetSymbol() == "O":
                c_at, o_at = a1, a2
            elif a2.GetSymbol() == "C" and a1.GetSymbol() == "O":
                c_at, o_at = a2, a1
            else:
                continue
            if o_at.GetDegree() != 2 or o_at.GetFormalCharge() != 0:
                continue
            has_keto = any(
                nb_b.GetBondType() == Chem.BondType.DOUBLE
                and nb_b.GetOtherAtom(c_at).GetSymbol() == "O"
                and nb_b.GetOtherAtom(c_at).GetDegree() == 1
                for nb_b in c_at.GetBonds()
            )
            if not has_keto:
                continue
            rw = Chem.RWMol(mol)
            rw.RemoveBond(c_at.GetIdx(), o_at.GetIdx())
            new_o = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(c_at.GetIdx(), new_o, Chem.BondType.SINGLE)
            s = _sanitized(rw)
            if s:
                out.add(s)
    elif name == "hyd:rem_H2O":
        oh_atoms: list[tuple[int, int]] = []
        for a in mol.GetAtoms():
            if a.GetSymbol() != "O" or a.GetDegree() != 1 or a.GetTotalNumHs() != 1 or a.GetFormalCharge() != 0:
                continue
            c1 = a.GetNeighbors()[0]
            if c1.GetSymbol() != "C" or c1.GetIsAromatic():
                continue
            oh_atoms.append((a.GetIdx(), c1.GetIdx()))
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
        for i in range(len(oh_atoms)):
            o1, c1 = oh_atoms[i]
            for j in range(i + 1, len(oh_atoms)):
                o2, c2 = oh_atoms[j]
                if c1 == c2:
                    continue
                if mol.GetBondBetweenAtoms(c1, c2) is not None:
                    for keep_o, drop_o, tgt_c in ((o1, o2, c2), (o2, o1, c1)):
                        rw = Chem.RWMol(mol)
                        rw.AddBond(keep_o, tgt_c, Chem.BondType.SINGLE)
                        rw.RemoveAtom(drop_o)
                        s = _sanitized(rw)
                        if s:
                            out.add(s)
        cooh_sites: list[tuple[int, int]] = []
        for o_idx, c_idx in oh_atoms:
            c_at = mol.GetAtomWithIdx(c_idx)
            if any(
                nb_b.GetBondType() == Chem.BondType.DOUBLE
                and nb_b.GetOtherAtom(c_at).GetSymbol() == "O"
                and nb_b.GetOtherAtom(c_at).GetDegree() == 1
                for nb_b in c_at.GetBonds()
            ):
                cooh_sites.append((o_idx, c_idx))
        if cooh_sites and len(oh_atoms) > len(cooh_sites):
            dm = Chem.GetDistanceMatrix(mol)
            cooh_o_set = {x[0] for x in cooh_sites}
            for acid_o, acid_c in cooh_sites:
                for alc_o, alc_c in oh_atoms:
                    if alc_o in cooh_o_set or alc_c == acid_c:
                        continue
                    dist = int(dm[acid_c, alc_o])
                    if dist in (4, 5) and mol.GetBondBetweenAtoms(acid_c, alc_o) is None:
                        rw = Chem.RWMol(mol)
                        rw.AddBond(acid_c, alc_o, Chem.BondType.SINGLE)
                        rw.RemoveAtom(acid_o)
                        s = _sanitized(rw)
                        if s:
                            out.add(s)
    return out


_MD_PAT = Chem.MolFromSmarts("[c;R]1:[c;R]-[O;R]-[CH2;R]-[O;R]-1")
_GUAIACOL_PAT = Chem.MolFromSmarts("[c]([OH])[c]([O][CH3])")
_CATECHOL_PAT = Chem.MolFromSmarts("[c]([OH])[c]([OH])")


def _apply_ring_md(mol: Chem.Mol, name: str) -> set[str]:
    out: set[str] = set()
    if name == "ring:md_to_guaiacol":
        for match in mol.GetSubstructMatches(_MD_PAT):
            _c1, _c2, o1, ch2, o2 = match
            for break_o in (o1, o2):
                rw = Chem.RWMol(mol)
                rw.RemoveBond(break_o, ch2)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    elif name == "ring:md_to_catechol":
        for match in mol.GetSubstructMatches(_MD_PAT):
            _c1, _c2, _o1, ch2, _o2 = match
            rw = Chem.RWMol(mol)
            rw.RemoveAtom(ch2)
            s = _sanitized(rw)
            if s:
                out.add(s)
    elif name == "ring:guaiacol_to_md":
        for match in mol.GetSubstructMatches(_GUAIACOL_PAT):
            _c1, oh, _c2, _ome, ch3 = match
            rw = Chem.RWMol(mol)
            rw.AddBond(oh, ch3, Chem.BondType.SINGLE)
            s = _sanitized(rw)
            if s:
                out.add(s)
    elif name == "ring:catechol_to_md":
        for match in mol.GetSubstructMatches(_CATECHOL_PAT):
            _c1, o1, _c2, o2 = match
            rw = Chem.RWMol(mol)
            ch2 = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(o1, ch2, Chem.BondType.SINGLE)
            rw.AddBond(o2, ch2, Chem.BondType.SINGLE)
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


def _apply_chain(mol: Chem.Mol, name: str) -> set[str]:
    out: set[str] = set()
    parts = name.split(":", 1)[1].split("_", 1)
    if len(parts) != 2:
        return out
    op, unit = parts
    k_map = {"CH2": 1, "C2H4": 2, "C3H6": 3, "C4H8": 4}
    k = k_map.get(unit, 0)
    if k <= 0:
        return out
    ri = mol.GetRingInfo()
    atom_min_ring: dict[int, int] = {}
    for ring in ri.AtomRings():
        rlen = len(ring)
        for idx in ring:
            prev_r = atom_min_ring.get(idx)
            if prev_r is None or rlen < prev_r:
                atom_min_ring[idx] = rlen

    def _bond_allows_chain(b: Chem.Bond) -> bool:
        if b.GetBondType() != Chem.BondType.SINGLE or b.GetIsAromatic():
            return False
        if not b.IsInRing():
            return True
        i1, i2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        return atom_min_ring.get(i1, 0) >= 8 and atom_min_ring.get(i2, 0) >= 8

    if op == "elongate":
        for b in mol.GetBonds():
            if not _bond_allows_chain(b):
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetSymbol() != "C" or a2.GetSymbol() != "C" or a1.GetIsAromatic() or a2.GetIsAromatic():
                continue
            if a1.GetFormalCharge() != 0 or a2.GetFormalCharge() != 0:
                continue
            is_ch2_or_3 = (
                (a1.GetTotalNumHs() >= 2 and a1.GetDegree() <= 2)
                or (a2.GetTotalNumHs() >= 2 and a2.GetDegree() <= 2)
            )
            if not is_ch2_or_3:
                continue
            rw = Chem.RWMol(mol)
            i1, i2 = a1.GetIdx(), a2.GetIdx()
            rw.RemoveBond(i1, i2)
            prev = i1
            for _ in range(k):
                nc = rw.AddAtom(Chem.Atom(6))
                rw.AddBond(prev, nc, Chem.BondType.SINGLE)
                prev = nc
            rw.AddBond(prev, i2, Chem.BondType.SINGLE)
            s = _sanitized(rw)
            if s:
                out.add(s)
    elif op == "shorten":
        ch2_set: set[int] = set()
        for a in mol.GetAtoms():
            in_small_ring = a.IsInRing() and atom_min_ring.get(a.GetIdx(), 0) < 8
            if (
                a.GetSymbol() == "C"
                and not in_small_ring
                and not a.GetIsAromatic()
                and a.GetFormalCharge() == 0
                and a.GetDegree() == 2
                and a.GetTotalNumHs() == 2
            ):
                bs = list(a.GetBonds())
                if all(
                    bb.GetBondType() == Chem.BondType.SINGLE
                    and bb.GetOtherAtom(a).GetSymbol() == "C"
                    and not bb.GetOtherAtom(a).GetIsAromatic()
                    for bb in bs
                ):
                    ch2_set.add(a.GetIdx())
        if len(ch2_set) < k:
            return out
        visited: set[int] = set()
        for start in sorted(ch2_set):
            if start in visited:
                continue
            nbs_in = [n.GetIdx() for n in mol.GetAtomWithIdx(start).GetNeighbors() if n.GetIdx() in ch2_set]
            if len(nbs_in) > 1:
                continue
            run = [start]
            visited.add(start)
            cur = start
            while True:
                nxt = [n.GetIdx() for n in mol.GetAtomWithIdx(cur).GetNeighbors() if n.GetIdx() in ch2_set and n.GetIdx() not in visited]
                if not nxt:
                    break
                cur = nxt[0]
                visited.add(cur)
                run.append(cur)
            if len(run) < k:
                continue
            drop = run[:k]
            drop_set = set(drop)
            end_a = [n.GetIdx() for n in mol.GetAtomWithIdx(drop[0]).GetNeighbors() if n.GetIdx() not in drop_set]
            end_b = [n.GetIdx() for n in mol.GetAtomWithIdx(drop[-1]).GetNeighbors() if n.GetIdx() not in drop_set]
            if len(end_a) != 1 or len(end_b) != 1 or end_a[0] == end_b[0]:
                continue
            u, v = end_a[0], end_b[0]
            if mol.GetBondBetweenAtoms(u, v) is not None:
                continue
            rw = Chem.RWMol(mol)
            rw.AddBond(u, v, Chem.BondType.SINGLE)
            for idx in sorted(drop, reverse=True):
                rw.RemoveAtom(idx)
            s = _sanitized(rw)
            if s:
                out.add(s)
    return out


def _apply_carbox(mol: Chem.Mol, name: str) -> set[str]:
    out: set[str] = set()
    if name == "carbox:Me_to_COOH":
        for a in mol.GetAtoms():
            if (
                a.GetSymbol() == "C"
                and not a.GetIsAromatic()
                and a.GetFormalCharge() == 0
                and a.GetDegree() == 1
                and a.GetTotalNumHs() == 3
            ):
                nb = a.GetNeighbors()[0]
                if nb.GetSymbol() != "C":
                    continue
                rw = Chem.RWMol(mol)
                ci = a.GetIdx()
                o1 = rw.AddAtom(Chem.Atom(8))
                o2 = rw.AddAtom(Chem.Atom(8))
                rw.AddBond(ci, o1, Chem.BondType.DOUBLE)
                rw.AddBond(ci, o2, Chem.BondType.SINGLE)
                rw.GetAtomWithIdx(ci).SetNumExplicitHs(0)
                rw.GetAtomWithIdx(ci).SetNoImplicit(False)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    elif name == "carbox:COOH_to_Me":
        for a in mol.GetAtoms():
            if a.GetSymbol() != "C" or a.GetIsAromatic() or a.GetFormalCharge() != 0 or a.GetDegree() != 3:
                continue
            dbl_o: list[int] = []
            oh_o: list[int] = []
            c_nbs: list[int] = []
            for b in a.GetBonds():
                nb = b.GetOtherAtom(a)
                if b.GetBondType() == Chem.BondType.DOUBLE and nb.GetSymbol() == "O" and nb.GetDegree() == 1:
                    dbl_o.append(nb.GetIdx())
                elif b.GetBondType() == Chem.BondType.SINGLE and nb.GetSymbol() == "O" and nb.GetDegree() == 1 and nb.GetTotalNumHs() == 1:
                    oh_o.append(nb.GetIdx())
                elif b.GetBondType() == Chem.BondType.SINGLE and nb.GetSymbol() == "C":
                    c_nbs.append(nb.GetIdx())
            if len(dbl_o) == 1 and len(oh_o) == 1 and len(c_nbs) == 1:
                rw = Chem.RWMol(mol)
                for oi in sorted((dbl_o[0], oh_o[0]), reverse=True):
                    rw.RemoveAtom(oi)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    return out


def _apply_oxy(mol: Chem.Mol, name: str) -> set[str]:
    out: set[str] = set()
    if name == "oxy:add_O":
        for b in mol.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic():
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                if a1.GetSymbol() == "C" and a2.GetSymbol() == "C":
                    rw = Chem.RWMol(mol)
                    rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                    oi = rw.AddAtom(Chem.Atom(8))
                    rw.AddBond(a1.GetIdx(), oi, Chem.BondType.SINGLE)
                    rw.AddBond(a2.GetIdx(), oi, Chem.BondType.SINGLE)
                    s = _sanitized(rw)
                    if s:
                        out.add(s)
        for a in mol.GetAtoms():
            if a.GetSymbol() == "S" and not a.GetIsAromatic() and a.GetFormalCharge() == 0 and a.GetDegree() in (2, 3):
                rw = Chem.RWMol(mol)
                oi = rw.AddAtom(Chem.Atom(8))
                rw.AddBond(a.GetIdx(), oi, Chem.BondType.DOUBLE)
                s = _sanitized(rw)
                if s:
                    out.add(s)
            if a.GetSymbol() == "C" and not a.GetIsAromatic() and a.GetFormalCharge() == 0:
                has_keto = any(
                    bb.GetBondType() == Chem.BondType.DOUBLE
                    and bb.GetOtherAtom(a).GetSymbol() == "O"
                    and bb.GetOtherAtom(a).GetDegree() == 1
                    for bb in a.GetBonds()
                )
                if not has_keto:
                    continue
                for bb in a.GetBonds():
                    if bb.GetBondType() != Chem.BondType.SINGLE:
                        continue
                    nb = bb.GetOtherAtom(a)
                    if nb.GetSymbol() != "C":
                        continue
                    rw = Chem.RWMol(mol)
                    rw.RemoveBond(a.GetIdx(), nb.GetIdx())
                    oi = rw.AddAtom(Chem.Atom(8))
                    rw.AddBond(a.GetIdx(), oi, Chem.BondType.SINGLE)
                    rw.AddBond(oi, nb.GetIdx(), Chem.BondType.SINGLE)
                    s = _sanitized(rw)
                    if s:
                        out.add(s)
        for a in mol.GetAtoms():
            if (
                a.GetSymbol() == "C"
                and not a.GetIsAromatic()
                and a.GetFormalCharge() == 0
                and a.GetDegree() == 1
                and a.GetTotalNumHs() == 3
            ):
                nb = a.GetNeighbors()[0]
                if nb.GetSymbol() == "C":
                    rw = Chem.RWMol(mol)
                    rw.RemoveBond(a.GetIdx(), nb.GetIdx())
                    oi = rw.AddAtom(Chem.Atom(8))
                    rw.AddBond(nb.GetIdx(), oi, Chem.BondType.SINGLE)
                    rw.AddBond(oi, a.GetIdx(), Chem.BondType.SINGLE)
                    s = _sanitized(rw)
                    if s:
                        out.add(s)
    elif name == "oxy:rem_O":
        ri = mol.GetRingInfo()
        epox_o: set[int] = set()
        for ring in ri.AtomRings():
            if len(ring) == 3:
                os_r = [i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "O" and mol.GetAtomWithIdx(i).GetDegree() == 2]
                cs_r = [i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "C"]
                if len(os_r) == 1 and len(cs_r) == 2:
                    oi = os_r[0]
                    epox_o.add(oi)
                    c1, c2 = cs_r
                    b_cc = mol.GetBondBetweenAtoms(c1, c2)
                    if b_cc is not None and b_cc.GetBondType() == Chem.BondType.SINGLE:
                        rw = Chem.RWMol(mol)
                        rw.GetBondBetweenAtoms(c1, c2).SetBondType(Chem.BondType.DOUBLE)
                        rw.RemoveAtom(oi)
                        s = _sanitized(rw)
                        if s:
                            out.add(s)
        for b in mol.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE:
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                if a1.GetSymbol() == "S" and a2.GetSymbol() == "O" and a2.GetDegree() == 1:
                    oi = a2.GetIdx()
                elif a2.GetSymbol() == "S" and a1.GetSymbol() == "O" and a1.GetDegree() == 1:
                    oi = a1.GetIdx()
                else:
                    continue
                rw = Chem.RWMol(mol)
                rw.RemoveAtom(oi)
                s = _sanitized(rw)
                if s:
                    out.add(s)
        for a in mol.GetAtoms():
            if (
                a.GetSymbol() == "O"
                and a.GetIdx() not in epox_o
                and not a.GetIsAromatic()
                and a.GetFormalCharge() == 0
                and a.GetDegree() == 2
            ):
                nbs = list(a.GetNeighbors())
                if len(nbs) == 2 and nbs[0].GetSymbol() == "C" and nbs[1].GetSymbol() == "C":
                    u, v = nbs[0].GetIdx(), nbs[1].GetIdx()
                    if mol.GetBondBetweenAtoms(u, v) is None:
                        rw = Chem.RWMol(mol)
                        rw.AddBond(u, v, Chem.BondType.SINGLE)
                        rw.RemoveAtom(a.GetIdx())
                        s = _sanitized(rw)
                        if s:
                            out.add(s)
    return out


def _apply_carb(mol: Chem.Mol, name: str) -> set[str]:
    out: set[str] = set()
    if name == "carb:add_CO":
        for b in mol.GetBonds():
            if b.GetBondType() != Chem.BondType.SINGLE or b.GetIsAromatic():
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            s1, s2 = a1.GetSymbol(), a2.GetSymbol()
            if not ((s1 == "C" and s2 in ("O", "N")) or (s2 == "C" and s1 in ("O", "N"))):
                continue
            rw = Chem.RWMol(mol)
            i1, i2 = a1.GetIdx(), a2.GetIdx()
            rw.RemoveBond(i1, i2)
            ci = rw.AddAtom(Chem.Atom(6))
            oi = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(i1, ci, Chem.BondType.SINGLE)
            rw.AddBond(ci, i2, Chem.BondType.SINGLE)
            rw.AddBond(ci, oi, Chem.BondType.DOUBLE)
            s = _sanitized(rw)
            if s:
                out.add(s)
    elif name == "carb:rem_CO":
        for a in mol.GetAtoms():
            if a.GetSymbol() != "C" or a.GetIsAromatic() or a.GetFormalCharge() != 0 or a.GetDegree() != 3:
                continue
            dbl_o: list[int] = []
            others: list[int] = []
            for b in a.GetBonds():
                nb = b.GetOtherAtom(a)
                if b.GetBondType() == Chem.BondType.DOUBLE and nb.GetSymbol() == "O" and nb.GetDegree() == 1:
                    dbl_o.append(nb.GetIdx())
                elif b.GetBondType() == Chem.BondType.SINGLE and nb.GetSymbol() in ("C", "O", "N"):
                    others.append(nb.GetIdx())
            if len(dbl_o) == 1 and len(others) == 2:
                u, v = others
                if mol.GetBondBetweenAtoms(u, v) is None:
                    rw = Chem.RWMol(mol)
                    rw.AddBond(u, v, Chem.BondType.SINGLE)
                    for idx in sorted((a.GetIdx(), dbl_o[0]), reverse=True):
                        rw.RemoveAtom(idx)
                    s = _sanitized(rw)
                    if s:
                        out.add(s)
    return out


def _apply_ext_redox(mol: Chem.Mol, name: str) -> set[str]:
    out: set[str] = set()
    if name == "redox:open_epoxide":
        ri = mol.GetRingInfo()
        for ring in ri.AtomRings():
            if len(ring) != 3:
                continue
            os_r = [i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "O" and mol.GetAtomWithIdx(i).GetDegree() == 2]
            cs_r = [i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "C"]
            if len(os_r) == 1 and len(cs_r) == 2:
                oi = os_r[0]
                for ci in cs_r:
                    rw = Chem.RWMol(mol)
                    rw.RemoveBond(oi, ci)
                    s = _sanitized(rw)
                    if s:
                        out.add(s)
    elif name == "redox:reduce_CN":
        for b in mol.GetBonds():
            if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if {a1.GetSymbol(), a2.GetSymbol()} != {"C", "N"}:
                continue
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
            for idx in (a1.GetIdx(), a2.GetIdx()):
                at = rw.GetAtomWithIdx(idx)
                at.SetNoImplicit(False)
                if not at.GetIsAromatic():
                    at.SetNumExplicitHs(0)
            s = _sanitized(rw)
            if s:
                out.add(s)
    elif name == "redox:oxidise_CN":
        for b in mol.GetBonds():
            if b.GetBondType() != Chem.BondType.SINGLE or b.GetIsAromatic():
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if {a1.GetSymbol(), a2.GetSymbol()} != {"C", "N"}:
                continue
            if a1.GetTotalNumHs() < 1 or a2.GetTotalNumHs() < 1:
                continue
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
            for idx in (a1.GetIdx(), a2.GetIdx()):
                at = rw.GetAtomWithIdx(idx)
                at.SetNoImplicit(False)
                if not at.GetIsAromatic():
                    at.SetNumExplicitHs(0)
            s = _sanitized(rw)
            if s:
                out.add(s)
    return out


_GLY_PAT = Chem.MolFromSmarts("[CX3](=O)[NX3H1][CH2][CX3](=O)[OX2H1]")
_GLY_FRAG = Chem.MolFromSmiles("NCC(=O)O")


def _apply_conj(mol: Chem.Mol, name: str) -> set[str]:
    out: set[str] = set()
    if name == "conj:add_gly":
        for a in mol.GetAtoms():
            if a.GetSymbol() != "C" or a.GetIsAromatic() or a.GetFormalCharge() != 0 or a.GetDegree() != 3:
                continue
            dbl_o = [
                b.GetOtherAtomIdx(a.GetIdx())
                for b in a.GetBonds()
                if b.GetBondType() == Chem.BondType.DOUBLE
                and b.GetOtherAtom(a).GetSymbol() == "O"
                and b.GetOtherAtom(a).GetDegree() == 1
            ]
            oh_o = [
                b.GetOtherAtomIdx(a.GetIdx())
                for b in a.GetBonds()
                if b.GetBondType() == Chem.BondType.SINGLE
                and b.GetOtherAtom(a).GetSymbol() == "O"
                and b.GetOtherAtom(a).GetDegree() == 1
                and b.GetOtherAtom(a).GetTotalNumHs() == 1
            ]
            if len(dbl_o) == 1 and len(oh_o) == 1:
                rw = Chem.RWMol(Chem.CombineMols(mol, _GLY_FRAG))
                n_idx = mol.GetNumAtoms()
                rw.AddBond(a.GetIdx(), n_idx, Chem.BondType.SINGLE)
                rw.RemoveAtom(oh_o[0])
                s = _sanitized(rw)
                if s:
                    out.add(s)
    elif name == "conj:rem_gly":
        for m in mol.GetSubstructMatches(_GLY_PAT):
            c_acyl, n_at, ch2, c_term, o_term = m[0], m[2], m[3], m[4], m[6]
            drop = [i for i in m[2:]]
            rw = Chem.RWMol(mol)
            new_oh = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(c_acyl, new_oh, Chem.BondType.SINGLE)
            for idx in sorted(set(drop), reverse=True):
                rw.RemoveAtom(idx)
            s = _sanitized(rw)
            if s:
                out.add(s)
    return out


def _apply_move_double_bond(mol: Chem.Mol) -> set[str]:
    out: set[str] = set()
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
            continue
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if a1.GetSymbol() != "C" or a2.GetSymbol() != "C":
            continue
        for pivot, other in ((a1, a2), (a2, a1)):
            for nb_b in pivot.GetBonds():
                if nb_b.GetIdx() == b.GetIdx() or nb_b.GetBondType() != Chem.BondType.SINGLE or nb_b.GetIsAromatic():
                    continue
                c3 = nb_b.GetOtherAtom(pivot)
                if c3.GetSymbol() != "C" or c3.GetIsAromatic() or c3.GetTotalNumHs() < 1 or c3.GetFormalCharge() != 0:
                    continue
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                rw.GetBondWithIdx(nb_b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                for idx in (other.GetIdx(), pivot.GetIdx(), c3.GetIdx()):
                    at = rw.GetAtomWithIdx(idx)
                    at.SetNoImplicit(False)
                    if not at.GetIsAromatic():
                        at.SetNumExplicitHs(0)
                s = _sanitized(rw)
                if s:
                    out.add(s)
    return out


def _apply_move_carbonyl(mol: Chem.Mol) -> set[str]:
    out: set[str] = set()
    ketos: list[tuple[int, int]] = []
    ch2s: list[int] = []
    for a in mol.GetAtoms():
        if a.GetSymbol() != "C" or a.GetIsAromatic() or a.GetFormalCharge() != 0:
            continue
        if a.GetTotalNumHs() >= 2:
            ch2s.append(a.GetIdx())
        dbl_os = [
            b.GetOtherAtomIdx(a.GetIdx())
            for b in a.GetBonds()
            if b.GetBondType() == Chem.BondType.DOUBLE
            and b.GetOtherAtom(a).GetSymbol() == "O"
            and b.GetOtherAtom(a).GetDegree() == 1
        ]
        if len(dbl_os) == 1 and not any(
            b.GetBondType() == Chem.BondType.SINGLE and b.GetOtherAtom(a).GetSymbol() in ("O", "N")
            for b in a.GetBonds()
        ):
            ketos.append((a.GetIdx(), dbl_os[0]))
    if not ketos or not ch2s:
        return out
    for c_old, o_old in ketos[:4]:
        for c_new in ch2s[:16]:
            if c_new == c_old:
                continue
            rw = Chem.RWMol(mol)
            new_o = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(c_new, new_o, Chem.BondType.DOUBLE)
            rw.GetAtomWithIdx(c_new).SetNumExplicitHs(0)
            rw.GetAtomWithIdx(c_new).SetNoImplicit(False)
            rw.RemoveAtom(o_old)
            s = _sanitized(rw)
            if s:
                out.add(s)
    return out


def _apply_swap_o_groups(mol: Chem.Mol) -> set[str]:
    out: set[str] = set()
    n_tot = mol.GetNumAtoms()
    o_bonds: list[tuple[int, int, set[int]]] = []
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE or b.GetIsAromatic():
            continue
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if a1.GetSymbol() == "O" and a1.GetDegree() == 2 and a1.GetFormalCharge() == 0 and a2.GetSymbol() == "C":
            o_idx, c_idx = a1.GetIdx(), a2.GetIdx()
        elif a2.GetSymbol() == "O" and a2.GetDegree() == 2 and a2.GetFormalCharge() == 0 and a1.GetSymbol() == "C":
            o_idx, c_idx = a2.GetIdx(), a1.GetIdx()
        else:
            continue
        other_nbs = [n for n in mol.GetAtomWithIdx(o_idx).GetNeighbors() if n.GetIdx() != c_idx]
        if not other_nbs:
            continue
        side = gen_edits._terminal_group_atoms(mol, c_idx, o_idx)
        if side is None or len(side) == 0 or len(side) > max(24, n_tot // 2):
            continue
        o_bonds.append((o_idx, c_idx, set(side)))
    if len(o_bonds) < 2:
        return out
    seen_pairs: set[tuple[int, int]] = set()
    for i in range(len(o_bonds)):
        o1, c1, s1 = o_bonds[i]
        for j in range(i + 1, len(o_bonds)):
            o2, c2, s2 = o_bonds[j]
            if o1 == o2 or (o1 in s2) or (o2 in s1) or (not s1.isdisjoint(s2)):
                continue
            if len(s1) == 1 and len(s2) == 1:
                continue
            pk = (min(o1, o2), max(o1, o2))
            if pk in seen_pairs:
                continue
            seen_pairs.add(pk)
            rw = Chem.RWMol(mol)
            rw.RemoveBond(o1, c1)
            rw.RemoveBond(o2, c2)
            rw.AddBond(o1, c2, Chem.BondType.SINGLE)
            rw.AddBond(o2, c1, Chem.BondType.SINGLE)
            s = _sanitized(rw)
            if s:
                out.add(s)
            if len(out) >= 32:
                return out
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
    elif edit.kind == "ring":
        out = _apply_ring_md(mol, edit.name)
    elif edit.kind == "chain":
        out = _apply_chain(mol, edit.name)
    elif edit.kind == "carbox":
        out = _apply_carbox(mol, edit.name)
    elif edit.kind == "oxy":
        out = _apply_oxy(mol, edit.name)
    elif edit.kind == "carb":
        out = _apply_carb(mol, edit.name)
    elif edit.kind == "redox":
        out = _apply_ext_redox(mol, edit.name)
    elif edit.kind == "conj":
        out = _apply_conj(mol, edit.name)
    elif edit.name == "move:ring_N":
        out = _apply_move_ring_n(mol)
    elif edit.name == "move:double_bond":
        out = _apply_move_double_bond(mol)
    elif edit.name == "move:carbonyl":
        out = _apply_move_carbonyl(mol)
    elif edit.name == "move:swap_O_groups":
        out = _apply_swap_o_groups(mol)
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


BIO_TWO_STEP_SPECS: tuple[tuple[str, str], ...] = (
    ("attach:methyl", "attach:methyl"),
    ("detach:methyl", "detach:methyl"),
    ("attach:hydroxyl", "attach:hydroxyl"),
    ("detach:hydroxyl", "detach:hydroxyl"),
    ("attach:hydroxyl", "attach:methyl"),
    ("detach:hydroxyl", "detach:methyl"),
    ("attach:hydroxyl", "detach:methyl"),
    ("detach:hydroxyl", "attach:methyl"),
    ("attach:hydroxyl", "attach:methoxy"),
    ("detach:hydroxyl", "detach:methoxy"),
    ("attach:methyl", "attach:methoxy"),
    ("detach:methyl", "detach:methoxy"),
    ("redox:oxidise_CC", "redox:oxidise_CC"),
    ("redox:reduce_CC", "redox:reduce_CC"),
    ("attach:hydroxyl", "redox:oxidise_CC"),
    ("attach:hydroxyl", "redox:reduce_CC"),
    ("detach:hydroxyl", "redox:oxidise_CC"),
    ("detach:hydroxyl", "redox:reduce_CC"),
    ("attach:methyl", "redox:oxidise_CC"),
    ("attach:methyl", "redox:reduce_CC"),
    ("detach:methyl", "redox:oxidise_CC"),
    ("detach:methyl", "redox:reduce_CC"),
    ("attach:methoxy", "redox:oxidise_CC"),
    ("attach:methoxy", "redox:reduce_CC"),
    ("ring:md_to_guaiacol", "detach:methyl"),
    ("ring:md_to_guaiacol", "attach:methyl"),
    ("ring:md_to_guaiacol", "attach:hydroxyl"),
    ("ring:md_to_catechol", "attach:methyl"),
    ("ring:guaiacol_to_md", "attach:methyl"),
    ("ring:guaiacol_to_md", "detach:methyl"),
    ("attach:pentose", "attach:pentose"),
    ("attach:hexose", "attach:hexose"),
    ("attach:hexose", "attach:pentose"),
    ("attach:hexose", "attach:deoxyhexose"),
    ("attach:pentose", "attach:methyl"),
    ("attach:pentose", "attach:hydroxyl"),
    ("attach:pentose", "attach:methoxy"),
    ("attach:hexose", "attach:methyl"),
    ("attach:hexose", "attach:hydroxyl"),
    ("attach:hexose", "attach:methoxy"),
    ("attach:hexose", "attach:acetyl"),
    ("attach:tiglyl", "attach:hydroxyl"),
    ("attach:tiglyl", "detach:hydroxyl"),
    ("attach:tiglyl", "attach:methyl"),
    ("attach:tiglyl", "redox:oxidise_CC"),
    ("attach:prenyl", "attach:hydroxyl"),
    ("attach:prenyl", "attach:methyl"),
    ("attach:acetyl", "attach:hydroxyl"),
    ("attach:acetyl", "attach:methyl"),
    ("attach:oleandrose", "attach:methyl"),
    ("attach:oleandrose", "attach:hydroxyl"),
    ("attach:phosphoethanolamine", "redox:oxidise_CC"),
    ("attach:phosphoethanolamine", "redox:reduce_CC"),
    ("attach:phosphoethanolamine", "attach:hydroxyl"),
    ("oxo:CH2_to_CO", "attach:hydroxyl"),
    ("oxo:CH2_to_CO", "attach:methyl"),
    ("hyd:add_H2O", "attach:methyl"),
    ("hyd:rem_H2O", "attach:methyl"),
)


def bio_two_step_delta_counts() -> list[tuple[str, str, dict[str, int]]]:
    out: list[tuple[str, str, dict[str, int]]] = []
    for n1, n2 in BIO_TWO_STEP_SPECS:
        c1 = edit_delta_counts(_EDIT_BY_NAME[n1])
        c2 = edit_delta_counts(_EDIT_BY_NAME[n2])
        comb: dict[str, int] = dict(c1)
        for el, v in c2.items():
            nv = comb.get(el, 0) + v
            if nv == 0:
                comb.pop(el, None)
            else:
                comb[el] = nv
        if comb:
            out.append((n1, n2, comb))
    return out


def apply_named_2edit(
    smiles: str,
    name1: str,
    name2: str,
    *,
    max_mid: int = 12,
    max_out: int = 32,
    max_smi_len: int = 320,
) -> list[str]:
    if len(smiles) > max_smi_len:
        return []
    e1 = _EDIT_BY_NAME.get(name1)
    e2 = _EDIT_BY_NAME.get(name2)
    if e1 is None or e2 is None:
        return []
    out: list[str] = []
    seen: set[str] = {smiles}
    for ms in sorted(apply_extended_edit(smiles, e1))[:max_mid]:
        for gs in sorted(apply_extended_edit(ms, e2)):
            if gs not in seen:
                seen.add(gs)
                out.append(gs)
                if len(out) >= max_out:
                    return out
    return out


def apply_targeted_2edits(
    smiles: str,
    delta_mass: float,
    tol: float,
    *,
    max_mid: int = 16,
    max_out: int = 64,
    max_smi_len: int = 320,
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
