from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import formula_mass, parse_formula
from casmi.generate.edits import EDITS, apply_edit

QUERCITRIN = "C[C@H]1[C@@H]([C@H]([C@H]([C@@H](O1)OC2=C(OC3=CC(=CC(=C3C2=O)O)O)C4=CC(=C(C=C4)O)O)O)O)O"
QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"


def _edit(name):
    return next(e for e in EDITS if e.name == name)


def _canon(s):
    return Chem.MolToSmiles(Chem.MolFromSmiles(s))


def test_detach_stereo_annotated_sugar():
    assert _canon(QUERCETIN) in apply_edit(QUERCITRIN, _edit("detach:deoxyhexose"))


def test_attach_detach_roundtrip_mass():
    for e in EDITS:
        for p in apply_edit(QUERCETIN, e):
            m = Chem.MolFromSmiles(p)
            delta = formula_mass(parse_formula(CalcMolFormula(m))) - formula_mass(parse_formula(CalcMolFormula(Chem.MolFromSmiles(QUERCETIN))))
            assert abs(delta - e.mass) < 1e-6, (e.name, p)


def test_stereo_double_bond_does_not_crash():
    assert "C/C=C/C(=O)O" in apply_edit("C/C=C/C(=O)OC", _edit("detach:methyl"))
