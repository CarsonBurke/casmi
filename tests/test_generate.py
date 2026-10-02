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


def test_c3_seed_exclusions_drop_truth_records_and_derivatives(tmp_path, monkeypatch):
    import numpy as np
    import polars as pl

    import casmi.eval.candidates as candidates
    from casmi.generate.pipeline import c3_seed_exclusions

    monkeypatch.setattr(candidates, "KEY_CACHE", tmp_path / "keys.parquet")
    edit = {e.name: i for i, e in enumerate(EDITS)}
    truth = "Oc1ccc(/C=C/C(=O)O)cc1"  # p-coumaric acid
    seeds = pl.DataFrame({
        "qid": [0, 0, 0, 0],
        "edit": [edit["move:methyl"], edit["detach:methyl"], edit["detach:methyl"], edit["attach:methyl"]],
        "seed_ik14": ["SELF", "ESTER", "OTHER", "SMALLER"],
        "seed_smiles": [
            "O=C(O)/C=C/c1ccc(O)cc1",  # the truth under another record
            "COC(=O)/C=C/c1ccc(O)cc1",  # its methyl ester: a derivative
            "COC(=O)/C=C/c1cccc(O)c1",  # a relative (meta isomer) that does not contain it
            "O=C(O)/C=C/c1ccccc1",
        ],
    })
    out = c3_seed_exclusions(seeds, pl.DataFrame({"qid": [0], "key": [candidates.metric_key(truth)], "smiles": [truth]}),
                             workers=1)
    assert set(out["seed_ik14"].to_list()) == {"SELF", "ESTER"}
    assert np.all(out["qid"].to_numpy() == 0)
