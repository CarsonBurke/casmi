"""Fixtures for the T-B pack: fragment filtering by a group's heavy-formula dictionary, peak annotation."""
import importlib.util
from pathlib import Path

import numpy as np

from casmi.chem import ELEMENT_INDEX, MONOISOTOPIC, PROTON
from casmi.molstore import process_smiles

spec = importlib.util.spec_from_file_location("prep", Path(__file__).parents[2] / "scripts/toys/discriminate/prepare.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)
H = ELEMENT_INDEX["H"]


def test_keep_fill_matches_dictionary():
    r = process_smiles("O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12")  # apigenin
    forms = np.asarray(r.formulas, np.int64)
    keys = prep.heavy_keys(forms, H)
    want = np.unique(keys[:3])
    frag_off = np.array([0, len(r.frag_lo)]); formula_off = np.array([0, len(forms)])
    args = (frag_off, np.asarray(r.frag_formula), formula_off, np.asarray(r.formulas), np.asarray(r.frag_lo),
            np.asarray(r.frag_hi), np.asarray(r.frag_cuts), np.array([0]), np.array([0]), np.array([0, len(want)]),
            want, H, np.zeros(2, np.int64))
    n = prep._keep(*args)
    expect = np.isin(keys[np.asarray(r.frag_formula)], want)
    assert n == expect.sum() > 0
    o = [np.zeros(n, np.int32), np.zeros(n, np.int8), np.zeros(n, np.int8), np.zeros(n, np.uint64), np.zeros(n, np.uint64)]
    prep._fill(*args, *o)
    assert (o[3] == np.asarray(r.frag_lo)[expect]).all()
    assert (want[o[0]] == keys[np.asarray(r.frag_formula)][expect]).all()
    assert (o[1] == forms[np.asarray(r.frag_formula)][expect][:, H]).all()


def test_annotation_of_rda_ion():
    from casmi.inverse.annotate import A_MATCHED, N_ANN, N_ELEMENTS, annotate, formula_counts

    f = formula_counts(["C15H10O5"])[0].astype(np.int64)
    # 1,3A+ of apigenin: C7H5O4+ at 153.0182
    m = 7 * MONOISOTOPIC["C"] + 4 * MONOISOTOPIC["H"] + 4 * MONOISOTOPIC["O"] + PROTON
    out = np.zeros((1, N_ANN), np.int16)
    annotate(f, np.array([m]), np.array([PROTON, np.nan]), out)
    assert out[0, A_MATCHED] == 1
    sub = out[0, :N_ELEMENTS]
    assert sub[ELEMENT_INDEX["C"]] == 7 and sub[ELEMENT_INDEX["O"]] == 4 and sub[H] == 4
