from types import SimpleNamespace

import numpy as np
from rdkit import Chem

from casmi import chem
from scripts.discovery import valence_assembly_identity as identity


def fixture():
    # A low catalogue anchor of a higher written alias, a true positional
    # isomer, a repeated drawing, and unrelated ambiguous low drawings.
    native = np.array([[40, 20, 30, 22, 40, 44, 34], [10, 11, 15, 12, 13, 16, 17]], np.uint64)
    skeleton = np.array([[4, 2, 3, 2, 4, 4, 3], [1, 3, 2, 1, 1, 2, 3]], np.uint64)
    prices = np.array([[-np.inf, -20, -11, 4, 3, 1, -12], [-np.inf, -3, -1, 2, 1, -3, -4]])
    loc = np.array([[100, 200, 300, -1, -2, -3, -4], [201, 202, 203, -5, -6, -7, -8]])
    words = np.asarray([b"first", b"second"])
    return SimpleNamespace(
        native=native, skeleton=skeleton, prices=prices, loc=loc, fixed=3, labels=SimpleNamespace(words=words)
    )


def test_ambiguous_classes_with_catalogue_anchor_and_unrelated_ties():
    rows = fixture()
    ids, exact, where = identity.groups(rows)
    assert set(exact) == {0, 4}
    assert set(where) == {0, 1, 3, 4, 5, 7, 10, 11}
    req = identity.requests(rows, ids, where)
    assert req.public.tolist() == [200]
    assert req.generated.tolist() == [0, 2, 4, 5]
    words = np.array([b"covered", b"isomer", b"second", b""])
    assert identity.settle(rows, ids, where, req, words, np.array([b"covered"])) == 2
    assert ids[0, 0] == ids[0, 4] != ids[0, 5]
    assert ids[0, 1] == ids[0, 3]
    assert ids[1, 0] == ids[1, 3] != ids[1, 4]


def test_nothing_to_resolve_or_repeat():
    rows = fixture()
    rows.skeleton[:] = np.arange(rows.native.size).reshape(rows.native.shape) + 1
    rows.native[:] = rows.skeleton
    ids, exact, where = identity.groups(rows)
    assert len(exact) == len(where) == 0
    req = identity.requests(rows, ids, where)
    assert identity.settle(rows, ids, where, req, np.zeros(0, "S14"), np.zeros(0, "S14")) == 0


def test_actual_certificate_to_smiles():
    data = np.array(
        [3, 6 + (16 << 8) + (3 << 13), 6 + (16 << 8) + (2 << 13), 8 + (16 << 8) + (1 << 13), 9, 41], np.int32
    )
    tape = dict(data=data, off=np.array([0, len(data)]))
    smiles = identity.spell(tape, 0)
    assert Chem.MolFromSmiles(smiles).GetNumAtoms() == 3
    assert chem.metric_key(smiles) == chem.metric_key("CCO")


def test_owner_match_fallback_for_unresolved_drawings():
    rows = fixture()
    rows.native[:] = 0
    ids, exact, _ = identity.groups(rows)
    assert len(np.unique(ids)) == ids.size and not len(exact)
