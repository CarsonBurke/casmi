"""The portable parent filter preserves exact edits, source rights and acquisition mass."""

from types import SimpleNamespace

import numpy as np
from rdkit import Chem

from casmi.inverse import analog_parent as law
from casmi.inverse import analog_parent_graphs as graphs
from casmi.inverse import local_parent, local_transduction
from casmi.structure.graph import drawn_graph
from casmi.structure.pickled import ELEMENT_OF
from scripts.discovery import analog_parent as service
from scripts.discovery.rel_completion_raw_edits import inputs


def _graph(smiles):
    return drawn_graph(Chem.MolFromSmiles(smiles))


def _counts(labels):
    counts = np.bincount(ELEMENT_OF[labels & 255], minlength=16)
    counts[1] += ((labels >> 13) & 31).sum()
    return counts


def _example():
    tables = [_graph(s) for s in ("CC", "CC=O", "CC(O)O", "CCCl")]
    target = _counts(inputs(_graph("CCO"))[0])
    vectors = np.array([_counts(inputs(g)[0]) for g in tables])
    delta = target - vectors
    shifts = np.array([np.flatnonzero((d == local_parent.DELTA).all(1))[0] for d in delta], np.int16)
    ix = np.arange(len(tables), dtype=np.int32)
    atoms, bonds, state = (np.concatenate(group) for group in zip(*tables, strict=True))
    compact = graphs.compact(
        np.r_[0, np.cumsum([len(t[0]) for t in tables])], atoms,
        np.r_[0, np.cumsum([len(t[1]) for t in tables])], bonds, state,
    )
    rows = dict(
        ptr=np.array([0, 4, 5, 5]), eq=np.r_[ix, np.int32(0)], score=np.arange(5, dtype=np.float32),
        evidence=np.ones(5), sid=ix, skeleton=ix + 1, shift=shifts,
        narrow_ptr=np.array([0, 0, 1, 1]), narrow_eq=ix[:1], narrow_evidence=np.ones(1),
    )
    return rows, SimpleNamespace(formula=vectors, off=np.arange(len(tables) + 1)), compact


def test_proxy_preserves_every_legal_symmetry_and_site_order():
    for smile in ("CC1CC1CC", "CC(=O)CO", "c1ccncc1", "CCCC"):
        mol = Chem.MolFromSmiles(smile)
        n = mol.GetNumAtoms()
        seen = {}
        for item in (mol, Chem.RenumberAtoms(mol, list(range(n - 1, -1, -1)))):
            atom, bond, feat = drawn_graph(item)
            compact = graphs.compact(np.array([0, n]), atom, np.array([0, len(bond)]), bond, feat)
            shift = np.arange(len(local_parent.SHIFT), dtype=np.int16)
            idx = np.zeros(len(shift), np.int32)
            width, keys = graphs.screen(idx, shift, compact)
            ptr = np.r_[0, width.cumsum()]
            original = inputs((atom, bond, feat))
            for k, rules in enumerate(local_parent.RULES):
                exact = local_transduction.products(*original, rules)[1]
                for code, key in zip(exact, keys[ptr[k]:ptr[k + 1]], strict=True):
                    assert seen.setdefault(code, key) == key


def test_chemical_closure_and_masked_inventory():
    rows, grid, compact = _example()
    block = [(0, rows["sid"], rows["shift"], compact)]
    products, report = service.expand(rows, grid, block, workers=1)
    assert report["refused"] == 0 and len(products["digest"])
    expected = local_transduction.digest(local_transduction.code(*inputs(_graph("CCO"))))

    class Inventory:
        def __init__(self, block):
            self.block = block

        def listed(self, digest, raw, ptr):
            return (digest == expected) & self.block

    x, receipt = service.private(rows, products, [Inventory(False), Inventory(True)], [1, 2])
    assert receipt["pairs"] >= 6
    target = np.flatnonzero(x["digest"][x["slots"]] == expected)
    assert target.shape == (1,) and target[0] < x["ptr"][1] and x["gain"][target[0]] > 0
    # The second query can still write dimethyl ether via insertion on the same shift.
    assert np.array_equal(x["ptr"], [0, 1, 2, 2])
    other = local_transduction.digest(local_transduction.code(*inputs(_graph("COC"))))
    assert x["digest"][x["slots"][1]] == other
    bits = np.concatenate(list(service.features(x, 1)))
    assert bits.shape == (len(x["digest"]), 1152) and bits.any()
    out = service.acquire(x, np.zeros(len(x["slots"]), np.float32))
    assert out["index"].shape == (3, 128)
    assert not out["valid"][2].any()
    assert np.isneginf(out["before"][2]).all()
    assert np.array_equal(out["valid"], out["index"] > 0)


def test_only_another_equation_can_act_as_a_witness():
    ptr = np.array([0, 2, 3])
    owner = np.array([0, 1, 2], np.int32)
    sig = np.array([7, 7, 2, 2, 3, 7], np.uint64)
    mask = graphs.common(ptr, owner, np.array([0, 0, 0]), owner[:0], np.array([0, 3, 5, 6]), sig)
    assert np.array_equal(mask, [False, False, True, True, False, False])


def test_unacquired_and_failed_positions_consume_prior_mass():
    data = dict(
        ptr=np.array([0, 3, 3]), slots=np.arange(3), raw=np.array([129, 3, 2], np.int32),
        off=np.arange(4), formula=np.zeros((3, 16), np.int16), digest=np.arange(1, 4, dtype=np.uint64),
        precursor=np.zeros(3), log_mass=np.zeros(3), gain=np.arange(3, dtype=float),
    )
    result = service.acquire(data, np.zeros(3, np.float32), width=2)
    assert np.array_equal(result["index"], [[0, 1], [0, 0]])
    assert np.isclose(result["before"][0, 1], law.LOG_ODDS - np.log(3))
    assert result["gain"][0, 1] == 1
    assert np.array_equal(result["raw"], [3])


def test_no_compatible_parents_skip_all_scoring():
    p = law.Routes(np.empty(0, np.int32), *(np.empty(0, d) for d in (np.int32, np.int32, np.int16, np.float32)),
                   np.zeros(4, np.int64))
    asset = SimpleNamespace(sid=p.sid, skeleton=p.sid, natural=np.empty(0, bool), rows=lambda x: x)
    values, _ = service.parent_values(asset, [p], None, 1)
    rows = service.select([p], asset, values)
    products, _ = service.expand(rows, None, (), 1)
    data, report = service.private(rows, products, [None], [3])
    assert report["proposed"] == 0
    out = service.acquire(data, values)
    assert out["index"].shape == (3, 128) and not out["valid"].any()
