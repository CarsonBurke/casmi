import numpy as np
import pytest

from casmi.chem import ELEMENTS
from casmi.forward.rag import RagSettings, ReferenceContext
from casmi.forward.rag_relations import local_shift_keys, sites
from casmi.forward.reference import Neighbours, formula_keys
from casmi.molstore import MolStore, build_store

SMILES = [
    "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",  # kaempferol
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)ccc12",  # fisetin: kaempferol's 5-OH moved to 3' (same formula)
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",  # quercetin: kaempferol plus a 3'-OH
]
KAEMPFEROL, FISETIN, QUERCETIN = range(3)


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    out = tmp_path_factory.mktemp("relstore")
    build_store(SMILES, out, workers=1)
    store = MolStore(out)
    neighbours = Neighbours(np.full((len(SMILES), 1), -1, np.int32), np.zeros((len(SMILES), 1), np.float32))
    return store, ReferenceContext(RagSettings(), neighbours, ref_store=store, pool=object())


def formula(**counts) -> np.ndarray:
    v = np.zeros(len(ELEMENTS), np.int64)
    for e, n in counts.items():
        v[ELEMENTS.index(e)] = n
    return v


def test_relations(ctx):
    store, c = ctx
    assert sites(store, QUERCETIN, c, KAEMPFEROL).relation == "one-site delta"
    s = sites(store, FISETIN, c, KAEMPFEROL)
    assert s.relation == "same formula"
    assert len(s.target_sites) == 2 and len(s.reference_sites) == 2  # the moved hydroxyl's old and new sites
    assert sites(store, KAEMPFEROL, c, KAEMPFEROL).relation == "same formula, fully mapped"


def test_local_shift_reaches_a_moved_site_counterpart(ctx):
    """Fisetin referencing kaempferol (delta = 0): fisetin's catechol B-ring fragment (C6H5O2) has its
    counterpart in kaempferol's phenol B ring (C6H5O). Neither whole-molecule channel reaches it (same: a
    different formula; shifted: empty); a local shift does."""
    store, c = ctx
    s = sites(store, FISETIN, c, KAEMPFEROL)
    rows, keys = local_shift_keys(store, FISETIN, c, KAEMPFEROL, s)
    fv = np.asarray(store.formula_table(FISETIN)[0])
    catechol = formula_keys(formula(C=6, H=5, O=2)[None])[0]
    phenol = formula_keys(formula(C=6, H=5, O=1)[None])[0]
    ref_keys = set(formula_keys(np.asarray(store.formula_table(KAEMPFEROL)[0])).tolist())
    assert phenol in ref_keys and catechol not in ref_keys
    b_ring = formula_keys(fv)[rows] == catechol
    assert b_ring.any() and not s.delta.any()
    assert (keys[b_ring] == phenol).any()
    # Every fragment keeps its own formula among its candidate keys (fragments without unmapped atoms).
    clean = (keys == formula_keys(fv)[rows][:, None]).any(1)
    assert clean.mean() > 0.2
