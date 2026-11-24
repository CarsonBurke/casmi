import json

import numpy as np
import pytest
from rdkit import Chem
from structure_cases import drawn_chunk
from test_e2s_isomers import built  # noqa: F401  (the isomer store fixture)

from casmi.e2s import isomers
from casmi.e2s.isomers import IsomerStore
from casmi.e2s.pack import Pack, assemble, build_graphs
from casmi.generate.products import digests
from casmi.structure import digests as structure_digests
from casmi.structure.graph import graph_cache


@pytest.fixture
def pack(built, tmp_path, monkeypatch):  # noqa: F811
    store_path = built[0] / "store"
    store = IsomerStore.open(store_path, unmasked=True)
    # The drawn-graph store's database rows (the store's, in its order) and their digests (`structure.digests.build`).
    smiles = store.smiles(np.arange(len(store)))
    graphs = graph_cache()
    graphs.extend(smiles, drawn_chunk, [smiles], len(smiles), workers=1)
    (graphs.root / "database.json").write_text(json.dumps({"store_build": store.meta["build"], "rows": len(store)}))
    monkeypatch.setattr(isomers, "STORE", store_path)
    structure_digests.build()
    out = tmp_path / "pack"
    build_graphs(store_path, out, np.arange(1), workers=1)
    assemble(store_path, out, copy=False)
    return store, out


def test_pack_rows_carry_skeleton_and_identity(pack):
    store, out = pack
    p = Pack(out)
    assert p.meta["skeleton"] == store.skeleton_definition
    # Per row its skeleton and its identity's representative row, tautomeric duplicates included: serving maps
    # a product matched to a duplicate's drawing to its identity.
    assert np.array_equal(p.skel, store.skel) and np.array_equal(p.ident, store.ident)
    assert (p.ident != np.arange(len(p))).any()
    # Its identity digest as drawn, as a product carries it: a duplicate's is its own drawing's.
    assert p.identity.tolist() == [digests(Chem.MolFromSmiles(s))[0] for s in store.smiles(np.arange(len(p)))]
    duplicate = np.flatnonzero(p.ident != np.arange(len(p)))
    assert (p.identity[duplicate] != p.identity[p.ident[duplicate]]).all()


def test_pack_refuses_another_skeleton_definition_or_identity_code(pack):
    _, out = pack
    text = (out / "meta.json").read_text()
    (out / "meta.json").write_text(json.dumps(json.loads(text) | {"skeleton": "elementgraph"}))
    with pytest.raises(ValueError, match="rebuild it"):
        Pack(out)
    (out / "meta.json").write_text(json.dumps({k: v for k, v in json.loads(text).items() if k != "skeleton"}))
    with pytest.raises(ValueError, match="rebuild it"):
        Pack(out)
    (out / "meta.json").write_text(json.dumps(json.loads(text) | {"identity": {"code": "0" * 12}}))
    with pytest.raises(ValueError, match="place_identity"):
        Pack(out)
    (out / "meta.json").write_text(text)
