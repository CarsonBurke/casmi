import numpy as np
from rdkit import Chem

from casmi.inverse import local_contacts
from casmi.structure.graph import drawn_graph
from scripts.discovery import valence_exchange as exchange


def columns(texts):
    graphs = [drawn_graph(Chem.MolFromSmiles(t)) for t in texts]
    atom, bond, feat = zip(*graphs, strict=True)
    return (
        np.r_[0, np.cumsum(list(map(len, atom)))],
        np.concatenate(atom),
        np.r_[0, np.cumsum(list(map(len, bond)))],
        np.concatenate(bond),
        np.concatenate(feat),
    )


def test_pool_transfer_and_original_exclusion():
    texts = ["CCCCCCCC", "CC(C)CCCCC", "CC(C)CCC(C)C"]
    c = columns(texts[:2])
    empty = np.empty(0, np.int32)
    directory = (empty, np.array([0]), np.empty(0, np.uint64), empty, empty, empty)
    target = np.array([8, 18] + [0] * 14, np.int32)
    core = (empty, np.array([0]), np.empty(0, np.int64), np.empty(0, np.int16), np.empty(0))
    score = np.full(384, -np.inf)
    score[:2] = [3, 1]
    result, count = exchange.propose(
        c,
        np.r_[0, 1, np.full(382, -1)],
        np.tile(target, (384, 1)),
        np.zeros((96, 16), np.float32),
        score,
        (directory, core),
        budget=64,
    )
    assert count > 4
    raw, lengths, sk, mode, bits = result
    keys = [
        local_contacts.graph_code(*drawn_graph(Chem.MolFromSmiles(t))).astype(np.int32).tobytes()
        for t in texts
    ]
    actual = [x.tobytes() for x in np.split(raw, lengths.cumsum()[:-1])]
    assert not set(keys[:2]) & set(actual)
    assert keys[2] in actual
    assert len(actual) == len(set(actual)) == len(bits) == len(sk)
    assert sk.all() and bits.any() and not mode.any()


def test_rank_votes_are_separate_and_unavailable_positions_cannot_contribute():
    z = np.full(384, -np.inf)
    z[[4, 5, 132]] = [50, 70, -3]
    v = exchange.votes(z)
    assert np.count_nonzero(v) == 3
    assert v[4] < v[5] == v[132] == 1
