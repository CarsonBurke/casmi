from types import SimpleNamespace

import numpy as np

from casmi.core import chem
from casmi.models.inverse import universal_rank as u


def context():
    vocab = ("[M+H]+", "[2M+Na]+", "[M]-", "[M+3H]3+")
    masses = np.array([chem.parse_adduct(n).ion_mz(361.137) for n in vocab])
    values = np.zeros((4, 11))
    values[:, 0] = [1, 2, 3, 4]
    values[:, 1] = [3, 40, 8, 144]
    x = SimpleNamespace(counts=np.array([4]), adduct=np.arange(4), mz=masses, values=values)
    return x, vocab


def test_distant_approximation_with_signed_context_and_roundoff():
    x, vocab = context()
    v = np.zeros((128, 16), np.int32)
    v[:, 0] = np.arange(len(v)) % 32 + 1
    v[:, 1] = np.arange(len(v)) % 63 + 1
    v[:, 6:9] = (np.arange(len(v)) % 3)[:, None]
    v[:16, 0] = 22
    v[:16, 1] = 17
    v[:16, 6:9] = 0
    v[:16, 3] = 5
    weights = np.linspace(-2.0, 2.0, 22)
    _, off, p = u.lattice.branches(x.adduct, x.mz, vocab)
    c, band = u.envelope(x, off, p, weights)
    masses = v @ u.lattice.MASS
    est = u.estimate(v, masses, x.mz, off, p, c)
    ref = u.lattice.law.evidence(v, masses, x.mz, off, p)
    exact = u.exact(v, x, vocab, weights)
    assert np.array_equal(ref, est[:, 0])
    assert np.max(np.abs(est[:, 1] - exact)) <= band
    assert np.all(u.chemical(v, masses, u.parity(x.adduct, vocab)) < 0)


def test_screening_respects_all_winners_and_ties():
    scores = np.column_stack((np.arange(100) % 4, np.arange(100) % 7, np.arange(100) % 3)).astype(float)
    bound = 0.05
    v = np.zeros((len(scores), 16), np.int32)
    v[:, 0] = np.arange(1, len(scores) + 1)
    y = scores.copy()
    y[:, 1] += np.where(np.arange(len(y)) % 2 == 0, bound, -bound)
    idx = u.survivors(y, bound, 7)
    expected = np.stack([np.lexsort((u.isomers.formula_keys(v), -s))[:7] for s in u.logits(scores).T])
    assert np.array_equal(expected, idx[u.first(v[idx], scores[idx], 7)])
