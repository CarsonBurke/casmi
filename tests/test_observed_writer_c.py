"""Production completion keeps acquisition, source probability and drawing prices separate."""

from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp

from casmi.inverse import completion_calibration as calibration
from casmi.inverse import completion_raw_rank as old
from scripts.discovery import observed_writer_c as c


def test_seed_order():
    sid = np.array([11, 12, 13, 14, -1])
    groups = np.array([0, 1, 1, 3, -1])
    scores = np.array([9.0, 1.0, 2.0, 0.0, 0.0])
    assert c.seeds(sid, groups, scores, np.array([3, 1])).tolist() == [[-1, -1], [13, 12]]
    assert c.seeds(sid, groups, scores, np.array([5])).tolist() == [[-1, -1]]


def test_measured_catalogue_summary():
    index = [np.array([0.5, 1.0, 2.0]), np.array([1.0]), np.array([1.0, 0.0])]
    prior = np.array([0.8, 0.15, 0.01])
    db = np.array([[p, len(x), *calibration.describe(x)[1:]] for p, x in zip(prior, index, strict=True)])
    raw = np.array([1.0, 2.0, 0.5, 0.6], np.float32)
    splice = np.array([0.3, 0.2, -0.2, 0.8], np.float32)
    duplicate = np.array([False, True, False, True])
    mass = np.array(
        [
            [0.1, 0.2, 2, 0.0, 0.0, 0],
            [0.1, 0.12, 2, 0.5, 0.5, 1],
            [0.0, 0.0, 0, 0.5, 0.5, 1],
            [0.5, 0.5, 1, 0.0, 0.0, 0],
        ]
    )
    cut = np.array([0, 3, 3, 4])
    models = [
        calibration.Likelihood(
            np.full(13, -10.0), np.full(13, 10.0), np.zeros(13), np.ones(13), np.arange(14) * v
        )
        for v in (0.03, -0.013)
    ]
    catalogue = np.array([1.0, 2.0, 1.5])
    ref, _ = old.compete(catalogue, prior, index, raw, splice, mass, duplicate, cut, *models)
    actual = c.price(db, raw, splice, mass, duplicate, cut, models)
    np.testing.assert_allclose(actual, ref[6:] - logsumexp(catalogue), rtol=0, atol=1e-13)
    assert np.isneginf(actual[:, duplicate]).all()


def test_streamed_oversized_group_multiple_private_owners():
    req = SimpleNamespace(owner=np.array([0, 1, 1, 3, 4]))
    calls = []

    def score(bits, owner, index):
        calls.append(len(bits))
        return bits[index, 0] + owner * 100

    stream = c.Projection(req, score, tile=4)
    rows = np.zeros((11, 1152), np.uint8)
    rows[:, 0] = np.arange(11)
    stream(rows[:2], {1: (np.array([0, 1]), None)})
    stream(
        rows[2:],
        {
            2: (np.array([0, 1, 2, 7, 8]), None),
            0: (np.array([1, 2, 3, 4, 5, 6]), None),
            3: (np.array([1]), None),
        },
    )
    assert stream.finish().tolist() == [3, 4, 5, 6, 7, 8, 100, 101, 102, 103, 104, 109, 110, 303]
    assert calls == [4, 4, 3]


def test_no_attempts():
    stream = c.Projection(SimpleNamespace(owner=np.empty(0, np.int32)), None, tile=2)
    values = stream.finish()
    assert values.dtype == np.float32 and not len(values)
