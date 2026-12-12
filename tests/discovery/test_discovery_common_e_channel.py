import numpy as np
import pytest
import test_discovery_common_e as fixtures

from scripts.discovery import common_e as e
from scripts.discovery import common_e_channel as c

scorer = fixtures.scorer


def test_shared_head_matches_neutral_native_call(scorer):
    b = e.pack(**fixtures.fixture())
    x = dict(b, formula_id=np.array([1, 2]))
    assert c.verify_neutral(scorer, [x, b]) < 2e-6
    original, delta = c.projected(scorer, [b, x])
    np.testing.assert_allclose(delta[-1], original["delta_ll_E"], atol=2e-6)
    # The different-formula bag has no within-formula rival to remove.
    np.testing.assert_array_equal(delta[0, 2:], delta[4, 2:])
    neutral = c.intervention(original, delta[0])
    np.testing.assert_array_equal(neutral["ll_fwd"], original["ll_fwd"])


def test_nonlinear_interaction_is_split_equally_and_completely():
    a = np.arange(8)[:, None]
    z = (a & 1) + 3 * ((a & 2) > 0) + 6 * (a == 7)
    np.testing.assert_array_equal(c.contributions(z)[:, 0], [3, 5, 2])
    with pytest.raises(ValueError, match="eight"):
        c.contributions(z[:7])


def test_native_neutral_changes_only_retrieval(scorer):
    from scripts.discovery.common_e_neutral import neutralize

    b = e.pack(**fixtures.fixture())
    expected = {k: v.copy() for k, v in b.items()}
    _, delta = c.projected(scorer, [b])
    neutralize([b])
    expected["cand_phys_feat"][:, 8] = 0
    for key in expected:
        np.testing.assert_array_equal(expected[key], b[key])
    np.testing.assert_allclose(delta[0], scorer.score([b])["delta_ll_E"], atol=2e-6)
