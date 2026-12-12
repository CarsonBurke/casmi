"""The first slot can be a positive even if the final owner has no supported answer."""

import numpy as np

from scripts.discovery import inverse_live_crossings as crossings


def test_absent_owner_has_zero_credit_and_no_crossing_moves():
    owner = np.repeat(np.arange(793), 2)
    keys = np.tile(["truth", "other"], 793)
    keys[-2] = "wrong"
    labels = np.repeat("truth", 793)
    generated = np.tile([False, True, True, False], 397)[: len(keys)]
    score = np.zeros((len(keys), 3))
    score[::2, 0] = 1
    score[1::2, 2] = 1
    parts, rr, seen, _ = crossings.bookkeeping(owner, keys, labels, generated, score)
    np.testing.assert_array_equal(seen, np.arange(793) < 792)
    np.testing.assert_array_equal(rr["spec2fp"], seen.astype(float))
    np.testing.assert_array_equal(rr["bits"], seen * 0.5)
    np.testing.assert_array_equal(parts["db_answer_vs_generated"][0::2], -seen[0::2].astype(float) * 0.5)
    np.testing.assert_array_equal(parts["generated_answer_vs_db"][1::2], -seen[1::2].astype(float) * 0.5)
    assert all(v[-1] == 0 for v in parts.values())
