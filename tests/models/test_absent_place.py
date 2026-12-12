import numpy as np
import polars as pl

from casmi.absent.place import slot_fill


def test_slot_fill_keeps_member_slots_and_reorders_hypotheses():
    release = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 2.0, 1.0, np.nan])
    hyp = pl.DataFrame({"bench_row": [1, 3, 4, 5, 6], "qid": [0, 0, 0, 1, 1]})
    scores = np.array([0.0, -3.0, 0.0, -1.0, -2.0, -5.0, -4.0, 0.0])
    out = slot_fill(release, hyp, scores)
    assert out[0] == 5.0 and out[2] == 3.0
    assert (out[3], out[4], out[1]) == (4.0, 2.0, 1.0)
    assert (out[6], out[5]) == (2.0, 1.0)
    assert np.isnan(out[7])
