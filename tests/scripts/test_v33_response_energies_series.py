import numpy as np
import polars as pl

from scripts.v33 import response_energies_fit as fit
from scripts.v33 import response_energies_inputs as data
from scripts.v33 import response_energies_series as pack


def test_channel_order_and_separate_sides():
    channels = {k: [1] * 5 for k in data.CHANNEL}
    channels["lib"] = ["a", "a", "b", "a", "a"]
    t = pl.DataFrame(
        dict(
            pair=[0, 0, 0, 1, 1],
            selected=[True, False, False, False, True],
            same_channel=[True, True, False, True, True],
            fold=[1, 1, 1, 4, 4],
            component=[0, 0, 0, 1, 1],
            similarity=[0.7] * 5,
            energy=[25, 20, 40, 30, 40],
            ce=[[v, 0, 0, 0, 0, 0] for v in [25, 20, 40, 30, 40]],
            stepped=[False] * 5,
            distinct_mean=[False, True, True, True, False],
            guard_target=[False] * 5,
            **channels,
        )
    )
    series = pack.arrange(t)
    np.testing.assert_array_equal(series.off, [0, 2, 4, 5, 6, 8, 10])
    np.testing.assert_array_equal(series.index, [4, 0, 5, 1, 6, 7, 8, 2, 9, 3])
    np.testing.assert_array_equal(series.ce[:, 0], [20, 25, 20, 25, 40, 40, 30, 40, 30, 40])
    assert series.groups["selected"].to_list() == [True, False, True]
    z = pack.model.Evidence(("raw", "dose", "link"), series.index[:, None].astype(float), np.zeros((6, 3)), 2)
    models = fit.fit(series, z, [1, 2, 3])
    # An adversarial held replacement must not affect any learned weight.
    z.scans[6:] *= -100
    z.grouped[4:] += 100
    assert models == fit.fit(series, z, [1, 2, 3])
    groups, scores = fit.issue(series, z, models, 4)
    assert groups["pair"].to_list() == [1]
    np.testing.assert_array_equal(scores["raw"], [[-200, -300]])
    np.testing.assert_array_equal(scores["raw_mean"], [[-500, -600]])


def test_interleaving_preserves_slots_and_empty_queries():
    def tape(values, off):
        a = np.array(values)
        return pack.Tape(
            np.broadcast_to(a[:, None, None], (len(a), 2, 16)),
            np.zeros((len(off) - 1, 2, 4)),
            np.array(off),
            a,
        )

    a = tape([10, 11, 12], [0, 2, 2, 3])
    b = tape([20, 21, 22, 23], [0, 1, 4])
    obs, _, off, mz = pack.take(a, b, np.array([3, 1, 0, 4, 2]))
    np.testing.assert_array_equal(mz, [20, 10, 11, 21, 22, 23, 12])
    np.testing.assert_array_equal(off, [0, 1, 1, 3, 6, 7])
    np.testing.assert_array_equal(obs[:, 0, 0], mz)
