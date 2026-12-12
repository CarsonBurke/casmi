from dataclasses import dataclass

import numpy as np
import polars as pl
import pytest

from scripts.v33 import response_energies_domain_transfer as transfer
from scripts.v33 import response_energies_domains as domain


@dataclass
class FakeSpectra:
    precursor_mz: np.ndarray
    ce: np.ndarray
    domain_id: np.ndarray
    lib_id: np.ndarray


def test_domain_map_changes_only_domain_and_checks_order():
    zero = np.zeros(3, dtype=np.int64)
    sp = FakeSpectra(np.arange(3), np.array([[5, np.nan], [3, 7], [np.nan, np.nan]]), zero, zero)
    raw = pl.DataFrame(
        dict(
            instrument_type=["timstof", "orbitrap", "qtof"],
            precursor_mz=[0, 1, 2],
            collision_energy_ev=[[5], [3, 7], None],
        )
    )
    adapted, changed = domain.restore(sp, raw)
    assert adapted.domain_id.tolist() == [0, 2, 1] and changed.tolist() == [False, True, True]
    assert adapted.lib_id is zero and sp.domain_id is zero and not zero.any() and adapted.ce is sp.ce
    with pytest.raises(ValueError, match="axis"):
        domain.restore(sp, raw.reverse())
    with pytest.raises(ValueError, match="energy"):
        domain.restore(sp, raw.with_columns(pl.col("collision_energy_ev").reverse()))


def test_reconstructed_votes_keep_candidate_axes_and_old_bits():
    slots = np.array([[1, 0], [0, 1], [3, 2]])
    d = dict(rows=np.array([8, 9, 12, 14]), scan_ids=np.array([2, 2, 3, 3]), off=np.array([0, 2, 4, 4, 4]))
    old = dict(rows=d["rows"][slots], scan_ids=np.array([2, 2, 3]), off=np.array([0, 2, 4, 4]))
    source = dict(
        obs=np.zeros((4, 16), np.float32), **{"global": np.arange(16, dtype=np.float32).reshape(4, 4)}
    )
    source["obs"][:, -2:] = source["global"][[0, 0, 1, 1], 1::-1]
    result = transfer.remap(d, old, slots, source)
    np.testing.assert_array_equal(result["global"][:, :, 0], [[4, 0], [0, 4], [12, 8]])
    np.testing.assert_array_equal(result["obs"][:, :, -1], [[4, 0], [4, 0], [0, 4], [0, 4]])
    correct = {**old, **result}
    result = {k: v.copy() for k, v in result.items()}
    result["obs"][0, 0, 1] = -0.0
    with pytest.raises(ValueError, match="unexpected obs"):
        transfer.compare(correct, result, np.array([False, False, True]))
    with pytest.raises(ValueError, match="axis"):
        transfer.remap(d, old, slots[:, ::-1], source)


def test_deploy_schedule_separates_sources_missing_energy_repeats_and_duels():
    from scripts.v33.response_energies_deploy import schedule

    ids = np.arange(8)
    c = np.zeros((len(ids), 6))
    c[:, 0] = [40, 20, 20, 10, 30, np.nan, 30, 50]
    order, ce, bounds, report = schedule(
        np.array([0, 6, 8]),
        ids,
        np.array([0, 0, 0, 1, 0, 0, 0, 0]),
        np.ones(8),
        np.array([0, 0, 0, 0, 1, 0, 0, 0]),
        c,
    )
    assert report["multi_groups"] == 2 and report["multi_votes"] == 4
    assert report["unknown_energy"] == 1 and report["repeats"] == 1
    multi = [order[a:b].tolist() for a, b in zip(bounds[:-1], bounds[1:], strict=True) if b - a > 1]
    assert multi == [[1, 0], [6, 7]]
    assert sorted(order.tolist()) == ids.tolist() and np.isfinite(ce).all()
