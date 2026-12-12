import numpy as np
import pytest

from scripts.discovery import raw_gate as gate


def grid():
    return gate.Grid(
        np.array([100.0, 100.002, 100.006]),
        np.array([1, 200, 8000]),
        np.array([[0] * 16, [12] + [0] * 15, [24] + [0] * 15]),
    )


def test_overlap_and_distinct_owner():
    codes, d = gate.windows(grid(), [(0, 100.0, None), (0, 100.003, None), (1, 100.0, None)])
    assert codes.tolist() == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(d, [0, 1, 3, 0, 2], atol=1e-7)
    assert gate.heads(codes, d, 3).tolist() == [1, 2, 3, 1, 2]


def test_element_constraints_and_absent_groups():
    codes, _ = gate.windows(
        grid(), [(0, 100.0, "c10"), (1, 100.0, "c20"), (2, 100.005, "c20"), (3, 100.0, "hal")]
    )
    assert codes.tolist() == [1, 8]
    with pytest.raises(ValueError):
        gate.windows(grid(), [(0, 100.0, "unknown")])


def test_mass_priority_and_size_are_different():
    output = gate.issue(grid(), [(1, 101.00728, "[M+H]+", (100.0,), (100.0,), 1, True)])
    assert output["near1"].tolist() == [0]
    assert output["size1"].tolist() == [1]
    assert output["narrow"].tolist() == [0]
    assert output["clusters"].tolist() == [0, 1]
    assert set(output["policy"]) >= {0, 1}


def test_cluster_chain_can_miss_extreme_scan():
    clusters = gate._cluster_neutral_masses([100.0, 100.003, 100.006, 100.009, 100.012])
    assert len(clusters) == 1
    single = gate.windows(grid(), [(0, clusters[0], None)])[0]
    assert 0 not in single
    assert 0 in gate.windows(grid(), [(0, 100.0, None)])[0]


def test_neutral_mass_token_boundaries():
    from scripts.discovery.raw_gate_center import quantize

    for mass in (699.951, 700.0, 700.2499):
        assert quantize(mass) == pytest.approx((700.0, 699.95, 700.25))
    assert quantize(700.25) == pytest.approx((700.5, 700.25, 700.75))
    assert quantize(1400.0) == pytest.approx((1295.5, 1295.25, np.inf))


def test_cover_all_possible_centers_after_rounding():
    from types import SimpleNamespace

    from casmi import chem
    from scripts.discovery.raw_gate_center import routes

    ion = "[M+H]+"
    neutral = 100.006
    scan = SimpleNamespace(adduct=ion, precursor_mz=neutral - chem.parse_adduct(ion).neutral_mass(0.0))
    result = routes(grid(), [SimpleNamespace(scans=[scan, scan])])
    assert result["decoded"].tolist() == [0, 1]
    assert 2 in result["raw"]
    assert result["preimage"].tolist() == [0, 1, 2]
