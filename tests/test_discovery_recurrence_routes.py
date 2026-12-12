import numpy as np
import pytest

from scripts.discovery import recurrence_routes as r
from scripts.discovery import recurrence_routes_match as match


def measured(group=(0, 0), delta=0.0):
    m = match.one.MASSES[0] + 4 * match.one.H - match.one.ELECTRON + delta
    pmz = 2 * match.one.MASSES[0] + 7 * match.one.H - match.one.ELECTRON
    obs = np.array([[m, pmz, 0.1 + i, 5e-6 * m, 5e-6 * np.hypot(m, pmz)] for i in range(len(group))])
    row = r.Measured(
        np.asarray(group, np.int32),
        np.arange(len(group), dtype=np.int16),
        np.array([0, 1, 2], np.int32),
        np.array([1, 0], np.int32),
        obs,
    )
    return r.Components(
        np.array([0, 1], np.int32),
        np.array([0, 2], np.int32),
        np.array([0, 1], np.int32),
        row,
        1,
        0,
    )


def setup(delta=0.0):
    whole = np.zeros((2, 24), np.uint8)
    whole[1, 8:10] = [2, 6]
    cut = np.zeros((1, 24), np.uint8)
    cut[0, 8:10] = [1, 3]
    cut[0, 4] = 1
    ring = np.concatenate([cut, cut])
    ring[0, 8:10] = 0
    draw = match.Geometry(
        whole,
        np.array([0, 0, 1], np.int32),
        cut,
        np.array([[2, 0]], np.uint64),
        np.array([0, 0, 2], np.int32),
        ring,
        np.zeros(2, np.uint8),
    )
    carrier = np.zeros((1, 17), np.int16)
    carrier[0, 1] = carrier[0, 16] = 1
    table = match.Chemistry(np.array([0, 1], np.int32), np.zeros((1, 23)), np.zeros(1, np.int16), carrier)
    profile = match.Profile(
        np.array([0], np.int32),
        np.array([0, 1], np.int32),
        np.array([[0, -1]], np.int32),
        np.array([0, 2], np.int32),
        np.ones(2, np.uint8),
        np.array([0, 2], np.int32),
        np.array([0, 1], np.int32),
        np.zeros(2, np.int32),
    )
    return measured(delta=delta), draw, table, profile


@pytest.mark.slow(reason="Compile fused chemistry, linked acquisition support and both control windows")
def test_direct_projection_conserves_the_parent_and_all_directed_routes():
    for delta, phase in [(0.0, 0), (-r.windows.SHIFT, 1), (r.windows.SHIFT, 2)]:
        data, draw, table, profile = setup(delta)
        off, event = match.project(
            np.array([0], np.int32), np.array([[1, 0]], np.int32), profile, data, draw, table
        )
        np.testing.assert_array_equal(off, [0, 4, 4])
        np.testing.assert_array_equal(
            event[:, 2:5],
            [[0, 0, 4], [0, 1, 4], [128 + 6 + 64, 1, 0], [128 + 6 + 96, 1, 0]],
        )
        np.testing.assert_array_equal(event[:, 5:8], [[phase, 1, 2]] * 4)
        assert np.abs(event[:, 8:].astype(int) - 128).max() <= 10


@pytest.mark.slow(reason="Compile reference sparse recurrence and projected membership aggregation")
def test_frozen_event_reduction_excludes_unpaired_routes():
    data = measured()
    reps = np.zeros((3, 8), np.uint8)
    reps[0, :4] = [0, 0, 0, 4]
    reps[1, :4] = [1, 0, 0, 4]
    reps[2, :4] = [0, 0, 1, 4]
    k1 = np.array([0, 3], np.int32), reps, np.zeros(3, np.uint8)
    k2 = np.zeros(2, np.int32), reps[:0], k1[2][:0]
    labels = np.zeros((1, 2), np.int32)
    inc = k1, k2, np.array([[0, 1]], np.int32), labels, np.ones_like(labels), labels
    off, hits = r.reference(np.array([0]), np.array([0, 1]), 1, data.row, inc)
    np.testing.assert_array_equal(off, [0, 1])
    np.testing.assert_array_equal(hits[0], [0, 0, 0, 0, 4, 0, 1, 2, 128, 128])
    k1[2][1] = 1
    _, hits = r.reference(np.array([0]), np.array([0, 1]), 1, data.row, inc)
    assert len(hits) == 0


def test_displacement_bits_agree_with_published_incidence():
    row = measured().row.observed[0]
    for d in (-32768, -1123, -3, 0, 5, 1121, 32767):
        c = max(-32768, min(32767, -d))
        h = np.zeros(8, np.uint8)
        h[4:] = np.array([d, c], "<i2").view(np.uint8)
        assert r._phase(d * 1e-5, c * 1e-5, row) == (r.windows.passband(h, *row[:2]) >> 2) & 7


@pytest.mark.slow(reason="Compile trajectory and sibling support kernels")
def test_context_preserves_orientation_and_counts_each_candidate_once_per_window():
    from scripts.discovery import recurrence_routes_context as context

    data, _, _, source = setup()
    source = source._replace(index=np.array([[0, 0, 0]], np.int32))
    scan = np.zeros((2, 16), np.float32)
    scan[:, 1] = 1
    scan[:, 11] = 0.0005
    pmz = data.row.observed[:, 1]
    curves = context._curves(data, source, scan, pmz, np.array([10.0, 30.0]))
    assert curves.shape == (1, 16)
    np.testing.assert_allclose(curves[0, [3, 5, 11, 12, 13, 14]], [1, 1, 1, 0.4, 0.4, 1], atol=1e-6)
    records = np.zeros((6, 10), np.uint8)
    records[:, 5] = [0, 0, 1, 0, 1, 2]
    records[:, 7] = 2
    cells, support = context.annotate(
        source,
        data,
        np.array([[4, 4, 8]], np.int32),
        np.array([[1, 0, 2]], np.int32),
        np.array([0, 3, 4, 6], np.int32),
        records,
    )
    np.testing.assert_array_equal(cells[:, 10], [2, 2, 1, 2, 1, 1])
    np.testing.assert_array_equal(cells[:, 11], np.ones(6))
    np.testing.assert_array_equal(support[0], [2, 2, 1])


def test_writer_rebases_without_touching_virtual_order(tmp_path):
    from scripts.discovery import recurrence_routes_issue as issue

    writer = issue.Writer(tmp_path)
    for _ in range(2):
        cols = {
            name: np.zeros(shape, dtype) for name, (dtype, shape) in issue.layout(1, 1, 1, 2, 2, 1).items()
        }
        cols["off"][1:] = 1
        cols["axis"][1] = 1
        cols["starts"][1] = cols["scans"][1] = 2
        cols["member_scan"][1] = 1
        cols["occurrence"][:] = [0, 3]
        writer.append(cols, 4, 0)
    owner = issue.metadata.sha(np.arange(2, dtype=np.int32))
    result = writer.finish({"virtual": owner})
    assert result["files"]["owner"] == owner
    np.testing.assert_array_equal(np.fromfile(tmp_path / "occurrence", np.int32), [0, 3, 4, 7])
    np.testing.assert_array_equal(np.fromfile(tmp_path / "starts", np.int32), [0, 2, 4])
    np.testing.assert_array_equal(np.fromfile(tmp_path / "member_scan", np.int32), [0, 1, 2, 3])
    np.testing.assert_array_equal(np.fromfile(tmp_path / "off", np.int32)[::128], [0, 1, 2])
