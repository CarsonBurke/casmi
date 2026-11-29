import numpy as np
import polars as pl
import pytest
import torch

from casmi.specworld.analog_delta import (
    AnalogDeltaReader,
    AnalogGeometry,
    PeakView,
    calibrated_confidence,
    exact_key_loss,
    peak_response,
)
from casmi.specworld.analog_delta_training import (
    LANE_FIELDS,
    AnalogBatch,
    CompactAnalogBatch,
    score_compact_slate,
    score_slate,
)
from casmi.specworld.analog_neighbors import NeighbourIndex, closest_controls, condition_scans


def test_conditioned_neighbours_exclude_all_guarded_roles():
    scans = condition_scans(
        np.array([0, 1, 2, 3, 4, 4, 4, 5, 5]),
        np.array([0, 1, 2, 3, 42, 41, 40, 50, 51]),
        np.array([0, 0, 0, 0, 0, 0, 1, 0, 0]),
        np.array([20., 20., 20., 20., 19., 21., 20., 40., np.nan]),
        6, 0, 20., 5.,
    )
    np.testing.assert_array_equal(scans, [0, 1, 2, 3, 41, -1])
    fingerprints = np.array([[15], [15], [15], [7], [3], [15]], dtype=np.uint64)
    index = NeighbourIndex(fingerprints, np.array([4, 4, 4, 3, 2, 4]),
                           np.array([0, 1, 2, 3, 4, 5]), np.array([1, 2, 1, 3, 3, 3]))
    owners, rows, sim = index.query(
        fingerprints[:1], scans, np.array([1]), np.array([1]), np.array([3]), k=2, minimum=.5)
    np.testing.assert_array_equal(owners, [[4, -1]])
    np.testing.assert_array_equal(rows, [[41, -1]])
    np.testing.assert_allclose(sim, [[.5, 0.]])


def test_sparse_match_uses_measured_intensity_and_exact_distance():
    view = PeakView(torch.tensor([[50., 70., torch.inf]]), torch.tensor([[.25, .75, 0.]]))
    mass = torch.tensor([[[50., 70., 71., 0.]]])
    torch.testing.assert_close(peak_response(view, mass), torch.tensor([[[.25, .75, 0., 0.]]]))


def test_indexed_controls_match_full_sort_with_copy_veto_and_mass_ties():
    mass = np.array([90., 97., 99., 99., 99., 101., 101., 103., 120.])
    scan = np.array([20, 30, 2, 5, 11, 1, 7, 31, 40], dtype=np.int32)
    groups = np.array([0, 2, 1, 3, 0, 1, 2, 3, 1])
    for centre in (50., 99., 100., 101., 150.):
        for excluded in (np.array([], dtype=np.int64), np.array([1]), np.arange(4)):
            allowed = np.flatnonzero(~np.isin(groups, excluded))
            order = allowed[np.lexsort((scan[allowed], np.abs(mass[allowed] - centre)))]
            np.testing.assert_array_equal(
                closest_controls(mass, scan, groups, centre, excluded, 4), scan[order[:4]],
            )


def test_fingerprint_bound_keeps_threshold_ties_and_stable_owner_order():
    query = np.array([[1023]], dtype=np.uint64)
    fingerprint = np.array([[2047], [127], [1023], [63]], dtype=np.uint64)
    index = NeighbourIndex(fingerprint, np.array([11, 7, 10, 6]), np.arange(4), np.zeros(4))
    owners, _, scores = index.query(query, np.array([-1, 10, -1, 11]), np.array([-1]),
                                   np.array([-1]), np.array([-1]), k=2, minimum=.7)
    np.testing.assert_array_equal(owners, [[1, -1]])
    np.testing.assert_allclose(scores, [[.7, 0.]])

    fingerprints = np.array([[255], [3]], dtype=np.uint64)
    index = NeighbourIndex(fingerprints, np.array([8, 2]), np.arange(2), np.zeros(2, dtype=np.int8))
    owners, _, scores = index.query(
        np.array([[15]], dtype=np.uint64), np.array([0, 1]), np.array([-1]), np.array([-1]),
        np.array([-1]), k=1, minimum=.5,
    )
    np.testing.assert_array_equal(owners, [[0]])
    np.testing.assert_allclose(scores, [[.5]])

    # Four smaller donors fill the heap before the equal-scoring donor 0.
    # Multiplying the dynamic bound rounds (9/14) * 42 above 27.
    saturated = (1 << 42) - 1
    measured = ((1 << 18) - 1) | (1 << 42)
    fingerprints = np.array([[saturated], *([[measured]] * 4)], np.uint64)
    index = NeighbourIndex(fingerprints, np.array([42, 19, 19, 19, 19]), np.arange(5), np.zeros(5))
    owners, _, scores = index.query(np.array([[(1 << 27) - 1]], np.uint64), np.arange(5),
                                    np.array([-1]), np.array([-1]), np.array([-1]), k=4, minimum=.5)
    np.testing.assert_array_equal(owners, [[0, 1, 2, 3]])
    np.testing.assert_array_equal(scores, np.full((1, 4), 9 / 14))


def test_edit_transport_is_query_paired_and_abstains_without_donors():
    model = AnalogDeltaReader(edit_channels=1, condition_channels=1, width=8)
    donor = torch.tensor([[[[[60., 1.]], [[60., 1.]]],
                           [[[60., 1.]], [[60., 1.]]]]])
    centres = torch.tensor([[[[[60., 75., torch.nan]], [[60., 75., torch.nan]]],
                             [[[60., 90., torch.nan]], [[60., 90., torch.nan]]]]])
    condition = torch.zeros(1, 2, 2, 1)
    geometry = AnalogGeometry(
        donor, torch.ones(1, 2, 2, 1, 1), centres, centres.isfinite(),
        torch.tensor([[[[[80., .8]], [[0., 0.]]],
                        [[[85., .5]], [[0., 0.]]]]]),
        condition, torch.tensor([[[1., .5], [0., 0.]]]),
    )
    right = PeakView(torch.tensor([[75., 80.]]), torch.tensor([[.75, .25]]))
    wrong = PeakView(torch.tensor([[120., 150.]]), torch.tensor([[.75, .25]]))
    control = PeakView(torch.tensor([[100., 110.]]), torch.tensor([[.75, .25]]))
    references = (control, control)
    scores, support = model(geometry, right, references)
    swap, swap_support = model(geometry, wrong, references)
    assert scores[0, 0] > 0. and scores[0, 1] == 0.
    torch.testing.assert_close(swap, torch.zeros_like(scores))
    torch.testing.assert_close(support, swap_support)
    assert support[0, 0] > 0. and support[0, 1] == 0.
    loss = exact_key_loss(scores, torch.tensor([[True, False]]), torch.tensor([[True, True]]))
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_exact_key_nll_ignores_padding_and_confidence_is_uniform_without_evidence():
    scores = torch.tensor([[0., 1., 2., 100.], [1., 2., 3., 4.]])
    live = torch.tensor([[True, True, True, False], [False, False, False, False]])
    key = torch.tensor([[False, True, False, False], [False, False, False, False]])
    wanted = scores[0, :3].logsumexp(-1) - scores[0, 1]
    torch.testing.assert_close(exact_key_loss(scores, key, live), wanted.squeeze(0))
    torch.testing.assert_close(calibrated_confidence(scores * 0., live, torch.tensor(2.)),
                               torch.tensor([[1 / 3, 1 / 3, 1 / 3, 0.], [0., 0., 0., 0.]]))


def test_compact_batch_preserves_measured_lanes_and_owner_fields():
    shape = AnalogBatch(2, 2, 3, 2, 2, 1, 1, 1)
    buffer = torch.zeros(shape.layout()[1], dtype=torch.uint8)
    source = shape.views(buffer)
    live = torch.zeros_like(source["coverage"], dtype=torch.bool)
    live[0, 2, 0] = live[1, 0, 1] = True
    for name in LANE_FIELDS:
        source[name][live] = 2
    source["donor_peaks"][0, 0, 0] = 3  # Measured peaks with no support.
    source["coverage"][0, 0, 1] = 1  # A supported lane with no measured peaks.
    source["owner"].copy_(torch.tensor([0, 1]))
    source["source"][1, 0] = 7
    source["positive"][0, 2] = True
    compact = CompactAnalogBatch(shape, 4)
    packed = compact.views(compact.pack(buffer, 2))
    lane = packed["lane"].long()
    for name, value in source.items():
        if name in LANE_FIELDS:
            torch.testing.assert_close(packed[name][lane[live]], value[live], rtol=0, atol=0)
            assert torch.count_nonzero(packed[name][lane[~live]]) == 0
        else:
            torch.testing.assert_close(packed[name], value, rtol=0, atol=0)
    model = AnalogDeltaReader(edit_channels=1, condition_channels=1, width=8)
    dense_score = score_slate(model, source, shape.owners)
    compact_score = score_compact_slate(model, packed, shape.owners)
    torch.testing.assert_close(compact_score, dense_score)
    parameters = list(model.parameters())
    dense_grad = torch.autograd.grad(dense_score[0].sum(), parameters)
    compact_grad = torch.autograd.grad(compact_score[0].sum(), parameters)
    torch.testing.assert_close(compact_grad, dense_grad)


def test_paired_w1_gate_requires_the_frozen_physical_drawings():
    from scripts.specworld.read_analog_delta_quarter import paired_w1_gate

    rows = pl.DataFrame({
        "bag_id": [2, 2, 2], "row": [3, 4, 5], "key": ["a", "b", "c"], "is_true": [True, False, False],
        "formula": ["C3H8O"] * 3, "reader": [2., 1., 3.], "forward_v4": [1., 2., 0.],
    })
    queries = pl.DataFrame({"bag_id": [2], "truth_formula": ["C3H8O"]})
    sample = rows.head(2).select("bag_id", "row", "key", "is_true")
    report = paired_w1_gate(rows, queries, sample)
    assert report["mrr_at_25"] == {"forward_v4": .5, "reader": 1.}
    with pytest.raises(ValueError, match="different drawing rows"):
        paired_w1_gate(rows, queries, sample.with_columns(pl.col("row") + 1))


def test_full_tape_counts_fitted_and_withheld_owners_once(monkeypatch):
    from scripts.specworld import pack_analog_delta_full as pack
    from scripts.specworld.fit_analog_delta_quarter import dose_report

    monkeypatch.setattr(pack, "V4_EPOCH_OWNERS", 8)
    parts = [{
        "fold": i, "first": 0, "stop": 2, "format": pack.FULL_NEAR_FORMAT, "shape": {"owners": 2},
        "fit": "signed", "near_roster": {"digest": i}, "near_validation": "held", "roster": "root",
        "pools": ["catalogue", "writer", "edits"], "forbidden_components": [7],
        "owners": [2 * i, 2 * i + 1], "withheld": [],
    } for i in range(4)]
    parts[0].update(owners=[0], withheld=[1])
    fitted, withheld = pack.fold_inventory(parts)
    assert fitted == [0, 2, 3, 4, 5, 6, 7]
    assert withheld == [1]
    first = parts[0] | {"stop": 1, "withheld": []}
    second = parts[0] | {"first": 1, "owners": []}
    assert pack.fold_inventory([first, second, *parts[1:]]) == (fitted, withheld)
    with pytest.raises(ValueError, match="fold geometry disagrees"):
        pack.fold_inventory([first, second | {"first": 0}, *parts[1:]])
    spec = {"owners": fitted, "counts": {"live_peaks": 12, "live_births": 3, "live_candidates": 17}}
    report = dose_report(spec, 3, 4, [2., 1.5, 1.])
    assert report["optimizer_steps"] == 12 and report["owner_visits"] == 21 and report["tokens_seen"] == 45
    assert report["held_loss_slope_per_epoch"] == pytest.approx(-.5)
    parts[1]["owners"] = [1, 3]
    with pytest.raises(ValueError, match="owner isolation"):
        pack.fold_inventory(parts)


def test_arm_b_import_rechecks_generator_fold_and_validation_origin():
    from scripts.specworld.import_cross_near_first import admit_origins

    frame = pl.DataFrame({
        "key": ["local", "cross-fold", "validation-derived", "generic", "held-truth"],
        "own_fold": [True] * 5, "origin_min": [0] * 5, "origin_max": [0, 1, 0, 1, 0],
        "from_validation": [False, False, True, True, False], "o_val": [False] * 5,
        "truth_fold": [None, None, None, None, 0], "truth_val": [None, None, None, None, True],
        "native_smiles": [None, None, None, "CCO", "COC"],
    })
    assert frame.filter(admit_origins(0))["key"].to_list() == ["local", "generic"]


def test_projected_shifts_stay_on_native_peak_axis():
    from scripts.specworld.analog_delta_geometry import project_shifts

    class Projector:
        def encode(self, candidate_rows, donor_rows, low, high, context):
            # A local atom/bond edit shifts only the first of three donor peaks.
            edit = np.array([[[.3, 0., 2., 1., 1.], [0., 1., 0., 1., 1.], [0., 0., 0., 0., 0.]]])
            return edit, np.array([[8, 10]])

    masks = np.zeros((1, 3, 1), dtype=np.uint64)
    geometry = project_shifts(
        Projector(), np.array([0]), np.array([1]), np.array([0]), np.array([[50., 75., np.nan]]),
        masks, masks, np.array([0.]), np.array([1]),
    )
    np.testing.assert_array_equal(geometry.centres, [[[50., 0., 52.], [75., 0., 0.], [0., 0., 0.]]])
    np.testing.assert_array_equal(geometry.allowed, geometry.centres > 0.)
    np.testing.assert_allclose(geometry.mapped_fraction, [.8])


def test_pooled_current_model_mining_uses_distinct_candidates_and_source_quotas():
    from casmi.specworld.analog_delta_training import CATALOGUE, EDIT, WRITER, mine_hard, pool_scans

    scores = pool_scans(torch.tensor([[1., 8., 4., 5., 6., 8.],
                                     [3., 0., 0., 3., 2., 1.],
                                     [100., 0., 0., 0., 0., 0.]]), torch.tensor([0, 0, 1]), 1)
    torch.testing.assert_close(scores, torch.tensor([[2., 4., 2., 4., 4., 4.5]]))
    positive = torch.tensor([[True, False, False, False, False, False]])
    eligible = torch.tensor([[True, True, True, True, True, False]])
    sources = torch.tensor([[0, CATALOGUE, CATALOGUE, EDIT | WRITER, EDIT, WRITER]], dtype=torch.uint8)
    expected = torch.tensor([[True, True, False, True, False, False]])
    # The top edit and writer are the same key. A duplicate must only enter the loss once.
    scores[0, 3] = 5.
    mask, dose = mine_hard(scores, eligible, positive, sources, (1, 1, 1))
    torch.testing.assert_close(mask, expected)
    # Each quota was used even though the same key won twice.
    torch.testing.assert_close(dose, torch.ones(3))
    scores[0, 2] = 8.
    expected[0, 1:3] = torch.tensor([False, True])
    mask, _ = mine_hard(scores, eligible, positive, sources, (1, 1, 1))
    torch.testing.assert_close(mask, expected)
