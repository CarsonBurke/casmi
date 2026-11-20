import numpy as np
import torch

from casmi.e2s.explain import (
    CARBON, CONTACT_WIDTH, PEAK_WIDTH, PeakExplanationHead, assignment_margin, cut_contacts, peak_contacts,
)
from casmi.forward.data import ITEMS, N_CARRIER, N_LOSS


def test_typed_explanations_distinguish_hydrogen_transfer_and_cut_context():
    counts, polar = cut_contacts(
        2, np.array([0, 0, 1]), np.array([1, 2, 1]), np.array([[0, -1], [0, 1], [1, -1]]),
        np.array([[0, 1], [1, 2]]), np.array([CARBON, CARBON, 3]),
    )
    np.testing.assert_array_equal(counts, [[1, 1, 0], [1, 0, 0]])
    np.testing.assert_array_equal(polar, [[0, .5, 0], [1, 0, 0]])
    exact = 3 * N_LOSS * N_CARRIER
    row = peak_contacts(3, np.array([0, 0, 1]), np.array([exact, ITEMS + exact + N_CARRIER, ITEMS]), counts, polar)
    assert row[0, 0] > 0 and row[0, 1] > 0 and row[0, 6] > 0
    assert row[1, 3] > 0 and row[1, 0] == 0
    assert not row[2].any()


def test_head_is_peak_order_invariant_and_keeps_unexplained_evidence_zero():
    torch.manual_seed(7)
    head = PeakExplanationHead()
    query, relation = torch.randn(5, PEAK_WIDTH), torch.randn(5, CONTACT_WIDTH)
    weight, owner = torch.rand(5), torch.tensor([0, 0, 1, 1, 1])
    scores = head(query, relation, weight, owner, 3)
    order = torch.tensor([4, 2, 0, 1, 3])
    torch.testing.assert_close(scores, head(query[order], relation[order], weight[order], owner[order], 3))
    torch.testing.assert_close(head(query, torch.zeros_like(relation), weight, owner, 3), torch.zeros(3))


def test_assignment_cancels_both_candidate_and_spectrum_offsets():
    values = torch.tensor([[1., 3., 2., 6.]])
    offset = torch.tensor([[13., 13., -7., -7.]]) + torch.tensor([[-2., 21., -2., 21.]])
    torch.testing.assert_close(assignment_margin(values), assignment_margin(values + offset))


def test_sham_rotates_only_explanation_alignment_within_scan():
    from scripts.physics.assignment import layout

    args = (np.array([0, 3, 8]), np.array([0, 5, 8, 13]), np.array([1, 0, 1]), np.array([1, 2]))
    relation, query, owner = layout(*args, sham=False)
    shuffled, q_sham, owner_sham = layout(*args, sham=True)
    np.testing.assert_array_equal(relation, np.arange(5, 13))
    np.testing.assert_array_equal(shuffled, [6, 7, 5, 10, 11, 12, 8, 9])
    np.testing.assert_array_equal(query, q_sham)
    np.testing.assert_array_equal(owner, owner_sham)


def test_c2_adapter_requires_every_requested_view_for_a_finite_score():
    import polars as pl

    from scripts.physics.export_arm import arm_scores

    roster = pl.DataFrame({
        "qid": [7, 7, 8],
        "drawing_id": [10, 11, 10],
        "row": [20, 21, 20],
        "spectrum_rows": [[2, 1], [1, 2], []],
    })
    physical = pl.DataFrame({"row": [20, 20, 21, 21], "spectrum_row": [1, 2, 1, 2], "physics": [2., 4., 3., float("nan")]})
    result = arm_scores(roster, physical, "physics")
    assert result["score"].to_list() == [3.0, None, None]
    assert result["requested"].to_list() == [2, 2, 0]
    assert result["scored"].to_list() == [2, 1, 0]


def test_postfit_frozen_base_joins_only_exact_scans():
    import polars as pl

    from scripts.physics.compare_base import compare

    assignments = pl.DataFrame({"aa": [3, 9], "ab": [4, 10], "ba": [5, 11], "bb": [6, 12], "physics": [.2, None]})
    requests = pl.DataFrame({"instance": [3, 4, 5, 6], "row": [20, 21, 20, 21], "spectrum_row": [30, 30, 31, 31]})
    base = pl.DataFrame({"row": [21, 20, 21, 20], "spectrum_row": [31, 30, 30, 31], "score": [6., 1., 3., 2.]})
    assert compare(assignments, requests, base)["base"].to_list() == [2.0, None]
    assert compare(assignments, requests, base.head(3))["base"].null_count() == 2


def test_roster_shards_keep_entire_physical_views():
    from scripts.physics.score_roster import shard_bounds

    group = np.array([4, 2, 6, 1, 9])
    assert list(shard_bounds(group, 9)) == [(0, 2), (2, 4), (4, 5)]


def test_roster_requests_share_physical_views_and_leave_missing_unscored():
    import polars as pl

    from scripts.physics.score_roster import physical_requests

    roster = pl.DataFrame({
        "row": [10, 10, 11, 12, None], "spectrum_rows": [[3, 1], [1, 3], [3], [], [3]],
        "fragment_status": [0, 0, 1, 0, -1],
    })
    assert physical_requests(roster).rows() == [(10, 1), (10, 3)]
