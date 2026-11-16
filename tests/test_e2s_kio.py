"""The store-read tools (`casmi.e2s.kio`): access orders, read-run statistics, and the benchmark's loader pass, which
measures both arms of `ktrain.StepBatches` (read-ahead off and on) on the same batches. The read-ahead itself is
tested with the loader (`test_e2s_ktrain`) and the stores (`test_e2s_kpack`)."""

from __future__ import annotations

import numpy as np
import pytest
from test_e2s_kpack import packed, setup  # noqa: F401  (module fixtures)
from test_e2s_ktrain import step_plan, toy  # noqa: F401

from casmi.e2s import kio


def test_access_order_is_first_occurrence_then_the_rest():
    assert kio.access_order(6, np.array([4, 1, 4]), np.array([1, 2])).tolist() == [4, 1, 2, 0, 3, 5]
    assert kio.access_order(3).tolist() == [0, 1, 2]


def test_run_stats_counts_runs_of_consecutive_physical_rows():
    """Layout [3, 0, 1, 2] puts rows 0 and 1 at 1 and 2: step 0 reads rows 0, 1, 3 (positions 1, 2, 0: one run),
    step 1 rows 2, 3 (positions 3, 0: two runs)."""
    s = kio.run_stats(np.array([3, 0, 1, 2]), np.array([0, 0, 0, 1, 1]), np.array([0, 1, 3, 2, 3]), np.full(4, 65536))
    assert s["steps"] == 2 and s["rows_per_step"] == 2.5
    assert (s["runs_per_step"]["p10"], s["runs_per_step"]["p90"]) == (1.1, 1.9)
    assert s["mb_per_step"] == pytest.approx(5 * 65536 / 2 / 1e6, abs=0.01)
    assert s["share_runs_128kb"] == pytest.approx(3 / 5, abs=1e-3)  # step 0's 3-row run; step 1's are single rows


def test_step_rows_are_the_rows_a_step_collates(step_plan):  # noqa: F811
    store, ps, g, shape, plan, mols = step_plan
    for s in (0, 1):
        assert np.array_equal(kio.step_rows(plan, g, s, True), mols[s])
        item, spec_off, _ = plan.nll.batch(s)
        assert np.array_equal(kio.step_rows(plan, g, s, False), np.repeat(item, np.diff(spec_off)))


def test_loader_pass_measures_both_arms_on_the_same_batches(step_plan):  # noqa: F811
    """The benchmark's pass: each arm's workers report what they read, and the arms' batches agree."""
    store, ps, g, shape, plan, _ = step_plan
    for with_rank in (True, False):
        runs = {arm: kio._loader_pass(arm, plan, store, ps, g, 3, 11, with_rank, 2, zeroed=True, keep=True) for arm in kio.ARMS}
        (base, want), (ra, got) = runs["baseline"], runs["read_ahead"]
        assert got == want and [s for s, *_ in want] == list(range(3, 11))
        for r in (base, ra):
            assert r["steps"] == 8 and r["workers_reported"] == 2 and r["workers_read_mb_per_step"] >= 0
