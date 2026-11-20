from __future__ import annotations

import os
import signal
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.forward.refit import (
    PreparedFit,
    lease_command,
    physical_rows,
    require_reference_prefix,
    training_rows,
    yield_signal,
)


def test_physical_prefix_binds_both_stable_ids_and_owners():
    corpus = pl.DataFrame({"spec_id": [70, 2, 56], "mol_id": [1, 2, 2]})
    served = pl.concat([corpus, pl.DataFrame({"spec_id": [3], "mol_id": [9]})])
    require_reference_prefix(corpus, served)
    for bad in (served.sort("spec_id"), served.with_columns(pl.lit(0).alias("mol_id")), served.head(2)):
        with pytest.raises(ValueError, match="spectrum prefix"):
            require_reference_prefix(corpus, bad)


@pytest.mark.parametrize("rows", [[1, 1], [2, 1], [0, 3], [-1, 0]])
def test_physical_rows_require_order_range_and_unique_slots(rows):
    with pytest.raises(ValueError, match="physical rows"):
        physical_rows(np.array(rows), 3, "fit")


def test_series_and_external_embargo_remove_both_fit_and_selection():
    owners = np.array([0, 0, 1, 2, 3, 4, 5, 6, 6, 7, 8])
    eligible = np.ones(len(owners), bool)
    eligible[1] = False
    held = np.isin(np.arange(len(owners)), [3, 7])
    outer = np.isin(np.arange(len(owners)), [4, 10])
    fit, select, counts = training_rows(
        eligible, owners, np.array([0, 1, 2, 3]), np.array([8]), np.arange(5), held, outer,
    )
    np.testing.assert_array_equal(np.flatnonzero(fit), [5, 6, 9])
    np.testing.assert_array_equal(select, [0, 2])
    assert counts == {"old_fit_scans": 5, "old_selection_scans": 4, "series_fit_excluded": 1,
                      "series_selection_excluded": 1, "zenodo_fit_excluded_additional": 1,
                      "zenodo_selection_excluded_additional": 1}
    with pytest.raises(ValueError, match="selection owners"):
        training_rows(eligible, owners, np.array([0]), np.array([8]), np.arange(5), held, outer)


def test_guarded_checkpoint_requires_exact_provenance_even_if_terminal():
    binding = {"guarded_forward": {"sha256": "fit"}, "trainer_source": {"trainer": "source"}}
    fit = PreparedFit(Path("data"), {}, binding, np.array([1]), np.array([0]))
    fit.require_resume({"batches": 20, "split_binding": binding, "status": "completed"})
    for state in (
        {"batches": 20, "status": "completed"},
        {"batches": 20, "split_binding": {"guarded_forward": {"sha256": "old"}}},
        {"split_binding": binding},
    ):
        with pytest.raises(ValueError, match="different forward refit"):
            fit.require_resume(state)


def test_cooperative_yield_is_deferred_to_the_next_checkpoint_boundary():
    prior = signal.getsignal(signal.SIGUSR1)
    with yield_signal() as requested:
        assert not requested()
        os.kill(os.getpid(), signal.SIGUSR1)
        assert requested()
    assert signal.getsignal(signal.SIGUSR1) == prior


def test_lease_command_is_bounded_and_has_distinct_slice_identities(tmp_path):
    prepared, run = tmp_path / "signed fit", tmp_path / "run"
    first = lease_command(prepared, run, 1, -1)
    second = lease_command(prepared, run, 2, -1)
    assert first[:3] == ["mlq", "submit", "--json"]
    assert first[first.index("--time-limit") + 1] == "900s"
    assert first[first.index("--yield-exit-code") + 1] == "75"
    key = first.index("--idempotency-key") + 1
    assert first[key] != second[key]
    assert ["--prepared", str(prepared), "--run", str(run)] == first[-4:]
