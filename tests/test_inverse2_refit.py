"""inverse2's split-only arm of bench's guard-clean inverse preparation."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.inverse2.refit import prepare_arm


@pytest.fixture
def toy_split(tmp_path, monkeypatch):
    """Nine scans of six owners: owners 0, 1 and 4 and scan 7 are held by the standard split; owner 3 and scan 3
    are protected by the guards; scans 0, 2, 4 and 6 are the legacy validation scans."""
    owner_at = np.array([0, 0, 1, 2, 3, 3, 4, 5, 5])
    split = dict(legacy_owners=np.array([0, 1, 4]), legacy_scans=np.array([7]), val=np.array([0, 2, 4, 6]),
                 owners=np.array([3]), scans=np.isin(np.arange(9), [3]), owner_at=owner_at)
    guarded = prepare_arm.guarded_split_arrays(**split)
    (tmp_path / "splits").mkdir()
    for name, rows in guarded.items():
        np.save(tmp_path / "splits" / name, rows)
    monkeypatch.setattr(prepare_arm, "BENCH_PREPARED", tmp_path)
    monkeypatch.setattr(prepare_arm, "facts", {})
    return split


def test_split_only_trains_on_guarded_releases_and_selects_on_guarded_val(toy_split):
    arrays = prepare_arm.split_only_arrays(**toy_split)
    assert arrays["train_excluded_mols.npy"].tolist() == [0, 1, 4]
    assert arrays["train_excluded_spectra.npy"].tolist() == [7]
    assert arrays["val_spectra.npy"].tolist() == [0, 2, 6]
    assert prepare_arm.facts == {
        "released_owners": 1, "released_scans_before_usability": 3, "guarded_trainable_scans_before_usability": 1,
        "split_only_trainable_scans_before_usability": 4, "selection_scans": 3, "selection_owners": 3}


def test_split_only_refuses_a_selection_owner_it_would_train_on(toy_split):
    with pytest.raises(ValueError, match="selection owner would be trainable"):
        prepare_arm.split_only_arrays(**toy_split | {"legacy_owners": np.array([0, 1])})


def test_split_only_refuses_a_selection_set_other_than_bench(toy_split):
    np.save(prepare_arm.BENCH_PREPARED / "splits/val_spectra.npy", np.array([0, 2]))
    with pytest.raises(ValueError, match="selection scans differ"):
        prepare_arm.split_only_arrays(**toy_split)
