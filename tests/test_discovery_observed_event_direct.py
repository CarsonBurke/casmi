import numpy as np
import pytest

from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_grade as grade


def test_shared_controls_computed_on_owner_local_indices():
    a = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
    b = a[:, :, ::-1].copy()
    b[:, 1, 1] = -100
    b[0, 0, 1] += 1
    common = np.array([[2, 1, 0], [2, -1, 0]])
    report = direct.compare(a, b, common)
    assert report["shared"] == 5
    assert report["maximum"] == [1.0, 0.0]
    assert report["different"] == [1, 0]
    common[1, 1] = 3
    with pytest.raises(ValueError):
        direct.compare(a, b, common)


def test_path_trial_needs_both_early_policies_and_two_controls():
    run = event.trial("path_reader_issue")
    assert run.event_axes
    arms = ("paired", "hazard", *event.arms(run))
    contrasts = grade.comparisons(run.PRIMARY[0], arms, direct.POLICIES)
    assert ("products.coupled", "products.hazard") in contrasts
    assert len(set(contrasts)) == len(contrasts) == 34
