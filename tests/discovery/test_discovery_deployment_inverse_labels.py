from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import deployment_inverse_labels as labels


def test_direct_assignment_includes_absent_and_excludes_reordering():
    truth = SimpleNamespace(
        sha256=labels.deployment_targets.SHA,
        menu=labels.deployment_targets.MENU,
        measurements=labels.deployment_targets.MEASUREMENTS,
        owners=np.array([1, 2]),
        sid=np.array([5, -1]),
        alias_offsets=np.array([0, 1, 1]),
    )
    order = SimpleNamespace(
        sha256=labels.deployment_reach.LABELS,
        menu=truth.menu,
        owners=truth.owners.copy(),
        indexed=np.array([True, False]),
    )
    labels.check_assignment(truth, order)
    order.owners = order.owners[::-1]
    with pytest.raises(ValueError, match="assignment"):
        labels.check_assignment(truth, order)


def test_both_circular_fingerprints_required():
    bits = np.ones((2, 1152), np.uint8)
    labels.validate(bits, bits.shape)
    bits[1, 256:768] = 0
    with pytest.raises(ValueError, match="fingerprints"):
        labels.validate(bits, bits.shape)
