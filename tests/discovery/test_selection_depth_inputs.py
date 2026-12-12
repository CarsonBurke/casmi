from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import selection_depth_inputs as physical


def test_holes_padding_and_long_overflow():
    sides = np.array([0, 0, 2, 7, 9, 9, 10])
    sources = np.array([0, 1, 0, -1, 128, -1, -1, 0, 129, 0])
    owner, slot = physical.request(sides, sources, width=3)
    assert owner.tolist() == [2, 2]
    assert slot.tolist() == [[2, 3, 5], [6, -1, -1]]
    with pytest.raises(ValueError):
        physical.request(sides, np.where(sources == 0, 1, sources))


def test_control_priority_and_exact_identity():
    positions = np.arange(258)
    m = SimpleNamespace(
        offset=np.array([0, 130, 258]),
        positions=positions,
        sid=positions,
        groups=positions,
        native=positions,
        scores=positions,
    )
    fixed = np.stack((positions[:128], positions[130:]))
    full = fixed.copy()
    full[0, 0] = 128

    def create(x, price):
        return (SimpleNamespace(positions=x, sid=x.copy(), groups=x, native=x, scores=price), None)

    old = {"full": create(full, full - 1), "products": create(fixed, fixed)}
    source = physical.reuse(m, old)
    assert source[127:131].tolist() == [127, 128, -1, 0]
    old["full"][0].sid[0, 0] += 1
    with pytest.raises(ValueError):
        physical.reuse(m, old)
