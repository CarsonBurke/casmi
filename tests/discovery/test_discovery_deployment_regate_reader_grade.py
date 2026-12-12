from types import SimpleNamespace

import numpy as np

from scripts.discovery import deployment_regate_reader_grade as grade


def test_answergroup_precision_respects_reach_and_zero_padding():
    ids = np.arange(16).reshape(4, 4)
    m = SimpleNamespace(
        sid=ids,
        groups=np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 1, 1, 1], [0, 1, 1, 1]]),
        scores=np.array(
            [[1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]
        ),
        valid=ids >= 0,
    )
    fields = {k: np.zeros_like(m.scores, dtype=np.float32) for k in grade.reader.GRAPH}
    fields.update({k: np.zeros((2, *ids.shape), np.float32) for k in grade.reader.REPEAT})
    slot = np.array([1, 0, 2, 4])
    values, losses = grade.assess(m, slot, fields)
    slices = grade.concentration(m, slot, values, losses)
    assert set(slices) == {"concentrated", "diffuse", "singleton"}
    assert all(v["n"] == 1 for v in slices.values())
    assert slices["diffuse"]["models"]["like"]["within"] == values["base"]["within"][0]
    assert slices["singleton"]["models"]["geometry"]["structure"] == 0


def test_movement_counts_new_and_common_only():
    labels = SimpleNamespace()

    def result(x):
        return dict(
            rr=np.array(x), match=np.array(x) > 0, rank=np.array(x) == 1, correct_group=np.ones(4, bool)
        )

    old = result([1.0, 0, 0.2, 0])
    fixed = result([0.2, 0, 0.5, 0])
    new = result([0, 1.0, 1.0, 0])
    nll = np.ones((2, 4), float)
    proof = grade.movement("prospective", labels, old, new, fixed, nll, nll)
    np.testing.assert_allclose(proof["parts"], [0.25, -0.25, 0.075, 0.125])
    assert proof["added"] == proof["lost"] == proof["common"] == 1
    assert proof["rescued_same"] == 1
