import numpy as np
import pytest
import torch

from casmi.v35.choice import ARMS, PeakCompetition
from scripts.v35 import train


def fixture():
    rng = np.random.default_rng(42)
    lengths = np.array([2, 3, 2, 1])
    start = np.r_[0, lengths.cumsum()]
    off = np.r_[0, np.repeat([4, 3, 0, 1], lengths).cumsum()]
    x = rng.random((off[-1], 16), dtype=np.float32)
    x[:, 6] = 0
    return {
        "start": start,
        "ion_off": off,
        "obs": x,
        "global": rng.normal(size=(start[-1], 4)).astype(np.float32),
    }


@pytest.mark.parametrize("arm", ARMS)
def test_molecule_and_ion_permutations_padding_and_gradients(arm):
    torch.manual_seed(5)
    model = PeakCompetition(arm)
    x, g, w, valid = train.prepare(fixture(), "cpu", training=False)[0].inputs()
    a = model(x, g, w, valid)
    b = model(x.flip((1, 2)), g.flip(1), w.flip(1), valid.flip(1))
    torch.testing.assert_close(a, b.flip(1))
    assert a[~valid].isneginf().all()
    assert torch.isfinite(a[valid]).all()
    assert len(a) > 1
    # No other measurement in this batch can change these scores.
    torch.testing.assert_close(a[:1], model(x[:1], g[:1], w[:1], valid[:1]))
    a[valid].sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_masking_and_repeat_weight_rounding():
    x = fixture()
    x["obs"][:8, 7] = np.arange(8) / 10
    first = train.prepare(x, "cpu", training=False)[0]
    for i, k in enumerate(first.slots):
        if 0 in k:
            torch.testing.assert_close(first.w[i], torch.arange(2, 6, dtype=torch.float32) / 10)
            torch.testing.assert_close(first.x[i, 0, :, 7], first.x[i, 1, :, 7])
            break
    else:
        pytest.fail("first query not packed")
    with pytest.raises(ValueError, match="fields"):
        train.prepare(x | dict(target=np.zeros(4, dtype=int)), "cpu", training=False)
    with pytest.raises(ValueError, match="target"):
        train.prepare(x | dict(target=np.ones(4, dtype=int)), "cpu", training=True)


def test_optimizer_smaller_than_a_single_batch_can_fit():
    data = fixture() | dict(target=np.array([0, 1, 0, 0]))
    batches = train.prepare(data, "cpu", training=True)
    _, trace = train.fit_arm(batches, "full", "cpu", epochs=3)
    assert np.isfinite(trace).all() and trace[-1] < trace[0]


def test_scores_and_weak_order_check():
    from scripts.v35 import issue

    d = fixture()
    models = {k: PeakCompetition(k).double() for k in ARMS}
    a = issue.score(models, d, "cpu")
    assert all(len(v) == d["start"][-1] for v in a.values())
    assert set(a) == set(ARMS)
    assert sum(issue.verify(a, a, d["start"]).values()) == 0
    tied = {"full": np.zeros(2)}
    with pytest.raises(ValueError, match="weak order"):
        issue.verify(tied, {"full": np.array([1e-14, 0.0])}, [0, 2])
