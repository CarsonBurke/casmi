import polars as pl
import torch

from casmi.rival import RivalPosterior, objective
from scripts.posterior.prepare import OBS, PRIOR, exclusions, tensors


def test_no_truth_or_position_input():
    columns = {key: [0.1, 0.4, 0.5] for key in OBS + PRIOR}
    df = pl.DataFrame({**columns, "query_id": ["a", "a", "b"], "is_c3": [1, 0, 0]})
    packed = tensors(df.with_columns(target=pl.Series([True, False, False])))
    plain = tensors(df)
    for k in plain:
        assert (packed[k] == plain[k]).all()
    assert not packed["x"][0, 0, 8:].any()
    assert packed["target"].tolist() == [0, 16]
    net = RivalPosterior()
    x = torch.from_numpy(plain["x"])
    gen = torch.from_numpy(plain["gen"])
    valid = torch.from_numpy(plain["valid"])
    a, b, o = net(x, gen, valid, True)
    r, s, u = net(x.flip(1), gen.flip(1), valid.flip(1), True)
    torch.testing.assert_close(r.flip(1), a)
    torch.testing.assert_close(s.flip(1), b)
    torch.testing.assert_close(u, o)
    y = x.clone()
    y[..., 8:] += 1
    torch.testing.assert_close(net(y, gen, valid, True)[1], b)
    a[valid].sum().backward()
    assert all(p.grad is None for p in net.evidence.parameters())


def test_open_support_and_ignored_padding():
    x = torch.tensor([[1.0, 2.0], [3.0, -torch.inf], [1.0, 2.0]])
    truth = torch.tensor([0, 2, -100])
    outside = torch.zeros(3, 1, requires_grad=True)
    closed = objective(x, x, outside, truth, torch.tensor(False))
    torch.testing.assert_close(closed, -2 * x[0].log_softmax(0)[0])
    loss = objective(x, x, outside, truth, torch.tensor(True))
    loss.backward()
    assert outside.grad[0] > 0 and outside.grad[1] < 0 and outside.grad[2] == 0
    assert torch.isfinite(loss)


def test_family_namespace_and_key_aliases():
    panel = pl.DataFrame({"family": ["fam:k"], "truth_ik14": ["a"], "truth_key": ["b"]})
    meta = {
        "truth_key_by_uid": dict(enumerate(["x", "a", "z", "q"])),
        "truth_ik14_by_uid": dict(enumerate(["x", "y", "b", "q"])),
        "uid_to_family": dict(enumerate(["ex_fam:k", "d", "e", "f"])),
    }
    assert exclusions(meta, panel, set()) == {0, 1, 2}
