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


def test_evidence_gradient_not_scaled_by_absent_targets():
    gradients = []
    for include in (False, True):
        evidence = torch.tensor([[1.0, 2.0], [0.0, 1.0], [1.0, 0.0]], requires_grad=True)
        loss = objective(
            evidence.detach(), evidence, torch.zeros(3, 1), torch.tensor([1, 2, -100]), torch.tensor(include)
        )
        loss.backward()
        gradients.append(evidence.grad)
    torch.testing.assert_close(*gradients, atol=0, rtol=0)
    assert not gradients[0][1:].any()


def test_popularity_cannot_change_probability_of_either_route():
    m = RivalPosterior()
    x = torch.zeros(3, 4, 16)
    gen = torch.tensor([[True, False, True, False], [True] * 4, [False] * 4])
    valid = torch.ones_like(gen)
    valid[:, -1] = False

    def mass(x):
        logits, _, outside = m(x, gen, valid, True, True, True)
        probs = torch.cat((logits, outside), -1).softmax(-1)
        return torch.stack((probs[:, :-1].masked_fill(~gen, 0).sum(-1), probs[:, -1]), -1)

    a = mass(x)
    x[:, 1, 8:] = 5
    b = mass(x)
    torch.testing.assert_close(a, b)
    assert b[-1, 0].item() == 0
    b.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_positive_reference_likelihood():
    m = RivalPosterior()
    x = torch.zeros(1, 4, 16)
    x[0, :, 5:7] = torch.tensor([0, 0.2, 0.8, 1.0])[:, None]
    x[0, :, 7] = 3
    valid = torch.ones((1, 4), dtype=torch.bool)
    _, e, _ = m(x, ~valid, valid, True, True, False)
    assert (e.diff() > 0).all() and torch.isfinite(e).all()


def test_alias_map_keeps_highest_likelihood_then_first_slot():
    from scripts.posterior.prepare import canonical_slots

    features = {k: [0.2] * 5 for k in OBS + PRIOR}
    features["log_L_E"] = [0, 1, 1, 1, 2]
    df = pl.DataFrame(
        {**features, "query_id": ["a"] * 4 + ["b"], "metric_key": list("abcda"), "is_c3": [0] * 5}
    )
    mk = df.select("query_id", "metric_key").with_columns(mk=pl.Series(list("TTTST")))
    ledger, z = canonical_slots(df.reverse(), mk)
    assert ledger["representative"].to_list() == [1, 1, 1, 3, 4]
    assert z["slots"][z["valid"]].tolist() == [1, 3, 4]
    assert z["questions"].tolist() == [0, 4]
    assert "target" not in z


def test_changed_checkpoint_scores_and_prediction_slots_rejected(tmp_path):
    import numpy as np
    import pytest

    from scripts.posterior.protocol import ARTIFACTS, bind_slots, recipe, seal, verify_run

    for artifact in ARTIFACTS:
        (tmp_path / artifact).write_bytes(artifact.encode())
    seal(tmp_path, dict(receipt="abc", **recipe()))
    verify_run(tmp_path, "abc")
    with pytest.raises(ValueError, match="stale"):
        verify_run(tmp_path, "def")
    for artifact in ("rivals.pt", "scores.npz"):
        (tmp_path / artifact).write_bytes(b"changed")
        with pytest.raises(ValueError, match="changed"):
            verify_run(tmp_path, "abc")
        (tmp_path / artifact).write_bytes(artifact.encode())
    i = np.array([1, 3, 4])
    q = np.array([0, 4])
    rep = np.array([1, 1, 1, 3, 4])
    assert bind_slots(i, q, rep, q).tolist() == [0, 0, 0, 1, 2]
    with pytest.raises(ValueError, match="candidate slot"):
        bind_slots(i[::-1], q, rep, q)
    with pytest.raises(ValueError, match="question order"):
        bind_slots(i, q[::-1], rep, q)


def test_shift_arms_keep_identical_feature_slots_and_shared_training_data():
    from scripts.posterior.protocol import SHIFT
    from scripts.posterior.train import features

    x = torch.full((2, 3, 16), 0.1)
    model = RivalPosterior()
    valid = torch.ones(2, 3, dtype=torch.bool)
    generated = torch.zeros_like(valid)
    for flags in SHIFT.values():
        inputs = features({"x": x}, flags)["x"]
        assert torch.equal(inputs[..., 2] == 0, torch.full_like(valid, flags[6]))
        assert torch.equal(inputs[..., 3:5].eq(0).all(-1), torch.full_like(valid, flags[5]))
        assert torch.equal(inputs[..., 5:], x[..., 5:])
    assert (x == 0.1).all()
    scores = model(x, generated, valid, True, False, True)[1]
    bonus = model(x, generated, valid, True, False, True, True)[1]
    assert (bonus > scores).all()


def test_signed_design_covers_all_eight_cells_and_common_inference_inputs():
    from itertools import product

    from scripts.posterior.judge import cube_contrasts
    from scripts.posterior.protocol import SIGNED
    from scripts.posterior.train import features

    data = {"x": torch.ones(2, 3, 16)}
    assert {(a[0], a[2], a[4]) for a in SIGNED.values()} == set(product((False, True), repeat=3))
    assert all(flags[1] and flags[3] and features(data, flags) is data for flags in SIGNED.values())
    for study, primary in (("signed", "full"), ("shift", "residual_no_mass")):
        pairs = cube_contrasts(study)
        assert len(set(pairs)) == len(pairs) == 17
        assert (primary, "source_open") in pairs
        assert (primary + "_clear", "source_open_clear") in pairs
