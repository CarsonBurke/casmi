"""Tiny red-team fixtures. No TRAIN release or device required."""

import hashlib
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi import metric
from casmi.inverse import refit
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_grade as grade


def fixture():
    sparse = SimpleNamespace(
        owners=np.arange(4),
        indptr=np.array([0, 3, 4, 6, 9]),
        indices=np.array([0, 2, 8, 4, 3, 7, 1, 2, 6], dtype=np.int32),
        values=np.array([0.1, 0.4, 0.6, 1, 0.3, 0.7, 0.2, 0.8, 0.5], dtype=np.float32),
        width=9,
    )
    bits = np.array([[128, 2], [64, 4], [17, 12], [128, 2]], dtype=np.uint8)
    inputs = data.Inputs(sparse, bits, np.array([2, 2, 9, 3]), {})
    return inputs, data.Device(inputs, "cpu")


def test_gather_sentinel_prior_and_projection_match_weighted_rows_and_derivatives():
    raw, table = fixture()
    s = raw.spectra
    np.testing.assert_array_equal(table.fingerprints(slice(None)), np.unpackbits(raw.bits, axis=1))
    freq = (np.unpackbits(raw.bits, axis=1).sum(0) + 0.5) / 5
    np.testing.assert_allclose(table.prior().sigmoid(), freq, atol=1e-7)
    ids, values = table.observations(torch.arange(4))
    model = refit.Inverse("bits", width=9, bits=16, hidden=8)
    direct = torch.stack(
        [
            (model.mass[s.indices[a:b]] * torch.from_numpy(s.values[a:b, None])).sum(0)
            for a, b in zip(s.indptr[:-1], s.indptr[1:], strict=True)
        ]
    )
    derivative = torch.randn_like(direct)
    grad = torch.autograd.grad(direct, model.mass, derivative)[0]
    for kernel in ("dense", "bag"):
        score = model.project(ids, values, kernel=kernel)
        torch.testing.assert_close(score, direct)
        torch.testing.assert_close(torch.autograd.grad(score, model.mass, derivative)[0], grad)


@pytest.mark.parametrize("arm", refit.ARMS)
def test_roles_are_separate_and_all_parameters_receive_gradient(arm):
    _, table = fixture()
    model = refit.Inverse(arm, width=9, bits=16, hidden=8).eval()
    model.prior.copy_(table.prior())
    ids, values = table.observations(torch.arange(4))
    bits = table.fingerprints(slice(None))
    logits = model(ids, values, bits)
    q, _ = model.spectrum(ids[:2], values[:2])
    c = model.candidate(bits[[3, 2, 0]])
    torch.testing.assert_close(q @ c.T, logits[:2, [3, 2, 0]])
    torch.testing.assert_close(logits[:, 0], logits[:, 3])
    losses = refit.objective(
        model, ids, values, bits, table.groups, torch.ones(4, dtype=bool), kernel="dense"
    )
    losses[0].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name


def test_masked_ranking_including_singletons_matches_exact_trimmed_batch():
    z = torch.randn(5, 5, requires_grad=True)
    group = torch.tensor([3, 3, 4, 3, 3])
    live = torch.tensor([True, True, True, False, False])
    retrieval, within = refit.ranking_loss(z, group, live)
    x = z[:3, :3]
    expected = -0.5 * (x.log_softmax(0) + x.log_softmax(1)).diagonal()
    torch.testing.assert_close(retrieval[:3], expected)
    torch.testing.assert_close(within[:2], -x[:2, :2].log_softmax(1).diagonal())
    assert within[2:].eq(0).all() and retrieval[3:].eq(0).all()
    (retrieval + within).sum().backward()
    assert z.grad[3:, :].eq(0).all() and z.grad[:, 3:].eq(0).all()


def test_groups_are_complete_and_scheduling_changes_no_owner_weight():
    n = 123
    f = np.zeros((n, 16), dtype=np.int16)
    f[:, 1] = np.arange(n) % 7 + 1
    f[-1, 0] = 1
    g = data.formula_ids(f)
    assert (g == g[0]).sum() == 18
    assert (g == g[-1]).sum() == 1
    batches, live = data.grouped_batches(g, 4, size=20, chunk=7)
    for epoch in batches:
        np.testing.assert_array_equal(np.sort(epoch[live]), np.arange(n))
        assert np.all(epoch[~live] == epoch[-1, 0])
    assert not np.array_equal(batches[0], batches[1])


def test_receiver_or_duplicate_pair_cannot_hide_in_complete_bag():
    def step(scan, owner, role="fit"):
        batch = SimpleNamespace(scan=np.array(scan), mol_id=np.array(owner))
        return SimpleNamespace(role=role, epoch=0, batch=batch)

    rows = np.array([[5, 1], [9, 1], [12, 2]])
    good = step([5, 9], [1, 1])
    data.check_stream([step([12], [2]), good], rows)
    for bad in (
        step([12], [1]),
        step([12, 12], [2, 2]),
        step([12], [2], "selection"),
        step([5], [1]),
        step([13], [2]),
    ):
        with pytest.raises(ValueError):
            data.check_stream([good, bad], rows)
    with pytest.raises(ValueError, match="missing"):
        data.check_stream([good], rows)


def test_packaged_models_reject_modified_payload_and_extra_tensor(monkeypatch):
    original = refit.Inverse

    def small(arm):
        return original(arm, width=9, bits=16, hidden=8)

    def serialize(states):
        f = io.BytesIO()
        torch.save(states, f)
        raw = f.getvalue()
        return raw, hashlib.sha256(raw).hexdigest()

    monkeypatch.setattr(refit, "Inverse", small)
    states = {arm: small(arm).state_dict() for arm in refit.ARMS}
    raw, pin = serialize(states)
    models = grade.models_from_bytes(raw, pin, "cpu")
    assert all(not m.training and not m.mass.requires_grad for m in models.values())
    with pytest.raises(ValueError, match="bytes"):
        grade.models_from_bytes(raw + b"x", pin, "cpu")
    states["joint"]["foreign"] = torch.ones(1)
    with pytest.raises(ValueError, match="nonfinite"):
        grade.models_from_bytes(*serialize(states), "cpu")


def test_rank_counts_include_ties_and_full_bank_misses():
    z = np.ones((3, 40))
    z[0, :5] = [1.5, 1.000002, 1.00002, 0.5, -1]
    z[1, :26] = 2
    target = np.array([6, 30, 1])
    same = np.arange(40)[None] % 2 == target[:, None] % 2
    above, tied = metric.place(z, z[np.arange(3), target, None])
    expected = np.stack([above.sum(1), tied.sum(1) - 1, (above & same).sum(1), (tied & same).sum(1) - 1])
    actual = grade.counts(torch.tensor(z), torch.tensor(target), torch.tensor(same))
    np.testing.assert_array_equal(expected, actual.T)
    credits = grade.credit(*expected[:2])
    np.testing.assert_array_equal(credits[:, 0], metric.expected_rr(*expected[:2]))
    assert credits[1, 2] == 0 and credits[2, 2] == 25 / 40


def test_formula_rotation_and_identical_structure_across_formulas():
    keys = np.array(list("GEAFBDC"))
    groups = np.array([1, 2, 1, 1, 2, 3, 4])
    rotated = grade.rotate(keys, groups)
    np.testing.assert_array_equal(keys[rotated], list("ABFGE DC".replace(" ", "")))
    bits = np.array([[7], [3], [3], [128], [128], [7], [3]], dtype=np.uint8)
    np.testing.assert_array_equal(grade.close_pairs(bits, groups), [1, 0, 1, 0, 0, 0, 0])


def test_scored_key_order_has_no_effect_on_identical_competitors():
    inputs, table = fixture()
    models = {arm: refit.Inverse(arm, width=9, bits=16, hidden=8).eval() for arm in refit.ARMS}
    family = np.array([5, 6, 7, 8])
    result = grade.assess(models, table, np.array(list("DCBA")), inputs.groups, family)
    changed = grade.assess(models, table, np.array(list("ACBD")), inputs.groups, family)
    assert result["cells"] == changed["cells"]
    assert result["cells"]["all"]["n"] == 4 and result["cells"]["isomers"]["n"] == 2
