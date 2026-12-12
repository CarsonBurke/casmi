"""Clean Spec2FP Stage-A contrast. No historical data or weights needed."""

import hashlib
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from casmi.inverse import refit
from casmi.retrieval.spec2fp_window import Spec2FPv4RetOut, Spec2FPv4Retriever
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_history as h
from scripts.discovery import refit_model_history_fit as fit
from scripts.discovery import refit_model_history_grade as grade
from scripts.discovery import refit_model_history_issue as issue


def test_mass_window_crosses_formula_and_pads_without_replacement():
    mass = np.array([100, 100.001, 100.008, 101, 100.01, 100.007, 100])
    group = np.array([0, 1, 2, 3, 4, 5, 0])
    rows = np.arange(len(mass))
    draw = h.Neighborhood(group, mass).draw(rows, np.random.default_rng(1))
    np.testing.assert_array_equal(draw[:, 0], rows)
    for i, row in enumerate(draw):
        same = row[1 : 1 + h.SAME]
        cross = row[1 + h.SAME :]
        assert sorted(same[same >= 0]) == list(rows[(group == group[i]) & (rows != i)])
        assert sorted(cross[cross >= 0]) == list(rows[(group != group[i]) & (abs(mass - mass[i]) <= 0.05)])
    with pytest.raises(ValueError, match="mass mismatch"):
        h.Neighborhood(group, rows + 30.0)


def test_slate_dedup_no_alias_no_cross_reuse_and_no_pad_in_permutation():
    group = np.r_[np.zeros(60, int), np.arange(1, 91)]
    mass = 500 + group * 1e-4
    rows, live = data.grouped_batches(group, 2, size=32)
    plan = h.schedule(group, mass, rows, live)
    for epoch, batches in enumerate(rows):
        for j, batch in enumerate(batches):
            swap, mask = plan.swap[epoch, j], live[j]
            np.testing.assert_array_equal(np.sort(swap[mask]), np.flatnonzero(mask))
            assert (swap[mask] != np.flatnonzero(mask)).all()
            for owner, cols, keep in zip(batch, plan.columns[epoch, j], mask, strict=True):
                slate = plan.pool[epoch, j, cols[cols >= 0]]
                assert slate[0] == owner
                assert len(slate) == len(np.unique(slate))
                if not keep:
                    assert len(slate) == 1
                else:
                    assert len(slate) == 1 + (48 if group[owner] == 0 else 0) + 16
                    assert (group[slate[-16:]] != group[owner]).all()


def toy():
    model = h.StageA(16, width=11, hidden=8, middle=12).eval()
    ids = torch.arange(8).reshape(4, 2)
    weights = torch.ones(4, 2)
    packed = torch.tensor([[13, 1], [5, 8], [24, 32], [0, 4], [77, 1], [39, 66]], dtype=torch.uint8)
    columns = torch.tensor([[2, 0, -1], [3, 2, 4], [5, -1, -1], [3, -1, -1]])
    return model, ids, weights, packed, columns


def native(model, logits, z, packed):
    ret = Spec2FPv4RetOut(logits, z)
    return Spec2FPv4Retriever.score_candidates_fp_u8_components(model, ret, packed)[2]


def test_native_score_with_head_clamps_is_unchanged():
    model, ids, weights, packed, _ = toy()
    logits, z = model.spectrum(ids, weights)
    logits = 125 * logits
    expected = native(model, logits, z, packed.expand(len(weights), -1, -1))
    bits = torch.from_numpy(np.unpackbits(packed.numpy(), axis=1)).float()
    torch.testing.assert_close(model.score(logits, z, bits), expected)


def test_masked_stage_a_matches_explicit_v4_lists_and_all_derivatives():
    model, ids, weights, packed, columns = toy()
    live = torch.tensor([True, True, True, False])
    swap = torch.tensor([2, 0, 1, 3])
    shifts = torch.arange(7, -1, -1).byte()
    observed = h.losses(model, ids, weights, packed, shifts, live, columns, swap)
    logits, z = model.spectrum(ids, weights)
    bits = torch.tensor(np.unpackbits(packed[columns[live, 0]].numpy(), axis=1)).float()
    bce = F.binary_cross_entropy_with_logits(logits[live], bits)
    ce, kl = [], []
    for i in (0, 1):
        slate = packed[columns[i, columns[i] >= 0]]
        order = torch.tensor([i, swap[i]])
        score = native(model, logits[order], z[order], slate.expand(2, -1, -1))
        logp = score.log_softmax(1)
        ce.append(-logp[0, 0])
        kl.append(-logp[1].mean() - np.log(len(slate)))
    ce, kl = torch.stack(ce).mean(), torch.stack(kl).mean()
    expected = torch.stack((64 * bce + 1.5 * ce + 0.15 * kl, bce, ce, kl))
    torch.testing.assert_close(observed, expected)
    left, right = (torch.autograd.grad(loss, list(model.parameters())) for loss in (observed[0], expected[0]))
    for a, b in zip(left, right, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=5e-6)


def test_altered_fit_rejected_before_any_training():
    with pytest.raises(ValueError, match="mismatched"):
        fit.checked_role({"n": 70902})


def test_frozen_reader_recovers_native_scores_in_catalogue_order(monkeypatch):
    def tiny(name):
        if name == "joint_m2":
            return refit.Inverse("joint", width=11, bits=16, hidden=8)
        return h.StageA(16 if name == "v4_m2" else 24, width=11, hidden=8, middle=12)

    monkeypatch.setattr(h, "build", tiny)
    states = {arm: dict(h.build(arm).state_dict()) for arm in h.ARMS}
    f = io.BytesIO()
    torch.save(states, f)
    payload = f.getvalue()
    with pytest.raises(ValueError, match="weights"):
        issue.restore(payload, "wrong", "cpu")
    models = issue.restore(payload, hashlib.sha256(payload).hexdigest(), "cpu")
    observations = SimpleNamespace(
        owners=np.arange(4),
        indptr=np.arange(0, 9, 2),
        indices=np.arange(8),
        values=np.ones(8, np.float32),
        width=11,
    )
    table = data.Device(data.Inputs(observations, np.empty((4, 0), np.uint8), np.zeros(4, int), {}), "cpu")
    order = np.array([2, 0, 3, 1])
    q = issue.queries(models, table, order)
    packed = torch.arange(18).byte().reshape(6, 3)
    span = slice(1, 4)
    merged = issue.compare(models, q, span, packed, table.shifts, m2=16)
    ids, w = table.observations(torch.tensor(order[span]))
    for j, (arm, model) in enumerate(models.items()):
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        if arm == "joint_m2":
            expected = model(ids, w, refit.unpack(packed[:, :2], table.shifts).float())
        else:
            bits = packed[:, : model.fp_bits // 8].expand(len(ids), -1, -1)
            expected = native(model, *model.spectrum(ids, w), bits)
        torch.testing.assert_close(merged[:, j], expected)


def test_score_tape_requires_digest_width_and_finite_negative_scores(tmp_path):
    path = tmp_path / "tape"
    x = np.arange(12, dtype="<f4").reshape(3, 4)
    x.tofile(path)
    np.testing.assert_array_equal(grade.checked(path, x.shape, data.sha(x)), x)
    with pytest.raises(ValueError, match="malformed"):
        grade.checked(path, (2, 4), data.sha(x))
    with pytest.raises(ValueError, match="invalid"):
        grade.checked(path, x.shape, "bad")
    x[2, 3] = np.nan
    x.tofile(path)
    with pytest.raises(ValueError, match="invalid"):
        grade.checked(path, x.shape, data.sha(x))
