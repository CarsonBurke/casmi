"""Synthetic CE signs, packed axis and paired judge. No real data or model files."""

import hashlib
import io
import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_discovery_isomer_grade_hard import fixture

from casmi import usage
from scripts.discovery import energy_grade as judge
from scripts.discovery import energy_grade_issue as issue
from scripts.discovery import energy_inputs


def moments():
    return SimpleNamespace(
        owners=np.array([1, 4, 5, 8], np.uint32),
        indptr=np.array([0, 1, 1, 3, 4], np.int64),
        indices=np.array([0, 1, 4095, 10], np.int32),
        values=np.array([0.25, 0.125, -0.25, -0.125], np.float32),
        sign=np.array([-1, -1, 1, 1], np.float32),
    )


@pytest.mark.parametrize("fault", ["owners", "sign", "indptr", "zero", "column"])
def test_receiver_guard_and_zero_rows(fault):
    m = moments()
    owners = m.owners.copy()
    np.testing.assert_array_equal(issue.receiver(m, owners), [True, False, True, True])
    if fault == "owners":
        owners[0] += 1
    if fault == "sign":
        m.sign[1] = 0
    if fault == "indptr":
        m.indptr[-2] = 6
    if fault == "zero":
        m.values[3] = 0
    if fault == "column":
        m.indices[1] = 4096
    with pytest.raises(ValueError, match="projection"):
        issue.receiver(m, owners)


def test_issued_model_registry_and_weights(monkeypatch):
    real = issue.isomer.Isomer

    def small(policy, *, width):
        assert width == 69632
        return real(policy, width=12, hidden=8, channels=(4, 4, 4, 4), heads=2)

    monkeypatch.setattr(issue.isomer, "Isomer", small)
    original = {k: small("catalogue", width=69632).state_dict() for k in issue.ARMS}

    def read(payload):
        raw = io.BytesIO()
        torch.save(payload, raw)
        blob = raw.getvalue()
        return issue.load_models(blob, hashlib.sha256(blob).hexdigest(), "cpu")

    loaded = read(original)
    assert tuple(loaded) == issue.ARMS and all(
        not m.training and m.policy == "catalogue" for m in loaded.values()
    )
    with pytest.raises(ValueError, match="registry"):
        read(dict(reversed(list(original.items()))))
    original["aligned"]["prior"][0] = torch.nan
    with pytest.raises(ValueError, match="encoder parameters"):
        read(original)
    with pytest.raises(ValueError, match="changed checkpoint"):
        issue.load_models(b"stale", "bad", "cpu")


@torch.inference_mode()
def test_ragged_sign_orientation_and_tiled_two_model_equivalence():
    m = moments()
    table = SimpleNamespace(
        indices=torch.tensor([[1, 65536], [1, 65536], [2, 1], [3, 65536]], dtype=torch.int32),
        weights=torch.tensor([[0.5, 0], [0.5, 0], [0.5, 1], [1.0, 0]]),
    )
    models = {
        k: issue.isomer.Isomer(
            "catalogue", width=issue.WIDTH, hidden=8, channels=(4, 4, 4, 4), heads=2
        ).eval()
        for k in issue.ARMS
    }
    layout = issue.stream.Layout(np.array([1, 0, 1, 0]), np.array([0, 2, 5]))
    q = issue.queries(models, table, m, m.owners, layout.order, adapter=energy_inputs.observations)
    packed = torch.tensor([[1, 2], [3, 4], [7, 9], [16, 32], [4, 2]], dtype=torch.uint8)

    def read(lo, hi):
        for a, b, span in layout.tiles(lo, hi, block=2):
            yield a, b, span, packed[a:b]

    fake = SimpleNamespace(read=read, read_seconds=0.0)
    scores, times = issue.compare(q, models, fake, layout, [(0, 5)], 10)
    assert times[0]["tiles"] == 3
    bits = issue.refit.unpack(packed, torch.arange(7, -1, -1).byte()).float()
    for j, model in enumerate(models.values()):
        manual = torch.zeros((4, issue.WIDTH))
        manual[0, 1] = manual[1, 1] = 0.5
        manual[2, 2], manual[2, 1], manual[3, 3] = 0.5, 1.0, 1.0
        manual[0, 65536] = 0.25 if j == 0 else -0.25
        manual[2, 65537], manual[2, -1], manual[3, 65546] = 0.125, -0.25, -0.125
        reference = model.spectrum(torch.arange(issue.WIDTH).expand(4, -1), manual)[0]
        torch.testing.assert_close(q[j], reference[layout.order], atol=1e-5, rtol=1e-5)
        raw = reference @ model.candidate(bits).T
        expected = torch.cat([row[a:b] for row, a, b in zip(raw, layout.starts, layout.ends, strict=True)])
        torch.testing.assert_close(scores[j], expected, atol=1e-5, rtol=1e-5)


def test_tape_binding_fails_for_reversed_order_and_changed_scores(tmp_path):
    path = tmp_path / "scores.f32"
    z = np.arange(10, dtype=np.float32).reshape(2, -1)
    path.write_bytes(z.tobytes())
    proof = dict(arms=list(issue.ARMS), shape=list(z.shape))
    raw = json.dumps(dict(binding=proof, sha256=issue.data.sha(z))).encode()
    (tmp_path / "scores.json").write_bytes(raw)
    pin = hashlib.sha256(raw).hexdigest()
    np.testing.assert_array_equal(issue.open_prices(tmp_path, pin, proof), z)
    with pytest.raises(ValueError, match="wrong price"):
        issue.open_prices(tmp_path, pin, dict(proof, arms=list(reversed(issue.ARMS))))
    path.write_bytes(z[::-1].tobytes())
    with pytest.raises(ValueError, match="changed issued"):
        issue.open_prices(tmp_path, pin, proof)


def test_reference_reconciliation_with_misses_and_ties(monkeypatch):
    c, raw, scores = fixture()
    monkeypatch.setattr(judge.lab, "baseline", lambda c: raw)
    eligible = np.array([True, False, True, False])
    _, report = judge.lab.evaluate(c, scores, issue.ARMS, judge.PAIRS, eligible=eligible)
    ref = deepcopy(report)
    judge.reconcile(report, ref, eligible)
    assert report["cells"]["complement"]["matches"] == 1
    assert report["cells"]["eligible_close"]["owners"] == 2
    assert report["cells"]["eligible_very_close"]["owners"] == 1
    assert report["cells"]["eligible"]["paired"]["aligned - catalogue"]["rr25"]["bootstrap95"] == [0.0, 0.0]
    ref["cells"]["very_close"]["scores"]["catalogue"]["rr25"] += 1e-9
    with pytest.raises(ValueError, match="reference drift"):
        judge.reconcile(report, ref, eligible)
    print(usage.process())


def test_training_contract_rejects_hard_sampling_and_partial_fit():
    binding = dict(pairs="fixture", n=70902)
    doc = dict(
        binding=binding,
        contract=dict(
            base=dict(support=issue.SUPPORT, model=issue.ENCODER),
            width=69632,
            arms=["aligned", "flipped"],
        ),
        aligned=dict(steps=1680),
        flipped=dict(steps=1680),
    )
    issue.check_recipe(doc, binding)
    with pytest.raises(ValueError, match="physical binding"):
        issue.check_recipe(doc, dict(binding, n=70901))
    doc["flipped"]["steps"] -= 1
    with pytest.raises(ValueError, match="training steps"):
        issue.check_recipe(doc, binding)
    doc["flipped"]["steps"] += 1
    doc["contract"]["base"]["support"] = "hard"
    with pytest.raises(ValueError, match="sampling"):
        issue.check_recipe(doc, binding)
