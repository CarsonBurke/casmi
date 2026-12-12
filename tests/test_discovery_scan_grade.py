"""No catalogue data or fitted parameters. Ragged covariance and authenticated score ordering."""

import hashlib
import io
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_discovery_isomer_exchange import fixture as exchange_fixture
from test_discovery_isomer_grade_hard import fixture

from casmi import usage
from casmi.inverse import refit, scan_pair
from scripts.discovery import scan_grade as judge
from scripts.discovery import scan_grade_issue as issue
from scripts.discovery import scan_inputs, scan_rows


def tiny_model(arm):
    return scan_pair.ScanPair(arm, ion_width=4, rank=3, width=8, hidden=8, channels=(4, 4, 4, 4))


def bundle():
    return scan_rows.Rows(
        owners=np.array([1, 4, 5, 8], np.uint32),
        owner_offsets=np.array([0, 1, 4, 6, 7], np.int64),
        indptr=np.arange(8, dtype=np.int64),
        indices=np.array([0, 1, 2, 0, 2, 3, 3], np.int32),
        values=np.ones(7, np.float32),
        sha256="synthetic",
    )


def test_membership_and_missing_receiver():
    x = bundle()
    np.testing.assert_array_equal(issue.receiver(x, x.owners, 7), [False, True, True, False])
    with pytest.raises(ValueError, match="axis"):
        issue.receiver(x, x.owners[::-1], 7)
    with pytest.raises(ValueError, match="axis"):
        issue.receiver(x, x.owners, 6)
    x.owner_offsets[1] = 0
    with pytest.raises(ValueError, match="axis"):
        issue.receiver(x, x.owners, 7)


def test_registry_verifies_each_checkpoint_and_order():
    states = {k: tiny_model(k).state_dict() for k in issue.ARMS}

    def restore(state):
        out = io.BytesIO()
        torch.save(state, out)
        raw = out.getvalue()
        return issue.load_models(raw, hashlib.sha256(raw).hexdigest(), "cpu", factory=tiny_model)

    fitted = restore(states)
    assert tuple(fitted) == issue.ARMS
    for name, m in fitted.items():
        assert m.scan_arm == name and m.policy == "catalogue" and not m.training
        assert all(not w.requires_grad for w in m.parameters())
    with pytest.raises(ValueError, match="registry"):
        restore(dict(reversed(list(states.items()))))
    states["paired"]["gain"].fill_(torch.inf)
    with pytest.raises(ValueError, match="encoder"):
        restore(states)
    with pytest.raises(ValueError, match="checkpoint"):
        issue.load_models(b"", "bad", "cpu", factory=tiny_model)


def test_rejects_partial_fit_or_different_sampling():
    role = {"owners": 70902}
    doc = dict(
        binding=role,
        paired={"steps": 1680},
        diagonal={"steps": 1680},
        contract=dict(
            base=dict(model=issue.stream_pair.ENCODER, support=issue.stream_pair.SUPPORT),
            width=2048,
            arms=list(issue.ARMS),
            scans=issue.FIT,
        ),
    )
    issue.check_recipe(doc, role, issue.FIT)
    with pytest.raises(ValueError, match="projection"):
        issue.check_recipe(doc, role, issue.RECEIVER)
    doc["paired"]["steps"] -= 1
    with pytest.raises(ValueError, match="training steps"):
        issue.check_recipe(doc, role, issue.FIT)
    doc["paired"]["steps"] += 1
    doc["contract"]["base"]["support"] = "hard"
    with pytest.raises(ValueError, match="sampling"):
        issue.check_recipe(doc, role, issue.FIT)


@torch.inference_mode()
def test_tile_exactness_and_per_arm_covariance(monkeypatch):
    monkeypatch.setattr(issue.data, "BATCH", 3)
    x = bundle()
    table = SimpleNamespace(
        indices=torch.tensor([[0, 8], [3, 0], [2, 1], [7, 8]]),
        weights=torch.tensor([[0.2, 0], [0.4, 0.5], [0.75, 0.15], [0.5, 0]]),
    )
    table.observations = lambda ids: (table.indices[ids], table.weights[ids])
    rows = scan_inputs.Rows(x, x.owners, "cpu", width=4)
    layout = issue.stream.Layout(np.array([1, 0, 1, 0]), np.array([0, 2, 5]))
    models = {k: tiny_model(k).eval() for k in issue.ARMS}
    models["diagonal"].load_state_dict(models["paired"].state_dict())
    counts = np.diff(x.owner_offsets)
    q = issue.queries(models, table, rows, layout.order, counts)
    with pytest.raises(ValueError, match="order"):
        issue.queries(models, table, rows, np.array([0, 1, 2, 2]), counts)
    torch.testing.assert_close(q[0, [1, 2]], q[1, [1, 2]], atol=2e-5, rtol=2e-5)
    assert not torch.allclose(q[0, [0, 3]], q[1, [0, 3]])
    packed = torch.tensor([[1, 2], [3, 4], [7, 9], [16, 32], [4, 2]], dtype=torch.uint8)

    def read(lo, hi):
        for a, b, span in layout.tiles(lo, hi, block=2):
            yield a, b, span, packed[a:b]

    fake = SimpleNamespace(read=read, read_seconds=0.0)
    scores, times = issue.stream_pair.compare(q, models, fake, layout, [(0, 5)], 10)
    assert times[0]["tiles"] == 3
    bits = refit.unpack(packed, torch.arange(7, -1, -1).byte()).float()
    for j, model in enumerate(models.values()):
        # This expression uses explicit small raw second-moment matrices on each physical owner.
        moments = []
        for a, b in zip(x.owner_offsets[:-1], x.owner_offsets[1:], strict=True):
            scans = torch.eye(4)[x.indices[a:b]]
            second = scans.T @ scans / (b - a)
            if model.scan_arm == "diagonal":
                mean = scans.mean(0)
                second = mean.outer(mean) + torch.diag(scans.var(0, correction=0))
            left, right = model.pair.weight.chunk(2, dim=0)
            moments.append((left @ second @ right.T).flatten())
        base = refit.Inverse.project(model, table.indices, table.weights)
        hid = model.encoder(base + model.gain * model.mix(torch.stack(moments)))
        expected = torch.cat(
            (
                40 * torch.nn.functional.normalize(model.log_odds(hid)),
                24 * torch.nn.functional.normalize(model.query(hid)),
            ),
            dim=1,
        )
        torch.testing.assert_close(q[j], expected[layout.order], rtol=2e-5, atol=2e-5)
        raw = expected @ model.candidate(bits).T
        paid = torch.cat([row[a:b] for row, a, b in zip(raw, layout.starts, layout.ends, strict=True)])
        torch.testing.assert_close(scores[j], paid, rtol=2e-5, atol=2e-5)


def test_atomic_tape_preserves_signed_order(tmp_path, monkeypatch):
    monkeypatch.setattr(issue, "ROOT", tmp_path)
    monkeypatch.setattr(issue, "ISSUE", tmp_path / "issue")
    z = np.arange(10, dtype=np.float32).reshape(2, 5)
    proof = dict(arms=list(issue.ARMS), shape=list(z.shape))
    pin = issue.write(z, dict(binding=proof))
    np.testing.assert_array_equal(issue.stream_pair.open_prices(issue.ISSUE, pin, proof), z)
    with pytest.raises(ValueError, match="wrong price"):
        issue.stream_pair.open_prices(issue.ISSUE, pin, dict(proof, arms=["diagonal", "paired"]))
    (issue.ISSUE / "scores.f32").write_bytes(z[::-1].tobytes())
    with pytest.raises(ValueError, match="changed issued"):
        issue.stream_pair.open_prices(issue.ISSUE, pin, proof)


def test_both_prior_populations_checked_with_expected_tie_credit(monkeypatch):
    c, raw, scores = fixture()
    monkeypatch.setattr(judge.lab, "baseline", lambda c: raw)
    eligible = np.array([True, False, True, False])
    _, report = judge.lab.evaluate(c, scores, issue.ARMS, judge.PAIRS, eligible=eligible)
    ref = deepcopy(report)
    judge.reconcile(report, (ref, report), eligible)
    assert report["cells"]["complement"]["matches"] == 1
    assert report["cells"]["eligible_close"]["owners"] == 2
    assert report["cells"]["eligible_very_close"]["owners"] == 1
    assert report["cells"]["all"]["paired"]["paired - catalogue"]["rr25"]["bootstrap95"] == [0.0, 0.0]
    ref["cells"]["close"]["scores"]["catalogue"]["rr25"] += 1e-9
    with pytest.raises(ValueError, match="control drift"):
        judge.reconcile(report, (report, ref), eligible)


def test_same_winner_assignment_and_joint_credit_are_separate():
    c, obs, score = exchange_fixture()
    p, _ = judge.exchange.roster(c, obs)
    use = p.similarity >= 0.65
    key = np.concatenate([np.arange(i, j) for i, j in zip(c.layout.starts, c.layout.ends, strict=True)])
    additive = np.array([100.0, -30.0, 0.0, 1.0, 0.0])[key]
    assignment = judge.reciprocal(
        c, p, use, dict(catalogue=score, paired=score + additive, diagonal=additive)
    )
    assert assignment["pairs"] == 2 and assignment["components"] == 1
    assert assignment["scores"]["diagonal"]["assigned"] == 0.5
    assert assignment["scores"]["diagonal"]["both"] == 0.0
    assert assignment["scores"]["paired"]["assigned"] == assignment["scores"]["catalogue"]["assigned"]
    assert "bootstrap95" not in assignment["paired"]["paired - catalogue"]["both"]
    bad = score.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        judge.reciprocal(c, p, use, dict(catalogue=score, paired=bad, diagonal=score))
    print(usage.process())
