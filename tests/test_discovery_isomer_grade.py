"""Numerical proofs of the matched catalogue evaluator."""

import numpy as np
import pytest

from scripts.discovery import isomer_grade_control as judge
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import refit_model_catalogue_near as old


def test_exact_sparse_rivals():
    layout = stream.Layout(np.array([1, 0, 1, 1]), np.array([0, 5, 8]))
    scores = np.array(
        [
            [0.2, 0.2, 0.1, 0, 1, 3, 3, -1, 1, 1, 1, 2, 3, 4],
            [0.3, 0.4, 0.1, 0.0, 0.99999999, 3, 3, -1, 1, 1, 1, 2, 3, 4],
        ],
        np.float32,
    )
    answers = np.array([5, 1, 5, -1])
    sims = [np.array([0, 0.8, 0.8]), np.array([0.77, 0, 0.68, 0.65, 0.64]), np.array([0, 0.99, 1])]
    edges = judge.Edges(
        np.array([0.8, 0.77, 1.0, -1]),
        np.array([0, 0, 1, 1, 1, 2, 2]),
        np.array([1, 2, 3, 5, 6, 9, 10]),
        np.array([0.8, 0.8, 0.77, 0.68, 0.65, 0.99, 1.0]),
    )
    wins, counts = judge.rivals(layout, answers, scores, edges)
    for i, v in enumerate(sims):
        row = scores[:, layout.scores[i] : layout.scores[i + 1]]
        win, _, _, parts, _ = old.compare(row, answers[i] - layout.starts[i], v)
        np.testing.assert_array_equal(win, wins[i])
        np.testing.assert_array_equal(parts, counts[i])
    assert not wins[-1].any() and not counts[-1].any()


@pytest.mark.parametrize("slot", [0, 2, 6, -1])
def test_forbid_self_wrong_owner_and_duplicates(slot):
    layout = stream.Layout(np.array([0, 0]), np.array([0, 3]))
    edges = judge.Edges(np.ones(2), np.array([0, 0, 1]), np.array([slot, 2, 4]), np.ones(3))
    with pytest.raises(ValueError, match="coordinates"):
        judge.rivals(layout, np.zeros(2, dtype=int), np.ones((2, 6)), edges)


def test_reject_rebound_digest(tmp_path):
    path = tmp_path / "receipt.json"
    path.write_bytes(b'{"ok":true}')
    good = judge.data.digest(path)
    assert judge.entry(path, good)["ok"]
    path.write_bytes(b'{"ok":false}')
    with pytest.raises(ValueError, match="unexpected"):
        judge.entry(path, good)


def _fixture():
    from types import SimpleNamespace

    from scripts.discovery import refit_model_catalogue_grade as rank

    bank = SimpleNamespace(
        group=np.array([0, 1, 0, 0, 1]), off=np.array([0, 3, 6]), rep_start=np.array([18, 33])
    )
    layout = stream.Layout(bank.group, bank.off)
    answers = np.array([0, 3, 1, -1, -1])
    keys = np.array(list("abcde"))
    scores = np.array([np.tile([1.0, 0.0, 0.25], 5), np.tile([1.0, 1.0, 0.0], 5)], np.float32)
    edges = judge.Edges(
        np.array([0.8, 0.7, 1.0, -1.0, -1.0]),
        np.array([0, 1, 2]),
        np.array([1, 5, 6]),
        np.array([0.8, 0.7, 1.0]),
    )
    pair, local = judge.rivals(layout, answers, scores, edges)
    counts, order, null = rank.rank(bank, layout, scores, answers, keys)
    control = judge.Control(
        bank, layout, answers, keys, np.array([0, 0, 1, 2, 2]), counts, null, edges, pair, local
    )
    return control, scores, order


def test_three_arm_odd_tail_and_uniform_zeros():
    from scripts.discovery import isomer_grade as grade

    control, scores, order = _fixture()
    three = scores[[0, 1, 0]]
    actual, report = grade.evaluate(
        control, three, ("a", "b", "c"), pairs=(("a", "bits"), ("b", "joint"), ("c", "a"))
    )
    np.testing.assert_array_equal(actual, order[[0, 1, 0]])
    for cell in report["cells"].values():
        for row in cell["paired"].values():
            assert all(
                d["delta"] == 0 and d.get("bootstrap95", [0.0, 0.0]) == [0.0, 0.0] for d in row.values()
            )
    assert report["cells"]["all"]["matches"] == 3
    np.testing.assert_allclose(report["cells"]["all"]["scores"]["a"]["rr25"], (2 + 1 / 3) / 5)
    assert report["cells"]["very_close"]["owners"] == 2
    assert report["cells"]["close"]["owners"] == 3
    with pytest.raises(ValueError, match="comparison"):
        grade.evaluate(control, three, ("a", "b", "c"), pairs=(("a", "a"),))
    three[0, 1] = np.nan
    with pytest.raises(ValueError, match="support"):
        grade.evaluate(control, three, ("a", "b", "c"), pairs=(("a", "joint"),))


def test_constant_and_repeated_cluster_resampling():
    from scripts.discovery import isomer_grade as grade

    family = np.array([8, 8, 8, 7])
    values = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 4.0]])
    band = grade.bootstrap(family, values)
    np.testing.assert_allclose(band, [[1.0, 1.0], [2.0, 4.0]])


def _models():
    from casmi.inverse import isomer

    return {
        a: isomer.Isomer(a, width=19, hidden=8, channels=(4, 4, 4, 4), heads=2).eval() for a in isomer.ARMS
    }


def test_stream_unpacked_arms_match_whole_formula():
    from types import SimpleNamespace

    import torch

    from scripts.discovery import isomer_grade_issue as issue
    from scripts.discovery import refit_model_data as data

    control, _, _ = _fixture()
    models = _models()
    n = len(control.keys)
    spectra = SimpleNamespace(
        owners=np.arange(n),
        indptr=np.arange(n + 1),
        indices=np.arange(n),
        values=np.ones(n, dtype="f4"),
        width=19,
    )
    bits = np.arange(1, 13, dtype=np.uint8).reshape(6, 2)
    bank = control.bank
    layout = control.layout
    table = data.Device(data.Inputs(spectra, np.empty((n, 0), np.uint8), bank.group, {}), "cpu")
    with torch.inference_mode():
        q = issue.queries(models, table, layout.order)
        scores = torch.full((2, layout.scores[-1]), torch.nan)
        for lo, hi, span in layout.tiles(0, len(bits), block=2, queries=3):
            block = issue.compare(q[:, span], models, torch.tensor(bits[lo:hi]), table.shifts)
            layout.store(scores, block, lo, hi, span)
        ids, w = table.observations(slice(None))
        for j, model in enumerate(models.values()):
            dense = model(ids, w, torch.tensor(np.unpackbits(bits, axis=1)).float())
            for i, g in enumerate(bank.group):
                ref = dense[i, bank.off[g] : bank.off[g + 1]]
                torch.testing.assert_close(scores[j, layout.scores[i] : layout.scores[i + 1]], ref)


def test_reject_wrong_frozen_models(monkeypatch):
    import hashlib
    import io
    from functools import partial

    import torch

    from scripts.discovery import isomer_grade_issue as issue

    state = {name: m.state_dict() for name, m in _models().items()}
    fake = partial(issue.isomer.Isomer, width=19, hidden=8, channels=(4, 4, 4, 4), heads=2)
    monkeypatch.setattr(issue.isomer, "Isomer", fake)

    def payload(values):
        buf = io.BytesIO()
        torch.save(values, buf)
        return buf.getvalue(), hashlib.sha256(buf.getvalue()).hexdigest(), "cpu"

    x, pin, device = payload(state)
    with pytest.raises(ValueError, match="model bytes"):
        issue.models_from_bytes(x + b"X", pin, device)
    actual = issue.models_from_bytes(x, pin, device)
    assert tuple(actual) == issue.ARMS
    assert not any(m.training or next(m.parameters()).requires_grad for m in actual.values())
    with pytest.raises(ValueError, match="unexpected models"):
        issue.models_from_bytes(*payload(dict(reversed(list(state.items())))))
    state["contrast"]["prior"][0] = float("nan")
    with pytest.raises(ValueError, match="checkpoint"):
        issue.models_from_bytes(*payload(state))


def test_score_tape_rejects_substitution(tmp_path, monkeypatch):
    from scripts.discovery import isomer_grade_issue as issue

    root = tmp_path / "issued"
    monkeypatch.setattr(issue, "ROOT", root)
    monkeypatch.setattr(issue.stream, "open_bank", lambda pin: (None, None))
    monkeypatch.setattr(issue, "binding", lambda fit, bank, layout: dict(fit=fit, shape=[2, 6]))
    scores = np.arange(12, dtype=np.float32).reshape(2, 6)
    pin = issue.write(scores, {"binding": dict(fit="first", shape=[2, 6])})
    np.testing.assert_array_equal(issue.tape(pin, "first"), scores)
    with pytest.raises(ValueError, match="issuer"):
        issue.tape(pin, "second")
    scores[1, 2] += 1.0
    scores.tofile(root / "scores.f32")
    with pytest.raises(ValueError, match="payload"):
        issue.tape(pin, "first")
