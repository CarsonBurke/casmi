import json

import numpy as np
import pytest

from scripts.v35 import hold
from scripts.v35 import hold_judge as judge


def test_anonymous_reader_and_both_restore_orders(monkeypatch):
    n = 29448
    start = np.arange(0, n + 1, 4)
    g = np.zeros((n, 4), np.float32)
    g[:, 0] = np.arange(n)
    data = dict(start=start, ion_off=np.arange(n + 1), obs=np.zeros((n, 16), np.float32))
    data["global"] = g
    monkeypatch.setattr(hold, "_source", lambda mode, sha: data)
    monkeypatch.setattr(hold, "_start", lambda: start)
    for second in (False, True):
        out = hold.held(second)
        assert set(out) == {"start", "ion_off", "global", "obs"}
        assert all(a.flags.c_contiguous and a.flags.writeable for a in out.values())
        pred = out["global"][:, 0]
        assert not np.array_equal(pred, g[:, 0])
        np.testing.assert_array_equal(hold.restore(pred.astype(float), second), g[:, 0])
        with pytest.raises(ValueError, match="float64"):
            hold.restore(pred, second)
        out["global"][:] = -1
        assert g.min() >= 0
    with pytest.raises(ValueError, match="digest"):
        hold.held(grid_sha="different")


def test_missing_and_invalid_arms_do_not_publish(monkeypatch, tmp_path):
    monkeypatch.setattr(hold, "ROOT", tmp_path / "out")
    monkeypatch.setattr(hold, "TAPE", hold.ROOT / "scores.npz")
    monkeypatch.setattr(hold, "RECEIPT", hold.ROOT / "receipt.json")
    monkeypatch.setattr(hold, "FIT", tmp_path / "receipt.json")
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"fit")
    meta = dict(
        schema="casmi.v35.fit.v1",
        arms=hold.ARMS,
        role="fit",
        allow_promotion=False,
        weights=hold.digest(weights),
    )
    hold.FIT.write_text(json.dumps(meta))
    sha = hold.digest(hold.FIT)
    values = {k: np.arange(29448, dtype=float) for k in hold.ARMS}
    with pytest.raises(ValueError, match="unexpected arm"):
        hold.issue(dict(values, wrong=values["full"]), sha)
    values["full"][2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        hold.issue(values, sha)
    assert not hold.ROOT.exists()
    values["full"][2] = 2.0
    out = hold.issue(values, sha)
    assert hold.digest(hold.RECEIPT) == out
    recovered, _ = judge.load(hold.ROOT, out)
    np.testing.assert_array_equal(recovered["full"], values["full"])
    with pytest.raises(ValueError, match="already"):
        hold.issue(values, sha)


def test_ordered_control_to_neural_error_routes_and_ties():
    a = np.array([2.0, 1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 1.0, 0.0])
    b = np.array([2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 0.0])
    start = np.arange(0, 13, 3)
    group = np.ones(4, bool)
    result = judge.summarize(
        start, np.zeros(4), start[:-1], start[:-1] + 1, dict(nom_complete=a, full=b), dict(all=group)
    )["all"]
    delta = result["full_minus"]["nom_complete"]
    np.testing.assert_array_equal(
        delta["transitions"], [[1, 0, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0]]
    )
    assert delta["rescue"] == 1.5 and delta["damage"] == 0.0
    assert result["scores"]["full"]["top1"] == 0.625
    assert judge.drift(start, start[:-1], start[:-1] + 1, a, b)["winner_changed"] == 3
