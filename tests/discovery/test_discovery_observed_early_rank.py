from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_early_rank as early
from scripts.discovery import observed_issue


def fixture():
    sid = np.array([1, 3, 4, 5, 7, 8], np.int32)
    ids = np.array(["a", "b", "empty"])
    routes = SimpleNamespace(
        owner=np.array([0, 0, 0, 1]),
        group=np.array([0, 1, 2, 1]),
        visible=np.array([2, 2, 2, 2]),
        probability=np.array([0.25, 0.5, 0.25, 1.0]),
        active=np.ones(4, bool),
    )
    bank = SimpleNamespace(
        ids=ids,
        search=SimpleNamespace(ids=ids, routes=routes),
        selected=routes.active,
        group=np.arange(3),
        off=np.arange(0, 7, 2),
        sid=sid,
        bits=sid,
    )
    layout = observed_issue.Layout(bank)
    z = np.tile(np.array([2, 2, 1, 1, -4, -8, 1, 1], np.float32), (3, 1))
    graph = np.array([0, 0, 0, 0, 0, 8, 0, 0], np.float32)
    public = np.zeros(9, np.float32)
    public[7] = 6
    skeleton = np.arange(9)
    skeleton[3] = 1

    def resolve(sid):
        return skeleton[sid].astype("S14")

    return bank, layout, z, graph, public, 0.75, skeleton, resolve


def test_hold_old_gate_and_refill_repeated_key():
    args = fixture()
    out, audit = early.order(*args, depth=3)
    reference, _ = early.rank.order(*args[:3], *args[6:7], resolve=args[-1], depth=3)
    for name in ("sid", "groups", "positions", "native"):
        np.testing.assert_array_equal(out[name][0], reference[name][1])
    np.testing.assert_array_equal(out["gate"][0], reference["scores"][1])
    assert audit["removed"] > 0
    np.testing.assert_array_equal(out["sid"][:, 2], -1)
    np.testing.assert_array_equal(out["sid"][:, 1], [[4, 5, -1]] * 4)
    assert out["sid"][:, 0, 0].tolist() == [1, 7, 8, 7]
    assert out["sid"][3, 0].tolist() == [7, 8, 1]
    assert out["scores"][0, 0, 0] == out["scores"][3, 0, 2]
    assert np.array_equal(out["scores"][-1], out["gate"][-1])


def test_orthogonal_route_correction_and_padding():
    args = fixture()
    inc = np.array([0.0, 8.0, 0.0, 3.0])
    out, _ = early.order(
        *args, arms=("full", "chem", "noop"), depth=2, adjustment={"chem": inc, "noop": inc * 0}
    )
    assert out["sid"][1, 0].tolist() == [4, 5]
    for field in out.values():
        np.testing.assert_array_equal(field[0], field[-1])
    assert (out["scores"][:, 2] == 0).all()
    np.testing.assert_allclose(out["scores"][1, 1] - out["scores"][0, 1], 3.0)


@pytest.mark.parametrize("change", ["nan", "shape", "overload"])
def test_bad_arms_rejected(change):
    args = fixture()
    extra = {"arms": ("chem",), "adjustment": {"chem": np.zeros(4)}}
    if change == "nan":
        extra["adjustment"]["chem"][2] = np.nan
    elif change == "shape":
        extra["adjustment"]["chem"] = np.zeros(3)
    else:
        extra = {"arms": ("full",), "adjustment": {"full": np.zeros(4)}}
    with pytest.raises(ValueError):
        early.order(*args, **extra)
