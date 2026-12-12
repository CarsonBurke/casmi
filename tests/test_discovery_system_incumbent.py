"""The combiner receives the signed Direct scores in one verified order."""

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.discovery import system_incumbent as incumbent


@pytest.fixture
def packet(monkeypatch, tmp_path):
    prior = incumbent.prior
    observed = incumbent.observations
    ids = pl.Series("uid", ["query-0", "query-1"])
    keys = np.array(["A" * 14, "X" * 14, "B" * 14, "B" * 14])
    c = SimpleNamespace(owner=np.array([0, 0, 0, 1]), retain=np.array([True, False, True, True]))
    owner = c.owner[c.retain]
    tab = pl.DataFrame({"uid": ids.gather(owner), "mk": keys[c.retain]})
    raw = io.BytesIO()
    slots = observed.slot_hash(tab["uid"], tab["mk"])
    np.savez(raw, slots=slots)
    target = tmp_path / "choice_observations.npz"
    target.write_bytes(raw.getvalue())
    sha = prior.sha(raw.getvalue())
    meta = dict(
        owners=prior.sha("\n".join(ids).encode()),
        slots=slots,
        observations=sha,
        sources={observed.__name__: prior.sha(Path(observed.__file__).read_bytes())},
    )
    data = dict(
        start=np.array([0, 2]),
        owner=owner,
        direct=np.array([-0.2, 0.8, 0.01]),
        direct_library=np.array([0.2, 0.5, 0.01]),
        generated=np.array([True, False, False]),
        channel=np.array([2, 1, 0], np.uint8),
        unused=np.arange(3),
    )
    for value in data.values():
        value.setflags(write=False)

    def signed(pin):
        assert pin == incumbent.PRIOR
        return meta, data

    monkeypatch.setattr(prior, "OWNERS", 2)
    monkeypatch.setattr(prior, "SLOTS", 3)
    monkeypatch.setattr(prior, "OBSERVATIONS", sha)
    monkeypatch.setattr(prior, "load_with_receipt", signed)
    monkeypatch.setattr(observed, "TARGET", target)
    monkeypatch.setattr(observed, "inputs", lambda: (ids, c, keys, tab, None))
    return meta, keys, c, target


def test_authoritative_axes_and_controls(packet):
    result = incumbent.load()
    assert set(result) == {"uid", "mk", "start", "direct", "direct_library", "generated", "channel"}
    assert result["uid"].dtype.kind == result["mk"].dtype.kind == "U"
    assert all(not a.flags.writeable for a in result.values())
    np.testing.assert_array_equal(result["uid"], ["query-0", "query-1"])
    np.testing.assert_array_equal(result["mk"], ["A" * 14, "B" * 14, "B" * 14])
    np.testing.assert_array_equal(result["start"], [0, 2])
    np.testing.assert_array_equal(result["direct"], [-0.2, 0.8, 0.01])
    np.testing.assert_array_equal(result["direct_library"], [0.2, 0.5, 0.01])
    np.testing.assert_array_equal(result["generated"], [True, False, False])
    np.testing.assert_array_equal(result["channel"], [2, 1, 0])


@pytest.mark.parametrize(
    "change,expected",
    [
        ("key", "Direct keys"),
        ("owner", "query axis"),
        ("uid", "query axis"),
        ("slot", "observation slots"),
        ("bytes", "changed observations"),
    ],
)
def test_axis_change_rejected(packet, change, expected):
    meta, keys, c, target = packet
    if change == "key":
        keys[0], keys[2] = keys[2], keys[0]
    elif change == "owner":
        c.owner[2] = 1
    elif change == "uid":
        meta["owners"] = "changed"
    elif change == "slot":
        meta["slots"] = "changed"
    else:
        target.write_bytes(target.read_bytes() + b"x")
    with pytest.raises(ValueError, match=expected):
        incumbent.load()
