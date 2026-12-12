import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_product_event as raw


def trial(**attrs):
    values = dict(
        ARMS=("conditional", "quality", "cross"),
        PRIMARY=("conditional", "quality"),
        COMPARISONS=(("conditional", "quality"), ("conditional", "cross")),
        event_axes=True,
    )
    return SimpleNamespace(**(values | attrs))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(ARMS=("conditional", "quality", "quality")),
        dict(ARMS=("conditional", "quality")),
        dict(ARMS=("conditional", "quality", "cross", "cross_joint")),
        dict(COMPARISONS=(("conditional", "quality"), ("quality", "conditional"))),
        dict(PRIMARY=("quality", "cross")),
        dict(event_axes=False),
    ],
)
def test_require_raw_physical_deltas_and_registered_comparisons(kwargs):
    raw.validate(trial())
    with pytest.raises(ValueError):
        raw.validate(trial(**kwargs))


def test_products_only_projection_and_bounded_shard_reads(monkeypatch):
    roles = raw.event.ROLES
    calls = []

    def reader(pin):
        calls.append(pin)
        return dict.fromkeys(roles, pin), {}

    monkeypatch.setattr(raw.resolve.ext, "load", reader)
    monkeypatch.setattr(raw.resolve.products, "load", reader)
    monkeypatch.setattr(raw, "project", lambda *args: args)
    source = {"reports": {r: {"owners": r} for r in roles}}
    out = list(raw.inputs({r: "menu_" + r for r in roles}, source))
    assert calls == [raw.resolve.products.EXTENDED, raw.resolve.PIN]
    assert out == [(r, (r, "menu_" + r, r, *calls)) for r in roles]
    with pytest.raises(ValueError, match="unsupported"):
        # Direct call through the original API is checked independently of the iterator.
        monkeypatch.undo()
        raw.project("test", None, None, None, None)


def test_full_publication_required_before_any_read(tmp_path, monkeypatch):
    run = trial(root=tmp_path)
    monkeypatch.setattr(raw, "proof", lambda run, fit: {"policy": "products", "fit": fit})
    root = tmp_path / "issue"
    root.mkdir()
    reports = {}
    for role in raw.event.ROLES:
        path = root / (role + ".npy")
        x = np.zeros((len(run.ARMS), 1, 128), np.float32)
        np.save(path, x)
        reports[role] = dict(shape=list(x.shape), bytes=path.stat().st_size, sha256=raw.data.digest(path))
    receipt = root / "receipt.json"
    receipt.write_text(json.dumps(dict(binding=raw.proof(run, "fit"), reports=reports)))
    pin = raw.data.digest(receipt)
    values, _ = raw.load(run, "fit", pin)
    assert not values["history"]["products"].flags.writeable
    with pytest.raises(ValueError, match="lineage"):
        raw.load(run, "changed", pin)
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="changed"):
        raw.load(run, "fit", pin)
    path.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        raw.load(run, "fit", pin)
