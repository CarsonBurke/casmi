"""Union alignment and exact native arithmetic under intersecting sparse inventories."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import isomer
from scripts.discovery import deployment_inverse_issue as issue
from scripts.discovery import deployment_inverse_layout as routing
from scripts.discovery import observed_bank, observed_issue


def bank(slots):
    slots = np.asarray(slots, dtype=np.int32)
    ids = np.array(["a", "b", "empty"])
    routes = SimpleNamespace(
        owner=np.array([0, 1]),
        group=np.array([1, 1]),
        visible=np.repeat(len(slots), 2),
        active=np.ones(2, dtype=bool),
    )
    index = SimpleNamespace(file="bank", rows=100, sha256="x")
    return SimpleNamespace(
        ids=ids,
        search=SimpleNamespace(ids=ids, routes=routes),
        selected=routes.active,
        group=np.array([1]),
        off=np.array([0, len(slots)]),
        sid=slots * 3 + 7,
        bits=observed_bank.Packed(index, slots, False),
    )


def fixture():
    return dict(history=bank(range(12)), prospective=bank([0, 2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17]))


def model():
    # Keep every SiLU row SIMD aligned like 1024-wide production. A width-8
    # CPU fixture straddles scalar and vector tails when a row changes slots.
    return isomer.Isomer("catalogue", width=8, hidden=32, channels=(4, 4, 4, 4)).eval()


@pytest.mark.parametrize("block", [1, 3, 6])
@pytest.mark.parametrize("profile", [False, True])
@torch.inference_mode()
def test_two_arms_restore_each_sparse_axis(block, profile):
    banks = fixture()
    m = model()
    q = torch.randn(3, 48)
    queries = q, (q if profile else torch.randn_like(q))
    models = m, (deepcopy(m) if profile else model())
    layouts = {role: observed_issue.Layout(b) for role, b in banks.items()}
    u = routing.union(*banks.values())
    np.testing.assert_array_equal(u.row, np.arange(18))
    tasks = routing.schedule(u.row, {r: b.bits.row for r, b in banks.items()}, block)
    out = {
        r: issue.Receiver(layout.tiles(0, layout.rows, block=block), 24, queries, models, tile=block, width=2)
        for r, layout in layouts.items()
    }
    packed = torch.arange(36, dtype=torch.uint8).reshape(-1, 2)
    shifts = torch.arange(7, -1, -1).byte()
    scratch = torch.empty((2, block, 48))
    for ix, parts in enumerate(tasks):
        x = packed[ix * block : (ix + 1) * block]
        code = issue.project(models, x, shifts, scratch)
        for part in parts:
            out[part.role].push(part, code, x, profile=profile)
    for role, receiver in out.items():
        expected = []
        for query, net in zip(queries, models, strict=True):
            ref = packed[banks[role].bits.row]
            local = torch.cat(
                [observed_issue._projection(query[:2], net, x, shifts, True) for x in ref.split(block)], dim=2
            )
            expected.append(torch.cat(list(local), dim=1))
        assert torch.equal(receiver.z, torch.stack(expected))
        assert receiver.finish(expected[0].numpy(), profile=profile)["positions"] == 24
        if profile:
            with pytest.raises(ValueError, match="control price changed"):
                receiver.finish((expected[0] + 1).numpy(), profile=True)


@pytest.mark.parametrize("corruption", ["alias", "order", "index", "missing"])
def test_bad_physical_sources(corruption):
    a, b = fixture().values()
    if corruption == "alias":
        b.sid[2] += 1
    elif corruption == "order":
        b.bits.row[-2] = b.bits.row[-1]
    elif corruption == "index":
        a.bits.index.sha256 = "y"
    else:
        b.sid = b.sid[1:]
    with pytest.raises(ValueError):
        routing.union(a, b)


def test_coverage_and_fixed_policy():
    sources = {r: (b, observed_issue.Layout(b), None) for r, b in fixture().items()}
    stream = routing.prepare(sources)
    assert stream.proof["rows"] == 18 and stream.proof["shared"] == 6
    assert issue.windows(stream, profile=True) == [(0, 18)]
    with pytest.raises(ValueError, match="unaligned"):
        stream.tiles(1, 18)
    with pytest.raises(ValueError, match="unauthorized"):
        issue.load("other", None, None)
    with pytest.raises(ValueError, match="unauthorized"):
        routing.inputs("other")


def test_receiver_rejects_reordered_roles():
    plan = observed_issue.Layout(fixture()["history"]).tiles(0, 12)
    receiver = issue.Receiver(plan, 24, (torch.zeros(3, 48),), (model(),), tile=12, width=2)
    with pytest.raises(ValueError, match="missing opening"):
        receiver.push(routing.Copy("history", 0, 0, 1, 1), None, None, profile=False)
    with pytest.raises(ValueError, match="no complete"):
        receiver.finish(None, profile=False)


def test_atomic_release_and_malformed_prices(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(routing, "EXPECTED", {r: (1, 3, 3) for r in issue.ROLES})
    root = Path("issue")
    z = {r: torch.arange(18, dtype=torch.float32).reshape(2, 3, 3) for r in issue.ROLES}
    pin = issue.publish(root, z, dict(profile=False))
    doc = issue.read_receipt(root / "receipt.json", pin)
    proof = doc["files"]["history"]
    np.testing.assert_array_equal(issue._prices(root, "history", proof, 3), z["history"])
    with pytest.raises(ValueError):
        issue.publish(root, z, dict(profile=False))
    path = root / "history.f32"
    path.chmod(0o600)
    with pytest.raises(ValueError, match="writable"):
        issue._prices(root, "history", proof, 3)
    path.write_bytes(bytes(path.stat().st_size))
    path.chmod(0o400)
    with pytest.raises(ValueError, match="altered prices"):
        issue._prices(root, "history", proof, 3)


def test_loader_preserves_control_requires_prod_ancestry_and_bound_axis(tmp_path, monkeypatch):
    from scripts.discovery import deployment_inverse_restore as fit

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(issue, "ROOT", Path("issue"))
    monkeypatch.setattr(routing, "EXPECTED", {r: (1, 3, 3) for r in issue.ROLES})
    axes = {r: {"role": r, "hash": "known"} for r in issue.ROLES}
    control = np.zeros((3, 3), dtype=np.float32)
    monkeypatch.setattr(routing, "inputs", lambda role: (role, "layout", control))
    monkeypatch.setattr(observed_issue, "binding", lambda role, bank, layout: axes[role])
    policy = {"deployment_only": True, "allow_promotion": False, "allow_evaluation": False}
    monkeypatch.setattr(fit, "verify", lambda pin: {"contract": policy})
    weights = "a" * 64
    report = dict(
        profile=False,
        contract=issue._contract(weights),
        axes=axes,
        stream=dict(rows=issue.COUNT, packed=issue.UNION),
        checks={r: dict(positions=3, verified=1) for r in issue.ROLES},
    )
    z = {
        r: torch.arange(18, dtype=torch.float32).reshape(2, 3, 3) + 18 * i for i, r in enumerate(issue.ROLES)
    }
    pin = issue.publish(issue.ROOT, z, report)
    for role in issue.ROLES:
        bank, layout, prices, doc = issue.load(role, weights, pin)
        assert (bank, layout) == (role, "layout")
        assert doc["contract"] == report["contract"]
        assert prices["structure"] is control
        for i, arm in enumerate(issue.ARMS):
            assert not prices[arm].flags.writeable
            np.testing.assert_array_equal(prices[arm], z[role][i])
    with pytest.raises(ValueError, match="untrusted diagnostic"):
        issue.load("history", "b" * 64, pin)
    with pytest.raises(ValueError, match="untrusted receipt"):
        issue.load("history", weights, pin[:-1])
    policy["allow_promotion"] = True
    with pytest.raises(ValueError, match="wrong ancestry"):
        issue.load("history", weights, pin)
    policy["allow_promotion"] = False
    axes["history"]["hash"] = "different"
    with pytest.raises(ValueError, match="misaligned"):
        issue.load("history", weights, pin)


def test_fit_restore_exact_receipt_identity(tmp_path, monkeypatch):
    from scripts.discovery import deployment_inverse_restore as restore

    monkeypatch.chdir(tmp_path)
    root = Path("fit")
    root.mkdir()
    path = root / "receipt.json"
    path.write_bytes(b"x" * (restore.RECEIPT_BYTES - 1))
    for arm in restore.ARMS:
        (root / f"{arm}.pt").touch()
    monkeypatch.setattr(restore, "ROOT", root)
    with pytest.raises(ValueError, match="wrong production"):
        restore.verify("0" * 64)
    with pytest.raises(ValueError, match="wrong projection size"):
        restore.verify(restore.PIN)
    path.write_bytes(b"x" * restore.RECEIPT_BYTES)
    with pytest.raises(ValueError, match="changed fit projection"):
        restore.verify(restore.PIN)
