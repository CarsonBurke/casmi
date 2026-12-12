"""The order audit must preserve the compact gradient path, support and controls."""

from dataclasses import replace

import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from scripts.v33 import profile_grad_order as audit


@pytest.mark.parametrize("policy", ["N", "D", "S", "R"])
def test_order_only_changes_the_intended_reductions(policy, monkeypatch):
    live = audit.p.live
    original = live._sum_rows
    stable_calls = []

    def traced(values, index, size, stable, **kwargs):
        stable_calls.append(stable)
        return original(values, index, size, stable, **kwargs)

    monkeypatch.setattr(live, "_sum_rows", traced)
    x = torch.tensor([5.0, 1.0, 8.0, 2.0], requires_grad=True)
    idx = torch.tensor([1, 0, 1, 0])
    with audit._order(policy, False):
        with torch.no_grad():
            first = live._sum_rows(x, idx, 3, False)
        second = live._sum_rows(x, idx, 3, False)
        second.backward(torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(first, second) and first.tolist() == [3.0, 13.0, 0.0]
    assert x.grad.tolist() == [2.0, 1.0, 2.0, 1.0]
    assert stable_calls == [policy != "N", policy in ("S", "R")]
    assert live._sum_rows is traced


def test_repeated_graph_and_independent_graph_compact_controls(toy_world, monkeypatch):
    model = _make_joint_model(len(toy_world["adducts"]), k_grad=2, dropout=0.1)
    fwd = model.forward_model
    fwd.cfg = replace(fwd.cfg, checkpoint_energies=True, checkpoint_cascade=True)
    cfg = model.joint_cfg
    bags, spectra = toy_world["bags"][:1], toy_world["packed"]
    pack = audit.p.prepack_joint_batch_host(
        bags,
        toy_world["ms"],
        spectra,
        cfg,
        model.pairformer.cfg,
        training=True,
        batch_seed=110,
    )
    events = []
    previous = audit.functorch_config.donated_buffer

    def record(event, **fields):
        assert not audit.functorch_config.donated_buffer
        events.append((event, fields))

    monkeypatch.setattr(audit.p, "_emit", record)
    case = (2, spectra, bags, pack)
    assert audit.profile(model, case, torch.device("cpu"))
    assert audit.functorch_config.donated_buffer == previous
    assert events[0][0] == "duplicate"
    replay = events[0][1]
    assert replay["max_abs"] == 0 and replay["cosine"]["all"] == pytest.approx(1.0)
    assert {r["phase"] for r in replay["reductions"]} == {"gradient", "discovery"}
    assert all(r["ordered_max"] == r["native_max"] == 0 for r in replay["reductions"])
    assert [row["pair"] for _, row in events[1:]] == ["N/N", "S/N", "R/S", "S/S"]
    assert all(not any(row["changed"].values()) for _, row in events[1:])
    assert all(v.grad is None for v in model.parameters())
    assert model.joint_cfg is cfg
    invalid = replace(cfg, matched_k_grad_replay=True)
    model.joint_cfg = invalid
    with pytest.raises(ValueError, match="compact"):
        audit._run(model, (2, spectra, bags, replace(pack, joint_cfg=invalid)), torch.device("cpu"), "N")
