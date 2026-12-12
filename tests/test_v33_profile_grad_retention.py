"""The activation timing harness keeps its instrumentation out of the timed path."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from scripts.v33 import profile_grad_retention as profile


def test_pair_reuses_real_pack_and_times_only_unhooked_abba(toy_world, monkeypatch):
    model = _make_joint_model(len(toy_world["adducts"]), dropout=0.1, k_grad=1)
    fwd = model.forward_model
    fwd.cfg = replace(fwd.cfg, checkpoint_energies=True, checkpoint_cascade=True)
    cfg = model.joint_cfg
    spectra = toy_world["packed"]
    bag = toy_world["bags"][0]
    # Exercise two gradient passes under a single allowance.
    sampler = profile.p.live._sample_k_grad_rows

    def force_miss(scores, valid, **kwargs):
        forced = torch.zeros_like(scores)
        forced[:, 1] = 1
        return sampler(forced, valid, **kwargs)

    monkeypatch.setattr(profile.p.live, "_sample_k_grad_rows", force_miss)
    pack = profile.p.prepack_joint_batch_host(
        [bag], toy_world["ms"], spectra, cfg, model.pairformer.cfg, training=True, batch_seed=110
    )
    events = []
    calls = []
    run = profile._run
    original = profile.p.live.score_bag_candidates_differentiable
    before = {k: v.clone() for k, v in model.state_dict().items()}

    def observe(model, case, prepared, device, *, timed):
        assert prepared.host_all is pack.host_all
        assert model.joint_cfg == prepared.joint_cfg
        assert (profile.p.live.score_bag_candidates_differentiable is original) == timed
        assert bool(fwd.frag_set[0]._forward_pre_hooks) != timed
        calls.append((timed, prepared.joint_cfg.grad_reuse_bytes))
        return run(model, case, prepared, device, timed=timed)

    monkeypatch.setattr(profile, "_run", observe)
    monkeypatch.setattr(profile.p, "_emit", lambda event, **fields: events.append((event, fields)))
    row = profile._profile_case(model, (8, spectra, [bag], pack), torch.device("cpu"))
    assert row["passed"] and row["avoided_calls"] > 0
    assert calls == [(i >= 2, profile.ALLOWANCE[a]) for i, a in enumerate("ABABBA")]
    assert [event for event, _ in events] == ["work", *(["measurement"] * 4), "paired"]
    counts = events[0][1]["diagnostics"]
    assert counts["A"]["aux"]["energy_pairs"]
    # Each dense padded attention block costs just over 512 MiB. A single
    # shared allowance saves the first of the two calls.
    assert counts["A"]["replay"]["cascade_slots"] == [4096, 4096]
    assert counts["B"]["replay"]["cascade_slots"] == [4096]
    assert not counts["B"]["replay"]["energy_pairs"]
    for _, reading in events[1:5]:
        assert reading["gradients"] > 0
        assert reading["wall_ms"] == pytest.approx(
            sum(reading[k] for k in ("forward_ms", "loss_ms", "backward_ms"))
        )
    assert model.joint_cfg is cfg and pack.joint_cfg is cfg
    assert all(x.grad is None for x in model.parameters())
    assert all(torch.equal(x, before[k]) for k, x in model.state_dict().items())
    with pytest.raises(ValueError, match="slate"):
        profile._profile_case(model, (8, spectra, [replace(bag, target=-1)], pack), torch.device("cpu"))


def test_changed_padded_work_and_shared_budget_overrun_are_rejected():
    a = profile._phases()
    for part in ("discovery", "selected", "replay"):
        a[part].update(cascade_slots=[16, 16], energy_pairs=[64])
    b = deepcopy(a)
    b["replay"]["cascade_slots"].pop()
    assert profile._replay_delta(a, b)["cascade_slots"] == [16]
    b["selected"]["charged_bytes"] = profile.ALLOWANCE["B"]
    b["aux"]["charged_bytes"] = 1
    with pytest.raises(ValueError, match="charge"):
        profile._replay_delta(a, b)
    b["aux"]["charged_bytes"] = 0
    b["replay"]["energy_pairs"] = [128]
    with pytest.raises(ValueError, match="backward"):
        profile._replay_delta(a, b)
    b["selected"]["energy_pairs"] = [128]
    with pytest.raises(ValueError, match="selected"):
        profile._replay_delta(a, b)


def test_compare_rejects_rng_and_gradient_drift():
    score = torch.arange(4.0)[None, :]
    ref = {
        "ll_total": score,
        "ll_phys": score,
        "ll_fwd": score,
        "gradient.param": score,
        "cand_valid": score >= 0,
        "selector_rng": torch.tensor([3], dtype=torch.uint8),
        "loss": torch.tensor(1.0),
    }
    assert profile._compare(ref, ref, exact=True)["passed"]
    with pytest.raises(ValueError, match="selector_rng"):
        profile._compare(ref, dict(ref, selector_rng=ref["selector_rng"] + 1), exact=False)
    changed = ref | {"gradient.param": -score}
    assert not profile._compare(ref, changed, exact=False)["passed"]
    with pytest.raises(ValueError, match="gradient.param"):
        profile._compare(ref, changed, exact=True)
    assert not profile._compare(ref, dict(ref, ll_total=-score), exact=False)["passed"]
