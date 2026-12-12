from dataclasses import replace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33.async_pack import prepack_joint_batch_host
from casmi.v33.frozen_grid import FrozenGrid
from casmi.v33.joint_forward_pairformer import joint_v33_loss


@pytest.mark.parametrize("width", [0, 16])
def test_full_slate_round_trip_with_updated_fragment_bridge(toy_world, tmp_path, width):
    ms, sp = toy_world["ms"], toy_world["packed"]
    m = _make_joint_model(
        len(toy_world["adducts"]),
        freeze_forward=True,
        frag_post_dim=width,
        dropout=0.15,
        prior_clear_prob=0.25,
    )
    m.train()

    def run(bags, seed):
        torch.manual_seed(seed)
        m.zero_grad(set_to_none=True)
        inputs = prepack_joint_batch_host(
            bags, ms, sp, m.joint_cfg, m.pairformer.cfg, training=True, batch_seed=seed
        )
        out = m(bags, ms, sp, prepacked_all=inputs, return_debug=True)
        loss, _ = joint_v33_loss(out, w_aux_nll=0.2)
        loss.backward()
        return {
            **out,
            "loss": loss,
            "state": torch.get_rng_state(),
            **{name: p.grad for name, p in m.named_parameters() if p.grad is not None},
        }

    bags = toy_world["bags"][:2]
    m.frozen_grid = cache = FrozenGrid(m, ms, sp, tmp_path)
    run(bags, 1)
    assert cache.stats()["entries"] == 1
    # Training updates are allowed after the frozen boundary.
    if width:
        with torch.no_grad():
            m.frag_post_proj[1].weight.mul_(2.0)
    replay = run(bags, 2)
    assert cache.hits == 1
    m.frozen_grid = None
    full = run(bags, 2)
    assert replay.keys() == full.keys()
    for k in full:
        assert torch.equal(full[k], replay[k]), k
    m.frozen_grid = cache
    b = bags[0]
    for new in (
        replace(b, formula_ids=b.formula_ids + 9),
        replace(b, cand_mc_rows=b.cand_mc_rows[::-1].copy()),
        replace(b, scan_raw_mz=[np.array([51.1]) for _ in b.scan_ids]),
    ):
        run([new, bags[1]], 3)
    assert cache.stats()["entries"] == 4
    with torch.no_grad():
        next(m.forward_model.parameters()).add_(1)
    with pytest.raises(ValueError, match="changed"):
        run(bags, 4)
    cache.close()
    assert not list(tmp_path.iterdir())


def test_refuse_live_or_damaged_grid(toy_world, tmp_path):
    ms, sp = toy_world["ms"], toy_world["packed"]
    with pytest.raises(ValueError, match="frozen"):
        FrozenGrid(_make_joint_model(len(toy_world["adducts"])), ms, sp, tmp_path)
    m = _make_joint_model(len(toy_world["adducts"]), freeze_forward=True)
    m.train()
    bags = toy_world["bags"][:1]
    m.frozen_grid = cache = FrozenGrid(m, ms, sp, tmp_path)
    m(bags, ms, sp)
    cache.file.truncate(4)
    with pytest.raises(ValueError, match="damaged"):
        m(bags, ms, sp)
    cache.close()
