"""Energy columns are acquired independently. Only graph memory is shared."""

import numpy as np
import polars as pl
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from scripts.v33 import response_energies_inputs as data
from scripts.v33 import response_energies_projection as proj


def test_filter_cannot_reinsert_a_quarantined_anchor_or_confuse_roles():
    idx = np.arange(8)
    pairs = idx // 2
    table = pl.DataFrame(
        dict(
            pair=pairs,
            s=idx * 2,
            t=idx * 2 + 1,
            fold=1 + pairs,
            formula=pairs,
            component=pairs,
            row_x=2 * pairs,
            row_y=2 * pairs + 1,
            owner_x=pairs + 10,
            owner_y=pairs + 20,
            selected=idx % 2 == 0,
            eligible=idx != 2,
            energy=idx + 5,
            similarity=pairs / 10,
        )
    )
    assert data.eligible(table, "fit")["s"].to_list() == [0, 2, 6, 8, 10, 12, 14]
    with pytest.raises(ValueError, match="signed freeze"):
        data.authorize("held", "cohort", None)
    with pytest.raises(ValueError, match="wrong folds"):
        data.eligible(table, "held")
    with pytest.raises(ValueError, match="crossover"):
        data.eligible(table.with_columns(component=pl.lit(1)), "fit")


def test_block_budget_includes_repeated_chemistry_and_tails():
    pairs = np.array([1, 1, 1, 1, 1, 1, 2, 2, 7, 7, 8])
    nf = np.tile([3, 1], len(pairs))
    jobs = list(proj.blocks(pairs, nf, distinct=8, expanded=16, instances=8))
    assert jobs == [slice(0, 8), slice(8, 16), slice(16, 22)]
    jobs = list(proj.schedule(pairs, nf))
    assert len(jobs) == 1
    for part, first, second in jobs:
        assert (second == first ^ 1).all()
        assert (first % 2 == pairs % 2).all()
        np.testing.assert_array_equal(np.sort(np.r_[first, second]), np.arange(part.start, part.stop))
    with pytest.raises(ValueError, match="order|axis"):
        list(proj.blocks(pairs[::-1], nf))


def test_graph_reuse_does_not_mix_acquisitions(toy_world, monkeypatch):
    monkeypatch.setattr(proj.physics, "grant", lambda: 1)
    sp, ms = toy_world["packed"], toy_world["ms"]
    ids = np.concatenate([b.scan_ids[:2] for b in toy_world["bags"][:2]])
    rows = np.tile([1, 0], 2)
    model = _make_joint_model(len(toy_world["adducts"])).eval().forward_model
    cpu = torch.device("cpu")
    peaks = proj.src.observations(sp, ids)
    d = proj.src.Inputs(ms, sp, ids, rows, peaks.off, proj.src.peak_slots(sp, ids, peaks), {})
    jobs = list(proj.schedule(np.array([1, 1]), np.ones(4, np.int64)))
    obs, g = proj.project(model, d, jobs, cpu)
    for i, sid in enumerate(ids):
        q = np.array([sid])
        p = proj.src.observations(sp, q)
        o, z = proj.physics.score_queries(model, ms, sp, q, rows[:2][None], p, cpu)
        np.testing.assert_array_equal(o, obs[peaks.off[i] : peaks.off[i + 1]])
        np.testing.assert_array_equal(z, g[i : i + 1])
