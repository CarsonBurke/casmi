"""Coverage, bounds and exact structural arithmetic in the CPU-only cost planner."""

import numpy as np
import polars as pl
import pytest

from casmi.v34 import serving
from scripts.v35 import layout_cost as lc
from scripts.v35 import layout_cost_inputs as inputs
from scripts.v35 import layout_cost_plan as plan


def test_fixed_support_preserves_empty_ions_and_accounts_each_complete_edge_once():
    work = lc.evidence([1, 3, 500], [0, 9, 56], [0, 7, 48])
    assert work["edges"].tolist() == [0, 3, 124750]
    assert work["edge_ions"].tolist() == [0, 21, 5988000]
    assert work["global_peaks"].tolist() == [0, 27, 28000]
    assert work["flat_bytes"].tolist() == [16, 3 * (64 * 7 + 16), 500 * (64 * 48 + 16)]
    assert work["expanded_pair_bytes"][1] == 3 * (128 * 7 + 32)
    with pytest.raises(ValueError):
        lc.evidence([3], [1], [2])


def test_blind_subset_does_not_read_order_or_model_score():
    df = pl.DataFrame(dict(qid=[1, 1, 0, 0, 1, 0], ik14=list("abcabc"), score=range(6)))
    keys = ["qid", "ik14"]
    sample = inputs.blind_subset(df, 2)
    rerun = inputs.blind_subset(df.reverse().select(keys), 2)
    assert sample.select(keys).equals(rerun) and sample["qid"].to_list() == [0, 0, 1, 1]
    assert inputs.grid_slots(sample) == inputs.grid_slots(rerun)


@pytest.mark.parametrize("policy", ["stable", "coherent"])
def test_graph_schedule_restores_key_order_and_minimal_gathers(policy):
    ids = np.array([8, 7, 6, 3, 1, 5, 0, 0, 2, 1])
    rows = np.array([0, 0, 2, 0, 0, 0, 1, 2, 1, 2])
    frags = np.array([2, 2, 1])
    order, boundaries = lc.schedule(
        ids, rows, frags, np.array([63, 50, 20]), cap=6, instances=3, policy=policy
    )
    assert np.array_equal(np.sort(order), np.arange(len(rows)))
    assert np.array_equal(ids[order][np.argsort(order)], ids)
    gathers = np.zeros_like(frags)
    for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
        group = rows[order[a:b]]
        assert len(group) <= 3 and frags[group].sum() <= 6
        gathers[np.unique(group)] += 1
    assert gathers.tolist() == [2, 1, 1]


@pytest.mark.parametrize("size", [0, -1, 8])
def test_indivisible_large_graph_aborts(size):
    with pytest.raises(ValueError, match="unpackable"):
        lc.schedule(np.array([0]), np.array([0]), np.array([size]), np.array([3]), cap=7)


def test_soft_owner_limit_matches_reader_including_too_large_group():
    scans = [np.array([0]), np.array([1, 2]), np.array([3, 4, 5]), np.array([6, 7])]
    counts = np.array([2, 2, 4, 3])
    owners = np.repeat(np.arange(len(counts)), counts)
    slot = np.arange(len(owners))
    wanted = np.repeat(lc.blocks(counts * np.array(list(map(len, scans))), 6), counts)
    actual = np.empty_like(wanted)
    for k, block in enumerate(serving.blocks(scans, owners, slot, 6)):
        actual[block.slots] = k
    assert np.array_equal(wanted, actual) and actual[-1] == 2


def test_width_order_matches_atom_boundary_and_preserves_rows_in_ties():
    a = np.array([63, 127, 1, 62, 126, 61, 255, 64, 128])
    rank = plan.width_order(a)
    assert np.argsort(rank).tolist() == [2, 3, 5, 0, 4, 7, 1, 8, 6]
    expected = [max(6, (int(x) + 1).bit_length()) for x in a]
    assert sorted(expected) == np.asarray(expected)[np.argsort(rank)].tolist()


def test_shared_component_survives_worker_assignment_and_outer_packing():
    # The first three owners are transitively connected, the fourth is independent.
    owners = np.array([64, 51, 51, 19, 19, 8, 8, 8])
    rows = np.array([15, 15, 9, 9, 1, 206, 207, 208])
    worker = plan.coalesce(owners, rows, np.full(8, 17), workers=2, limit=6)
    assert sorted(tuple(group) for queue in worker for group in queue) == [(0, 1, 2, 3, 4), (5, 6, 7)]


def test_oversized_component_splits_only_at_owner_boundary():
    owners = np.repeat([7, 9, 8], [5, 2, 1])
    rows = np.array([1, 2, 3, 4, 5, 1, 2, 1])
    worker = plan.coalesce(owners, rows, np.array([2, 5, 3, 1, 1, 2, 5, 2]), workers=3, limit=3)
    assert sorted(tuple(group) for queue in worker for group in queue) == [(0, 1, 2, 3, 4), (5, 6, 7)]
    assert any(not queue for queue in worker)


@pytest.mark.parametrize("mode", ["single", "count", "balanced"])
def test_per_worker_exhaustive_and_no_split_owners(mode):
    g = lc.Geometry(
        ids=np.array([0, 0, 1, 1, 2, 2, 3, 3]),
        rows=np.array([2, 3, 1, 2, 2, 3, 0, 3]),
        owner=np.array([2, 1, 2, 0]),
        peaks=np.array([0, 2, 3, 2]),
        ions=np.array([0, 2, 3, 2]),
        atoms=np.array([63, 22, 59, 80]),
        bonds=np.array([60, 21, 58, 82]),
        formulas=np.array([6, 6, 1, 2]),
        fragments=np.array([10, 16, 51, 17]),
        heavy=np.zeros(4, bool),
    )
    variant = plan.grouped(g)
    assert g.population() == variant.population()
    groups = list(variant.groups(mode))
    plan.check(g, groups)
    assert np.array_equal(np.unique(np.concatenate([q for d in groups for q in d])), np.arange(len(g.ids)))
    with pytest.raises(ValueError, match="split owner"):
        plan.check(g, [[np.arange(4), np.arange(4, 8)]])


def test_mass_balancing_lowers_peak_work_against_query_count():
    mass = np.array([900, 700, 200, 200])
    worker = lc.balance(mass)
    assert np.bincount(worker, weights=mass).max() == 1100 < mass[:2].sum()


def test_full_grid_uses_every_acquisition_and_rejects_duplicates():
    from scripts.v35.layout_cost_visible import grid

    slots = pl.DataFrame(dict(qid=[1, 0, 0, 1]))
    axes = dict(owner=np.array([1, 0, 1]), peaks=np.array([3, 0, 5]), ions=np.array([2, 0, 2]))
    out = grid(slots, np.array([8, 10, 8, 2]), axes, 2)
    assert out["ids"].tolist() == [0, 0, 1, 1, 2, 2]
    assert out["rows"].tolist() == [2, 8, 8, 10, 2, 8]
    with pytest.raises(ValueError, match="repeated graph"):
        grid(slots, np.array([8, 10, 8, 8]), axes, 2)


def test_visible_coverage_counts_every_slot_and_binds_new_rows():
    from scripts.v35.layout_cost_visible import coverage

    class PartialCache:
        def found(self, names):
            return pl.DataFrame({"smiles": ["old"], "row": np.array([0], np.uint32)})

        def rows(self, names, **_):
            assert names.to_list() == ["new"]
            return np.array([1])

        def columns(self):
            return {"status": np.array([0, 2])}

    slots = pl.DataFrame(dict(smiles=["new", "old", "new"], qid=[1, 1, 0]))
    with pytest.raises(ValueError, match="missing graph records"):
        coverage(slots, PartialCache(), False)
    idx, meta = coverage(slots, PartialCache(), True)
    assert idx.tolist() == [1, 0, 1]
    assert meta == dict(added=1, distinct=2, status=[1, 0, 2], owner_failures=2)


def test_unscoreable_drawing_keeps_the_slot_and_all_other_positions():
    from scripts.v35.layout_cost_visible import grid

    slots = pl.DataFrame(dict(qid=[1, 0, 0, 1]))
    axes = dict(owner=np.array([1, 0, 1]), peaks=np.array([3, 0, 5]), ions=np.array([2, 0, 2]))
    out = grid(slots, np.array([8, 10, 8, -1]), axes, 2)
    assert out["ids"].tolist() == [0, 1, 1, 2]
    assert out["rows"].tolist() == [8, 8, 10, 8]
    with pytest.raises(ValueError, match="occupied slot"):
        grid(slots.head(3), np.array([8, 10, 8]), axes, 2)
    with pytest.raises(ValueError, match="whole roster"):
        grid(slots, np.array([-1, 10, 8, -1]), axes, 2)
