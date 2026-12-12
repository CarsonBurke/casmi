"""`casmi.omni.data`: truth deletion and the metric-duplicate rule on a hand-built group, the formula-group unit
stream's invariants and packing, the collated unit fields against the instances they encode (and `OmniLoss` reading
them), the control's plan and buffers as rung 1's, and the per-query slot layout."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from test_e2s_kpack import packed, setup  # noqa: F401  (module fixtures)
from test_e2s_ktrain import KG_MEMBERS, holding_shape, rank_case, toy, write_kgroups  # noqa: F401

from casmi.e2s import ktrain
from casmi.e2s.kpack import PackedSpectra, first_unique
from casmi.e2s.ktrain import CostTables, Groups, KCollator, KConfig
from casmi.forward.data import BatchOverflow
from casmi.omni import data as odata
from casmi.omni.contracts import DROP_BITS, OmniShape
from casmi.omni.data import (
    NEAREST,
    TEST_SPECTRA_COUNTS,
    TRUTH,
    Lists,
    OmniCollator,
    UnitConfig,
    unit_epoch,
    unit_instances,
)

a = lambda *x: np.array(x, np.int64)  # noqa: E731

# One list group of three members (10 and 11 listed in drawn form, 12 in database form) and a group with one member.
# Entries: the three truths; NEAREST rows of 10 (two), 11 and 12; a row with 12's truth key; member 10's database
# store row (0) under another kind; a plain rival.
HAND = [  # row, kind, owner, key, drawn, near (a mined table's)
    (10, TRUTH, 10, 0, True, -1), (11, TRUTH, 11, 1, True, -1), (2, TRUTH, 12, 2, False, -1),
    (20, NEAREST, 10, 3, False, 10), (21, NEAREST, 10, 4, False, 10), (22, NEAREST, 11, 5, False, 11),
    (23, NEAREST, 12, 6, False, 12), (24, 2, 11, 2, False, -1), (0, 3, 10, 7, False, -1), (25, 3, 12, -1, False, -1),
    (26, TRUTH, 13, 8, False, -1)]


def hand() -> tuple[Groups, Lists, SimpleNamespace]:
    col = lambda i: np.array([e[i] for e in HAND])  # noqa: E731
    g = Groups(mol_id=a(10, 11, 12, 13), row=a(0, 1, 2, 3), list_row=a(10, 11, 2, 26), group=a(0, 0, 0, 1),
               is_r=np.array([False, True, True, True]), held=np.zeros(4, bool), e180=np.zeros(4, bool),
               spec_off=a(0, 3, 6, 9, 12), spec=np.arange(12), truth_pos=a(0, 1, 2, 0), g_off=a(0, 10, 11),
               l_row=col(0), l_kind=col(1), l_owner=col(2), l_drawn=col(4).astype(bool))
    lists = Lists.of_groups(g, col(3))
    return g, lists, SimpleNamespace(frags=np.ones(32, np.int64))


def one_unit(g, lists, ct, **kw):
    us, counts = unit_epoch(g, lists, ct, UnitConfig(**{"spectra_per_mol": 2} | kw), 0)
    assert len(us) == 1 and us.group.tolist() == [0]  # group 1's single member is not a unit
    return us, counts


def test_appended_matched_donors_preserve_the_likelihood_stream(tmp_path):
    from casmi.omni import data as odata

    g, lists, ct = hand()
    base = odata.epoch_items(g, lists, ct, UnitConfig(), 0, True)
    tape = tmp_path / "pairs.npz"
    np.savez(tape, owner=[[10, 11]], scan=[[1, 4]], stratum=[0], quota=[1, 1, 1])
    treated = odata.epoch_items(g, lists, ct, UnitConfig(donors=str(tape)), 0, True)
    for before, after in zip(base["solo"], treated["solo"], strict=True):
        np.testing.assert_array_equal(before, after)
    unit = treated["units"]
    assert unit.matched.tolist() == [True, False]
    assert unit.slice(1, 2).group.tolist() == base["units"].group.tolist()
    pair = unit.slice(0, 1)
    assert pair.matched.tolist() == [True]
    assert pair.spec.tolist() == [1, 4]
    assert pair.truth.tolist() == [0, 1]
    assert lists.owner[pair.col].tolist() == [10, 11]


@pytest.mark.parametrize(("share", "near", "kept"), [
    (1.0, 1, [0, 1, 2, 4, 6, 9]),      # 10's first NEAREST and 11's go; 12 (database form) is never deleted
    (1.0, 2, [0, 1, 2, 6, 9]),         # both of 10's
    (0.0, 1, [0, 1, 2, 3, 4, 5, 6, 9]),  # no deletion: only the metric duplicates (7: 12's key; 8: 10's store row)
])
def test_truth_deletion_removes_exactly_the_deleted_members_near_rows(share, near, kept):
    g, lists, ct = hand()
    us, counts = one_unit(g, lists, ct, delete_share=share, delete_near=near)
    assert us.col.tolist() == kept
    assert us.member.tolist() == [0, 1, 2] and us.deleted.tolist() == [share == 1.0, share == 1.0, False]
    assert lists.row[us.col[us.truth]].tolist() == [10, 11, 2]  # every member keeps its truth column
    assert counts["metric_dups_dropped"] == 2 and counts["near_rows_deleted"] == 8 - len(kept)
    # A member's spectra are its own, distinct, at most spectra_per_mol.
    for i, m in enumerate(us.member):
        s = us.spec[us.spec_off[i] : us.spec_off[i + 1]]
        assert len(s) == 2 and len(set(s)) == 2 and set(s) <= set(g.spec[g.spec_off[m] : g.spec_off[m + 1]])


def test_mined_near_column_is_what_deletion_reads():
    """With a mined table's lists, a deleted member loses every row marked near it, whatever delete_near."""
    g, lists, ct = hand()
    mined = dataclasses.replace(lists, near=np.array([e[5] for e in HAND]), marked=True)
    us, counts = one_unit(g, mined, ct, delete_share=1.0, delete_near=1)
    assert us.col.tolist() == [0, 1, 2, 6, 9] and counts["near_rows_deleted"] == 3


def test_mined_table_of_zero_weights_reads_as_kgroups_lists(tmp_path):
    """A table of kgroups' own non-truth rows at log-weight 0, each list's first NEAREST row of an owner marked near
    it: the same units as kgroups' lists at delete_near 1, unweighted (the shape kgroups' lists have)."""
    g, lists, ct = hand()
    vocab = np.array([f"K{i}" for i in range(9)])
    rest = [(i, e) for i, e in enumerate(HAND) if e[1] != TRUTH]
    firsts = {}
    for i, e in rest:
        if e[1] == NEAREST:
            firsts.setdefault(e[2], i)
    pl.DataFrame({"group": [int(np.searchsorted(g.g_off, i, side="right") - 1) for i, _ in rest],
                  "row": [e[0] for _, e in rest], "logw": 0.0, "kind": [e[1] for _, e in rest],
                  "key": [vocab[e[3]] if e[3] >= 0 else "" for _, e in rest],
                  "near": [e[2] if firsts.get(e[2]) == i else -1 for i, e in rest]}).write_parquet(tmp_path / "m.parquet")
    mined = Lists.mined(g, lists.key, tmp_path / "m.parquet", vocab)
    assert mined.marked and not mined.weighted
    assert (mined.row == lists.row).all() and (mined.key == lists.key).all() and (mined.kind == lists.kind).all()
    for share in (0.0, 1.0):
        a_, _ = one_unit(g, lists, ct, delete_share=share, delete_near=1)
        b_, _ = one_unit(g, mined, ct, delete_share=share, delete_near=1)
        assert a_.col.tolist() == b_.col.tolist()


def test_r_only_units_and_budget():
    g, lists, ct = hand()
    us, _ = unit_epoch(g, lists, ct, UnitConfig(unit_members="r", delete_share=0.0), 0)
    assert us.member.tolist() == [1, 2] and us.truth.tolist() == [1, 2]  # columns 0 (10's truth) stays a rival
    # A budget of one spectrum per member for two members (list of 8 one-fragment rows, 16 pairs): k = 2.
    us, counts = unit_epoch(g, lists, ct, UnitConfig(delete_share=0.0, rank_pairs=16), 0)
    assert us.k.tolist() == [2] and counts["members_dropped_budget"] == 1 and np.diff(us.spec_off).tolist() == [1, 1]
    us, counts = unit_epoch(g, lists, ct, UnitConfig(delete_share=0.0, rank_pairs=8), 0)
    assert len(us) == 0 and counts["groups_dropped_budget"] == 1


def test_unit_instances_are_member_major_columns_c_major():
    g, lists, ct = hand()
    us, _ = one_unit(g, lists, ct, delete_share=0.0)
    i_mol, i_spec, item_off, mem, col = unit_instances(us, lists)
    n = len(us.col)
    assert item_off.tolist() == [0, 3 * 2 * n] and mem.tolist() == np.repeat([0, 1, 2], 2 * n).tolist()
    assert col.tolist() == np.tile(np.repeat(np.arange(n), 2), 3).tolist()
    assert np.array_equal(i_mol, lists.row[us.col[col]])
    assert np.array_equal(i_spec, us.spec[us.spec_off[mem] + np.tile([0, 1], 3 * n)])


# ------------------------------------------------------------------------------------------- toy store and plan


@pytest.fixture(scope="module")
def kg(packed, tmp_path_factory):  # noqa: F811
    """test_e2s_ktrain's toy kgroups (group 1 held out as S2) over the packed toy store."""
    store, spectra = packed
    d = tmp_path_factory.mktemp("kg")
    write_kgroups(d)
    g = Groups.load(np.array([1]), d)
    key, vocab = odata.list_keys(d, g)
    ps = PackedSpectra.build(spectra, max_peaks=64)
    return d, store, ps, g, Lists.of_groups(g, key), vocab


def test_list_keys_join_kgroups_cands(kg):
    _, _, _, g, lists, vocab = kg
    keys = [vocab[k] if k >= 0 else "" for k in lists.key]
    # Group 0 without S2's two rows (K103, row 4), group 1 whole, group 2 (`test_groups_drop_s2_truth_keys...`).
    assert keys[: g.g_off[1]] == ["K100", "K101", "K102", "X0"]
    assert keys[g.g_off[2] : g.g_off[3]] == ["K105", "K106", "", "X4"]


def toy_cfg(**kw) -> KConfig:
    from casmi.omni.train import OConfig

    return OConfig(**{"steps": 40, "phase_b": 0.25, "spectra_per_mol": 2, "nll_pairs": 8_000, "rank_pairs": 20_000,
                      "cands": 8, "members": 3} | kw)


def group_cfg(**kw) -> KConfig:
    """`toy_cfg` with group units: one stream, so no phase B and the base read as the reference."""
    return toy_cfg(**{"arm": "full", "units": "group", "matching": "donor", "phase_b": 0.0, "reference": "base"} | kw)


def test_unit_stream_epochs_and_packing(kg):
    """Group units over the toy: groups 0 (members 100-102) and 2 (105, 106) each epoch, group 1 (S2) never; units
    whole in batches under the shape's limits; the stream a function of the seed."""
    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    cfg = group_cfg()
    plan = odata.build_plan(cfg, g, ct, lists)
    us = plan.rank
    assert plan.units == "group" and len(us.ends) == len(plan.nll.ends) == cfg.steps
    ep = plan.info["units"]["epochs"]
    assert sorted(us.group[:2].tolist()) == [0, 2] and set(us.group.tolist()) == {0, 2}
    assert len(us) <= 2 * ep and plan.info["units"]["members_k"] == 3
    mol = g.mol_id[us.member]
    for u in range(len(us)):
        m = slice(us.m_off[u], us.m_off[u + 1])
        assert set(mol[m]) == ({100, 101, 102} if us.group[u] == 0 else {105, 106})
        assert all(lists.owner[us.col[us.c_off[u] + t]] == x for t, x in zip(us.truth[m], mol[m], strict=True))
    for b in range(len(us.ends)):
        sh = plan.comb_shapes[plan.comb_bucket[b]]
        part = us.batch(b)
        assert len(part) <= sh.units and (part.k <= sh.members).all() and (part.n <= sh.cands).all()
    again = odata.build_plan(cfg, g, ct, lists)
    assert again.rank.digest() == us.digest() and again.nll.digest() == plan.nll.digest()
    other = odata.build_plan(dataclasses.replace(cfg, seed=1), g, ct, lists).rank
    assert other.digest() != us.digest()


def test_unit_epochs_size_the_run_and_pack_no_more_than_they_need(kg):
    """`unit_epochs` packs that many epochs of units (the last cut at its share of its batches) and the run is their
    batches; the step counts' twins follow (`OConfig.sized`)."""
    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    cfg = group_cfg(rank_pairs=15_000)  # two steps a unit epoch
    one = odata.build_plan(dataclasses.replace(cfg, unit_epochs=1.0), g, ct, lists)
    E = one.info["units"]["epoch_steps"]
    assert one.info["units"]["epochs"] == 1 and len(one.rank.ends) == len(one.nll.ends) == E > 1
    two = odata.build_plan(dataclasses.replace(cfg, unit_epochs=2.0), g, ct, lists)
    E1 = len(two.rank.ends) - E  # epoch 1's own batches (its solos and spectra drawn anew)
    half = odata.build_plan(dataclasses.replace(cfg, unit_epochs=1.5), g, ct, lists)
    assert half.info["units"]["epochs"] == 2 and len(half.rank.ends) == E + max(1, round(0.5 * E1))
    assert half.rank.slice(0, int(one.rank.ends[-1])).digest() == dataclasses.replace(one.rank, ends=a()).digest()
    sized = dataclasses.replace(cfg, unit_epochs=1.0, read_epochs=0.25, cull_epochs=0.5).sized(one)
    assert sized.steps == E and sized.read_every == -(-E // 4) and sized.cull_after == round(E / 2)
    assert sized.read_steps()[-1] == E and E - sized.read_steps()[-2] >= 1
    assert cfg.sized(one) is cfg  # nothing in unit epochs: as given


def test_one_stream_passes_every_member_once_an_epoch(kg):
    """Group units: an epoch is its units and every other training member as a solo item (database form), each
    once, interleaved into the same steps under one budget; the NLL's normaliser is the solo instances plus the
    truth spectra a step. Without the likelihood: the same units alone, no NLL items."""
    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    cfg = group_cfg(rank_pairs=15_000, unit_epochs=1.0)
    plan = odata.build_plan(cfg, g, ct, lists)
    us, solo = plan.rank, plan.nll
    assert plan.nll_shape is None and len(solo.ends) == len(us.ends) == plan.info["units"]["epoch_steps"]
    alone = ~g.held & (np.diff(g.spec_off) > 0)
    assert len(us.member) == len(set(us.member.tolist())) and alone[us.member].all()
    alone[us.member] = False
    assert alone.any() and sorted(solo.item.tolist()) == sorted(g.row[alone].tolist())
    assert (np.diff(solo.spec_off) == np.minimum(2, np.diff(g.spec_off)[alone].min())).all()  # spectra_per_mol 2
    truths = np.add.reduceat(np.diff(us.spec_off), us.m_off[:-1])
    per = [solo.batch(b)[1][-1] + truths[(us.ends[b - 1] if b else 0) : us.ends[b]].sum() for b in range(len(us.ends))]
    assert plan.nll_per_batch == pytest.approx(np.mean(per))
    none = odata.build_plan(dataclasses.replace(cfg, likelihood=False, diag_every=0, alphas=(1.0,)), g, ct, lists)
    assert len(none.nll.item) == 0 and none.nll_per_batch == 0
    assert dataclasses.replace(none.rank, ends=a()).digest() == dataclasses.replace(us, ends=a()).digest()


def test_schedule_epoch_is_rung_1s_at_nll_pairs(kg):
    """One stream has no NLL epoch of its own: the schedule's (warmup, the averages' horizon) is rung 1's own count
    for a run of `nll_pairs` (`nll_epoch_steps`), whatever the units."""
    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    cfg = group_cfg()
    for pairs in (1_000, 8_000):  # two steps an NLL epoch, one
        assert odata.nll_epoch_steps(cfg, g, ct, pairs) == ktrain.build_plan(
            dataclasses.replace(cfg, arm="mle", nll_pairs=pairs, phase_b=0.25), g, ct).steps_per_epoch
        plan = odata.build_plan(dataclasses.replace(cfg, nll_pairs=pairs), g, ct, lists)
        assert plan.steps_per_epoch == plan.info["schedule"]["steps_per_epoch"] == odata.nll_epoch_steps(cfg, g, ct, pairs)


@pytest.mark.parametrize("query", [False, True])
def test_one_stream_steps_fit_their_shapes_slot_for_slot(kg, query):
    """Every packed step of the one stream (units and solos mixed, under several budgets) collates within its
    shape: with Q a step lays its spectra out per (query, spectrum) slot (`write_slots`), so a spectrum two queries
    of a step share (the toy's members share theirs) takes two slots, and the packer counts slots, not spectra
    (`ktrain.pack_items`' `query`)."""
    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    assert len(np.unique(g.spec[: g.spec_off[-1]])) < g.spec_off[-1]  # the toy's members share spectra
    for pairs in (15_000, 20_000, 40_000):
        cfg = group_cfg(rank_pairs=pairs, unit_epochs=2.0, query=query, read_layout="query" if query else "instance",
                        unit_spectra_counts=TEST_SPECTRA_COUNTS, members=3)
        plan = odata.build_plan(cfg, g, ct, lists)
        raw = np.diff(ps.off).astype(np.int32)  # Q's shapes carry raw peak counts: the toy's are its counts
        coll = [OmniCollator(store, ps, sh, g, lists, raw_peaks=raw) for sh in plan.comb_shapes]
        for s in range(len(plan.rank.ends)):
            b = int(plan.comb_bucket[s])
            nll, us = plan.nll.batch(s), plan.rank.batch(s)
            if query:  # the slots a step lays out, against its shape's
                n_mol, n_spec, n_off = odata.nll_instances(*nll)
                _, r_spec, r_off, mem, _ = unit_instances(us, lists)
                unit_of = np.repeat(np.arange(len(us)), np.diff(r_off))
                q = np.r_[np.repeat(np.arange(len(nll[0])), np.diff(n_off)), len(nll[0]) + us.m_off[unit_of] + mem]
                slots = np.unique((q << 32) | np.r_[n_spec, r_spec])
                spec = slots & 0xFFFFFFFF
                sh = plan.comb_shapes[b]
                assert len(slots) <= sh.uspectra and np.diff(ps.off)[spec].sum() <= sh.upeaks, (pairs, s)
            coll[b](nll, us, step=s)  # raises `BatchOverflow` past any capacity


@pytest.mark.parametrize("units", ["group", "rank"])
def test_step_negatives_count_every_terms_rows_without_spectra(kg, units, monkeypatch):
    """Per phase-A step, brute force over its batch: each term (a member) against its list less its truth, and of
    those the rows without spectra; none for the mle arm. The toy's every list row is a measured molecule's (a
    member's database or list form), so the count runs against every other one of them taken as unmeasured."""
    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    nspec = np.diff(g.spec_off)
    measured = np.unique(np.r_[g.row[nspec > 0], g.list_row[nspec > 0]])
    np.testing.assert_array_equal(odata.spectral_rows(g), measured)
    assert np.isin(lists.row, measured).all()
    monkeypatch.setattr(odata, "spectral_rows", lambda g: measured[::2])
    spectral = set(measured[::2].tolist())
    cfg = group_cfg() if units == "group" else toy_cfg(arm="full")
    plan = odata.build_plan(cfg, g, ct, lists)
    want = []
    for s in range(cfg.boundary):
        neg = bare = 0
        if units == "group":
            part = plan.rank.batch(s)
            for u in range(len(part)):
                rows = lists.row[part.col[part.c_off[u] : part.c_off[u + 1]]].tolist()
                neg += part.k[u] * (len(rows) - 1)
                bare += part.k[u] * sum(r not in spectral for r in rows)
        else:
            for m in plan.rank.batch(s)[0]:
                rows = g.l_row[g.g_off[g.group[m]] : g.g_off[g.group[m] + 1]].tolist()
                neg += len(rows) - 1
                bare += sum(r not in spectral for r in rows)
        want.append((neg, bare))
    np.testing.assert_array_equal(plan.negatives, np.array(want))
    assert plan.negatives[:, 0].sum() > 0 and 0 < plan.negatives[:, 1].sum() < plan.negatives[:, 0].sum()
    assert plan.info["negatives"]["term_share"] == plan.negatives[:, 1].sum() / plan.negatives[:, 0].sum()
    assert odata.build_plan(toy_cfg(arm="mle"), g, ct, lists).negatives is None


@pytest.mark.parametrize("arm", ["mle", "full"])
def test_control_plan_is_rung1s(kg, arm):
    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    cfg = toy_cfg(arm=arm)
    ref, got = ktrain.build_plan(cfg, g, ct), odata.build_plan(cfg, g, ct, lists)
    assert got.info["nll"] == ref.info["nll"] and got.info.get("rank") == ref.info.get("rank")
    assert got.nll_per_batch == ref.nll_per_batch and got.units_per_batch == ref.units_per_batch
    assert got.nll_shape.layout() == ref.nll_shape.layout()
    assert [s.layout() for s in got.comb_shapes] == [s.layout() for s in ref.comb_shapes]


def test_control_collation_is_kcollators_byte_for_byte(toy):  # noqa: F811
    store, ps, g, _ = toy
    shape, nll, rank, _ = rank_case(toy)
    om = OmniShape(**dataclasses.asdict(shape))
    for r in (rank, None):
        sh = om if r is not None else dataclasses.replace(om, units=0)
        ks = shape if r is not None else dataclasses.replace(shape, units=0)
        kc, oc = KCollator(store, ps, ks, g), OmniCollator(store, ps, sh, g)
        assert oc.nbytes == kc.nbytes
        for fill in (0, 0xA5):  # the same bytes, padding too: collated into equally filled buffers
            ref = kc(nll, r, np.full(kc.nbytes, fill, np.uint8))["buf"]
            assert torch.equal(oc(nll, r, np.full(oc.nbytes, fill, np.uint8))["buf"], ref)


def unit_batch(kg, **kw):
    """One batch: an NLL item (row 0, two spectra) and one epoch's units, in a shape holding all of it."""
    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    us, _ = unit_epoch(g, lists, ct, UnitConfig(members=3, cands=8, spectra_per_mol=2, delete_share=0.0), 0)
    nll = (a(0), a(0, 2), a(0, 1))
    r_mol, r_spec, *_ = unit_instances(us, lists)
    n_mol = np.repeat(nll[0], np.diff(nll[1]))
    rs = holding_shape(store, ps, np.r_[n_mol, r_mol], np.r_[nll[2], r_spec])
    sh = OmniShape(**dataclasses.asdict(rs) | {"units": 2, "members": 3, "cands": 8} | kw)
    return store, ps, g, lists, us, nll, sh


def test_unit_collation_fields_encode_the_instances(kg):
    store, ps, g, lists, us, nll, sh = unit_batch(kg)
    v = sh.views(OmniCollator(store, ps, sh, g, lists)(nll, us)["buf"].numpy())
    U, K, C = sh.units, sh.members, sh.cands
    r_mol, r_spec, item_off, mem, col = unit_instances(us, lists)
    nn_, nr = 2, len(r_mol)
    mols, _ = first_unique(np.r_[0, 0, r_mol])
    specs = np.unique(np.r_[nll[2], r_spec])
    assert v["i_nll"][:nn_].all() and not v["i_nll"][nn_:].any()
    unit = np.repeat(np.arange(len(us)), np.diff(item_off))
    cell = v["i_cell"][nn_ : nn_ + nr]
    assert np.array_equal(cell, (unit * K + mem) * C + col) and (v["i_cell"][:nn_] == U * K * C).all()
    # Each cell's instances are its column's row against its member's spectra.
    assert np.array_equal(mols[v["i_mol"][nn_ : nn_ + nr]], lists.row[us.col[us.c_off[unit] + col]])
    assert np.array_equal(specs[v["i_spec"][nn_ : nn_ + nr]], r_spec)
    assert v["q_n"].tolist() == us.n.tolist() and v["q_k"].tolist() == us.k.tolist()
    slot = np.repeat(np.arange(len(us)), us.k) * K + (np.arange(len(us.member)) - np.repeat(us.m_off[:-1], us.k))
    assert np.array_equal(v["q_truth"][slot], us.truth)
    for u in range(len(us)):
        n = us.n[u]
        assert np.array_equal(mols[v["q_mol"][u * C : u * C + n]], lists.row[us.col[us.c_off[u] : us.c_off[u + 1]]])
        for i in range(us.k[u]):
            ent = us.col[us.c_off[u] : us.c_off[u + 1]]
            me = g.mol_id[us.member[us.m_off[u] + i]]
            want = (lists.kind[ent] != TRUTH) | (lists.owner[ent] == me)
            assert np.array_equal(v["q_prior"][((u * K + i) * C) : ((u * K + i) * C) + n].astype(bool), want)


def test_unit_collation_host_checks(kg):
    store, ps, g, lists, us, nll, sh = unit_batch(kg)
    col = OmniCollator(store, ps, sh, g, lists)
    bad = dataclasses.replace(us, truth=us.truth.copy())
    bad.truth[1] = bad.truth[0]
    with pytest.raises(ValueError, match="share a truth"):
        col(nll, bad)
    bad.truth[1] = us.n[0]
    with pytest.raises(ValueError, match="outside its list"):
        col(nll, bad)
    with pytest.raises(BatchOverflow, match="units"):
        OmniCollator(store, ps, dataclasses.replace(sh, members=2), g, lists)(nll, us)


def test_omni_loss_reads_collated_units(kg):
    """The contract between this collator and `OmniLoss`: donor matching on the collated units gives a finite CE and
    query CE over every member and a prior CE; list CE (rung 1's objective on K members) too; and the NLL of the
    units' truth cells is exactly theirs."""
    from casmi.forward.model import ForwardConfig
    from casmi.omni.model import OmniConfig, OmniLoss, OmniModel, OmniRead

    store, ps, g, lists, us, nll, sh = unit_batch(kg)
    v = sh.views(OmniCollator(store, ps, sh, g, lists)(nll, us)["buf"])
    mc = ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=int(ps.adduct_id.max()) + 1)
    for matching in ("donor", "list"):
        torch.manual_seed(0)
        net = OmniModel(OmniConfig(mc, matching=matching, prior="head", prior_hidden=16))
        out = OmniLoss(net, sh, 8)(v)
        assert out["units"].item() == len(us.member), matching
        for k in ("nll", "ce", "prior_ce") + (("qce",) if matching == "donor" else ()):
            assert torch.isfinite(out[k]).all() and out[k].item() > 0, (matching, k)
        # The units' truth cells' NLL: each member's spectra under its own truth column (host-side, from the
        # instances the collator encoded), the read forward's per-instance log-likelihood summed over them.
        with torch.no_grad():
            ll = OmniRead(net, sh, 8)(v)["spec_ll"].double()
        _, r_spec, item_off, mem, col = unit_instances(us, lists)
        unit = np.repeat(np.arange(len(us)), np.diff(item_off))
        truth = col == us.truth[us.m_off[unit] + mem]
        assert out["n_unit_nll"].item() == int(np.diff(us.spec_off).sum()) == truth.sum(), matching
        want = -ll[2 : 2 + len(col)][torch.as_tensor(truth)].sum()
        assert out["unit_nll"].item() == pytest.approx(want.item(), rel=1e-4), matching


def test_omni_loss_is_the_same_in_a_padded_shape(kg):
    """A group-unit plan lays its steps out in size-class shapes (`canonical`), larger than the fitted ones: padding
    is inert, so the loss and its gradient on a batch are the same in a shape with every capacity grown (token rows,
    chunks, units and queries included), to summation order."""
    from casmi.e2s.kpack import SNAPPED
    from casmi.forward.model import ForwardConfig
    from casmi.omni.model import OmniConfig, OmniLoss, OmniModel

    store, ps, g, lists, us, nll, sh = unit_batch(kg)
    # Q's slots: a spectrum once per query that holds it, so room for every instance's own.
    sh = dataclasses.replace(sh, queries=8, raw_peaks=True, uspectra=sh.spectra,
                             upeaks=sh.spectra * int(np.diff(ps.off).max()))
    grow = {d: getattr(sh, d) * 3 // 2 + 64 for d in SNAPPED}
    rows, chunks = sh.rows + 3, sh.chunks + 5  # fragments and pair codes as `build_plan` sizes them from these
    big = dataclasses.replace(sh, **grow, rows=rows, atoms=rows * sh.row_len, codes=rows * sh.row_len**2,
                              chunks=chunks, frags=chunks * sh.chunk_len, units=sh.units + 2, queries=sh.queries + 64)
    assert big.frags > sh.frags and big.codes > sh.codes
    raw = np.diff(ps.off).astype(np.int32)
    mc = ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=int(ps.adduct_id.max()) + 1)
    torch.manual_seed(0)
    net = OmniModel(OmniConfig(mc, matching="donor", query=True, prior="head", prior_hidden=16))
    outs, grads = [], []
    for shape in (sh, big):
        v = shape.views(OmniCollator(store, ps, shape, g, lists, raw_peaks=raw)(nll, us)["buf"])
        out = OmniLoss(net, shape, 8)(v)
        net.zero_grad()
        (out["nll"] + out["unit_nll"] + out["ce"] + out["qce"] + out["prior_ce"]).backward()
        outs.append(out)
        grads.append({n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None})
    for k in ("nll", "n_nll", "unit_nll", "n_unit_nll", "ce", "qce", "prior_ce", "units", "top1"):
        torch.testing.assert_close(outs[1][k], outs[0][k], rtol=1e-5, atol=1e-6, msg=k)
    assert grads[0].keys() == grads[1].keys() and len(grads[0]) > 10
    for n, t in grads[0].items():
        torch.testing.assert_close(grads[1][n], t, rtol=1e-4, atol=1e-6, msg=n)


def test_group_plan_shapes_are_size_classes_over_the_fitted_plan(kg, monkeypatch):
    """A group-unit plan's shapes: every fitted capacity a size class (`SIZE_BITS`), the counts multiples of 64, none
    below the fitted plan's (bits past any count: each value its own class); atoms, fragments and pair codes what
    the rows and chunks hold; the pair budget the run's. The steps are the fitted plan's, each collated in its
    shape."""
    from casmi.e2s.kpack import SIZE_BITS, SNAPPED, size_class

    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    cfg = group_cfg(rank_pairs=15_000, unit_epochs=2.0, query=True, read_layout="query", members=3)
    bits = {d: SIZE_BITS[d] for d in (*SNAPPED, "units", "queries", "rows", "chunks")}  # a plan's (no read's alone)
    plan = odata.build_plan(cfg, g, ct, lists)
    for d in SIZE_BITS:  # in place: `kpack.canonical` and `build_plan` read the one table
        monkeypatch.setitem(SIZE_BITS, d, 63)
    fitted = odata.build_plan(cfg, g, ct, lists)
    assert plan.rank.digest() == fitted.rank.digest() and plan.nll.digest() == fitted.nll.digest()
    assert fitted.comb_shapes != plan.comb_shapes
    top = fitted.comb_shapes[-1]
    for sh in plan.comb_shapes:
        assert sh.pairs == top.pairs and sh.atoms == sh.rows * sh.row_len
        assert sh.frags == sh.chunks * sh.chunk_len and sh.codes == sh.rows * sh.row_len**2
        for d, b in bits.items():
            x = getattr(sh, d)
            assert size_class(x, b) == x and (d in ("rows", "chunks", "units") or x % 64 == 0), (d, x)
            assert d in ("rows", "chunks") or x >= getattr(top, d), (d, x)
    assert max(sh.chunks for sh in plan.comb_shapes) >= top.chunks and max(sh.rows for sh in plan.comb_shapes) >= top.rows
    raw = np.diff(ps.off).astype(np.int32)
    coll = [OmniCollator(store, ps, sh, g, lists, raw_peaks=raw) for sh in plan.comb_shapes]
    for s in range(len(plan.rank.ends)):
        coll[int(plan.comb_bucket[s])](plan.nll.batch(s), plan.rank.batch(s), step=s)  # raises past any capacity


def test_a_pinned_plan_keeps_its_steps_in_the_pinned_shapes(kg, tmp_path):
    """`--pin-shapes`: the group plan's steps are packed as without the pin (same digests), then each goes to the
    smallest pinned shape holding its chunks and rows, and collates there; every other capacity grows to the pin's.
    A pin any step overflows raises instead of truncating."""
    import json

    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    kw = dict(rank_pairs=15_000, unit_epochs=2.0, query=True, read_layout="query", members=3)
    own = odata.build_plan(group_cfg(**kw), g, ct, lists)
    # The union of a bigger sibling's shapes: one more molecule class, every bucket's rows and chunks grown.
    grown = tuple(dataclasses.replace(sh, mols=sh.mols + 64, rows=sh.rows + 8, atoms=(sh.rows + 8) * sh.row_len,
                                      codes=(sh.rows + 8) * sh.row_len**2, chunks=sh.chunks + 32,
                                      frags=(sh.chunks + 32) * sh.chunk_len) for sh in own.comb_shapes)
    path = tmp_path / "pin.json"
    path.write_text(json.dumps({"comb_shapes": [dataclasses.asdict(sh) for sh in grown]}))
    plan = odata.build_plan(group_cfg(**kw, pin_shapes=str(path)), g, ct, lists)
    assert plan.rank.digest() == own.rank.digest() and plan.nll.digest() == own.nll.digest()
    assert plan.comb_shapes == grown and plan.info["comb"]["pinned"] == str(path)
    # Each pinned bucket holds its own bucket's steps, so a step lands there or in a smaller one that also holds it.
    assert (plan.comb_bucket <= own.comb_bucket).all()
    raw = np.diff(ps.off).astype(np.int32)
    coll = [OmniCollator(store, ps, sh, g, lists, raw_peaks=raw) for sh in plan.comb_shapes]
    for s in range(len(plan.rank.ends)):
        coll[int(plan.comb_bucket[s])](plan.nll.batch(s), plan.rank.batch(s), step=s)  # raises past any capacity
    small = [dataclasses.asdict(dataclasses.replace(sh, mols=sh.mols - 64)) for sh in own.comb_shapes]
    path.write_text(json.dumps(small))
    with pytest.raises(ValueError, match="mols"):
        odata.build_plan(group_cfg(**kw, pin_shapes=str(path)), g, ct, lists)
    top = own.comb_shapes[-1]  # every capacity but chunks the plan's largest: steps overflow on chunks alone
    tight = [dataclasses.asdict(dataclasses.replace(top, chunks=1, frags=top.chunk_len))]
    path.write_text(json.dumps(tight))
    with pytest.raises(ValueError, match="steps need up to"):
        odata.build_plan(group_cfg(**kw, pin_shapes=str(path)), g, ct, lists)


def test_query_slots_keep_each_query_contiguous_and_point_at_its_spectra(kg):
    _, store, ps, g, _, _ = kg
    nll = (a(0, 1, 3), a(0, 2, 4, 6), a(0, 1, 3, 4, 3, 5))  # rows 0, 1, 3; row 3 shares spectrum 3 with row 1
    n_mol = np.repeat(nll[0], np.diff(nll[1]))
    rs = holding_shape(store, ps, n_mol, nll[2])
    sh = OmniShape(**dataclasses.asdict(rs) | {"queries": 4, "uspectra": 8, "spectra": 8, "upeaks": 2 * rs.upeaks})
    raw = np.diff(ps.off).astype(np.int32) * 3
    v = sh.views(OmniCollator(store, ps, sh, g, raw_peaks=raw)(nll)["buf"].numpy())
    q = np.repeat(np.arange(3), 2)
    slot = v["i_spec"][:6]
    assert v["n_omni"].tolist()[:2] == [3, 0]
    assert v["s_query"][slot].tolist() == q.tolist() and (np.diff(v["s_query"][: slot.max() + 1]) >= 0).all()
    assert slot.max() + 1 == 6  # (query, spectrum) slots: spectrum 3 twice, once per query
    np.testing.assert_array_equal(v["s_pmz"][slot], ps.precursor_mz[nll[2]])
    np.testing.assert_array_equal(v["s_peaks"][slot], np.diff(ps.off)[nll[2]])
    np.testing.assert_array_equal(v["s_raw_peaks"][slot], raw[nll[2]])
    with pytest.raises(ValueError, match="contiguous"):
        odata.write_slots(v, ps, a(0, 1, 2), a(0, 1, 0), 2, sh)  # query 0 resumes after query 1
    with pytest.raises(BatchOverflow, match="queries"):
        odata.write_slots(v, ps, a(0, 1), a(0, 1), 5, sh)


def test_omni_universe_holds_every_unit_instance(kg):
    _, store, ps, g, lists, _ = kg
    keys = odata.omni_universe(g, lists, "all")
    ct = CostTables(store, ps, None)
    for e in range(3):
        us, _ = unit_epoch(g, lists, ct, UnitConfig(members=3, cands=8, delete_share=0.5), e)
        i_mol, i_spec, *_ = unit_instances(us, lists)
        assert np.isin(ktrain.keys_of(i_mol, i_spec), keys).all()
    assert len(keys) == len(np.unique(keys)) and not np.isin(
        ktrain.keys_of(np.repeat(g.row[g.held], 1), g.spec[g.spec_off[np.flatnonzero(g.held)]]), keys).all()


def test_unit_keys_are_an_epochs_instances_and_fewer_than_the_universe(kg):
    """A plan-scoped count (`train.OConfig.count_scope`): the epoch's own instances, which the universe holds, and
    the same whatever edges the cost tables carry (units read fragments, not edges)."""
    _, store, ps, g, lists, _ = kg
    ucfg = UnitConfig(members=3, cands=8, delete_share=0.5, spectra_per_mol=1)
    us, _ = unit_epoch(g, lists, CostTables(store, ps, None), ucfg, 0)
    keys = odata.unit_keys(us, lists)
    i_mol, i_spec, *_ = unit_instances(us, lists)
    assert np.array_equal(keys, np.unique(ktrain.keys_of(i_mol, i_spec)))
    universe = odata.omni_universe(g, lists, "all")
    assert np.isin(keys, universe).all() and len(keys) < len(universe)


def test_epoch_keys_are_every_instance_the_epochs_steps_read(kg):
    """A plan-scoped count holds every instance the packer is given for the epoch, its solo members' with its units'
    (a count of the units alone left the solos' instances out)."""
    _, store, ps, g, lists, _ = kg
    ucfg = UnitConfig(members=3, cands=8, delete_share=0.5, spectra_per_mol=1)
    ct = CostTables(store, ps, None)
    for solos in (False, True):
        items = odata.epoch_items(g, lists, ct, ucfg, 0, solos)
        i_mol, i_spec, *_ = odata.epoch_parts(items, lists, False)
        keys = odata.epoch_keys(items, lists)
        assert np.array_equal(keys, np.unique(ktrain.keys_of(i_mol, i_spec)))
    assert len(items["solo"][0]) and len(keys) > len(odata.unit_keys(items["units"], lists))

def test_single_dataset_units_never_mix_classes_and_draw_spectrum_counts(kg):
    """With `single_dataset`, group 0's e180 members (100, 101) form a unit of their own and its lone other member
    (102) none; group 2 (105, 106, neither e180) stays whole. Drawn spectrum counts follow the weights, capped by a
    member's spectra; the instances stay in the omni universe (no recount: units only subset it)."""
    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    e180 = np.isin(g.mol_id, [100, 101])
    g2 = dataclasses.replace(g, e180=e180)
    keys = odata.omni_universe(g2, lists, "all")
    nspec = np.diff(g.spec_off)
    for e in range(4):
        us, counts = unit_epoch(g2, lists, ct, UnitConfig(members=3, cands=8, single_dataset=True,
                                                          spectra_counts=(0, 1, 1)), e)
        units = {(int(us.group[u]), frozenset(g.mol_id[us.member[us.m_off[u] : us.m_off[u + 1]]].tolist()))
                 for u in range(len(us))}
        assert units == {(0, frozenset({100, 101})), (2, frozenset({105, 106}))}
        for u in range(len(us)):  # one class a unit
            assert len(set(e180[us.member[us.m_off[u] : us.m_off[u + 1]]].tolist())) == 1
        assert counts["members_dropped_dataset"] == 1
        k = np.diff(us.spec_off)
        assert ((k == np.minimum(2, nspec[us.member])) | (k == np.minimum(3, nspec[us.member]))).all()
        i_mol, i_spec, *_ = unit_instances(us, lists)
        assert np.isin(ktrain.keys_of(i_mol, i_spec), keys).all()
    us, _ = unit_epoch(g2, lists, ct, UnitConfig(members=3, cands=8), 0)  # off: group 0 whole
    assert sorted(g.mol_id[us.member[us.m_off[u] : us.m_off[u + 1]]].tolist() for u in range(len(us)))[0] == [100, 101, 102]


POISON = 0xA5


def omni_fields(sh: OmniShape) -> set[str]:
    """The fields the omni contract adds to `KShape`'s (which the collator must write in full)."""
    base = ktrain.KShape(**{f: getattr(sh, f) for f in ktrain.KShape.__dataclass_fields__}).layout()[0]
    return set(sh.layout()[0]) - set(base)


@pytest.mark.parametrize("units", [True, False])
@pytest.mark.parametrize("queries", [True, False])
def test_every_omni_field_is_written_in_full(kg, units, queries):
    """Collated into a poisoned buffer, every field the omni contract adds (`OmniShape` less `KShape`), every slot
    field and every field `RaggedCollator` writes in full holds no poison byte: padding included, for unit and NLL-only batches, with and
    without queries; two steps' dropout bits differ and a step's are redrawn the same."""
    from casmi.e2s.kpack import RaggedCollator

    store, ps, g, lists, us, nll, sh = unit_batch(kg)
    # Slots: a spectrum in two queries is two slots (the plan's summed stream limits hold them; this shape is fitted).
    extra = {"queries": 16 if queries else 0, "drop": True, "prior_inputs": True, "weighted": units,
             "uspectra": 2 * sh.uspectra, "upeaks": 2 * sh.upeaks}
    sh = dataclasses.replace(sh, **extra) if units else OmniShape(**dataclasses.asdict(sh) | extra | {"units": 0,
                                                                                                       "members": 1})
    sh = dataclasses.replace(sh, raw_peaks=True)  # the kinetics shapes' flag; queries imply it
    raw = np.diff(ps.off).astype(np.int32) + 7
    n_rows = len(store)
    oc = OmniCollator(store, ps, sh, g, lists, prior=(np.arange(n_rows, dtype=np.uint8), np.ones(n_rows, np.float32)),
                      raw_peaks=raw, dropout=0.5, seed=0)
    with pytest.raises(ValueError, match="for its step"):
        oc(nll, us if units else None)
    # Every slot field (s_*) too: with queries the slot writer owns them, and an index field's padding is gathered.
    want = omni_fields(sh) | set(RaggedCollator.SMALL) | {f for f in sh.layout()[0] if f.startswith("s_")}
    assert {"s_drop", "m_class", "m_lit"} <= want and ("s_query" in want) == ("n_omni" in want) == queries
    drops = []
    for step in (3, 4, 3):
        buf = np.full(oc.nbytes, POISON, np.uint8)
        v = sh.views(oc(nll, us if units else None, buf, step=step)["buf"].numpy())
        for f in sorted(want):
            assert not (v[f].reshape(-1).view(np.uint8) == POISON).all(axis=-1 if v[f].ndim == 0 else None), f
            b = v[f].reshape(-1).view(np.uint8).reshape(v[f].size, -1) if v[f].size else np.zeros((0, 1), np.uint8)
            assert not (b == POISON).all(1).any(), f"{f}: an element still poisoned"
        drops.append(v["s_drop"].copy())
        if "s_raw_peaks" in v:
            slot = v["i_spec"][: 2 + (len(unit_instances(us, lists)[0]) if units else 0)]
            spec = np.r_[nll[2], unit_instances(us, lists)[1]] if units else nll[2]
            assert np.array_equal(v["s_raw_peaks"][slot], raw[spec])
    assert np.array_equal(drops[0], drops[2]) and not np.array_equal(drops[0], drops[1])
    assert set(np.unique(drops[0])) <= {0, 2, 4, 6}  # `DROP_BITS`: the domain's and the adduct's, no library bit
    assert all(0.3 < ((drops[0] & bit) > 0).mean() < 0.7 for bit in DROP_BITS.values())


def test_read_collation_is_raggeds_plus_raw_peaks(kg):
    """A kinetics read batch: `RaggedCollator`'s buffer where it writes, every slot field written in full (padding
    0), each slot's raw count its spectrum's; plain read shapes only."""
    from casmi.e2s.kpack import RaggedCollator

    _, store, ps, _, _, _ = kg
    i_mol, i_spec = a(0, 0, 1, 2), a(2, 0, 1, 2)
    rs = holding_shape(store, ps, i_mol, i_spec)
    sh = OmniShape(**dataclasses.asdict(rs) | {"uspectra": 2 * rs.uspectra, "raw_peaks": True})
    raw = np.diff(ps.off).astype(np.int32) + 7
    rc = odata.ReadCollator(store, ps, sh, raw)
    v = sh.views(rc(i_mol, i_spec, np.full(rc.nbytes, POISON, np.uint8))["buf"].numpy())
    ref = sh.views(RaggedCollator(store, ps, sh)(i_mol, i_spec, np.zeros(rc.nbytes, np.uint8))["buf"].numpy())
    specs = np.unique(i_spec)
    assert np.array_equal(v["s_raw_peaks"][: len(specs)], raw[specs]) and not v["s_raw_peaks"][len(specs):].any()
    for f in {f for f in sh.layout()[0] if f.startswith("s_")} | set(RaggedCollator.SMALL):
        b = v[f].reshape(-1).view(np.uint8).reshape(v[f].size, -1)
        assert not (b == POISON).all(1).any(), f"{f}: an element still poisoned"
        if f != "s_raw_peaks":
            np.testing.assert_array_equal(v[f], ref[f], err_msg=f)
    # With lattice rows: each instance's own (selected plus sampled), drawn from its keys, so every read the same.
    from casmi.omni.lattice import Lattice

    n = Lattice(store, ps, sh.lattice_sample).counts(i_mol, i_spec)
    lt = odata.ReadCollator(store, ps, dataclasses.replace(sh, lattice=int(n.sum()) + 8), raw)
    x, y = (lt(i_mol, i_spec)["buf"].numpy() for _ in range(2))
    w = lt.shape.views(x)
    assert np.array_equal(x, y) and np.array_equal((w["i_lattice"] + w["i_lattice_rest"])[: len(n)], n)
    assert not w["lattice_mass"][n.sum():].any()
    with pytest.raises(ValueError, match="raw peak counts"):
        odata.ReadCollator(store, ps, sh)
    with pytest.raises(ValueError, match="plain read shape"):
        odata.ReadCollator(store, ps, dataclasses.replace(sh, drop=True), raw)


def test_lattice_counts_bound_every_step_and_collate_whole(kg, setup, tmp_path):  # noqa: F811
    """Prepared lattice counts (`count_lattice`, over worker processes) are `Lattice.counts`; the plan's lattice
    capacities hold every step (NLL and combined, rank units: group units have no lattice rows); each step collates its instances' rows whole (selected plus
    sampled: the prepared counts), its draws a function of the step, and a fresh batch holds no non-finite number
    anywhere."""
    from test_e2s_kpack import ORDER

    from casmi.e2s.kpack import pack_store
    from casmi.omni.lattice import Lattice

    _, _, ps, g, lists, _ = kg
    store_dir = tmp_path / "packed"
    pack_store([(setup[0], i) for i in ORDER], store_dir)
    store = odata.PackedStore(store_dir)
    ps.save(tmp_path / "spectra")
    ps = PackedSpectra.load(tmp_path / "spectra")
    cfg = toy_cfg(arm="full")
    ct = CostTables(store, ps, None)
    keys = ktrain.kgroups_universe(g, SimpleNamespace(sets={"kg": SimpleNamespace(keys=np.zeros(0, np.int64))}), cfg)
    n = odata.count_lattice(store_dir, tmp_path / "spectra", keys, 8, workers=2, chunk=7, log=lambda m: None)
    assert np.array_equal(n, Lattice(store, ps, 8).counts(keys >> 32, keys & 0xFFFFFFFF)) and n.sum() > 0
    np.savez(tmp_path / "lattice.npz", keys=keys, lattice=n, sample=np.int64(8))
    lc = odata.LatticeCounts(tmp_path / "lattice.npz")
    plan = odata.build_plan(cfg, g, ct, lists, lc)
    assert plan.nll_shape.lattice > 0 and all(sh.lattice > 0 for sh in plan.comb_shapes)
    assert plan.info["lattice"]["nll"] == plan.nll_shape.lattice and plan.nll_shape.lattice_sample == 8
    coll = [OmniCollator(store, ps, sh, g, lists) for sh in plan.comb_shapes]
    for s in range(cfg.boundary):
        b = int(plan.comb_bucket[s])
        sh, nll, us = plan.comb_shapes[b], plan.nll.batch(s), plan.rank.batch(s)
        v = sh.views(coll[b](nll, us, step=s)["buf"].numpy())
        r_mol, r_spec, *_ = ktrain.rank_instances(g, *us)
        i_mol, i_spec, _ = ktrain.nll_instances(*nll)
        want = lc(np.r_[i_mol, r_mol], np.r_[i_spec, r_spec])
        got = v["i_lattice"] + v["i_lattice_rest"]  # selected + sampled rows: the prepared count
        assert np.array_equal(got[: len(want)], want) and not got[len(want):].any()
        assert (v["i_lattice_rest"] <= v["i_lattice_unseen"]).all() and not v["i_lattice_unseen"][len(want):].any()
        assert not v["lattice"][want.sum():].any() and not v["lattice_mass"][want.sum():].any()
        ns = len(np.unique(np.r_[i_spec, r_spec]))
        for f, x in v.items():
            if x.dtype.kind == "f":  # real slots encode absence as NaN (s_ce's energies, s_carrier_mass): theirs
                assert np.isfinite(x[ns:] if f.startswith("s_") else x).all(), f
    sh, nll, us = plan.comb_shapes[int(plan.comb_bucket[0])], plan.nll.batch(0), plan.rank.batch(0)
    c = coll[int(plan.comb_bucket[0])]
    assert np.array_equal(c(nll, us, step=0)["buf"].numpy(), c(nll, us, step=0)["buf"].numpy())
    with pytest.raises(KeyError, match="lattice"):
        lc(np.array([10**6]), np.array([0]))


@pytest.mark.gpu
def test_lattice_edges_count_the_lattice_rows(kg, setup, tmp_path):  # noqa: F811
    """`train.count_lattice_edges`: per key the edges over formula and selected lattice rows (and their isotope
    sub-rows), so never fewer than the formula rows' alone (`isotope_rows`, rung 2's count), and more where a
    selected lattice row annotates a peak."""
    from test_e2s_kpack import ORDER

    from casmi.e2s.kpack import pack_store
    from casmi.forward.isotopes import ISOTOPES
    from casmi.forward.kinetics import adduct_tables, isotope_rows
    from casmi.omni import train as otrain

    _, _, ps, g, lists, _ = kg
    store_dir = tmp_path / "packed"
    pack_store([(setup[0], i) for i in ORDER], store_dir)
    store = odata.PackedStore(store_dir)
    ps.save(tmp_path / "spectra")
    ps = PackedSpectra.load(tmp_path / "spectra")
    names = tuple(setup[1].adducts.names)
    keys = odata.omni_universe(g, lists, "all")
    n = odata.count_lattice(store_dir, tmp_path / "spectra", keys, 8, workers=1, log=lambda m: None)
    np.savez(tmp_path / "lattice.npz", keys=keys, lattice=n, sample=np.int64(8))
    cfg = toy_cfg(arm="full", emission="kinetics", lattice=True, workers=0, count_pairs=20_000)
    lat = otrain.count_lattice_edges(store, ps, keys, odata.LatticeCounts(tmp_path / "lattice.npz"), cfg,
                                     tmp_path / "e_lat.npz", lambda m: None, names)
    tabs = adduct_tables(names)
    carrier, has = (torch.as_tensor(tabs[k], device="cuda") for k in ("carrier", "has_carrier"))
    iso = torch.as_tensor(ISOTOPES, device="cuda")  # made before the count's capture: a host copy inside breaks it
    rows = lambda bx: isotope_rows(bx, carrier, has, iso)  # noqa: E731
    ktrain.count_universe(store, ps, keys, cfg, tmp_path / "e_iso.npz", lambda m: None, rows)
    a, b = np.load(tmp_path / "e_lat.npz")["edges"], np.load(tmp_path / "e_iso.npz")["edges"]
    assert lat["lattice_cap"] >= n.sum() // max(lat["batches"], 1) and (a >= b).all() and (a > b).any()


def test_store_counts_mark_the_store_cut(tmp_path, monkeypatch, kg):
    """A spectrum the corpus holds at its own cap (512) reads as cut (513 > any kept count); the rest as they are."""
    import casmi.spectra

    _, _, ps, _, _, _ = kg
    n = len(ps.off) - 1
    counts = np.r_[np.arange(n - 1) + 3, 512]
    (tmp_path / "spectra_store").mkdir()
    np.save(tmp_path / "spectra_store/peak_off.npy", np.r_[0, np.cumsum(counts)])
    monkeypatch.setattr(casmi.spectra, "CORPUS", tmp_path)
    got = odata.store_peak_counts(ps)
    assert got.tolist() == [*counts[:-1].tolist(), 513]
    assert odata.store_peak_counts(ps, tmp_path / "spectra_store").tolist() == got.tolist()  # a store given by path
    np.save(tmp_path / "spectra_store/peak_off.npy", np.r_[0, np.cumsum(counts[:-1])])
    with pytest.raises(ValueError, match="not its rows"):
        odata.store_peak_counts(ps)


def test_unit_shape_rows_place_every_unit_and_overflow_is_signalled(kg):
    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    ucfg = UnitConfig(members=3, cands=8, delete_share=0.0)
    us, _ = unit_epoch(g, lists, ct, ucfg, 0)
    L = int(ct.atoms.max()) + 1  # the largest molecule fills a row
    rows = odata.unit_rows(us, lists, ct, L)
    assert rows >= 2
    from casmi.e2s.kpack import first_fit

    for u in range(len(us)):
        mols, _ = first_unique(lists.row[us.col[us.c_off[u] : us.c_off[u + 1]]])
        assert (first_fit(ct.atoms[mols] + 1, L, rows)[0] >= 0).all()
    tiny = np.ones(len(ktrain.COSTS) + 1, np.int64)
    with pytest.raises(odata.UnitOverflow) as e:
        odata.pack_units(g, lists, ct, ucfg, tiny, 1, 8, 3)
    assert e.value.epoch == 0


@pytest.mark.parametrize("workers", [0, 2])
def test_step_batches_read_ahead_is_the_units_and_leaves_the_batches_as_they_are(kg, tmp_path, workers, monkeypatch):
    """`OmniStepBatches` over unit steps (spectra memory-mapped, as a run maps them): with read-ahead (the default)
    the same bytes in the same order as without, each step's dropout bits its own; in one process it asks for
    exactly each step's instances (its NLL item and its units' rows and spectra)."""
    from torch.utils.data import DataLoader

    store, ps, g, lists, us, nll, sh = unit_batch(kg, drop=True)
    ps.save(tmp_path)
    ps = PackedSpectra.load(tmp_path)
    plan = SimpleNamespace(nll=SimpleNamespace(batch=lambda s: nll), rank=SimpleNamespace(batch=lambda s: us),
                           comb_bucket=np.zeros(16, np.int64))
    collates = [OmniCollator(store, ps, sh, g, lists, dropout=0.5, seed=0)]

    def run(ahead):
        ds = odata.OmniStepBatches(plan, collates, 3, 9, True, read_ahead=ahead)
        return [(int(s), int(b), x["buf"].numpy().tobytes()) for s, b, x in DataLoader(ds, batch_size=None, num_workers=workers)]

    want = run(False)
    assert [s for s, *_ in want] == list(range(3, 9)) and want[0][2] != want[1][2]  # the steps' own dropout bits
    assert run(True) == want
    asked = []
    monkeypatch.setattr(store, "read_ahead", lambda rows: asked.append(("rows", np.unique(rows).tolist())))
    monkeypatch.setattr(ps, "read_ahead", lambda specs: asked.append(("specs", np.unique(specs).tolist())))
    assert len(list(odata.OmniStepBatches(plan, collates, 3, 5, True))) == 2
    r_mol, r_spec, *_ = unit_instances(us, lists)
    rows = np.unique(np.r_[np.repeat(nll[0], np.diff(nll[1])), r_mol]).tolist()
    specs = np.unique(np.r_[nll[2], r_spec]).tolist()
    assert asked == [("rows", rows), ("specs", specs)] * 2


def test_query_cells_refuse_terms_that_are_not_per_query():
    cell, query, row, spec = a(0, 0, 1, 1), a(0, 0, 0, 0), a(5, 5, 6, 6), a(3, 4, 3, 4)
    qc = odata.QueryCells.of_terms(cell, query, row, spec)
    assert qc.cell.tolist() == [0, 1] and qc.row.tolist() == [5, 6] and qc.spec.tolist() == [3, 4]
    with pytest.raises(ValueError, match="every spectrum"):  # cell 1 lacks spectrum 4 of its query
        odata.QueryCells.of_terms(a(0, 0, 1), a(0, 0, 0), a(5, 5, 6), a(3, 4, 3))
    with pytest.raises(ValueError, match="every spectrum"):  # cell 1 under two queries
        odata.QueryCells.of_terms(a(0, 1, 1), a(0, 0, 1), a(5, 6, 6), a(3, 3, 4))
    # A repeated spectrum (a donor read's matched spectra) is kept, once per repeat, if every cell repeats it.
    qc = odata.QueryCells.of_terms(a(1, 0, 0, 1, 0, 1), a(0, 0, 0, 0, 0, 0), a(6, 5, 5, 6, 5, 6), a(3, 3, 4, 4, 3, 3))
    assert qc.cell.tolist() == [0, 1] and qc.spec.tolist() == [3, 3, 4] and qc.spec_off.tolist() == [0, 3]
    with pytest.raises(ValueError, match="every spectrum"):  # cell 1 repeats spectrum 3, cell 0 does not
        odata.QueryCells.of_terms(a(0, 0, 1, 1, 1), a(0, 0, 0, 0, 0), a(5, 5, 6, 6, 6), a(3, 4, 3, 3, 4))


@pytest.mark.parametrize("queries", [False, True])
def test_query_read_units_hold_each_query_whole_and_encode_its_cells(kg, queries):
    """Three queries (cells 10..; query 1 has more cells than C, so two units) packed as one batch: each instance
    its cell's row against one of its query's spectra, in its unit's grid cell; per unit its column count and per
    column its molecule; with Q the slots per (query, spectrum), a query's two units sharing them."""
    _, store, ps, _, _, _ = kg
    C = 3
    # query: (spectra, rows of its cells)
    spec = {0: [0, 2], 1: [1], 2: [2, 3]}
    rows = {0: [0, 1], 1: [2, 3, 4, 0], 2: [1]}
    terms = [(10 + 10 * q + i, q, r, s) for q in spec for i, r in enumerate(rows[q]) for s in spec[q]]
    cell, query, row, sp = (np.array(x, np.int64) for x in zip(*terms, strict=True))
    qc = odata.QueryCells.of_terms(cell, query, row, sp)
    rs = odata.QueryReadSet("t", store, ps, qc, C)
    assert rs.u_query.tolist() == [0, 1, 1, 2] and np.diff(rs.u_off).tolist() == [2, 3, 1, 1]
    rs.ends = a(len(rs))
    base = holding_shape(store, ps, rs.i_mol, rs.i_spec)
    sh = OmniShape(**dataclasses.asdict(base) | {"units": 4, "cands": C, "queries": 4 if queries else 0,
                                                 "uspectra": 2 * base.uspectra, "upeaks": 2 * base.upeaks,
                                                 "raw_peaks": True})
    raw = np.diff(ps.off).astype(np.int32) + 5
    collate = odata.QueryReadCollator(store, ps, sh, raw)
    assert "slot_spec" not in collate(rs, 0)
    batch = collate(rs, 0, include_physical_slots=True)
    v = sh.views(batch["buf"].numpy())
    n = len(rs.i_mol)
    assert v["n"][1] == n and v["q_n"][:4].tolist() == [2, 3, 1, 1] and not v["q_n"][4:].any()
    assert not v["i_nll"].any() and (v["i_cell"][n:] == 4 * C).all()
    ids, pos = rs.cells_of(0)
    by_pos = dict(zip(pos.tolist(), ids.tolist(), strict=True))
    mols = first_unique(rs.i_mol)[0]
    for t in range(n):  # every instance: its cell's row, a spectrum of the cell's query
        c = by_pos[int(v["i_cell"][t])]
        assert mols[v["i_mol"][t]] == row[cell == c][0] == rs.i_mol[t]
        assert rs.i_cell[t] == c and rs.i_spec[t] in spec[int(query[cell == c][0])]
    for p, c in by_pos.items():
        assert mols[v["q_mol"][p]] == row[cell == c][0]
    if queries:
        assert v["n_omni"].tolist()[:2] == [3, 4] and v["q_query"][:4].tolist() == [0, 1, 1, 2]
        slot = v["i_spec"][:n]
        np.testing.assert_array_equal(batch["slot_spec"][slot], rs.i_spec)
        q_of = rs.u_query[np.searchsorted(rs.item_off, np.arange(n), side="right") - 1]
        assert v["s_query"][slot].tolist() == q_of.tolist()
        np.testing.assert_array_equal(v["s_pmz"][slot], ps.precursor_mz[rs.i_spec])
        assert slot.max() + 1 == sum(len(x) for x in spec.values())  # query 1's two units share its one slot
        np.testing.assert_array_equal(v["s_raw_peaks"][slot], raw[rs.i_spec])
    with pytest.raises(BatchOverflow, match="units"):
        odata.QueryReadCollator(store, ps, dataclasses.replace(sh, units=3), raw)(rs, 0)
    with pytest.raises(ValueError, match="per-query read shape"):
        odata.QueryReadCollator(store, ps, dataclasses.replace(sh, drop=True), raw)


def test_augmented_steps_read_each_spectrum_as_its_drawn_acquisition(kg, tmp_path):
    """With the augmentation on (`casmi.omni.acquire`), a prior that loses nothing leaves a step byte for byte; a
    floored one thins its spectra (never past the base pack's peaks: the plan's capacities stand), draws a step's
    variants from the step alone, and reads each spectrum alike in every slot."""
    from casmi.omni import acquire as aq

    store, ps, g, lists, us, nll, sh = unit_batch(kg)
    ps.save(tmp_path / "spectra")
    src = tmp_path / "store"  # a source store recording the packed peaks (intensity is w ** (1 / power))
    src.mkdir()
    np.save(src / "peak_off.npy", np.asarray(ps.off))
    np.save(src / "intensity.npy", (np.asarray(ps.w, np.float64) ** (1 / aq.PEAK_POWER)).astype(np.float32))
    aq.build(tmp_path / "spectra", tmp_path / "acq", src, chunk=5, log=lambda _: None)
    ps = PackedSpectra.load(tmp_path / "spectra")

    def collate(prior, step=2):
        acq = None if prior is None else aq.Acquire.load(tmp_path / "acq", tmp_path / "spectra", **prior)
        return OmniCollator(store, ps, sh, g, lists, acquire=acq)(nll, us, step=step)["buf"].numpy()

    none = {"broad": 1.0, "floor_range": (1e-30, 1e-30), "cap_range": (1e9, 1e9), "width_max": 0.0, "scatter_max": 0.0}
    base = collate(None)
    assert collate(none).tobytes() == base.tobytes()
    hard = {"broad": 1.0, "floor_range": (0.05, 0.05), "scatter_max": 0.0}
    thin, again, other = collate(hard), collate(hard), collate(hard, step=3)
    assert thin.tobytes() == again.tobytes() and thin.tobytes() != other.tobytes()
    b, t = sh.views(base), sh.views(thin)
    assert (t["s_peaks"] <= b["s_peaks"]).all() and t["s_peaks"].sum() < b["s_peaks"].sum()
    off = np.r_[0, np.cumsum(t["s_peaks"])]
    seen = {}
    for s in range(int((b["s_peaks"] > 0).sum())):
        key = b["p_mz"][np.r_[0, np.cumsum(b["s_peaks"])][s]:][: b["s_peaks"][s]].tobytes()
        got = (t["p_mz"][off[s]:off[s + 1]].tobytes(), t["p_w"][off[s]:off[s + 1]].tobytes())
        assert seen.setdefault(key, got) == got
    with pytest.raises(ValueError, match="step"):
        collate(hard, step=-1)


@pytest.mark.parametrize("cfg", [
    toy_cfg(arm="full"),  # rung 1's layout (no omni extras): rank units in phase A, the NLL shape alone in phase B
    group_cfg(rank_pairs=15_000, unit_epochs=2.0, cond_dropout=0.5),  # group units, each step's own dropout bits
], ids=["rank", "group"])
def test_stored_steps_are_the_live_loaders_byte_for_byte(kg, cfg, tmp_path, monkeypatch):
    """Every step of a plan stored (`startup.PackedSteps`, through loader workers as `prepare-startup` packs them)
    and read back (`Steps.batches` through a loader worker as `Run.steps` reads them, and `Steps.load`) is the
    buffer the live loader yields for it (`OmniStepBatches`, padding included: every buffer starts from zeros), in
    its phase's shape. A resume's staging reuses the store that covers it, and reads on in it. The store is keyed by
    the source that makes it alone (`startup.source_closure`, `startup.GLUE`): an edit to the model, the trainer's
    loop or the evaluation finds the same store; one to a collation module, another."""
    from torch.utils.data import DataLoader

    from casmi import receipt
    from casmi.omni import startup

    _, store, ps, g, lists, _ = kg
    plan = odata.build_plan(cfg, g, CostTables(store, ps, None), lists)
    sized = cfg.sized(plan)
    # The real binding's source parts; the toy run's inputs are not files the binding could list.
    monkeypatch.setattr(startup, "binding", lambda cfg: {"source": startup.source_closure(), "glue": startup.glue_source()})
    cache = startup.Cache(tmp_path, cfg)
    cache.path.mkdir()
    phases = [(b, e, r) for _, b, e, r in startup.phases(sized) if b < e]
    assert len(phases) == (2 if cfg.units == "rank" else 1)
    colls = {r: [OmniCollator(store, ps, sh, g, lists, dropout=cfg.cond_dropout, seed=cfg.seed)
                 for sh in (plan.comb_shapes if r else (plan.nll_shape,))] for _, _, r in phases}
    assert (cfg.units == "rank") == (not any(c.extras for cs in colls.values() for c in cs))

    def make():
        for b, e, r in phases:
            yield from DataLoader(startup.PackedSteps(plan, colls[r], b, e, r), batch_size=None, num_workers=2)

    stored = cache.save_steps(0, make, cfg, plan, sized)
    resumed = cache.save_steps(3, lambda: pytest.fail("a covered resume is not packed again"), cfg, plan, sized)
    assert resumed.first == 0 and resumed.stop == sized.steps and not (cache.path / "steps-3").exists()
    digest = receipt.file_digest

    def edited(*names):
        return lambda path: "edited" if Path(path).relative_to(startup.PACKAGE).as_posix() in names else digest(path)

    with monkeypatch.context() as m:
        m.setattr(receipt, "file_digest", edited("models/omni/model.py", "models/omni/train.py", "models/omni/evaluate.py",
                                                        "models/omni/query.py"))
        again = startup.Cache(tmp_path, cfg)
        assert again.path == cache.path
        again.save_steps(0, lambda: pytest.fail("an edit off the data path is not packed again"), cfg, plan, sized)
        m.setattr(receipt, "file_digest", edited("models/e2s/kpack.py"))
        assert startup.Cache(tmp_path, cfg).path != cache.path
        m.setattr(receipt, "file_digest", edited("models/omni/acquire.py"))  # applied by the collators, never imported
        assert startup.Cache(tmp_path, cfg).path != cache.path
    for b, e, r in phases:
        nbytes = [c.nbytes for c in colls[r]]
        got = list(DataLoader(stored.batches(b, e, nbytes), batch_size=None, num_workers=1))
        live = list(odata.OmniStepBatches(plan, colls[r], b, e, r))
        assert [s for s, _, _ in got] == [s for s, _, _ in live] == list(range(b, e))
        for (s, k, batch), (_, k_live, want) in zip(got, live, strict=True):
            assert k == k_live and torch.equal(batch["buf"], want["buf"]), s
            assert torch.equal(stored.load(s, nbytes[k]), want["buf"])
    with pytest.raises(ValueError, match="bytes where its shape has"):
        stored.load(0, int(stored.nbytes[0]) + 1)
    stored.bucket[-1] += 1
    with pytest.raises(ValueError, match="indexed by different plan buckets"):
        stored.check(plan, sized)
    (stored.path / "steps.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="changed"):
        cache.open_steps(0)


def test_registered_likelihood_repeats_keep_the_original_donor_item():
    from types import SimpleNamespace

    groups = SimpleNamespace(trains=np.array([True, True, False]), row=np.array([10, 20, 30]),
                             spec_off=np.array([0, 2, 4, 6]), spec=np.arange(6),
                             likelihood_repeats=np.array([3, 1, 3]))
    unit = SimpleNamespace(member=np.array([0]))
    cfg = odata.UnitConfig(spectra_counts=(4., 1.))
    rows, off, spec = odata.solo_epoch(groups, cfg, unit, 0)
    np.testing.assert_array_equal(np.sort(rows), [10, 10, 20])
    assert np.all((np.diff(off) >= 1) & (np.diff(off) <= 2))
    assert np.all(spec < 4)


def test_coverage_expands_public_views_without_changing_synthetic_views_or_scan_ownership(tmp_path):
    g, lists, ct = hand()
    path = tmp_path / "policy.npz"
    np.savez(path, tier=np.full(14, 2), adduct=np.r_[np.zeros(10, np.int8), 1, 1],
             minor=np.array([False, True]), cumulative=np.zeros((3, 3)))
    covered, _ = one_unit(g, lists, ct, coverage=str(path))
    assert np.diff(covered.spec_off).tolist() == [3, 3, 3]
    assert covered.spec.tolist() == list(range(9))
    capped, _ = one_unit(g, lists, ct, coverage=str(path), rank_pairs=48, delete_share=0.)
    assert np.diff(capped.spec_off).tolist() == [2, 2, 2]
    g.e180[:3] = True
    base, _ = one_unit(g, lists, ct)
    synthetic, _ = one_unit(g, lists, ct, coverage=str(path))
    np.testing.assert_array_equal(base.spec, synthetic.spec)
    np.testing.assert_array_equal(base.spec_off, synthetic.spec_off)
    got_off, got = odata.coverage_solo(g, a(3), a(0, 2), a(9, 10), str(path), np.random.default_rng(2))
    np.testing.assert_array_equal(got_off, [0, 2])
    np.testing.assert_array_equal(got, [10, 11])
