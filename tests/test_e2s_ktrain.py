"""The fragment-kinetics trainer (`casmi.e2s.ktrain`) and its reads (`casmi.e2s.kread`): whole-item packing against
`Costs.pack` and a brute-force recount, the model's split forward against `ForwardModel`, the collated rank fields,
the loss's CE and prior CE against a per-(row, spectrum) reference, and the read metrics on hand-built lists."""

from __future__ import annotations

import dataclasses

import numpy as np
import polars as pl
import pytest
import torch
from test_e2s_kpack import packed, setup  # noqa: F401  (module fixtures)

from casmi.e2s import kread
from casmi.e2s.gpumatch import RaggedModel, count_edges
from casmi.e2s.kpack import COSTS, INST_COSTS, Costs, PackedSpectra, RaggedCollator, RaggedShape, first_unique
from casmi.e2s.ktrain import (
    TOTALS,
    CostTables,
    Groups,
    KCollator,
    KConfig,
    KLoss,
    KNet,
    KRead,
    KShape,
    KStep,
    _pack_items,
    nll_instances,
    pack_items,
    rank_instances,
)
from casmi.forward.model import ForwardConfig, ForwardModel

C = 4  # the toy's longest list


@pytest.fixture(scope="module")
def toy(packed):  # noqa: F811
    """Two list groups over the packed toy store (rows 0-5; molecules 2, 0, 1, 0, 2, 1) and four R members."""
    store, spectra = packed
    ps = PackedSpectra.build(spectra, max_peaks=64)
    a = lambda *x: np.array(x, np.int64)  # noqa: E731
    g = Groups(mol_id=a(100, 101, 102, 103), row=a(0, 1, 2, 4), list_row=a(0, 1, 2, 4), group=a(0, 0, 1, 1),
               is_r=np.ones(4, bool), held=np.zeros(4, bool), e180=np.zeros(4, bool), spec_off=a(0, 3, 5, 8, 9),
               spec=a(0, 1, 2, 3, 4, 6, 7, 8, 5), truth_pos=a(0, 1, 2, 1), g_off=a(0, 4, 7), l_row=a(0, 1, 3, 2, 5, 4, 2),
               l_kind=a(0, 0, 1, 2, 1, 0, 0), l_owner=a(100, 101, -1, -1, -1, 103, 102),
               l_drawn=np.array([0, 1, 0, 1, 0, 0, 1], bool))
    return store, ps, g, len(spectra.adducts)


def holding_shape(store, ps, i_mol, i_spec) -> RaggedShape:
    """A shape holding all of these instances in one batch, edges counted."""
    costs = Costs.of(store, ps, i_mol, i_spec)
    budget = int(costs.inst[:, INST_COSTS.index("pairs")].sum())  # the pair budget: all of them
    probe = RaggedShape.fit(costs, budget, 1.0, 64, 16)
    v = probe.views(RaggedCollator(store, ps, probe)(i_mol, i_spec)["buf"])
    edges = count_edges(v, probe)[0][: len(i_mol)].numpy()
    return RaggedShape.fit(Costs.of(store, ps, i_mol, i_spec, edges), budget, 1.0, 64, 16)


def test_edge_archive_arrays_load_once_on_first_count_lookup(toy, tmp_path, monkeypatch):
    store, spectra, _, _ = toy
    path = tmp_path / "counts.npz"
    keys = (np.array([0, 1], np.int64) << 32) | np.array([0, 1], np.int64)
    np.savez(path, keys=keys, edges=np.array([17, 53], np.int32))
    with np.load(path) as archive:
        archive_type = type(archive)
    getitem = archive_type.__getitem__
    reads = []

    def count_read(archive, name):
        reads.append(name)
        return getitem(archive, name)

    monkeypatch.setattr(archive_type, "__getitem__", count_read)
    costs = CostTables(store, spectra, path)
    assert costs.atoms[0] > 0
    assert reads == []
    np.testing.assert_array_equal(costs.inst(np.array([1, 0, 1]), np.array([1, 0, 1]))[:, -1], [53, 17, 53])
    np.testing.assert_array_equal(costs.keys, keys)
    np.testing.assert_array_equal(costs.edges, [17, 53])
    assert reads == ["keys", "edges"]


def test_pack_items_of_single_instances_is_costs_pack(toy):
    """One instance per item and no item dimensions: the same batches and totals as `Costs.pack`, with and without
    token-row placement."""
    store, ps, _, _ = toy
    rng = np.random.default_rng(0)
    i_mol, i_spec = rng.integers(0, len(store), 40), rng.integers(0, len(ps.off) - 1, 40)
    costs, ct = Costs.of(store, ps, i_mol, i_spec), CostTables(store, ps, None)
    for limits, rows in ((np.r_[6, 10**6, 10**6, 10**6, 10**6, 10**6, 4, 10**6, 9, 10**6, 6000, 10**6, 10**6], 0),
                         (np.full(len(COSTS), 10**6), 2)):
        ends, totals = costs.pack(limits, rows, 64)
        e2, t2, over = pack_items(ct, i_mol, i_spec, np.arange(41), np.zeros((40, 0), np.int64), limits, rows, 64)
        assert len(ends) > 3 and np.array_equal(e2, ends) and np.array_equal(t2, totals) and not over.any()


def test_pack_items_keeps_items_whole_under_limits():
    """Random multi-instance items: every batch's totals, recounted with molecules and spectra once per batch, equal
    the packer's and stay under the limits, except a lone item flagged over."""
    rng = np.random.default_rng(1)
    n_mol, n_spec = 30, 50
    mol_cost, spec_cost = rng.integers(1, 9, (n_mol, 2)), rng.integers(1, 5, (n_spec, 1))
    lens = rng.integers(1, 7, 200)
    item_off = np.r_[0, np.cumsum(lens)]
    i_mol, i_spec = rng.integers(0, n_mol, item_off[-1]), rng.integers(0, n_spec, item_off[-1])
    inst_cost, item_cost = rng.integers(1, 6, (item_off[-1], 1)), np.ones((200, 1), np.int64)
    limits = np.array([40, 40, 20, 30, 4])
    ends, totals, over = _pack_items(item_off, i_mol, i_spec, inst_cost, mol_cost, spec_cost, item_cost, limits, 0, 0, 0)
    assert ends[-1] == 200 and len(ends) > 5
    for b, (a, e) in enumerate(zip(np.r_[0, ends[:-1]], ends, strict=True)):
        lo, hi = item_off[a], item_off[e]
        ref = np.r_[mol_cost[np.unique(i_mol[lo:hi])].sum(0), spec_cost[np.unique(i_spec[lo:hi])].sum(0),
                    inst_cost[lo:hi].sum(0), e - a]
        assert np.array_equal(totals[b], ref)
        assert over[b] == (not (ref <= limits).all()) and (not over[b] or e - a == 1)
        if e < 200:  # the next item would not have fitted
            lo2, hi2 = lo, item_off[e + 1]
            nxt = np.r_[mol_cost[np.unique(i_mol[lo2:hi2])].sum(0), spec_cost[np.unique(i_spec[lo2:hi2])].sum(0),
                        inst_cost[lo2:hi2].sum(0), e + 1 - a]
            assert not (nxt <= limits).all()


@pytest.mark.parametrize("frag_layers", [0, 1])
def test_kread_equals_ragged_forward_model(packed, frag_layers):  # noqa: F811
    """`KForward.parts` copies `ForwardModel._forward_tensor`'s body with fused matching and likelihood: a read
    (`KRead`) gives the outputs of `RaggedModel` over `ForwardModel` (match, then `mixture_likelihood`) from the same
    weights."""
    store, spectra = packed
    ps = PackedSpectra.build(spectra, max_peaks=64)
    torch.manual_seed(0)
    cfg = ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=len(spectra.adducts), frag_layers=frag_layers)
    ref = ForwardModel(cfg).eval()
    for p in ref.parameters():  # zero-initialised outputs would hide differences
        p.data.add_(0.02 * torch.randn_like(p))
    net = KNet(cfg).eval()
    net.f.load_state_dict(ref.state_dict())
    i_mol, i_spec = np.array([0, 1, 2, 3, 5, 5]), np.array([0, 3, 6, 1, 7, 8])
    rs = holding_shape(store, ps, i_mol, i_spec)
    v = rs.views(RaggedCollator(store, ps, rs)(i_mol, i_spec)["buf"])
    with torch.no_grad():
        a, b = RaggedModel(ref, rs)(v), KRead(net, rs, 4)(v)
    assert int(a["edges"]) > 0
    for ka, kb in (("spec_ll", "spec_ll"), ("noise_gate", "gate"), ("edges", "edges"), ("edge_overflow", "edge_overflow"),
                   ("hit_overflow", "hit_overflow")):
        torch.testing.assert_close(b[kb], a[ka], rtol=0, atol=0, msg=ka)


def rank_case(toy):
    """An NLL batch (two items) and a rank batch (both units of group 0, one of group 1), collated in one KShape."""
    store, ps, g, n_adducts = toy
    nll = (np.array([1, 5]), np.array([0, 2, 3]), np.array([0, 1, 2]))
    rank = (np.array([0, 1, 2]), np.array([0, 2, 3, 5]), np.array([0, 2, 3, 6, 8]))
    n_mol = np.repeat(nll[0], np.diff(nll[1]))
    r_mol, r_spec, item_off, cell = rank_instances(g, *rank)
    rs = holding_shape(store, ps, np.r_[n_mol, r_mol], np.r_[nll[2], r_spec])
    shape = KShape(**dataclasses.asdict(rs), units=4, cands=C)
    return shape, nll, rank, (n_mol, r_mol, r_spec, item_off, cell)


def test_kcollator_rank_fields(toy):
    store, ps, g, n_adducts = toy
    shape, nll, rank, (n_mol, r_mol, r_spec, item_off, cell) = rank_case(toy)
    v = shape.views(KCollator(store, ps, shape, g)(nll, rank)["buf"].numpy())
    nn_, nr = len(n_mol), len(r_mol)
    # Unit 0 (group 0, 4 rows, 2 spectra) rows c-major: cell c for instances 2c, 2c + 1.
    assert cell[:8].tolist() == [0, 0, 1, 1, 2, 2, 3, 3] and r_spec[:8].tolist() == [0, 2] * 4
    assert v["i_nll"][:nn_].all() and not v["i_nll"][nn_:].any()
    unit = np.repeat(np.arange(3), np.diff(item_off))
    assert np.array_equal(v["i_cell"][nn_ : nn_ + nr], unit * C + cell)
    assert (v["i_cell"][nn_ + nr :] == 4 * C).all() and (v["i_cell"][:nn_] == 4 * C).all()
    assert v["q_truth"].tolist() == [0, 1, 2, 0] and v["q_n"].tolist() == [4, 4, 3, 0]
    mols, _ = first_unique(np.r_[n_mol, r_mol])
    for u, grp in enumerate((0, 0, 1)):
        rows = g.l_row[g.g_off[grp] : g.g_off[grp + 1]]
        assert np.array_equal(mols[v["q_mol"][u * C : u * C + len(rows)]], rows)
    # The prior's denominator: every row but another member's truth.
    assert v["q_prior"][:4].tolist() == [1, 0, 1, 1] and v["q_prior"][4:8].tolist() == [0, 1, 1, 1]
    assert v["q_prior"][8:11].tolist() == [1, 0, 1]


def test_kloss_ce_and_prior_against_reference(toy):
    """KLoss's NLL, CE over raw u and prior CE equal sums over per-(row, spectrum) likelihoods and per-row prior
    scores computed one instance at a time."""
    store, ps, g, n_adducts = toy
    shape, nll, rank, (n_mol, r_mol, r_spec, item_off, cell) = rank_case(toy)
    torch.manual_seed(0)
    model_cfg = ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=n_adducts)
    net = KNet(model_cfg, prior_hidden=32).eval()
    for p in net.parameters():
        p.data.add_(0.02 * torch.randn_like(p))
    v = shape.views(KCollator(store, ps, shape, g)(nll, rank)["buf"])
    with torch.no_grad():
        out = KLoss(net, shape, 4)(v)
        # Reference: each instance alone through KRead on its own shape.
        def one(m, s):
            rs = holding_shape(store, ps, np.array([m]), np.array([s]))
            o = KRead(net, rs, 4)(rs.views(RaggedCollator(store, ps, rs)(np.array([m]), np.array([s]))["buf"]))
            return float(o["spec_ll"][0]), float(o["prior"][0])
        nll_ref = -sum(one(m, s)[0] for m, s in zip(n_mol, nll[2], strict=True))
        ce_ref = pce_ref = 0.0
        for u, (unit, grp) in enumerate(zip(rank[0], (0, 0, 1), strict=True)):
            rows = g.l_row[g.g_off[grp] : g.g_off[grp + 1]]
            specs = rank[2][rank[1][u] : rank[1][u + 1]]
            uu = np.array([sum(one(r, s)[0] for s in specs) for r in rows])
            pp = np.array([one(r, specs[0])[1] for r in rows])
            t = g.truth_pos[unit]
            ce_ref += np.logaddexp.reduce(uu) - uu[t]
            keep = (g.l_kind[g.g_off[grp] : g.g_off[grp + 1]] != 0) | (g.l_owner[g.g_off[grp] : g.g_off[grp + 1]] == g.mol_id[unit])
            pce_ref += np.logaddexp.reduce(pp[keep]) - pp[t]
    assert out["n_nll"].item() == 3 and out["units"].item() == 3
    assert out["edge_overflow"].item() == 0 and out["hit_overflow"].item() == 0
    np.testing.assert_allclose(out["nll"].item(), nll_ref, rtol=1e-4)
    np.testing.assert_allclose(out["ce"].item(), ce_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out["prior_ce"].item(), pce_ref, rtol=1e-4, atol=1e-4)
    assert pce_ref != 0


def test_kloss_gradients_flow_only_where_meant(toy):
    """The prior CE reaches the prior head and not the likelihood model; the ranking CE reaches the likelihood model."""
    store, ps, g, n_adducts = toy
    shape, nll, rank, _ = rank_case(toy)
    torch.manual_seed(0)
    net = KNet(ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=n_adducts), prior_hidden=32)
    for p in net.parameters():
        p.data.add_(0.02 * torch.randn_like(p))
    v = shape.views(KCollator(store, ps, shape, g)(nll, rank)["buf"])
    out = KLoss(net, shape, 4)(v)
    out["prior_ce"].backward(retain_graph=True)
    assert all(p.grad is None or not p.grad.any() for p in net.f.parameters())
    assert any(p.grad is not None and p.grad.any() for p in net.prior.parameters())
    net.zero_grad()
    out["ce"].backward()
    assert any(p.grad is not None and p.grad.any() for p in net.f.parameters())
    assert all(p.grad is None or not p.grad.any() for p in net.prior.parameters())


def test_gate_detach_stops_only_the_ce_path_into_the_gate(toy):
    """With `gate_detach` the rank instances' noise gate reads their molecules' states detached: the forward is the
    same, the NLL's gradient is the same everywhere (an NLL instance of a molecule that a list also holds keeps its
    path), the CE's gradient on the gate's own weights is the same, and its gradient on the trunk changes."""
    store, ps, g, n_adducts = toy
    shape, nll, rank, _ = rank_case(toy)
    torch.manual_seed(0)
    net = KNet(ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=n_adducts), prior_hidden=32)
    for p in net.parameters():
        p.data.add_(0.02 * torch.randn_like(p))
    v = shape.views(KCollator(store, ps, shape, g)(nll, rank)["buf"])
    names = [n for n, _ in net.f.named_parameters()]

    def grads(detach: bool, key: str) -> tuple[dict, dict]:
        net.zero_grad()
        out = KLoss(net, shape, 4, gate_detach=detach)(v)
        out[key].backward()
        return out, {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p)) for n, p in net.f.named_parameters()}

    (o0, n0), (o1, n1) = grads(False, "nll"), grads(True, "nll")
    for k in ("nll", "ce", "prior_ce"):
        torch.testing.assert_close(o1[k], o0[k])
    for n in names:
        torch.testing.assert_close(n1[n], n0[n], msg=n)
    (_, c0), (_, c1) = grads(False, "ce"), grads(True, "ce")
    for n in names:
        if n.startswith("noise_head"):
            torch.testing.assert_close(c1[n], c0[n], msg=n)
    assert any(not torch.allclose(c1[n], c0[n]) for n in names if not n.startswith("noise_head"))


# ------------------------------------------------------------------------------------------------------- reads


def s1_case(u_own, u_donors, kinds, prior=None, donor_row=None):
    """One query per list; lists given as score vectors with the truth first."""
    q = np.concatenate([np.full(len(k), i) for i, k in enumerate(kinds)])
    kind = np.concatenate(kinds)
    true = kind == 0
    nq = len(kinds)
    index = {"s1_q": q, "s1_kind": kind, "s1_true": true, "s1_e180": np.arange(nq) % 2 == 0,
             "s1_window_n": np.full(nq, 10)}
    u = np.stack([np.concatenate(u_own), *[np.concatenate(d) for d in u_donors]], 1)
    index["s1_donor_row"] = np.zeros(u.shape, bool) if donor_row is None else donor_row
    raw = {"s1_u": u, "s1_prior": np.zeros(len(q)) if prior is None else np.concatenate(prior)}
    return index, raw


def test_s1_ranks_with_ties_rival_sets_and_window_scaling():
    kinds = [np.array([0, 1, 2, 2, 3]), np.array([0, 1, 1, 3, 3])]
    own = [np.array([5.0, 6, 5, 1, 9]), np.array([3.0, 1, 2, 4, 0])]
    index, raw = s1_case(own, [], kinds)
    s1 = kread.S1(index, raw)
    # Query 0: all rivals {6, 5, 1}: 1 better, 1 tied; generated {5, 1}: 0 better, 1 tied; slice {6}: 1 better.
    from casmi.metric import expected_rr

    assert s1.own("all")["rr"][0] == pytest.approx(expected_rr(np.array([1]), np.array([1]))[0])
    assert s1.own("generated")["top1"][0] == pytest.approx(0.5)
    assert s1.own("slice")["top1"][0] == 0
    assert s1.own("multi")["rr"][0] == pytest.approx(expected_rr(np.array([2]), np.array([1]))[0])
    # Window scaled to its full 10 rows: query 1 has 1 of 2 window rows better -> 5 of 10.
    assert s1.own("multi_full")["rr"][1] == pytest.approx(expected_rr(np.array([5]), np.array([0]))[0])
    # The prior moves the own read; lambda 1 with a prior favouring query 0's truth lifts it to rank 1.
    raw["s1_prior"] = np.array([2.0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert kread.S1(index, raw).own("all", 1.0)["top1"][0] == 1


def test_swap_is_the_mean_over_donors_and_missing_donors_are_nan():
    kinds = [np.array([0, 1, 2]), np.array([0, 1, 2])]
    own = [np.array([1.0, 0, 0]), np.array([1.0, 0, 0])]
    d1 = [np.array([1.0, 0, 0]), np.array([np.nan, np.nan, np.nan])]
    d2 = [np.array([0.0, 1, 2]), np.array([np.nan, np.nan, np.nan])]
    index, raw = s1_case(own, [d1, d2], kinds)
    sw = kread.S1(index, raw).swap("all")
    assert sw["top1"][0] == pytest.approx(0.5) and np.isnan(sw["top1"][1])


def test_swap_leaves_the_donor_structure_out():
    """Under a donor's spectra its own structure (listed as a rival) outscores the truth by construction; the swap
    read leaves that row out."""
    kinds = [np.array([0, 1, 2])]
    donor_row = np.zeros((3, 2), bool)
    donor_row[1, 1] = True  # row 1 is donor 1's structure
    index, raw = s1_case([np.array([1.0, 0, 0])], [[np.array([1.0, 5, 0])]], kinds, donor_row=donor_row)
    assert kread.S1(index, raw).swap("all")["top1"][0] == 1
    index["s1_donor_row"][:] = False
    assert kread.S1(index, raw).swap("all")["top1"][0] == 0


def test_s1_held_marks_queries_by_their_corpus_structure_or_listed_truth_key(tmp_path):
    from casmi.data.held_panels import Exclusion

    pl.DataFrame({"qid": pl.Series([30, 10, 20, 40], dtype=pl.UInt32), "mol_id": [3, 1, 2, 4]}
                 ).write_parquet(tmp_path / "queries.parquet")
    pl.DataFrame({"qid": pl.Series([10, 10, 20, 20, 30, 40], dtype=pl.UInt32),
                  "ik14": ["A", "X", "B", "A", "C", "D"], "is_true": [True, False, True, False, True, True]}
                 ).write_parquet(tmp_path / "lists.parquet")
    ex = Exclusion(spectra=np.zeros(0, bool), mols=np.array([1], np.uint32), keys=pl.Series(["A", "C"]))
    # By qid: 10 held by its structure (and key A), 20's truth B is free (A is only its rival), 30 held by key alone.
    assert kread.s1_held(ex, tmp_path).tolist() == [True, False, True, False]
    pl.DataFrame({"qid": pl.Series([10, 20, 30], dtype=pl.UInt32), "ik14": ["A", "B", "C"], "is_true": [True] * 3}
                 ).write_parquet(tmp_path / "lists.parquet")
    with pytest.raises(ValueError, match="exactly one truth"):
        kread.s1_held(ex, tmp_path)


def test_subset_sel_reads_and_pairs_only_the_kept_queries():
    """The truth ranks first in queries 0-3 and last in 4-7 (two e180, two other each); kept 0-3, sel is 1 and the
    pairing with a read that ranks it last there gains 1-1/3."""
    nq = 8
    kinds = [np.array([0, 1, 2])] * nq
    win, lose = np.array([1.0, 0, 0]), np.array([-1.0, 0, 0])
    index, raw = s1_case([win] * 4 + [lose] * 4, [], kinds)
    _, base = s1_case([lose] * nq, [], kinds)
    index |= {"nll_q": np.arange(nq), "probe_rows": np.zeros(0, np.int64)}
    for r in (raw, base):
        r |= {"s1_gate": np.zeros(3 * nq), "nll": np.ones(nq), "overflow": np.int64(0), "seconds": np.zeros(1)}
    keep = np.arange(nq) < 4
    s = kread.subset_sel(index, raw, base, keep, (0.0,))
    assert s["queries"] == 4 and s["sel"] == pytest.approx(1.0)
    assert s["vs_base"]["mean"] == pytest.approx(1 - 1 / 3) and s["vs_base"]["n"] == 4
    assert kread.subset_sel(index, raw, base, ~keep, (0.0,))["sel"] == pytest.approx(1 / 3)


def test_held_free_reads_count_only_the_queries_a_read_covered(tmp_path):
    """A fast read (NaN off its queries) is reported on the queries it read, with and without the held ones."""
    nq = 8
    index, raw = s1_case([np.array([1.0, 0, 0])] * nq, [], [np.array([0, 1, 2])] * nq)
    index |= {"nll_q": np.arange(nq), "probe_rows": np.zeros(0, np.int64)}
    raw |= {"s1_gate": np.zeros(3 * nq), "nll": np.ones(nq), "overflow": np.int64(0), "seconds": np.zeros(1)}
    (tmp_path / "reads").mkdir()
    np.savez(tmp_path / "index.npz", **index)
    np.savez(tmp_path / "reads/10.npz", **raw)
    fast = dict(raw, s1_u=np.where(np.repeat(np.arange(nq) < 4, 3)[:, None], raw["s1_u"], np.nan))
    np.savez(tmp_path / "reads/5.npz", **fast)
    held = np.arange(nq) % 4 == 0  # queries 0 and 4
    got = kread.held_free(tmp_path, held, None, (0.0,))
    assert [(r["step"], r["read"], r["all"]["queries"], r["held_free"]["queries"]) for r in got] == [
        (5, "fast", 4, 3), (10, "full", 8, 6)]
    assert got[1]["held_free"]["sel"] == pytest.approx(1.0)


def test_lambda_is_cross_fitted_over_query_halves():
    """Each half is read at the lambda the other half chose: a prior that helps only one half's queries moves
    the other half's lambda, not its own."""
    nq = 40
    kinds = [np.array([0, 1, 2])] * nq
    own = [np.array([0.0, 0.5, -1]) for _ in range(nq)]  # the truth loses to the slice row by .5
    index, raw = s1_case(own, [], kinds)
    s1 = kread.S1(index, raw)
    helped = s1.half  # the prior lifts the truth only in half A
    raw["s1_prior"] = np.concatenate([[1.0 if helped[q] else 0.0, 0, 0] for q in range(nq)])
    s1 = kread.S1(index, raw)
    lam_a, lam_b = s1.lambdas((0.0, 1.0))
    assert lam_a == 0.0 and lam_b == 1.0  # A's lambda from B (no help there); B's from A
    x = s1.own_x("all", (lam_a, lam_b))["top1"]
    assert (x[helped] == 0).all() and (x[~helped] == 0).all()  # in-sample, lambda 1 would have won half A


def test_paired_sel_and_verdict():
    e180 = np.arange(400) % 2 == 0
    rng = np.random.default_rng(1)
    a = rng.random(400)
    d = kread.paired_sel(a + 0.1, a, e180)
    assert d["mean"] == pytest.approx(0.1) and d["verdict"] == "gain"
    noisy = kread.paired_sel(a + rng.normal(0, 1, 400) * 0.01, a, e180)
    assert noisy["verdict"] == "unresolved" or abs(noisy["z"]) >= 2


def test_nll_guard_is_paired_with_a_tolerance():
    rng = np.random.default_rng(0)
    ref = rng.normal(3, 2, 2000)  # between-spectrum spread is large; the paired difference is small
    g = kread.nll_guard(ref + 0.01 + rng.normal(0, 0.02, 2000), ref, 0.03)
    assert g["ok"] and g["se"] < 0.002
    assert not kread.nll_guard(ref + 0.05, ref, 0.03)["ok"]
    # Clustered: 500 queries of 4 spectra sharing a query-level shift; the SE is the query-level one, not 1/2 of it.
    q = np.repeat(np.arange(500), 4)
    shift = np.repeat(rng.normal(0, 0.05, 500), 4)
    d = kread.nll_guard(ref + shift + rng.normal(0, 0.001, 2000), ref, 0.03, q)
    assert d["clusters"] == 500 and d["se"] == pytest.approx(0.05 / np.sqrt(500), rel=0.15)
    assert kread.nll_guard(ref + shift, ref, 0.03)["se"] < 0.6 * d["se"]
    bad = ref + 0.0
    bad[3] = np.inf
    g = kread.nll_guard(bad, ref, 0.03)
    assert g["nonfinite"] == 1 and not g["ok"] and g["n"] == 1999


def test_auc_and_probe_chance():
    rng = np.random.default_rng(0)
    lab = rng.random(4000) < 0.3
    from sklearn.metrics import roc_auc_score

    score = rng.normal(size=4000) + lab
    assert kread.auc_se(score, lab)["auc"] == pytest.approx(roc_auc_score(lab, score))
    null = kread.auc_se(rng.normal(size=4000), lab)
    assert abs(null["auc"] - 0.5) < 3 * null["se"]
    x = rng.normal(size=(4000, 8))
    lin = kread.linear_probe(x, lab, np.arange(4000) // 10)
    assert abs(lin["auc"] - 0.5) < 3 * lin["se"]
    x[:, 3] += 2 * lab
    assert kread.linear_probe(x, lab, np.arange(4000) // 10)["auc"] > 0.8


def test_nll_noise_is_the_se_of_a_mean():
    x = np.random.default_rng(0).normal(0, 2.0, 4000)
    assert kread.nll_noise(x, halves=400) == pytest.approx(2.0 / np.sqrt(4000), rel=0.1)


def test_s2_swap_leaves_both_truths_out():
    """Two members of one list: under the other's spectra, the truth ranks among rivals that exclude the donor's truth."""
    # List of 3: positions 0 (member a's truth), 1 (member b's truth), 2 (a negative).
    index = {"s2_m": np.repeat([0, 1], 3), "s2_pos": np.tile([0, 1, 2], 2), "s2_truth": np.repeat([0, 1], 3),
             "s2_group": np.zeros(6, np.int64), "s2_kind": np.tile([0, 0, 1], 2), "s2_drawn": np.tile([1, 0, 0], 2),
             "s2_row": np.tile([7, 8, 9], 2), "s2_nspec": np.full(6, 2)}
    # Under a's spectra u = (2, 5, 1); under b's, (3, 9, 4). Own reads keep the other member's truth as a rival:
    # a loses to 5, b wins. Swap: a under b's spectra, 3 against the negative's 4 alone (b's 9 left out): loses;
    # b under a's, 5 against 1 alone (a's 2 left out either way): wins.
    raw = {"s2_u": np.array([2.0, 5, 1, 3, 9, 4]), "s2_gate": np.zeros(6)}
    r = kread.s2_reads(index, raw)
    assert r["own_top1"].tolist() == [0.0, 1.0]
    assert r["swap_top1"].tolist() == [0.0, 1.0]
    assert r["drawn"].tolist() == [True, False]


def _s2_reads_loop(index, raw):
    """`kread.s2_reads` member by member, pair by pair (its definition, as it was first written)."""
    df = kread.group_reads(index, raw, "s2")
    members = {int(d["m"][0]): d for d in df.partition_by("m", maintain_order=True)}
    groups: dict[int, list[int]] = {}
    for m, d in members.items():
        groups.setdefault(int(d["group"][0]), []).append(m)
    one = lambda v, t, riv: kread.rr_top1(np.array([(v[riv] > v[t]).sum()]), np.array([(v[riv] == v[t]).sum()]))  # noqa: E731
    out = {k: [] for k in ("own_rr", "own_top1", "swap_rr", "swap_top1", "drawn")}
    for m, d in members.items():
        u, truth = d["u"].to_numpy(), int(d["truth"][0])
        out["drawn"].append(bool(d["drawn"][truth]))
        rr, top1 = one(u, truth, np.arange(len(u)) != truth)
        out["own_rr"].append(rr[0])
        out["own_top1"].append(top1[0])
        srr, stop = [], []
        for m2 in groups[int(d["group"][0])]:
            if m2 != m:
                v, t2 = members[m2]["u"].to_numpy(), int(members[m2]["truth"][0])
                a, b = one(v, truth, (np.arange(len(v)) != truth) & (np.arange(len(v)) != t2))
                srr.append(a[0])
                stop.append(b[0])
        out["swap_rr"].append(np.mean(srr) if srr else np.nan)
        out["swap_top1"].append(np.mean(stop) if stop else np.nan)
    return {k: np.asarray(v) for k, v in out.items()}


def test_s2_reads_are_the_member_by_member_definition():
    """The vectorised S2 reads equal the loop over members and donor pairs: groups of one to five members (one alone:
    no swap), lists of two to eight, members out of group order, tied and missing scores."""
    rng = np.random.default_rng(3)
    cols = {k: [] for k in ("s2_m", "s2_pos", "s2_truth", "s2_group", "s2_kind", "s2_drawn", "s2_row", "s2_nspec")}
    u = []
    members = rng.permutation(400)  # member ids not in group order
    i = 0
    for g in range(120):
        k, n = rng.integers(1, 6), rng.integers(2, 9)
        truths = rng.choice(n, size=min(k, n), replace=False)
        drawn = rng.random(n) < 0.5
        for t in truths:
            m = members[i]
            i += 1
            for pos in range(n):
                for key, v in (("s2_m", m), ("s2_pos", pos), ("s2_truth", t), ("s2_group", g), ("s2_kind", 0),
                               ("s2_drawn", drawn[pos]), ("s2_row", pos), ("s2_nspec", 1)):
                    cols[key].append(v)
            u += list(np.round(rng.normal(size=n), 1))
    index = {k: np.asarray(v) for k, v in cols.items()}
    u = np.asarray(u)
    u[rng.random(len(u)) < 0.03] = np.nan
    raw = {"s2_u": u, "s2_gate": np.zeros(len(u))}
    got, want = kread.s2_reads(index, raw), _s2_reads_loop(index, raw)
    assert np.isnan(want["swap_rr"]).any() and (want["own_top1"] % 1 != 0).any()  # a lone member; a tie
    for k in want:
        np.testing.assert_allclose(got[k], want[k], rtol=1e-12, atol=0, err_msg=k)


def test_step_batches_come_out_in_step_order_from_any_start():
    """Round-robin over the DataLoader's workers, which it reads in turn from worker 0: worker w must take the steps
    start + w + k * workers, whatever start is mod the number of workers (a resumed run or phase B)."""
    from types import SimpleNamespace

    from torch.utils.data import DataLoader

    from casmi.e2s.ktrain import StepBatches

    class Stub:
        def __init__(self, b):
            self.b = b

        def __call__(self, nll, rank=None):
            return self.b, nll, rank

        def read_ahead(self, nll, rank=None):
            pass

    bucket = np.arange(64) % 3
    plan = SimpleNamespace(nll=SimpleNamespace(batch=lambda s: s), rank=SimpleNamespace(batch=lambda s: -s), comb_bucket=bucket)
    collates = [Stub(b) for b in range(3)]
    for ahead in (True, False):
        for workers in (2, 3):
            for start in (7, 8, 31):
                ds = StepBatches(plan, collates, start, start + 10, True, read_ahead=ahead)
                got = list(DataLoader(ds, batch_size=None, num_workers=workers))
                assert [int(s) for s, _, _ in got] == list(range(start, start + 10)), (workers, start)
                assert all(int(n) == int(s) and int(r) == -int(s) and int(c) == int(b) == bucket[int(s)] for s, b, (c, n, r) in got)
        got = list(DataLoader(StepBatches(plan, collates, 5, 9, False, read_ahead=ahead), batch_size=None, num_workers=2))
        assert [(int(s), int(b), int(n), r) for s, b, (_, n, r) in got] == [(s, 0, s, None) for s in range(5, 9)]
        assert list(StepBatches(plan, collates, 9, 9, False, read_ahead=ahead)) == []
        # More workers than steps: a worker without steps yields nothing.
        got = list(DataLoader(StepBatches(plan, collates, 5, 7, True, read_ahead=ahead), batch_size=None, num_workers=3))
        assert [int(s) for s, _, _ in got] == [5, 6]


@pytest.fixture(scope="module")
def step_plan(toy, tmp_path_factory):
    """Two alternating combined steps over the toy groups, one shape holding either, and the toy spectra saved and
    memory-mapped as a run maps them: (store, spectra, g, shape, plan, each step's store rows)."""
    from types import SimpleNamespace

    store, ps, g, _ = toy
    d = tmp_path_factory.mktemp("step_spectra")
    ps.save(d)
    ps = PackedSpectra.load(d)
    a = lambda *x: np.array(x, np.int64)  # noqa: E731
    nll = [(a(1, 5), a(0, 2, 3), a(0, 1, 2)), (a(0, 3), a(0, 1, 3), a(4, 6, 7))]
    rank = [(a(0, 1, 2), a(0, 2, 3, 5), a(0, 2, 3, 6, 8)), (a(3,), a(0, 1), a(5,))]
    mols, specs = [], []
    for n, r in zip(nll, rank, strict=True):
        i_mol, i_spec, _ = nll_instances(*n)
        r_mol, r_spec, *_ = rank_instances(g, *r)
        mols.append(np.r_[i_mol, r_mol])
        specs.append(np.r_[i_spec, r_spec])
    rs = holding_shape(store, ps, np.concatenate(mols), np.concatenate(specs))
    shape = KShape(**dataclasses.asdict(rs), units=4, cands=C)
    plan = SimpleNamespace(nll=SimpleNamespace(batch=lambda s: nll[s % 2]), rank=SimpleNamespace(batch=lambda s: rank[s % 2]),
                           comb_bucket=np.zeros(64, np.int64), comb_shapes=[shape], nll_shape=dataclasses.replace(shape, units=0))
    return store, ps, g, shape, plan, mols


class ZeroedCollator(KCollator):
    """Collates into a zeroed buffer: collation writes only up to its counts, so two collations of a batch compare
    byte for byte only so."""

    def __call__(self, nll, rank=None, out=None):
        return super().__call__(nll, rank, np.zeros(self.nbytes, np.uint8))


@pytest.mark.parametrize("workers", [0, 2, 3])
def test_step_batches_read_ahead_yields_the_same_batches_byte_for_byte(step_plan, workers):
    from torch.utils.data import DataLoader

    from casmi.e2s.ktrain import StepBatches

    store, ps, g, shape, plan, _ = step_plan

    def run(a, b, with_rank, ahead):
        collates = [ZeroedCollator(store, ps, shape if with_rank else plan.nll_shape, g)]
        ds = StepBatches(plan, collates, a, b, with_rank, read_ahead=ahead)
        return [(int(s), int(k), x["buf"].numpy().tobytes()) for s, k, x in DataLoader(ds, batch_size=None, num_workers=workers)]

    for a, b, with_rank in ((5, 12, True), (2, 9, False)):
        want = run(a, b, with_rank, False)
        assert [s for s, *_ in want] == list(range(a, b))
        assert run(a, b, with_rank, True) == want


def test_step_batches_read_ahead_announces_each_step_just_before_collating_it(step_plan, monkeypatch):
    """In one process: each step's rows and spectra asked for exactly once, in step order, right before it collates
    and not before the step is asked of the worker (its pages would wait out the prefetch limit in the page cache);
    and nothing without read-ahead."""
    from casmi.e2s.ktrain import StepBatches

    store, ps, g, shape, plan, mols = step_plan
    log = []
    monkeypatch.setattr(store, "read_ahead", lambda rows: log.append(("store", np.unique(rows).tolist())))
    monkeypatch.setattr(ps, "read_ahead", lambda specs: log.append(("spectra", np.unique(specs).tolist())))

    class Logged(KCollator):
        def __call__(self, nll, rank=None, out=None):
            log.append(("collate",))
            return super().__call__(nll, rank, out)

    def spectra_of(s):
        return np.unique(np.r_[plan.nll.batch(s)[2], plan.rank.batch(s)[2]]).tolist()

    assert [int(s) for s, *_ in StepBatches(plan, [Logged(store, ps, shape, g)], 4, 7, True)] == [4, 5, 6]
    want = [("store", np.unique(mols[s % 2]).tolist()) for s in (4, 5, 6)]
    assert [x for x in log if x[0] == "store"] == want
    assert [x for x in log if x[0] == "spectra"] == [("spectra", spectra_of(s)) for s in (4, 5, 6)]
    kinds = [x[0] for x in log if x[0] != "spectra"]
    assert kinds == ["store", "collate"] * 3
    log.clear()
    it = iter(StepBatches(plan, [Logged(store, ps, shape, g)], 4, 7, True))
    next(it)
    assert [x[0] for x in log if x[0] != "spectra"] == ["store", "collate"]  # step 5 not asked for while 4 waits
    log.clear()
    assert len(list(StepBatches(plan, [Logged(store, ps, shape, g)], 4, 7, True, read_ahead=False))) == 3
    assert log == [("collate",)] * 3


def test_bucket_caps_is_the_optimal_partition():
    """Against brute force over every choice of caps among the values: the least padded total, the largest value
    always a cap."""
    import itertools

    from casmi.e2s.ktrain import bucket_caps

    rng = np.random.default_rng(0)
    for _ in range(40):
        need = rng.integers(1, 30, rng.integers(1, 40))
        vals = np.unique(need)
        for k in (1, 2, 3, 4):
            caps = bucket_caps(need, k)
            assert len(caps) <= k and caps[-1] == need.max() and (np.diff(caps) > 0).all()
            cost = lambda c, need=need: np.asarray(c)[np.searchsorted(c, need)].sum()  # noqa: E731
            best = min(cost(list(c) + [vals[-1]]) for j in range(min(k, len(vals))) for c in itertools.combinations(vals[:-1], j))
            assert cost(caps) == best, (need, k, caps)



def test_read_set_packs_by_row_then_spectrum_and_indexes_positions(toy):
    """A read set packs its unique keys in key order (by row, then spectrum: a row's spectra share its encoding);
    `index` gives each (row, spectrum)'s position."""
    from casmi.e2s.ktrain import ReadSet, keys_of

    store, ps, _, _ = toy
    rows, spec = np.array([3, 0, 1, 0, 2, 1, 3, 0]), np.array([0, 4, 2, 1, 5, 3, 6, 4])
    rs = ReadSet("t", store, ps, keys_of(rows, spec), None)
    assert list(zip(rs.i_mol.tolist(), rs.i_spec.tolist(), strict=True)) == [(0, 1), (0, 4), (1, 2), (1, 3), (2, 5), (3, 0), (3, 6)]
    at = rs.index(rows, spec)
    assert (rs.i_mol[at] == rows).all() and (rs.i_spec[at] == spec).all()


def test_layout_need_is_what_the_collator_lays_out(toy):
    """A batch's token rows and fragment chunks by `_combined_layout` (no rank part, as `Reader` sizes its read shapes):
    the collator fits it in a shape of exactly those, and not in one chunk fewer."""
    from dataclasses import replace

    from casmi.e2s.kpack import BatchOverflow
    from casmi.e2s.ktrain import _combined_layout

    store, ps, _, _ = toy
    i_mol, i_spec = np.array([2, 0, 1, 0, 5, 3]), np.array([6, 0, 3, 1, 4, 2])
    shape = holding_shape(store, ps, i_mol, i_spec)
    shape = replace(shape, rows=shape.rows + 3, chunks=shape.chunks + 8, atoms=(shape.rows + 3) * shape.row_len)
    ct = CostTables(store, ps, None)
    z = np.zeros(0, np.int64)
    need = _combined_layout(np.array([len(i_mol)]), i_mol, z, z, z, z, z, ct.atoms, ct.frags, shape.row_len, shape.chunk_len, shape.rows)
    rows, chunks = (int(x) for x in need[0])
    assert 0 < rows < shape.rows and 0 < chunks < shape.chunks
    RaggedCollator(store, ps, replace(shape, rows=rows, chunks=chunks, atoms=rows * shape.row_len))(i_mol, i_spec)
    with pytest.raises(BatchOverflow):
        RaggedCollator(store, ps, replace(shape, rows=rows, chunks=chunks - 1, atoms=rows * shape.row_len))(i_mol, i_spec)

# Toy kgroups (rows of the toy store 0-5 are molecules 2, 0, 1, 0, 2, 1; molecule m's spectra are 3m, 3m + 1, 3m + 2):
# list groups 0, 1 (held out: S2) and 2, and group 3 without a list. Group 0 lists S2's truth key K103 as a rival,
# and S2's row 4 without a key (a drawn form that is the very record of S2's member 104).
KG_MEMBERS = [  # mol_id, group, split, row, e180
    (100, 0, "L", 0, False), (101, 0, "R", 1, True), (102, 0, "R", 2, False), (103, 1, "R", 3, False),
    (104, 1, "L", 4, True), (105, 2, "R", 5, False), (106, 2, "L", 0, False), (107, 3, "L", 1, False)]
KG_CANDS = [  # group, kind, key, owner, row, drawn
    (0, 0, "K100", 100, 0, False), (0, 0, "K101", 101, 1, True), (0, 0, "K102", 102, 2, False),
    (0, 1, "K103", 100, 3, False), (0, 2, "", 101, 4, True), (0, 3, "X0", 102, 5, False),
    (1, 0, "K103", 103, 3, True), (1, 0, "K104", 104, 4, False), (1, 5, "X1", 103, 0, False),
    (1, 5, "X2", 104, 1, True), (1, 1, "X3", 103, 2, True), (1, 4, "", 104, 5, True),
    (2, 0, "K105", 105, 5, False), (2, 0, "K106", 106, 0, False), (2, 2, "", 105, 1, True), (2, 3, "X4", 106, 2, False)]
TOY_MOL = (2, 0, 1, 0, 2, 1)


def write_kgroups(out, extra_cands=()) -> None:
    rows = [r for _, _, _, r, _ in KG_MEMBERS]
    pl.DataFrame({"mol_id": [m for m, *_ in KG_MEMBERS], "group": [g for _, g, *_ in KG_MEMBERS],
                  "split": [s for _, _, s, _, _ in KG_MEMBERS], "row": rows, "list_row": rows,
                  "e180": [e for *_, e in KG_MEMBERS], "spectra": [[3 * TOY_MOL[r] + a for a in range(3)] for r in rows]},
                 schema_overrides={"spectra": pl.List(pl.Int64)}).write_parquet(out / "members.parquet")
    pl.DataFrame(KG_CANDS + list(extra_cands), schema={"group": pl.Int64, "kind": pl.UInt8, "key": pl.String, "owner": pl.Int64,
                                   "row": pl.Int64, "drawn": pl.Boolean}, orient="row").write_parquet(out / "cands.parquet")


def test_groups_drop_s2_truth_keys_from_training_lists(tmp_path):
    write_kgroups(tmp_path)
    g = Groups.load(np.array([1]), tmp_path)
    assert g.dropped_s2 == 2
    assert np.diff(g.g_off).tolist() == [4, 6, 4, 0]  # group 0 lost both; S2's own list is whole
    assert g.l_row[g.g_off[0] : g.g_off[1]].tolist() == [0, 1, 2, 5]
    assert g.held.tolist() == [False, False, False, True, True, False, False, False]
    assert g.truth_pos.tolist() == [0, 1, 2, 0, 1, 0, 1, -1]


def test_list_keys_are_computed_once_per_version_of_the_smiles(tmp_path, monkeypatch):
    import os

    from casmi import cache
    from casmi.e2s import isomers
    from casmi.e2s.ktrain import list_keys

    monkeypatch.setattr(cache, "CACHE", tmp_path / "cache")
    calls = []

    def keys_of(smiles, workers=1):
        calls.append(list(smiles))
        return np.asarray([s.lower() for s in smiles], "S14")

    monkeypatch.setattr(isomers, "metric_keys_of", keys_of)
    pl.DataFrame({"row": [5, 2], "smiles": ["CCO", "C1CC1"]}).write_parquet(tmp_path / "smiles.parquet")
    first = list_keys(tmp_path)
    assert first.to_dicts() == [{"row": 5, "key": "cco"}, {"row": 2, "key": "c1cc1"}]
    assert list_keys(tmp_path).equals(first) and len(calls) == 1  # the second load reads the array
    pl.DataFrame({"row": [5], "smiles": ["CCN"]}).write_parquet(tmp_path / "smiles.parquet")
    os.utime(tmp_path / "smiles.parquet", ns=(1, 1))  # a new version, whatever the clock's resolution
    assert list_keys(tmp_path)["key"].to_list() == ["ccn"] and len(calls) == 2


def test_groups_exclude_held_panel_scans_and_structures_from_training_only(tmp_path, monkeypatch):
    from casmi.data.held_panels import Exclusion
    from casmi.e2s import ktrain

    # Group 2 also lists two held structures its stored keys miss: a drawn copy without a key (row 6) and a row keyed
    # otherwise than its structure (row 7). Only their structures' own keys (`list_keys`) say so.
    write_kgroups(tmp_path, [(2, 3, "", 105, 6, True), (2, 3, "Y7", 106, 7, False)])
    monkeypatch.setattr(ktrain, "list_keys", lambda groups: pl.DataFrame(
        {"row": range(8), "key": ["R0", "R1", "R2", "R3", "R4", "R5", "H6", "H7"]}))
    spectra = np.zeros(9, bool)
    spectra[[3, 7]] = True  # one of molecule 1's scans and one of molecule 2's
    # Held structures: member 101 (K101, its truth row in group 0), S2's member 104 (read, never trained: untouched),
    # the rival X4 of group 2 and the structures H6 and H7.
    ex = Exclusion(spectra=spectra, mols=np.array([101, 104]), keys=pl.Series(["K101", "K104", "X4", "H6", "H7"]))
    g = Groups.load(np.array([1]), tmp_path, ex)
    got = [g.spec[g.spec_off[i] : g.spec_off[i + 1]].tolist() for i in range(len(g.mol_id))]
    assert got == [[6, 8], [], [4, 5], [0, 1, 2], [6, 7, 8], [4, 5], [6, 8], [0, 1, 2]]  # S2 (103, 104) keeps all
    assert g.excluded == 3 + 1 + 1 + 1 + 1
    # Group 0 loses K101 by key; group 2 loses X4 by key, its keyless row 1, which is 101's database form (as S2's
    # rows go), and rows 6 and 7 by their structures. S2's list is whole.
    assert g.guarded == 1 + 4 and np.diff(g.g_off).tolist() == [3, 6, 2, 0]
    assert g.l_row[g.g_off[0] : g.g_off[1]].tolist() == [0, 2, 5]
    assert g.truth_pos.tolist() == [0, -1, 1, 0, 1, 0, 1, -1]
    assert g.trains.tolist() == [True, False, True, False, False, True, True, True]
    whole = Groups.load(np.array([1]), tmp_path)
    assert whole.excluded == whole.guarded == 0 and whole.trains.tolist() == (~whole.held).tolist()


def test_donors_skip_the_truths_structure_and_match_adduct_and_energy():
    from casmi.e2s.ksel import donors_of

    adduct = np.array([0, 1, 0, 0, 1, 0, 0])
    ce = np.array([[20.0], [20], [40], [10], [20], [35], [np.nan]])
    own = [0, 1]  # adduct 0 at 20 eV, adduct 1 at 20 eV
    pool = [(7, "SAME", np.array([3, 4])),  # the truth's structure: never a donor
            (8, "A", np.array([2, 5])),  # adduct 0 only: 35 eV nearer 20 than 40; no adduct 1
            (9, "B", np.array([3, 4])),  # both adducts
            (10, "C", np.array([6]))]  # adduct 0 at no stated energy: any
    d = donors_of(own, pool, adduct, ce, 2, "SAME")
    assert [x["mol_id"] for x in d] == [9, 8]  # most matched spectra first, then pool order
    assert d[0] == {"mol_id": 9, "ik14": "B", "spectra": [3, 4]} and d[1]["spectra"] == [5, -1]
    assert [x["mol_id"] for x in donors_of(own, pool, adduct, ce, 6, "SAME")] == [9, 8, 10]


def test_model_size_overrides_keep_everything_else_and_refuse_bad_sizes():
    base = ForwardConfig(noise_gate="peak")
    assert KConfig().model(base) == base  # 0 everywhere: fwd-v2's own config
    big = KConfig(d_model=512, n_layers=12, d_pair=256, attn_pool_heads=8).model(base)
    assert (big.d_model, big.n_layers, big.d_pair, big.n_heads, big.attn_pool_heads) == (512, 12, 256, base.n_heads, 8)
    restored = dataclasses.replace(
        big, d_model=base.d_model, n_layers=base.n_layers, d_pair=base.d_pair, attn_pool_heads=base.attn_pool_heads
    )
    assert restored == base
    for bad in ({"d_pair": 192}, {"d_pair": 8}, {"n_layers": -1}, {"attn_pool_heads": -1}):
        with pytest.raises(ValueError):
            KConfig(**bad)
    with pytest.raises(ValueError, match="divide"):
        KConfig(d_model=384, n_heads=5).model(base)
    with pytest.raises(ValueError, match="64 features"):  # the fused fragment pooling's head width
        KConfig(d_model=512).model(base)


def test_board_replays_follows_and_rebuilds_on_truncation(tmp_path):
    import json

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from casmi.e2s.ktrain import Board

    def rec(step):
        return json.dumps({"step": step, "nll": 1.0 / step, "ms_per_step": 50.0}) + "\n"

    def steps(tag):
        acc = EventAccumulator(str(tmp_path / "tb"))
        acc.Reload()
        return [e.step for e in acc.Scalars(tag)]

    log = tmp_path / "log.jsonl"
    log.write_text(rec(100) + rec(200))
    (tmp_path / "reads.jsonl").write_text(json.dumps({"step": 200, "sel": {"sel": 0.7}}) + "\n")
    board = Board(tmp_path)
    assert steps("train/nll") == [100, 200] and steps("val/sel") == [200]
    with open(log, "a") as f:
        f.write(rec(300) + '{"step": 4')  # a record still being written
    board.sync()
    assert steps("train/nll") == [100, 200, 300]
    with open(log, "a") as f:
        f.write('00, "nll": 0.2, "ms_per_step": 50.0}\n')
    board.sync()
    assert steps("train/nll") == [100, 200, 300, 400]
    log.write_text(rec(100))  # a resume truncates to its checkpoint: tb/ is rebuilt to match
    board.sync()
    board.close()
    assert steps("train/nll") == [100] and steps("val/sel") == [200]


def test_next_alpha_follows_the_current_gap():
    from casmi.e2s.ktrain import next_alpha

    g = lambda excess, se=0.0: {"excess": excess, "se": se}  # noqa: E731
    assert next_alpha(0, g(0.02, 0.01), 3, 0.03) == 1  # .02 + .02 - .03 > 0: down
    assert next_alpha(2, g(0.02, 0.01), 3, 0.03) == 2  # already at the last
    assert next_alpha(1, g(0.0, 0.01), 3, 0.03) == 1  # gap -.01: inside, above -tol/2: stays
    assert next_alpha(2, g(-0.01, 0.002), 3, 0.03) == 1  # gap -.036 < -.015: back up
    assert next_alpha(0, g(-0.05), 3, 0.03) == 0


# --------------------------------------------------------------------------------------------------------- GPU


def gpu_net(n_adducts: int, prior: bool = True, frag_layers: int = 0) -> KNet:
    torch.manual_seed(0)
    # Two fragment-context heads: flex_attention on the GPU needs a head width of at least 16.
    net = KNet(ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=n_adducts, frag_layers=frag_layers,
                             frag_heads=2), 32 if prior else 0)
    for p in net.parameters():
        p.data.add_(0.02 * torch.randn_like(p))
    return net.cuda()


@pytest.mark.gpu
@pytest.mark.parametrize("frag_layers", [0, 1])
def test_compiled_graphed_reads_equal_eager(toy, frag_layers):
    """The read path: `KRead` compiled and captured, in fp32 (the agreement read; autocast to fp32 must be fp32) and
    bf16, against the eager fp32 forward, on two batches through the same graphs sharing one pool. With fragment
    context layers too, whose projection stays fp32 under bf16 autocast."""
    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static

    store, ps, _, n_adducts = toy
    net = gpu_net(n_adducts, frag_layers=frag_layers).eval()
    cases = [(np.array([0, 1, 2, 3, 5, 5]), np.array([0, 3, 6, 1, 7, 8])), (np.array([4, 2]), np.array([2, 5]))]
    rs = holding_shape(store, ps, *cases[0])
    read = KRead(net, rs, 4)
    batch = StaticBatch(rs, torch.device("cuda"))
    fp32 = GraphedForward(read, compile_static(read), batch, torch.float32)
    bf16 = GraphedForward(read, compile_static(read), batch, torch.bfloat16, pool=lambda: fp32.graph_pool())
    collate = RaggedCollator(store, ps, rs)
    for _ in range(2):
        for i_mol, i_spec in cases:
            buf = collate(i_mol, i_spec)
            n = buf["n_spectra"]
            with torch.no_grad():
                ref = read(rs.views(buf["buf"].cuda()))
            a = {k: t.clone() for k, t in fp32(buf["buf"].cuda()).items()}
            b = {k: t.clone() for k, t in bf16(buf["buf"].cuda()).items()}
            torch.testing.assert_close(a["spec_ll"][:n], ref["spec_ll"][:n], rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(a["prior"], ref["prior"], rtol=1e-4, atol=1e-4)
            assert torch.isfinite(b["spec_ll"][:n]).all()
            assert (b["spec_ll"][:n] - ref["spec_ll"][:n]).abs().max().item() < 0.5
            assert a["edge_overflow"].item() == 0 and a["hit_overflow"].item() == 0
    assert fp32.graph is not None and bf16.graph is not None


@pytest.mark.gpu
def test_captured_kstep_follows_uncaptured_steps(toy):
    """The training step: compiled `KLoss` equals eager in fp32; the captured step differs from the same compiled
    step uncaptured no more than two uncaptured runs differ from each other (atomics), and far less than a change of
    alpha (a device tensor, which the replays must read) moves the weights; its totals count what the loss saw.
    AdamW alone: (Nor)Muon's orthogonalisation amplifies atomics' noise to the size of alpha's effect within a few
    steps (job 19941: mean gap 2.2e-4 between identical uncaptured runs, 4.4e-4 for the alpha change; AdamW 1.1e-5
    and 3.9e-4). Muon under capture is `test_forward.test_captured_step_matches_eager_steps`'s."""
    from casmi.cuda_graph import StaticBatch, compile_static
    from casmi.forward.train import TrainConfig
    from casmi.training import EMA, make_optimizers

    store, ps, g, n_adducts = toy
    shape, nll, rank, _ = rank_case(toy)
    buf = KCollator(store, ps, shape, g)(nll, rank)["buf"].cuda()
    net = gpu_net(n_adducts)
    loss = KLoss(net, shape, 4)
    with torch.no_grad():
        eager, comp = loss(shape.views(buf)), compile_static(loss)(shape.views(buf))
    for k in ("nll", "ce", "prior_ce", "units", "top1"):
        torch.testing.assert_close(comp[k].float(), eager[k].float(), rtol=1e-4, atol=1e-4, msg=k)
    results = []
    for warmup, switch in ((100, True), (100, True), (1, True), (1, False)):
        net = gpu_net(n_adducts)
        tcfg = TrainConfig(model=net.f.cfg, optimizer="normuon")
        opts = (make_optimizers(net.f, [], tcfg), make_optimizers(net.prior, [], tcfg))
        ema = EMA([p for p in net.parameters() if p.requires_grad], 0.9)
        alpha = torch.tensor(0.3, device="cuda")
        step = KStep(net, compile_static(KLoss(net, shape, 4)), opts, [ema], StaticBatch(shape, torch.device("cuda")),
                     3.0, 3.0, alpha, warmup=warmup)
        for i in range(6):
            if i == 3 and switch:
                alpha.fill_(2.0)
            step(buf)
        assert (step.graph is not None) == (warmup == 1)
        results.append((torch.cat([p.detach().flatten() for p in net.parameters()]), step.totals.clone()))
    (pa, ta), (pa2, _), (pb, tb), (pc, _) = results
    gap = lambda x, y: (x - y).abs().mean().item()  # noqa: E731
    floor, captured, effect = gap(pa, pa2), gap(pa, pb), gap(pb, pc)
    assert captured < 3 * floor + 1e-7 and effect > 10 * max(floor, captured), (floor, captured, effect)
    t = dict(zip(TOTALS, tb.tolist(), strict=True))
    assert t["steps"] == 6 and t["n_nll"] == 18 and t["units"] == 18 and t["nonfinite"] == 0
    assert t["edge_overflow"] == 0 and t["hit_overflow"] == 0
    torch.testing.assert_close(tb[:4], ta[:4], rtol=1e-3, atol=1e-3)


@pytest.mark.gpu
def test_prior_trains_in_phase_a_and_is_frozen_in_phase_b(toy):
    """The real optimisers (`KNet.optimizers`: NorMuon + AdamW on the likelihood model, AdamW on the prior): captured
    steps on a rank batch move the prior; then steps on an NLL-only batch leave it and its average bitwise as they
    were, and Muon's stacks never change (it would raise)."""
    from casmi.cuda_graph import StaticBatch, compile_static
    from casmi.forward.train import TrainConfig
    from casmi.training import EMA

    store, ps, g, n_adducts = toy
    shape, nll, rank, _ = rank_case(toy)
    nll_shape = KShape(**{**dataclasses.asdict(shape), "units": 0})
    comb = KCollator(store, ps, shape, g)(nll, rank)["buf"].cuda()
    only = KCollator(store, ps, nll_shape, g)(nll)["buf"].cuda()
    net = gpu_net(n_adducts)
    f_opts, prior_opts = net.optimizers(TrainConfig(model=net.f.cfg, optimizer="normuon"))
    emas = [EMA(list(net.f.parameters()), 0.9), EMA(list(net.prior.parameters()), 0.9)]
    alpha = torch.tensor(0.3, device="cuda")
    a = KStep(net, compile_static(KLoss(net, shape, 4)), (f_opts, prior_opts), emas, StaticBatch(shape, torch.device("cuda")),
              3.0, 3.0, alpha, warmup=1)
    b = KStep(net, compile_static(KLoss(net, nll_shape, 4)), (f_opts, []), emas[:1], StaticBatch(nll_shape, torch.device("cuda")),
              3.0, 3.0, alpha, warmup=1, pool=lambda: a.graph_pool())
    p0 = [p.detach().clone() for p in net.prior.parameters()]
    for _ in range(3):
        a(comb)
    p1 = [p.detach().clone() for p in net.prior.parameters()]
    assert any(not torch.equal(x, y) for x, y in zip(p0, p1, strict=True))
    f1 = [p.detach().clone() for p in net.f.parameters()]
    avg = [x.clone() for x in emas[1].avg]
    for _ in range(3):
        b(only)
    assert all(torch.equal(x, p) for x, p in zip(p1, net.prior.parameters(), strict=True))
    assert all(torch.equal(x, y) for x, y in zip(avg, emas[1].avg, strict=True))  # nor does its average move
    assert any(not torch.equal(x, p) for x, p in zip(f1, net.f.parameters(), strict=True))
    t = dict(zip(TOTALS, b.totals.tolist(), strict=True))
    assert t["prior_grad_norm"] == 0 and t["units"] == 0 and t["nonfinite"] == 0


S1_QUERIES = [  # qid, e180, own spectra, donors (ik14, spectra per own spectrum, -1: none), list (row, kind)
    (0, True, [6, 7], [("IK1", [0, 1]), ("IK5", [3, -1])], [(0, "truth"), (1, "slice"), (2, "slice"), (3, "generated"), (4, "window")]),
    (1, False, [0, 1, 2], [("IK0", [6, 7, -1])], [(1, "truth"), (0, "slice"), (2, "generated"), (5, "window")]),
    (2, True, [3, 4], [("IK1", [0, 2]), ("IK4", [8, 6])], [(2, "truth"), (3, "slice"), (4, "generated"), (0, "window"), (1, "window")]),
    (3, False, [6, 8], [], [(4, "truth"), (5, "slice"), (1, "generated")]),
]


@pytest.fixture(scope="module")
def kdirs(setup, tmp_path_factory):  # noqa: F811
    """kgroups, ksel and a fwd-v2-like checkpoint (a small model's configuration) over the toy store."""
    from test_e2s_kpack import ORDER

    from casmi.e2s.kpack import pack_store

    store, spectra = setup
    assert tuple(ORDER) == TOY_MOL
    root = tmp_path_factory.mktemp("ktrain")
    ps = PackedSpectra.build(spectra, max_peaks=64)
    groups, sel = root / "kgroups", root / "ksel"
    for d in (groups, sel):
        d.mkdir()
        pack_store([(store, i) for i in ORDER], d / "packed")
        ps.save(d / "spectra")
    write_kgroups(groups)
    don = pl.Struct({"mol_id": pl.Int64, "ik14": pl.String, "spectra": pl.List(pl.Int64)})
    pl.DataFrame({"qid": [q for q, *_ in S1_QUERIES], "mol_id": [200 + q for q, *_ in S1_QUERIES],
                  "e180": [e for _, e, *_ in S1_QUERIES], "formula": ["C"] * len(S1_QUERIES),
                  "own": [o for _, _, o, _, _ in S1_QUERIES],
                  "donors": [[{"mol_id": 300 + i, "ik14": k, "spectra": s} for i, (k, s) in enumerate(d)] for *_, d, _ in S1_QUERIES],
                  "window_n": [40, 0, 7, 0]},
                 schema_overrides={"qid": pl.UInt32, "own": pl.List(pl.Int64), "donors": pl.List(don)}).write_parquet(sel / "queries.parquet")
    pl.DataFrame([(q, r, k, k == "truth", f"IK{r}") for q, *_, lst in S1_QUERIES for r, k in lst],
                 schema={"qid": pl.UInt32, "row": pl.Int64, "kind": pl.String, "is_true": pl.Boolean, "ik14": pl.String},
                 orient="row").write_parquet(sel / "lists.parquet")
    member = {m: (g, r) for m, g, _, r, _ in KG_MEMBERS}
    for name, mols, k in (("s2", (103, 104), (2, 3)), ("memo", (101, 105), (2, 1))):
        pl.DataFrame({"mol_id": list(mols), "group": [member[m][0] for m in mols],
                      "spectra": [[3 * TOY_MOL[member[m][1]] + a for a in range(n)] for m, n in zip(mols, k, strict=True)]},
                     schema_overrides={"spectra": pl.List(pl.Int64)}).write_parquet(sel / f"{name}.parquet")
    cfg = ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=len(spectra.adducts))
    torch.manual_seed(1)
    fwd = root / "fwd.pt"
    torch.save({"config": {"model": dataclasses.asdict(cfg), "optimizer": "normuon", "ema_epochs": 0.5, "warmup_epochs": 1.0},
                "model": ForwardModel(cfg).state_dict()}, fwd)
    return root, groups, sel, fwd


@pytest.mark.gpu
def test_prepare_and_both_arms_end_to_end(kdirs, deterministic, monkeypatch):
    """`prepare`, then `train` of the mle arm, a killed and resumed copy of it, and the full arm, on the toy stores:
    41 steps (phase B from step 31), reads at 10, 20, 30, 31, 40 and 41 (full at 30, 31 and 41), gradient cosines every 5 phase-A steps. A
    correctness test of the loop (step order, the phase switch, the prior's optimiser, the reads against the mle arm,
    run directories opened fresh, resume), not of what the model learns. Deterministic kernels (no atomics, no
    on-device autotuning), so a resumed run must match the uninterrupted one exactly: with atomics, NorMuon amplifies
    their noise past any tolerance that would still catch a lost optimiser or average state."""
    import json

    import torch._inductor.config

    monkeypatch.setattr(torch._inductor.config, "deterministic", True)

    from casmi.e2s.ktrain import KConfig, next_alpha, prepare, train

    root, groups, sel, fwd = kdirs
    base = dict(steps=41, phase_b=0.25, workers=2, spectra_per_mol=2, nll_pairs=8_000, rank_pairs=20_000,
                eval_pairs=20_000, count_pairs=20_000, read_every=10, diag_every=5, log_every=5, prior_hidden=16,
                kill_nll=1e9, kill_donor=1e9, groups=str(groups), sel=str(sel), fwd=str(fwd), base_dir=str(root / "base"),
                mle_dir=str(root / "mle"), exclude="")  # toy stores: no corpus panel to hold out
    prepare(KConfig(arm="mle", **base))
    prep = json.loads((root / "base/prepare.json").read_text())
    assert prep["dropped_s2_rows"] == 2 and prep["hits"] >= 1
    assert prep["base"]["reference"] == "base" and np.isfinite(prep["base"]["sel"]["sel"])
    load = lambda d, f: [json.loads(x) for x in (root / d / f).read_text().splitlines()]  # noqa: E731
    reads = [10, 20, 30, 31, 40, 41]

    mle = KConfig(arm="mle", run_dir=str(root / "mle"), **base)
    assert mle.boundary == 31 and mle.read_steps() == reads
    train(mle)
    assert json.loads((root / "mle/result.json").read_text())["status"] == "done"
    assert [r["step"] for r in load("mle", "reads.jsonl")] == reads
    index = np.load(root / "mle/index.npz")
    # Cells: per query the truth, then the stored order. A donor's own structure (by ik14) is marked in its read.
    assert np.argwhere(index["s1_donor_row"]).tolist() == [[1, 1], [6, 1], [11, 2], [13, 1]]
    assert index["nll_q"].tolist() == [0, 0, 1, 1, 1, 2, 2, 3, 3]  # the truths' own spectra, by query
    log = load("mle", "log.jsonl")
    assert {r["phase"] for r in log} == {"A", "B"} and sum(r["steps"] for r in log) == 41
    assert all(r["prior_grad_norm"] == 0 and r["ce"] == 0 for r in log)
    with pytest.raises(AssertionError, match="opened fresh"):
        train(mle)

    # Killed at the read of step 20 (an NLL line no run can pass), then resumed from its checkpoint to the end.
    cut = KConfig(arm="mle", run_dir=str(root / "mle_r"), **(base | {"kill_nll": -1e9, "kill_nll_after": 0.45}))
    train(cut)
    killed = json.loads((root / "mle_r/result.json").read_text())
    assert killed["status"] == "killed" and killed["step"] == 20
    before = load("mle_r", "log.jsonl")
    train(dataclasses.replace(cut, kill_nll=1e9, resume=True))
    assert json.loads((root / "mle_r/result.json").read_text())["status"] == "done"
    assert [r["step"] for r in load("mle_r", "reads.jsonl")] == reads
    after = load("mle_r", "log.jsonl")[len(before):]
    assert sum(r["steps"] for r in before) == 20 and sum(r["steps"] for r in after) == 21
    # Weights, optimisers, average and stream restored: every read of the resumed run is the uninterrupted run's.
    nll = lambda d, s: np.load(root / d / "reads" / f"{s}.npz")["nll"]  # noqa: E731
    for s in reads:
        np.testing.assert_array_equal(nll("mle_r", s), nll("mle", s), err_msg=f"read {s}")
    assert json.loads((root / "mle_r/plan.json").read_text())["nll"]["digest"] == json.loads(
        (root / "mle/plan.json").read_text())["nll"]["digest"]

    full = KConfig(arm="full", run_dir=str(root / "full"), **base)
    train(full)
    assert json.loads((root / "full/result.json").read_text())["status"] == "done"
    log = load("full", "log.jsonl")
    a, b = [r for r in log if r["phase"] == "A"], [r for r in log if r["phase"] == "B"]
    assert sum(r["steps"] for r in a) == 31 and sum(r["steps"] for r in b) == 10
    assert all(r["prior_ce"] > 0 and r["prior_grad_norm"] > 0 for r in a)
    assert all(r["prior_ce"] == 0 and r["prior_grad_norm"] == 0 and r["alpha"] == 0 for r in b)
    assert sum("grad_cos" in r for r in a) == 7 and not any("grad_cos" in r for r in b)  # steps 0, 5, ..., 30
    rd = load("full", "reads.jsonl")
    assert [r["step"] for r in rd] == reads and all(r["reference"] == "mle" for r in rd)
    # S1 at every read; the diagnostics (S2, memo, probes, fp32) at every 3rd read's step, the boundary and the end.
    assert full.full_reads() == {30, 31, 41}
    assert all(("s2" in r) == ("probe" in r) == ("fp32" in r) == (r["step"] in {30, 31, 41}) for r in rd)
    # alpha: each phase-A read moves it by the guard's gap (`next_alpha`); the logged steps use the current one.
    i, prev = 0, 0
    for r in rd:
        assert r["alpha"] == pytest.approx(full.alphas[i])
        assert all(x["alpha"] == pytest.approx(full.alphas[i]) for x in a if prev < x["step"] <= r["step"])
        if r["step"] < full.boundary:
            i = next_alpha(i, r["nll"]["guard"], len(full.alphas), full.nll_tol)
        prev = r["step"]
    # The prior and its average are frozen in phase B: the averaged prior read at 41 is the one read at 31.
    prior = lambda s: {k: v for k, v in torch.load(root / f"full/ema_{s}.pt", weights_only=False)["model"].items()  # noqa: E731
                       if k.startswith("prior.")}
    p10, p31, p41 = prior(10), prior(31), prior(41)
    assert p31 and all(torch.equal(p31[k], p41[k]) for k in p31) and any(not torch.equal(p10[k], p31[k]) for k in p31)
    last = rd[-1]
    for k in ("sel", "vs_ref", "vs_base", "nll", "probe", "gate", "s2", "memo", "swap_gate", "fp32"):
        assert k in last, k
    assert last["nll"]["guard"]["n"] > 0 and np.isfinite(last["nll"]["guard"]["se"])
    assert last["fp32"]["top1_agree"] > 0.5
    ck = torch.load(root / "full/ckpt.pt", map_location="cpu", weights_only=False)
    assert ck["state"]["step"] == 41 and len(ck["opts"]) == 3 and len(ck["emas"]) == 2  # NorMuon, AdamW; the prior's
