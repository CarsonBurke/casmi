"""`casmi.omni`: the reduction (every switch off is rung 1's `KNet` without fwd-v2's library embedding, which no arm
reads, output for output and gradient for gradient, on `tests/models/test_e2s_ktrain.py`'s toy packed batches), the batch layout's compatibility with `KShape`, and the loss
contract (the donor-centred candidate direction and the query direction are unchanged by any added f(c); each
objective against a brute-force reference)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from test_e2s_kpack import packed, setup  # noqa: F401  (module fixtures)
from test_e2s_ktrain import holding_shape, rank_case, toy  # noqa: F401

from casmi.chem import ELEMENTS
from casmi.e2s.gpumatch import expand
from casmi.e2s.kpack import PackedSpectra, RaggedCollator
from casmi.e2s.ktrain import KCollator, KLoss, KNet, KRead
from casmi.forward.data import ITEMS
from casmi.forward.model import ForwardConfig
from casmi.forward.train import hidden_matrices
from casmi.omni import objective
from casmi.omni.contracts import (
    ROW_TERMS,
    SPECTRUM_INDEX,
    Edits,
    OmniShape,
    RowTerms,
    Scores,
    check_units,
    lattice_index,
    spectrum_index,
    units,
)
from casmi.omni.model import OmniConfig, OmniLoss, OmniModel, OmniRead
from casmi.spectra import LIBS

# ------------------------------------------------------------------------------------------------ reduction


def rung1_name(name: str) -> str:
    """An omni parameter's `KNet` name: S's encoder and E's pair head are `KNet.f` split in two, same names."""
    for part in ("structure.encoder.", "emission."):
        if name.startswith(part):
            return "f." + name.removeprefix(part)
    return name


def pair(n_adducts: int, prior_hidden: int = 32, frag_layers: int = 0, gate_detach: bool = False):
    """KNet without the library embedding and the all-off OmniModel of one config, both holding a rung 1 KNet's
    weights (perturbed: zero-initialised outputs would hide differences) but its library rows: the omni model
    loads them as an arm loads fwd-v2's (`load_forward`, which drops the library), then the prior's."""
    cfg = ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=n_adducts, frag_layers=frag_layers)
    torch.manual_seed(0)
    rung1 = KNet(cfg, prior_hidden)
    for p in rung1.parameters():
        p.data.add_(0.02 * torch.randn_like(p))
    net = KNet(dataclasses.replace(cfg, library=False), prior_hidden)
    net.load_state_dict({k: t for k, t in rung1.state_dict().items() if not k.startswith("f.cond.lib.")})
    omni = OmniModel(OmniConfig(cfg, prior="head" if prior_hidden else "none", prior_hidden=prior_hidden,
                                gate_detach=gate_detach))
    assert omni.cfg.rung1 and not omni.cfg.model.library
    assert sorted(map(rung1_name, omni.state_dict())) == sorted(net.state_dict()), "the same modules, split"
    omni.load_forward(rung1.f.state_dict())
    if prior_hidden:
        omni.prior.load_state_dict(net.prior.state_dict())
    ref = net.state_dict()
    assert all(torch.equal(t, ref[rung1_name(k)]) for k, t in omni.state_dict().items())
    return net, omni


def as_omni(shape) -> OmniShape:
    return OmniShape(**dataclasses.asdict(shape))


def test_omni_shape_is_kshape_byte_for_byte(toy):  # noqa: F811
    shape, *_ = rank_case(toy)
    assert as_omni(shape).layout() == shape.layout()
    plain = dataclasses.replace(shape, units=0)
    assert as_omni(plain).layout() == plain.layout()
    extra = OmniShape(**dataclasses.asdict(shape) | {"members": 3, "queries": 8, "lattice": 64, "prior_inputs": True})
    lay, base = extra.layout()[0], shape.layout()[0]
    assert {"q_k", "q_query", "s_query", "s_raw_peaks", "n_omni", "i_lattice", "lattice", "m_class"} <= set(lay)
    assert lay["q_prior"][1] == (shape.units * 3 * shape.cands,) and lay["q_mol"][1] == base["q_mol"][1]


@pytest.fixture
def one_thread():
    """Bitwise comparisons on the CPU run at one intra-op thread. Reductions split across threads may sum in another
    order on each run: backward kernels (index_add's and scatter's: KLoss against itself differs by ~1e-8 at 8
    threads), and the read forward once the process has compiled and run CUDA work (after `test_omni_train`'s GPU
    tests, `KRead` against `OmniRead` differed by 7e-7 in 2 of 64 spec_ll at 12 threads, under deterministic
    algorithms too; never in a fresh process). One thread fixes the order."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.mark.parametrize("frag_layers", [0, 1])
def test_all_off_read_is_rung1_read(packed, frag_layers, one_thread):  # noqa: F811
    """`OmniRead` with every switch off returns `KRead`'s (without the library embedding) outputs exactly (no
    tolerance) from the same weights, whatever the spectra's libraries (at one thread: `one_thread`)."""
    store, spectra = packed
    ps = PackedSpectra.build(spectra, max_peaks=64)
    net, omni = pair(len(spectra.adducts), frag_layers=frag_layers)
    net.eval(), omni.eval()
    i_mol, i_spec = np.array([0, 1, 2, 3, 5, 5]), np.array([0, 3, 6, 1, 7, 8])
    rs = holding_shape(store, ps, i_mol, i_spec)
    v = rs.views(RaggedCollator(store, ps, rs)(i_mol, i_spec)["buf"])
    with torch.no_grad():
        a, b = KRead(net, rs, 4)(v), OmniRead(omni, as_omni(rs), 4)(v)
    assert int(a["edges"]) > 0 and set(b) == set(a)
    for k in a:
        torch.testing.assert_close(b[k], a[k], rtol=0, atol=0, msg=k)
    with torch.no_grad():  # and reads no library: the control is rung 1 without it
        c = OmniRead(omni, as_omni(rs), 4)(v | {"s_lib": (v["s_lib"] + 1) % len(LIBS)})
    for k in a:
        torch.testing.assert_close(c[k], a[k], rtol=0, atol=0, msg=k)


@pytest.mark.parametrize("gate_detach", [False, True])
def test_all_off_loss_and_gradients_are_rung1(toy, gate_detach, one_thread):  # noqa: F811
    """`OmniLoss` with every switch off returns `KLoss`'s sums exactly on a combined NLL + rank batch (KCollator's
    buffer, read through the `OmniShape` of the same `KShape`), and the same gradient on every parameter."""
    store, ps, g, n_adducts = toy
    shape, nll, rank, _ = rank_case(toy)
    net, omni = pair(n_adducts, gate_detach=gate_detach)
    v = shape.views(KCollator(store, ps, shape, g)(nll, rank)["buf"])
    a = KLoss(net, shape, 4, gate_detach=gate_detach)(v)
    b = OmniLoss(omni, as_omni(shape), 4)(v)
    assert set(a) <= set(b) and a["units"].item() == 3
    for k in a:
        torch.testing.assert_close(b[k], a[k], rtol=0, atol=0, msg=k)
    for out in (a, b):
        (out["nll"] / 3 + 0.3 * out["ce"] / 3 + out["prior_ce"] / 3).backward()
    grads = {n: p.grad for n, p in net.named_parameters()}
    for n, p in omni.named_parameters():
        ref = grads[rung1_name(n)]
        assert (p.grad is None) == (ref is None), n
        if ref is not None:
            torch.testing.assert_close(p.grad, ref, rtol=0, atol=0, msg=n)


def test_all_off_optimizers_split_like_knet(toy):  # noqa: F811
    from casmi.forward.train import TrainConfig

    _, _, _, n_adducts = toy
    net, omni = pair(n_adducts)
    tcfg = TrainConfig(model=net.f.cfg, optimizer="normuon")
    (fa, pa), sets = net.optimizers(tcfg), omni.optimizers(tcfg)
    assert set(sets) == {"core", "prior"}
    fb, pb = sets["core"], sets["prior"]

    def split(model, opts, rename=lambda n: n):
        """Per parameter (by its KNet name): its optimiser, slot and group hyperparameters (the order of a group's
        parameters is the modules' and differs: Muon and AdamW act per matrix, so it is not the optimiser's)."""
        name = {id(p): rename(n) for n, p in model.named_parameters()}
        return {name[id(p)]: (slot, type(o).__name__, repr({k: x for k, x in g.items() if k != "params"}))
                for slot, side in enumerate(opts) for o in side for g in o.param_groups for p in g["params"]}

    assert split(omni, (fb, pb), rung1_name) == split(net, (fa, pa))


def test_config_refuses_inconsistent_switches():
    cfg = ForwardConfig(n_adducts=2)
    for bad in ({"lattice": True}, {"emission": "kinetics"}, {"matching": "raw"}, {"prior": "head", "prior_hidden": 0},
                {"gate_detach": True, "query": True}, {"readout": True}, {"edit": True},
                {"emission": "kinetics", "adducts": ("[M+H]+", "[M-H]-")}):  # the molecule gate
        with pytest.raises(ValueError):
            OmniConfig(cfg, **bad)
    assert not OmniConfig(cfg, matching="donor").rung1 and OmniConfig(cfg, prior="none").rung1


def test_step_modules_refuse_shapes_missing_what_the_config_reads(toy):  # noqa: F811
    shape = as_omni(rank_case(toy)[0])
    cfg = ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=toy[3])
    with pytest.raises(ValueError, match="k >= 2"):
        OmniLoss(OmniModel(OmniConfig(cfg, matching="donor")), shape, 4)
    with pytest.raises(ValueError, match="prior_inputs"):
        OmniRead(OmniModel(OmniConfig(cfg, prior="scalar")), shape, 4)
    OmniLoss(OmniModel(OmniConfig(cfg, matching="donor")), dataclasses.replace(shape, members=2), 4)


@pytest.mark.parametrize("query", [False, True])
def test_kinetics_model_has_no_pair_head_and_loads_the_encoder(query):
    """With the kinetics emission there is no pair head anywhere (rung 2 needs no module deletion); a fwd-v2 state
    dict loads its encoder and, Q off, its per-peak gate into the emission's own (Q on: no own gate) and drops the
    rest of its head; every parameter is in exactly one optimiser."""
    from casmi.forward.model import ForwardModel
    from casmi.forward.train import TrainConfig

    cfg = OmniConfig(ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=2, noise_gate="peak"),
                     emission="kinetics", adducts=("[M+H]+", "[M-H]-"), prior="none", query=query)
    omni = OmniModel(cfg)
    top = {n.split(".")[2] for n, _ in omni.named_parameters() if n.startswith("structure.encoder.")}
    names = [n for n, _ in omni.named_parameters()]
    assert {"mol", "frag_mlp"} <= top and not any(h in n for n in names for h in ("film", "item_out", "noise_head"))
    assert any(n.startswith("emission.peak_noise.") for n in names) != query
    assert not any(n.startswith("structure.encoder.cond.") for n in names)
    fwd = ForwardModel(cfg.model)
    for p in fwd.parameters():  # off the init (PeakNoise's output starts at zero), so a load is visible
        p.data.normal_()
    omni.load_forward(fwd.state_dict())
    ref = fwd.state_dict()
    assert all(torch.equal(t, ref[k]) for k, t in omni.structure.encoder.state_dict().items())
    if not query:
        assert all(torch.equal(t, ref[k]) for k, t in omni.emission.state_dict().items()
                   if k.startswith(("cond.", "peak_noise.")))
    with pytest.raises(ValueError, match="neither"):
        omni.load_forward(ref | {"stray.weight": torch.zeros(1)})
    sets = omni.optimizers(TrainConfig(model=cfg.model, optimizer="normuon"))
    trained = [id(p) for o in sets["core"] for g in o.param_groups for p in g["params"]]
    assert set(sets) == {"core"} and sorted(trained) == sorted(id(p) for p in omni.parameters())


CFG = ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=2, library=False)  # the arms' (`OmniConfig`)
KIN = dataclasses.replace(CFG, noise_gate="peak")  # the kinetics emission's gate (`OmniConfig`)


@pytest.mark.parametrize("prior_hidden", [0, 16])
def test_fresh_all_off_model_is_a_fresh_knet_of_the_seed(prior_hidden):
    """Rung 1 trains from its seed, so the control must too: the trunk and the pair head drawn in fwd-v2's one stream
    (`build_forward`), then the prior head, parameter for parameter by KNet's name."""
    torch.manual_seed(0)
    net = KNet(CFG, prior_hidden)
    torch.manual_seed(0)
    omni = OmniModel(OmniConfig(CFG, prior="head", prior_hidden=prior_hidden) if prior_hidden
                     else OmniConfig(CFG, prior="none"))
    ref = net.state_dict()
    got = {rung1_name(k): t for k, t in omni.state_dict().items()}
    assert got.keys() == ref.keys() and all(torch.equal(got[k], ref[k]) for k in ref)


def test_the_all_off_core_set_is_knets_likelihood_side_in_its_order():
    """The order a step sums gradient norms and a Muon stacks its matrices in: KNet's, parameter for parameter and
    hidden matrix for hidden matrix, so the control's step is rung 1's bit for bit and not only to rounding."""
    net, omni = KNet(CFG, 32), OmniModel(OmniConfig(CFG, prior="head", prior_hidden=32))
    name = {id(p): rung1_name(n) for n, p in omni.named_parameters()}
    ref = {id(p): "f." + n for n, p in net.f.named_parameters()}
    core = omni.param_sets()["core"]
    assert [name[id(p)] for p in core.params] == [ref[id(p)] for p in net.f.parameters()]
    assert [name[id(p)] for p in core.hidden] == [ref[id(p)] for p in hidden_matrices(net.f)]


def test_the_switches_never_move_the_encoders_initialisation():
    torch.manual_seed(0)
    ref = OmniModel(OmniConfig(CFG)).structure.encoder.state_dict()
    for cfg in (OmniConfig(CFG, query=True), OmniConfig(KIN, emission="kinetics", adducts=("[M+H]+", "[M-H]-"))):
        torch.manual_seed(0)
        enc = OmniModel(cfg).structure.encoder.state_dict()
        assert all(torch.equal(t, ref[k]) for k, t in enc.items())


@pytest.mark.parametrize("cfg", [
    dict(emission="pair"),
    dict(emission="pair", edit=True),
    *(dict(emission="kinetics", readout=True, readout_grad=g, edit=e) for g in (False, True) for e in (False, True)),
], ids=str)
def test_param_sets_partition_by_the_losses_that_reach_them(cfg):
    """Every trained parameter is in exactly one set and each set's losses are those that reach it (from what the
    parts read: the pair head reads Q's gate alone, R reads S's states detached unless readout_grad, G reads q_p
    and the row states); a set no loss reaches is built only where the config leaves it so (none here)."""
    names = ("[M+H]+", "[M-H]-")
    kinetics = cfg["emission"] == "kinetics"
    omni = OmniModel(OmniConfig(KIN if kinetics else CFG, adducts=names if kinetics else (), query=True, **cfg))
    sets = omni.param_sets()
    ids = [id(p) for s in sets.values() for p in s.params]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in omni.parameters()}
    assert all({id(p) for p in s.hidden} <= {id(p) for p in s.params} for s in sets.values())
    edit = {"edit"} if cfg.get("edit") else set()
    readout = cfg.get("readout", False)
    expect = {"core": {"nll", "units", "edit"}, "prior": {"units"}}
    if cfg["emission"] == "pair":
        expect["q_rho"] = {"units"}  # Q's latent and spectrum heads: only log rho, in the matching
    if readout or edit:
        expect["q_state"] = ({"units"} if readout else set()) | edit
    s_state = ({"units"} if readout and cfg.get("readout_grad") else set()) | edit
    if s_state and cfg["emission"] == "pair":
        expect["s_state"] = s_state  # the pair emission's row head; the kinetics rows are core (no lattice here)
    assert {k: set(s.losses) for k, s in sets.items() if k not in ("readout", "edit")} == expect
    assert not any("noise_head" in n or "peak_noise" in n for n, _ in omni.named_parameters())  # Q's gate is E's


def test_lattice_rows_decode_to_their_instances():
    shape = OmniShape(rows=1, row_len=64, chunks=1, chunk_len=16, mols=8, atoms=64, bonds=64, formulas=16, frags=16,
                      codes=64, uspectra=8, upeaks=64, spectra=5, item_rows=64, pairs=64, peaks=64, edges=64,
                      lattice=8)
    lay = shape.layout()[0]
    assert lay["i_lattice"][1] == lay["i_lattice_rest"][1] == lay["i_lattice_unseen"][1] == (5,) and lay["lattice"][1] == (8, len(ELEMENTS)) and "m_lattice" not in lay
    i32 = lambda x: torch.tensor(x, dtype=torch.int32)  # noqa: E731
    # instance 0: 1 selected + 1 sampled of 9 unseen; instance 2: 2 selected + 1 sampled of 1 (all shipped)
    v = {"i_lattice": i32([1, 0, 2, 0, 0]), "i_lattice_rest": i32([1, 0, 1, 0, 0]),
         "i_lattice_unseen": i32([9, 0, 1, 0, 0]), "i_mol": i32([4, 1, 6, 0, 0])}
    ix = lattice_index(v, shape)
    assert ix["lattice_inst"].tolist() == [0, 0, 2, 2, 2, 5, 5, 5]
    assert ix["lattice_mol"].tolist() == [4, 4, 6, 6, 6, 0, 0, 0] and ix["lattice_valid"].sum() == 5
    assert ix["lattice_seen"].tolist() == [True, False, True, True, False, False, False, False]
    torch.testing.assert_close(ix["lattice_logw"], torch.tensor([0, np.log(9), 0, 0, 0, 0, 0, 0]).float())


def test_spectrum_index_is_what_expand_computes(packed):  # noqa: F811
    """Q's standalone index (spectrum fields only, so Q runs without candidates) and the model's (`expand`'s fields
    of the same names) agree: the two sources cannot drift."""
    store, spectra = packed
    ps = PackedSpectra.build(spectra, max_peaks=64)
    i_mol, i_spec = np.array([0, 1, 2, 3, 5, 5]), np.array([0, 3, 6, 1, 7, 8])
    rs = holding_shape(store, ps, i_mol, i_spec)
    v = rs.views(RaggedCollator(store, ps, rs)(i_mol, i_spec)["buf"])
    shape = as_omni(rs)
    ix, (_, x) = spectrum_index(v, shape), expand(v, shape)
    assert set(ix) == set(SPECTRUM_INDEX) and int(ix["u_valid"].sum()) > 0
    for k in SPECTRUM_INDEX:
        assert torch.equal(ix[k], x[k]), k


def test_check_units_refuses_what_the_objective_cannot_read():
    ok = (np.array([5, 4, 0]), np.array([2, 3, 0]), np.array([[0, 4, 0], [3, 1, 2], [0, 0, 0]]))
    check_units(*ok, members=3)
    for n, k, t in (([5, 4, 0], [1, 3, 0], ok[2]),  # a one-member unit
                    ([5, 4, 0], [2, 3, 1], ok[2]),  # members on a padding unit
                    ([5, 4, 0], [2, 3, 0], [[0, 5, 0], [3, 1, 2], [0, 0, 0]]),  # truth >= n
                    ([5, 4, 0], [2, 3, 0], [[0, 4, 0], [3, 3, 2], [0, 0, 0]])):  # duplicate truths
        with pytest.raises(ValueError):
            check_units(np.array(n), np.array(k), np.array(t), members=3)


def test_row_terms_layout():
    """The kinetic numbers' layout (rung 2's `casmi.forward.kinetics.ROW_TERMS`): five classes of alpha, kappa
    (ITEMS each) and E, then eta and w (8)."""
    assert ROW_TERMS == 5 * (2 * ITEMS + 1) + 1 + 8
    t = torch.arange(3 * ROW_TERMS, dtype=torch.float32).view(3, ROW_TERMS)
    r = RowTerms.of(t)
    assert r.alpha.shape == (3, 5, ITEMS) and r.barrier.shape == (3, 5) and r.w.shape == (3, 8)
    assert r.kappa[1, 2, 0] == t[1, 2 * (2 * ITEMS + 1) + ITEMS] and r.eta[2] == t[2, 5 * (2 * ITEMS + 1)]


# ------------------------------------------------------------------------------------------ loss contract


def grid(seed: int, U: int = 6, K: int = 4, C: int = 9, weighted: bool = True, readout: bool = True):
    """Random unit grids: unit sizes k in 0..K (a unit of one member and a padding unit included), list lengths
    n >= k with each member's truth a distinct column, log-weights 0 on the members' columns; scores whose weights
    are a member's 1-4 spectra times a rho in (.3, 1) (so members differ), an R term, and dead cells left at zero."""
    rng = np.random.default_rng(seed)
    base = OmniShape(rows=1, row_len=64, chunks=1, chunk_len=16, mols=64, atoms=64, bonds=64, formulas=64, frags=64,
                     codes=64, uspectra=64, upeaks=64, spectra=64, item_rows=64, pairs=64, peaks=64, edges=64,
                     units=U, cands=C, members=K, weighted=weighted)
    k = np.r_[0, 1, rng.integers(2, K + 1, U - 2)]
    n = np.maximum(k, rng.integers(K, C + 1, U)) * (k > 0)
    truth = np.zeros((U, K), np.int32)
    logw = rng.normal(size=(U, C)).astype(np.float32)
    for u in range(U):
        truth[u, : k[u]] = rng.permutation(n[u])[: k[u]] if k[u] else []
        logw[u, truth[u, : k[u]]] = 0
    v = {"q_n": torch.tensor(n, dtype=torch.int32), "q_k": torch.tensor(k, dtype=torch.int32),
         "q_truth": torch.tensor(truth.ravel()), "q_mol": torch.zeros(U * C, dtype=torch.int32),
         "q_prior": torch.ones(U * K * C, dtype=torch.uint8), "q_logw": torch.tensor(logw.ravel())}
    u = units(v, base)
    live = u.live.to(torch.float64)
    w = torch.tensor(rng.integers(1, 5, (U, K, 1)) * rng.uniform(.3, 1, (U, K, 1))) * live
    ll = (torch.tensor(rng.normal(size=(U, K, C)) * 3) * live).requires_grad_()
    r = (torch.tensor(rng.normal(size=(U, K, C))) * live).requires_grad_() if readout else None
    return u, Scores(ll, w, r), rng


def shifted(sc: Scores, u, rng) -> Scores:
    """sc plus the structure-only terms C1 must cancel, on live cells: per spectrum f1(c) (w f1 into ll: ll is a sum
    over spectra, so this is the only way a term reaches it), per cell f2(c) (into R's r), and per query g(i) (into ll,
    constant over c: a spectrum's own scale)."""
    U, K, C = sc.ll.shape
    live = u.live.to(torch.float64)
    f1, f2 = (torch.tensor(rng.normal(size=(U, 1, C)) * 10) for _ in range(2))
    g = torch.tensor(rng.normal(size=(U, K, 1)) * 10)
    return Scores(sc.ll + (sc.w * f1 + g) * live, sc.w, None if sc.r is None else sc.r + f2 * live)


def test_matched_readout_cancels_offsets_and_skips_ordinary_units():
    u, scores, _ = grid(3)
    matched = (torch.arange(len(u.k)) == 2)
    value = objective.matched_readout(scores.r, u, matched)
    row_bias = torch.arange(scores.r.shape[1])[None, :, None].to(scores.r)
    column_bias = torch.arange(scores.r.shape[2])[None, None, :].to(scores.r)
    moved = objective.matched_readout(scores.r + row_bias + column_bias, u, matched)
    torch.testing.assert_close(value, moved)
    value.backward()
    assert torch.count_nonzero(scores.r.grad[~matched]) == 0
    assert torch.count_nonzero(scores.r.grad[matched]) == 4


def test_likelihood_blocker_readout_is_centred_and_independent_of_likelihood():
    u, scores, _ = grid(3)
    ordinary = torch.arange(len(u.k)) == 2
    value = objective.blocker_readout(scores, u, ordinary)
    row_bias = torch.arange(scores.r.shape[1])[None, :, None].to(scores.r)
    column_bias = torch.arange(scores.r.shape[2])[None, None, :].to(scores.r)
    shifted_scores = Scores(scores.ll + row_bias, scores.w, scores.r + row_bias + column_bias)
    torch.testing.assert_close(objective.blocker_readout(shifted_scores, u, ordinary), value)
    assert torch.isfinite(value) and value > 0
    value.backward()
    assert scores.ll.grad is None
    assert torch.count_nonzero(scores.r.grad[~ordinary]) == 0
    assert torch.count_nonzero(scores.r.grad[ordinary]) > 0


@pytest.mark.parametrize("readout", [True, False])
def test_any_f_of_c_leaves_both_matching_directions_unchanged(readout):
    """C1: structure-only terms (a per-spectrum f(c), entering ll weighted by each member's spectra; a per-cell f(c);
    a per-query g(i)) change neither the donor-centred candidate direction nor the query direction, loss or gradient;
    rung 1's raw list CE moves."""
    for seed in range(5):
        u, sc, rng = grid(seed, readout=readout)
        moved = shifted(sc, u, rng)
        a, b = objective.matching(sc, u), objective.matching(moved, u)
        for key in ("ce", "qce", "top1", "units"):
            torch.testing.assert_close(b[key], a[key], rtol=1e-12, atol=1e-10, msg=key)
        assert a["ce"] > 0 and a["qce"] > 0
        leaves = [sc.ll] + ([sc.r] if readout else [])
        ga = torch.autograd.grad(a["ce"] + a["qce"], leaves)
        gb = torch.autograd.grad(b["ce"] + b["qce"], leaves)
        for x, y in zip(gb, ga, strict=True):
            torch.testing.assert_close(x, y, rtol=1e-10, atol=1e-10)
        assert (objective.list_ce(moved.raw, u)["ce"] - objective.list_ce(sc.raw, u)["ce"]).abs() > 1e-3
        assert (b["raw_ce"] - a["raw_ce"]).abs() > 1e-3 and not a["raw_ce"].requires_grad  # the diagnostic sees f


def test_plain_donor_centring_misses_a_per_spectrum_f():
    """Why the weights are in the contract: with members of unequal spectrum counts, the design's plain
    s - mean_{j != i} s keeps (w_i - mean w_j) f(c) of a per-spectrum f; with equal weights it is the same score as
    the weighted centring."""
    u, sc, rng = grid(1, readout=False)
    moved = shifted(sc, u, rng)
    plain = lambda x: x.raw - objective._others_mean(x.raw, u)  # noqa: E731
    two = ((u.k >= 2)[:, None, None] & u.live)
    assert ((plain(moved) - plain(sc))[two].abs().max() > 1e-2) and ((sc.w[two] != sc.w[two][0]).any())
    eq = Scores(sc.ll, torch.where(u.live, 2.0, 0.0).double(), None)
    torch.testing.assert_close(objective.donor_centred(eq, u)[two], plain(eq)[two], rtol=1e-12, atol=1e-12)


def test_matching_against_a_brute_force_reference():
    u, sc, _ = grid(7)
    out = objective.matching(sc, u)
    ll, w, r = (t.detach().numpy() for t in sc)
    k, n, truth, logw = u.k.numpy(), u.n.numpy(), u.truth.numpy(), u.logw.numpy()
    lse = lambda x: np.log(np.exp(x - x.max()).sum()) + x.max()  # noqa: E731
    ce = qce = rce = terms = top1 = 0.0
    for q in range(len(k)):
        if k[q] < 2:
            continue
        mu = [np.mean([ll[q, m, c] / w[q, m, c] for m in range(k[q])]) for c in range(n[q])]
        g = lambda i, c: ll[q, i, c] - w[q, i, c] * mu[c] + r[q, i, c]  # noqa: B023, E731
        for i in range(k[q]):
            donors = [j for j in range(k[q]) if j != i]
            z = np.array([ll[q, i, c] - w[q, i, c] * np.mean([ll[q, j, c] / w[q, j, c] for j in donors])
                          + r[q, i, c] - np.mean([r[q, j, c] for j in donors]) for c in range(n[q])]) + logw[q, : n[q]]
            ce += lse(z) - z[truth[q, i]]
            raw = ll[q, i, : n[q]] + r[q, i, : n[q]] + logw[q, : n[q]]
            rce += lse(raw) - raw[truth[q, i]]
            top1 += raw.argmax() == truth[q, i]
            col = np.array([g(ii, truth[q, i]) - np.mean([g(ii, truth[q, m]) for m in range(k[q])])
                            for ii in range(k[q])])
            qce += lse(col) - col[i]
            terms += 1
    assert out["units"].item() == terms
    np.testing.assert_allclose(out["ce"].item(), ce, rtol=1e-12)
    np.testing.assert_allclose(out["qce"].item(), qce, rtol=1e-12)
    np.testing.assert_allclose(out["raw_ce"].item(), rce, rtol=1e-12)
    assert out["raw_top1"].item() == top1
    pin = spread = 0.0
    for q in range(len(k)):
        if k[q] >= 2:
            m = r[q, : k[q], : n[q]].mean(0)
            pin, spread = pin + k[q] * np.mean(m**2), spread + k[q] * np.var(m)
    np.testing.assert_allclose(out["gauge"].item(), pin, rtol=1e-12)
    np.testing.assert_allclose(out["gauge_spread"].item(), spread, rtol=1e-12)


def test_the_gauge_pin_moves_only_what_the_centring_cancels():
    """The pin reads only R's member-mean m(c): it is 0 on member-centred logits, and its gradient is the same for
    every member of a cell (so it has no component along any centred direction, and adding it moves neither CE's
    optimum); dead cells and units of fewer than two members get none."""
    u, sc, _ = grid(3)
    out = objective.matching(sc, u)
    assert out["gauge"] > 0 and not out["gauge_spread"].requires_grad
    (g,) = torch.autograd.grad(out["gauge"], sc.r)
    two = (u.k >= 2)[:, None, None] & u.live
    assert (g[~two] == 0).all()
    for q in range(len(u.k)):
        if u.k[q] >= 2:
            kk, nn = u.k[q].item(), u.n[q].item()
            torch.testing.assert_close(g[q, :kk, :nn], g[q, :1, :nn].expand(kk, nn), rtol=0, atol=1e-14)
    k = u.k.clamp(min=1).to(sc.r.dtype)[:, None, None]
    centred = sc.r - torch.where(u.live, sc.r, 0).sum(1, keepdim=True) / k * u.live
    zero = objective.gauge(centred, u)
    torch.testing.assert_close(zero["gauge"], torch.zeros((), dtype=sc.r.dtype), rtol=0, atol=1e-24)
    torch.testing.assert_close(objective.matching(Scores(sc.ll, sc.w, centred), u)["ce"], out["ce"], rtol=1e-12,
                               atol=1e-10)


def test_list_ce_is_per_member_rung1_and_finite_on_padding():
    """The list CE over a K-member grid is the sum of each member's own raw-score CE over its list; dead members and
    padding units add nothing and leave a finite gradient."""
    u, sc, _ = grid(3, weighted=False, readout=False)
    s = sc.ll
    out = objective.list_ce(s, u)
    ref = sum(torch.logsumexp(s[q, i, : u.n[q]], 0) - s[q, i, u.truth[q, i]]
              for q in range(len(u.k)) for i in range(int(u.k[q])))
    torch.testing.assert_close(out["ce"], ref)
    assert out["units"].item() == int(u.k.sum())
    (g,) = torch.autograd.grad(out["ce"], s)
    assert torch.isfinite(g).all() and (g[0] == 0).all()


def test_edit_ce_against_a_brute_force_reference():
    rng = np.random.default_rng(0)
    n = np.array([3, 0, 5, 1])
    P, Op = len(n), int(n.sum()) + 3  # three padding options
    pair = np.r_[np.repeat(np.arange(P), n), np.full(3, P)]
    target = np.array([2, 0, 4, 0])
    logits = torch.tensor(rng.normal(size=Op), dtype=torch.float32)
    z = lambda m: torch.zeros(m, dtype=torch.int64)  # noqa: E731
    g = Edits(mol=z(P), query=z(P), n=torch.tensor(n), target=torch.tensor(target), pair=torch.tensor(pair),
              frag=z(Op), delta=torch.zeros(Op, 16, dtype=torch.int64), dmass=torch.zeros(Op, dtype=torch.float64))
    out = objective.edit_ce(logits, g)
    first = np.r_[0, np.cumsum(n)[:-1]]
    ref = sum(torch.logsumexp(logits[first[p] : first[p] + n[p]], 0) - logits[first[p] + target[p]]
              for p in range(P) if n[p])
    torch.testing.assert_close(out["edit_ce"], ref)
    assert out["edit_pairs"].item() == 3


@pytest.mark.gpu
def test_all_off_on_the_gpu_is_rung1_compiled_and_captured(toy):  # noqa: F811
    """On CUDA (the fused fragment, pair and match kernels `KForward.emit` dispatches to): the all-off `OmniRead`,
    compiled and captured in fp32, and the all-off `OmniLoss`, compiled, equal rung 1's eager outputs; the eager
    gradients agree. Tolerances are atomics' (`test_e2s_ktrain`'s), not exactness: the CPU tests carry that."""
    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static

    store, ps, g, n_adducts = toy
    net, omni = pair(n_adducts)
    net, omni = net.cuda(), omni.cuda()
    i_mol, i_spec = np.array([0, 1, 2, 3, 5, 5]), np.array([0, 3, 6, 1, 7, 8])
    rs = holding_shape(store, ps, i_mol, i_spec)
    buf = RaggedCollator(store, ps, rs)(i_mol, i_spec)["buf"].cuda()
    net.eval(), omni.eval()
    read = OmniRead(omni, as_omni(rs), 4)
    graphed = GraphedForward(read, compile_static(read), StaticBatch(rs, torch.device("cuda")), torch.float32)
    with torch.no_grad():
        ref = KRead(net, rs, 4)(rs.views(buf))
    for _ in range(2):  # the warm-up call, then the replay
        got = {k: t.clone() for k, t in graphed(buf).items()}
        for k in ref:
            torch.testing.assert_close(got[k].float(), ref[k].float(), rtol=1e-4, atol=1e-4, msg=k)
    assert graphed.graph is not None

    net.train(), omni.train()
    shape, nll, rank, _ = rank_case(toy)
    v = shape.views(KCollator(store, ps, shape, g)(nll, rank)["buf"].cuda())
    a = KLoss(net, shape, 4)(v)
    loss = OmniLoss(omni, as_omni(shape), 4)
    with torch.no_grad():
        comp = compile_static(loss)(v)
    for k in ("nll", "n_nll", "ce", "prior_ce", "units", "top1"):
        torch.testing.assert_close(comp[k].float(), a[k].float(), rtol=1e-4, atol=1e-4, msg=k)
    b = loss(v)
    for out in (a, b):
        (out["nll"] / 3 + 0.3 * out["ce"] / 3 + out["prior_ce"] / 3).backward()
    grads = dict(net.named_parameters())
    for n, p in omni.named_parameters():
        ref_p = grads[rung1_name(n)]
        assert (p.grad is None) == (ref_p.grad is None), n
        if p.grad is not None:
            torch.testing.assert_close(p.grad, ref_p.grad, rtol=1e-3, atol=1e-5, msg=n)
