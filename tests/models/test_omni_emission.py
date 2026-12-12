"""`casmi.omni.emission`'s kinetics form on `tests/scripts/test_e2s_kpack.py`'s toy packed batches.
- Q's outputs enter as offsets on the acquisition's terms, slot by slot. A Q that echoes the emission's own gate
  with zero offsets is exactly the Q-off model.
- The (row, peak) edge table reproduces the likelihood it was read from: every spectrum's log-likelihood, rebuilt
  from the table alone, equals the emission's, gradient included. Each edge's row, isotope order, column and ppm
  error is checked against the item geometry, and its gate against the peak's.
- With lattice rows (`merge_lattice`): each instance's formula and selected lattice rows merge into one mass order,
  every selected row annotates a peak at a plain item (the host enumerator's promise, kept on the device), and a
  sampled row is paid for in the normalisers alone: shipped there with weight 1 it changes no other edge's
  predicted share from what it does as an item row (the normaliser is exact when everything is shipped); its weight
  scales it; it explains no peak.
- `OmniModel` runs the kinetics emission end to end, S's row head included (and its lattice head).
- The fused row path (`casmi.kernels.kinetic_rows`) is the dense one: logits, the largest |logit|, the caps' depth
  and every gradient, lattice rows' plain items included, with and without item prices, and under prices far past
  the cap.
- The energy normaliser is max-shifted: it is the float64 log-sum-exp at logits float32's exp() overflows, log FLOOR
  for an instance without valid items, with finite gradients throughout.
- Item prices (`contracts.ItemPrice`, the emission's `price` hook): a zero price is no price; a price on one table
  row moves exactly the instances holding a row of it; a price on every item alike cancels, however large; priced by table row, a lattice row weighs in the normaliser
  as a sampled row what it does as a matched one (the partition is priced as the items are); priced item rows over
  unpriced normaliser rows are refused."""

from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from test_e2s_kpack import packed, setup  # noqa: F401  (module fixtures)
from test_e2s_ktrain import holding_shape
from torch import nn

from casmi.e2s.gpumatch import columns, count_edges, expand, item_table
from casmi.e2s.kpack import PackedSpectra, RaggedCollator
from casmi.forward.data import C13_SHIFT, I_H, I_O, ITEMS
from casmi.forward.kinetics import INVALID, N_ENERGIES, ROW_TERMS, NormaliserRows
from casmi.forward.model import INDEX_FIELDS, ForwardConfig
from casmi.omni.contracts import EdgeTable, OmniShape, QueryOut, StructureOut, lattice_index
from casmi.omni.emission import Emission, merge_lattice
from casmi.omni.lattice import Lattice
from casmi.omni.model import OmniConfig, OmniLoss, OmniModel, OmniRead
from casmi.spectra import LIBS

CASE = (np.array([0, 1, 2, 3, 5, 5]), np.array([0, 3, 6, 1, 7, 8]))


def model_cfg(names) -> ForwardConfig:
    return ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=len(names), noise_gate="peak",
                         noise_dim=16)


def collate(store, ps, shape, lat: Lattice | None, moved: int | None = None, unseen: int = 3) -> dict[str, torch.Tensor]:
    """The case's batch in `shape` (from zeros), with its instances' lattice rows where `lat` is given: as the
    enumerator ships them (selected, then sampled), or with `moved` its selected rows alone, of every instance with
    more than `moved` of them the last `moved` shipped as its sampled rows instead, standing for `unseen`
    unselected subformulas (weight unseen / moved): a controlled split of the same rows."""
    coll = RaggedCollator(store, ps, shape)
    buf = np.zeros(coll.nbytes, np.uint8)
    coll(*CASE, out=buf)
    v = shape.views(buf)
    if lat is not None:
        lat(*CASE, np.arange(len(CASE[0]), dtype=np.uint64), v)
        if moved is not None:
            n, rest = v["i_lattice"].astype(np.int64), v["i_lattice_rest"].astype(np.int64)
            start = np.cumsum(n + rest) - (n + rest)
            keep = np.concatenate([np.arange(a, a + c) for a, c in zip(start, n, strict=True)])
            for f in ("lattice", "lattice_mass"):
                rows = v[f][keep].copy()
                v[f][:] = 0
                v[f][: len(keep)] = rows
            v["i_lattice_rest"][:] = 0
            v["i_lattice_unseen"][:] = 0
            if moved:
                over = v["i_lattice"] > moved
                v["i_lattice"][over] -= moved
                v["i_lattice_rest"][over] = moved
                v["i_lattice_unseen"][over] = unseen
    return {k: torch.as_tensor(t) for k, t in v.items()}


@pytest.fixture(scope="module", params=[False, True], ids=["formulas", "lattice"])
def case(request, packed):  # noqa: F811
    """One batch of the case's instances, the structure table its formulas or (`lattice`) its formulas and lattice
    rows, selected and sampled, as the enumerator ships them (`collate`): the emission (own gate, table on, its
    parameters perturbed), the shape (edges counted over the emission's rows: `edge_rows`), the views and the
    expanded batch."""
    store, spectra = packed
    ps = PackedSpectra.build(spectra, max_peaks=64)
    names = tuple(spectra.adducts.names)
    torch.manual_seed(0)
    em = Emission(names, lattice=request.param, table=True, gate=model_cfg(names))
    for p in em.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    rs = holding_shape(store, ps, *CASE)
    lat = Lattice(store, ps, OmniShape.lattice_sample) if request.param else None
    n_lat = int(lat.counts(*CASE).sum()) if lat is not None else 0
    assert n_lat > 0 or lat is None
    base = dataclasses.asdict(rs) | {"lattice": n_lat + 5 if lat is not None else 0}  # padding rows too
    big = OmniShape(**(base | {"edges": rs.edges * 8}))
    v = collate(store, ps, big, lat)
    n, widest, trimmed = count_edges(v, big, rows=em.edge_rows(v, big))
    assert widest <= 16 and trimmed == 0
    shape = OmniShape(**(base | {"edges": -(-int(n.sum()) // 64) * 64 + 64}))
    v = collate(store, ps, shape, lat)
    b, x = expand(v, shape)
    batch = {k: t.long() if k in INDEX_FIELDS else t for k, t in (b | x).items()}
    return em, shape, v, batch, int(n.sum())


def table_rows(shape) -> int:
    return shape.formulas + shape.lattice


def terms_of(shape, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (0.3 * torch.randn(table_rows(shape), ROW_TERMS, generator=g)).requires_grad_()


def index_of(v, shape):
    return lattice_index(v, shape) if shape.lattice else None


def run(em, shape, v, batch, terms, q=None):
    return em(StructureOut(None, None, terms), q, batch, v, shape, index_of(v, shape), shape.edges, 16)


def echo(em, batch, shape, **offsets) -> QueryOut:
    """A Q that adds `offsets` (per slot) and carries the emission's own gate."""
    Su, Pu = shape.uspectra, shape.upeaks
    z = {"du1": torch.zeros(Su), "du2": torch.zeros(Su), "dr": torch.zeros(Su, 8), "floor_shift": torch.zeros(Su)}
    z |= offsets
    return QueryOut(z=torch.zeros(1, 4), log_rho=torch.zeros(Su), gate=em.peak_gate(batch).detach(),
                    state=torch.zeros(Pu, 4), **z)


def test_zero_offsets_and_the_own_gate_are_the_q_off_model(case):
    em, shape, v, batch, counted = case
    terms = terms_of(shape)
    off = run(em, shape, v, batch, terms)
    on = run(em, shape, v, batch, terms, echo(em, batch, shape))
    valid = torch.arange(shape.spectra) < v["n"][1]
    assert torch.isfinite(off.spec_ll[valid]).all() and int(off.edges) == counted
    assert int(off.edge_overflow) == 0 and int(off.hit_overflow) == 0
    assert torch.equal(off.spec_ll, on.spec_ll) and torch.equal(off.gate, on.gate)


@pytest.mark.parametrize("field", ["du1", "du2", "dr", "floor_shift"])
def test_an_offset_moves_its_own_slot_alone(case, field):
    """An offset on one distinct spectrum slot changes the likelihood of exactly that slot's instances (Q is per
    slot; the instances of other slots, the same molecule's included, do not move)."""
    em, shape, v, batch, _ = case
    terms = terms_of(shape)
    base = run(em, shape, v, batch, terms, echo(em, batch, shape)).spec_ll
    S = int(v["n"][1])
    inst_slot = batch["inst_spec"][:S]
    for slot in inst_slot.unique().tolist():
        d = torch.zeros(shape.uspectra, *((8,) if field == "dr" else ()))
        d[slot] = 0.7
        moved = run(em, shape, v, batch, terms, echo(em, batch, shape, **{field: d})).spec_ll[:S]
        changed = (moved - base[:S]).abs() > 1e-6
        assert changed.any() and torch.equal(changed, inst_slot == slot), (field, slot)


def table_likelihood(em, batch, t: EdgeTable, gate: torch.Tensor) -> torch.Tensor:
    """Each instance's log-likelihood from the edge table and the per-peak gate (instance peaks,): per peak the
    gate's mixture of the noise density and its edges' predicted shares times the measurement density (the edge's
    dmz in the sigma of the measurement model at the peak's m/z), the peaks weighted. The emission's likelihood,
    rebuilt from what a readout sees."""
    Q, S = batch["peak_mz"].shape[0], batch["spec_valid"].shape[0]
    real = torch.arange(t.peak.shape[0]) < t.n
    peak = torch.where(real, t.peak, 0)
    mz = batch["peak_mz"][peak].float()
    dom = batch["domain_id"][batch["peak_spec"][peak]]
    sigma = torch.sqrt((torch.exp(em.log_sigma_ppm.detach()[dom]) * mz * 1e-6) ** 2
                       + torch.exp(em.log_sigma_abs.detach()[dom]) ** 2)
    log_gauss = -0.5 * t.dmz**2 - torch.log(sigma) - 0.5 * math.log(2 * math.pi)
    lp = torch.where(real, t.log_share + log_gauss, -torch.inf)
    items = torch.full((Q,), -torch.inf).scatter_reduce(0, peak, lp.detach(), "amax")
    top = torch.where(torch.isfinite(items), items, 0.0)
    items = torch.log(torch.zeros(Q).index_add(0, peak, torch.exp(lp - top[peak]))) + top
    ps = batch["peak_spec"]
    noise = F.logsigmoid(gate) - batch["log_range"][ps]
    peak_ll = torch.logaddexp(items + F.logsigmoid(-gate), noise)
    return torch.zeros(S).index_add(0, ps, batch["peak_w"] * peak_ll)


def test_edge_table_rebuilds_the_likelihood_and_its_gradient(case):
    em, shape, v, batch, counted = case
    terms = terms_of(shape)
    out = run(em, shape, v, batch, terms)
    t = out.table
    assert t is not None and int(t.n) == counted <= t.peak.shape[0]
    # Peaks no edge reaches carry the noise term alone: the rebuild reads every peak's gate (Q's layout).
    gate = em.peak_gate(batch).detach()[batch["peak_u"]]
    rebuilt = table_likelihood(em, batch, t, gate)
    check = torch.arange(shape.spectra) < int(v["n"][1])
    torch.testing.assert_close(rebuilt[check], out.spec_ll[check], rtol=1e-5, atol=1e-4)
    g_out = torch.autograd.grad(out.spec_ll[check].sum(), terms, retain_graph=True)[0]
    g_tab = torch.autograd.grad(rebuilt[check].sum(), terms)[0]
    torch.testing.assert_close(g_tab, g_out, rtol=1e-4, atol=1e-5)
    assert g_out.abs().sum() > 0


def test_edge_table_geometry(case):
    """Per real edge: its table row is a formula of its instance's molecule or one of its instance's own lattice rows
    (then at a plain item); at isotope order 0 the item m/z (`item_table` on the row's composition and mass, the
    column, the instance's ion) is the peak's m/z less the edge's raw error (ppm plus the calibration offset);
    orders 1 and 2 sit about 1 and 2 C13 shifts above; the gate is the peak's; the padding holds the sentinels (the
    table row's is the table's size)."""
    em, shape, v, batch, _ = case
    t = run(em, shape, v, batch, terms_of(shape)).table
    n = int(t.n)
    Q, U = batch["peak_mz"].shape[0], shape.formulas
    assert (t.peak[n:] == Q).all() and (t.table_row[n:] == table_rows(shape)).all() and (t.log_share[n:] == 0).all()
    peak, row, iso, col = t.peak[:n], t.table_row[:n], t.iso[:n], t.col[:n]
    inst = batch["peak_spec"][peak]
    mol = v["i_mol"].long()[inst]
    lat = row >= U
    assert torch.equal(batch["formula_mol"][row[~lat]], mol[~lat])
    comp, mass = batch["formula_vec"], v["formula_mass"].double()
    if shape.lattice:
        assert lat.any() and (row[lat] < U + shape.lattice).all()
        ix = lattice_index(v, shape)
        assert torch.equal(ix["lattice_inst"][row[lat] - U], inst[lat]) and ix["lattice_seen"][row[lat] - U].all()
        shift, loss, _ = columns("cpu")
        assert ((shift[col[lat]] == 0) & (loss[col[lat]] == 0)).all()
        comp = merge_lattice(batch, v, shape, ix)["table_vec"]
        mass = torch.cat([mass, v["lattice_mass"].double()])
    else:
        assert not lat.any()
    assert set(iso.unique().tolist()) == {0, 1, 2} and ((col >= 0) & (col < ITEMS)).all()
    fv = comp[row]
    m, valid = item_table(mass[row], fv[:, I_H].long(), fv[:, I_O].long(), batch["spec_charge"][inst],
                          batch["spec_carrier_mass"][inst], batch["spec_carrier_h"][inst], batch["spec_pmz"][inst])
    item_mz = m.gather(1, col[:, None])[:, 0]
    pmz = batch["peak_mz"][peak]
    dom, mode = batch["domain_id"][inst], batch["mode"][inst]
    raw = (t.ppm[:n].double() + em.offset_ppm.detach().double()[dom, mode]) * pmz * 1e-6
    above = (pmz - raw - item_mz) * batch["spec_charge"][inst].abs()
    mono = iso == 0
    assert valid.gather(1, col[:, None])[:, 0][mono].all()
    torch.testing.assert_close(above[mono], torch.zeros_like(above[mono]), rtol=0, atol=1e-4)
    for k in (1, 2):
        assert ((above[iso == k] - k * C13_SHIFT).abs() < 0.01).all(), k
    gate = em.peak_gate(batch).detach()[batch["peak_u"][peak]]
    assert torch.equal(t.gate[:n].detach(), gate)


def lattice_case(case):
    em, shape, v, batch, counted = case
    if not shape.lattice:
        pytest.skip("lattice rows")
    return em, shape, v, batch, lattice_index(v, shape)


def test_merge_lattice_puts_each_instance_s_rows_in_one_mass_order(case):
    """`merge_lattice`: every instance's formula rows (`expand`'s) and its own selected lattice rows, nothing else,
    real rows first in (instance, mass) order, the dummy row last; each row's H and O its composition's; the
    sampled rows (and only they) its normaliser rows, with their weights."""
    em, shape, v, batch, ix = lattice_case(case)
    S, U, L = shape.spectra, shape.formulas, shape.lattice
    R = batch["row_mass"].shape[0]
    m = merge_lattice(batch, v, shape, ix)
    spec, mass, row = m["row_spec"].long(), m["row_mass"], m["row_formula"]
    assert spec.shape == (R + L,) and int(spec[-1]) == S - 1
    real = spec < S - 1
    k = int(real.sum())
    assert real[:k].all() and (spec[:k].diff() >= 0).all()
    same = spec[1:k] == spec[: k - 1]
    assert (mass[:k].diff()[same] >= 0).all()
    n_inst = int(v["n"][1])
    f_spec = batch["row_spec"].long()
    for s in range(n_inst):
        own = (ix["lattice_inst"] == s) & ix["lattice_seen"]
        want = set(batch["row_formula"][f_spec == s].tolist()) | set((U + torch.nonzero(own)[:, 0]).tolist())
        assert int((spec == s).sum()) == len(want) and set(row[spec == s].tolist()) == want, s
    assert torch.equal(m["row_lattice"][:k], row[:k] >= U)
    comp = m["table_vec"][row[:k]]
    assert torch.equal(m["row_h"][:k], comp[:, I_H].long()) and torch.equal(m["row_o"][:k], comp[:, I_O].long())
    sampled = ix["lattice_valid"] & ~ix["lattice_seen"]
    assert sampled.any() and torch.equal(m["norm_spec"].long() < S - 1, sampled)
    i = ix["lattice_inst"][sampled]
    want = torch.log(v["i_lattice_unseen"].double()[i] / v["i_lattice_rest"].double()[i]).float()
    torch.testing.assert_close(m["norm_logw"][sampled], want)
    assert torch.isinf(m["norm_logw"][~sampled]).all()


def test_every_selected_lattice_row_annotates_a_peak_at_a_plain_item(case):
    """The host enumerator (`casmi.omni.lattice`) selects a lattice row because its plain ion lies in a peak's
    window; the device matching must find that edge for every selected lattice row, and none for a sampled one."""
    em, shape, v, batch, ix = lattice_case(case)
    t = run(em, shape, v, batch, terms_of(shape)).table
    n, U = int(t.n), shape.formulas
    row, iso = t.table_row[:n], t.iso[:n]
    assert set((row[(row >= U) & (iso == 0)] - U).tolist()) == set(torch.nonzero(ix["lattice_seen"])[:, 0].tolist())
    assert not (~ix["lattice_seen"])[row[row >= U] - U].any()


def edge_shares(t: EdgeTable, U: int) -> dict[tuple, float]:
    n = int(t.n)
    keep = t.table_row[:n] < U
    keys = zip(*(x[:n][keep].tolist() for x in (t.peak, t.table_row, t.iso, t.col)), strict=True)
    return dict(zip(keys, t.log_share[:n][keep].tolist(), strict=True))


def test_a_sampled_row_weighs_in_the_normaliser_what_it_does_as_an_item_row(packed, case):  # noqa: F811
    """Shipped as a sampled row of weight 1, a selected lattice row leaves every formula edge's predicted share
    (and so the normalisers) as it is with the row matched; its instance alone loses that row's edges. A larger
    weight lowers its instance's shares and likelihood alone. Its gradient reaches its own plain items' terms."""
    em, shape, v, batch, _ = lattice_case(case)
    store, spectra = packed
    ps = PackedSpectra.build(spectra, max_peaks=64)
    lat = Lattice(store, ps, shape.lattice_sample)
    U = shape.formulas
    terms = terms_of(shape)
    out = {}
    for name, (k, unseen) in {"matched": (0, 0), "sampled": (1, 1), "heavier": (1, 4)}.items():  # one split of the rows
        vv = collate(store, ps, shape, lat, k, unseen)
        b, x = expand(vv, shape)
        bb = {kk: t.long() if kk in INDEX_FIELDS else t for kk, t in (b | x).items()}
        out[name] = (run(em, shape, vv, bb, terms), vv)
    matched, sampled = (edge_shares(out[k][0].table, U) for k in ("matched", "sampled"))
    assert matched.keys() == sampled.keys()
    for key, share in matched.items():
        assert abs(sampled[key] - share) < 1e-5, key
    moved = (out["sampled"][1]["i_lattice_rest"] > 0)
    inst = torch.arange(shape.spectra) < int(v["n"][1])
    heavy, light = out["heavier"][0].spec_ll, out["sampled"][0].spec_ll
    assert moved.any() and (heavy[moved & inst] < light[moved & inst]).all()
    torch.testing.assert_close(heavy[~moved & inst], light[~moved & inst], rtol=0, atol=0)
    g = torch.autograd.grad(heavy[inst].sum(), terms)[0]
    ix = lattice_index(out["heavier"][1], shape)
    rows = torch.nonzero(ix["lattice_valid"] & ~ix["lattice_seen"])[:, 0]
    assert (g[U + rows].abs().sum(1) > 0).all()


def test_a_normaliser_op_in_structure_out_replaces_the_sampled_rows(case):
    """`StructureOut.norm` (S's exact unseen-lattice normaliser, `contracts.LatticeNorm`) reaches the kinetics
    emission and stands in for the batch's sampled rows: the oracle (`NormaliserRows`) over those same rows, passed
    there, gives the sampled path's likelihood and gradient exactly; a row set of its own moves the likelihood."""
    em, shape, v, batch, ix = lattice_case(case)
    terms = terms_of(shape)
    ref = run(em, shape, v, batch, terms)
    g_ref = torch.autograd.grad(ref.spec_ll.sum(), terms)[0]
    m = merge_lattice(batch, v, shape, ix)
    nb = {"row_spec": m["norm_spec"], "row_mass": m["norm_mass"], "row_h": m["norm_h"], "row_o": m["norm_o"],
          "row_formula": m["norm_formula"], "row_lattice": torch.ones_like(m["norm_spec"], dtype=torch.bool)}
    b = batch | {k: t for k, t in m.items() if not k.startswith("norm_")}

    def with_norm(logw):
        norm = NormaliserRows(em.observe, b, nb, logw)
        return em(StructureOut(None, None, terms, norm=norm), None, batch, v, shape, ix, shape.edges, 16)

    got = with_norm(m["norm_logw"])
    assert torch.equal(got.spec_ll, ref.spec_ll)
    assert torch.equal(torch.autograd.grad(got.spec_ll.sum(), terms)[0], g_ref)
    heavier = with_norm(m["norm_logw"] + 1.0).spec_ll
    moved = torch.isfinite(m["norm_logw"])
    inst = torch.zeros(shape.spectra, dtype=torch.bool).index_fill_(0, m["norm_spec"].long()[moved], True)
    inst[-1] = False
    assert inst.any() and (heavier[inst] < ref.spec_ll[inst]).all()
    assert torch.equal(heavier[~inst], ref.spec_ll[~inst])
    with pytest.raises(ValueError, match="without lattice rows"):
        em.with_lattice = False
        try:
            em(StructureOut(None, None, terms, norm=NormaliserRows(em.observe, b, nb, m["norm_logw"])), None, batch,
               v, shape, ix, shape.edges, 16)
        finally:
            em.with_lattice = True


def test_omni_model_runs_the_kinetics_emission(packed, case):  # noqa: F811
    """S's row head (and lattice head) into the kinetics emission with its own gate: a finite loss whose gradient
    reaches the row and lattice heads, the acquisition, the gate and the measurement model; a finite read, which a
    change of every spectrum's library leaves bit for bit (no parameter is indexed by one)."""
    _, spectra = packed
    em, shape, v, batch, _ = case
    names = tuple(spectra.adducts.names)
    cfg = OmniConfig(model_cfg(names), emission="kinetics", lattice=bool(shape.lattice), adducts=names, prior="none")
    torch.manual_seed(0)
    omni = OmniModel(cfg)
    for p in omni.parameters():  # zero-initialised outputs would leave every row uniform
        p.data.add_(0.02 * torch.randn_like(p))
    assert isinstance(omni.emission, Emission) and omni.emission.peak_noise is not None
    with pytest.raises(ValueError, match="raw_peaks"):
        OmniLoss(omni, shape, 16)
    # The kinetics shape ships each slot's raw peak count (its cut flag); here every slot as kept, none cut.
    shape, v = dataclasses.replace(shape, raw_peaks=True), v | {"s_raw_peaks": v["s_peaks"].clone()}
    loss = OmniLoss(omni, shape, 16)._forward_tensor(v)
    assert torch.isfinite(loss["nll"]) and int(loss["edge_overflow"]) == 0 and int(loss["hit_overflow"]) == 0
    assert loss["logit_cap"][0] > 0 and loss["gate_cap"][0] == int(batch["up_valid"].sum())  # the caps' monitors
    loss["nll"].backward()
    grads = {n: p.grad for n, p in omni.named_parameters()}
    assert grads["emission.acquisition.t0"] is not None and grads["emission.peak_noise.out.bias"] is not None
    assert grads["emission.log_sigma_ppm"].abs().sum() > 0 and grads["structure.rows.out.weight"].abs().sum() > 0
    if shape.lattice:
        assert grads["structure.lattice.block.weight"].abs().sum() > 0
        assert grads["structure.lattice.e.0.weight"].abs().sum() > 0
    with torch.no_grad():
        read = OmniRead(omni, shape, 16)._forward_tensor(v)
        other = OmniRead(omni, shape, 16)._forward_tensor(v | {"s_lib": (v["s_lib"] + 1) % len(LIBS)})
    assert torch.isfinite(read["spec_ll"][: int(v["n"][1])]).all()
    assert not any("lib" in n for n in grads), "no library parameter (`ForwardConfig.library`)"
    for k in read:  # the library is read nowhere
        torch.testing.assert_close(other[k], read[k], rtol=0, atol=0, msg=k)


@pytest.mark.gpu
def test_compiled_graphed_emission_equals_the_cpu_reference(case):
    """The emission compiled (fullgraph, static shapes), under bf16 autocast and captured in a CUDA graph, against the
    eager CPU path (`gpumatch.match` and `mixture_likelihood`): likelihoods, edge table and the row terms' gradient;
    two replays bitwise equal."""
    em, shape, v, batch, counted = case
    terms = terms_of(shape)
    ref = run(em, shape, v, batch, terms)
    check = torch.arange(shape.spectra) < int(v["n"][1])
    g_ref = torch.autograd.grad(ref.spec_ll[check].sum(), terms)[0]
    dev = torch.device("cuda")
    gem = copy.deepcopy(em).to(dev)
    gv, gb = ({k: t.to(dev) for k, t in d.items()} for d in (v, batch))
    gt = terms.detach().to(dev).requires_grad_()
    mask = check.to(dev)

    def body(t):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = run(gem, shape, gv, gb, t)
        return (out.spec_ll * mask).sum(), out.spec_ll, out.edges, out.edge_overflow, out.table.log_share, out.table.n

    fn = torch.compile(body, fullgraph=True, dynamic=False)
    for _ in range(2):
        gt.grad = None
        fn(gt)[0].backward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    gt.grad = None
    with torch.cuda.graph(graph):
        got = fn(gt)
        got[0].backward()
    graph.replay()
    torch.cuda.synchronize()
    loss, spec_ll, edges, overflow, share, n = got
    assert int(edges) == counted and int(overflow) == 0 and int(n) == int(ref.table.n)
    torch.testing.assert_close(spec_ll.cpu()[check], ref.spec_ll[check].detach(), rtol=1e-5, atol=1e-4)
    k = int(n)
    torch.testing.assert_close(share.cpu()[:k], ref.table.log_share[:k].detach(), rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(gt.grad.cpu(), g_ref, rtol=1e-4, atol=1e-5)
    first = gt.grad.clone()
    gt.grad.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(gt.grad, first)


def test_the_emission_reports_how_deep_its_logits_and_gate_sit_in_their_caps(case):
    """`EmissionOut.logit_cap` and `gate_cap` (`casmi.forward.model.cap_stats`): the valid item logits' and the
    emission's own gate's counts and |x| sums near and over their caps and their signed extremes, consistent with
    logit_absmax (over every entry, so at least the valid extremes' |x|) and the over-cap counts; row terms
    scaled up push a growing share of the logits past the cap, and the count of valid logits does not move."""
    from casmi.forward.model import CAP_NEAR, CAP_STATS, LOGIT_CAP, NOISE_GATE_BOUND

    em, shape, v, batch, _ = case
    stats = []
    for scale in (1.0, 100.0, 1000.0):
        with torch.no_grad():
            out = run(em, shape, v, batch, terms_of(shape) * scale)
        s = dict(zip(CAP_STATS, out.logit_cap.tolist(), strict=True))
        assert out.logit_cap.dtype == torch.float64 and s["n"] > 0 and s["n"] == int(s["n"])
        assert s["n"] >= s["near"] >= s["over"] >= 0
        assert s["near_abs"] >= CAP_NEAR * LOGIT_CAP * s["near"] and s["over_abs"] >= LOGIT_CAP * s["over"]
        assert s["over_abs"] <= float(out.logit_absmax) * s["over"] * (1 + 1e-6)
        assert s["min"] <= s["max"] and max(-s["min"], s["max"]) <= float(out.logit_absmax)
        assert (max(-s["min"], s["max"]) > LOGIT_CAP) == (s["over"] > 0)
        stats.append(s)
        g = dict(zip(CAP_STATS, out.gate_cap.tolist(), strict=True))  # the emission's own gate (Q off)
        assert g["n"] == int(batch["up_valid"].sum()) and g["near_abs"] >= CAP_NEAR * NOISE_GATE_BOUND * g["near"]
        assert -math.inf < g["min"] <= g["max"] < math.inf
    assert len({s["n"] for s in stats}) == 1
    assert stats[0]["over"] < stats[1]["over"] < stats[2]["over"]
    # With Q, the gate's depth is Q's (here none reported: echo's QueryOut carries no gate_cap).
    assert run(em, shape, v, batch, terms_of(shape), echo(em, batch, shape)).gate_cap is None


def test_native_energy_prices_require_formula_rows(case):
    em, shape, v, batch, _ = case
    if shape.lattice:
        batch = batch | merge_lattice(batch, v, shape, index_of(v, shape), sampled=False)
    spec = em.spectrum_terms(batch, v, None)
    priced = batch | {"row_price": torch.zeros(batch["row_spec"].numel(), N_ENERGIES)}
    terms = terms_of(shape)
    if shape.lattice:
        with pytest.raises(ValueError, match="require native fragment formula rows"):
            em.observe.row_logits(terms, spec, priced)
    else:
        want = em.observe.row_logits(terms, spec, batch)[1]
        torch.testing.assert_close(em.observe.row_logits(terms, spec, priced)[1], want, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "price_width,price_shift",
    [(0, 0.0), (ITEMS, 0.0), (ITEMS, 120.0), (1, 0.0), (1, 120.0),
     (N_ENERGIES, 0.0), (N_ENERGIES, 120.0)],
    ids=["unpriced", "priced", "priced-past-overflow", "row-price", "row-price-past-overflow",
         "energy-price", "energy-price-past-overflow"],
)
def test_the_fused_row_path_is_the_dense_one(case, price_width, price_shift):
    """`casmi.kernels.kinetic_rows` against `casmi.forward.kinetics.Emission`'s dense row path, both on CUDA: the
    sorted sub-row logits, the largest |logit| before the cap, the valid logits' depth in it (`cap_stats`; row terms
    scaled so some pass the cap), and a random readout's gradient in the row terms and every acquisition term. With
    lattice rows, their item rows (a lattice row's plain items) without the sampled normaliser rows, which the fused
    path does not take. Also compare random item, shared row and per-energy prices and their gradients. A shared
    price is checked against the same price expanded in all items. A shift by 120 makes unshifted exp() overflow
    float32."""
    from casmi.forward.model import CAP_STATS

    em, shape, v, batch, _ = case
    dev = torch.device("cuda")
    gem = copy.deepcopy(em).to(dev)
    gv, gb = ({k: t.to(dev) for k, t in d.items()} for d in (v, batch))
    if shape.lattice:
        gb = gb | merge_lattice(gb, gv, shape, index_of(gv, shape), sampled=False)
        assert "norm_spec" not in gb and bool(gb["row_lattice"].any())
        if price_width == N_ENERGIES:
            priced = gb | {"row_price": torch.full((gb["row_spec"].numel(), N_ENERGIES), price_shift, device=dev)}
            spec = gem.spectrum_terms(gb, gv, None)
            for gem.fused in (False, True):
                with pytest.raises(ValueError, match="require native fragment formula rows"):
                    gem.observe.row_logits(terms_of(shape).to(dev), spec, priced)
            return
    with torch.no_grad():
        spec = gem.spectrum_terms(gb, gv, None)
        if price_width == N_ENERGIES:
            # Explicitly exercise stepped spectra and the unused node of a three-energy spectrum.
            spec = spec._replace(u1=spec.u1.new_tensor([1.0, 0.7, 0.4, 0.2]).expand_as(spec.u1),
                                 u2=spec.u2.new_tensor([0., 0.3, 0.6, 0.9]).expand_as(spec.u2))
            log_pi = spec.log_pi.new_full(spec.log_pi.shape, -math.log(N_ENERGIES))
            log_pi[::2] = log_pi.new_tensor([-math.log(N_ENERGIES - 1)] * (N_ENERGIES - 1) + [INVALID])
            spec = spec._replace(log_pi=log_pi)
    up = torch.randn(3 * gb["row_spec"].shape[0], ITEMS, device=dev, generator=torch.Generator(dev).manual_seed(2))
    price = None
    if price_width:
        price = torch.randn(gb["row_spec"].shape[0], price_width, device=dev,
                            generator=torch.Generator(dev).manual_seed(4)) + price_shift
    modes = [(False, False), (True, False)]
    if price_width == 1:
        modes.append((True, True))
    for scale in (1.0, 30.0):
        terms = (terms_of(shape) * scale).detach().to(dev)
        got = {}
        for fused, expanded in modes:
            gem.observe.fused = fused
            t = terms.clone().requires_grad_()
            sp = type(spec)(*(x.clone().requires_grad_() for x in spec))
            pr = price.clone().requires_grad_() if price is not None else None
            priced = {"row_price": pr.expand(-1, ITEMS) if expanded else pr} if pr is not None else {}
            _, logits, extra, absmax, cap = gem.observe.row_logits(t, sp, gb | priced)
            assert extra is None
            (logits * up).sum().backward()
            got[fused, expanded] = {"logits": logits.detach(), "absmax": absmax, "cap": cap, "terms": t.grad} | {
                k: x.grad for k, x in zip(sp._fields, sp, strict=True)} | ({"price": pr.grad} if pr is not None else {})
        eager = got[False, False]
        if price_width == N_ENERGIES:
            active = gb["spec_valid"][gb["row_spec"].long()]
            inactive_last = gb["inst_spec"][gb["row_spec"].long()] % 2 == 0
            assert eager["price"][active & inactive_last, -1].count_nonzero() == 0
            assert eager["price"][active, :-1].abs().sum(0).min() > 0
            assert eager["price"][active & ~inactive_last, -1].count_nonzero() > 0
        assert got[True, False]["cap"].dtype == torch.float64
        if scale > 1:  # the caps' counts see logits on both sides of the cap
            stats = dict(zip(CAP_STATS, eager["cap"].tolist(), strict=True))
            assert 0 < stats["over"] < stats["n"]
        # float32's spacing grows with the logits' magnitude: a uniform shift cancels in the softmax, but each term
        # carries about (1 + shift / cap) times the rounding it has at the cap (job 22474: 2.3e-4 on 1 of 528k
        # gradient elements at +120)
        tol = 1e-4 * (1 + price_shift / 30.0)
        for k, ref in eager.items():
            if k not in ("absmax", "cap"):
                assert torch.isfinite(ref).all(), k
            # A shared price accumulates the rounding across the row's item gradients.
            atol = tol * math.sqrt(ITEMS) if price_width in (1, N_ENERGIES) and k == "price" else tol
            for mode in modes[1:]:
                torch.testing.assert_close(got[mode][k], ref, rtol=tol, atol=atol,
                                           msg=lambda m, k=k, s=scale: f"{k} x{s}: {m}")
            if price_width == 1:
                torch.testing.assert_close(got[True, False][k], got[True, True][k], rtol=1e-5, atol=atol)


def test_physics_mask_only_changes_bilateral_and_veto(case):
    em, shape, v, batch, _ = case
    if shape.lattice:
        batch = batch | merge_lattice(batch, v, shape, index_of(v, shape), sampled=True)
    spec = em.spectrum_terms(batch, v, None)
    gate = em.peak_gate(batch)[batch["peak_u"]]
    measure = (em.offset_ppm, em.log_sigma_ppm, em.log_sigma_abs)
    batch = batch | {"veto_cut": torch.zeros_like(batch["spec_valid"])}
    truth = torch.arange(batch["spec_valid"].numel()) == 0
    assert batch["spec_valid"][truth].all()
    terms = terms_of(shape)

    def observe(b):
        return em.observe(terms, spec, gate, measure, b, shape.edges, 16, table=True, bilateral=True, veto=True)

    all_inst = observe(batch)
    truth_inst = observe(batch | {"physics_inst": truth})
    for k in ("spec_ll", "table", "edges", "edge_overflow", "hit_overflow"):
        torch.testing.assert_close(truth_inst[k], all_inst[k], atol=0, rtol=0)
    for k in ("observed", "predicted"):
        x = getattr(all_inst["bilateral"], k)
        torch.testing.assert_close(getattr(truth_inst["bilateral"], k), torch.where(truth[batch["peak_spec"]], x, 0.))
    for k in ("missing", "divergence"):
        x = getattr(all_inst["bilateral"], k)
        torch.testing.assert_close(getattr(truth_inst["bilateral"], k), torch.where(truth, x, 0.))
    torch.testing.assert_close(truth_inst["bright_absence"], torch.where(truth, all_inst["bright_absence"], 0.))


def test_the_energy_normaliser_is_the_float64_log_sum_exp_past_float32_s_range():
    """Logits around +200 and -200 (an unshifted exp() gives inf and 0 in float32): z is the float64 log-sum-exp
    over each instance's valid items, log FLOOR for an instance whose rows have none (instance 2) or that has no rows
    (instance 3), and the gradient is finite and the softmax's."""
    from casmi.forward.kinetics import energy_normaliser
    from casmi.kernels.kinetic_rows import FLOOR, _partition

    g = torch.Generator().manual_seed(0)
    n, K = 7, 4
    rs = torch.tensor([0, 0, 0, 1, 1, 2, 2])
    capped = (torch.randn(n, ITEMS, K, generator=g) * 5 + torch.tensor([200.0, 200, 200, -200, -200, 0, 0])[:, None, None])
    valid = torch.rand(n, ITEMS, generator=g) < 0.5
    valid[5:] = False
    x = capped.clone().requires_grad_()
    z = energy_normaliser(x, valid, rs, 4)
    ref = torch.stack([torch.logsumexp(capped.double()[rs == s][valid[rs == s]], 0) for s in (0, 1)])
    torch.testing.assert_close(z[:2].double(), ref, rtol=0, atol=1e-4)
    assert (z[2:] == math.log(FLOOR)).all()
    z[:2].sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad[~valid] == 0).all() and (x.grad[5:] == 0).all()
    for s in (0, 1):  # per energy the softmax over the instance's valid items: sums to 1
        torch.testing.assert_close(x.grad[rs == s].sum((0, 1)), torch.ones(K))

    # Reconstitute the node-price row layout from the independent dense logits.
    masked = capped.masked_fill(~valid[..., None], -torch.inf)
    row_max = masked.amax(1)
    safe_row_max = torch.where(torch.isfinite(row_max), row_max, 0.)
    row_sum = torch.exp(masked - safe_row_max[:, None, :]).sum(1)
    node_z, has, top, scaled_total = _partition(torch.cat([row_max, row_sum], 1), rs, 4)
    assert has[:2].all() and not has[2:].any()
    torch.testing.assert_close(node_z, z, rtol=0, atol=1e-4)
    # The saved factors retain softmax accuracy even when adding log(total) rounds the final log Z.
    probs = torch.exp(masked - top[rs, None, :]) / scaled_total[rs, None, :]
    torch.testing.assert_close(probs, x.grad, rtol=2e-6, atol=1e-7)
    nan = capped.clone()
    nan[0, valid[0].nonzero()[0, 0], 1] = torch.nan  # a NaN logit poisons its instance's z at its energy alone
    z = energy_normaliser(nan, valid, rs, 4)
    assert z[0, 1].isnan() and not z[0, [0, 2, 3]].isnan().any() and not z[1:].isnan().any()


class TablePrice(nn.Module):
    """An `ItemPrice` by structure table row: every item of a row of table row r priced P[r, item], a materialised
    normaliser row alike (`norm`: False leaves those unpriced). Keeps the last batch it priced."""

    def __init__(self, P: torch.Tensor, norm: bool = True):
        super().__init__()
        self.P, self.norm, self.seen = P, norm, None

    def forward(self, s, q, b, v, shape):
        self.seen = b
        out = {"row_price": self.P[b["row_formula"]]}
        if self.norm and "norm_spec" in b:
            out["norm_price"] = self.P[b["norm_formula"]]
        return out


def priced(em, P, norm: bool = True):
    pem = copy.deepcopy(em)
    pem.price = TablePrice(P, norm)
    return pem


def test_a_zero_price_is_no_price(case):
    em, shape, v, batch, _ = case
    terms = terms_of(shape)
    off = run(em, shape, v, batch, terms)
    on = run(priced(em, torch.zeros(table_rows(shape), ITEMS)), shape, v, batch, terms)
    assert torch.equal(off.spec_ll, on.spec_ll)


def test_invalid_row_price_shapes_are_refused(case):
    em, shape, v, batch, _ = case
    spec = em.spectrum_terms(batch, v, None)
    rows = batch["row_spec"].shape[0]
    terms = terms_of(shape)
    for price_shape in [(rows,), (rows + 1, 1), (rows, 2)]:
        with pytest.raises(ValueError, match="row prices must have shape"):
            em.observe.row_logits(terms, spec, batch | {"row_price": torch.zeros(price_shape)})


@pytest.mark.parametrize("width", [ITEMS, N_ENERGIES], ids=["item-price", "energy-price"])
def test_a_price_on_every_item_alike_cancels_however_large(case, width):
    """The same positive price on every candidate row cancels per energy, including normaliser rows."""
    em, shape, v, batch, _ = case
    got = []
    value = torch.linspace(120., 220., N_ENERGIES) if width == N_ENERGIES else torch.full((ITEMS,), 200.)
    priced_emission = priced(em, value.expand(table_rows(shape), -1))
    if shape.lattice and width == N_ENERGIES:
        with pytest.raises(ValueError, match="require native fragment formula rows"):
            run(priced_emission, shape, v, batch, terms_of(shape))
        return
    for pem in (em, priced_emission):
        terms = terms_of(shape)
        out = run(pem, shape, v, batch, terms)
        out.spec_ll.sum().backward()
        got.append((out.spec_ll.detach(), terms.grad))
    for off, on in zip(*got, strict=True):
        assert torch.isfinite(on).all()
        torch.testing.assert_close(on, off, rtol=1e-5, atol=1e-4)  # measured: ~1e-5 at most, gradients included


def test_a_price_on_one_table_row_moves_its_instances_alone(case):
    """A price on table row r's items changes the likelihood of exactly the instances with a row of r (in their
    item rows or their normaliser rows); the price's gradient reaches r and no table row the instances do not hold."""
    em, shape, v, batch, _ = case
    terms = terms_of(shape)
    S = int(v["n"][1])
    base = run(em, shape, v, batch, terms).spec_ll[:S]
    pem = priced(em, torch.zeros(table_rows(shape), ITEMS))
    run(pem, shape, v, batch, terms)
    b = pem.price.seen
    rows = [(b["row_spec"], b["row_formula"])] + ([(b["norm_spec"], b["norm_formula"])] if "norm_spec" in b else [])
    tried = 0
    for r in torch.cat([f[sp < S] for sp, f in rows]).unique().tolist()[:6]:
        P = torch.zeros(table_rows(shape), ITEMS)
        P[r] = 0.8
        P.requires_grad_()
        pem.price.P = P
        moved = run(pem, shape, v, batch, terms).spec_ll[:S]
        holds = torch.zeros(S, dtype=torch.bool)
        for sp, f in rows:
            holds[sp[(f == r) & (sp < S)]] = True
        changed = (moved - base).abs() > 1e-6
        assert changed.any() and torch.equal(changed, holds), r
        g = torch.autograd.grad(moved.sum(), P)[0].abs().sum(1)
        held = torch.zeros(table_rows(shape), dtype=torch.bool)
        for sp, f in rows:
            held[f[sp < S]] = True
        assert g[r] > 0 and not g[~held].any()  # the instances' own table rows alone, padding rows none
        tried += 1
    assert tried


@pytest.mark.parametrize("price_width", [ITEMS, 1], ids=["item", "row"])
def test_a_priced_lattice_row_weighs_in_the_normaliser_what_it_does_as_an_item_row(packed, case, price_width):  # noqa: F811
    """`test_a_sampled_row_weighs_in_the_normaliser_what_it_does_as_an_item_row` under prices by table row: a
    lattice row shipped as a sampled row of weight 1 leaves every formula edge's predicted share as it is matched,
    so the normaliser rows are priced as the item rows are (and the price is not merely added to one of them)."""
    em, shape, v, batch, _ = lattice_case(case)
    store, spectra = packed
    ps = PackedSpectra.build(spectra, max_peaks=64)
    lat = Lattice(store, ps, shape.lattice_sample)
    U = shape.formulas
    terms = terms_of(shape)
    P = 0.5 * torch.randn(table_rows(shape), price_width, generator=torch.Generator().manual_seed(3))
    pem = priced(em, P)
    out = {}
    for name, k in {"matched": 0, "sampled": 1}.items():
        vv = collate(store, ps, shape, lat, k, k)
        b, x = expand(vv, shape)
        bb = {kk: t.long() if kk in INDEX_FIELDS else t for kk, t in (b | x).items()}
        out[name] = run(pem, shape, vv, bb, terms)
    matched, sampled = (edge_shares(out[k].table, U) for k in ("matched", "sampled"))
    assert matched.keys() == sampled.keys()
    unpriced = edge_shares(run(em, shape, *collate_expand(store, ps, shape, lat), terms).table, U)
    assert max(abs(unpriced[k] - matched[k]) for k in matched) > 1e-3  # the prices move the shares
    for key, share in matched.items():
        assert abs(sampled[key] - share) < 1e-5, key


def collate_expand(store, ps, shape, lat):
    vv = collate(store, ps, shape, lat, 0, 0)
    b, x = expand(vv, shape)
    return vv, {kk: t.long() if kk in INDEX_FIELDS else t for kk, t in (b | x).items()}


def test_priced_item_rows_over_unpriced_normaliser_rows_are_refused(packed, case):  # noqa: F811
    em, shape, v, batch, _ = lattice_case(case)
    store, spectra = packed
    ps = PackedSpectra.build(spectra, max_peaks=64)
    vv = collate(store, ps, shape, Lattice(store, ps, shape.lattice_sample), 1, 1)  # sampled rows: normaliser rows
    b, x = expand(vv, shape)
    bb = {kk: t.long() if kk in INDEX_FIELDS else t for kk, t in (b | x).items()}
    with pytest.raises(ValueError, match="norm_price"):
        run(priced(em, torch.zeros(table_rows(shape), ITEMS), norm=False), shape, vv, bb, terms_of(shape))
