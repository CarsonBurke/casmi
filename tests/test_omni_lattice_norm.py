"""`casmi.omni.lattice_norm`: the exact unseen-lattice normaliser against its oracle, `kinetics.NormaliserRows` over
the same rows materialised (every unseen row at log weight 0), on toy packed batches: its rows are the host lattice's
unselected rows (`casmi.omni.lattice.Lattice` drawing all of them), its torch reference and (on the GPU) its fused
kernel give the oracle's values and gradients, its prep kernels their CPU twins', and it replays in a CUDA graph."""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import numpy as np
import pytest
import torch
from test_e2s_kpack import packed, setup  # noqa: F401  (module fixtures)
from test_e2s_ktrain import holding_shape, toy  # noqa: F401
from test_omni_structure import TOY_ADDUCTS, run, structure

from casmi.chem import ELEMENT_MASSES, ELEMENTS
from casmi.e2s.gpumatch import expand
from casmi.e2s.kpack import RaggedCollator
from casmi.forward.data import I_H, I_O
from casmi.forward.kinetics import INST_WIDTH, Emission, NormaliserRows
from casmi.forward.model import INDEX_FIELDS
from casmi.omni.contracts import OmniShape, lattice_index, structure_index
from casmi.omni.lattice import Lattice, box_counts, pair_seeds
from casmi.omni.lattice_norm import (
    FLAG_NATS,
    NF,
    ExactLatticeNorm,
    _canonical_mass,
    _none,
    _reference,
    exact_check,
    lattice_hv,
    lattice_hv_backward,
    merge,
    unseen_rows,
)
from casmi.omni.structure import Structure

E = len(ELEMENTS)
ALL = 1 << 20  # a sample past every toy instance's unseen lattice: the host draws all of it
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernel runs on CUDA")
BATCHES = ((np.array([0, 2, 1, 3, 5, 5, 2]), np.array([0, 3, 6, 1, 7, 8, 0])),
           (np.array([5, 3, 1, 0, 2, 2]), np.array([8, 2, 4, 0, 6, 7])))


def own_formulas(store, i_mol) -> np.ndarray:
    """Each instance's molecule formula (`Lattice`'s: its store row's last formula)."""
    off = np.asarray(store.formula_off, np.int64)
    return np.asarray(store.formulas)[off[np.asarray(i_mol) + 1] - 1].astype(np.int64)


def norm_batch(store, ps, i_mol, i_spec, sample: int = ALL):
    """A toy batch whose shape holds the exact normaliser's box (`box_counts`), its lattice rows drawn with
    `sample`: the shape, its buffer and its rows' count."""
    rs = holding_shape(store, ps, i_mol, i_spec)
    lat = Lattice(store, ps, sample)
    total = int(lat.counts(i_mol, i_spec).sum())
    box, combos = (int(n.sum()) for n in box_counts(own_formulas(store, i_mol)))
    shape = OmniShape(**dataclasses.asdict(rs), lattice=-(-(total + 1) // 64) * 64, lattice_sample=sample,
                      lattice_box=box, lattice_combos=combos)
    buf = RaggedCollator(store, ps, shape)(i_mol, i_spec)["buf"]
    lat(i_mol, i_spec, pair_seeds(i_mol, i_spec), shape.views(buf.numpy()))
    return shape, buf, total


class Setup(NamedTuple):
    """S over a toy batch with its exact normaliser (`norm`), the expanded batch, views and index, and acquisition
    terms, classes and an energy normaliser (random, of the scale a trained model's take)."""

    s: Structure
    norm: ExactLatticeNorm
    batch: dict
    v: dict
    shape: OmniShape
    index: dict
    inst: torch.Tensor
    cls: torch.Tensor
    z: torch.Tensor
    adducts: tuple[str, ...]


def setup_norm(toy, batch: int = 0, device: str = "cpu", seed: int = 0) -> Setup:  # noqa: F811
    store, ps, _, n_adducts = toy
    shape, buf, _ = norm_batch(store, ps, *BATCHES[batch])
    s = structure(n_adducts, seed).to(device)
    out, v = run(s, shape, buf.to(device))
    b, x = expand(v, shape)  # the batch `run` expanded
    S = shape.spectra
    g = torch.Generator().manual_seed(seed)
    inst = (0.5 * torch.randn(S, INST_WIDTH, generator=g)).to(device).requires_grad_()
    z = (3.0 + torch.randn(S, 4, generator=g)).to(device).requires_grad_()
    cls = s.lattice.adduct_class[v["s_adduct"].long()[v["i_spec"].long()[:S]]]
    return Setup(s, out.norm, {k: t.long() if k in INDEX_FIELDS else t for k, t in (b | x).items()}, v, shape,
                 structure_index(x) | lattice_index(v, shape), inst, cls, z, TOY_ADDUCTS[:n_adducts])


def oracle(t: Setup) -> tuple[NormaliserRows, torch.Tensor]:
    """`NormaliserRows` over every unseen row materialised (validity left to the oracle's own `item_table`, so the
    op's intervals are checked too), valued by the same head and psi, and those rows' table terms."""
    box = t.norm.box
    rs, u = unseen_rows(box, items=False)
    dev = u.device
    mass = _canonical_mass(u)
    ones = torch.ones(len(u), dtype=torch.bool, device=dev)
    terms, _ = t.s.lattice.rows(t.norm.psi, u, mass, box.M[rs], box.mol[rs], t.cls[rs], ones)
    nb = {"row_spec": rs, "row_mass": mass, "row_h": u[:, I_H], "row_o": u[:, I_O],
          "row_formula": torch.arange(len(u), device=dev), "row_lattice": ones}
    em = Emission(t.adducts).to(dev)
    return NormaliserRows(em, t.batch | {"table_vec": u}, nb, torch.zeros(len(u), device=dev)), terms


def oracle_outputs(nr: NormaliserRows, terms, t: Setup):
    """The oracle's kinetic, absmax and detected, -inf where an instance's rows hold no valid item (its -1e30)."""
    kin, absmax = nr.kinetic(terms, t.inst, t.cls)
    return _none(kin), absmax, _none(nr.detected(terms, t.inst, t.cls, t.z))


def oracle_top(nr: NormaliserRows, terms, t: Setup) -> torch.Tensor:
    """Per instance the oracle's largest capped logit over its rows' valid items (-inf for none)."""
    k = nr._rows(terms, t.inst, t.cls)
    row = torch.where(k.valid[..., None], k.capped, -torch.inf).flatten(1).amax(1).detach()
    return torch.full((t.inst.shape[0],), -torch.inf, device=row.device).scatter_reduce(0, k.rs, row, "amax")


def outputs(norm, terms, inst, cls, z):
    kin, absmax = norm.kinetic(terms, inst, cls)
    return kin, absmax, norm.detected(terms, inst, cls, z)


def grads(kin, det, params, seed: int = 1):
    """Gradients of a random weighting of the finite outputs (what any loss reads)."""
    g = torch.Generator().manual_seed(seed)
    wk = torch.randn(kin.shape, generator=g).to(kin.device)
    wd = torch.randn(det.shape, generator=g).to(det.device)
    loss = torch.where(torch.isfinite(kin), kin, 0.0).mul(wk).sum() + torch.where(torch.isfinite(det), det, 0.0).mul(wd).sum()
    return torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)


def params_of(t: Setup):
    head = t.s.lattice
    return [t.norm.psi, t.inst, t.z, *head.e.parameters(), *head.block.parameters(), *head.shared.parameters()]


def assert_matches(a, b, what: str, rtol: float, atol: float):
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if x is None or y is None:
            assert (x is None or not x.any()) and (y is None or not y.any()), f"{what} {i}: one side unreached"
            continue
        scale = float(y.abs().max()) if y.numel() else 0.0
        torch.testing.assert_close(x, y, rtol=rtol, atol=atol * max(1.0, scale), msg=f"{what} {i}")


# ------------------------------------------------------------------------------------------------------ rows


@pytest.mark.parametrize("batch", [0, 1])
def test_unseen_rows_are_the_host_lattices_unselected_rows(toy, batch):  # noqa: F811
    """The device box less reach and selection, each row with a valid plain item, is per instance exactly the
    host's unselected lattice (`Lattice` drawing all of it: its sampled rows)."""
    store, ps, _, _ = toy
    i_mol, i_spec = BATCHES[batch]
    shape, buf, _ = norm_batch(store, ps, i_mol, i_spec)
    s = structure(toy[3])
    with torch.no_grad():
        out, v = run(s, shape, buf)
    assert int(out.norm.overflow) == 0
    rs, u = unseen_rows(out.norm.box)
    got = {(int(t), tuple(r)) for t, r in zip(rs.tolist(), u.tolist(), strict=True)}
    assert len(got) == len(rs), "no row twice"
    li = lattice_index(v, shape)
    drawn = li["lattice_valid"] & ~li["lattice_seen"]
    host = {(int(t), tuple(r)) for t, r in zip(li["lattice_inst"][drawn].tolist(), v["lattice"][drawn].long().tolist(),
                                               strict=True)}
    assert (v["i_lattice_rest"] == v["i_lattice_unseen"]).all(), "the host drew every unseen row"
    assert got == host and len(got) > 50


def test_box_counts_are_the_boxes_the_device_enumerates(toy):  # noqa: F811
    """`box_counts` per instance is the device box's: its H counts times its heavy combinations."""
    store, ps, _, _ = toy
    i_mol, i_spec = BATCHES[0]
    shape, buf, _ = norm_batch(store, ps, i_mol, i_spec)
    with torch.no_grad():
        out, _ = run(structure(toy[3]), shape, buf)
    box = out.norm.box
    n = len(i_mol)
    want_box, want_combos = box_counts(own_formulas(store, i_mol))
    np.testing.assert_array_equal(box.ncombo[:n].numpy(), want_combos)
    np.testing.assert_array_equal((box.ncombo * box.ii[:, 0])[:n].numpy(), want_box)
    assert (box.ncombo[n:] == 0).all()


def test_capacity_cut_is_prefix_closed_and_counted(toy):  # noqa: F811
    """A box capacity short of the batch's drops instances whole from the first that does not fit, counted."""
    store, ps, _, _ = toy
    i_mol, i_spec = BATCHES[0]
    shape, buf, _ = norm_batch(store, ps, i_mol, i_spec)
    boxes, _ = box_counts(own_formulas(store, i_mol))
    short = dataclasses.replace(shape, lattice_box=int(boxes[:3].sum()) + int(boxes[3]) - 1)
    with torch.no_grad():
        out, _ = run(structure(toy[3]), short, buf)
    box = out.norm.box
    assert box.ok[:3].all() and not box.ok[3:].any()
    assert int(box.overflow) == len(i_mol) - 3
    rs, _ = unseen_rows(box)
    assert (rs < 3).all()


# ------------------------------------------------------------------------------------------------ the oracle


@pytest.mark.parametrize("batch", [0, 1])
def test_reference_is_the_oracle(toy, batch):  # noqa: F811
    """`_reference` (the CPU path) gives `NormaliserRows`' kinetic and detected masses over the materialised unseen
    rows, and their gradients into psi, the head, the acquisition terms and z."""
    t = setup_norm(toy, batch)
    nr, terms = oracle(t)
    kin, absmax, det = outputs(t.norm, None, t.inst, t.cls, t.z)
    okin, oabs, odet = oracle_outputs(nr, terms, t)
    assert torch.isfinite(kin).any() and torch.isfinite(det).any()
    torch.testing.assert_close(kin, okin, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(det, odet, rtol=1e-5, atol=1e-5)
    assert 0 < absmax <= oabs + 1e-5  # the oracle's spans every item of the rows, invalid ones too
    torch.testing.assert_close(t.norm.unseen_max, oracle_top(nr, terms, t), rtol=1e-5, atol=1e-5)
    ps = params_of(t)
    assert_matches(grads(kin, det, ps), grads(okin, odet, ps), "gradient", 1e-4, 1e-4)


def test_exact_check_agrees_chunks_alike_and_flags_a_gap(toy):  # noqa: F811
    """The read-time check over every instance finds no gap in the op's outputs, whatever its chunking (one
    instance a chunk, or all in one: alike up to the head's GEMM rounding), skips the instances not asked for, and flags an output off by more than
    FLAG_NATS (and only it)."""
    t = setup_norm(toy, 0)
    norm, b, inst, cls, z = t.norm, t.batch, t.inst, t.cls, t.z
    with torch.no_grad():
        kin, _ = norm.kinetic(None, inst, cls)
        z = torch.where(torch.isfinite(kin), torch.logaddexp(z, torch.where(torch.isfinite(kin), kin, 0.0)), z)
        det = norm.detected(None, inst, cls, z)  # under the merged normaliser, as `kinetics._row_logits` has it
    em = Emission(t.adducts)
    on = norm.box.ok.clone()
    whole = exact_check(norm, em, b, inst, cls, z, kin, det, on)
    single = exact_check(norm, em, b, inst, cls, z, kin, det, on, chunk_rows=1)
    assert int(whole.flagged) == 0 and float(whole.gap.max()) < 1e-5
    torch.testing.assert_close(single.kinetic, whole.kinetic, rtol=1e-6, atol=1e-6)  # GEMM rounding by row position
    torch.testing.assert_close(single.detected, whole.detected, rtol=1e-6, atol=1e-6)
    assert ((whole.kinetic_share >= 0) & (whole.kinetic_share <= 1))[on].all()
    i = int(torch.nonzero(torch.isfinite(det)).flatten()[1])
    off = det.clone()
    off[i] += 2 * FLAG_NATS
    some = on.clone()
    some[int(torch.nonzero(on).flatten()[0])] = False
    bad = exact_check(norm, em, b, inst, cls, z, kin, off, some)
    assert int(bad.flagged) == 1 and bad.gap[i] > FLAG_NATS
    assert not torch.isfinite(bad.detected[~some]).any() and (bad.gap[~some] == 0).all()


# --------------------------------------------------------------------------------------------- the GPU paths


@CUDA
def test_prep_kernels_are_their_cpu_twins(toy):  # noqa: F811
    """`lattice_combos` and `lattice_hv` (and its backward) on the GPU are their CPU implementations' (the
    intervals as H-count sets: an empty one has many spellings)."""
    box = setup_norm(toy, 0, "cuda").norm.box  # `lattice_box` on each device: its tables are the kernels' outputs
    cbox = setup_norm(toy, 0, "cpu").norm.box
    assert torch.equal(box.gc.cpu(), cbox.gc)
    real = cbox.gc[:, 0] < cbox.ii.shape[0]
    torch.testing.assert_close(box.cf.cpu()[real], cbox.cf[real], rtol=1e-6, atol=1e-7)
    g = torch.Generator().manual_seed(3)
    wx = torch.randn(NF, 32, generator=g)
    dhv = torch.randn(cbox.gc.shape[0], 32, generator=g)
    mass = torch.as_tensor(ELEMENT_MASSES, dtype=torch.float64)
    on = (box.gc, box.im, box.imass, mass.cuda())
    hv, chv = lattice_hv(wx.cuda(), *on), lattice_hv(wx, cbox.gc, cbox.im, cbox.imass, mass)
    torch.testing.assert_close(hv.cpu()[real], chv[real], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lattice_hv_backward(torch.where(real[:, None], dhv, torch.nan).cuda(), *on).cpu(),
                               lattice_hv_backward(dhv, cbox.gc, cbox.im, cbox.imass, mass), rtol=1e-5, atol=1e-4)
    nh = cbox.ii[:, 0].long()
    gi, gd = box.ci.cpu().long(), cbox.ci.long()
    jmax = int(nh.max()) + 2
    j = torch.arange(-1, jmax)
    for a in range(0, 8, 2):
        on_g = (j >= gi[:, a, None]) & (j <= gi[:, a + 1, None])
        on_c = (j >= gd[:, a, None]) & (j <= gd[:, a + 1, None])
        inside = (j >= 0)[None, :] & real[:, None]  # H counts a row can have (the at-precursor tests see -1 too)
        assert torch.equal(on_g & inside, on_c & inside), f"interval {a // 2}"


@CUDA
@pytest.mark.parametrize("batch", [0, 1])
def test_fused_kernel_is_the_oracle(toy, batch):  # noqa: F811
    """The fused kernel's kinetic and detected masses and gradients against the oracle's (values 1e-5, gradients
    1e-4) and the torch reference's on the same device tables."""
    t = setup_norm(toy, batch, "cuda")
    norm, inst, cls, z = t.norm, t.inst, t.cls, t.z
    assert int(norm.overflow) == 0
    nr, terms = oracle(t)
    kin, absmax, det = outputs(norm, None, inst, cls, z)
    okin, oabs, odet = oracle_outputs(nr, terms, t)
    assert torch.isfinite(kin).any() and torch.isfinite(det).any()
    torch.testing.assert_close(kin, okin, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(det, odet, rtol=1e-5, atol=1e-5)
    assert 0 < absmax <= oabs + 1e-5
    torch.testing.assert_close(norm.unseen_max, oracle_top(nr, terms, t), rtol=1e-5, atol=1e-5)
    ps = params_of(t)
    assert_matches(grads(kin, det, ps), grads(okin, odet, ps), "gradient vs oracle", 1e-4, 1e-4)
    hv, V, ap, bp = norm.tables(inst, cls)
    rkin, rabs, rtop = _reference(norm.box, hv, V, ap, bp, inst)
    rdet = _reference(norm.box, hv, V, ap, bp, inst, z)
    torch.testing.assert_close(kin, rkin, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(det, rdet, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(absmax, rabs, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(norm.unseen_max, rtop, rtol=1e-5, atol=1e-5)
    tabs = [hv, V, ap, bp, inst, z]
    assert_matches(grads(kin, det, tabs), grads(rkin, rdet, tabs), "table gradient vs reference", 1e-4, 1e-4)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize(("batch", "z_shift"), [(0, 0.0), (1, 0.0), (0, -40.0)])
def test_normalise_is_the_oracle(toy, batch, z_shift, device):  # noqa: F811
    """`normalise` (both passes and the hook's merge in one op, one backward pass on the GPU) gives what
    `kinetics._row_logits` composes from the oracle, its merged energy normaliser and the detected mass under it,
    and their gradients (values 1e-5, gradients 1e-4), and sets the monitors as `kinetic` does; also where the
    unseen rows' kinetic mass dominates z (z shifted down), so the merge's gradient runs mostly through them."""
    t = setup_norm(toy, batch, device)
    if z_shift:
        t = t._replace(z=(t.z.detach() + z_shift).requires_grad_())
    norm, inst, cls, z = t.norm, t.inst, t.cls, t.z
    zm, det = norm.normalise(None, inst, cls, z)
    nr, terms = oracle(t)
    okin, oabs = nr.kinetic(terms, inst, cls)
    ozm = merge(z, _none(okin))
    odet = _none(nr.detected(terms, inst, cls, ozm))
    assert torch.isfinite(det).any() and (zm != z).any()
    assert not z_shift or float((zm - z).max()) > 10.0, "the kinetic mass dominates"
    torch.testing.assert_close(zm, ozm, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(det, odet, rtol=1e-5, atol=1e-5)
    assert 0 < norm.absmax <= oabs + 1e-5
    torch.testing.assert_close(norm.unseen_max, oracle_top(nr, terms, t), rtol=1e-5, atol=1e-5)
    ps = params_of(t)
    assert_matches(grads(zm, det, ps), grads(ozm, odet, ps), "gradient vs oracle", 1e-4, 1e-4)


@CUDA
@pytest.mark.parametrize("fused", [False, True])
def test_whole_path_replays_in_a_cuda_graph(toy, fused):  # noqa: F811
    """The whole training path (`LatticeHead.norm`'s box and tables, both passes, the hook's merge of the kinetic
    mass into z, and the backward into psi, the head, the acquisition terms and z; as `normalise` or as its three
    steps) captured once replays a new step's psi, acquisition terms and z (copied into the static inputs) to the
    eager values and gradients, bit for bit: no host sync or host constant in the step."""
    t = setup_norm(toy, 0, "cuda")
    head = t.s.lattice
    psi, inst, z = (x.detach().clone().requires_grad_() for x in (t.norm.psi, t.inst, t.z))
    params = [psi, inst, z, *head.e.parameters(), *head.block.parameters(), *head.shared.parameters()]

    def step():
        norm = head.norm(psi, t.batch, t.v, t.shape, t.index)
        if fused:
            zz, det = norm.normalise(None, inst, t.cls, z)
        else:
            kin, _ = norm.kinetic(None, inst, t.cls)
            zz = merge(z, kin)
            det = norm.detected(None, inst, t.cls, zz)
        loss = torch.where(torch.isfinite(det), det, 0.0).sum() + zz.sum()
        return [loss, norm.absmax, norm.unseen_max, norm.overflow, *torch.autograd.grad(loss, params)]

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = step()
    g = torch.Generator(device="cuda").manual_seed(5)
    with torch.no_grad():
        for x in (psi, inst, z):
            x.add_(0.1 * torch.randn(x.shape, generator=g, device="cuda"))
    graph.replay()
    eager = step()
    for a, e in zip(outs, eager, strict=True):
        assert torch.equal(a, e)


def test_box_is_full_precision_under_autocast(toy):  # noqa: F811
    """`lattice_box` and the tables under the trainer's bf16 autocast are what they are without it (the isotope
    sums float32, as the oracle's): the op owns its precision."""
    t = setup_norm(toy, 0)
    head = t.s.lattice
    with torch.no_grad():
        plain = head.norm(t.norm.psi, t.batch, t.v, t.shape, t.index)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            cast = head.norm(t.norm.psi, t.batch, t.v, t.shape, t.index)
            tabs = cast.tables(t.inst, t.cls)
        for a, b in zip(plain.box, cast.box, strict=True):
            assert torch.equal(a, b)
        for a, b in zip(plain.tables(t.inst, t.cls), tabs, strict=True):
            assert a.dtype == b.dtype == torch.float32 and torch.equal(a, b)
