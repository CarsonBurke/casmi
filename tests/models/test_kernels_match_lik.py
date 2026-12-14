import math
import time

import pytest
import torch
import triton as tr
import triton.language as tl
from torch.library import triton_op, wrap_triton

from casmi.models.e2s.gpumatch import (
    COL_ALL,
    COL_CARRIER,
    COL_EITHER,
    COL_PLAIN,
    COL_PROTON,
    columns,
    item_table,
    match,
)
from casmi.models.forward.data import ITEMS
from casmi.models.forward.likelihood import mixture_likelihood
from casmi.models.kernels.item_presence import item_presence
from casmi.models.kernels.match_lik import (
    N_ITEMS,
    TOL_ABS,
    TOL_PPM,
    _mass,
    _ranges,
    _valid,
    match_likelihood,
)
from casmi.models.kernels.match_lik import (
    _compact_op as compact_candidate,
)

pytestmark = pytest.mark.gpu


def fixture(device="cuda"):
    gen = torch.Generator().manual_seed(71)
    counts = [13, 0, 19, 8, 0, 22]
    peaks = [13, 0, 19, 8, 4, 7]
    S, R, Q = len(counts), sum(counts), sum(peaks)
    rs = torch.repeat_interleave(torch.arange(S), torch.tensor(counts)).int()
    ps = torch.repeat_interleave(torch.arange(S), torch.tensor(peaks)).int()
    masses = torch.cat(
        [torch.sort(torch.rand(n, generator=gen, dtype=torch.float64) * 300 + 60)[0] for n in counts]
    )
    masses[2:5] = masses[2]
    masses[-counts[-1] :] = 0
    h = torch.full((R,), 12, dtype=torch.int64)
    o = torch.arange(R) % 4
    charge = torch.tensor([1, -1, -1, 1, 1, 0])
    carrier = torch.tensor([22.98977, math.nan, math.nan, 22.98977, math.nan, 0.0], dtype=torch.float64)
    ch = torch.tensor([0, 0, 0, 0, 0, 0])
    pmz = torch.full((S,), 700.0, dtype=torch.float64)
    sv = torch.tensor([1, 1, 1, 1, 1, 0], dtype=torch.bool)
    m, valid = item_table(masses, h, o, charge[rs], carrier[rs], ch[rs], pmz[rs])
    mz = []
    for s, n in enumerate(peaks):
        values = m[(rs == s)[:, None].expand_as(m) & valid].flatten()
        if s == S - 1:
            mz.append(torch.zeros(n, dtype=torch.float64))
        elif len(values):
            ix = torch.randint(len(values), (n,), generator=gen)
            p = values[ix] + torch.randn(n, dtype=torch.float64, generator=gen) * 0.0003
            p[-1] = 650.0
            if s == 0:
                p[:2] = m[2, 18]
            mz.append(p.sort().values)
        else:
            mz.append(torch.linspace(70, 400, n, dtype=torch.float64))
    b = dict(
        row_mass=masses,
        row_h=h,
        row_o=o,
        spec_charge=charge,
        spec_carrier_mass=carrier,
        spec_carrier_h=ch,
        spec_pmz=pmz,
        spec_valid=sv,
        row_spec=rs,
        peak_spec=ps,
        peak_mz=torch.cat(mz),
        peak_w=torch.rand(Q, generator=gen),
        domain_id=torch.tensor([0, 1, 0, 2, 1, 0]),
        mode=(charge > 0).int(),
        log_range=(pmz + 2).log().float(),
    )
    b["peak_w"][ps == S - 1] = 0
    return {k: x.to(device).contiguous() for k, x in b.items()}


def inputs(b, per_peak):
    gen = torch.Generator(device="cuda").manual_seed(92)
    shapes = [
        (len(b["row_spec"]), ITEMS),
        (len(b["peak_spec"]) if per_peak else len(b["spec_valid"]),),
        (3, 2),
        (3,),
        (),
    ]
    values = [torch.randn(s, generator=gen, device="cuda") for s in shapes]
    values[2] *= 0.4
    values[3] = torch.full((3,), math.log(4.0), device="cuda")
    values[4] = torch.tensor(math.log(0.001), device="cuda")
    return [x.requires_grad_() for x in values]


def reference(b, x, hits=8, edges=10000, per_peak=True):
    fields, info = match(b, edges, hits)
    fields["e_dmz"] = fields["e_dmz"].float()
    fields["e_mz"] = fields["e_mz"].float()
    return mixture_likelihood(b | fields, *x, per_peak=per_peak) | info


@pytest.mark.parametrize("per_peak", [False, True])
@pytest.mark.parametrize("amp", [False, True])
def test_values_and_all_gradients(per_peak, amp):
    b = fixture()
    x = inputs(b, per_peak)
    weights = torch.linspace(-0.7, 0.9, len(b["spec_valid"]), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        ref = reference(b, x, per_peak=per_peak)
        got = match_likelihood(b, *x, per_peak=per_peak, edges=10000, hits=8)
    for k in ("spec_ll", "explained"):
        torch.testing.assert_close(got[k], ref[k], atol=2e-5, rtol=2e-5)
    for k in ("edges", "edge_overflow", "hit_overflow"):
        torch.testing.assert_close(got[k], ref[k])

    def loss(y):
        return (weights * (y["spec_ll"] + 0.37 * y["explained"])).sum()

    rg = torch.autograd.grad(loss(ref), x)
    gg = torch.autograd.grad(loss(got), x)
    for a, r in zip(gg, rg, strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, r, atol=2e-4, rtol=3e-4)
    again = match_likelihood(b, *x, per_peak=per_peak, edges=10000, hits=8)
    for a, r in zip(torch.autograd.grad(loss(again), x), gg, strict=True):
        assert torch.equal(a, r)


@pytest.mark.parametrize("per_peak", [False, True])
def test_row_shift_cap_columns_and_per_domain_absolute_accuracy(per_peak):
    b = fixture()
    b["spec_pmz"] = torch.full_like(b["spec_pmz"], 200.0)
    r = torch.arange(len(b["row_mass"]), device="cuda")
    shift = torch.where((r % 3 == 0) & (b["row_mass"] > 190.0), 180.0, 0.0).double()
    b["row_shift"] = shift.contiguous()
    every_col = torch.full_like(r, -1, dtype=torch.int8)
    some_col = (r % 4 - 2).clamp(min=-1).to(torch.int8)
    bits = lambda cols: match(b | {"row_cols": cols}, 10000, 8)[0]["item_valid"]  # noqa: E731
    every, kept = bits(every_col), bits(some_col)
    odd = sum(1 << j for j in range(1, ITEMS, 2))
    real = r < len(r) - 1
    assert torch.equal(kept[(r % 4 < 2) & real], every[(r % 4 < 2) & real])
    assert torch.equal(kept[(r % 4 == 2) & real], every[(r % 4 == 2) & real] & ~odd)
    assert torch.equal(kept[(r % 4 == 3) & real], every[(r % 4 == 3) & real] & odd)
    assert (every[(r % 4 == 3) & real] & odd).any() and (every[(r % 4 == 2) & real] & ~odd).any()
    with pytest.raises(ValueError, match="both"):
        match_likelihood(b, *inputs(b, per_peak), edges=10000, hits=8)
    plain = match(b | {"row_shift": torch.zeros_like(shift), "row_cols": every_col}, 10000, 8)[1]
    n_edges = []
    for cols in (every_col, some_col):
        bc = b | {"row_cols": cols}
        x = inputs(bc, per_peak)
        x[4] = torch.tensor([math.log(0.001), math.log(0.0004), math.log(0.002)], device="cuda").requires_grad_()
        ref = reference(bc, x, per_peak=per_peak)
        got = match_likelihood(bc, *x, per_peak=per_peak, edges=10000, hits=8)
        n_edges.append(int(ref["edges"]))
        for k in ("spec_ll", "explained"):
            torch.testing.assert_close(got[k], ref[k], atol=2e-5, rtol=2e-5)
        for k in ("edges", "edge_overflow", "hit_overflow"):
            torch.testing.assert_close(got[k], ref[k])
        weights = torch.linspace(-0.7, 0.9, len(b["spec_valid"]), device="cuda")
        rg = torch.autograd.grad((weights * ref["spec_ll"]).sum(), x)
        gg = torch.autograd.grad((weights * got["spec_ll"]).sum(), x)
        for a, g in zip(gg, rg, strict=True):
            torch.testing.assert_close(a, g, atol=2e-4, rtol=3e-4)
    assert n_edges[0] > n_edges[1] > 0 and n_edges[0] > int(plain["edges"]) > 0
    b = fixture() | {"row_shift": torch.zeros_like(shift), "row_cols": every_col}
    x = inputs(b, per_peak)
    x[4] = torch.tensor([math.log(0.001), math.log(0.0004), math.log(0.002)], device="cuda").requires_grad_()
    ref = reference(b, x, per_peak=per_peak)
    got = match_likelihood(b, *x, per_peak=per_peak, edges=10000, hits=8)
    torch.testing.assert_close(got["spec_ll"], ref["spec_ll"], atol=2e-5, rtol=2e-5)
    weights = torch.linspace(-0.7, 0.9, len(b["spec_valid"]), device="cuda")
    rg = torch.autograd.grad((weights * ref["spec_ll"]).sum(), x[4])[0]
    gg = torch.autograd.grad((weights * got["spec_ll"]).sum(), x[4])[0]
    torch.testing.assert_close(gg, rg, atol=2e-4, rtol=3e-4)
    assert (gg != 0).sum() >= 2


def test_plain_item_columns():
    b = fixture()
    r = torch.arange(len(b["row_mass"]), device="cuda")
    b["row_shift"] = torch.zeros_like(b["row_mass"])
    every_col = torch.full_like(r, COL_ALL, dtype=torch.int8)
    kinds = torch.tensor([COL_ALL, COL_EITHER | COL_PLAIN, COL_PROTON | COL_PLAIN, COL_CARRIER | COL_PLAIN,
                          COL_EITHER], device="cuda", dtype=torch.int8)
    cols = kinds[r % len(kinds)].contiguous()
    every = match(b | {"row_cols": every_col}, 10000, 8)[0]["item_valid"]
    kept = match(b | {"row_cols": cols}, 10000, 8)[0]["item_valid"]
    shift, loss, k = columns("cuda")
    plain = ((shift == 0) & (loss == 0)).long()
    mask = lambda sel: sum(1 << j for j in range(ITEMS) if sel[j])  # noqa: E731
    want = {int(COL_ALL): (1 << ITEMS) - 1, int(COL_EITHER): (1 << ITEMS) - 1,
            int(COL_EITHER | COL_PLAIN): mask(plain), int(COL_PROTON | COL_PLAIN): mask(plain * (k == 0)),
            int(COL_CARRIER | COL_PLAIN): mask(plain * (k == 1))}
    real = r < len(r) - 1
    for c, m in want.items():
        sel = (cols == c) & real
        assert torch.equal(kept[sel], every[sel] & m), c
    assert (kept[(cols == int(COL_EITHER | COL_PLAIN)) & real] != 0).any()
    bc = b | {"row_cols": cols}
    for per_peak in (False, True):
        x = inputs(bc, per_peak)
        ref = reference(bc, x, per_peak=per_peak)
        got = match_likelihood(bc, *x, per_peak=per_peak, edges=10000, hits=8)
        torch.testing.assert_close(got["spec_ll"], ref["spec_ll"], atol=2e-5, rtol=2e-5)
        assert int(got["edges"]) == int(ref["edges"]) > 0
        rg = torch.autograd.grad(ref["spec_ll"].sum(), x)
        gg = torch.autograd.grad(got["spec_ll"].sum(), x)
        for a, g in zip(gg, rg, strict=True):
            torch.testing.assert_close(a, g, atol=2e-4, rtol=3e-4)


@pytest.mark.parametrize("per_peak", [False, True])
def test_extra_normaliser_mass(per_peak):
    b = fixture()
    x = inputs(b, per_peak)
    S = len(b["spec_valid"])
    gen = torch.Generator(device="cuda").manual_seed(7)
    extra = torch.randn(S, generator=gen, device="cuda")
    extra[1] = -torch.inf
    extra.requires_grad_()
    weights = torch.linspace(-0.7, 0.9, S, device="cuda")
    fields, info = match(b, 10000, 8)
    fields |= {"e_dmz": fields["e_dmz"].float(), "e_mz": fields["e_mz"].float()}
    ref = mixture_likelihood(b | fields, *x, per_peak=per_peak, log_extra=extra)
    got = match_likelihood(b, *x, per_peak=per_peak, edges=10000, hits=8, log_extra=extra)
    torch.testing.assert_close(got["spec_ll"], ref["spec_ll"], atol=2e-5, rtol=2e-5)
    rg = torch.autograd.grad((weights * ref["spec_ll"]).sum(), [*x, extra])
    gg = torch.autograd.grad((weights * got["spec_ll"]).sum(), [*x, extra])
    for a, g in zip(gg, rg, strict=True):
        assert torch.isfinite(a).all() and torch.isfinite(g).all()
        torch.testing.assert_close(a, g, atol=2e-4, rtol=3e-4)
    assert (gg[-1][:-1] != 0).sum() >= 2 and gg[-1][1] == 0 and gg[-1][-1] == 0
    none = match_likelihood(b, *x, per_peak=per_peak, edges=10000, hits=8,
                            log_extra=torch.full((S,), -torch.inf, device="cuda"))
    assert torch.equal(none["spec_ll"], match_likelihood(b, *x, per_peak=per_peak, edges=10000, hits=8)["spec_ll"])
    base = none["spec_ll"].detach()
    matched = (fields["e_peak"] >= 0) & (torch.arange(len(fields["e_peak"]), device="cuda") < int(info["edges"]))
    hit = torch.zeros(S, dtype=torch.bool, device="cuda")
    hit[b["peak_spec"].long()[fields["e_peak"][matched]]] = True
    hit &= torch.isfinite(extra.detach())
    assert hit.any() and (got["spec_ll"].detach()[hit] < base[hit]).all()


@pytest.mark.parametrize("hits,edges", [(1, 10000), (5, 10000), (8, 2)])
def test_overflow_counts(hits, edges):
    b = fixture()
    x = inputs(b, True)
    ref = reference(b, x, hits=hits, edges=edges)
    got = match_likelihood(b, *x, edges=edges, hits=hits, per_peak=True)
    for k in ("edges", "edge_overflow", "hit_overflow"):
        torch.testing.assert_close(got[k], ref[k])


@pytest.mark.parametrize("per_peak", [False, True])
def test_compile_capture(per_peak):
    b = fixture()
    x = inputs(b, per_peak)

    def body(*x):
        y = match_likelihood(b, *x, edges=10000, hits=8, per_peak=per_peak)
        loss = y["spec_ll"].sum() + 0.37 * y["explained"].sum()
        return loss, y["edges"], y["edge_overflow"], y["hit_overflow"]

    fn = torch.compile(body, fullgraph=True, dynamic=False)
    for _ in range(2):
        for v in x:
            v.grad = None
        fn(*x)[0].backward()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    for v in x:
        v.grad = None
    with torch.cuda.graph(g):
        captured = fn(*x)
        captured[0].backward()
    g.replay()
    torch.cuda.synchronize()
    ref = reference(b, x, per_peak=per_peak)
    for k, actual in zip(("edges", "edge_overflow", "hit_overflow"), captured[1:], strict=True):
        torch.testing.assert_close(actual, ref[k])
    expected = [v.grad.clone() for v in x]
    ref_loss = ref["spec_ll"].sum() + 0.37 * ref["explained"].sum()
    torch.testing.assert_close(captured[0], ref_loss, atol=3e-5, rtol=3e-5)
    for actual, want in zip(expected, torch.autograd.grad(ref_loss, x), strict=True):
        torch.testing.assert_close(actual, want, atol=2e-4, rtol=3e-4)
    for v in x:
        v.grad.zero_()
    g.replay()
    torch.cuda.synchronize()
    for a, r in zip(x, expected, strict=True):
        assert torch.equal(a.grad, r)


def test_batch_position():
    b = fixture()
    x = inputs(b, True)
    original = match_likelihood(b, *x, edges=10000, hits=8, per_peak=True)
    shifted = dict(b)
    shifted["row_spec"], shifted["peak_spec"] = b["row_spec"] + 1, b["peak_spec"] + 1
    for k in (
        "spec_charge",
        "spec_carrier_mass",
        "spec_carrier_h",
        "spec_pmz",
        "spec_valid",
        "domain_id",
        "mode",
        "log_range",
    ):
        shifted[k] = torch.cat([b[k][:1], b[k]])
    moved = match_likelihood(shifted, *x, edges=10000, hits=8, per_peak=True)
    assert torch.equal(original["spec_ll"], moved["spec_ll"][1:])
    assert torch.equal(original["explained"], moved["explained"][1:])


@pytest.mark.parametrize("column", [0, 14, 18, 24, 40])
def test_float64_tolerance_and_precursor_boundaries(column):
    b = fixture("cpu")
    b["row_h"].fill_(40)
    b["row_o"].fill_(6)
    b["row_mass"][:13] = torch.linspace(70.0, 620.0, 13, dtype=torch.float64)
    rs = b["row_spec"]
    ion, _ = item_table(
        b["row_mass"],
        b["row_h"],
        b["row_o"],
        b["spec_charge"][rs],
        b["spec_carrier_mass"][rs],
        b["spec_carrier_h"][rs],
        b["spec_pmz"][rs],
    )
    values = []
    for m in (ion[1, column], ion[10, column]):
        low = min(m - 0.003, m / (1.0 + 30e-6))
        high = max(m + 0.003, m / (1.0 - 30e-6))
        for x in (low, high):
            values.extend(
                [torch.nextafter(x, torch.tensor(-math.inf)), x, torch.nextafter(x, torch.tensor(math.inf))]
            )
    b["peak_mz"][:13] = torch.stack(values + [torch.tensor(699.0, dtype=torch.float64)]).sort().values
    target = ion[9, 18]
    b["spec_pmz"][0] = target / (1.0 + 30e-6)
    b["log_range"] = (b["spec_pmz"] + 2).log().float()
    b = {k: v.cuda() for k, v in b.items()}
    x = inputs(b, True)
    ref, got = reference(b, x), match_likelihood(b, *x, edges=10000, hits=8, per_peak=True)
    for k in ("edges", "edge_overflow", "hit_overflow"):
        torch.testing.assert_close(got[k], ref[k])
    for k in ("spec_ll", "explained"):
        torch.testing.assert_close(got[k], ref[k], atol=3e-5, rtol=2e-5)
    with torch.no_grad():
        read = match_likelihood(b, *x, edges=10000, hits=5, per_peak=True)
        read_ref = reference(b, x, hits=5)
    for k in ("edges", "edge_overflow", "hit_overflow", "spec_ll", "explained"):
        torch.testing.assert_close(read[k], read_ref[k], atol=3e-5, rtol=3e-5)
    for a, r in zip(
        torch.autograd.grad(got["spec_ll"].sum(), x),
        torch.autograd.grad(ref["spec_ll"].sum(), x),
        strict=True,
    ):
        torch.testing.assert_close(a, r, atol=2e-4, rtol=3e-4)


def test_repacking_spectrum_blocks_is_bitwise_invariant():
    b = fixture()
    x = inputs(b, True)
    order = torch.tensor([3, 0, 2, 4, 1, 5], device="cuda")
    rows = torch.cat([torch.where(b["row_spec"] == s)[0] for s in order])
    peaks = torch.cat([torch.where(b["peak_spec"] == s)[0] for s in order])
    inverse = torch.argsort(order)
    rb = dict(b)
    for k in ("row_mass", "row_h", "row_o"):
        rb[k] = b[k][rows]
    for k in ("peak_mz", "peak_w"):
        rb[k] = b[k][peaks]
    for k in (
        "spec_charge",
        "spec_carrier_mass",
        "spec_carrier_h",
        "spec_pmz",
        "spec_valid",
        "domain_id",
        "mode",
        "log_range",
    ):
        rb[k] = b[k][order]
    rb["row_spec"] = inverse[b["row_spec"][rows]].int()
    rb["peak_spec"] = inverse[b["peak_spec"][peaks]].int()
    rx = [x[0][rows].detach().requires_grad_(), x[1][peaks].detach().requires_grad_(), *x[2:]]
    original = match_likelihood(b, *x, edges=10000, hits=8, per_peak=True)
    moved = match_likelihood(rb, *rx, edges=10000, hits=8, per_peak=True)
    for k in ("spec_ll", "explained"):
        assert torch.equal(original[k][order], moved[k])
    assert torch.equal(original["noise_gate"][peaks], moved["noise_gate"])
    og = torch.autograd.grad(original["spec_ll"].sum(), x[:2])
    mg = torch.autograd.grad(moved["spec_ll"].sum(), rx[:2])
    assert torch.equal(og[0][rows], mg[0])
    assert torch.equal(og[1][peaks], mg[1])


def test_padding_with_underflowed_absolute_variance():
    b = fixture()
    x = inputs(b, True)
    x[-1] = torch.tensor(-60.0, device="cuda", requires_grad=True)
    ref = reference(b, x)
    got = match_likelihood(b, *x, edges=10000, hits=8, per_peak=True)
    for a, r in zip(
        torch.autograd.grad(got["spec_ll"].sum(), x),
        torch.autograd.grad(ref["spec_ll"].sum(), x),
        strict=True,
    ):
        assert torch.isfinite(a).all()
        assert torch.isfinite(r).all()
        torch.testing.assert_close(a, r, atol=2e-4, rtol=3e-4)


@pytest.mark.parametrize("shift", [-25.0, 25.0])
def test_large_common_logit_shift(shift):
    b = fixture()
    x = inputs(b, True)
    x[0] = (x[0].detach() + shift).requires_grad_()
    ref = reference(b, x)
    got = match_likelihood(b, *x, edges=10000, hits=8, per_peak=True)
    for k in ("spec_ll", "explained"):
        torch.testing.assert_close(got[k], ref[k], atol=3e-5, rtol=3e-5)
    for a, r in zip(
        torch.autograd.grad(got["spec_ll"].sum(), x),
        torch.autograd.grad(ref["spec_ll"].sum(), x),
        strict=True,
    ):
        torch.testing.assert_close(a, r, atol=2e-4, rtol=3e-4)


@pytest.mark.parametrize("per_peak", [False, True])
@pytest.mark.parametrize("amp", [False, True])
def test_forward_only_read(per_peak, amp):
    b = fixture()
    x = inputs(b, per_peak)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        ref = reference(b, x, hits=5, per_peak=per_peak)
        got = match_likelihood(b, *x, edges=10000, hits=5, per_peak=per_peak)
    for k in ("spec_ll", "explained", "edges", "edge_overflow", "hit_overflow"):
        torch.testing.assert_close(got[k], ref[k], atol=3e-5, rtol=3e-5)
    assert torch.equal(got["noise_gate"], x[1])


@pytest.mark.parametrize("per_peak", [False, True])
def test_compiled_read_capture(per_peak):
    b = fixture()
    x = inputs(b, per_peak)

    def body(*x):
        return match_likelihood(b, *x, edges=10000, hits=5, per_peak=per_peak)

    fn = torch.compile(body, fullgraph=True, dynamic=False)
    with torch.no_grad():
        for _ in range(2):
            fn(*x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = fn(*x)
        graph.replay()
        ref = reference(b, x, hits=5, per_peak=per_peak)
        for k in ("spec_ll", "explained", "edges", "edge_overflow", "hit_overflow"):
            torch.testing.assert_close(got[k], ref[k], atol=3e-5, rtol=3e-5)


def compact_reference():
    return _reference_compact


def compact_args(b):
    return tuple(
        b[k]
        for k in (
            "row_mass",
            "row_h",
            "row_o",
            "row_spec",
            "spec_charge",
            "spec_carrier_mass",
            "spec_carrier_h",
            "spec_pmz",
            "spec_valid",
            "peak_spec",
            "peak_mz",
        )
    )


def assert_bits_equal(got, ref):
    for label, a, b in zip(("iv", "ep", "ei", "dm", "emz", "info"), got, ref, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape, label
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), label


@pytest.mark.parametrize("hits", [1, 2, 3, 4, 5, 7, 8, 16, 31, 32])
@pytest.mark.parametrize("edges", [0, 7, 10000])
def test_compact_bitwise(hits, edges):
    _compact_op = compact_candidate

    b = fixture()
    args = compact_args(b)
    assert_bits_equal(_compact_op(*args, edges, hits), compact_reference()(*args, edges, hits))


@pytest.mark.parametrize("hits", [1, 4, 5, 32])
def test_compact_adversarial(hits):
    from casmi.core.chem import ELECTRON
    from casmi.models.forward.data import M_H, M_H2O, MATCH_ABS, MATCH_PPM

    _compact_op = compact_candidate

    S = 4099
    rs = torch.tensor([0] * 73 + [1] * 5 + [4097] * 77 + [4098] * 9, dtype=torch.int32)
    ps = torch.tensor([0] * 73 + [1] * 5 + [4097] * 77 + [4098] * 9, dtype=torch.int32)
    gen = torch.Generator().manual_seed(170)
    mass = torch.cat(
        (
            torch.full((73,), 100.0, dtype=torch.float64),
            torch.linspace(80, 500, 5, dtype=torch.float64),
            torch.full((77,), 500.0, dtype=torch.float64),
            torch.zeros(9, dtype=torch.float64),
        )
    )
    charge = torch.ones(S, dtype=torch.int32)
    charge[4097] = -1
    carrier = torch.full((S,), math.nan, dtype=torch.float64)
    carrier[0] = 22.98977
    carrier[4097] = -1.007276
    ch = torch.zeros(S, dtype=torch.int32)
    ch[4097] = -1
    h = torch.randint(0, 3, (len(rs),), generator=gen)
    o = torch.randint(0, 3, (len(rs),), generator=gen)
    h[:hits] = 0
    o[:hits] = 0
    pmz = torch.full((S,), 700.0, dtype=torch.float64)
    valid = torch.ones(S, dtype=torch.bool)
    valid[1] = valid[-1] = False
    mz = torch.zeros(len(ps), dtype=torch.float64)
    for spectrum, start, n in ((0, 0, 73), (4097, 78, 77)):
        sign = 1 if spectrum == 0 else -1
        ions = []
        for j in range(ITEMS):
            ion = float(mass[start]) + (j // 6 - 3) * M_H - (j // 2 % 3) * M_H2O
            ion = ion + (sign * M_H if j % 2 == 0 else float(carrier[spectrum]))
            ion = ion - int(charge[spectrum]) * ELECTRON
            w = max(MATCH_ABS, MATCH_PPM * 1.0e-6 * ion)
            ions.extend([ion, ion - w, ion + w])
        v = torch.tensor(ions[:n], dtype=torch.float64)
        v[::3] = torch.nextafter(v[::3], torch.full_like(v[::3], math.inf))
        v[1::3] = torch.nextafter(v[1::3], torch.full_like(v[1::3], -math.inf))
        mz[start : start + n] = v
    mz[73:78] = 100.0
    b = dict(
        row_mass=mass,
        row_h=h,
        row_o=o,
        row_spec=rs,
        spec_charge=charge,
        spec_carrier_mass=carrier,
        spec_carrier_h=ch,
        spec_pmz=pmz,
        spec_valid=valid,
        peak_spec=ps,
        peak_mz=mz,
    )
    args = compact_args({k: v.cuda() for k, v in b.items()})
    for edges in (0, 1, 19, 10000):
        ref = compact_reference()(*args, edges, hits)
        got = _compact_op(*args, edges, hits)
        assert_bits_equal(got, ref)
        assert int(got[-1][2]) > 0


def test_compact_inverse_rounding_certificate():
    from casmi.core.chem import ELECTRON
    from casmi.models.forward.data import M_H, M_H2O, MATCH_ABS, MATCH_PPM

    spectrum, S, peak = 4097, 4099, 500.0
    stride = spectrum * 16384.0
    w = max(MATCH_PPM * 1.0e-6 * peak, MATCH_ABS)
    lower = (stride + peak) - w - 1.0e-6
    masses = []
    failed = 0
    for j in range(ITEMS):
        delta = M_H if j % 2 == 0 else 22.98977
        hint = lower - stride + ELECTRON - delta + (j // 2 % 3) * M_H2O - (j // 6 - 3) * M_H
        before = math.nextafter(hint, -math.inf)
        ion = before + (j // 6 - 3) * M_H - (j // 2 % 3) * M_H2O + delta - ELECTRON
        failed += int(not stride + ion < lower)
        masses.extend((before, hint, math.nextafter(hint, math.inf)))
    assert failed > 0
    mass = torch.tensor(sorted(masses) + [0.0, 0.0], dtype=torch.float64)
    rs = torch.tensor([spectrum] * len(masses) + [S - 1] * 2, dtype=torch.int32)
    ps = torch.tensor([spectrum] * 11 + [S - 1] * 3, dtype=torch.int32)
    b = dict(
        row_mass=mass,
        row_h=torch.full_like(rs, 20),
        row_o=torch.full_like(rs, 3),
        row_spec=rs,
        spec_charge=torch.ones(S, dtype=torch.int32),
        spec_carrier_mass=torch.full((S,), 22.98977, dtype=torch.float64),
        spec_carrier_h=torch.zeros(S, dtype=torch.int32),
        spec_pmz=torch.full((S,), 900.0, dtype=torch.float64),
        spec_valid=torch.arange(S) < S - 1,
        peak_spec=ps,
        peak_mz=torch.tensor([peak] * 11 + [0.0] * 3, dtype=torch.float64),
    )
    args = compact_args({k: v.cuda() for k, v in b.items()})
    for hits in (1, 4, 32):
        for edges in (0, 1, 3000):
            assert_bits_equal(compact_candidate(*args, edges, hits), compact_reference()(*args, edges, hits))


@pytest.mark.parametrize("shape", [(1, 1, 1), (9, 13, 4)])
def test_compact_all_padding(shape):
    R, Q, S = shape
    args = [
        torch.zeros(R, dtype=torch.float64),
        torch.zeros(R, dtype=torch.int32),
        torch.zeros(R, dtype=torch.int32),
        torch.full((R,), S - 1, dtype=torch.int32),
        torch.zeros(S, dtype=torch.int32),
        torch.zeros(S, dtype=torch.float64),
        torch.zeros(S, dtype=torch.int32),
        torch.zeros(S, dtype=torch.float64),
        torch.zeros(S, dtype=torch.bool),
        torch.full((Q,), S - 1, dtype=torch.int32),
        torch.zeros(Q, dtype=torch.float64),
    ]
    args = [v.cuda() for v in args]
    for hits in (1, 4, 32):
        for edges in (0, 7):
            assert_bits_equal(compact_candidate(*args, edges, hits), compact_reference()(*args, edges, hits))


@pytest.mark.parametrize("neutral", [2.0, 100000.0, 1.0e15, 1.0e300])
def test_compact_extreme_window_domains(neutral):
    R, S = 41, 3
    mass = torch.tensor([neutral] * 40 + [0.0], dtype=torch.float64)
    rs = torch.tensor([1] * 40 + [2], dtype=torch.int32)
    ps = torch.tensor([1] * 16 + [2], dtype=torch.int32)
    charge = torch.tensor([1, 1, 0], dtype=torch.int32)
    b = dict(
        row_mass=mass,
        row_h=torch.full((R,), 20, dtype=torch.int64),
        row_o=torch.full((R,), 3, dtype=torch.int64),
        row_spec=rs,
        spec_charge=charge,
        spec_carrier_mass=torch.full((S,), math.nan, dtype=torch.float64),
        spec_carrier_h=torch.zeros(S, dtype=torch.int64),
        spec_pmz=torch.full((S,), max(neutral * 1.1, 500.0), dtype=torch.float64),
        spec_valid=torch.tensor([1, 1, 0], dtype=torch.bool),
        peak_spec=ps,
        peak_mz=torch.tensor([neutral] * 16 + [0.0], dtype=torch.float64),
    )
    args = compact_args({k: v.cuda() for k, v in b.items()})
    for hits in (1, 4, 32):
        for edges in (0, 19, 10000):
            assert_bits_equal(compact_candidate(*args, edges, hits), compact_reference()(*args, edges, hits))


@tr.jit
def _reference_keys(
    M,
    H,
    OXYGEN,
    RS,
    CHARGE,
    CARRIER,
    CH,
    PMZ,
    SV,
    KEY,
    VALID,
    R: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
):
    r = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.program_id(1)
    s = tl.load(RS + r, r < R, other=S - 1).to(tl.int32)
    real = (r < R) & (s < S - 1) & tl.load(SV + s).to(tl.int1)
    if tl.sum(real.to(tl.int32), 0) > 0:
        mass = tl.load(M + r, real, other=0.0)
        h, o = tl.load(H + r, real, other=0), tl.load(OXYGEN + r, real, other=0)
        c, ca, ch, pmz = tl.load(CHARGE + s), tl.load(CARRIER + s), tl.load(CH + s), tl.load(PMZ + s)
        m, dh = _mass(mass, j, c, ca, ch)
        valid = _valid(m, dh, h, o, j, ca, pmz) & real
        tl.store(KEY + j * R + r, m, real)
        tl.store(VALID + j * R + r, valid, real)


@tr.jit
def _reference_bits(V, RS, SV, IV, R: tl.constexpr, S: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0) * B + tl.arange(0, B)[None, :]
    j = tl.arange(0, 64)[:, None]
    s = tl.load(RS + r, r < R, other=S - 1).to(tl.int32)
    real = (r < R) & (s < S - 1) & tl.load(SV + s).to(tl.int1)
    valid = tl.load(V + j * R + r, real & (j < N_ITEMS), other=0).to(tl.int1)
    bits = tl.sum(tl.where(valid, tl.full((), 1, tl.uint64) << j, 0), 0)
    bits = tl.where(tl.reshape(r, (B,)) == R - 1, 1, bits)
    tl.store(IV + tl.reshape(r, (B,)), bits, tl.reshape(r, (B,)) < R)


@tr.jit
def _reference_windows(KEY, IV, RP, mz, s, R: tl.constexpr, HIT: tl.constexpr, BH: tl.constexpr):
    j = tl.arange(0, 64)
    start, end = tl.load(RP + s), tl.load(RP + s + 1)
    w = tl.maximum(TOL_PPM * 1.0e-6 * mz, tl.full((), TOL_ABS, tl.float64))
    stride = s.to(tl.float64) * 16384.0
    target = stride + mz
    lower, upper = target - w - 1.0e-6, target + w + 1.0e-6
    lo, hi = start + tl.zeros((64,), tl.int32), end + tl.zeros((64,), tl.int32)
    remaining = end - start
    while remaining > 0:
        active = (lo < hi) & (j < N_ITEMS)
        mid = (lo + hi) // 2
        key = tl.load(KEY + j * R + mid, active, other=float("inf"))
        go = stride + key < lower
        lo = tl.where(active & go, mid + 1, lo)
        hi = tl.where(active & ~go, mid, hi)
        remaining //= 2
    first = tl.load(KEY + j * R + lo, (j < N_ITEMS) & (lo < end), other=float("inf"))
    nonempty = (j < N_ITEMS) & (lo < end) & (stride + first <= upper)
    h = tl.arange(0, BH)
    r = lo[:, None] + h[None, :]
    candidate = nonempty[:, None] & (r < end) & (h[None, :] < HIT)
    key = tl.load(KEY + j[:, None] * R + r, candidate, other=float("inf"))
    inside = candidate & (stride + key <= upper)
    bits = tl.load(IV + r, inside, other=0)
    ok = inside & (((bits >> j[:, None]) & 1) != 0) & (key >= mz - w) & (key <= mz + w)
    extra = tl.load(KEY + j * R + lo + HIT, nonempty & (lo + HIT < end), other=float("inf"))
    over = nonempty & (lo + HIT < end) & (stride + extra <= upper)
    return lo, ok, over


@tr.jit
def _reference_counts(
    KEY,
    IV,
    RP,
    PS,
    MZ,
    SV,
    LO,
    BITS,
    COUNT,
    R: tl.constexpr,
    S: tl.constexpr,
    HIT: tl.constexpr,
    BH: tl.constexpr,
):
    p = tl.program_id(0)
    s = tl.load(PS + p).to(tl.int32)
    real = (s < S - 1) & tl.load(SV + s).to(tl.int1)
    if real:
        mz = tl.load(MZ + p)
        lo, ok, over = _reference_windows(KEY, IV, RP, mz, s, R, HIT, BH)
        j, h = tl.arange(0, 64), tl.arange(0, BH)
        bits = tl.sum(tl.where(ok, tl.full((), 1, tl.uint32) << h[None, :], 0), 1)
        tl.store(LO + p * N_ITEMS + j, lo, j < N_ITEMS)
        tl.store(BITS + p * N_ITEMS + j, bits, j < N_ITEMS)
        tl.store(COUNT + p * 2, tl.sum(tl.sum(ok.to(tl.int32), 1), 0))
        tl.store(COUNT + p * 2 + 1, tl.sum(over.to(tl.int32), 0))
    else:
        tl.store(COUNT + p * 2, 0)
        tl.store(COUNT + p * 2 + 1, 0)


@tr.jit
def _reference_emit(
    ION,
    MZ,
    LO,
    BITS,
    COUNT,
    ENDS,
    EP,
    EI,
    DM,
    EMZ,
    R: tl.constexpr,
    E: tl.constexpr,
    HIT: tl.constexpr,
    BH: tl.constexpr,
):
    p = tl.program_id(0)
    n = tl.load(COUNT + p * 2)
    if n > 0:
        j, h = tl.arange(0, 64), tl.arange(0, BH)
        lo = tl.load(LO + p * N_ITEMS + j, j < N_ITEMS, other=0)
        bits = tl.load(BITS + p * N_ITEMS + j, j < N_ITEMS, other=0).to(tl.uint32)
        ok = (j[:, None] < N_ITEMS) & (h[None, :] < HIT) & (((bits[:, None] >> h[None, :]) & 1) != 0)
        rank = tl.reshape(tl.cumsum(tl.reshape(ok.to(tl.int32), (64 * BH,)), 0) - 1, (64, BH))
        pos = tl.load(ENDS + p) - n + rank
        keep = ok & (pos < E)
        r = lo[:, None] + h[None, :]
        ion = tl.load(ION + j[:, None] * R + r, keep, other=0.0)
        mz = tl.load(MZ + p)
        tl.store(EP + pos, p, keep)
        tl.store(EI + pos, r * N_ITEMS + j[:, None], keep)
        tl.store(DM + pos, (mz - ion).to(tl.float32), keep)
        tl.store(EMZ + pos, mz.to(tl.float32), keep)


@triton_op("casmi::compact_match_reference_match2", mutates_args={})
def _reference_compact(
    mass: torch.Tensor,
    h: torch.Tensor,
    o: torch.Tensor,
    rs: torch.Tensor,
    charge: torch.Tensor,
    carrier: torch.Tensor,
    ch: torch.Tensor,
    pmz: torch.Tensor,
    sv: torch.Tensor,
    ps: torch.Tensor,
    mz: torch.Tensor,
    edges: int,
    hits: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, Q, S = mass.numel(), mz.numel(), sv.numel()
    dev = mass.device
    key = torch.empty((ITEMS, R), device=dev, dtype=torch.float64)
    valid = torch.empty((ITEMS, R), device=dev, dtype=torch.uint8)
    iv = torch.empty(R, device=dev, dtype=torch.int64)
    rp = torch.empty(S + 1, device=dev, dtype=torch.int32)
    pp = torch.empty_like(rp)
    lo = torch.empty((Q, ITEMS), device=dev, dtype=torch.int32)
    bits = torch.empty_like(lo)
    count = torch.empty((Q, 2), device=dev, dtype=torch.int32)
    ep = torch.full((edges,), Q - 1, device=dev, dtype=torch.int32)
    ei = torch.full((edges,), (R - 1) * ITEMS, device=dev, dtype=torch.int32)
    dm = torch.zeros(edges, device=dev, dtype=torch.float32)
    emz = torch.full((edges,), 100.0, device=dev, dtype=torch.float32)
    wrap_triton(_ranges)[(tr.cdiv(S + 1, 128),)](rs, ps, rp, pp, R, Q, S, 128)
    wrap_triton(_reference_keys)[(tr.cdiv(R, 256), ITEMS)](
        mass, h, o, rs, charge, carrier, ch, pmz, sv, key, valid, R, S, 256, enable_fp_fusion=False
    )
    wrap_triton(_reference_bits)[(tr.cdiv(R, 16),)](valid, rs, sv, iv, R, S, 16)
    wrap_triton(_reference_counts)[(Q,)](
        key, iv, rp, ps, mz, sv, lo, bits, count, R, S, hits, tr.next_power_of_2(hits), enable_fp_fusion=False
    )
    ends = torch.cumsum(count[:, 0], 0, dtype=torch.int64)
    wrap_triton(_reference_emit)[(Q,)](
        key,
        mz,
        lo,
        bits,
        count,
        ends,
        ep,
        ei,
        dm,
        emz,
        R,
        edges,
        hits,
        tr.next_power_of_2(hits),
        enable_fp_fusion=False,
    )
    total = ends[-1].to(torch.int64)
    info = torch.stack((total, (total - edges).clamp(min=0), count[:, 1].sum(dtype=torch.int64)))
    return iv, ep, ei, dm, emz, info


@pytest.mark.parametrize("ll_weight", [0., .4])
def test_gate_free_peak_signal_partition_gradients(ll_weight):
    b = fixture()
    x = inputs(b, per_peak=False)
    got = match_likelihood(b, *x, per_peak=False, edges=10000, hits=8, peak_signal=True)
    fields, _ = match(b, 10000, 8)
    fields.update(e_dmz=fields["e_dmz"].float(), e_mz=fields["e_mz"].float())
    ref = mixture_likelihood(b | fields, *x, per_peak=False, peak_signal=True)
    real = b["spec_valid"][b["peak_spec"].long()]
    active = real & ref["peak_signal"].isfinite()
    assert torch.equal(got["peak_signal"].isfinite()[real], active[real])
    torch.testing.assert_close(got["peak_signal"][active], ref["peak_signal"][active], atol=3e-5, rtol=2e-5)
    w = torch.linspace(-.3, .6, len(real), device="cuda")

    def loss(y):
        peak = torch.where(active, w * y["peak_signal"], 0).sum()
        return peak if ll_weight == 0 else peak + ll_weight * y["spec_ll"].sum()

    for a, r in zip(torch.autograd.grad(loss(got), x), torch.autograd.grad(loss(ref), x), strict=True):
        assert torch.isfinite(a).all() and torch.isfinite(r).all()
        torch.testing.assert_close(a, r, atol=3e-4, rtol=4e-4)


def _dynamic_fixture(spec_count, seed, device="cuda"):
    gen = torch.Generator().manual_seed(seed)
    counts = [int(torch.randint(4, 15, (), generator=gen)) for _ in range(spec_count - 1)] + [11]
    peaks = [int(torch.randint(3, 12, (), generator=gen)) for _ in range(spec_count - 1)] + [5]
    S, R, Q = len(counts), sum(counts), sum(peaks)
    rs = torch.repeat_interleave(torch.arange(S), torch.tensor(counts)).int()
    ps = torch.repeat_interleave(torch.arange(S), torch.tensor(peaks)).int()
    masses = torch.cat(
        [torch.sort(torch.rand(n, generator=gen, dtype=torch.float64) * 300 + 60)[0] for n in counts]
    )
    masses[-counts[-1] :] = 0
    h = torch.full((R,), 12, dtype=torch.int64)
    o = torch.arange(R) % 4
    charge = torch.where(torch.arange(S) % 2 == 0, 1, -1)
    charge[-1] = 0
    carrier = torch.where(torch.arange(S) % 3 == 0, 22.98977, math.nan).to(torch.float64)
    carrier[-1] = 0.0
    ch = torch.zeros(S, dtype=torch.int64)
    pmz = torch.full((S,), 700.0, dtype=torch.float64)
    sv = torch.ones(S, dtype=torch.bool)
    sv[-1] = False
    m, valid = item_table(masses, h, o, charge[rs], carrier[rs], ch[rs], pmz[rs])
    mz = []
    for s, n in enumerate(peaks):
        values = m[(rs == s)[:, None].expand_as(m) & valid].flatten()
        if s == S - 1:
            mz.append(torch.zeros(n, dtype=torch.float64))
        elif len(values):
            ix = torch.randint(len(values), (n,), generator=gen)
            p = values[ix] + torch.randn(n, dtype=torch.float64, generator=gen) * 0.0003
            mz.append(p.sort().values)
        else:
            mz.append(torch.linspace(70, 400, n, dtype=torch.float64))
    b = dict(
        row_mass=masses,
        row_h=h,
        row_o=o,
        spec_charge=charge,
        spec_carrier_mass=carrier,
        spec_carrier_h=ch,
        spec_pmz=pmz,
        spec_valid=sv,
        row_spec=rs,
        peak_spec=ps,
        peak_mz=torch.cat(mz),
        peak_w=torch.rand(Q, generator=gen),
        domain_id=torch.arange(S) % 3,
        mode=(charge > 0).int(),
        log_range=(pmz + 2).log().float(),
    )
    b["peak_w"][ps == S - 1] = 0
    return {k: x.to(device).contiguous() for k, x in b.items()}


def test_dynamic_shapes_zero_recompilation():
    configs = [(16, 2048, 301), (19, 3075, 302), (32, 4096, 303), (71, 6151, 304), (271, 8192, 305)]
    cases = []
    for spec_count, edges, seed in configs:
        b = _dynamic_fixture(spec_count, seed)
        x = inputs(b, per_peak=True)
        w = torch.linspace(-0.7, 0.9, spec_count, device="cuda")
        cases.append((b, x, w, edges))

    def loss(y, w):
        return (w * (y["spec_ll"] + 0.37 * y["explained"])).sum()

    elapsed_ms = 0.0
    compiles = []
    prev_listener = tr.knobs.compilation.listener
    try:
        for idx, (b, x, w, edges) in enumerate(cases):
            if idx > 0:
                tr.knobs.compilation.listener = lambda **kw: compiles.append(kw["metadata"].get("name", ""))
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            got = match_likelihood(b, *x, per_peak=True, edges=edges, hits=8, edge_table=True)
            gg = torch.autograd.grad(loss(got, w), x)
            pres = item_presence(got["e_item"], got["edges"], len(b["row_mass"]), ITEMS)
            if idx > 0:
                torch.cuda.synchronize()
                elapsed_ms += (time.perf_counter() - t0) * 1000.0
                tr.knobs.compilation.listener = prev_listener
            ref = reference(b, x, hits=8, edges=edges, per_peak=True)
            rg = torch.autograd.grad(loss(ref, w), x)
            ref_pres = item_presence(got["e_item"].cpu(), got["edges"].cpu(), len(b["row_mass"]), ITEMS)
            for k in ("spec_ll", "explained"):
                torch.testing.assert_close(got[k], ref[k], atol=2e-5, rtol=2e-5)
            for k in ("edges", "edge_overflow", "hit_overflow"):
                torch.testing.assert_close(got[k], ref[k])
            for a, r in zip(gg, rg, strict=True):
                assert torch.isfinite(a).all()
                torch.testing.assert_close(a, r, atol=2e-4, rtol=3e-4)
            assert torch.equal(pres.cpu(), ref_pres)
    finally:
        tr.knobs.compilation.listener = prev_listener
    assert not compiles, f"unexpected Triton compilations on shapes 2..5: {compiles}"
    assert elapsed_ms < 50.0, f"dynamic shapes 2..5 took {elapsed_ms:.1f} ms"
