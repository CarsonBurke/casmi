"""`casmi.omni.readout`: R on synthetic edge tables (`case`) and inside `OmniModel` on the toy kgroups units.
- A fresh R is exactly 0, and its zero output projection is what the first step trains.
- It equals a per-cell loop reference (`reference`), the module's own layers applied peak by peak: the segment
  machinery (edge -> instance peak -> cell) computes exactly the pooling the docstring states.
- It is invariant to the order of the edges within a peak (and across peaks); padding edges, whatever their values
  besides the sentinels, change nothing.
- A cell's logit reads only its own instances' edges, rows and peaks (gradients are exactly zero elsewhere).
- Unexplained peaks are evidence: a cell with no edges is a function of its query alone, and an unexplained peak's
  state and gate move its cell's logit.
- In `OmniModel` (kinetics emission, Q, R, donor matching): a finite loss whose gradient reaches R's projection;
  no gradient into S's row states unless `readout_grad`; dead cells exactly 0."""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from test_e2s_kpack import packed, setup  # noqa: F401  (module fixtures)
from test_e2s_ktrain import holding_shape
from test_omni_data import kg  # noqa: F401  (module fixture)

from casmi.e2s.gpumatch import count_edges
from casmi.e2s.ktrain import CostTables
from casmi.forward.data import ITEMS
from casmi.forward.model import NOISE_GATE_BOUND, ForwardConfig
from casmi.omni.contracts import EdgeTable, EmissionOut, OmniShape, QueryOut, StructureOut, Units
from casmi.omni.data import OmniCollator, UnitConfig, unit_epoch, unit_instances
from casmi.omni.readout import ISO_ORDERS, Readout, responsibilities

D_ROW, D_Q, D, HEADS = 12, 10, 16, 4


@dataclasses.dataclass
class Case:
    """R's inputs on a synthetic batch, and the ground truth a reference reads: per instance its cell and slot, per
    instance peak its instance, per slot its distinct peaks."""

    s: StructureOut
    q: QueryOut
    e: EmissionOut
    batch: dict
    v: dict
    shape: SimpleNamespace
    u: Units
    inst_cell: list
    inst_slot: list
    slot_peaks: list

    def run(self, r: Readout, **kw) -> torch.Tensor:
        c = dataclasses.replace(self, **kw)
        out, lists = r(c.s, c.q, c.e, c.batch, c.v, c.shape, c.u)
        assert lists is None
        return out

    def table(self, **fields) -> EmissionOut:
        return self.e._replace(table=self.e.table._replace(**fields))


def case(seed: int = 0, explain: float = 0.6, pad_edges: int = 7, drop_cells=()) -> Case:
    """U = 2 units of K = 2 members against C = 3 columns (unit 1 has 2 list rows: its column 2 is dead), each member
    1-2 spectrum slots of 3-6 peaks; an NLL instance (outside every cell) and the dummy instance last; per instance
    peak with probability `explain` 1-3 edges to random table rows (ordered by peak, column, row), then `pad_edges`
    padding edges. Cells in `drop_cells` get no edges at all."""
    rng = np.random.default_rng(seed)
    U, K, C = 2, 2, 3
    cells = U * K * C
    n_list = [3, 2]
    slot_peaks, member_slots = [], {}
    pu = 0
    for u in range(U):
        for i in range(K):
            member_slots[u, i] = []
            for _ in range(int(rng.integers(1, 3))):
                k = int(rng.integers(3, 7))
                slot_peaks.append(list(range(pu, pu + k)))
                member_slots[u, i].append(len(slot_peaks) - 1)
                pu += k
    Pu = pu + 3  # padding distinct peaks
    inst_cell, inst_slot = [], []
    for u in range(U):
        for i in range(K):
            for c in range(n_list[u]):
                for sl in member_slots[u, i]:
                    inst_cell.append((u * K + i) * C + c)
                    inst_slot.append(sl)
    inst_cell.append(cells)  # an NLL instance
    inst_slot.append(0)
    n_inst = len(inst_cell)
    S = n_inst + 1  # the dummy instance last
    peak_spec, peak_u = [], []
    for x in range(n_inst):
        for p in slot_peaks[inst_slot[x]]:
            peak_spec.append(x)
            peak_u.append(p)
    P_real = len(peak_spec)
    P = P_real + 5
    peak_spec += [S - 1] * 5
    peak_u += [Pu - 1] * 5
    T = 9
    q_gate = torch.tensor(rng.uniform(-4, 4, Pu), dtype=torch.float32)
    edges = []
    for p in range(P_real):
        if inst_cell[peak_spec[p]] in drop_cells or rng.random() > explain:
            continue
        for _ in range(int(rng.integers(1, 4))):
            edges.append((p, int(rng.integers(0, ITEMS)), int(rng.integers(0, T)), int(rng.integers(0, ISO_ORDERS))))
    edges.sort()
    n = len(edges)
    E = n + pad_edges
    t = lambda x, dt=torch.int64: torch.tensor(x, dtype=dt)  # noqa: E731
    peak = t([e[0] for e in edges] + [P] * pad_edges)
    real = torch.arange(E) < n
    padded = lambda x: torch.tensor(np.r_[x, np.zeros(pad_edges)], dtype=torch.float32)  # noqa: E731
    table = EdgeTable(
        peak=peak, table_row=t([e[2] for e in edges] + [T] * pad_edges),
        iso=t([e[3] for e in edges] + [0] * pad_edges), col=t([e[1] for e in edges] + [0] * pad_edges),
        dmz=padded(rng.normal(size=n)), ppm=padded(rng.normal(0, 4, n)),
        gate=torch.where(real, q_gate[t(peak_u + [0])[peak.clamp(max=P)]], 0.0),
        log_share=padded(rng.uniform(-12, -1, n)),
        n=torch.tensor(n))
    e = EmissionOut(spec_ll=torch.zeros(S), gate=torch.zeros(S), logit_absmax=torch.zeros(()),
                    edges=torch.tensor(n), edge_overflow=torch.zeros((), dtype=torch.int64),
                    hit_overflow=torch.zeros((), dtype=torch.int64), table=table)
    s = StructureOut(frag=torch.zeros(1, 1), glob=torch.zeros(1, 1),
                     row_state=torch.tensor(rng.normal(size=(T, D_ROW)), dtype=torch.float32))
    q = QueryOut(z=torch.zeros(1, 4), du1=torch.zeros(1), du2=torch.zeros(1), dr=torch.zeros(1, 8),
                 floor_shift=torch.zeros(1), log_rho=torch.zeros(1), gate=q_gate,
                 state=torch.tensor(rng.normal(size=(Pu, D_Q)), dtype=torch.float32))
    w = np.r_[rng.uniform(0.05, 1.0, Pu)[peak_u[:P_real]], np.zeros(P - P_real)]  # a distinct peak's weight
    batch = {"peak_u": t(peak_u), "peak_spec": t(peak_spec), "peak_w": torch.tensor(w, dtype=torch.float32),
             "inst_spec": t(inst_slot + [0])}
    v = {"i_cell": t(inst_cell + [cells], torch.int32), "n": t([4, n_inst]),
         "s_peaks": t([len(sp) for sp in slot_peaks], torch.int32)}
    k = torch.tensor([2, 2])
    nl = torch.tensor(n_list)
    member = torch.ones(U, K, dtype=torch.bool)
    live = member[:, :, None] & (torch.arange(C)[None, None, :] < nl[:, None, None])
    u = Units(k=k, n=nl, truth=torch.zeros(U, K, dtype=torch.int64), mol=torch.zeros(U, C, dtype=torch.int64),
              member=member, live=live, prior_den=live, logw=torch.zeros(U, C), query=None)
    return Case(s, q, e, batch, v, SimpleNamespace(cells=cells), u, inst_cell, inst_slot, slot_peaks)


def leaves(c: Case) -> tuple[Case, list[torch.Tensor]]:
    rs, qs = c.s.row_state.clone().requires_grad_(), c.q.state.clone().requires_grad_()
    gate, ls = c.q.gate.clone().requires_grad_(), c.e.table.log_share.clone().requires_grad_()
    out = dataclasses.replace(c, s=c.s._replace(row_state=rs), q=c.q._replace(state=qs, gate=gate),
                              e=c.table(log_share=ls))
    return out, [rs, qs, gate, ls]


def perturbed(seed: int = 0) -> Readout:
    torch.manual_seed(seed)
    r = Readout(D_ROW, D_Q, D, HEADS)
    with torch.no_grad():
        for p in r.parameters():
            p.add_(0.3 * torch.randn_like(p))
    return r


def reference(r: Readout, c: Case) -> torch.Tensor:
    """R by loops: per live cell, per instance peak of its instances, the peak's edges' responsibilities, message and
    scalars, then the per-head softmax over the cell's peaks (module docstring), the module's layers applied to one
    item at a time."""
    t, b = c.e.table, c.batch
    n = int(t.n)
    out = torch.zeros(c.shape.cells)
    live = c.u.live.reshape(-1)
    P = b["peak_w"].shape[0]
    H, d = r.heads, r.d
    for cell in range(c.shape.cells):
        if not live[cell]:
            continue
        logits, values = [], []
        for p in range(P):
            x = int(b["peak_spec"][p])
            if x >= int(c.v["n"][1]) or c.inst_cell[x] != cell:
                continue
            pu = int(b["peak_u"][p])
            es = [j for j in range(n) if int(t.peak[j]) == p]
            g = c.q.gate[pu]
            hs, lams = [], []
            for j in es:
                ls, dmz = t.log_share[j].clamp(min=-60.0), t.dmz[j]
                lam = ls - 0.5 * dmz**2
                dc = dmz.clamp(-10, 10)
                scal = torch.stack([ls / 10, dc / 3, dc**2 / 9, (t.ppm[j] / 10).clamp(-5, 5),
                                    t.gate[j] / NOISE_GATE_BOUND, (lam / 10).clamp(min=-10.0)])
                kind = F.one_hot(t.iso[j] * ITEMS + t.col[j], ISO_ORDERS * ITEMS).float()
                pre = (r.edge_row(c.s.row_state[t.table_row[j]]) + r.edge_q(c.q.state[pu])
                       + r.edge_in(torch.cat([scal, kind])))
                hs.append(F.gelu(r.edge_mix(F.gelu(pre))))
                lams.append(lam)
            logw = torch.log(b["peak_w"][p])
            if es:
                lam = torch.stack(lams)
                pi = torch.softmax(lam, 0)
                m = (pi[:, None] * torch.stack(hs)).sum(0)
                L = torch.logsumexp(lam, 0)
                psi = torch.stack([torch.tensor(1.0), (L / 10).clamp(min=-10.0), torch.log1p(torch.tensor(len(es))) / 2,
                                   g / NOISE_GATE_BOUND, F.logsigmoid(g) / NOISE_GATE_BOUND,
                                   F.logsigmoid(-g) / NOISE_GATE_BOUND, logw / 5])
            else:
                m = torch.zeros(d)
                psi = torch.stack([torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0), g / NOISE_GATE_BOUND,
                                   F.logsigmoid(g) / NOISE_GATE_BOUND, F.logsigmoid(-g) / NOISE_GATE_BOUND, logw / 5])
            y = F.gelu(r.peak_ln(r.peak_q(c.q.state[pu]) + r.peak_in(psi) + m))
            logits.append(r.attn(y) + r.attn_w * logw)
            values.append(r.value(y).view(H, d // H))
        if not logits:
            continue
        a = torch.softmax(torch.stack(logits), 0)  # (peaks, H)
        pooled = (a[..., None] * torch.stack(values)).sum(0).reshape(d)
        out[cell] = r.out(F.gelu(r.hidden(pooled)))[0]
    return out


def test_zero_init_is_exactly_zero_and_trains_its_projection():
    c = case(0)
    torch.manual_seed(0)
    r = Readout(D_ROW, D_Q, D, HEADS)
    out = c.run(r)
    assert out.dtype == torch.float32 and out.shape == (c.shape.cells,)
    assert torch.equal(out, torch.zeros_like(out))
    out.sum().backward()
    assert r.out.weight.grad.abs().sum() > 0 and r.out.bias.grad.abs().sum() > 0
    assert r.output_layers == (r.out,)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_equals_the_per_cell_reference(seed):
    c = case(seed, drop_cells=(1,))
    r = perturbed(seed)
    got = c.run(r)
    want = reference(r, c)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    live = c.u.live.reshape(-1)
    assert (got[live] != 0).all() and (got[~live] == 0).all()


def permuted_edges(c: Case, perm: torch.Tensor) -> EmissionOut:
    t = c.e.table
    return c.table(**{f: getattr(t, f)[perm] for f in EdgeTable._fields if f != "n"})


def test_edge_order_within_a_peak_does_not_matter_and_across_peaks_is_required():
    c = case(3)
    r = perturbed(3)
    base = c.run(r)
    t = c.e.table
    n, E = int(t.n), t.peak.shape[0]
    g = torch.Generator().manual_seed(0)
    # Within each peak: sort by (peak, random key), so the grouping the contract states is kept.
    key = t.peak[:n].double() + torch.rand(n, generator=g, dtype=torch.float64) * 0.5
    within = torch.cat([torch.argsort(key), torch.arange(n, E)])
    torch.testing.assert_close(c.run(r, e=permuted_edges(c, within)), base, rtol=1e-6, atol=1e-6)
    # Real edges out of peak order break the contract R's presorted segment sums rely on: refused, not misread.
    anyorder = torch.cat([torch.randperm(n, generator=g), torch.arange(n, E)])
    with pytest.raises(ValueError, match="presorted"):
        c.run(r, e=permuted_edges(c, anyorder))


def test_padding_edges_have_no_effect():
    tight, padded = case(4, pad_edges=0), case(4, pad_edges=40)
    r = perturbed(4)
    base = tight.run(r)
    assert torch.equal(padded.run(r), base)
    # Padding entries carrying arbitrary finite values besides their sentinels are still dropped.
    t = padded.e.table
    pad = torch.arange(t.peak.shape[0]) >= t.n
    noisy = {f: torch.where(pad, torch.randn(pad.shape) * 50, getattr(t, f)) for f in ("dmz", "ppm", "gate", "log_share")}
    noisy |= {"iso": torch.where(pad, 2, t.iso), "col": torch.where(pad, ITEMS - 1, t.col)}
    assert torch.equal(padded.run(r, e=padded.table(**noisy)), base)


@pytest.mark.parametrize("explain", [0.0, 0.3, 1.0])
def test_compact_cell_read_matches_full_native_prefix(explain):
    c = case(explain=explain, pad_edges=512)
    r = perturbed()
    inputs = c.s, c.q, c.e, c.batch, c.v, c.shape, c.u
    peaks = int((c.batch["peak_spec"] < c.v["n"][1]).sum())
    edges = int(c.e.table.n)
    limits = (peaks, edges)
    with torch.no_grad():
        full, _ = r(*inputs, read=True)
        compact, lists = r(*inputs, read=True, cell_limits=limits)
        torch.testing.assert_close(full, compact, atol=0, rtol=0)
        assert lists is None
        with pytest.raises(RuntimeError, match="native live counts"):
            r(*inputs, read=True, cell_limits=(peaks - 1, edges))
    with pytest.raises(ValueError, match="gradients disabled"):
        r(*inputs, read=True, cell_limits=limits)


@pytest.mark.parametrize("explain", [0.0, 0.4, 1.0])
def test_tiled_edge_read_keeps_peak_and_padding_semantics(monkeypatch, explain):
    import casmi.omni.readout as readout

    c = case(explain=explain, pad_edges=512)
    r = perturbed().eval()
    inputs = c.s, c.q, c.e, c.batch, c.v, c.shape, c.u
    with torch.inference_mode():
        expected, _ = r(*inputs, read=True)
        monkeypatch.setattr(readout, "_READOUT_EDGE_TILE", 11)
        actual, _ = r(*inputs, read=True)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.slow(reason="cold CUDA edge reduction compilation")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FP16 edge readout")
def test_tiled_edge_read_matches_fp16_cuda(monkeypatch):
    from torch.utils._pytree import tree_map

    import casmi.omni.readout as readout

    c = case(explain=0.8, pad_edges=512)
    inputs = tree_map(lambda value: value.cuda() if isinstance(value, torch.Tensor) else value,
                      (c.s, c.q, c.e, c.batch, c.v, c.shape, c.u))
    r = perturbed().cuda().eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        expected, _ = r(*inputs, read=True)
        monkeypatch.setattr(readout, "_READOUT_EDGE_TILE", 11)
        actual, _ = r(*inputs, read=True)
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.0005)


def test_a_cells_logit_reads_only_its_own_edges_rows_and_peaks():
    c = case(5)
    r = perturbed(5)
    t = c.e.table
    n = int(t.n)
    edge_cell = torch.tensor([c.inst_cell[int(c.batch["peak_spec"][int(p)])] for p in t.peak[:n]])
    row_state = c.s.row_state.clone().requires_grad_()
    q_state = c.q.state.clone().requires_grad_()
    log_share, dmz, e_gate = (getattr(t, f).clone().requires_grad_() for f in ("log_share", "dmz", "gate"))
    q_gate = c.q.gate.clone().requires_grad_()
    out = c.run(r, s=c.s._replace(row_state=row_state), q=c.q._replace(state=q_state, gate=q_gate),
                e=c.table(log_share=log_share, dmz=dmz, gate=e_gate))
    live = c.u.live.reshape(-1)
    for cell in range(c.shape.cells):
        g_row, g_q, g_qg, *g_edge = torch.autograd.grad(out[cell], (row_state, q_state, q_gate, log_share, dmz, e_gate),
                                                        retain_graph=True, allow_unused=True)
        if not live[cell]:
            assert g_row is None or not g_row.any()
            continue
        mine = edge_cell == cell
        for g in g_edge:
            assert (g[:n][~mine] == 0).all() and (g[n:] == 0).all() and g[:n][mine].abs().sum() > 0
        rows = set(t.table_row[:n][mine].tolist())
        assert all((g_row[k] != 0).any() == (k in rows) for k in range(row_state.shape[0]))
        peaks = {p for x, cl in enumerate(c.inst_cell) if cl == cell for p in c.slot_peaks[c.inst_slot[x]]}
        assert all((g_q[k] != 0).any() == (k in peaks) for k in range(q_state.shape[0]))
        assert all((g_qg[k] != 0) == (k in peaks) for k in range(q_gate.shape[0]))


def test_unexplained_peaks_are_evidence():
    # Cells 0 and 1 (unit 0, member 0, columns 0 and 1): the same member's spectra, no edges under either.
    c = case(6, drop_cells=(0, 1))
    r = perturbed(6)
    out = c.run(r)
    assert out[0] != 0 and out[0] == out[1]  # a function of the query alone: what the candidate decides is "unexplained"
    # The unexplained peaks' states and gates move the cell's logit.
    peaks = c.slot_peaks[c.inst_slot[c.inst_cell.index(0)]]
    qs = c.q.state.clone()
    qs[peaks[0]] += 1.0
    moved = c.run(r, q=c.q._replace(state=qs))
    assert moved[0] != out[0] and moved[0] == moved[1]
    gate = c.q.gate.clone()
    gate[peaks[0]] += 1.0
    assert c.run(r, q=c.q._replace(gate=gate))[0] != out[0]
    # Explaining one of those peaks (one edge added) changes that cell alone among the two.
    t = c.e.table
    n = int(t.n)
    p = next(j for j in range(c.batch["peak_w"].shape[0]) if c.inst_cell[int(c.batch["peak_spec"][j])] == 0)
    at = int((t.peak[:n] < p).sum())
    ins = lambda x, val: torch.cat([x[:at], torch.tensor([val], dtype=x.dtype), x[at:]])  # noqa: E731
    more = EdgeTable(peak=ins(t.peak, p), table_row=ins(t.table_row, 3), iso=ins(t.iso, 0), col=ins(t.col, 0),
                     dmz=ins(t.dmz, 0.2), ppm=ins(t.ppm, 1.0), gate=ins(t.gate, float(c.q.gate[c.batch["peak_u"][p]])),
                     log_share=ins(t.log_share, -3.0), n=t.n + 1)
    got = c.run(r, e=c.e._replace(table=more))
    assert got[0] != out[0] and got[1] == out[1]
    torch.testing.assert_close(got[2:], out[2:])


def test_no_units_and_missing_inputs():
    c = case(7)
    r = perturbed(7)
    assert c.run(r, u=None).shape == (c.shape.cells,) and not c.run(r, u=None).any()
    with pytest.raises(ValueError, match="edge table"):
        c.run(r, e=c.e._replace(table=None))
    with pytest.raises(ValueError, match="heads"):
        Readout(D_ROW, D_Q, 18, 4)


def test_non_finite_padding_reaches_no_output_or_gradient():
    c = case(10, pad_edges=12)
    r = perturbed(10)
    ref = c.run(r)
    ref_g = torch.autograd.grad(ref.square().sum(), list(r.parameters()))
    t = c.e.table
    pad = torch.arange(t.peak.shape[0]) >= t.n
    bad = {f: torch.where(pad, torch.tensor([torch.nan, torch.inf, -torch.inf])[torch.arange(pad.shape[0]) % 3],
                          getattr(t, f)) for f in ("dmz", "ppm", "gate", "log_share")}
    got = c.run(r, e=c.table(**bad))
    got_g = torch.autograd.grad(got.square().sum(), list(r.parameters()))
    assert torch.equal(got, ref)
    assert all(torch.isfinite(g).all() and torch.equal(g, h) for g, h in zip(got_g, ref_g, strict=True))


def test_dummy_and_nll_instances_feed_no_cell():
    """The dummy instance's peaks are dropped by the instance count alone (whatever its i_cell holds), an NLL
    instance's by its sentinel cell."""
    c = case(11)
    r = perturbed(11)
    ref = c.run(r)
    v = dict(c.v)
    v["i_cell"] = c.v["i_cell"].clone()
    v["i_cell"][-1] = 0  # the dummy instance pointing at a live cell
    assert torch.equal(c.run(r, v=v), ref)
    nll = len(c.inst_cell) - 1  # the NLL instance: moving its edges' values moves nothing
    t = c.e.table
    on_nll = torch.tensor([c.inst_cell[int(c.batch["peak_spec"][int(p)])] == c.shape.cells if j < int(t.n) else False
                           for j, p in enumerate(t.peak)])
    assert c.inst_cell[nll] == c.shape.cells and on_nll.any()
    assert torch.equal(c.run(r, e=c.table(log_share=torch.where(on_nll, -1.0, t.log_share))), ref)


def test_cells_without_peaks_or_not_live_are_zero():
    c = case(12)
    r = perturbed(12)
    ref = c.run(r)
    live = c.u.live.clone()
    live[1, :, 2] = True  # unit 1's column 2: no list row, so no instance and no peak
    assert torch.equal(c.run(r, u=c.u._replace(live=live)), ref)
    live = c.u.live.clone()
    live[0, 0, 0] = False  # a cell with instances that is not live
    got = c.run(r, u=c.u._replace(live=live))
    assert got[0] == 0 and ref[0] != 0 and torch.equal(got[1:], ref[1:])


def test_extreme_inputs_stay_finite():
    """-inf log shares (an underflowed share), |dmz| of 1e3, zero-weight peaks: outputs and gradients finite."""
    c = case(13)
    r = perturbed(13)
    t = c.e.table
    n = int(t.n)
    k = torch.arange(t.peak.shape[0])
    ls = torch.where((k < n) & (k % 3 == 0), -torch.inf, t.log_share)
    dmz = torch.where((k < n) & (k % 4 == 1), 1e3, t.dmz)
    w = torch.where(torch.arange(c.batch["peak_w"].shape[0]) % 5 == 0, 0.0, c.batch["peak_w"])
    c2, xs = leaves(dataclasses.replace(c, batch=c.batch | {"peak_w": w}, e=c.table(log_share=ls, dmz=dmz)))
    out = c2.run(r)
    grads = torch.autograd.grad(out.square().sum(), xs[:3] + list(r.parameters()))
    assert torch.isfinite(out).all() and all(torch.isfinite(g).all() for g in grads)


def test_bf16_autocast_keeps_an_fp32_logit():
    """Under bf16 autocast the logit is computed in fp32 at trained scale (|R| ~ 20): not bf16-rounded, and within
    bf16's upstream error of the fp32 logit."""
    c = case(14)
    r = perturbed(14)
    with torch.no_grad():
        r.out.weight.mul_(40.0)
    ref = c.run(r)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        half = c.run(r)
    live = c.u.live.reshape(-1)
    assert half.dtype == torch.float32 and ref[live].abs().max() > 10
    assert (half[live] != half[live].bfloat16().float()).any()  # a bf16 head would leave every logit on bf16's grid
    torch.testing.assert_close(half, ref, rtol=2e-2, atol=5e-2)


# ------------------------------------------------------------------------------------------- in OmniModel


def model_cfg(names) -> ForwardConfig:
    return ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=len(names), noise_gate="peak",
                         noise_dim=16)


def omni(names, **kw):
    from casmi.omni.model import OmniConfig, OmniModel

    cfg = OmniConfig(model_cfg(names), **dict(
        emission="kinetics", adducts=names, query=True, readout=True, matching="donor", prior="none", d_row=24,
        query_dim=32, query_heads=2, d_q=16, readout_dim=32, readout_heads=4) | kw)
    torch.manual_seed(0)
    return OmniModel(cfg)


@pytest.fixture(scope="module")
def units_case(packed, kg):  # noqa: F811
    """The toy kgroups' units (K = 3, C = 8, two spectra a member) and an NLL item, in one kinetics + Q shape whose
    edges are counted over the isotope rows."""
    _, spectra = packed
    names = tuple(spectra.adducts.names)
    _, store, ps, g, lists, _ = kg
    ct = CostTables(store, ps, None)
    us, _ = unit_epoch(g, lists, ct, UnitConfig(members=3, cands=8, spectra_per_mol=2, delete_share=0.0), 0)
    a = lambda *x: np.array(x, np.int64)  # noqa: E731
    nll = (a(0), a(0, 2), a(0, 1))
    r_mol, r_spec, *_ = unit_instances(us, lists)
    n_mol = np.repeat(nll[0], np.diff(nll[1]))
    rs = holding_shape(store, ps, np.r_[n_mol, r_mol], np.r_[nll[2], r_spec])
    raw = np.diff(ps.off).astype(np.int32)
    base = dict(dataclasses.asdict(rs) | {"units": 2, "members": 3, "cands": 8, "queries": 16, "raw_peaks": True,
                                          "uspectra": 2 * rs.uspectra, "upeaks": 2 * rs.upeaks})
    big = OmniShape(**base | {"edges": rs.edges * 4})
    v = big.views(OmniCollator(store, ps, big, g, lists, raw_peaks=raw)(nll, us)["buf"])
    n, widest, trimmed = count_edges(v, big, rows=omni(names).emission.observe.rows)
    assert widest <= 16 and trimmed == 0
    shape = OmniShape(**base | {"edges": -(-int(n.sum()) // 64) * 64 + 64})
    v = shape.views(OmniCollator(store, ps, shape, g, lists, raw_peaks=raw)(nll, us)["buf"])
    # `write_slots` leaves the padding slots' condition ids as the buffer held them, and Q gathers them before it
    # masks (reported to the integration owner): written valid here, as the contract asks of index padding.
    pad = v["s_peaks"] == 0
    for k in ("s_adduct", "s_lib", "s_domain", "s_charge"):
        v[k][pad] = 0
    return names, shape, v


def perturb(net, scale: float = 0.05):
    torch.manual_seed(1)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(scale * torch.randn_like(p))


def test_neutral_domain_is_shared_by_omni_and_frozen_backbone(units_case, tmp_path):
    from casmi.data.domains import DOMAIN_INDEX
    from casmi.isoformer.backbone import extract_backbone, load_frozen_omni
    from casmi.omni.train import _omni_record

    names, shape, v = units_case
    net = omni(names, neutral_domain=True)
    perturb(net)
    independent = v | {"s_domain": torch.full_like(v["s_domain"], DOMAIN_INDEX["qtof"])}
    original = v | {"s_domain": torch.full_like(v["s_domain"], DOMAIN_INDEX["timstof"])}
    scores = net.forward_parts(original, shape, 16).e.spec_ll
    domain_grad, = torch.autograd.grad(scores.sum(), net.emission.acquisition.log_detect)
    assert domain_grad.nonzero().flatten().tolist() == [DOMAIN_INDEX["unknown"]]

    ckpt = tmp_path / "ema_0.pt"
    payload = {"model": net.state_dict(), "model_config": dataclasses.asdict(net.cfg.model),
               "omni": _omni_record(net.cfg), "weights": "ema", "step": 0, "config": {"ladder": ""}}
    torch.save(payload, ckpt)
    frozen = load_frozen_omni(ckpt, torch.device("cpu"))
    assert frozen.cfg.neutral_domain
    a = extract_backbone(frozen, original, shape, 16)
    b = extract_backbone(frozen, independent, shape, 16)
    for first, second in ((a.spec_ll, b.spec_ll), (a.log_rho, b.log_rho), (a.table.log_share, b.table.log_share)):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(a.spec_ll, scores)
    assert (original["s_domain"] == DOMAIN_INDEX["timstof"]).all()
    assert (independent["s_domain"] == DOMAIN_INDEX["qtof"]).all()

    # Old EMA checkpoint schema, with no explicit domain option.
    del payload["omni"]["neutral_domain"]
    torch.save(payload, ckpt)
    legacy = load_frozen_omni(ckpt, torch.device("cpu"))
    assert not legacy.cfg.neutral_domain
    old_a = extract_backbone(legacy, original, shape, 16)
    old_b = extract_backbone(legacy, independent, shape, 16)
    assert not torch.equal(old_a.spec_ll, old_b.spec_ll)


def test_omni_model_with_readout(units_case):
    from casmi.omni.contracts import units
    from casmi.omni.model import OmniLoss, OmniRead

    names, shape, v = units_case
    net = omni(names)
    loss = OmniLoss(net, shape, 16)
    out = net.forward_parts(v, shape, 16)
    assert torch.equal(out.readout, torch.zeros(shape.cells))  # zero init: the +R arm starts from the previous arm
    res = loss._forward_tensor(v)
    assert all(torch.isfinite(res[k]) for k in ("nll", "ce", "qce")) and int(res["edge_overflow"]) == 0
    (res["ce"] + res["qce"]).backward()
    assert net.readout.out.weight.grad.abs().sum() > 0
    perturb(net)
    out = net.forward_parts(v, shape, 16)
    live = units(v, shape).live.reshape(-1)
    assert torch.isfinite(out.readout).all() and (out.readout[~live] == 0).all() and (out.readout[live] != 0).all()
    with torch.no_grad():
        read = OmniRead(net, shape, 16)._forward_tensor(v)
    torch.testing.assert_close(read["readout"], out.readout.detach())


@pytest.mark.parametrize("readout_grad", [False, True])
def test_s_gets_rs_gradient_only_with_readout_grad(units_case, readout_grad):
    names, shape, v = units_case
    net = omni(names, readout_grad=readout_grad)
    perturb(net)
    out = net.forward_parts(v, shape, 16)
    # Through either path S's rows reach R: their states, and the row terms behind the edges' log shares.
    for t in (out.s.row_state, out.s.row_terms):
        g = torch.autograd.grad(out.readout.sum(), t, allow_unused=True, retain_graph=True)[0]
        assert (g is not None and g.abs().sum() > 0) == readout_grad
    # Q's peak states are R's input either way.
    q_grad = torch.autograd.grad(net.forward_parts(v, shape, 16).readout.sum(), net.query.state_out.weight)[0]
    assert q_grad.abs().sum() > 0


def test_removing_one_cells_edges_moves_that_cell_alone(units_case):
    """On the real edge table: every edge of one live cell's instances dropped (the rest kept in order, the freed
    entries padding) moves that cell's logit and no other's. R reads no other member (the read contract: no donors at
    read time)."""
    from casmi.e2s.gpumatch import expand
    from casmi.forward.model import INDEX_FIELDS
    from casmi.omni.contracts import units

    names, shape, v = units_case
    net = omni(names)
    perturb(net)
    b, x = expand(v, shape)
    batch = {k: t.long() if k in INDEX_FIELDS else t for k, t in (b | x).items()}
    with torch.no_grad():
        out = net.forward_parts(v, shape, 16)
        q = net.query(v, shape, {k: batch[k] for k in ("u_valid", "up_spec", "up_valid")})
    u = units(v, shape)
    t = out.e.table
    n, E, P, T = int(t.n), t.peak.shape[0], batch["peak_w"].shape[0], out.s.row_state.shape[0]
    edge_cell = torch.full((E,), shape.cells)
    edge_cell[:n] = v["i_cell"].long()[batch["peak_spec"][t.peak[:n]]]
    live = torch.nonzero(u.live.reshape(-1))[:, 0].tolist()
    target = next(c for c in live if (edge_cell == c).any())
    keep = (edge_cell != target) & (torch.arange(E) < n)
    order = torch.cat([torch.nonzero(keep)[:, 0], torch.nonzero(~keep)[:, 0]])
    m = int(keep.sum())
    pad = torch.arange(E) >= m
    f = {k: torch.where(pad, 0, getattr(t, k)[order]) for k in EdgeTable._fields if k != "n"}
    f["peak"], f["table_row"] = torch.where(pad, P, f["peak"]), torch.where(pad, T, f["table_row"])
    cut = EdgeTable(**f, n=torch.tensor(m))
    with torch.no_grad():
        full = net.readout(out.s, q, out.e, batch, v, shape, u)[0]
        moved = net.readout(out.s, q, out.e._replace(table=cut), batch, v, shape, u)[0]
    torch.testing.assert_close(full, out.readout)
    diff = (moved - full).abs() > 0
    others = torch.arange(shape.cells) != target
    assert diff[target] and not diff[others].any() and math.isfinite(float(moved[target]))


def test_responsibilities_are_the_emissions_posterior(units_case):
    """On the kinetics emission's own table: per explained peak the responsibilities sum to 1, and the likelihood
    rebuilt from R's L_p (plus the per-peak constant it drops) and the per-peak gate is the emission's spec_ll: L_p is
    the emission's item term, and the softmax over lambda its posterior over the peak's items."""
    from casmi.e2s.gpumatch import expand
    from casmi.forward.model import INDEX_FIELDS
    from casmi.kernels.gather import segment_pool

    names, shape, v = units_case
    net = omni(names)
    perturb(net)
    b, x = expand(v, shape)
    batch = {k: t.long() if k in INDEX_FIELDS else t for k, t in (b | x).items()}
    with torch.no_grad():
        out = net.forward_parts(v, shape, 16)
        q = net.query(v, shape, {k: batch[k] for k in ("u_valid", "up_spec", "up_valid")})
    rebuilt, real_spec = rebuild_likelihood(net, out, q, batch, v)
    torch.testing.assert_close(rebuilt[real_spec], out.e.spec_ll.float()[real_spec], rtol=1e-5, atol=1e-4)
    rp = responsibilities(out.e.table, batch["peak_w"].shape[0], out.s.row_state.shape[0])
    tot = segment_pool(rp.pi[:, None], rp.dead, batch["peak_w"].shape[0])[:, 0]
    has = rp.n_edges > 0
    assert has.any()
    torch.testing.assert_close(tot[has], torch.ones_like(tot[has]))


def rebuild_likelihood(net, out, q, batch, v):
    em, t = net.emission, out.e.table
    P, S = batch["peak_w"].shape[0], batch["spec_valid"].shape[0]
    rp = responsibilities(t, P, out.s.row_state.shape[0])
    ps = batch["peak_spec"].long()
    mz, dom = batch["peak_mz"].float(), batch["domain_id"].long()[ps]
    sigma = torch.sqrt((torch.exp(em.log_sigma_ppm.float()[dom]) * mz * 1e-6) ** 2
                       + torch.exp(em.log_sigma_abs.float()[dom]) ** 2)
    items = torch.where(rp.n_edges > 0, rp.log_mass - torch.log(sigma) - 0.5 * math.log(2 * math.pi), -torch.inf)
    gate = q.gate.float()[batch["peak_u"].long()]
    noise = F.logsigmoid(gate) - batch["log_range"].float()[ps]
    peak_ll = torch.logaddexp(items + F.logsigmoid(-gate), noise)
    ll = torch.zeros(S, dtype=torch.float64, device=ps.device).index_add(0, ps, (batch["peak_w"].float() * peak_ll).double()).float()
    real_spec = torch.arange(S, device=ll.device) < v["n"][1]
    return ll, real_spec


# ------------------------------------------------------------------------------------------------------- GPU

needs_cuda = pytest.mark.gpu


def on(c: Case, dev) -> Case:
    mv = lambda x: x.to(dev) if isinstance(x, torch.Tensor) else x  # noqa: E731
    tup = lambda nt: type(nt)(*(mv(x) for x in nt))  # noqa: E731
    return dataclasses.replace(c, s=tup(c.s), q=tup(c.q), e=tup(c.e)._replace(table=tup(c.e.table)),
                               batch={k: mv(t) for k, t in c.batch.items()}, v={k: mv(t) for k, t in c.v.items()},
                               u=tup(c.u._replace(query=torch.zeros(0))))


@needs_cuda
def test_gpu_equals_cpu():
    c = case(8)
    r = perturbed(8)
    dev = torch.device("cuda")
    rg = perturbed(8).to(dev)
    cc, xc = leaves(c)
    cg, xg = leaves(on(c, dev))
    a, b = cc.run(r), cg.run(rg)
    torch.testing.assert_close(b.cpu(), a, rtol=1e-4, atol=1e-5)
    a.square().sum().backward()
    b.square().sum().backward()
    for x, y in zip(xc, xg, strict=True):
        torch.testing.assert_close(y.grad.cpu(), x.grad, rtol=1e-3, atol=1e-5)
    for (n, p), q in zip(r.named_parameters(), rg.parameters(), strict=True):
        torch.testing.assert_close(q.grad.cpu(), p.grad, rtol=1e-3, atol=1e-5, msg=n)


@needs_cuda
def test_compiled_captured_deterministic_and_bf16():
    """R compiled (fullgraph, static shapes) and its forward + backward replayed from one CUDA graph equal eager;
    two runs give bitwise equal outputs and gradients (atomic-free segment sums); under bf16 autocast the output is
    float32 and within bf16's error of fp32."""
    dev = torch.device("cuda")
    c, xs = leaves(on(case(9), dev))
    r = perturbed(9).to(dev)
    params = list(r.parameters())

    def step(fn):
        out = fn()
        grads = torch.autograd.grad(out.square().sum(), xs + params)
        # Detached: a kept output would hold its graph, and with it the leaves' AccumulateGrad nodes on the default
        # stream, which a later capture on another stream may not reference.
        return out.detach(), grads

    eager = lambda: c.run(r)  # noqa: E731
    comp = torch.compile(lambda: c.run(r), fullgraph=True, dynamic=False)
    ref, ref_g = step(eager)
    got, got_g = step(comp)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    for a, b in zip(got_g, ref_g, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
    again, again_g = step(comp)
    assert torch.equal(again, got) and all(torch.equal(a, b) for a, b in zip(again_g, got_g, strict=True))
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            step(comp)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        static, static_g = step(comp)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(static, got) and all(torch.equal(a, b) for a, b in zip(static_g, got_g, strict=True))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        half = comp()
    assert half.dtype == torch.float32 and torch.isfinite(half).all()
    torch.testing.assert_close(half, ref, rtol=5e-2, atol=3e-2)


@needs_cuda
def test_omni_model_with_readout_on_the_gpu(units_case):
    """The fused kinetics kernels' edge table into R, under bf16 autocast, compiled as the trainer compiles the step:
    finite matching CEs, R exactly 0 at initialisation and nonzero on live cells only once trained weights move it,
    compiled equal to eager."""
    from casmi.cuda_graph import compile_static
    from casmi.omni.model import OmniLoss

    names, shape, v = units_case
    dev = torch.device("cuda")
    v = {k: t.to(dev) for k, t in v.items()}
    net = omni(names).to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert not net.forward_parts(v, shape, 16).readout.any()
    perturb(net)
    loss = OmniLoss(net, shape, 16)
    comp = compile_static(loss, "default")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref = loss(v)
        got = comp(v)
    for k in ("nll", "ce", "qce"):
        assert torch.isfinite(got[k]), k
        torch.testing.assert_close(got[k], ref[k], rtol=1e-2, atol=1e-2, msg=k)
    assert int(got["edge_overflow"]) == 0 and int(got["hit_overflow"]) == 0
    (got["ce"] + got["qce"]).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.readout.parameters() if p.grad is not None)
    assert net.readout.out.weight.grad.abs().sum() > 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        r = net.forward_parts(v, shape, 16).readout
    from casmi.omni.contracts import units

    live = units(v, shape).live.reshape(-1)
    assert torch.isfinite(r).all() and not r[~live].any() and r[live].ne(0).all()
    # The fused kernel's table: R's responsibilities rebuild its likelihood (fp32).
    from casmi.e2s.gpumatch import expand
    from casmi.forward.model import INDEX_FIELDS

    b, x = expand(v, shape)
    batch = {k: t.long() if k in INDEX_FIELDS else t for k, t in (b | x).items()}
    with torch.no_grad():
        out = net.forward_parts(v, shape, 16)
        q = net.query(v, shape, {k: batch[k] for k in ("u_valid", "up_spec", "up_valid")})
        rebuilt, real_spec = rebuild_likelihood(net, out, q, batch, v)
    torch.testing.assert_close(rebuilt[real_spec], out.e.spec_ll.float()[real_spec], rtol=1e-5, atol=1e-3)


def test_r_attention_has_no_bias_and_loads_a_checkpoint_that_had_one():
    """R's pooling logits carry no bias (a per-head constant cancels in each cell's softmax: its gradient is 0);
    a checkpoint from before, with that inert bias, still loads strictly."""
    from casmi.omni.readout import Readout

    r = Readout(16, 16, 16, 4)
    assert r.attn.bias is None
    r.load_state_dict(r.state_dict() | {"attn.bias": torch.ones(4)})
