"""R, the readout: per (query, candidate) cell one logit, attention-pooled over the query's peaks from the
candidate's (row, peak) edges (`docs/history/omni-model-2026-11-15.md`, "The network"; target design, section 1).
Owner: the R builder.

Why R exists: the listwise readout beat the summed likelihood (.381 against .301), so a discriminative term over
the likelihood's own evidence is kept. Why it reads edges and nothing global (C2): scores not grounded in fragments
failed (E2S t1 .021, s0 .097, judge .174 against fwd_ll .257). Its inputs per edge: the row's state, q_p of the peak
(Q's state: R needs Q), the item's predicted log share, the calibrated mass error and the peak's gate. With
`OmniConfig.readout_grad` off (the default; E3 lost .07 on e180 with gradients on) `OmniModel` hands R the row
states and the edges' log share, dmz and ppm detached, so R's loss trains R (and Q's q_p head) alone; R itself
detaches nothing. Peaks no edge reaches enter as such (an unexplained peak is evidence). The design runs R on the top
rows of a list at inference (top 256) and on every cell in training; the per-query read layout it needs is not built
yet (`casmi.omni.train` refuses R reads). R(i, c) adds to the matching score s(i, c) and to the decision rule.

The computation, in three segment reductions (edge -> instance peak -> cell), static-shaped and atomic-free
(`casmi.kernels.gather`'s deterministic gather and segment sum):
  edge    h_e = GELU(W2 GELU(A_row[row_e] + A_q[q_p(e)] + A_s phi_e)), phi_e the edge's scalars (log share, dmz,
          dmz^2, ppm, gate, lambda_e below) and its (isotope order, column) one-hot. A_row and A_q run once per table
          row and per distinct peak, then are gathered.
  peak    the edges of an instance peak are its candidate's explanations of it. Their responsibilities are the
          emission's own posterior over its items given the peak is explained: pi_e = softmax over the peak's edges
          of lambda_e = log_share_e - dmz_e^2 / 2 (the Gaussian's sigma is the peak's, so it cancels within a peak).
          m_p = sum_e pi_e h_e. The peak's explained log mass L_p = logsumexp_e lambda_e (the emission's item term
          up to that per-peak constant), its gate, the explained flag and the edge count are the peak's scalars
          psi_p. z_p = B_q q_p + B_s psi_p + [explained] m_p, then y_p = GELU(LN(z_p)).
  cell    a softmax over all the cell's instance peaks (every spectrum of member i under candidate c) per head of
          a_p = W_a y_p + b_h log w_p (w_p the peak's weight), pooling the values W_v y_p; the logit is
          out(GELU(W_o pooled)), `out` zero-initialised. The attention logits, the pooling and the head run in fp32
          (autocast off): the logit is a score summed with log-likelihoods, and bf16's 8 bits would put errors of
          ~.1 on a logit of ~20.
An unexplained peak (no edge of the candidate reaches it) has m_p = 0 and psi_p = (0, 0, 0, its gate terms, its
weight): its representation B_q q_p + B_s psi_p is a function of the distinct peak alone, so it is
candidate-independent, and what the candidate decides is only that the peak is unexplained under it. This is exact
(every peak of every spectrum enters, explained or not) and cheap: the instance peaks (instance x its spectrum's
peaks) are the batch's own layout, which the emission already holds, so R adds per instance peak one LayerNorm and
a few small projections and materialises no (cell x peak) grid beyond it.

Padding (edges past `n`, instance peaks of the dummy instance, instances outside every cell) is masked at its inputs,
so no padding value, finite or not, reaches an output or a gradient. Edges of NLL instances are computed and dropped
(their peaks belong to no cell): static shapes cannot compact them.

Nothing about c enters except through its edges (C2): with no edges every peak of a cell is unexplained and its
logit is a function of the query alone. A component of R that depends on c alone (through the edges' row states, a
c-only direction of R's features) cancels in both matching directions, so it gets no gradient; but it is not zero
and it enters the raw score inference ranks. It starts at 0 (zero output) and moves only through parameters the
c-dependent part shares; weight decay bounds it. The check (ABLATIONS, omni R): R's variance over queries for a
fixed candidate against its variance over candidates for a fixed query, on the evaluation cells.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from casmi.forward.data import ITEMS
from casmi.forward.model import NOISE_GATE_BOUND
from casmi.kernels.gather import gather, segment_pool
from casmi.omni.contracts import EdgeTable, EmissionOut, OmniShape, QueryOut, StructureOut, Units

ISO_ORDERS = 3  # the edge table's isotope orders (0 the monoisotope, 1, 2)
EDGE_SCALARS = 6  # log share, dmz, dmz^2, ppm, gate, lambda (log share - dmz^2 / 2)
PEAK_SCALARS = 7  # explained, L_p, log1p(edges), gate, logsigmoid(+-gate), log weight
LOG_SHARE_MIN = -60.0  # log shares below (a detection floor's exp underflow, -inf) read as this
DMZ_MAX = 10.0  # |dmz| in the features (the responsibilities read it unclipped)


def _amax(x: torch.Tensor, idx: torch.Tensor, rows: int) -> torch.Tensor:
    """(rows, *x.shape[1:]) the max of x's rows by idx (dim 0), indices outside [0, rows) dropped, empty groups 0;
    detached (a softmax shift, order-free and so deterministic)."""
    x = x.detach()
    keep = (idx >= 0) & (idx < rows)
    idx = torch.where(keep, idx, rows)
    out = torch.full((rows + 1, *x.shape[1:]), -torch.inf, device=x.device, dtype=x.dtype)
    out = out.scatter_reduce(0, idx.view(-1, *([1] * (x.dim() - 1))).expand_as(x), x, "amax")[:rows]
    return torch.where(torch.isfinite(out), out, 0.0)


class Responsibilities(NamedTuple):
    """Per edge and per instance peak, what the emission's posterior says (`responsibilities`)."""

    real: torch.Tensor  # (E,) bool: a real edge
    peak: torch.Tensor  # (E,) int64 its instance peak (0 on padding)
    dead: torch.Tensor  # (E,) int64 its peak, the instance peak capacity P on padding (segment ops drop it)
    lam: torch.Tensor  # (E,) float32 log share - dmz^2 / 2 (0 on padding)
    pi: torch.Tensor  # (E,) float32 the edge's share of its peak's explanation (0 on padding)
    w: torch.Tensor  # (E,) float32 exp(lambda - the peak's max): pi before its normaliser
    den: torch.Tensor  # (P,) float32 sum of w per peak
    n_edges: torch.Tensor  # (P,) float32 edges per peak
    log_mass: torch.Tensor  # (P,) float32 L_p, 0 on peaks without edges


def responsibilities(t: EdgeTable, P: int, T: int) -> Responsibilities:
    """The within-peak posterior over the candidate's explanations (module docstring), for the table `t` over P
    instance peaks and T table rows. Padding inputs are masked before use, so they reach no gradient."""
    E = t.peak.shape[0]
    real = (torch.arange(E, device=t.peak.device) < t.n) & (t.peak < P) & (t.table_row < T)
    peak = torch.where(real, t.peak, 0)
    dead = torch.where(real, t.peak, P)
    ls = torch.where(real, t.log_share.float(), 0.0).clamp(min=LOG_SHARE_MIN)
    dmz = torch.where(real, t.dmz.float(), 0.0)
    lam = torch.where(real, ls - 0.5 * dmz**2, 0.0)
    top = _amax(torch.where(real, lam, -torch.inf), dead, P)
    w = torch.where(real, torch.exp(lam - top[peak]), 0.0)
    sums = segment_pool(torch.stack([w, real.float()], -1), dead, P)
    den, n_edges = sums[:, 0], sums[:, 1]
    has = n_edges > 0
    pi = w / gather(den.clamp(min=1e-30)[:, None], peak)[:, 0]
    log_mass = torch.where(has, torch.log(den.clamp(min=1e-30)) + top, 0.0)
    return Responsibilities(real, peak, dead, lam, pi, w, den, n_edges, log_mass)


class Readout(nn.Module):
    """R (module docstring). d_row, d_q: its inputs' widths; d: its hidden width; heads: pooling heads."""

    def __init__(self, d_row: int, d_q: int, d: int, heads: int):
        super().__init__()
        if d % heads:
            raise ValueError(f"readout width {d} must divide into {heads} heads")
        self.d_row, self.d_q, self.d, self.heads = d_row, d_q, d, heads
        self.edge_row = nn.Linear(d_row, d)
        self.edge_q = nn.Linear(d_q, d, bias=False)
        self.edge_in = nn.Linear(EDGE_SCALARS + ISO_ORDERS * ITEMS, d, bias=False)
        self.edge_mix = nn.Linear(d, d)
        self.peak_q = nn.Linear(d_q, d)
        self.peak_in = nn.Linear(PEAK_SCALARS, d, bias=False)
        self.peak_ln = nn.LayerNorm(d)
        self.attn = nn.Linear(d, heads)
        self.attn_w = nn.Parameter(torch.zeros(heads))  # per head, the attention's slope in the peak's log weight
        self.value = nn.Linear(d, d)
        self.hidden = nn.Linear(d, d)
        self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.output_layers: tuple[nn.Linear, ...] = (self.out,)  # the zero-initialised logit projection (R starts at 0)

    def forward(self, s: StructureOut, q: QueryOut | None, e: EmissionOut, batch: dict[str, torch.Tensor],
                v: dict[str, torch.Tensor], shape: OmniShape, u: Units | None) -> torch.Tensor:
        """(cells,) float32: R(i, c) of cell (u * K + i) * C + c, 0 on dead cells. `e.table` holds the edges;
        instance -> cell is v["i_cell"]; instance peak -> distinct peak (for q_p) is the batch's peak_u. `u`
        None on a batch without units (an NLL-only shape: zero cells, R has nothing to score)."""
        cells = shape.cells
        dev = batch["peak_w"].device
        if u is None or not cells:
            return torch.zeros(cells, device=dev)
        if e.table is None or s.row_state is None or q is None or q.state is None:
            raise ValueError("R reads the emission's edge table, S's row states and Q's peak states: the kinetics "
                             "emission with its table, S with row states and Q with d_q > 0")
        t = e.table
        P = batch["peak_w"].shape[0]  # instance peaks
        T = s.row_state.shape[0]  # structure table rows
        S = v["i_cell"].shape[0]
        H, d = self.heads, self.d
        pu = batch["peak_u"].long()

        # Edges: their responsibilities within their peaks and their hidden states.
        rp = responsibilities(t, P, T)
        real = rp.real
        mask = lambda x: torch.where(real, x.float(), 0.0)  # noqa: E731
        ls, dmz = mask(t.log_share).clamp(min=LOG_SHARE_MIN), mask(t.dmz).clamp(-DMZ_MAX, DMZ_MAX)
        scal = torch.stack([ls / 10, dmz / 3, dmz**2 / 9, (mask(t.ppm) / 10).clamp(-5, 5),
                            mask(t.gate) / NOISE_GATE_BOUND, (rp.lam / 10).clamp(min=-10.0)], -1)
        kind = F.one_hot(torch.where(real, t.iso.clamp(0, ISO_ORDERS - 1) * ITEMS + t.col.clamp(0, ITEMS - 1), 0),
                         ISO_ORDERS * ITEMS)
        a_row = self.edge_row(s.row_state)  # once per table row, then gathered
        a_q = self.edge_q(q.state)  # once per distinct peak
        pre = (gather(a_row, torch.where(real, t.table_row, 0)) + gather(a_q, pu[rp.peak])
               + self.edge_in(torch.cat([scal, kind.to(scal.dtype)], -1)))
        h = F.gelu(self.edge_mix(F.gelu(pre))).float()

        # Instance peaks: the responsibility-weighted message, the peak's scalars, its state.
        m = segment_pool(rp.pi[:, None] * h, rp.dead, P)
        has = rp.n_edges > 0
        gate = gather(q.gate.float()[:, None], pu)[:, 0]
        p_inst = batch["peak_spec"].long()
        p_live = p_inst < v["n"][1]  # padding instance peaks read the dummy instance S - 1
        log_w = torch.log(torch.where(p_live, batch["peak_w"].float(), 1.0).clamp(min=1e-8))
        hf = has.float()
        psi = torch.stack([hf, (rp.log_mass / 10).clamp(min=-10.0), hf * torch.log1p(rp.n_edges) / 2,
                           gate / NOISE_GATE_BOUND, F.logsigmoid(gate) / NOISE_GATE_BOUND,
                           F.logsigmoid(-gate) / NOISE_GATE_BOUND, log_w / 5], -1)
        z = gather(self.peak_q(q.state), pu) + self.peak_in(psi) + m.to(psi.dtype)
        y = F.gelu(self.peak_ln(z))
        val = self.value(y).float().view(P, H, d // H)

        # Cells: a softmax over each cell's instance peaks per head, and the logit, in fp32.
        i_cell = v["i_cell"].long()
        cell = torch.where(p_live, i_cell[p_inst.clamp(max=S - 1)], cells)  # NLL and padding: the dropped `cells`
        live = (cell < cells)[:, None]
        with torch.autocast(dev.type, enabled=False):
            a = torch.where(live, self.attn(y.float()) + self.attn_w * log_w[:, None], 0.0)
            wa = torch.where(live, torch.exp(a - _amax(a, cell, cells)[cell.clamp(max=cells - 1)]), 0.0)
            pool = segment_pool(torch.cat([(wa[..., None] * val).view(P, d), wa], -1), cell, cells)
            att = (pool[:, :d].view(cells, H, d // H) / pool[:, d:].clamp(min=1e-30)[..., None]).view(cells, d)
            r = self.out(F.gelu(self.hidden(att)))[:, 0]
        alive = u.live.reshape(cells) & (pool[:, d] > 0)
        return torch.where(alive, r, 0.0)
