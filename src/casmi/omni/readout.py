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

The list term (`OmniConfig.readout_list`; `data/tmp/omni_20261116/list_r_design.md`). R = R_cell + R_list, R_cell the
above, R_list fwd_readout's listwise form (`casmi.forward.readout`) on omni's evidence: what a peak's explanation
under c is worth depends on how the rest of the list explains that peak (a peak every row explains tells nothing).
  R_list(i, c) = sum over the cell's instance peaks of w_p h_list(explained, L_p, reach, rel, rank, the peak's own
                 terms), h_list a small MLP, its output zero-initialised
with per (list, peak) over the list's distinct cells (`list_stats`): reach the share explaining the peak, rel L_p minus
the best explained L_p there (<= 0), rank where c's L_p stands among the explained (greater + half the ties, as a
share); the peak's own terms its gate terms, its log weight and a projection of q_p (fwd_readout's descriptors'
role). The list size is no input: training lists are ~60 rows, W1's ~430, and the statistics are shares and
differences, which a list of 60 estimates as well as one of 500 (the design note's CPU check). Every input is the
cell's own edge evidence or the other rows' evidence at the same peak (C2). The evidence (explained, L_p and the
statistics) is detached in every arm; the own terms are not: the gate and q_p are Q's (`q.gate`, `q.state`), so
R_list's loss reaches Q through them as R_cell's does, and trains h_list and its q_p projection.

A list is every cell scored against one spectrum slot, so its key is the distinct peak (`peak_u`). In training a unit
is a list and is whole in its batch (each member's own slots, so a member's key segment is exactly the unit's
columns), and R_list is computed in the step. A read's list (a query's cells) need not fit one batch (W1: up to 16M
pairs a query), so `OmniRead` returns the per instance peak inputs (`ListInputs`) instead and the reader adds R_list
per query once all its cells are read (`list_post`, the same arithmetic over the query's whole list). C1: a unit's
list is shared by its members, so any part of R_list that depends on c and the list but not on the member's spectra
cancels in both matching directions as a c-only term does (`casmi.omni.objective`); the gauge pin holds its member
mean at 0, and `list_post`'s shuffled read logs how large it is on read lists.
"""

from __future__ import annotations

from itertools import pairwise
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from casmi.forward.data import ITEMS
from casmi.forward.model import NOISE_GATE_BOUND
from casmi.kernels.gather import _BLOCK as _SEGMENT_BLOCK
from casmi.kernels.gather import gather, segment_pool
from casmi.omni.contracts import EdgeTable, EmissionOut, OmniShape, QueryOut, StructureOut, Units

ISO_ORDERS = 3  # the edge table's isotope orders (0 the monoisotope, 1, 2)
EDGE_SCALARS = 6  # log share, dmz, dmz^2, ppm, gate, lambda (log share - dmz^2 / 2)
PEAK_SCALARS = 7  # explained, L_p, log1p(edges), gate, logsigmoid(+-gate), log weight
LOG_SHARE_MIN = -60.0  # log shares below (a detection floor's exp underflow, -inf) read as this
DMZ_MAX = 10.0  # |dmz| in the features (the responsibilities read it unclipped)
LIST_Q = 8  # R_list's projection of q_p
LIST_PEAK = 4 + LIST_Q  # a peak's own terms in R_list: gate, logsigmoid(+-gate), log weight; the q_p projection
LIST_IN = 5 + LIST_PEAK  # explained, L_p, reach, rel, rank; the peak's own terms
LIST_HIDDEN = 32
_READOUT_EDGE_TILE = 1 << 18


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
    dead: torch.Tensor  # (E,) int64 its peak, the instance peak capacity P on padding (segment ops drop it):
    # nondecreasing (`EdgeTable`'s real edges first, by peak)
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
    sums = segment_pool(torch.stack([w, real.float()], -1), dead, P, presorted=True)
    den, n_edges = sums[:, 0], sums[:, 1]
    has = n_edges > 0
    pi = w / gather(den.clamp(min=1e-30)[:, None], peak)[:, 0]
    log_mass = torch.where(has, torch.log(den.clamp(min=1e-30)) + top, 0.0)
    return Responsibilities(real, peak, dead, lam, pi, w, den, n_edges, log_mass)


class ListInputs(NamedTuple):
    """R_list's inputs per instance peak (P,), what `list_term` reads and a read hands its reader (module docstring,
    the list term). Dead entries (NLL and padding instance peaks) have cell = cells, key = keys and w = 0."""

    cell: torch.Tensor  # int64 the cell (`i_cell`'s grid index)
    key: torch.Tensor  # int64 the list peak: the distinct peak (`peak_u`)
    inst: torch.Tensor  # int64 the instance (a read's key: its query, its spectrum and `pos`)
    pos: torch.Tensor  # int64 the peak's position in its spectrum
    log_mass: torch.Tensor  # float32 L_p (0 where unexplained)
    explained: torch.Tensor  # bool
    own: torch.Tensor  # (P, LIST_PEAK) float32 the peak's own terms
    w: torch.Tensor  # float32 the peak's weight


@torch.no_grad()
def list_stats(key: torch.Tensor, log_mass: torch.Tensor, explained: torch.Tensor, keys: int) -> torch.Tensor:
    """(M, 3) float32 per element its list peak's (reach, rel, rank) over the elements of its key (module docstring);
    an element is one (cell, peak) of a list, distinct (a caller with repeats dedups first, `list_post`). Keys outside
    [0, keys) are dead: they count nowhere and read zeros. rel and rank are 0 on unexplained elements.

    Static shapes, no atomics: segment counts, a scatter amax (order-free), and the rank from one sort of an exact
    int64 key (`_sort_key`: the list peak in the high 32 bits, L_p's order-preserving fp32 bits in the low, an
    unexplained element at its key's floor below every explained one) and two `searchsorted`: within its key, the
    elements above c's value and those tied with it. Exact for any key and any finite L_p: ties are equal fp32
    values, whatever their magnitude."""
    live = (key >= 0) & (key < keys)
    k = torch.where(live, key, keys)
    ex = explained & live
    counts = segment_pool(torch.stack([live.float(), ex.float()], -1), k, keys)
    kc = k.clamp(max=keys - 1)
    lm = log_mass.float()
    best = _amax(torch.where(ex, lm, -torch.inf), torch.where(ex, k, keys), keys)
    n_ex = counts[kc, 1]
    reach = torch.where(live, n_ex / counts[kc, 0].clamp(min=1), 0.0)
    rel = torch.where(ex, lm - best[kc], 0.0)
    base = k << 32
    value = base | torch.where(ex, _sort_key(lm), 0)
    s = torch.sort(value).values
    above = torch.searchsorted(s, value, right=True)
    tied = above - torch.searchsorted(s, value) - 1
    greater = torch.searchsorted(s, base + (1 << 32)) - above
    rank = torch.where(ex, (greater + 0.5 * tied).float() / n_ex.clamp(min=1), 0.0)
    return torch.stack([reach, rel, rank], -1)


def _sort_key(x: torch.Tensor) -> torch.Tensor:
    """int64 in [1, 2**32): finite fp32 `x` mapped order-preservingly to its bits (negatives' bits complemented,
    positives' sign bit set; -0.0 as +0.0), so equal values tie exactly and 0 sits below every finite value."""
    b = (x.float() + 0.0).view(torch.int32).long() & 0xFFFFFFFF
    return torch.where(b >= 1 << 31, b ^ 0xFFFFFFFF, b | 1 << 31)


class ListHead(nn.Module):
    """R_list's parameters: the q_p projection and h_list (module docstring)."""

    def __init__(self, d_q: int):
        super().__init__()
        self.q = nn.Linear(d_q, LIST_Q)
        self.h = nn.Sequential(nn.Linear(LIST_IN, LIST_HIDDEN), nn.GELU(), nn.Linear(LIST_HIDDEN, LIST_HIDDEN),
                               nn.GELU(), nn.Linear(LIST_HIDDEN, 1))
        nn.init.zeros_(self.h[-1].weight)
        nn.init.zeros_(self.h[-1].bias)

    def forward(self, cell: torch.Tensor, log_mass: torch.Tensor, explained: torch.Tensor, own: torch.Tensor,
                w: torch.Tensor, stats: torch.Tensor, cells: int) -> torch.Tensor:
        """(cells,) float32: R_list per cell from per instance peak inputs (`ListInputs`' fields) and their
        `list_stats`; cells outside [0, cells) dropped. fp32 (autocast off), as R's head: a score summed with
        log-likelihoods."""
        with torch.autocast(w.device.type, enabled=False):
            ex = explained.float()
            evidence = torch.stack([ex, ex * (log_mass.float() / 10).clamp(min=-10.0), stats[:, 0],
                                    (stats[:, 1] / 10).clamp(min=-10.0), stats[:, 2]], -1)
            h = self.h(torch.cat([evidence, own.float()], -1))[:, 0]
            return segment_pool((w.float() * h)[:, None], cell, cells)[:, 0]


@torch.no_grad()
def list_post(head: ListHead, cell: torch.Tensor, key: torch.Tensor, log_mass: torch.Tensor,
              explained: torch.Tensor, own: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A read's R_list over whole lists: (ids, r), r R_list of each distinct cell id in `cell` (sorted). Per instance
    peak of the lists' cells, in any order and however batched: its cell id, its list peak `key` (any int64 naming
    the (query, spectrum, position): a peak of one query's list), L_p, explained, its own terms and weight. Repeats
    (a donor read lists a spectrum once per own spectrum it was matched to, `casmi.omni.data.QueryCells`) count once
    in the statistics, each repeat in the sum (as the likelihood counts it)."""
    ids, c = torch.unique(cell, return_inverse=True)
    peaks, k = torch.unique(key, return_inverse=True)
    pairs, inv = torch.unique(c * len(peaks) + k, return_inverse=True)
    first = torch.full((len(pairs),), len(inv), dtype=torch.int64, device=inv.device)
    first = first.scatter_reduce(0, inv, torch.arange(len(inv), device=inv.device), "amin")
    stats = list_stats(pairs % len(peaks), log_mass[first], explained[first], len(peaks))[inv]
    return ids, head(c, log_mass, explained, own, w, stats, len(ids))


def shuffled(group: torch.Tensor, pos: torch.Tensor, log_mass: torch.Tensor, explained: torch.Tensor,
             generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """(L_p, explained) with each `group`'s values (a cell's peaks of one spectrum) permuted at random over its
    positions: every candidate keeps how much it explains, but no longer which peaks, independently of the others,
    so the list statistics read evidence with no alignment between candidates. `list_post` on it is the reads'
    diagnostic of R_list's candidate-only part (`ListReads`)."""
    order_pos = torch.argsort(pos, stable=True)
    order_pos = order_pos[torch.argsort(group[order_pos], stable=True)]
    noise = torch.rand(len(group), generator=generator, device=group.device)
    order_rand = torch.argsort(noise, stable=True)
    order_rand = order_rand[torch.argsort(group[order_rand], stable=True)]
    lm, ex = torch.empty_like(log_mass), torch.empty_like(explained)
    lm[order_pos], ex[order_pos] = log_mass[order_rand], explained[order_rand]
    return lm, ex


class ListReads:
    """A read pass's R_list (module docstring, the list term): per batch the reader hands `add` its live instance
    peaks' inputs (`OmniRead`'s "list_*") with each one's cell id, query and spectrum (the caller's ids), and two
    host ints, the batch's first query and the first query not yet complete; every complete query's lists go through
    `list_post` then and leave the buffer, so memory is bounded by the largest query, however large the pass, and a
    batch's inputs are concatenated once more at most (the remainder of a query that spans batches). `result` gives
    per cell id its R_list and per query the diagnostic: the standard deviation of R_list over the query's cells, as
    read and with each cell's evidence shuffled over its spectrum's peaks (`shuffled`), the size of the part of
    R_list that tells candidates apart by how much they explain rather than by which peaks: what training's centring
    leaves least constrained. Each flush syncs the host (`torch.unique`); the reader's masking of the live inputs
    syncs once a batch too."""

    FIELDS = ("cell", "query", "spectrum", "pos", "log_mass", "explained", "own", "w")

    def __init__(self, head: ListHead, seed: int = 0):
        self.head = head
        self.buf: list[tuple[int, dict[str, torch.Tensor]]] = []  # (first query, its inputs) per part
        self.ids: list[torch.Tensor] = []
        self.r: list[torch.Tensor] = []
        self.diag: list[torch.Tensor] = []  # (query, cells, sd, sd shuffled) per query
        self.gen: torch.Generator | None = None
        self.seed = seed

    def add(self, first: int, complete_below: int, **parts: torch.Tensor) -> None:
        """One batch's live instance peaks (`FIELDS`, each (M,) but own (M, LIST_PEAK)), none of a query below
        `first`; queries below `complete_below` have every cell read (the reader's batches run in query order)."""
        self.buf.append((first, {k: parts[k] for k in self.FIELDS}))
        if self.buf[0][0] < complete_below:
            self._flush(complete_below)

    def result(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(cell ids, R_list, diagnostic (queries, 4): query, cells, sd, sd shuffled); flushes what is left."""
        if self.buf:
            self._flush(None)
        dev = self.head.h[0].weight.device
        cat = lambda xs, dt: torch.cat(xs) if xs else torch.zeros(0, dtype=dt, device=dev)  # noqa: E731
        return cat(self.ids, torch.int64), cat(self.r, torch.float32), cat(self.diag, torch.float64).view(-1, 4)

    def _flush(self, complete_below: int | None) -> None:
        """Every buffered query below `complete_below` (None: all of them)."""
        ready = [p for f, p in self.buf if complete_below is None or f < complete_below]
        later = [(f, p) for f, p in self.buf if complete_below is not None and f >= complete_below]
        x = {k: torch.cat([p[k] for p in ready]) for k in self.FIELDS}
        if complete_below is None:
            self.buf = later
        else:
            done = x["query"] < complete_below
            self.buf = [(complete_below, {k: t[~done] for k, t in x.items()})] + later
            x = {k: t[done] for k, t in x.items()}
        if not len(x["query"]):
            return
        if self.gen is None:
            self.gen = torch.Generator(device=x["query"].device).manual_seed(self.seed)
        peak, key = torch.unique(torch.stack([x["query"], x["spectrum"], x["pos"]], -1), dim=0, return_inverse=True)
        args = (x["own"], x["w"])
        ids, r = list_post(self.head, x["cell"], key, x["log_mass"], x["explained"], *args)
        # The shuffle per distinct (cell, list peak), so a repeated spectrum's copies stay one (`list_post`).
        uniq, inv = torch.unique(x["cell"] * len(peak) + key, return_inverse=True)
        one = torch.full((len(uniq),), len(inv), dtype=torch.int64, device=inv.device).scatter_reduce(
            0, inv, torch.arange(len(inv), device=inv.device), "amin")
        _, group = torch.unique(torch.stack([x["cell"][one], x["spectrum"][one]], -1), dim=0, return_inverse=True)
        lm, ex = shuffled(group, x["pos"][one], x["log_mass"][one], x["explained"][one], self.gen)
        ids_s, r_s = list_post(self.head, x["cell"], key, lm[inv], ex[inv], *args)
        assert torch.equal(ids, ids_s)
        self.ids.append(ids)
        self.r.append(r)
        # Each cell's query (a cell is one query's), then per query the spread of R_list over its cells.
        cq = torch.zeros(len(ids), dtype=torch.int64, device=ids.device)
        cq[torch.searchsorted(ids, x["cell"])] = x["query"]
        qs, qi = torch.unique(cq, return_inverse=True)
        n = torch.zeros(len(qs), dtype=torch.float64, device=ids.device).index_add_(
            0, qi, torch.ones_like(r, dtype=torch.float64))

        def sd(v: torch.Tensor) -> torch.Tensor:
            v = v.double()
            m = torch.zeros_like(n).index_add_(0, qi, v) / n
            return (torch.zeros_like(n).index_add_(0, qi, (v - m[qi]) ** 2) / n).sqrt()

        self.diag.append(torch.stack([qs.double(), n, sd(r), sd(r_s)], -1))


def _list_head(on: bool, d_q: int) -> ListHead | None:
    """R_list's parameters, drawn in a fork of the RNG (as `casmi.omni.model`'s parts): R_cell's initialisation is
    the same with or without them."""
    if not on:
        return None
    with torch.random.fork_rng(devices=[]):
        return ListHead(d_q)


class Readout(nn.Module):
    """R (module docstring). d_row, d_q: its inputs' widths; d: its hidden width; heads: pooling heads; lists: with
    the list term."""

    def __init__(self, d_row: int, d_q: int, d: int, heads: int, lists: bool = False):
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
        # No bias: a per-head constant cancels in each cell's softmax, so its gradient is 0 (omni-m1's AdamW
        # second moment for it sat at eps, ABLATIONS 2026-11-21). A checkpoint's inert bias is dropped on load.
        self.attn = nn.Linear(d, heads, bias=False)
        self._register_load_state_dict_pre_hook(self._drop_attn_bias)
        self.attn_w = nn.Parameter(torch.zeros(heads))  # per head, the attention's slope in the peak's log weight
        self.value = nn.Linear(d, d)
        self.hidden = nn.Linear(d, d)
        self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.lists = _list_head(lists, d_q)
        # The zero-initialised logit projections (R starts at 0).
        self.output_layers: tuple[nn.Linear, ...] = (self.out,) + (() if self.lists is None else (self.lists.h[-1],))

    @staticmethod
    def _drop_attn_bias(state, prefix, *_):
        state.pop(prefix + "attn.bias", None)

    def _edge_messages(self, t: EdgeTable, rp: Responsibilities, pu: torch.Tensor, a_row: torch.Tensor,
                       a_q: torch.Tensor, rows: slice) -> torch.Tensor:
        real = rp.real[rows]

        def mask(x):
            return torch.where(real, x[rows].float(), 0.0)

        ls, dmz = mask(t.log_share).clamp(min=LOG_SHARE_MIN), mask(t.dmz).clamp(-DMZ_MAX, DMZ_MAX)
        scal = torch.stack([ls / 10, dmz / 3, dmz**2 / 9, (mask(t.ppm) / 10).clamp(-5, 5),
                            mask(t.gate) / NOISE_GATE_BOUND, (rp.lam[rows] / 10).clamp(min=-10.0)], -1)
        kind = F.one_hot(torch.where(real, t.iso[rows].clamp(0, ISO_ORDERS - 1) * ITEMS
                                     + t.col[rows].clamp(0, ITEMS - 1), 0), ISO_ORDERS * ITEMS)
        pre = (gather(a_row, torch.where(real, t.table_row[rows], 0)) + gather(a_q, pu[rp.peak[rows]])
               + self.edge_in(torch.cat([scal, kind.to(scal.dtype)], -1)))
        return F.gelu(self.edge_mix(F.gelu(pre))).float()

    def _tiled_edge_pool(self, t: EdgeTable, rp: Responsibilities, pu: torch.Tensor, a_row: torch.Tensor,
                         a_q: torch.Tensor, peaks: int) -> torch.Tensor:
        """Pool complete peak segments while keeping only one tile of hidden edge states."""
        candidate_cuts = torch.arange(_READOUT_EDGE_TILE, len(rp.dead), _READOUT_EDGE_TILE, device=rp.dead.device)
        peak_cuts = torch.cat((rp.dead.new_zeros(1), rp.dead[candidate_cuts], rp.dead.new_full((1,), peaks)))
        edge_cuts = torch.searchsorted(rp.dead, peak_cuts)
        cuts = torch.stack((edge_cuts, peak_cuts), -1).cpu().tolist()
        pooled = torch.zeros((peaks, self.d), dtype=torch.float32, device=rp.dead.device)
        for (start, peak_start), (stop, peak_stop) in pairwise(cuts):
            if start == stop:
                continue
            rows = slice(start, stop)
            x = rp.pi[rows, None] * self._edge_messages(t, rp, pu, a_row, a_q, rows)
            idx = rp.dead[rows] - peak_start
            # Align to the original reduction blocks so a tile keeps the same accumulation order.
            prefix = start % _SEGMENT_BLOCK
            if prefix:
                x = F.pad(x, (0, 0, prefix, 0))
                idx = F.pad(idx, (prefix, 0), value=-1)
            pooled[peak_start:peak_stop] = segment_pool(x, idx, peak_stop - peak_start, presorted=True)
        return pooled

    def forward(self, s: StructureOut, q: QueryOut | None, e: EmissionOut, batch: dict[str, torch.Tensor],
                v: dict[str, torch.Tensor], shape: OmniShape, u: Units | None,
                read: bool = False, *, cell_limits: tuple[int, int] | None = None,
                ) -> tuple[torch.Tensor, ListInputs | None]:
        """(cells,) float32 R(i, c) of cell (u * K + i) * C + c, 0 on dead cells, and R_list's inputs or None.
        `e.table` holds the edges; instance -> cell is v["i_cell"]; instance peak -> distinct peak (for q_p) is the
        batch's peak_u. `u` None on a batch without units (an NLL-only shape: zero cells, R has nothing to score).
        With the list term: in a step (a unit is a whole list) R is R_cell + R_list and no inputs are returned; in a
        read (`read`: a list may span batches) R is R_cell and the inputs are returned for the reader's `list_post`.
        `cell_limits` takes exact host counts of instance peaks and edges for an inference-only R_cell consumer.
        The native layout puts both live prefixes first. This mode returns no list inputs."""
        cells = shape.cells
        dev = batch["peak_w"].device
        if u is None or not cells:
            return torch.zeros(cells, device=dev), None
        if e.table is None or s.row_state is None or q is None or q.state is None:
            raise ValueError("R reads the emission's edge table, S's row states and Q's peak states: the kinetics "
                             "emission with its table, S with row states and Q with d_q > 0")
        t = e.table
        peak_w = batch["peak_w"]
        P = peak_w.shape[0]  # instance peaks
        T = s.row_state.shape[0]  # structure table rows
        S = v["i_cell"].shape[0]
        H, d = self.heads, self.d
        pu, p_inst = batch["peak_u"], batch["peak_spec"]
        if cell_limits is not None:
            if not read or torch.is_grad_enabled():
                raise ValueError("compact cell read requires read=True and gradients disabled")
            peak_limit, edge_limit = cell_limits
            if not (0 <= peak_limit <= P and 0 <= edge_limit <= t.peak.shape[0]):
                raise ValueError("cell read limits exceed native peak or edge capacities")
            n_inst = v["n"][1]
            counted = (t.n == edge_limit) & (e.edge_overflow == 0) & (e.hit_overflow == 0)
            if peak_limit:
                counted = counted & (p_inst[peak_limit - 1] < n_inst)
            if peak_limit < P:
                counted = counted & (p_inst[peak_limit] >= n_inst)
            torch._assert_async(counted, "compact cell read limits differ from native live counts")
            P = peak_limit
            pu, p_inst, peak_w = pu[:P], p_inst[:P], peak_w[:P]
            t = EdgeTable(*(field[:edge_limit] for field in t[:-1]), t.n)
        pu, p_inst = pu.long(), p_inst.long()

        # Edges: their responsibilities within their peaks and their hidden states.
        rp = responsibilities(t, P, T)
        a_row = self.edge_row(s.row_state)  # once per table row, then gathered
        a_q = self.edge_q(q.state)  # once per distinct peak
        if read and len(rp.dead) > 4 * _READOUT_EDGE_TILE and not (
            torch.is_grad_enabled() or torch.compiler.is_compiling()
        ):
            m = self._tiled_edge_pool(t, rp, pu, a_row, a_q, P)
        else:
            h = self._edge_messages(t, rp, pu, a_row, a_q, slice(None))
            m = segment_pool(rp.pi[:, None] * h, rp.dead, P, presorted=True)

        # Instance peaks: the responsibility-weighted message, the peak's scalars, its state.
        has = rp.n_edges > 0
        gate = gather(q.gate.float()[:, None], pu)[:, 0]
        # Padding instance peaks read the dummy instance S - 1.
        p_live = p_inst < v["n"][1] if cell_limits is None else None
        live_w = torch.where(p_live, peak_w.float(), 1.0) if p_live is not None else peak_w.float()
        log_w = torch.log(live_w.clamp(min=1e-8))
        hf = has.float()
        psi = torch.stack([hf, (rp.log_mass / 10).clamp(min=-10.0), hf * torch.log1p(rp.n_edges) / 2,
                           gate / NOISE_GATE_BOUND, F.logsigmoid(gate) / NOISE_GATE_BOUND,
                           F.logsigmoid(-gate) / NOISE_GATE_BOUND, log_w / 5], -1)
        z = gather(self.peak_q(q.state), pu) + self.peak_in(psi) + m.to(psi.dtype)
        y = F.gelu(self.peak_ln(z))
        val = self.value(y).float().view(P, H, d // H)

        # Cells: a softmax over each cell's instance peaks per head, and the logit, in fp32.
        i_cell = v["i_cell"].long()
        cell = i_cell[p_inst.clamp(max=S - 1)]
        if p_live is not None:
            cell = torch.where(p_live, cell, cells)  # NLL and padding: the dropped `cells`
        live = (cell < cells)[:, None]
        with torch.autocast(dev.type, enabled=False):
            a = torch.where(live, self.attn(y.float()) + self.attn_w * log_w[:, None], 0.0)
            wa = torch.where(live, torch.exp(a - _amax(a, cell, cells)[cell.clamp(max=cells - 1)]), 0.0)
            pool = segment_pool(torch.cat([(wa[..., None] * val).view(P, d), wa], -1), cell, cells)
            att = (pool[:, :d].view(cells, H, d // H) / pool[:, d:].clamp(min=1e-30)[..., None]).view(cells, d)
            r = self.out(F.gelu(self.hidden(att)))[:, 0]
        alive = u.live.reshape(cells) & (pool[:, d] > 0)
        if self.lists is None or cell_limits is not None:
            return torch.where(alive, r, 0.0), None

        # The list term: the inputs per instance peak, then (a step) R_list in place, or (a read) the inputs out.
        dead = ~live[:, 0]
        keys = q.state.shape[0]  # distinct peaks: a list peak's key
        slot = batch["inst_spec"][p_inst.clamp(max=S - 1)]
        npk = v["s_peaks"].long()
        own = torch.cat([torch.stack([gate / NOISE_GATE_BOUND, F.logsigmoid(gate) / NOISE_GATE_BOUND,
                                      F.logsigmoid(-gate) / NOISE_GATE_BOUND, log_w / 5], -1),
                         gather(self.lists.q(q.state), pu)], -1).float()
        li = ListInputs(cell, torch.where(dead, keys, pu), p_inst, pu - (torch.cumsum(npk, 0) - npk)[slot],
                        torch.where(has & ~dead, rp.log_mass.detach(), 0.0), has & ~dead, own,
                        torch.where(dead, 0.0, peak_w.float()))
        if read:
            return torch.where(alive, r, 0.0), li
        stats = list_stats(li.key, li.log_mass, li.explained, keys)
        r = r + self.lists(li.cell, li.log_mass, li.explained, li.own, li.w, stats, cells)
        return torch.where(alive, r, 0.0), None
