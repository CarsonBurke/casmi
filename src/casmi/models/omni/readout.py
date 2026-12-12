from __future__ import annotations

from itertools import pairwise
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from casmi.models.forward.data import ITEMS
from casmi.models.forward.model import NOISE_GATE_BOUND
from casmi.models.kernels.gather import _BLOCK as _SEGMENT_BLOCK
from casmi.models.kernels.gather import gather, segment_pool
from casmi.models.omni.contracts import EdgeTable, EmissionOut, OmniShape, QueryOut, StructureOut, Units

ISO_ORDERS = 3
EDGE_SCALARS = 6
PEAK_SCALARS = 7
LOG_SHARE_MIN = -60.0
DMZ_MAX = 10.0
LIST_Q = 8
LIST_PEAK = 4 + LIST_Q
LIST_IN = 5 + LIST_PEAK
LIST_HIDDEN = 32
_READOUT_EDGE_TILE = 1 << 18


def _amax(x: torch.Tensor, idx: torch.Tensor, rows: int) -> torch.Tensor:
    x = x.detach()
    keep = (idx >= 0) & (idx < rows)
    idx = torch.where(keep, idx, rows)
    out = torch.full((rows + 1, *x.shape[1:]), -torch.inf, device=x.device, dtype=x.dtype)
    out = out.scatter_reduce(0, idx.view(-1, *([1] * (x.dim() - 1))).expand_as(x), x, "amax")[:rows]
    return torch.where(torch.isfinite(out), out, 0.0)


class Responsibilities(NamedTuple):
    real: torch.Tensor
    peak: torch.Tensor
    dead: torch.Tensor
    lam: torch.Tensor
    pi: torch.Tensor
    w: torch.Tensor
    den: torch.Tensor
    n_edges: torch.Tensor
    log_mass: torch.Tensor


def responsibilities(t: EdgeTable, P: int, T: int) -> Responsibilities:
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


def pool_edge_messages(rp: Responsibilities, peaks: int, width: int, messages, *, serve: bool) -> torch.Tensor:
    if not serve or len(rp.dead) <= 4 * _READOUT_EDGE_TILE or (
        torch.is_grad_enabled() or torch.compiler.is_compiling()
    ):
        return segment_pool(rp.pi[:, None] * messages(slice(None)), rp.dead, peaks, presorted=True)
    candidate_cuts = torch.arange(_READOUT_EDGE_TILE, len(rp.dead), _READOUT_EDGE_TILE, device=rp.dead.device)
    peak_cuts = torch.cat((rp.dead.new_zeros(1), rp.dead[candidate_cuts], rp.dead.new_full((1,), peaks)))
    edge_cuts = torch.searchsorted(rp.dead, peak_cuts)
    cuts = torch.stack((edge_cuts, peak_cuts), -1).cpu().tolist()
    pooled = torch.zeros((peaks, width), dtype=torch.float32, device=rp.dead.device)
    for (start, peak_start), (stop, peak_stop) in pairwise(cuts):
        if start == stop:
            continue
        rows = slice(start, stop)
        x = rp.pi[rows, None] * messages(rows)
        idx = rp.dead[rows] - peak_start
        prefix = start % _SEGMENT_BLOCK
        if prefix:
            x = F.pad(x, (0, 0, prefix, 0))
            idx = F.pad(idx, (prefix, 0), value=-1)
        pooled[peak_start:peak_stop] = segment_pool(x, idx, peak_stop - peak_start, presorted=True)
    return pooled


class ListInputs(NamedTuple):
    cell: torch.Tensor
    key: torch.Tensor
    inst: torch.Tensor
    pos: torch.Tensor
    log_mass: torch.Tensor
    explained: torch.Tensor
    own: torch.Tensor
    w: torch.Tensor


@torch.no_grad()
def list_stats(key: torch.Tensor, log_mass: torch.Tensor, explained: torch.Tensor, keys: int) -> torch.Tensor:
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
    b = (x.float() + 0.0).view(torch.int32).long() & 0xFFFFFFFF
    return torch.where(b >= 1 << 31, b ^ 0xFFFFFFFF, b | 1 << 31)


class ListHead(nn.Module):
    def __init__(self, d_q: int):
        super().__init__()
        self.q = nn.Linear(d_q, LIST_Q)
        self.h = nn.Sequential(nn.Linear(LIST_IN, LIST_HIDDEN), nn.GELU(), nn.Linear(LIST_HIDDEN, LIST_HIDDEN),
                               nn.GELU(), nn.Linear(LIST_HIDDEN, 1))
        nn.init.zeros_(self.h[-1].weight)
        nn.init.zeros_(self.h[-1].bias)

    def forward(self, cell: torch.Tensor, log_mass: torch.Tensor, explained: torch.Tensor, own: torch.Tensor,
                w: torch.Tensor, stats: torch.Tensor, cells: int) -> torch.Tensor:
        with torch.autocast(w.device.type, enabled=False):
            ex = explained.float()
            evidence = torch.stack([ex, ex * (log_mass.float() / 10).clamp(min=-10.0), stats[:, 0],
                                    (stats[:, 1] / 10).clamp(min=-10.0), stats[:, 2]], -1)
            h = self.h(torch.cat([evidence, own.float()], -1))[:, 0]
            return segment_pool((w.float() * h)[:, None], cell, cells)[:, 0]


@torch.no_grad()
def list_post(head: ListHead, cell: torch.Tensor, key: torch.Tensor, log_mass: torch.Tensor,
              explained: torch.Tensor, own: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ids, c = torch.unique(cell, return_inverse=True)
    peaks, k = torch.unique(key, return_inverse=True)
    pairs, inv = torch.unique(c * len(peaks) + k, return_inverse=True)
    first = torch.full((len(pairs),), len(inv), dtype=torch.int64, device=inv.device)
    first = first.scatter_reduce(0, inv, torch.arange(len(inv), device=inv.device), "amin")
    stats = list_stats(pairs % len(peaks), log_mass[first], explained[first], len(peaks))[inv]
    return ids, head(c, log_mass, explained, own, w, stats, len(ids))


def shuffled(group: torch.Tensor, pos: torch.Tensor, log_mass: torch.Tensor, explained: torch.Tensor,
             generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    order_pos = torch.argsort(pos, stable=True)
    order_pos = order_pos[torch.argsort(group[order_pos], stable=True)]
    noise = torch.rand(len(group), generator=generator, device=group.device)
    order_rand = torch.argsort(noise, stable=True)
    order_rand = order_rand[torch.argsort(group[order_rand], stable=True)]
    lm, ex = torch.empty_like(log_mass), torch.empty_like(explained)
    lm[order_pos], ex[order_pos] = log_mass[order_rand], explained[order_rand]
    return lm, ex


class ListReads:
    FIELDS = ("cell", "query", "spectrum", "pos", "log_mass", "explained", "own", "w")

    def __init__(self, head: ListHead, seed: int = 0):
        self.head = head
        self.buf: list[tuple[int, dict[str, torch.Tensor]]] = []
        self.ids: list[torch.Tensor] = []
        self.r: list[torch.Tensor] = []
        self.diag: list[torch.Tensor] = []
        self.gen: torch.Generator | None = None
        self.seed = seed

    def add(self, first: int, complete_below: int, **parts: torch.Tensor) -> None:
        self.buf.append((first, {k: parts[k] for k in self.FIELDS}))
        if self.buf[0][0] < complete_below:
            self._flush(complete_below)

    def result(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.buf:
            self._flush(None)
        dev = self.head.h[0].weight.device
        cat = lambda xs, dt: torch.cat(xs) if xs else torch.zeros(0, dtype=dt, device=dev)  # noqa: E731
        return cat(self.ids, torch.int64), cat(self.r, torch.float32), cat(self.diag, torch.float64).view(-1, 4)

    def _flush(self, complete_below: int | None) -> None:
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
        uniq, inv = torch.unique(x["cell"] * len(peak) + key, return_inverse=True)
        one = torch.full((len(uniq),), len(inv), dtype=torch.int64, device=inv.device).scatter_reduce(
            0, inv, torch.arange(len(inv), device=inv.device), "amin")
        _, group = torch.unique(torch.stack([x["cell"][one], x["spectrum"][one]], -1), dim=0, return_inverse=True)
        lm, ex = shuffled(group, x["pos"][one], x["log_mass"][one], x["explained"][one], self.gen)
        ids_s, r_s = list_post(self.head, x["cell"], key, lm[inv], ex[inv], *args)
        assert torch.equal(ids, ids_s)
        self.ids.append(ids)
        self.r.append(r)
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
    if not on:
        return None
    with torch.random.fork_rng(devices=[]):
        return ListHead(d_q)


class Readout(nn.Module):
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
        self.attn = nn.Linear(d, heads, bias=False)
        self._register_load_state_dict_pre_hook(self._drop_attn_bias)
        self.attn_w = nn.Parameter(torch.zeros(heads))
        self.value = nn.Linear(d, d)
        self.hidden = nn.Linear(d, d)
        self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.lists = _list_head(lists, d_q)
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

    def forward(self, s: StructureOut, q: QueryOut | None, e: EmissionOut, batch: dict[str, torch.Tensor],
                v: dict[str, torch.Tensor], shape: OmniShape, u: Units | None,
                read: bool = False, *, cell_limits: tuple[int, int] | None = None,
                ) -> tuple[torch.Tensor, ListInputs | None]:
        cells = shape.cells
        dev = batch["peak_w"].device
        if u is None or not cells:
            return torch.zeros(cells, device=dev), None
        if e.table is None or s.row_state is None or q is None or q.state is None:
            raise ValueError("R reads the emission's edge table, S's row states and Q's peak states: the kinetics "
                             "emission with its table, S with row states and Q with d_q > 0")
        t = e.table
        peak_w = batch["peak_w"]
        P = peak_w.shape[0]
        T = s.row_state.shape[0]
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

        rp = responsibilities(t, P, T)
        a_row = self.edge_row(s.row_state)
        a_q = self.edge_q(q.state)
        m = pool_edge_messages(
            rp, P, d, lambda rows: self._edge_messages(t, rp, pu, a_row, a_q, rows), serve=read,
        )

        has = rp.n_edges > 0
        gate = gather(q.gate.float()[:, None], pu)[:, 0]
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

        i_cell = v["i_cell"].long()
        cell = i_cell[p_inst.clamp(max=S - 1)]
        if p_live is not None:
            cell = torch.where(p_live, cell, cells)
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

        dead = ~live[:, 0]
        keys = q.state.shape[0]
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
