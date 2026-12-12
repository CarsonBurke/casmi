from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from casmi.core.data.domains import DOMAINS
from casmi.models.forward.fragset import BLOCK, _flex, run_block_mask
from casmi.models.forward.model import NOISE_GATE_BOUND, PEAK_NOISE_INIT, ConditionEncoder, ForwardConfig, cap_stats
from casmi.models.inverse.model import Fourier
from casmi.models.kernels.gather import injective_gather
from casmi.models.omni.contracts import DROP_BITS, PEAK_POWER, R_DIM, OmniShape, QueryOut
from casmi.nn.transformer import ReLU2

N_FOURIER = 16
PEAK_IN = 4 * N_FOURIER + 5
SLOT_IN = 4
ROTARY_PERIODS = (5e-3, 2000.0)
PHASE_MASSES = 8192
RHO_INIT = 3.0
SPEC_OUT = 1 + 1 + R_DIM + 1 + 1
DOMAIN_UNKNOWN = DOMAINS.index("unknown")


def rotary_freqs(heads: int, pairs: int) -> torch.Tensor:
    lo, hi = ROTARY_PERIODS
    periods = torch.exp(torch.linspace(math.log(lo), math.log(hi), heads * pairs, dtype=torch.float64))
    return (2 * math.pi / periods).view(pairs, heads).T.contiguous()


def phase_table(freqs: torch.Tensor) -> torch.Tensor:
    cycles = freqs.reshape(-1).double() / (2 * math.pi)
    k = torch.arange(PHASE_MASSES, dtype=torch.float64)[:, None]
    return torch.remainder(k * cycles, 1.0).float()


def rotary_tables(heads: int, hd: int) -> dict[str, torch.Tensor]:
    p = hd // 4
    dims = torch.arange(hd)
    lo, mid = dims < p, (dims >= p) & (dims < 2 * p)
    return {"pair": torch.where(lo, dims, torch.where(mid, dims - p, 0)),
            "swap": torch.where(lo, dims + p, torch.where(mid, dims - p, dims)),
            "sign": torch.where(lo, -1.0, torch.where(mid, 1.0, 0.0)), "rotated": lo | mid}


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, swap: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return (xf * cos + injective_gather(xf, swap, None, dim=-1) * sin).to(x.dtype)


class Layout:
    def __init__(self, v: dict[str, torch.Tensor], shape: OmniShape, index: dict[str, torch.Tensor]):
        Su, Pu = shape.uspectra, shape.upeaks
        dev = v["s_peaks"].device
        self.Su, self.Pu = Su, Pu
        self.N, self.K = -(-(Su + Pu) // BLOCK) * BLOCK, -(-Su // BLOCK) * BLOCK
        npk = v["s_peaks"].long()
        slot = torch.arange(Su, device=dev)
        pk = torch.arange(Pu, device=dev)
        self.u_valid, self.up_valid = index["u_valid"], index["up_valid"]
        up = index["up_spec"].clamp(max=Su - 1)
        self.peak_slot = up
        start = torch.cumsum(npk, 0) - npk
        self.tok_pos = start + slot
        self.peak_pos = torch.where(self.up_valid, pk + up + 1, Su + pk)
        pos = torch.arange(self.N, device=dev)
        s = (torch.searchsorted(self.tok_pos, pos, right=True) - 1).clamp(min=0)
        self.seq_slot = s
        pad = pos >= Su + npk.sum()
        self.is_tok = (self.tok_pos[s] == pos) & ~pad
        self.is_peak = ~self.is_tok & ~pad & (pos <= self.tok_pos[s] + npk[s])
        self.seq_peak = torch.where(self.is_peak, pos - s - 1, 0).clamp(max=Pu - 1)
        self.within = torch.cumsum((self.is_tok | pad).to(torch.int32), 0, dtype=torch.int32)
        q = v["s_query"].long()
        valid = self.u_valid
        last = torch.cummax(torch.where(valid, slot, -1), 0).values
        prev = torch.where(slot > 0, last[(slot - 1).clamp(min=0)], -1)
        new = valid & ((prev < 0) | (q[prev.clamp(min=0)] != q))
        self.query = torch.where(valid, q, 0)
        self.cross = torch.cumsum(((self.is_tok & new[s]) | pad).to(torch.int32), 0, dtype=torch.int32)
        n_valid = torch.cumsum(valid.long(), 0)
        j = torch.arange(self.K, device=dev)
        self.key_valid = j < n_valid[-1]
        self.key_slot = torch.searchsorted(n_valid, j, right=True).clamp(max=Su - 1)
        self.key_run = torch.cumsum((~self.key_valid | new[self.key_slot]).to(torch.int32), 0, dtype=torch.int32)
        self.key_pos = self.tok_pos[self.key_slot]
        self.tok_key = (n_valid - 1).clamp(min=0)[s]
        self.tok_key_valid = self.is_tok & valid[s]
        self.mz = torch.where(self.is_tok, v["s_pmz"][s], torch.where(self.is_peak, v["p_mz"][self.seq_peak], 0.0))
        self.cuda = dev.type == "cuda"
        if self.cuda:
            within, cross, key_run = self.within, self.cross, self.key_run
            self.within_mask = run_block_mask(within, lambda b, h, i, j: within[i] == within[j], width=self.N // BLOCK)
            self.cross_mask = run_block_mask(cross, lambda b, h, i, j: cross[i] == key_run[j], key_run)

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cross: bool) -> torch.Tensor:
        if self.cuda:
            return _flex(q, k, v, block_mask=self.cross_mask if cross else self.within_mask)
        qr, kr = (self.cross, self.key_run) if cross else (self.within, self.within)
        allowed = qr[:, None] == kr[None, :]
        some = allowed.any(1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed | ~some[:, None])
        return out * some[:, None].to(out.dtype)


class QueryBlock(nn.Module):
    def __init__(self, d: int, heads: int, ffn_mult: int = 4):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.cross_q = nn.Linear(d, d)
        self.cross_kv = nn.Linear(d, 2 * d)
        self.cross_out = nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), ReLU2(), nn.Linear(ffn_mult * d, d))
        for lin in (self.out, self.cross_out, self.ffn[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def _heads(self, x: torch.Tensor, n: int) -> tuple[torch.Tensor, ...]:
        rows = x.shape[0]
        return x.view(rows, n, self.heads, -1).permute(1, 2, 0, 3)[:, None].unbind(0)

    def forward(self, x: torch.Tensor, lay: Layout, cos: torch.Tensor, sin: torch.Tensor,
                swap: torch.Tensor) -> torch.Tensor:
        N, d = x.shape
        hd = d // self.heads
        q, k, v = self._heads(self.qkv(self.ln1(x)), 3)
        q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
        a = lay.attend(rotate(q, cos, sin, swap), rotate(k, cos, sin, swap), v, cross=False)
        x = x + self.out(a[0].transpose(0, 1).reshape(N, d))
        h = self.ln2(x)
        tok = injective_gather(h, lay.key_pos, lay.tok_key, lay.key_valid, lay.tok_key_valid)
        (q,) = self._heads(self.cross_q(h), 1)
        k, v = self._heads(self.cross_kv(tok), 2)
        q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
        a = lay.attend(q, k, v, cross=True)
        x = x + self.cross_out(a[0].transpose(0, 1).reshape(N, d))
        return x + self.ffn(self.ln3(x))


class Query(nn.Module):
    def __init__(self, d: int, layers: int, d_z: int, d_q: int, n_adducts: int, heads: int, *,
                 domain_blind_r: bool = False):
        super().__init__()
        if d % heads or d // heads < 16 or (d // heads) % 4:
            raise ValueError("Q's head width d / heads must be a multiple of 4 and at least 16")
        self.d, self.layers, self.d_z, self.d_q, self.n_adducts, self.heads = d, layers, d_z, d_q, n_adducts, heads
        self.domain_blind_r = bool(domain_blind_r)
        self.fourier = Fourier(N_FOURIER)
        self.peak_in = nn.Sequential(nn.Linear(PEAK_IN, d), ReLU2(), nn.Linear(d, d))
        self.cond = ConditionEncoder(ForwardConfig(d_model=d, n_adducts=n_adducts, library=False), domain=False)
        self.slot_in = nn.Linear(SLOT_IN, d)
        freqs = rotary_freqs(heads, d // heads // 4)
        self.register_buffer("freqs", freqs, persistent=False)
        self.register_buffer("phase", phase_table(freqs), persistent=False)
        self.register_buffer("cycles", (freqs.reshape(-1) / (2 * math.pi)).float(), persistent=False)
        for k, t in rotary_tables(heads, d // heads).items():
            self.register_buffer(f"rot_{k}", t, persistent=False)
        self.blocks = nn.ModuleList(QueryBlock(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.z_out = nn.Linear(d, d_z)
        self.spec_out = nn.Linear(d + d_z, SPEC_OUT)
        self.gate_out = nn.Linear(d, 1)
        self.state_out = nn.Linear(d, d_q) if d_q else None
        self.domain_out = nn.Embedding(len(DOMAINS), 4 if self.domain_blind_r else SPEC_OUT)
        nn.init.zeros_(self.domain_out.weight)
        nn.init.zeros_(self.spec_out.weight)
        nn.init.zeros_(self.spec_out.bias)
        nn.init.constant_(self.spec_out.bias[-1], RHO_INIT)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, NOISE_GATE_BOUND * math.atanh(PEAK_NOISE_INIT / NOISE_GATE_BOUND))
        self.output_layers: tuple[nn.Linear, ...] = tuple(
            m for m in (self.z_out, self.spec_out, self.gate_out, self.state_out) if m is not None)

    def forward(self, v: dict[str, torch.Tensor], shape: OmniShape, index: dict[str, torch.Tensor]) -> QueryOut:
        lay = Layout(v, shape, index)
        with torch.autocast(v["p_w"].device.type, enabled=False):
            peak, slot, dom = self.features(v, shape, lay)
            x = torch.where(lay.is_tok[:, None], injective_gather(slot, lay.seq_slot, lay.tok_pos, lay.is_tok),
                            injective_gather(peak, lay.seq_peak, lay.peak_pos, lay.is_peak, lay.up_valid))
            ang = self.rotary_angles(lay.mz)
            cos = torch.where(self.rot_rotated, ang.cos()[..., self.rot_pair], 1.0)
            sin = ang.sin()[..., self.rot_pair] * self.rot_sign
        for block in self.blocks:
            x = block(x, lay, cos, sin, self.rot_swap)
        with torch.autocast(v["p_w"].device.type, enabled=False):
            return self.heads_out(self.ln(x.float()), dom, lay, shape)

    def rotary_angles(self, mz: torch.Tensor) -> torch.Tensor:
        k = torch.floor(mz).clamp(0, PHASE_MASSES - 1)
        frac = (mz - k).float()
        ph = self.phase[k.long()] + frac[:, None] * self.cycles
        ang = (2 * math.pi) * (ph - torch.floor(ph))
        return ang.view(-1, *self.freqs.shape).permute(1, 0, 2)

    def features(self, v: dict[str, torch.Tensor], shape: OmniShape, lay: Layout):
        Su = shape.uspectra
        up, pv, sv = lay.peak_slot, lay.up_valid, lay.u_valid
        npk, raw = v["s_peaks"].long(), v["s_raw_peaks"].long()
        pmz = v["s_pmz"].to(torch.float64)
        w = torch.where(pv, v["p_w"].to(torch.float64), 0.0)
        top = torch.zeros(Su, dtype=torch.float64, device=w.device).scatter_reduce(0, up, w, "amax")
        rel = w / top[up].clamp(min=torch.finfo(torch.float64).tiny)
        log_int = torch.where(pv, torch.log(rel.clamp(min=1e-30)) / PEAK_POWER, 0.0)
        key = torch.where(pv, up.to(torch.float64) * 4 + (1 - rel), 4.0 * Su + 4)
        first = torch.searchsorted(torch.sort(key).values, key)
        rank = (first - (torch.cumsum(npk, 0) - npk)[up]).clamp(min=0).to(torch.float64)
        n = npk[up].clamp(min=1).to(torch.float64)
        mz = torch.where(pv, v["p_mz"], 0.0)
        loss = torch.where(pv, pmz[up] - mz, 0.0)
        scal = torch.stack([log_int / 5, torch.exp(log_int), rank / n, torch.log1p(rank) / 5,
                            mz / pmz[up].clamp(min=1.0)], -1).float()
        feats = torch.cat([self.fourier(mz), self.fourier(loss), scal], -1)
        peak = torch.where(pv[:, None], self.peak_in(feats), 0.0)
        floor = torch.full((Su,), torch.inf, dtype=torch.float64, device=w.device).scatter_reduce(
            0, up, torch.where(pv, rel, torch.inf), "amin")
        log_floor = torch.where(sv, torch.log(floor.clamp(min=1e-30)) / PEAK_POWER, 0.0)
        stats = torch.stack([torch.log1p(npk.double()) / 5, torch.log1p(raw.clamp(min=0).double()) / 5,
                             (raw > npk).double(), log_floor / 5], -1).float()
        adduct, dom = v["s_adduct"].long(), v["s_domain"].long()
        if shape.drop:
            drop = v["s_drop"].long()
            dom = torch.where((drop & DROP_BITS["domain"]) > 0, DOMAIN_UNKNOWN, dom)
            adduct = torch.where((drop & DROP_BITS["adduct"]) > 0, -1, adduct)
        ce = torch.where(sv[:, None], v["s_ce"].float(), math.nan)
        slot = self.cond(adduct, None, None, (v["s_charge"] > 0).long(), ce, pmz.float(), self.slot_in(stats))
        return peak, torch.where(sv[:, None], slot, 0.0), torch.where(sv, dom, DOMAIN_UNKNOWN)

    def heads_out(self, h: torch.Tensor, dom: torch.Tensor, lay: Layout, shape: OmniShape) -> QueryOut:
        sv, pv = lay.u_valid, lay.up_valid
        tok = injective_gather(h, lay.tok_pos, lay.seq_slot, inv_keep=lay.is_tok)
        pk = injective_gather(h, lay.peak_pos, lay.seq_peak, lay.up_valid, lay.is_peak)
        qi = lay.query
        cnt = torch.zeros(shape.queries, device=h.device).index_add(0, qi, sv.float())
        mean = torch.zeros(shape.queries, self.d, device=h.device).index_add(0, qi, tok * sv[:, None].float())
        mean = mean / cnt.clamp(min=1)[:, None]
        z = torch.where((cnt > 0)[:, None], self.z_out(mean), 0.0)
        dom_off = self.domain_out(dom)
        if self.domain_blind_r:
            zeros_r = dom_off.new_zeros((dom_off.shape[0], R_DIM))
            dom_off = torch.cat([dom_off[:, :2], zeros_r, dom_off[:, 2:]], dim=-1)
        so = self.spec_out(torch.cat([tok, z[qi]], -1)) + dom_off
        so = torch.where(sv[:, None], so, 0.0)
        raw = self.gate_out(pk).squeeze(-1)
        gate = NOISE_GATE_BOUND * torch.tanh(raw / NOISE_GATE_BOUND)
        return QueryOut(z=z, du1=so[:, 0], du2=so[:, 1], dr=so[:, 2 : 2 + R_DIM], floor_shift=so[:, 2 + R_DIM],
                        log_rho=torch.where(sv, F.logsigmoid(so[:, -1]), 0.0),
                        gate=torch.where(pv, gate, PEAK_NOISE_INIT),
                        state=None if self.state_out is None else torch.where(pv[:, None], self.state_out(pk), 0.0),
                        gate_cap=cap_stats(raw, NOISE_GATE_BOUND, pv), query_h=mean, peak_h=pk,
                        peak_query=qi[lay.peak_slot], peak_valid=pv)
