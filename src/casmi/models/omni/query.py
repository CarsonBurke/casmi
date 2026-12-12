"""Q, the query trunk: once per query, from every peak of every one of its spectra (no top-128 cut) and their
acquisitions, the query latent and per spectrum and per peak what the emission, the readout and the edit head read
(`docs/history/omni-model-2026-11-15.md`, "The network"; target design, sections 1 and 2). Owner: the Q builder.

Why per query and not per spectrum: the spectra of one query are dependent (between-spectrum correlation of the
truth-vs-rival margin .86 same adduct on e180, .38-.48 across adducts), so an independent sum counts one piece of
evidence about n times. Q infers one latent z from all of them and weights each spectrum by its reliability rho_x
(a stepped spectrum is ~the sum of its energies: down-weighted), so the query sum counts effective spectra.

Candidate independence is the contract: nothing of any candidate (no molecule state, no row, no library row) may
reach a Q output, so no candidate can buy its gate, its rho or its z. Every candidate of a query is then scored
under the same observation model and differs only through its emission. Library attention is not in build 1 (C3).

Tokens. One per spectrum slot (its observation: adduct, polarity, energies and precursor m/z through rung 1's
`ConditionEncoder` without its labels, plus the peak count before and after any cap, whether it was cut, and its
intensity floor) and
one per peak (Fourier features of its m/z and of its neutral loss, its relative intensity and intensity rank). A
block is three pre-norm residual branches, `casmi.transformer.TransformerBlock`'s recipe (RMS-normalised queries and
keys, ReLU^2, zero-initialised outputs, so each block starts as the identity):
  1. within a spectrum: a slot's token and its peaks attend to each other, under a rotary embedding of m/z (the
     slot token sits at the precursor m/z), so a score can depend on the mass difference of two peaks: 13C
     partners, neutral losses between peaks and from the precursor (the pairwise relations `PeakNoise` leaves out).
     Each head carries its own ladder of periods (`ROTARY_PERIODS`), half its width unrotated;
  2. across the query's spectra: every token (slot and peak) attends to the query's slot tokens;
  3. the MLP.
Outputs are float32 heads on the last states: z, a projection of the mean of the query's slot states; per slot du1,
du2, dr, floor_shift and the rho logit from (slot state, z), plus a per-domain offset of each; per peak the bounded
gate and q_p.

Labels. A spectrum's library and domain say where it was measured, not what. The library is read nowhere in any
arm (`casmi.forward.model.ForwardConfig.library`): it names a dataset (its series effects are artefacts, H2) and a
hidden query's library is one no model trained on, so its row would be its random initialisation at test. The
domain (instrument class) is physics and known at test, so it is read, but on the calibration path alone: the slot
heads' per-domain offsets (and E's own (domain, mode) mass offsets), never the trunk. So the per-peak outputs, the
gate and q_p (R's and G's input), cannot carry it: no label of any spectrum reaches R or G, which could otherwise
learn a label x structure prior (spectra from L favour molecules like h) that donor centring does not cancel
(`objective`, C1) and the swap read cannot see (a label travels with its spectrum). Neither the domain nor the
adduct is dropped in training (`OConfig.cond_dropout` 0): both are known at test, and a trunk trained to do without
the domain learns to recover the dataset from the acquisition, into q_p.

Layout and cost. The batch's slot tokens and peaks form one sequence, each slot's token followed by its peaks
(slots of a query contiguous, so a query's tokens are one run); padding tokens are runs of one. Attention is
packed varlen with static shapes: on CUDA flex attention under block masks built by index arithmetic from the runs
(`casmi.forward.fragset.run_block_mask`, so the step stays one CUDA graph and a spectrum's attention costs its
own blocks, not the batch's); on the CPU dense masked attention (O(tokens^2) memory: test batches only). The trunk
runs at the ambient autocast dtype; features and heads in float32. Within a batch every candidate of a query reads
the same Q outputs (one slot per (query, spectrum)), so precision cannot favour one; across batches a query's
outputs vary in the last bits with its position (bf16: ~1e-3), so whole-window inference runs Q once per query and
shares its outputs.

Initialisation: offsets start at exactly zero, rho at sigmoid(RHO_INIT) for every spectrum and the gate at
`PEAK_NOISE_INIT`, so switching Q on starts from the emission's own acquisition model (rho uniform: a common
scale of the query sums).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from casmi.data.domains import DOMAINS
from casmi.forward.fragset import BLOCK, _flex, run_block_mask
from casmi.forward.model import NOISE_GATE_BOUND, PEAK_NOISE_INIT, ConditionEncoder, ForwardConfig, cap_stats
from casmi.inverse.model import Fourier
from casmi.kernels.gather import injective_gather
from casmi.omni.contracts import DROP_BITS, PEAK_POWER, R_DIM, OmniShape, QueryOut
from casmi.transformer import ReLU2

N_FOURIER = 16  # periods per mass feature (`Fourier`: 1 mDa .. 2000 Da)
PEAK_IN = 4 * N_FOURIER + 5  # Fourier(m/z), Fourier(loss), log intensity, intensity, rank / n, log rank, m/z / pmz
SLOT_IN = 4  # log peaks kept, log peaks before the cap, cut, log intensity floor
ROTARY_PERIODS = (5e-3, 2000.0)  # Da: the shortest separates 13C (1.00336) from H (1.00783) spacings
PHASE_MASSES = 8192  # integer masses the phase table holds (m/z beyond: clamped, never in this data)
RHO_INIT = 3.0  # the rho logit's initial value: rho = .953 for every spectrum
SPEC_OUT = 1 + 1 + R_DIM + 1 + 1  # du1, du2, dr, floor_shift, rho logit
DOMAIN_UNKNOWN = DOMAINS.index("unknown")


def rotary_freqs(heads: int, pairs: int) -> torch.Tensor:
    """(heads, pairs) float64 angular frequencies (rad / Da): heads x pairs periods log-spaced over
    `ROTARY_PERIODS`, dealt round-robin, so every head spans the whole range."""
    lo, hi = ROTARY_PERIODS
    periods = torch.exp(torch.linspace(math.log(lo), math.log(hi), heads * pairs, dtype=torch.float64))
    return (2 * math.pi / periods).view(pairs, heads).T.contiguous()


def phase_table(freqs: torch.Tensor) -> torch.Tensor:
    """(PHASE_MASSES, heads * pairs) float32: the phase (cycles, in [0, 1)) of every integer mass k at each rotary
    frequency, frac(k / period), computed in float64. A mass m = k + f then has the phase frac(table[k] + f / period),
    exact to ~1e-6 cycles in float32 (`rotary_angles`): no float64 arithmetic in the step (1/64 rate on this GPU)."""
    cycles = freqs.reshape(-1).double() / (2 * math.pi)
    k = torch.arange(PHASE_MASSES, dtype=torch.float64)[:, None]
    return torch.remainder(k * cycles, 1.0).float()


def rotary_tables(heads: int, hd: int) -> dict[str, torch.Tensor]:
    """Index tables that apply the pairwise rotation of a head's first 2 * hd / 4 dims (pair i: dims i and
    i + hd / 4) as elementwise products and one gather (`rotate`): per dim its pair ("pair"), the dim it swaps with
    ("swap"), the sign of the swapped term ("sign"; 0 on unrotated dims) and whether it is rotated ("rotated")."""
    p = hd // 4
    dims = torch.arange(hd)
    lo, mid = dims < p, (dims >= p) & (dims < 2 * p)
    return {"pair": torch.where(lo, dims, torch.where(mid, dims - p, 0)),
            "swap": torch.where(lo, dims + p, torch.where(mid, dims - p, dims)),
            "sign": torch.where(lo, -1.0, torch.where(mid, 1.0, 0.0)), "rotated": lo | mid}


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, swap: torch.Tensor) -> torch.Tensor:
    """x (1, heads, N, hd) rotated pairwise: x cos + x[swap] sin, with `cos`, `sin` (heads, N, hd) the full-width
    tables (1 and 0 on unrotated dims, sin signed; `Query.forward`). In float32, returned in x's dtype. No
    concatenation: under compiled inference flex attention fuses its inputs' pointwise producers into its kernel,
    which cannot take a masked load. swap is an involution, so it is its own inverse, and the swapped term's backward
    is a gather by swap rather than an fp32 index_put (`injective_gather`)."""
    xf = x.float()
    return (xf * cos + injective_gather(xf, swap, None, dim=-1) * sin).to(x.dtype)


class Layout:
    """The batch's token sequence (module docstring) and its attention masks, built once per forward.

    Sequence positions: slot s at start[s] + s, its j-th peak at start[s] + s + 1 + j (start: the cumulative peak
    counts), then padding to a whole number of blocks: N = Su + Pu rounded up to BLOCK. Keys of the cross attention:
    the valid slot tokens (`u_valid`) compacted in slot order, padded to K (a whole number of blocks). Everything is
    built by gathers and scans, no scatter (the sequence is read per position).

    Each gather between the sequence and the slots, peaks or keys is one-to-one on its kept entries, and the layout
    holds both directions, so Q's gathers are `injective_gather`s whose backward is a gather too, never an atomic
    scatter. The pairs are: a slot's token (tok_pos) against a position's slot (seq_slot, kept where is_tok); a valid
    peak's position (peak_pos, kept where up_valid) against a position's peak (seq_peak, kept where is_peak); and a
    key's position (key_pos, kept where key_valid) against a position's key (tok_key, kept where tok_key_valid)."""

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
        # Per sequence position: its slot (the last slot token at or before it), whether it is that token or one of its
        # peaks (which peak), or padding (padding peaks and the tail, past every real token).
        pos = torch.arange(self.N, device=dev)
        s = (torch.searchsorted(self.tok_pos, pos, right=True) - 1).clamp(min=0)
        self.seq_slot = s
        pad = pos >= Su + npk.sum()
        self.is_tok = (self.tok_pos[s] == pos) & ~pad
        self.is_peak = ~self.is_tok & ~pad & (pos <= self.tok_pos[s] + npk[s])
        self.seq_peak = torch.where(self.is_peak, pos - s - 1, 0).clamp(max=Pu - 1)
        # Runs as scans of their start flags (as `casmi.forward.fragset.runs`): what flex attention's mask reads must
        # be a buffer Inductor realises, a scan's output, not a scatter into a buffer or an elementwise function of one.
        # Within a spectrum: a run starts at every slot token and at every padding position (each a run of its own).
        self.within = torch.cumsum((self.is_tok | pad).to(torch.int32), 0, dtype=torch.int32)
        # Across spectra: a run starts at the token of a valid slot whose query differs from the previous valid slot's,
        # and at every padding position. Keys are the valid slot tokens alone, compacted in slot order (`key_slot`),
        # so an invalid slot (padding, or a slot without peaks) anywhere, between or inside queries, neither splits a
        # query's run nor is attended to; as a query it continues the running run (its outputs are masked). The keys'
        # runs are the same scan over the compacted keys; key positions past the valid ones start runs of their own,
        # which only padding positions can share.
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
        self.tok_key = (n_valid - 1).clamp(min=0)[s]  # a valid slot's key: the valid slots before it
        self.tok_key_valid = self.is_tok & valid[s]
        # Rotary positions (Da): a slot token at its precursor m/z, a peak at its own, padding at 0.
        self.mz = torch.where(self.is_tok, v["s_pmz"][s], torch.where(self.is_peak, v["p_mz"][self.seq_peak], 0.0))
        self.cuda = dev.type == "cuda"
        if self.cuda:
            within, cross, key_run = self.within, self.cross, self.key_run
            self.within_mask = run_block_mask(within, lambda b, h, i, j: within[i] == within[j], width=self.N // BLOCK)
            self.cross_mask = run_block_mask(cross, lambda b, h, i, j: cross[i] == key_run[j], key_run)

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cross: bool) -> torch.Tensor:
        """Attention (1, heads, N, hd) of the sequence's queries over keys of the same run: the sequence's own
        (`cross` False) or the slot tokens' (True). Rows without a key (padding) give zeros."""
        if self.cuda:
            return _flex(q, k, v, block_mask=self.cross_mask if cross else self.within_mask)
        qr, kr = (self.cross, self.key_run) if cross else (self.within, self.within)
        allowed = qr[:, None] == kr[None, :]
        some = allowed.any(1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed | ~some[:, None])
        return out * some[:, None].to(out.dtype)


class QueryBlock(nn.Module):
    """Within-spectrum attention (rotary in m/z), attention to the query's slot tokens, MLP (module docstring)."""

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
        """(rows, n * d) to n tensors (1, heads, rows, hd)."""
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
    """Q (module docstring). d: token width; layers: `QueryBlock`s; d_z: the latent; d_q: the per-peak state q_p (0: none,
    where neither R nor G reads it, so no projection goes untrained); n_adducts: the adduct vocabulary (s_adduct's); heads: attention heads (head width d / heads, at least 16 for
    flex attention, rotary pairs a quarter of it)."""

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
        # Calibration heads' per-domain offsets: when domain_blind_r=True, only the 4 physical scalars
        # (du1, du2, floor_shift, log_rho) have per-domain rows; dr stays strictly domain-blind (zero).
        self.domain_out = nn.Embedding(len(DOMAINS), 4 if self.domain_blind_r else SPEC_OUT)
        nn.init.zeros_(self.domain_out.weight)
        nn.init.zeros_(self.spec_out.weight)
        nn.init.zeros_(self.spec_out.bias)
        nn.init.constant_(self.spec_out.bias[-1], RHO_INIT)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, NOISE_GATE_BOUND * math.atanh(PEAK_NOISE_INIT / NOISE_GATE_BOUND))
        # Narrow projections to other parts' inputs: AdamW's, not Muon's.
        self.output_layers: tuple[nn.Linear, ...] = tuple(
            m for m in (self.z_out, self.spec_out, self.gate_out, self.state_out) if m is not None)

    def forward(self, v: dict[str, torch.Tensor], shape: OmniShape, index: dict[str, torch.Tensor]) -> QueryOut:
        """`QueryOut` of the batch's queries. Reads spectrum-side fields only: the host `v`'s s_* (acquisition), p_mz,
        p_w, s_query, s_raw_peaks, s_drop (if the shape has it); `index` `contracts.spectrum_index`'s u_valid,
        up_spec, up_valid. Reading any molecule, instance or unit field breaks the contract (module docstring)."""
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
        """(heads, N, pairs) float32 rotary angles in [0, 2 pi) of float64 masses `mz` (N,) (`phase_table`)."""
        k = torch.floor(mz).clamp(0, PHASE_MASSES - 1)
        frac = (mz - k).float()
        ph = self.phase[k.long()] + frac[:, None] * self.cycles
        ang = (2 * math.pi) * (ph - torch.floor(ph))
        return ang.view(-1, *self.freqs.shape).permute(1, 0, 2)

    def features(self, v: dict[str, torch.Tensor], shape: OmniShape, lay: Layout):
        """Float32 input embeddings (peaks (Pu, d), slots (Su, d)) from the measured spectra and their observations,
        and per slot its domain (Su,) (unknown where dropped), the calibration heads' alone."""
        Su = shape.uspectra
        up, pv, sv = lay.peak_slot, lay.up_valid, lay.u_valid
        npk, raw = v["s_peaks"].long(), v["s_raw_peaks"].long()
        pmz = v["s_pmz"].to(torch.float64)
        w = torch.where(pv, v["p_w"].to(torch.float64), 0.0)
        top = torch.zeros(Su, dtype=torch.float64, device=w.device).scatter_reduce(0, up, w, "amax")
        rel = w / top[up].clamp(min=torch.finfo(torch.float64).tiny)
        log_int = torch.where(pv, torch.log(rel.clamp(min=1e-30)) / PEAK_POWER, 0.0)  # log intensity / the slot's top
        # Intensity rank within the slot: the number of its strictly stronger peaks (ties share a rank, so the rank
        # does not depend on the peaks' order), by a search in the sorted (slot, -relative weight) keys.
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
        pk = injective_gather(h, lay.peak_pos, lay.seq_peak, lay.up_valid, lay.is_peak)  # padding peaks: zeros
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
