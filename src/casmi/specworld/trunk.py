"""Shared molecular and spectral encoders for SpecWorld."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from casmi.forward.data import MATCH_ABS, MATCH_PPM, N_BOND_CODES, N_SPD_CODES
from casmi.isoformer.model import MassRoPE
from casmi.molstore import N_ATOM_FEAT
from casmi.specworld.contracts import MolBatch, MolState, SpecAnalogBatch, SpecAnalogState, SpecWorldConfig

DEFAULT_CONFIG = SpecWorldConfig()


def _mask(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return torch.where(valid[..., None], x, 0)


def _pool(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights.float()
    total = weights.sum(-1, keepdim=True)
    weights = weights / torch.where(total > 0, total, 1)
    return (weights[..., None] * x.float()).sum(-2).to(x.dtype)


class _AttentionBlock(nn.Module):
    def __init__(self, cfg: SpecWorldConfig):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.n_heads
        self.head_dim = d // self.heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, attention_mask, positions=None):
        n, length, d = x.shape
        qkv = self.qkv(self.norm(x)).reshape(n, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if positions is not None:
            rope, cos, sin = positions
            q, k = rope.apply(q, cos, sin), rope.apply(k, cos, sin)
        if attention_mask.dtype != torch.bool:
            attention_mask = attention_mask.to(q.dtype)
        mix = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        x = x + self.dropout(self.out(mix.transpose(1, 2).reshape(n, length, d)))
        return x + self.dropout(self.ffn(x))


class MolTrunk(nn.Module):
    """Encode each cached graph independently of spectrum, rival order and provenance."""

    def __init__(self, cfg: SpecWorldConfig = DEFAULT_CONFIG, *, atom_dim: int = N_ATOM_FEAT):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.atom_proj = nn.Linear(atom_dim, d)
        self.pair_bias = nn.Embedding(N_SPD_CODES * N_BOND_CODES, cfg.n_heads)
        self.blocks = nn.ModuleList(_AttentionBlock(cfg) for _ in range(cfg.mol_layers))
        self.norm = nn.LayerNorm(d)
        self.slot_query = nn.Parameter(torch.empty(cfg.k_slots, cfg.d_slot))
        nn.init.normal_(self.slot_query, std=1 / math.sqrt(cfg.d_slot))
        self.slot_key_value = nn.Linear(d, 2 * cfg.d_slot, bias=False)
        self.slot_global = nn.Linear(d, cfg.d_slot, bias=False)

    def encode_slots(self, h_atom, h_mol, valid, cand_valid):
        """Project an aligned graph state into the retrieval contract."""
        b, k, a = valid.shape
        flat = valid.reshape(b * k, a)
        safe = flat | (~flat.any(-1, keepdim=True) & (torch.arange(a, device=flat.device)[None, :] == 0))
        keys, values = self.slot_key_value(h_atom.flatten(0, 1)).chunk(2, dim=-1)
        query = self.slot_query.to(keys.dtype).expand(b * k, -1, -1)
        slots = F.scaled_dot_product_attention(
            query[:, None], keys[:, None], values[:, None], attn_mask=safe[:, None, None, :],
        ).squeeze(1).unflatten(0, (b, k))
        slots = slots + self.slot_global(h_mol).unsqueeze(-2)
        return _mask(slots, cand_valid[..., None])

    def forward(self, batch: MolBatch) -> MolState:
        batch.validate()
        b, k, a = batch.atom_mask.shape
        d = self.cfg.d_model
        if batch.wl_hash.size(-1) != self.cfg.wl_radii:
            raise ValueError("WL hash width must match wl_radii")
        if batch.atom_feat.shape[-1] != self.atom_proj.in_features:
            raise ValueError("wrong number of cached atom features")
        cand_valid = batch.cand_valid & batch.atom_mask.any(-1)
        valid = batch.atom_mask & cand_valid[..., None]
        flat_mask = valid.reshape(b * k, a)
        safe_mask = flat_mask | (~flat_mask.any(-1, keepdim=True) & (torch.arange(a, device=flat_mask.device)[None, :] == 0))
        atom = _mask(batch.atom_feat, valid).flatten(0, 1)
        x = self.atom_proj(atom.to(self.atom_proj.weight.dtype))
        bond = batch.bond_type.reshape(b * k, a, a)
        live_pairs = flat_mask[:, :, None] & flat_mask[:, None, :]
        bias = self.pair_bias(bond.masked_fill(~live_pairs, 0)).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~safe_mask[:, None, None, :], -torch.inf)
        for block in self.blocks:
            x = block(x, bias)
        h_atom = _mask(self.norm(x), flat_mask).reshape(b, k, a, d)
        h_mol = _pool(h_atom, valid)

        slots = self.encode_slots(h_atom, h_mol, valid, cand_valid)

        h_frag = frag_valid = None
        if batch.frag_mask is not None:
            membership = batch.frag_mask & valid.unsqueeze(-2)
            frag_valid = membership.any(-1)
            if batch.frag_valid is not None:
                frag_valid = frag_valid & batch.frag_valid
            with torch.amp.autocast(device_type=h_atom.device.type, enabled=False):
                pooled = torch.matmul(membership.float(), h_atom.float())
                pooled = pooled / membership.sum(-1, keepdim=True).clamp_min(1).float()
            h_frag = _mask(pooled.to(h_atom.dtype), frag_valid)
        return MolState(h_atom, h_mol, slots, valid, cand_valid, batch.formula_id,
                        batch.wl_hash, h_frag, frag_valid)


def _align_peaks(batch: SpecAnalogBatch, pmz: torch.Tensor, compatible: torch.Tensor):
    """Align by nearest centroid at each hypothesis without a P-by-P_a mass matrix."""
    mz, intensity = batch.analog_peak_mz, batch.analog_peak_int
    tol = torch.maximum(pmz.new_full((), MATCH_ABS), batch.peak_mz * (MATCH_PPM * 1e-6))
    valid = batch.analog_valid[..., None] & torch.isfinite(mz) & (mz > 0) & (intensity > 0)
    mass, order = mz.masked_fill(~valid, torch.inf).sort(dim=-1)
    strength = intensity.masked_fill(~valid, 0).gather(-1, order).float()
    strength = strength / strength.amax(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)

    peak = batch.peak_mz[:, None, :].expand(-1, mass.shape[1], -1)
    delta = (pmz[:, None, :] - batch.analog_pmz[..., None]).masked_fill(~batch.analog_valid[..., None], 0)
    targets = torch.cat((peak, peak - delta), dim=-1).to(mass.dtype).contiguous()
    right = torch.searchsorted(mass, targets)
    left = (right - 1).clamp_min(0)
    right = right.clamp_max(mass.shape[-1] - 1)
    width = torch.cat((tol, tol), dim=-1)[:, None, :]
    valid_target = torch.cat((compatible, compatible), dim=-1)

    def evidence(index):
        error = (mass.gather(-1, index) - targets).abs()
        return torch.where(valid_target & (error <= width), strength.gather(-1, index), 0)

    return torch.maximum(evidence(left), evidence(right)).chunk(2, dim=-1)


class SpecAnalogTrunk(nn.Module):
    """Encode ragged multi-scan evidence with mass-relative attention and analog cues."""

    def __init__(self, cfg: SpecWorldConfig = DEFAULT_CONFIG, *, n_adducts: int = 128):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.peak_proj = nn.Linear(10, d)
        self.adduct = nn.Embedding(n_adducts + 1, d, padding_idx=0)
        self.rope = MassRoPE(cfg.n_heads, d // cfg.n_heads)
        self.register_buffer("loss_heads", torch.arange(cfg.n_heads)[None, :, None, None] % 2 == 1,
                             persistent=False)
        self.blocks = nn.ModuleList(_AttentionBlock(cfg) for _ in range(cfg.spec_layers))
        self.shift_proj = nn.Linear(4, d, bias=False)
        self.peak_to_atom = nn.Linear(d, cfg.d_slot, bias=False)
        self.analog_key_value = nn.Linear(d, cfg.d_slot + d, bias=False)
        self.norm = nn.LayerNorm(d)
        self.phi = nn.Linear(d, cfg.d_slot, bias=False)
        self.donor_support = False

    def _analog_context(self, batch, h, pmz, weights, adduct, *, with_analog=True):
        b, p = weights.shape
        if not with_analog or batch.analog_peak_mz is None or not all(batch.analog_peak_mz.shape[1:]):
            ev = h.new_zeros((b, p, 4))
            ev[..., 3] = batch.peak_valid
            if not with_analog or batch.analog_atom_mask is None:
                return h, ev, None, None
            return h, ev, h.new_zeros(batch.analog_atom_mask.shape), None

        compatible = batch.analog_valid[..., None] & batch.peak_valid[:, None, :]
        if batch.analog_adduct is not None:
            donor_adduct = batch.analog_adduct[..., None] + 1
            compatible = compatible & (adduct[:, None, :] == donor_adduct) & (donor_adduct > 0)
        zero, shifted = _align_peaks(batch, pmz, compatible)
        support = torch.maximum(zero, shifted)
        count = compatible.sum(1).clamp_min(1)
        best = support.amax(1)
        ev = torch.stack((zero.amax(1), shifted.amax(1), (support > 0).sum(1) / count, 1 - best), dim=-1)
        ev = _mask(ev, batch.peak_valid)
        donor_support = None
        if self.donor_support:
            donor_support = (support * weights[:, None, :]).sum(-1) / weights.sum(-1, keepdim=True).clamp_min(1e-6)
        if batch.analog_h_atom is None:
            return h, ev, None, donor_support

        if batch.analog_h_atom.size(-1) != self.cfg.d_model:
            raise ValueError("analog atom state width must match d_model")
        atoms_valid = batch.analog_atom_mask & batch.analog_valid[..., None]
        atoms = _mask(batch.analog_h_atom, atoms_valid)
        key, value = self.analog_key_value(atoms.to(self.analog_key_value.weight.dtype)).split(
            (self.cfg.d_slot, self.cfg.d_model), dim=-1,
        )
        queries = self.peak_to_atom(h)
        logits = torch.einsum("bpd,blad->blpa", queries, key).float() / math.sqrt(self.cfg.d_slot)
        logits = logits.masked_fill(~atoms_valid[:, :, None, :], -torch.inf)
        logits = torch.where(atoms_valid.any(-1)[:, :, None, None], logits, 0)
        attention = logits.softmax(-1).masked_fill(~atoms_valid[:, :, None, :], 0)
        contacts = torch.einsum("blpa,blad->blpd", attention.to(value.dtype), value)
        analog_weights = support / support.sum(1, keepdim=True).clamp_min(1)
        h = h + (contacts * analog_weights[..., None].to(contacts.dtype)).sum(1)
        # Shift-exclusive peak attention mass per atom. A conserved match at the same
        # intensity provides zero edit evidence even when both hypotheses coincide.
        excess = (shifted - zero).clamp_min(0) * weights[:, None, :]
        atom_shift = (attention * excess[..., None]).sum(-2) / weights.sum(-1).clamp_min(1)[:, None, None]
        return h, ev, atom_shift, donor_support

    def _encode_query(self, batch: SpecAnalogBatch):
        batch.validate()
        if batch.analog_peak_mz is not None and batch.analog_peak_mz.shape[1] > self.cfg.max_analogs:
            raise ValueError("analog count exceeds the configured budget")
        b = batch.peak_mz.shape[0]
        scan = batch.peak_scan_id.masked_fill(~batch.peak_valid, 0)
        mz = batch.peak_mz.masked_fill(~batch.peak_valid, 0)
        pmz = batch.scan_pmz.gather(1, scan).masked_fill(~batch.peak_valid, 0)
        polarity = batch.scan_polarity.gather(1, scan).masked_fill(~batch.peak_valid, 0)
        ce = batch.scan_ce.gather(1, scan[..., None].expand(-1, -1, 3))
        ce_present = torch.isfinite(ce)
        weights = batch.peak_intensity.masked_fill(~batch.peak_valid, 0)
        features = torch.cat((
            torch.stack((mz / 500, (pmz - mz) / 500, weights, polarity), dim=-1),
            torch.where(ce_present, ce / 100, 0), ce_present,
        ), dim=-1)
        adduct = (batch.scan_adduct.gather(1, scan) + 1).masked_fill(~batch.peak_valid, 0)
        h = _mask(self.peak_proj(features.to(self.peak_proj.weight.dtype)) + self.adduct(adduct), batch.peak_valid)
        # The odd heads encode relative neutral losses, including across scans
        # with different precursors. The even heads encode m/z differences.
        positions = self.rope.angles(torch.cat((mz, pmz - mz), dim=0))
        cos, sin = (torch.where(self.loss_heads, x[b:], x[:b]) for x in positions)
        p_len = batch.peak_valid.shape[1]
        safe_peak = batch.peak_valid | (
            ~batch.peak_valid.any(-1, keepdim=True) & (torch.arange(p_len, device=batch.peak_valid.device)[None, :] == 0)
        )
        for block in self.blocks:
            h = block(h, safe_peak[:, None, None, :], (self.rope, cos, sin))
        return h, pmz, weights, adduct

    def _contextualize(self, batch: SpecAnalogBatch, encoded, *, with_analog=True) -> SpecAnalogState:
        h, pmz, weights, adduct = encoded
        h, ev, atom_shift, donor_support = self._analog_context(
            batch, h, pmz, weights, adduct, with_analog=with_analog,
        )
        h = _mask(self.norm(h + self.shift_proj(ev.to(h.dtype))), batch.peak_valid)
        query = _pool(h, weights)
        phi = self.phi(h)
        precursor = batch.scan_pmz[:, 0] if batch.scan_pmz.shape[1] else batch.peak_mz.new_zeros(h.shape[0])
        return SpecAnalogState(h, query, phi, ev, batch.peak_valid, batch.peak_mz,
                               batch.peak_intensity, precursor, atom_shift, donor_support)

    def forward(self, batch: SpecAnalogBatch) -> SpecAnalogState:
        return self._contextualize(batch, self._encode_query(batch))
