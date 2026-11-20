"""Fixed-width, all-peak evidence for the served writer's decoder memory."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.varlen import varlen_attn

from casmi.aligned.writer import MassFeatures, WriterConfig
from casmi.transformer import TransformerBlock


def _read_peaks(query, key, value, offsets, active, scale):
    """Cross-attend packed peaks with no per-bag width or whole-batch peak padding."""
    if query.is_cuda:
        device = query.device
        batch, latents, heads, width = query.shape
        ends = offsets if len(active) == batch else np.r_[offsets[active], offsets[-1]]
        cumulative_k = torch.as_tensor(ends, dtype=torch.int32, device=device)
        cumulative_q = torch.arange(len(ends), dtype=torch.int32, device=device) * latents
        if len(active) != batch:
            rows = torch.as_tensor(active, device=device)
            query = query.index_select(0, rows)
        output = varlen_attn(query.reshape(-1, heads, width), key, value, cumulative_q, cumulative_k,
                             latents, int(np.diff(ends).max()), scale=scale)
        output = output.reshape(len(active), latents, heads, width)
        if len(active) == batch:
            return output
        return output.new_zeros((batch, latents, heads, width)).index_copy(0, rows, output)

    # CPU reference for fixture and checkpoint parity. It computes the same unpadded softmax.
    rows = []
    for row, start, stop in zip(query, offsets[:-1], offsets[1:], strict=True):
        if stop == start:
            rows.append(torch.zeros_like(row))
        else:
            rows.append(F.scaled_dot_product_attention(
                row.transpose(0, 1), key[start:stop].transpose(0, 1), value[start:stop].transpose(0, 1),
                scale=scale,
            ).transpose(0, 1))
    return torch.stack(rows)


def _read_buckets(query, key, value, offsets, active, scale):
    """Exact dense reduction in bounded, length-local blocks for native scoring.

    Each bag pads to its next power of two, so the total padded extent stays
    below twice the observed peaks. Padded keys are masked in the softmax.
    """
    lengths = np.diff(offsets)
    bands = np.ceil(np.log2(lengths[active])).astype(np.int64)
    out = torch.zeros_like(query)
    with sdpa_kernel(SDPBackend.MATH):
        for band in np.unique(bands):
            members = active[bands == band]
            rows = torch.as_tensor(members, device=query.device)
            sizes = torch.as_tensor(lengths[members], device=query.device)
            starts = torch.as_tensor(offsets[members], device=query.device)
            positions = torch.arange(1 << int(band), device=query.device)
            valid = positions[None] < sizes[:, None]
            source = starts[:, None] + positions[None].minimum(sizes[:, None] - 1)
            result = F.scaled_dot_product_attention(
                query[rows].transpose(1, 2), key[source].transpose(1, 2), value[source].transpose(1, 2),
                attn_mask=valid[:, None, None, :], scale=scale,
            ).transpose(1, 2)
            out.index_copy_(0, rows, result)
    return out


class PeakGraft(nn.Module):
    """Read every peak into fixed latents, then add evidence within valid legacy memory slots.

    Inputs are the legacy memory/mask and precursor m/z per acquisition slot. The packed
    full batch carries peak m/z, intensity divided by its acquisition base peak, and
    acquisition slot in the same bag order as legacy memory. Bag offsets are host
    integers. The optional calibrated mark log-density ratio is an additive attention
    bias. No retained peak is removed by this module. Formula-only reads bypass it.

    The learned latents and residual route are independent of the old checkpoint.
    Only the final projection starts at zero. The memory extent, mask and covered
    values are therefore unchanged at step zero.
    """

    def __init__(self, config: WriterConfig, *, width: int = 128, heads: int = 4, latents: int = 32):
        super().__init__()
        if heads <= 0 or width % heads or width // heads < 2 or latents <= 0:
            raise ValueError("PeakGraft needs a positive latent count and head widths of at least two")
        self.spectra = config.spectra
        self.heads = heads
        self.head_width = width // heads
        # A power-of-two scale keeps the dedicated log-bias coefficient exactly one
        # after the internal dot-product scaling, including under bf16 autocast.
        self.peak_scale = 2.0 ** -(self.head_width.bit_length() // 2)
        key_width = width - heads
        self.mass = MassFeatures(config.mass_bands)
        self.peak = nn.Linear(4 * config.mass_bands + 2, width)
        self.acquisition = nn.Sequential(nn.LayerNorm(config.d), nn.Linear(config.d, width))
        self.formula = nn.Sequential(nn.LayerNorm(config.d), nn.Linear(config.d, width))
        self.latent = nn.Parameter(torch.empty(latents, width))
        nn.init.normal_(self.latent, std=width ** -0.5)
        self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, key_width))
        self.peak_kv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, key_width + width))
        self.mix = TransformerBlock(width, heads, ffn_mult=2, zero_init=False)
        self.slot_query = nn.Sequential(nn.LayerNorm(config.d), nn.Linear(config.d, width))
        self.latent_kv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width))
        self.output = nn.Linear(width, config.d, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, memory: torch.Tensor, mask: torch.Tensor, s_pmz: torch.Tensor, *,
                mz: torch.Tensor, intensity: torch.Tensor, bag_offsets: Sequence[int] | np.ndarray,
                scan_slot: torch.Tensor, mark_log_ratio: torch.Tensor | None = None,
                stable_read: bool = False
                ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(bag_offsets, torch.Tensor) and bag_offsets.device.type != "cpu":
            raise ValueError("PeakGraft bag_offsets must be on the host")
        offsets = np.asarray(bag_offsets, dtype=np.int64)
        batch, n_slots, _ = memory.shape
        if (offsets.shape != (batch + 1,) or offsets[0] != 0 or offsets[-1] != mz.numel()
                or (offsets[1:] < offsets[:-1]).any()):
            raise ValueError("PeakGraft offsets must partition peaks in memory-row order")
        if mz.ndim != 1 or intensity.shape != mz.shape or scan_slot.shape != mz.shape:
            raise ValueError("PeakGraft peak inputs must be aligned vectors")
        if mask.shape != memory.shape[:2] or s_pmz.shape != (batch, self.spectra):
            raise ValueError("PeakGraft acquisition and mask shape do not match memory")
        if mark_log_ratio is not None and mark_log_ratio.shape != mz.shape:
            raise ValueError("PeakGraft mark vector must align to peaks")
        if not mz.numel():
            return memory, mask

        lengths = np.diff(offsets)
        active = np.flatnonzero(lengths)
        device = memory.device
        ends = torch.as_tensor(offsets[1:], device=device)
        owner = torch.bucketize(torch.arange(mz.numel(), device=device), ends, right=True)
        scan = scan_slot.long()
        acquisition = self.acquisition(memory[:, 1:1 + self.spectra])
        loss = s_pmz[owner, scan].double() - mz.double()
        relative = intensity.float().log()
        mark = torch.zeros_like(relative) if mark_log_ratio is None else mark_log_ratio.float()
        features = torch.cat([self.mass(mz), self.mass(loss), relative[:, None], mark[:, None]], dim=-1)
        peak = self.peak(features) + acquisition[owner, scan]
        query = self.formula(memory[:, 0])[:, None] + self.latent[None].to(peak.dtype)

        content = self.head_width - 1
        query_heads = self.query(query).reshape(batch, -1, self.heads, content)
        # Reserve one key/query component for the exact additive mark bias.
        query_heads = F.pad(query_heads, (0, 1), value=1 / self.peak_scale)
        projected = self.peak_kv(peak)
        key, value = projected.split([self.heads * content, self.heads * self.head_width], dim=-1)
        key = key.reshape(-1, self.heads, content)
        key = torch.cat([key, mark[:, None, None].to(key.dtype).expand(-1, self.heads, 1)], dim=-1)
        value = value.reshape(-1, self.heads, self.head_width).contiguous()
        if stable_read:
            read = _read_buckets(query_heads, key, value, offsets, active, self.peak_scale)
            with sdpa_kernel(SDPBackend.MATH):
                latents = self.mix(query + read.flatten(2), None)
        else:
            read = _read_peaks(query_heads, key, value, offsets, active, self.peak_scale)
            latents = self.mix(query + read.flatten(2), None)

        # Each of the existing memory slots selects what it needs from the fixed latent bank.
        slot_query = self.slot_query(memory).view(batch, n_slots, self.heads, self.head_width).transpose(1, 2)
        latent_k, latent_v = self.latent_kv(latents).view(
            batch, -1, 2, self.heads, self.head_width
        ).permute(2, 0, 3, 1, 4)
        if stable_read:
            with sdpa_kernel(SDPBackend.MATH):
                readout = F.scaled_dot_product_attention(slot_query, latent_k, latent_v)
        else:
            readout = F.scaled_dot_product_attention(slot_query, latent_k, latent_v)
        residual = self.output(readout.transpose(1, 2).reshape(batch, n_slots, -1)).to(memory.dtype)
        used = mask & torch.as_tensor(lengths > 0, device=device)[:, None]
        return torch.where(used[..., None], memory + residual, memory), mask
