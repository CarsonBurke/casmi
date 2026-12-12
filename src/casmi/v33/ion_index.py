"""Transient indices over one packed Forward pass. No state crosses slates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from casmi.chem import ELECTRON
from casmi.e2s import gpumatch
from casmi.forward.data import ITEMS_V8, ITEMS_V10, LANE64_NL_MASS_DELTA, M_H

_STRIDE = 1.0e5  # Same double-precision spectrum keys as _match_absent_queries.


@dataclass(frozen=True)
class IonIndex:
    """Mass-sorted formula rows and the per-spectrum ion shifts.

    gpumatch.expand lays out formula rows in increasing (spectrum, neutral
    mass) order. Every ion lane is a constant shift of those rows within
    each spectrum. Invert the shift for a small set of queries and evaluate
    exact m/z only on the resulting windows and selected discovery ions.
    """

    mass: torch.Tensor
    charge: torch.Tensor
    carrier: torch.Tensor
    n_items: int

    def __post_init__(self) -> None:
        if self.n_items not in (ITEMS_V8, ITEMS_V10):
            raise ValueError(f"unsupported ion lane count {self.n_items}")

    def at(self, row: torch.Tensor, col: torch.Tensor, spec: torch.Tensor) -> torch.Tensor:
        """Bitwise gpumatch.item_table coordinates at the specified edges."""
        mass = self.mass[row]
        charge = self.charge[spec].double()
        dev = mass.device
        lane = col.clamp_max(ITEMS_V8 - 1)
        shift, loss, k = gpumatch.columns(dev)
        mz = gpumatch.item_mz(mass, charge, self.carrier[spec], shift[lane], loss[lane], k[lane])
        if self.n_items == ITEMS_V8:
            return mz
        delta = torch.as_tensor(LANE64_NL_MASS_DELTA, device=dev)
        neutral_loss = mass + delta[col] + torch.sign(charge) * M_H - charge * ELECTRON
        return torch.where(col < ITEMS_V8, mz, neutral_loss)

    @torch.no_grad()
    def match(
        self,
        valid: torch.Tensor,
        row_spec: torch.Tensor,
        inst: torch.Tensor,
        mz: torch.Tensor,
        *,
        tol_da: float,
        ppm_tol: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Match every valid ion in each inclusive tolerance window, in original edge order."""
        dev = self.mass.device
        if not inst.numel() or not self.mass.numel():
            empty = torch.empty(0, device=dev, dtype=torch.long)
            return empty, empty, empty

        carrier = self.carrier[:, None]
        charge = self.charge.double()[:, None]
        zeros = torch.zeros_like(charge)
        shifts = (
            gpumatch.item_mz_v10(zeros, charge, carrier, dev)
            if self.n_items == ITEMS_V10
            else gpumatch.item_mz(zeros, charge, carrier, *gpumatch.columns(dev))
        )
        keys = row_spec.double() * _STRIDE + self.mass
        inst = inst.to(device=dev, dtype=torch.long)
        mz = mz.to(device=dev, dtype=torch.float64)
        base = inst.double() * _STRIDE
        tol = torch.clamp(mz.abs() * (float(ppm_tol) * 1.0e-6), min=float(tol_da))
        q_lo = base + (mz - tol).clamp_min(0.0)
        q_hi = base + (mz + tol).clamp_max(_STRIDE - 1.0)

        # Coordinates and tolerances are binary64. Inverting the rounded
        # forward additions is only a *coarse* filter. Allow 32 ulps at the
        # spectrum-key scale (mass and shift magnitudes < one stride).
        # Use the same forward arithmetic and inclusive test below for every
        # candidate, including near-boundary ties and coincident ion lanes.
        guard = (base + _STRIDE) * (32 * torch.finfo(torch.float64).eps)
        move = shifts[inst]
        start = torch.searchsorted(keys, (q_lo - guard)[:, None] - move)
        end = torch.searchsorted(keys, (q_hi + guard)[:, None] - move, right=True)
        q, col = torch.nonzero(end > start, as_tuple=True)
        if not q.numel():
            return q, q, q
        lo = start[q, col]
        count = end[q, col] - lo
        which = torch.repeat_interleave(count)
        row = (lo + count - count.cumsum(0))[which] + torch.arange(which.numel(), device=dev)
        q, col = q[which], col[which]
        spec = row_spec[row].long()
        mass = self.at(row, col, spec)
        key = spec.double() * _STRIDE + mass
        keep = valid[row, col] & (spec == inst[q]) & (mass >= 0.0) & (mass < _STRIDE - 10.0)
        edge = torch.nonzero(keep & (key >= q_lo[q]) & (key <= q_hi[q]), as_tuple=True)[0]

        # Original ordering was by query then composite m/z with a stable
        # row-major tie break. Ordering matters for floating-point reductions.
        edge = edge[torch.argsort(row[edge] * self.n_items + col[edge], stable=True)]
        edge = edge[torch.argsort(key[edge], stable=True)]
        edge = edge[torch.argsort(q[edge], stable=True)]
        return q[edge], row[edge], col[edge]


def bin_sparse_ions(
    sparse: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    instances: np.ndarray,
    cand_valid: np.ndarray,
    width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate selected lane probabilities by candidate and bin in the original float64 order."""
    starts, ends, mz, probability = sparse
    candidates = np.flatnonzero(cand_valid & (instances >= 0) & (instances < starts.size))
    inst = instances[candidates]
    count = ends[inst] - starts[inst]
    which = np.repeat(np.arange(inst.size), count)
    positions = (ends[inst] - np.cumsum(count))[which] + np.arange(which.size)
    bins = np.round(mz[positions] / width).astype(np.int64)
    unique_ids, dest = np.unique(bins, return_inverse=True)
    values = np.zeros((instances.size, unique_ids.size), dtype=np.float64)
    np.add.at(values, (candidates[which], dest), probability[positions])
    np.clip(values, 0.0, 1.0, out=values)
    return unique_ids, values


def peak_edges(
    candidates: list[tuple[int, int, int, int]],
    info: list[dict],
    device: torch.device,
    *,
    observed_starts: np.ndarray | None = None,
    observed_counts: np.ndarray | None = None,
    sampled_slots: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, ...]]:
    """Join local scan instances to whole-slate peak columns on (bag, scan).

    Return one compact device index per subset. For observations the source
    is the packed peak slot. For absences it is the instance and m/z query.
    Both use the final grid coordinates as destination, including the
    observed column offset. The join preserves instance then peak order.

    With sampled_slots read the already scored full-shape outputs and write
    only sampled destinations. For absences the source then indexes the
    original flat query results, so even the unselected queries participate
    in the same ordered reductions as the independent serving reference.
    """
    observed = observed_starts is not None
    kind = "obs" if observed else "abs"
    width = max(x["n_" + kind] for x in info)
    scans = np.full((len(info), width), -1, dtype=np.int64)
    values = np.empty(scans.shape, dtype=np.int64 if observed else np.float64)
    for b, item in enumerate(info):
        n = item["n_" + kind]
        if n:
            scans[b, :n] = item[kind + "_scan_idx"]
            values[b, :n] = item["obs_local_pk" if observed else "abs_mz"]
    inst, bag, cand, scan = np.asarray(candidates, dtype=np.int64).reshape(-1, 4).T
    positions, col = np.nonzero(scans[bag] == scan[:, None])
    dest_bag = bag[positions]
    src = inst[positions]
    selected = values[dest_bag, col]
    if observed:
        src = observed_starts[src] + selected
    else:
        assert observed_counts is not None
        col += observed_counts[dest_bag]
    if sampled_slots is not None:
        slot = sampled_slots[dest_bag, cand[positions]]
        keep = np.flatnonzero(slot >= 0)
        fields = (src[keep] if observed else keep, dest_bag[keep], slot[keep], col[keep])
        indices = torch.from_numpy(np.stack(fields)).to(device, non_blocking=True)
        return indices[0], None, indices[1:].unbind() if keep.size else ()
    # The mass row is float64. Carry its original bytes alongside the four
    # integer coordinate rows to avoid a separate blocking upload.
    fields = (src, dest_bag, cand[positions], col)
    packed = fields if observed else (*fields, selected.view(np.int64))
    indices = torch.from_numpy(np.stack(packed)).to(device, non_blocking=True)
    mz = None if observed else indices[4].view(torch.float64)
    return indices[0], mz, indices[1:4].unbind() if positions.size else ()
