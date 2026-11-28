"""Device-resident inputs for SpecReader B: spectrum units, a graph pack, per-owner candidate pools.

Everything a step reads is on the device; a step gathers by index. Hard negatives are drawn per visit by
Gumbel-top-k over the reader's own last score for each pool entry (`memory`, refreshed whenever the entry is
scored), i.e. without replacement in proportion to exp(f + b): the model's current posterior over its pool.
Entries never scored take a fixed high priority, so the first pass explores the whole pool.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from casmi.specworld.specreader import decode_counts
from casmi.specworld.specreader_data import ANNOTATIONS, DECOYS, ELECTRON, MASSES, PEAKS, SLOTS

UNIT_FIELDS = ("mz", "intensity", "ann_index", "ann_err", "ann_count", "n_peaks", "ion", "charge", "high_res",
               "adduct", "slot_ce", "slot_scan")
MOL_BUCKETS = (63, 95, 127, 191, 255)
UNSEEN = 10.0
HINT_SCALE = 12.0  # unseen entries are explored near-first: log w = UNSEEN + HINT_SCALE * (WL similarity to truth)
_ION_MASSES = np.asarray(MASSES, np.float64)


def ion_mass(counts: torch.Tensor, charge: torch.Tensor) -> torch.Tensor:
    """m/z of ions with element `counts` (..., N_EL) and `charge` (...), exact in float64 and returned as float32.

    An element-wise sum, not a matmul: autocast runs matmuls in bf16, which rounds a 400 Da mass to 2 Da."""
    m = (counts.double() * torch.as_tensor(_ION_MASSES, device=counts.device)).sum(-1)
    return (m - charge.double() * ELECTRON).float()


def _t(a: np.ndarray, device) -> torch.Tensor:
    a = np.ascontiguousarray(a)
    if a.dtype == np.uint16:
        a = a.astype(np.int32)
    return torch.from_numpy(a).to(device)


class Units:
    """Spectrum units (U rows) on the device."""

    def __init__(self, root: Path, device, *, decoys: bool = False):
        load = {f: np.load(root / f"{f}.npy", mmap_mode="r") for f in UNIT_FIELDS}
        self.n = len(load["mz"])
        self.t = {f: _t(load[f], device) for f in UNIT_FIELDS if f != "slot_scan"}
        self.t["n_slots"] = _t((np.asarray(load["slot_scan"]) >= 0).sum(1).astype(np.int8), device)
        if decoys:
            for f in ("decoy_mz", "decoy_index", "decoy_kind"):
                self.t[f] = _t(np.load(root / f"{f}.npy", mmap_mode="r"), device)
        self.item = np.load(root / "item.npy")

    def gather(self, idx: torch.Tensor) -> dict:
        u = {k: v[idx] for k, v in self.t.items()}
        u["pmz"] = ion_mass(u["ion"], u["charge"])
        u["valid"] = torch.arange(PEAKS, device=idx.device) < u["n_peaks"][:, None]
        return u


def pretrain_view(u: dict, gen: torch.Generator | None = None) -> tuple[dict, torch.Tensor, dict]:
    """Append isomer decoy ions, hide intensity of a random share of annotated peaks and of every decoy.

    Decoys are ions another owner of the same ion formula shows and this owner lacks, so they are real fragment
    formulas (random lattice points are not: their H counts are implausible without any structure). Hidden tokens
    show only their top annotation at its exact mass (no error, no count), so a decoy is told from a real peak only
    through the structure and the visible peaks. Returns (view, masked, targets)."""
    b, p = u["mz"].shape
    dev = u["mz"].device
    rate = torch.rand(b, 1, device=dev, generator=gen) * .75 + .25
    annotated = u["valid"] & (u["ann_index"][..., 0] >= 0)
    hide = annotated & (torch.rand(b, p, device=dev, generator=gen) < rate)
    d_valid = (u["decoy_index"] >= 0) & (u["decoy_kind"] == 1)  # isomer decoys only: real fragment formulas
    counts_top = _exact_mass(u["ann_index"][..., 0], u["ion"], u["charge"])
    d_mass = _exact_mass(u["decoy_index"], u["ion"], u["charge"])
    mz = torch.cat([torch.where(hide, counts_top, u["mz"].float()), d_mass], 1)
    top_only = torch.cat([u["ann_index"][..., :1], torch.full_like(u["ann_index"][..., 1:], -1)], -1)
    ann = torch.where(hide[..., None], top_only, u["ann_index"])
    d_ann = torch.cat([u["decoy_index"][..., None], torch.full((b, DECOYS, ANNOTATIONS - 1), -1, device=dev,
                                                                dtype=u["ann_index"].dtype)], -1)
    view = dict(u)
    view["mz"] = mz
    view["ann_index"] = torch.cat([ann, d_ann], 1)
    view["ann_err"] = torch.cat([u["ann_err"].masked_fill(hide[..., None], 0),
                                 torch.zeros(b, DECOYS, ANNOTATIONS, device=dev, dtype=u["ann_err"].dtype)], 1)
    view["ann_count"] = torch.cat([u["ann_count"].masked_fill(hide, 0),
                                   torch.zeros(b, DECOYS, device=dev, dtype=u["ann_count"].dtype)], 1)
    view["intensity"] = torch.cat([u["intensity"], torch.zeros(b, DECOYS, SLOTS, device=dev,
                                                               dtype=u["intensity"].dtype)], 1)
    view["valid"] = torch.cat([u["valid"], d_valid], 1)
    masked = torch.cat([hide, d_valid], 1)
    target = {"present": torch.cat([hide.float(), torch.zeros(b, DECOYS, device=dev)], 1),
              "intensity": torch.cat([u["intensity"].float().sqrt(), torch.zeros(b, DECOYS, SLOTS, device=dev)], 1),
              "slot": (torch.arange(SLOTS, device=dev) < u["n_slots"][:, None].long())}
    return view, masked, target


def deployment_view(u: dict, single: float, blank: float, gen: torch.Generator | None = None) -> dict:
    """Resample training queries toward the deployment mix of acquisitions and collision-energy metadata.

    V4 units merge up to four acquisitions (7% have one) and carry CE in 90%; held W1 queries are single
    acquisitions half the time and lack CE in a quarter (NP500 41%, H1 all). With probability `single` a
    multi-acquisition unit keeps one random acquisition: its intensities and CE move to slot 0 (where native
    single units hold theirs), peaks absent from it drop out, and n_slots becomes 1. Independently, with
    probability `blank` every CE becomes NaN, the encoding of missing metadata."""
    b, p, slots = u["intensity"].shape
    dev = u["intensity"].device
    n = u["n_slots"].long()
    pick = (torch.rand(b, device=dev, generator=gen) * n).long().clamp_max(n - 1).clamp_min(0)
    one = (torch.rand(b, device=dev, generator=gen) < single) & (n > 1)
    kept = u["intensity"].gather(2, pick[:, None, None].expand(b, p, 1))
    first = torch.arange(slots, device=dev) == 0
    inten = torch.where(one[:, None, None], torch.where(first, kept, torch.zeros_like(kept)), u["intensity"])
    ce_kept = u["slot_ce"].gather(1, pick[:, None, None].expand(b, 1, 3))
    nan = torch.full_like(u["slot_ce"], math.nan)
    ce = torch.where(one[:, None, None], torch.where(first[:, None], ce_kept, nan), u["slot_ce"])
    off = torch.rand(b, device=dev, generator=gen) < blank
    ce = torch.where(off[:, None, None], nan, ce)
    view = dict(u)
    view["intensity"] = inten
    view["slot_ce"] = ce
    view["valid"] = u["valid"] & ~(one[:, None] & (kept[..., 0] <= 0))
    view["n_slots"] = torch.where(one, torch.ones_like(u["n_slots"]), u["n_slots"])
    return view


def _exact_mass(index: torch.Tensor, ion: torch.Tensor, charge: torch.Tensor) -> torch.Tensor:
    m = ion_mass(decode_counts(index, ion[:, None, :]), charge[:, None].expand(index.shape))
    return torch.where(index >= 0, m, torch.zeros_like(m))


class Graphs:
    """A graph pack (atoms, bonds) on the device."""

    def __init__(self, root: Path, device):
        self.atom_feat = _t(np.load(root / "atom_feat.npy"), device)
        self.bonds = _t(np.load(root / "bonds.npy").astype(np.int16), device)  # local atom ids (< 128)
        self.bond_feat = _t(np.load(root / "bond_feat.npy"), device)
        self.atom_off = _t(np.load(root / "atom_off.npy").astype(np.int64), device)
        self.bond_off = _t(np.load(root / "bond_off.npy").astype(np.int64), device)
        self.tokens = (np.diff(np.load(root / "atom_off.npy")) + np.diff(np.load(root / "bond_off.npy")))

    def gather(self, idx: torch.Tensor, length: int) -> dict:
        """Token tensors for pack rows `idx` (N,), -1 = empty lane, padded to `length` molecule tokens."""
        safe = idx.clamp_min(0)
        a0, b0 = self.atom_off[safe], self.bond_off[safe]
        na = (self.atom_off[safe + 1] - a0).masked_fill(idx < 0, 0)
        nb = (self.bond_off[safe + 1] - b0).masked_fill(idx < 0, 0)
        t = torch.arange(length, device=idx.device)
        is_atom = t < na[:, None]
        is_bond = (t >= na[:, None]) & (t < (na + nb)[:, None])
        valid = is_atom | is_bond
        ai = torch.where(is_atom, a0[:, None] + t, 0)
        bi = torch.where(is_bond, b0[:, None] + t - na[:, None], 0)
        atom_feat = self.atom_feat[ai]
        bond_feat = self.bond_feat[bi]
        ends = torch.where(is_bond[..., None], self.bonds[bi].long(), t[None, :, None].expand(len(idx), -1, 2))
        ends = torch.where(valid[..., None], ends, 0)
        end_el = self.atom_feat[(a0[:, None, None] + ends).clamp_max(len(self.atom_feat) - 1), 0]
        flat = torch.where(is_bond, ends[..., 0] * length + ends[..., 1], 0)
        flat_t = torch.where(is_bond, ends[..., 1] * length + ends[..., 0], 0)
        adj = torch.zeros(len(idx), length * length, dtype=torch.bool, device=idx.device)
        adj.scatter_(1, flat, True)
        adj.scatter_(1, flat_t, True)
        return {"atom_feat": atom_feat, "bond_feat": bond_feat, "is_bond": is_bond, "valid": valid,
                "ends": ends, "end_el": end_el, "adj": adj.view(len(idx), length, length)}


class Pools:
    """Per-owner candidate pools in CSR on the device, with the reader's score memory and frozen priors."""

    def __init__(self, owner_off: np.ndarray, pack: np.ndarray, source: np.ndarray, truth: np.ndarray, device,
                 width: int, hint: np.ndarray | None = None):
        self.off = _t(owner_off.astype(np.int64), device)
        self.pack = _t(pack.astype(np.int64), device)
        self.source = _t(source.astype(np.int8), device)
        self.truth = _t(truth.astype(np.int64), device)
        self.memory = torch.full((len(pack) + 1,), float("nan"), device=device)  # last slot: write sink
        self.prior = torch.zeros(len(pack), device=device)
        self.hint = _t(np.zeros(len(pack), np.float32) if hint is None else hint.astype(np.float32), device)
        self.truth_prior = torch.zeros(len(truth), device=device)
        self.width = width

    def entries(self, owners: torch.Tensor):
        j = torch.arange(self.width, device=owners.device)
        start = self.off[owners]
        n = (self.off[owners + 1] - start).clamp_max(self.width)
        live = j < n[:, None]
        return torch.where(live, start[:, None] + j, 0), live

    def mine(self, owners: torch.Tensor, k: int, gen: torch.Generator | None = None):
        """Priority sampling (Duffield et al.) of k entries per owner with weights w = exp(memory).

        Each live entry gets priority log w - log u (u uniform); the top k are kept and the (k+1)-th priority is the
        threshold tau. For any fixed weights, sum over kept j of exp(z_j) * max(1, tau / w_j) is an unbiased
        estimate of the pool's sum of exp(z), so adding `offset` = max(0, log tau - log w_j) to each kept logit
        makes the sampled softmax estimate the full-pool softmax rather than one tempered by the proposal (which
        would push f towards -b). Pools of at most k entries are taken whole with zero offsets.
        Returns entry ids (B, k) with -1 where the pool is short, and offsets (B, k)."""
        e, live = self.entries(owners)
        mem = self.memory[e]
        logw = torch.where(mem.isnan(), UNSEEN + HINT_SCALE * self.hint[e], mem)
        u = torch.rand(logw.shape, device=logw.device, generator=gen).clamp_min(1e-12)
        key = torch.where(live, logw - u.log(), torch.full_like(logw, -1e9))
        top = key.topk(k + 1, dim=1)
        kept = top.values[:, :k] > -1e8
        chosen = torch.where(kept, torch.gather(e, 1, top.indices[:, :k]), -1)
        tau = top.values[:, k:]
        sampled = tau > -1e8  # more than k live entries: the threshold exists
        w = torch.gather(logw, 1, top.indices[:, :k])
        offset = torch.where(sampled & kept, (tau - w).clamp_min(0), torch.zeros_like(w))
        return chosen, offset

    def remember(self, chosen: torch.Tensor, scores: torch.Tensor):
        """Store the latest f + b for drawn entries without a host sync (empty lanes write the sink)."""
        self.memory.index_copy_(0, torch.where(chosen >= 0, chosen, len(self.memory) - 1).view(-1),
                                scores.detach().float().reshape(-1))
