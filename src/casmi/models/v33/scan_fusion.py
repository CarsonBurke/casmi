from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from scipy.optimize import nnls
from torch import nn

from casmi.models.retrieval.reflib_v2 import FRAG_MARGIN, TOL_DA, TOL_PPM

if TYPE_CHECKING:
    from casmi.models.e2s.kpack import PackedSpectra


def _bin_ids(mz: np.ndarray) -> np.ndarray:
    order = np.argsort(mz, kind="stable")
    masses = mz[order]
    anchor = 0
    right = np.maximum(TOL_DA, TOL_PPM * 1e-6 * masses) + masses
    joins = np.flatnonzero(masses[1:] <= right[:-1]) + 1
    separate = np.ones(len(masses), dtype=bool)
    for i in joins:
        if separate[i - 1]:
            anchor = i - 1
        if masses[i] <= right[anchor]:
            separate[i] = False
    ids = np.empty(len(masses), dtype=np.int64)
    ids[order] = np.cumsum(separate) - 1
    return ids


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    total = x.sum(axis=1, keepdims=True)
    return np.divide(x, total, out=np.zeros_like(x), where=total > 0)


def fit_mixture(sources: np.ndarray, target: np.ndarray) -> np.ndarray:
    if len(sources) == 1:
        norm = float(sources[0] @ sources[0])
        return np.array([float(sources[0] @ target) / norm if norm > 0 else 0.0])
    if not len(sources) or not target.any():
        return np.zeros(len(sources))
    return nnls(sources.T, target)[0]


@dataclass(frozen=True)
class ScanEvidence:
    full: np.ndarray
    fragments: np.ndarray
    fragment_fraction: np.ndarray
    ce: tuple[tuple[float, ...], ...]
    adduct: np.ndarray
    domain: np.ndarray
    precursor_mz: np.ndarray
    same_source: np.ndarray
    peak_bins: tuple[np.ndarray, ...]

    def parents(self, i: int) -> list[int]:
        return [
            j
            for j, cj in enumerate(self.ce)
            if self.same_source[i, j] and len(cj) == 1 and cj[0] in self.ce[i] and j != i
        ]

    def covered(self, i: int, parents: Sequence[int]) -> bool:
        return bool(self.ce[i]) and set(self.ce[i]).issubset(self.ce[j][0] for j in parents)


def scan_evidence(spectra: PackedSpectra, scan_ids: Sequence[int] | np.ndarray) -> ScanEvidence:
    ids = np.asarray(scan_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("scan_ids must be a vector of integer scan indices")
    ids = ids.astype(np.int64, copy=False)
    n = len(ids)
    if np.any((ids < 0) | (ids >= len(spectra.precursor_mz))):
        raise IndexError("scan ID outside packed spectra")
    pmz = spectra.precursor_mz[ids]
    adduct = spectra.adduct_id[ids]
    domain = spectra.domain_id[ids]
    ce = tuple(
        tuple(sorted(set(float(e) for e in row if np.isfinite(e) and e > 0))) for row in spectra.ce[ids]
    )
    valid = np.isfinite(pmz) & (pmz > 0) & spectra.kept[ids]
    starts, stops = spectra.off[ids], spectra.off[ids + 1]
    sizes = np.where(spectra.kept[ids], stops - starts, 0)
    row = np.repeat(np.arange(n), sizes)
    source = np.arange(row.size) + (starts - np.cumsum(sizes) + sizes)[row]
    mz = spectra.mz[source]
    w = spectra.w[source].astype(np.float64)
    keep = valid[row] & np.isfinite(mz) & (mz > 0) & np.isfinite(w) & (w > 0)
    row, mz, intensity = row[keep], mz[keep], np.square(w[keep])
    bins = _bin_ids(mz)
    width = int(bins.max(initial=-1)) + 1
    ix = row * width + bins
    full = np.bincount(ix, weights=intensity, minlength=n * width).astype(np.float64).reshape(n, width)
    below = mz < pmz[row] - FRAG_MARGIN
    frag = (
        np.bincount(ix[below], weights=intensity[below], minlength=n * width)
        .astype(np.float64)
        .reshape(n, width)
    )
    support = full.sum(axis=1)
    frac = np.divide(frag.sum(axis=1), support, out=np.zeros(n), where=support > 0)
    pmz = np.where(valid, pmz, 0.0)
    same = (
        (adduct[:, None] == adduct)
        & (domain[:, None] == domain)
        & (np.abs(pmz[:, None] - pmz) <= np.maximum(TOL_DA, TOL_PPM * 1e-6 * np.minimum(pmz[:, None], pmz)))
        & (support[:, None] > 0)
        & (support > 0)
    )
    bin_map = np.full(keep.shape, -1, dtype=np.int64)
    bin_map[keep] = bins
    offsets = np.r_[0, np.cumsum(sizes)]
    peak_bins = tuple(bin_map[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True))
    return ScanEvidence(
        _normalize_rows(full), _normalize_rows(frag), frac, ce, adduct, domain, pmz, same, peak_bins
    )


def select_scans(
    ev: ScanEvidence,
    cap: int,
    *,
    primary: int | None = None,
    visible: np.ndarray | None = None,
) -> np.ndarray:
    if cap < 1:
        raise ValueError("cap must be positive")
    valid = ev.same_source.diagonal()
    if primary is not None and (not 0 <= primary < len(valid) or not valid[primary]):
        raise ValueError("primary must be a valid scan")
    profiles = ev.full
    if visible is not None:
        if visible.shape != (profiles.shape[1],) or visible.dtype.kind != "b":
            raise ValueError("visible must be a boolean mask of aligned masses")
        profiles = _normalize_rows(profiles[:, visible])
    candidates: dict[tuple, int] = {}
    for i in np.flatnonzero(valid):
        key = (ev.adduct[i], ev.domain[i], ev.precursor_mz[i], ev.ce[i], profiles[i].tobytes())
        if i == primary or key not in candidates:
            candidates[key] = int(i)
    remaining = [candidates[key] for key in sorted(candidates)]
    selected: list[int] = []
    envelope = np.zeros_like(profiles)
    seen = np.zeros(len(profiles), dtype=bool)
    richness = np.count_nonzero(profiles, axis=1)
    while remaining and len(selected) < cap:
        shared = np.minimum(envelope, profiles).sum(axis=1)
        if not selected and primary is not None:
            pick = primary
        else:
            pick = max(
                remaining,
                key=lambda i: (
                    (1.0 if richness[i] else 0.0) - shared[i],
                    not seen[i],
                    richness[i],
                ),
            )
        selected.append(pick)
        remaining.remove(pick)
        source = ev.same_source[pick]
        seen |= source
        envelope[source] = np.maximum(envelope[source], profiles[pick])
    return np.asarray(selected, dtype=np.int64)


def select_packed_scans(
    spectra: PackedSpectra,
    scan_ids: list[np.ndarray],
    raw_mz: list[list[np.ndarray]],
    instrument_ids: list[np.ndarray],
    *,
    cap: int,
) -> tuple[PackedSpectra, list[np.ndarray], list[list[np.ndarray]], list[np.ndarray]]:
    if all(len(ids) <= cap for ids in scan_ids):
        return spectra, scan_ids, raw_mz, instrument_ids
    chosen, compact, raw, inst = [], [], [], []
    start = 0
    for ids, mz, instruments in zip(scan_ids, raw_mz, instrument_ids, strict=True):
        if not len(mz) == len(instruments) == len(ids):
            raise ValueError("misaligned scan metadata")
        local = (
            select_scans(scan_evidence(spectra, ids), cap, primary=0)
            if len(ids) > cap
            else np.arange(len(ids))
        )
        chosen.append(ids[local])
        compact.append(np.arange(start, start + len(local), dtype=np.int64))
        start += len(local)
        raw.append([mz[j] for j in local])
        inst.append(instruments[local])
    take = np.concatenate(chosen)
    sizes = spectra.off[take + 1] - spectra.off[take]
    off = np.r_[0, sizes.cumsum()]
    peaks = np.arange(off[-1]) + np.repeat(spectra.off[take] - off[:-1], sizes)
    reduced = replace(
        spectra,
        mz=spectra.mz[peaks],
        w=spectra.w[peaks],
        off=off,
        feat=None if spectra.feat is None else spectra.feat[peaks],
        adduct_id=spectra.adduct_id[take],
        lib_id=spectra.lib_id[take],
        domain_id=spectra.domain_id[take],
        ce=spectra.ce[take],
        precursor_mz=spectra.precursor_mz[take],
        charge=spectra.charge[take],
        carrier_mass=spectra.carrier_mass[take],
        carrier_h=spectra.carrier_h[take],
        kept=spectra.kept[take],
    )
    return reduced, compact, raw, inst


@dataclass(frozen=True)
class ScanPlan:
    weight: np.ndarray
    elasticity: np.ndarray
    features: np.ndarray
    peak_share: tuple[np.ndarray, ...]


def _classes(ev: ScanEvidence) -> dict[int, list[int]]:
    classes: dict[int, list[int]] = {}
    for i in np.flatnonzero(ev.same_source.diagonal()):
        for j, group in classes.items():
            if (
                ev.ce[i] == ev.ce[j]
                and np.array_equal(ev.same_source[i], ev.same_source[j])
                and np.array_equal(ev.full[i], ev.full[j])
            ):
                group.append(int(i))
                break
        else:
            classes[int(i)] = [int(i)]
    return classes


def build_scan_plan(ev: ScanEvidence) -> ScanPlan:
    classes = _classes(ev)
    n = len(ev.ce)
    weights = np.zeros(n)
    elasticity = np.zeros(n)
    features = np.zeros((n, 3))
    peak_share = tuple(np.zeros(b.size) for b in ev.peak_bins)
    for i, members in classes.items():
        p = ev.full[i]
        peers = [j for j in classes if ev.same_source[i, j] and ev.ce[j] == ev.ce[i]]
        share = np.ones_like(p)
        if ev.ce[i] and len(peers) > 1:
            profiles = ev.full[peers]
            total = profiles.sum(axis=0)
            np.divide(profiles.max(axis=0), total, out=share, where=total > 0)
        share /= len(members)
        residual = np.ones_like(p)
        if len(ev.ce[i]) > 1:
            parents = [j for j in ev.parents(i) if j in classes]
            if ev.covered(i, parents):
                x = ev.full[parents]
                pred = fit_mixture(x, p) @ x
                if pred.sum() > 0:
                    pred /= pred.sum()
                    np.divide(np.maximum(p - pred, 0), p, where=p > 0, out=residual)
        retained = share * residual
        effective = p * retained
        weights[members] = effective.sum()
        elasticity[members] = effective @ (1 - residual)
        features[members] = (1.0, ev.fragment_fraction[i], p @ residual)
        for j in members:
            bins = ev.peak_bins[j]
            valid = bins >= 0
            peak_share[j][valid] = retained[bins[valid]]
    return ScanPlan(weights, elasticity, features, peak_share)


def collate_scan_plans(plans: Sequence[ScanPlan], *, device: torch.device | str = "cpu") -> torch.Tensor:
    width = max((len(p.weight) for p in plans), default=0)
    out = np.zeros((len(plans), width, 5), dtype=np.float32)
    for b, p in enumerate(plans):
        rows = out[b, : len(p.weight)]
        rows[:, 0], rows[:, 1], rows[:, 2:] = p.weight, p.elasticity, p.features
    return torch.from_numpy(out).to(device)


@dataclass(frozen=True)
class ScanWeights:
    mean: torch.Tensor
    total: torch.Tensor

    def _coefficients(self, reduction: Literal["mean", "sum"]) -> torch.Tensor:
        if reduction == "sum":
            return self.total
        if reduction == "mean":
            return self.mean
        raise ValueError(f"unknown scan reduction {reduction!r}")

    def pool(self, values: torch.Tensor, *, reduction: Literal["mean", "sum"]) -> torch.Tensor:
        w = self._coefficients(reduction)
        if values.shape[:2] != w.shape:
            raise ValueError("expected [bags, scans, ...] aligned to the scan plans")
        w = w.view(*w.shape, *([1] * (values.ndim - 2)))
        return (w * torch.where(w > 0, values, 0.0)).sum(dim=1)

    def reduce_chunk(
        self,
        values: torch.Tensor,
        bag: torch.Tensor,
        candidate: torch.Tensor,
        scan: torch.Tensor,
        *,
        n_candidates: int,
        reduction: Literal["mean", "sum"],
    ) -> torch.Tensor:
        if not (values.ndim == 1 and values.shape == bag.shape == candidate.shape == scan.shape):
            raise ValueError("values and bag, candidate, scan coordinates must be aligned vectors")
        w = self._coefficients(reduction)[bag, scan]
        weighted = w * torch.where(w > 0, values.float(), 0.0)
        result = w.new_zeros((self.total.shape[0], n_candidates))
        result.view(-1).index_add_(0, bag * n_candidates + candidate, weighted)
        return result


class ScanFusion(nn.Module):
    def __init__(self, *, learnable: bool = False) -> None:
        super().__init__()
        self.tilt = nn.Parameter(torch.zeros(3)) if learnable else None

    def forward(self, plan: torch.Tensor) -> ScanWeights:
        if plan.ndim != 3 or plan.shape[-1] != 5:
            raise ValueError("expected collated scan plans of shape [bags, scans, 5]")
        total = plan[..., 0].float()
        if self.tilt is not None:
            t = (plan[..., 2:].float() * self.tilt).sum(dim=-1).tanh()
            total = total + plan[..., 1].float() * t
        denom = total.sum(dim=1, keepdim=True)
        return ScanWeights(total / torch.where(denom > 0, denom, 1.0), total)
