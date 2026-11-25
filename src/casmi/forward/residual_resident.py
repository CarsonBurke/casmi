"""Resident collation for disjoint bond-cut and residual formula supports."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import torch

from casmi import receipt
from casmi.e2s.gpumatch import SCALE, expand, match, segments
from casmi.forward.data import MATCH_ABS, MATCH_PPM, BatchShape
from casmi.forward.refit import signed
from casmi.forward.resident import ResidentCollator, _upload


@dataclass(frozen=True)
class ResidualShape(BatchShape):
    residual_width: int = 0

    def fields(self):
        fields = super().fields()
        s, e = self.spectra, self.peaks
        return fields | {
            "res_term": (np.int32, (s, self.residual_width)),
            "res_valid": (np.bool_, (s, self.residual_width)),
            "res_item": (np.int32, (e,)),
            "res_peak": (np.int32, (e,)),
            "res_dmz": (np.float32, (e,)),
            "res_mz": (np.float32, (e,)),
            "res_edge": (np.bool_, (e,)),
        }


@dataclass(frozen=True)
class Geometry:
    view_key: np.ndarray
    off: np.ndarray
    term: np.ndarray
    mz: np.ndarray
    terms: int
    binding: dict

    @classmethod
    def open(cls, root: Path, fit: Path, resident: Path, scans: int | None = None) -> Geometry:
        manifest = json.loads((root / "manifest.json").read_text())
        if (manifest["fit"] != receipt.file_digest(fit / "manifest.json") or
                manifest["resident"] != receipt.file_digest(resident / "manifest.json")):
            raise ValueError("the residual geometry addresses another fit/acquisition store")
        path = signed(root / "geometry.npz", manifest["geometry"])
        with np.load(path, allow_pickle=False) as arrays:
            views, off, term, mz = (arrays[name] for name in ("view", "off", "term", "mz"))
            if scans is not None:
                scan_view = arrays["scan_view"]
                if scan_view.shape != (scans,) or (scan_view < 0).any() or (scan_view >= len(off) - 1).any():
                    raise ValueError("invalid measured acquisition-to-geometry index")
        if (views.shape != (len(off) - 1, 2) or (views < 0).any() or (views[:, 1] >= 65536).any()
                or len(off) < 2 or off[0] != 0 or off[-1] != len(term) or len(term) != len(mz) or not len(term)
                or (np.diff(off) < 0).any() or (term < 0).any() or (term >= manifest["terms"]).any()
                or not np.isfinite(mz).all() or (mz <= 1).any() or (mz >= SCALE / 2).any()):
            raise ValueError("invalid residual geometry record layout")
        keys = (views[:, 0].astype(np.int64) << 16) | views[:, 1]
        if (np.diff(keys) <= 0).any() or np.setdiff1d(np.flatnonzero(mz[1:] < mz[:-1]) + 1, off).size:
            raise ValueError("residual geometry view keys or within-view ion masses are out of order")
        return cls(keys, off, term, mz, manifest["terms"], receipt.file_digest(root / "manifest.json"))

    def shape(self, base: BatchShape) -> ResidualShape:
        return ResidualShape(**asdict(base), residual_width=int(np.diff(self.off).max()))


class ResidualResident(ResidentCollator):
    def __init__(self, store, spectra, shape: ResidualShape, device, geometry: Geometry, *, window_capacity: int):
        super().__init__(store, spectra, shape, device, window_capacity=window_capacity)
        self.residual_width = shape.residual_width
        self.geometry = {k: _upload(getattr(geometry, k), self.device) for k in ("off", "term", "mz", "view_key")}

    def expand(self, descriptor: torch.Tensor):
        compact = self.compact(descriptor)
        batch, molecular = expand(compact, self.shape, native_order=True)
        edges, status = match(batch | molecular, self.shape.edges, window_capacity=self.window_capacity)
        term, mz, valid, missing = self.residual_items(descriptor, batch, molecular)
        residual, overflow = residual_edges(mz, valid, molecular["peak_mz"], batch["peak_spec"], self.shape.peaks)
        return batch | edges | residual | {"res_term": term, "res_valid": valid}, torch.stack(
            (status["edge_overflow"] + status["hit_overflow"] + overflow, missing.sum()))

    def residual_items(self, descriptor, batch, molecular):
        """Mass and term tensors before matching against the observed spectrum."""
        geom = self.geometry
        mol = descriptor[2:2 + self.shape.mols].long()[batch["spec_mol"].long()]
        key = (mol << 16) | batch["adduct_id"].long()
        views = geom["view_key"]
        view = torch.searchsorted(views, key).clamp(max=len(views) - 1)
        missing = batch["spec_valid"] & (views[view] != key)
        off = geom["off"]
        pos = torch.arange(self.residual_width, device=descriptor.device)
        index = off[view, None] + pos
        real = (index < off[view + 1, None]) & (batch["spec_valid"] & ~missing)[:, None]
        index = torch.where(real, index, 0)
        mz = geom["mz"][index]
        pmz = molecular["spec_pmz"]
        cap = pmz + torch.maximum(pmz * MATCH_PPM * 1e-6, torch.full_like(pmz, MATCH_ABS))
        valid = real & (mz <= cap[:, None])
        return geom["term"][index], mz, valid, missing


def residual_edges(mz: torch.Tensor, valid: torch.Tensor, observed: torch.Tensor, peak_spec: torch.Tensor,
                   capacity: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Find all physical peak matches with one sorted m/z interval lookup per peak."""
    seq = torch.arange(len(mz), device=mz.device, dtype=torch.float64) * SCALE
    source = (seq[:, None] + torch.where(valid, mz, SCALE / 2)).reshape(-1)
    query = seq[peak_spec.long()] + observed
    tol = torch.maximum(observed * MATCH_PPM * 1e-6, torch.full_like(observed, MATCH_ABS))
    lo = torch.searchsorted(source, query - tol)
    hi = torch.searchsorted(source, query + tol, right=True)
    length = torch.where(observed > 0, hi - lo, 0)
    peak, loc, real, _ = segments(length, capacity)
    index = torch.where(real, lo[peak] + loc, 0)
    return {"res_item": index.int(), "res_peak": peak.int(), "res_edge": real,
            "res_dmz": (observed[peak] - mz.reshape(-1)[index]).float(), "res_mz": observed[peak].float()}, (
                length.sum() > capacity).long()
