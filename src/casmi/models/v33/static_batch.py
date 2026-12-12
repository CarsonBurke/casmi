"""Coalesce host-side, non-differentiable judge inputs into two small uploads.

Candidate labels and formulae are needed before hybrid selection. Peak and
template columns are available only after slate-wide absence discovery.
Neither upload contains learned features, scores, or state from another bag.
"""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

import numpy as np
import torch

from casmi.v33.bilateral_packer import PEAK_STATIC_DIM, TMPL_PEAK_FEAT_DIM

if TYPE_CHECKING:
    from casmi.v33.async_pack import JointBatchInputs


class _HostFields:
    """Aligned typed views of a single zero-padded buffer on host and device."""

    def __init__(self, shapes: dict[str, tuple[type, tuple[int, ...]]]):
        nbytes = 0
        self.fields = {}
        for name, (dtype, shape) in shapes.items():
            start = (nbytes + 63) & -64
            nbytes = start + np.dtype(dtype).itemsize * prod(shape)
            self.fields[name] = (slice(start, nbytes), dtype, shape)
        self.storage = np.zeros(nbytes, dtype=np.uint8)
        self.host = {k: self.storage[span].view(d).reshape(s) for k, (span, d, s) in self.fields.items()}

    def upload(self, device: torch.device) -> dict[str, torch.Tensor]:
        storage = torch.from_numpy(self.storage).to(device, non_blocking=True)
        types = {np.float32: torch.float32, np.int64: torch.int64, np.bool_: torch.bool}
        return {k: storage[span].view(types[d]).view(shape) for k, (span, d, shape) in self.fields.items()}


def candidate_labels(inputs: JointBatchInputs, width: int, device: torch.device):
    batch = len(inputs.eff_bags)
    fields = _HostFields(
        {
            "target": (np.int64, (batch,)),
            "formula": (np.int64, (batch, width)),
            "valid": (np.bool_, (batch, width)),
        }
    )
    host = fields.host
    host["target"][:] = inputs.bag_targets
    for i, fids in enumerate(inputs.bag_fids):
        n = len(inputs.bag_cands[i])
        host["formula"][i, :n] = fids
        host["valid"][i, :n] = True
    data = fields.upload(device)
    f, valid = data["formula"], data["valid"]
    # Avoid quadratic host transfer and keep all padding out of rival groups.
    same = (f[:, :, None] == f[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    return data["target"], valid, same, torch.from_numpy(host["valid"])


def judge_inputs(
    inputs: JointBatchInputs,
    abs_infos: list[dict],
    candidates: int,
    peaks: int,
    jc,
    pc,
    device: torch.device,
    *,
    fresh: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, torch.Tensor]:
    """Pack metadata after discovery. Each cell retains its scan's own precursor."""
    batch = len(inputs.eff_bags)
    bp = (batch, peaks)
    shapes = {
        "peak_mz": (np.float32, bp),
        "peak_feat": (np.float32, (*bp, PEAK_STATIC_DIM)),
        "peak_w_safe": (np.float32, bp),
        "peak_adduct": (np.int64, bp),
        "peak_instrument": (np.int64, bp),
        "peak_ce_norm": (np.float32, bp),
        "peak_has_ce": (np.float32, bp),
        "peak_is_absent": (np.bool_, bp),
        "peak_scan_id": (np.int64, bp),
        "peak_scan_pmz": (np.float32, bp),
        "peak_valid": (np.bool_, bp),
        "precursor_survival": (np.float32, (batch,)),
    }
    if pc.cand_phys_dim > 4:
        shapes["extra_phys"] = (np.float32, (batch, candidates, pc.cand_phys_dim - 4))
    if any(b.ctx_feat is not None for b in inputs.eff_bags):
        shapes["ctx_feat"] = (np.float32, (batch, candidates, pc.ctx_dim))
    if any(t is not None for t in inputs.tmpl_packed):
        bm = (batch, int(jc.max_templates))
        bmt = (*bm, int(jc.max_tmpl_peaks))
        shapes.update(
            {
                "tmpl_peak_feat": (np.float32, (*bmt, TMPL_PEAK_FEAT_DIM)),
                "tmpl_sketch": (np.float32, (*bmt, pc.sketch_dim)),
                "tmpl_mz": (np.float32, bmt),
                "tmpl_dpmz": (np.float32, bm),
                "tmpl_pmz": (np.float32, bm),
                "tmpl_valid": (np.bool_, bmt),
            }
        )
    fields = _HostFields(shapes)
    host = fields.host
    for i, bag in enumerate(inputs.eff_bags):
        obs, absent = inputs.obs_infos[i], abs_infos[i]
        n = obs["n_obs"]
        end = n + absent["n_abs"]
        host["precursor_survival"][i] = obs["bag_precursor_survival"]
        host["peak_valid"][i, :end] = True
        host["peak_is_absent"][i, n:end] = True
        if n:
            host["peak_w_safe"][i, :n] = obs["obs_w_safe"]
        for lo, hi, prefix, info in ((0, n, "obs_", obs), (n, end, "abs_", absent)):
            if hi == lo:
                continue
            for name in ("mz", "feat", "adduct", "instrument", "ce_norm", "has_ce", "scan_pmz"):
                host["peak_" + name][i, lo:hi] = info[prefix + name]
            host["peak_scan_id"][i, lo:hi] = info[prefix + "scan_idx"]
        template = inputs.tmpl_packed[i]
        if template is not None:
            for name in ("tmpl_peak_feat", "tmpl_sketch", "tmpl_mz", "tmpl_dpmz", "tmpl_pmz", "tmpl_valid"):
                host[name][i] = template[name]

        k = len(inputs.bag_cands[i])
        if fresh is not None:
            host["extra_phys"][i, :k, :9], host["ctx_feat"][i, :k] = fresh[i]
            continue
        if pc.cand_phys_dim > 4 and bag.cand_phys_extra is not None:
            # Only mass and isotope errors share the inference observation
            # contract. C1 metadata belongs in the isolated context stream.
            src = np.asarray(bag.cand_phys_extra, dtype=np.float32)
            size = min(2, pc.cand_phys_dim - 4, src.shape[-1])
            host["extra_phys"][i, :k, :size] = src[:k, :size]
        if bag.ctx_feat is not None:
            src = np.asarray(bag.ctx_feat, dtype=np.float32)
            size = min(pc.ctx_dim, src.shape[-1])
            host["ctx_feat"][i, :k, :size] = src[:k, :size]
    if "ctx_feat" in host and fresh is None:
        # The pinned C1 scalars predate the acquisition-copy repair. Other
        # absent training channels are isorefine and alternate hypotheses.
        host["ctx_feat"][..., 12:19] = 0
        host["ctx_feat"][..., 23:24] = 0
    return fields.upload(device)
