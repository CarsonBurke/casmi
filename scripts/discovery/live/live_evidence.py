from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention
from torch.overrides import TorchFunctionMode

CHECKPOINT = "f5341c45cfc62bba3d617cccec9095666a5356d610412d877f099055900806f0"
PRIOR = "559f7d9160a07d771af5a833d1dd674e4e4c82f330369947f314b238a2d05ae4"
PEAK_READERS = {
    "b33825973f97a579bbb963e4a301f05a9b84945a70b28017f89104e913614b73",
    "b97f0741df7993bdcb435537a463a2c8fc1c993e1344531c8bb67cffe7fc1a9c",
}
LOCATION = 4.76


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class GroupedCPUAttention(TorchFunctionMode):
    budget = 8 << 20

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if func is scaled_dot_product_attention and len(args) == 3:
            q, k, v = args
            mask = kw.get("attn_mask")
            if (
                q.ndim == 5
                and q.device.type == "cpu"
                and q.shape == k.shape == v.shape
                and mask is not None
                and mask.ndim == 5
                and mask.shape[1] == 1
                and kw.get("dropout_p", 0.0) == 0.0
            ):
                b, groups, heads, length, _ = q.shape
                step = max(1, self.budget // max(1, b * heads * length**2))
                if step < groups:
                    blocks = [
                        func(q[:, i : i + step], k[:, i : i + step], v[:, i : i + step], **kw)
                        for i in range(0, groups, step)
                    ]
                    return torch.cat(blocks, dim=1)
        return func(*args, **kw)


def _calibrated(bag):
    x = np.asarray(bag["cand_phys_feat"])
    valid = np.asarray(bag["cand_valid"])
    if (
        x.dtype != np.float32
        or x.ndim != 2
        or x.shape[1] != 16
        or valid.dtype != bool
        or valid.shape != (len(x),)
        or not np.isfinite(x[:, 8]).all()
        or not valid.any()
    ):
        raise ValueError("invalid v32 retrieval channel")
    out = x.copy(order="C")
    score = torch.from_numpy(out)[:, 8]
    mask = torch.from_numpy(valid.copy())
    weights = mask.float()
    avg = (score * weights).sum() / weights.sum()
    shifted = (score - avg + LOCATION).clamp(-5.0, 5.0)
    out[:, 8] = torch.where(mask, shifted, 0.0).numpy()
    return dict(bag, cand_phys_feat=out)


class AlignedEvidence:
    def __init__(self, ensemble):
        self._ensemble = ensemble
        self.cfg = cfg = ensemble.cfg
        shift = getattr(cfg, "s_ret_recenter_to", None)
        if (
            shift not in (None, LOCATION)
            or ensemble.metadata.get("s_ret_recenter_to") != LOCATION
            or ensemble.drop_phys_cols != tuple(range(8))
            or not ensemble.drop_ref_peak_feat
            or cfg.cand_phys_dim != 16
            or cfg.center_s_ret
            or not cfg.use_cand_phys_channel
        ):
            raise ValueError("different v32 evidence calibration")
        self._native = shift is not None

    @classmethod
    def load(cls, path, *, device="cpu"):
        from casmi.bayesian.v31_factorised_serve import PeakComparativeResidual, UnifiedEvidenceEnsemble

        if _sha(PeakComparativeResidual.forward.__code__.co_filename) not in PEAK_READERS:
            raise ValueError("different v32 peak reader")
        if _sha(path) != CHECKPOINT:
            raise ValueError("different v32 evidence checkpoint")
        return cls(UnifiedEvidenceEnsemble.load(path, device=device))

    def score_bag(self, bag, *, amp_dtype=None):
        x = bag if self._native else _calibrated(bag)
        if self._ensemble.device.type == "cpu":
            with GroupedCPUAttention():
                return self._ensemble.score_bag(x, amp_dtype=amp_dtype)
        return self._ensemble.score_bag(x, amp_dtype=amp_dtype)


def load_aligned_pair(*, evidence_path, prior_path, device="cpu"):
    from scripts.discovery.live_search import FACTORISED

    try:
        from casmi.bayesian.v31_factorised_serve import V32FactorisedParams
    except ModuleNotFoundError as exc:
        raise RuntimeError("Stage the frozen v32 producer modules alongside main") from exc
    if _sha(V32FactorisedParams.load.__code__.co_filename) != FACTORISED:
        raise ValueError("different v32 prior reader")
    if _sha(prior_path) != PRIOR:
        raise ValueError("different v32 prior checkpoint")
    params = V32FactorisedParams.load(prior_path, verify_sha256=True)
    if not params.is_v32:
        raise ValueError("missing v32 prior")
    return AlignedEvidence.load(evidence_path, device=device), params


def aligned_search(fps, *, key_of, evidence_path, prior_path, device="cpu", **assets):
    from scripts.discovery.live_search import V32Search

    if {"evidence_ensemble", "v32_params", "pin_ppm_cal", "ppm_sigma_floor"} & assets.keys():
        raise ValueError("cannot override the calibrated v32 search assets")
    evidence, params = load_aligned_pair(evidence_path=evidence_path, prior_path=prior_path, device=device)
    return V32Search.from_serving(
        fps,
        key_of=key_of,
        device=device,
        evidence_ensemble=evidence,
        v32_params=params,
        pin_ppm_cal=True,
        ppm_sigma_floor=2.0,
        **assets,
    )
