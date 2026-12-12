"""Stage fingerprints of the actual unmasked Rule 4 inference path.

No labels, checkpoint loading, attached state, or model calls. The hook is
only installed for an explicit audit and removed before returning to callers.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import is_dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from casmi.e2s.kpack import PackedSpectra


def _hash_value(h: Any, value: Any) -> None:
    """Length-framed, order-preserving hash. Never use pickle bytes or object-array pointers."""
    if is_dataclass(value):
        value = vars(value)
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Object arrays cannot be bound to a stable digest")
        h.update(b"A")
        _hash_value(h, (value.dtype.str, value.shape))
        h.update(np.ascontiguousarray(value).view(np.uint8))
    elif isinstance(value, Mapping):
        h.update(b"M" + len(value).to_bytes(8, "little"))
        for k in sorted(value):
            _hash_value(h, k)
            _hash_value(h, value[k])
    elif isinstance(value, (list, tuple)):
        h.update(b"L" + len(value).to_bytes(8, "little"))
        for item in value:
            _hash_value(h, item)
    else:
        if isinstance(value, np.generic):
            value = value.item()
        raw = json.dumps(value, allow_nan=False).encode()
        h.update(b"S" + len(raw).to_bytes(8, "little") + raw)


def _hash_packed_scans(h: Any, uid: str, scan_ids: np.ndarray, spectra: PackedSpectra) -> None:
    if not len(scan_ids) or np.any((scan_ids < 0) | (scan_ids >= len(spectra.kept))):
        raise ValueError(f"{uid}: missing or invalid scan")
    for sid in scan_ids:
        lo, hi = spectra.off[sid : sid + 2]
        _hash_value(
            h,
            {
                k: None if v is None else v[lo:hi] if k in ("mz", "w", "feat") else v[sid : sid + 1]
                for k, v in vars(spectra).items()
                if k != "off"
            },
        )


def fingerprint(*values) -> str:
    h = hashlib.sha256()
    for value in values:
        if isinstance(value, torch.Tensor):
            tensor = value.detach()
            # numpy lacks a native BF16 dtype. Keep the storage bits and dtype.
            _hash_value(h, str(tensor.dtype))
            value = (tensor.view(torch.int16) if tensor.dtype == torch.bfloat16 else tensor).cpu().numpy()
        _hash_value(h, value)
    return h.hexdigest()


def packed_inputs(bag, spectra, issued_keys):
    """Comparable even for the old panel, which has no Pass-1 provenance."""
    h = hashlib.sha256()
    _hash_packed_scans(h, bag.owner_id, bag.scan_ids, spectra)
    return {
        "packed_scans": h.hexdigest(),
        "raw_mz": fingerprint(bag.scan_raw_mz, bag.scan_instrument_ids, bag.scan_suppressed_mz),
        "issued_set": fingerprint(sorted(set(issued_keys))),
        "issued_slots": fingerprint(issued_keys),
        "templates": fingerprint(bag.templates),
        "static_physics": fingerprint(bag.cand_phys_extra),
        "static_context": fingerprint(bag.ctx_feat),
    }


def _drawings(candidates):
    return [(str(c["metric_key"]), str(c["smiles"])) for c in candidates]


def mask_digest(rows):
    # None (absence of the expected mask) differs from an explicit empty list.
    return fingerprint(None if rows is None else np.asarray(rows, dtype=np.int64))


def _template_digest(kw):
    """The compact packer omits the entire template block when no references survive."""
    axis = tuple(kw.get(k) for k in ("tmpl_valid", "tmpl_mz", "tmpl_pmz", "tmpl_dpmz"))
    if any(t is None for t in axis) and not all(t is None for t in axis):
        raise ValueError("Incomplete template axis in Rule 4 audit")
    return fingerprint(*axis)


class Rule4Trace:
    """Keep only small hashes. Snapshot base slots before any generator mutates them."""

    def __init__(self):
        self.assembly = {}
        self.model = {}
        self._base = {}

    def start(self, query, asm, forward_ll, seed_scores):
        uid = query.molecule_id
        if uid in self.assembly:
            raise ValueError(f"{uid}: repeated Rule 4 assembly")
        base = _drawings(asm["cands"])
        self._base[uid] = base
        self.assembly[uid] = {
            "query": fingerprint(query),
            "reference_rows": mask_digest(asm["reflib_exclude"]),
            "base_set": fingerprint(sorted(base)),
            "base_slots": fingerprint(base),
            "aux_seeds": fingerprint(asm["analog_seeds"], asm["spec2fp_brics_seeds"], asm["top_forms"]),
            "forward_ll": fingerprint(forward_ll),
            "seed_scores": fingerprint(seed_scores),
            "isorefine_seeds": fingerprint(None),
        }

    def isorefine(self, uid, formula, seeds):
        self.assembly[uid]["isorefine_seeds"] = fingerprint(formula, seeds)

    def complete(self, bag, candidates, meta, spectra):
        uid = bag.owner_id
        base = self._base.pop(uid)
        final = _drawings(candidates)
        if base != final[: len(base)]:
            raise ValueError(f"{uid}: Pass-2 changed a Pass-1 drawing or slot")
        added = final[len(base) :]
        self.assembly[uid].update(
            n_base=len(base),
            n_added=len(added),
            added_set=fingerprint(sorted(added)),
            added_slots=fingerprint(added),
            routes=fingerprint(meta["is_c3"], meta["c3_routes"]),
            **packed_inputs(bag, spectra, meta["issued_keys"]),
        )

    def receipt(self, roster, *, assembly_only):
        if (
            self._base
            or list(self.assembly) != list(roster)
            or list(self.model) != ([] if assembly_only else list(roster))
        ):
            raise ValueError("Incomplete or reordered Rule 4 trace")
        return {"assembly": self.assembly, "model": self.model}


@contextmanager
def trace_model(model, bags, uids, output):
    """Observe the real tensors entering and leaving Pairformer, one query per call.

    Training validation may do an extra cleared-prior pass. Only record the
    standard pass, and require that every candidate was scored in order.
    """
    if output is None:
        yield
        return

    index = 0

    def hook(_pf, _args, kw, result):
        nonlocal index
        if kw["clear_priors"]:
            return
        if index >= len(bags):
            raise ValueError("Unexpected extra Rule 4 forward")
        uid = uids[index]
        expected = len(bags[index].cand_mc_rows)
        index += 1
        valid = kw["cand_valid"]
        if uid in output or valid.shape != (1, expected) or not bool(valid.all()):
            raise ValueError(f"{uid}: Rule 4 requires a complete, unique single-bag forward")
        kind = valid.device.type
        cfg = model.joint_cfg
        ctx, phys = kw.get("ctx_feat"), kw["cand_phys_feat"]
        if getattr(cfg, "observations", None):
            from casmi.v33.observations import candidate_inputs

            inverse, context = candidate_inputs(bags[index - 1])
            if (
                ctx is None
                or not torch.equal(ctx[0], torch.from_numpy(context).to(ctx.device))
                or not torch.equal(phys[0, :, 4:13], torch.from_numpy(inverse).to(phys.device))
                or phys[..., 13:].any()
            ):
                raise ValueError(f"{uid}: changed fresh measurements at Pairformer input")
        elif (ctx is not None and (ctx[..., 12:19].any() or ctx[..., 23:24].any())) or phys[..., 6:].any():
            raise ValueError(f"{uid}: unexpected nonzero masked features at Pairformer input")
        axis = (cfg.absent_min_p_pred, cfg.absent_rank_mode, cfg.max_absent_peaks)
        if cfg.measured_first:
            # Record the policy even when this sparse query leaves both axes unchanged.
            axis += ("measured_first", cfg.peak_limits(_pf.cfg))
        output[uid] = {
            "precision": str(torch.get_autocast_dtype(kind)) if torch.is_autocast_enabled(kind) else "none",
            "fast_kernels": bool(cfg.fast_eval_kernels),
            "axis_policy": fingerprint(*axis),
            "effective_context": fingerprint(ctx),
            "effective_static_physics": fingerprint(phys[..., 4:]),
            "ll_fwd": fingerprint(kw["ll_fwd"]),
            "peak_axis": fingerprint(
                kw["peak_valid"], kw["peak_is_absent"], kw["peak_mz"], kw["peak_scan_id"]
            ),
            "peak_scan_pmz": fingerprint(kw["peak_scan_pmz"]),
            "template_axis": _template_digest(kw),
            "p_pred": fingerprint(kw["p_pred"]),
            "p_occ": fingerprint(result["p_occ"]),
            "ll_phys": fingerprint(result["ll_phys"]),
            "delta_ctx": fingerprint(result["delta_ctx"]),
            "ll_total": fingerprint(result["ll_total"]),
        }

    handle = model.pairformer.register_forward_hook(hook, with_kwargs=True)
    try:
        yield
        if index != len(bags):
            raise ValueError("Missing Rule 4 forward")
    finally:
        handle.remove()
