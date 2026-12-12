"""End-to-end Kaggle serving pipeline for ``JointForwardPairformerV33`` (v33-joint).

Replaces the detached v32 stack (Forward-v8 + PeakComparativeResidual E + V32FactorisedParams)
with a single unified ``JointForwardPairformerV33`` checkpoint:
  1. Stage-1 DB retrieval (``WholeDBRetriever`` + ``CuratedCatalogue`` + ``Spec2FP-v4`` +
     ``reflib_v2`` C1 inject & full 6-channel C1 features + Pass-1 ADM).
  2. Pass-1 ``Forward-v10`` scoring using ``joint_model.forward_model`` directly (zero stale
     Forward-v8 checkpoint) over an on-the-fly ``MolStore`` (``featurise.ensure`` for unseen
     SMILES, zero RDKit on cached rows) + compact ``PackedSpectra``.
  3. Pass-2 C3 generators (``move_regio``, ``Beam-2Step``, ``BRICS``, ``guided``) + ``IsoRefine``
     (outside ``max_candidates`` cap, skipping queries with ``s_c1 >= 0.98``), seeded by Pass-1
     Forward-v10 ``ll_fwd + log_p_iso + log_p_ppm``.
  4. Pure-similarity ``M=8`` template retrieval from ``reflib_v2`` + ``reflib_v2_v10_sketches``
     (mmap-backed ``q_unif`` sketches, ZERO ``eval_exclusions`` at serve; optional first-class
     ``reflib_exclude_fn`` for exact Rule-4 offline eval replay).
  5. Exact 12-dim ``cand_phys_extra`` (``log_p_ppm``, ``log_p_iso``, 6-dim Spec2FP bit agreement,
     ``s_ret``, ``c1_log_lr``, ``c1_sim_max``, ``c1_frag_max``) and 24-dim ``ctx_feat`` (DB priors,
     full C1 features, C3 route flags, precursor hyp prior, strict Rule-5 hard lock
     ``np_likeness == 0.0`` on all ``is_c3 == 1`` rows), matching ``build_joint_bags_from_slates.py``.
  6. Unified ``JointForwardPairformerV33`` ``eval()`` + ``torch.no_grad()`` scoring with
     ``identical_numerics=True``, OOM bisection, and T4-safe FP16/BF16 autocast.
  7. Atomic competition ``submission.csv`` output (``molecule_id,smiles``, 25 unique stereo-stripped
     canonical ``metric_key``s separated by ``;``).
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import resource
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import torch

from casmi.c3.analog_delta_m import AnalogSeed
from casmi.c3.brics_synthon import BRICSSynthonIndex
from casmi.chem import adduct_carrier, parse_adduct
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.peak_comparative import compute_spec2fp_bit_agreement
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
from casmi.forward.serve_scorer import (
    ServeScanRecord,
    _map_domain_name,
    normalize_adduct_alias,
)
from casmi.molstore import Heavy3CutMolStore, MolStore, mol_cache
from casmi.physics.precursor_iso_ppm import measure_bag_precursor_isotopes
from casmi.retrieval.precursor_hypotheses import (
    PrecursorHypConfig,
    generate_precursor_hypotheses,
    tag_declared_candidate,
)
from casmi.retrieval.reflib_v2 import Reflib, search_references
from casmi.retrieval.spec2fp_window import QuerySpec2FPEncoding, Spec2FPv4WindowScorer
from casmi.spectra import MAX_CE_VALUES, AdductVocab
from casmi.structure import featurise
from casmi.v32.c3 import (
    DEFAULT_GUIDED_MAX_CANDIDATES,
    DEFAULT_GUIDED_PPM_TOL,
    DEFAULT_GUIDED_TOP_K_PER_DELTA,
    DEFAULT_GUIDED_TOP_REFS,
    compute_bag_iso_ppm_scores,
    generate_adm_candidates_for_bag,
    run_pass2_c3_for_bag,
    select_isorefine_blind_seeds,
)
from casmi.v32.input import (
    CleanQueryBag,
    bag_iso_scans,
    bag_to_serve_scans,
    cached_metric_key_fn,
    guarantee_unique_top_k,
)
from casmi.v32.retrieval import (
    DEFAULT_SPEC2FP_BRICS_DM_DA,
    DEFAULT_SPEC2FP_BRICS_K,
    DEFAULT_SPEC2FP_OP_K,
    DEFAULT_SPEC2FP_OP_MASS_TOL_DA,
    CuratedCatalogue,
    DualSourceAnalogStore,
    WholeDBRetriever,
    bag_to_reflib_scans,
    estimate_batch_ppm_offset,
    pack_fp2048,
    recalibrate_mass,
)
from casmi.v33.bilateral_packer import DEFAULT_N_TEMPLATES, DEFAULT_SKETCH_DIM, TemplateSpectrum
from casmi.v33.bilateral_pairformer import BilateralPairformerConfig
from casmi.v33.forward_scoring import ReflibV10SketchStore, retrieve_top_templates_pure_sim
from casmi.v33.isorefine_policy import IsoRefineReplay
from casmi.v33.joint_forward_pairformer import (
    JointBagSpec,
    JointForwardPairformerConfig,
    JointForwardPairformerV33,
    pack_mol_scan_instances,
    score_bag_candidates_differentiable,
)
from casmi.v33.pass1_io import visit_pass1_chunks
from casmi.v33.precursor_policy import is_alternative
from casmi.v33.rule4_trace import Rule4Trace, _hash_packed_scans, _hash_value, trace_model
from casmi.v33.validation_gates import checkpoint_gate_failures

if TYPE_CHECKING:
    from casmi.v33.writer_union import WriterOffers

logger = logging.getLogger(__name__)

DEFAULT_STAGE_DEADLINE_S: float = 7.5 * 3600.0
CAND_PHYS_EXTRA_DIM: int = 12
CTX_DIM_V33: int = 24

# Exact 22-adduct vocabulary shared by SpectrumStore, Forward-v10, and build_joint_bags_from_slates.py.
CANONICAL_ADDUCT_VOCAB: tuple[str, ...] = (
    "[M+2Na-H]+",
    "[M+C2H4N]+",
    "[M+C2H4O2-H]-",
    "[M+CH2O2-H]-",
    "[M+CH5O]+",
    "[M+Cl]-",
    "[M+H]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Na]+",
    "[M-2H2O+H]+",
    "[M-2H]-",
    "[M-C3H6NO2]-",
    "[M-CH3]-",
    "[M-H2N]+",
    "[M-H2O+H]+",
    "[M-H2O-H]-",
    "[M-H2O]+",
    "[M-H5O3]+",
    "[M-H]-",
    "[M]+",
    "[M]-",
)


# ---------------------------------------------------------------------------
# Helpers: AMP Policy, Memory/VRAM Telemetry, Checkpoint Loading
# ---------------------------------------------------------------------------


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    try:
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _clear_cuda_cache_safe() -> None:
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _safe_score(val: float) -> float:
    f = float(val)
    return f if math.isfinite(f) else float("-inf")


def _strip_compiled_prefix(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    stripped = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    if len(stripped) != len(sd):
        raise ValueError("Checkpoint contains duplicate compiled and uncompiled parameter names")
    return stripped


def _clean_dataclass_dict(raw: Mapping[str, Any], cls: type) -> dict[str, Any]:
    valid = {f.name for f in fields(cls)}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k not in valid:
            continue
        if k in ("prior_clear_col_indices", "adducts") and isinstance(v, list):
            v = tuple(v)
        out[k] = v
    return out


def _cuda_supports_native_bf16(device: torch.device) -> bool:
    """S9 T4-safe check: True ONLY when hardware natively supports BF16 (SM >= 8.0, never emulated on T4)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        try:
            major, _ = torch.cuda.get_device_capability(device)
            return major >= 8
        except Exception:
            return False
    except Exception:
        return False


def resolve_serve_amp_dtype(name: str | None, device: torch.device) -> torch.dtype | None:
    """Resolve CLI ``--amp-dtype`` with S9 T4 safety (auto -> bf16 on SM>=8, fp16 on T4, None on CPU)."""
    s = (name or "auto").strip().lower()
    if device.type != "cuda":
        return None
    if s in {"none", "fp32", "float32"}:
        return None
    if s == "auto":
        return torch.bfloat16 if _cuda_supports_native_bf16(device) else torch.float16
    if s in {"fp16", "float16"}:
        return torch.float16
    if s in {"bf16", "bfloat16"}:
        if _cuda_supports_native_bf16(device):
            return torch.bfloat16
        logger.warning("Requested bf16 on non-BF16 GPU (e.g. T4 SM75); downgrading to fp16 for hardware safety.")
        return torch.float16
    raise ValueError(f"Unsupported amp_dtype={name!r}; expected auto|none|fp32|fp16|bf16")


def load_joint_v33_checkpoint(
    ckpt_path: Path | str,
    *,
    device: torch.device | str,
    prefer_ema: bool = True,
    min_k_total: int = 640,
    fast_eval_kernels: bool = True,
) -> tuple[JointForwardPairformerV33, tuple[str, ...], dict[str, Any]]:
    """Load a trained ``JointForwardPairformerV33`` checkpoint in ``eval()`` mode."""
    p = Path(ckpt_path)
    dev = torch.device(device)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(ck, Mapping):
        raise ValueError(f"Joint checkpoint {p} must be a dict")
    if "forward_cfg" not in ck or "pairformer_cfg" not in ck or "joint_cfg" not in ck:
        raise ValueError(f"Joint checkpoint {p} must contain 'forward_cfg', 'pairformer_cfg', and 'joint_cfg'")

    fwd_cfg = PhysicsV5Config(**_clean_dataclass_dict(ck["forward_cfg"], PhysicsV5Config))
    pf_cfg = BilateralPairformerConfig(**_clean_dataclass_dict(ck["pairformer_cfg"], BilateralPairformerConfig))
    j_dict = _clean_dataclass_dict(ck["joint_cfg"], JointForwardPairformerConfig)
    j_dict["k_total"] = max(int(j_dict.get("k_total", 128)), int(min_k_total))
    # Matched training pins the scoring arithmetic through deployment.
    # Older checkpoints keep the requested serving backend.
    j_dict["fast_eval_kernels"] = bool(fast_eval_kernels) and not j_dict.get("matched_k_grad_replay", False)
    j_cfg = JointForwardPairformerConfig(**j_dict)
    from casmi.v33.observations import checkpoint as observation_checkpoint

    observed = observation_checkpoint(ck)

    fwd_model = ForwardPhysicsV5(fwd_cfg)
    model = JointForwardPairformerV33(fwd_model, pf_cfg, j_cfg)

    used_ema = bool(prefer_ema and ck.get("ema_model_state_dict") is not None)
    sd = ck["ema_model_state_dict"] if used_ema else ck.get("model_state_dict")
    if sd is None:
        raise ValueError(f"Joint checkpoint {p} missing both 'ema_model_state_dict' and 'model_state_dict'")
    model.load_state_dict(_strip_compiled_prefix(sd), strict=True)
    model = model.to(dev).eval()

    forward_ads = tuple(fwd_cfg.adducts or ())
    adducts = tuple(ck.get("adducts") or forward_ads or CANONICAL_ADDUCT_VOCAB)
    if forward_ads and adducts != forward_ads:
        raise ValueError("Joint checkpoint and Forward disagree on adduct index order")
    if (not all(isinstance(a, str) and a for a in adducts) or len(set(adducts)) != len(adducts)
            or len(adducts) > min(fwd_cfg.n_adducts, pf_cfg.n_adducts)):
        raise ValueError("Adduct vocabulary is ambiguous or exceeds the checkpoint embeddings")
    # Development can still inspect failed epochs. Staging enforces this verdict.
    failures = checkpoint_gate_failures(ck)
    meta = {
        "ckpt_path": str(p),
        "used_ema": used_ema,
        "epoch": ck.get("epoch"),
        "step": ck.get("step"),
        **({"gates_passed": not failures, "failed_gates": failures} if failures is not None else {}),
        "effective_k_total": int(j_cfg.k_total),
        "n_adducts": len(adducts),
        "cand_phys_dim": int(pf_cfg.cand_phys_dim),
        "ctx_dim": int(pf_cfg.ctx_dim),
        "frag_post_dim": int(j_cfg.frag_post_dim),
        "max_scans_per_bag": int(j_cfg.max_scans_per_bag),
        "max_templates": int(j_cfg.max_templates),
        "sketch_dim": int(pf_cfg.sketch_dim),
    }
    if observed:
        meta["observations"] = observed
    if j_cfg.matched_k_grad_replay:
        meta.update(matched_k_grad_replay=True, fast_eval_kernels=False)
    return model, adducts, meta


def build_joint_v33_from_forward_ckpt(
    forward_ckpt_path: Path | str,
    *,
    device: torch.device | str,
    min_k_total: int = 640,
    seed: int = 20261211,
    fast_eval_kernels: bool = True,
) -> tuple[JointForwardPairformerV33, tuple[str, ...], dict[str, Any]]:
    """Construct a freshly initialized ``JointForwardPairformerV33`` loaded from a Forward-v10 checkpoint.

    Useful for E2E pipeline / VRAM / latency / Rule-4 parity verification before a trained joint
    checkpoint is exported.
    """
    import json as _json

    p = Path(forward_ckpt_path)
    dev = torch.device(device)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(ck, Mapping):
        raise ValueError(f"Forward checkpoint {p} must be a dict")
    raw_cfg: dict[str, Any] = {}
    sib = p.parent / "config.json"
    if sib.is_file():
        raw_cfg = _json.loads(sib.read_text(encoding="utf-8"))
    if isinstance(ck.get("config"), Mapping):
        merged = dict(raw_cfg)
        merged.update(ck["config"])
        if isinstance(raw_cfg.get("model"), Mapping) and isinstance(ck["config"].get("model"), Mapping):
            m = dict(raw_cfg["model"])
            m.update(ck["config"]["model"])
            merged["model"] = m
        raw_cfg = merged
    model_cfg = dict(raw_cfg.get("model", raw_cfg))
    adducts = tuple(str(a) for a in (raw_cfg.get("adducts") or model_cfg.get("adducts") or CANONICAL_ADDUCT_VOCAB))
    if "adducts" in model_cfg and isinstance(model_cfg["adducts"], list):
        model_cfg["adducts"] = tuple(str(a) for a in model_cfg["adducts"])
    if adducts and "n_adducts" not in model_cfg:
        model_cfg["n_adducts"] = len(adducts)
    fwd_cfg = PhysicsV5Config(**_clean_dataclass_dict(model_cfg, PhysicsV5Config))
    fwd_model = ForwardPhysicsV5(fwd_cfg)
    sd = None
    for key in ("weights", "ema_model_state_dict", "ema", "model_state_dict", "model", "state_dict"):
        cand_sd = ck.get(key)
        if isinstance(cand_sd, Mapping) and cand_sd:
            sd = cand_sd
            break
    if sd is None:
        raise ValueError(f"Forward checkpoint {p} missing weights")
    fwd_model.load_state_dict(_strip_compiled_prefix(sd), strict=True)

    torch.manual_seed(int(seed))
    pf_cfg = BilateralPairformerConfig(
        d_model=128,
        n_layers=4,
        n_heads=4,
        d_ff=256,
        dropout=0.0,
        frag_post_dim=32,
        cand_phys_dim=16,
        ctx_dim=CTX_DIM_V33,
        context_mode="dual_stream",
        use_absent_peaks=True,
        use_template_track=True,
        use_candidate_axis=True,
    )
    j_cfg = JointForwardPairformerConfig(
        k_total=max(128, int(min_k_total)),
        k_grad=0,
        frag_post_dim=32,
        identical_numerics=True,
        fast_eval_kernels=bool(fast_eval_kernels),
    )
    model = JointForwardPairformerV33(fwd_model, pf_cfg, j_cfg).to(dev).eval()
    meta = {
        "ckpt_path": str(p),
        "init_from_forward_only": True,
        "used_ema": True,
        "effective_k_total": int(j_cfg.k_total),
        "n_adducts": len(adducts),
        "cand_phys_dim": int(pf_cfg.cand_phys_dim),
        "ctx_dim": int(pf_cfg.ctx_dim),
        "frag_post_dim": int(j_cfg.frag_post_dim),
        "max_scans_per_bag": int(j_cfg.max_scans_per_bag),
        "max_templates": int(j_cfg.max_templates),
        "sketch_dim": int(pf_cfg.sketch_dim),
    }
    return model, adducts, meta


# ---------------------------------------------------------------------------
# Exact Feature & Spectrum Packers (100% Parity with build_joint_bags_from_slates.py)
# ---------------------------------------------------------------------------


def _cand_col_f32(cands: Sequence[Mapping[str, Any]], key: str, default: float = 0.0) -> np.ndarray:
    out = np.empty(len(cands), dtype=np.float32)
    d = float(default)
    for i, c in enumerate(cands):
        v = c.get(key)
        if v is None:
            out[i] = d
        else:
            try:
                fv = float(v)
                out[i] = fv if math.isfinite(fv) else d
            except (TypeError, ValueError):
                out[i] = d
    return out


def build_ctx_feat_24_from_cands(cands: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Build exact 24-dim ``ctx_feat`` matching ``build_joint_bags_from_slates.build_ctx_feat_24`` + Rule-5 lock."""
    n = len(cands)
    ctx = np.zeros((n, CTX_DIM_V33), dtype=np.float32)
    if n == 0:
        return ctx

    is_c3 = (_cand_col_f32(cands, "is_c3", 0.0) > 0.5).astype(np.float32)
    is_db = 1.0 - is_c3

    ctx[:, 0] = is_c3
    # Rule-5 hard lock: np_likeness MUST be identically 0.0 on all generated (is_c3 == 1) rows!
    ctx[:, 1] = np.where(is_c3 > 0.5, 0.0, _cand_col_f32(cands, "np_likeness", 0.0))

    in_coco = _cand_col_f32(cands, "in_coconut", 0.0)
    in_lot = _cand_col_f32(cands, "in_lotus", 0.0)
    has_np_any = any("in_coconut_or_lotus" in c for c in cands)
    in_np_any = _cand_col_f32(cands, "in_coconut_or_lotus", 0.0) if has_np_any else np.maximum(in_coco, in_lot)
    ctx[:, 2] = is_db * np.clip(in_coco, 0.0, 1.0)
    ctx[:, 3] = is_db * np.clip(in_lot, 0.0, 1.0)
    ctx[:, 4] = is_db * np.clip(in_np_any, 0.0, 1.0)
    ctx[:, 5] = is_db * np.log1p(np.maximum(_cand_col_f32(cands, "n_curated_dbs", 0.0), 0.0))

    has_in_pc = any("in_pubchem" in c for c in cands)
    in_pc = _cand_col_f32(cands, "in_pubchem", 1.0) if has_in_pc else is_db
    ctx[:, 6] = is_db * np.clip(in_pc, 0.0, 1.0)

    def _log1p_col(log_key: str, raw_key: str) -> np.ndarray:
        if any(log_key in c for c in cands):
            return _cand_col_f32(cands, log_key, 0.0)
        return np.log1p(np.maximum(_cand_col_f32(cands, raw_key, 0.0), 0.0))

    ctx[:, 7] = is_db * _log1p_col("log1p_pc_lit", "pc_lit")
    ctx[:, 8] = is_db * _log1p_col("log1p_synonyms", "synonyms")
    ctx[:, 9] = is_db * _log1p_col("log1p_n_cids", "n_cids")
    ctx[:, 10] = is_db * _log1p_col("log1p_organism_count", "organism_count")
    ctx[:, 11] = is_db * _log1p_col("log1p_patents", "patents")

    c1_sim = np.array(
        [
            float(c["c1_sim_max"])
            if (c.get("c1_sim_max") is not None and math.isfinite(float(c["c1_sim_max"])))
            else (float(c["s_c1"]) if (c.get("s_c1") is not None and math.isfinite(float(c["s_c1"]))) else 0.0)
            for c in cands
        ],
        dtype=np.float32,
    )
    c1_nm = np.array(
        [
            float(c["c1_n_matched"])
            if (c.get("c1_n_matched") is not None and math.isfinite(float(c["c1_n_matched"])))
            else (
                float(c["c1_n_matched_peaks"])
                if (c.get("c1_n_matched_peaks") is not None and math.isfinite(float(c["c1_n_matched_peaks"])))
                else 0.0
            )
            for c in cands
        ],
        dtype=np.float32,
    )
    ctx[:, 12] = np.clip(c1_sim, 0.0, 1.0)
    ctx[:, 13] = np.clip(_cand_col_f32(cands, "c1_frag_max", 0.0), 0.0, 1.0)
    ctx[:, 14] = np.log1p(np.maximum(c1_nm, 0.0)) / 4.0
    ctx[:, 15] = np.clip(_cand_col_f32(cands, "c1_log_lr", 0.0), -10.0, 20.0)
    ctx[:, 16] = np.log1p(np.maximum(_cand_col_f32(cands, "c1_lib_n", 0.0), 0.0)) / 4.0
    ctx[:, 17] = np.log1p(np.maximum(_cand_col_f32(cands, "c1_isomer_density", 0.0), 0.0)) / 4.0

    ctx[:, 18] = is_c3 * np.clip(_cand_col_f32(cands, "in_isorefine", 0.0), 0.0, 1.0)
    ctx[:, 19] = is_c3 * np.clip(_cand_col_f32(cands, "in_analog_delta_m", 0.0), 0.0, 1.0)
    ctx[:, 20] = is_c3 * np.clip(_cand_col_f32(cands, "in_brics", 0.0), 0.0, 1.0)
    other_c3 = (
        np.maximum(_cand_col_f32(cands, "in_move_regio", 0.0), 0.0)
        + np.maximum(_cand_col_f32(cands, "in_beam2step", 0.0), 0.0)
        + np.maximum(_cand_col_f32(cands, "in_guided", 0.0), 0.0)
    )
    ctx[:, 21] = is_c3 * np.log1p(other_c3)
    ctx[:, 22] = is_c3 * np.clip(_cand_col_f32(cands, "c3_seed_sim", 0.0), 0.0, 1.0)

    is_alt = _cand_col_f32(cands, "is_alt_precursor_hyp", 0.0)
    if any("hyp_log_prior" in c for c in cands):
        hp = np.clip(_cand_col_f32(cands, "hyp_log_prior", 0.0), -10.0, 0.0)
        ctx[:, 23] = np.where(np.abs(hp) > 1e-6, hp, -is_alt)
    else:
        ctx[:, 23] = -np.clip(is_alt, 0.0, 1.0)

    # Defensive Rule-5 hard lock
    ctx[is_c3 > 0.5, 1] = 0.0
    return np.nan_to_num(ctx, nan=0.0, posinf=0.0, neginf=0.0)


def build_cand_phys_extra_12_from_cands(
    cands: Sequence[Mapping[str, Any]],
    *,
    log_p_ppm: np.ndarray | None = None,
    log_p_iso: np.ndarray | None = None,
    s2fp_prob: np.ndarray | None = None,
    cand_fp_u8: np.ndarray | None = None,
) -> np.ndarray:
    """Build exact 12-dim ``cand_phys_extra`` matching ``build_joint_bags_from_slates.build_cand_phys_extra_12``."""
    n = len(cands)
    out = np.zeros((n, CAND_PHYS_EXTRA_DIM), dtype=np.float32)
    if n == 0:
        return out
    ppm_arr = (
        np.asarray(log_p_ppm, dtype=np.float32).reshape(n)
        if (log_p_ppm is not None and len(log_p_ppm) == n)
        else _cand_col_f32(cands, "log_p_ppm", 0.0)
    )
    iso_arr = (
        np.asarray(log_p_iso, dtype=np.float32).reshape(n)
        if (log_p_iso is not None and len(log_p_iso) == n)
        else _cand_col_f32(cands, "log_p_iso", 0.0)
    )
    out[:, 0] = np.clip(np.nan_to_num(ppm_arr, nan=0.0, posinf=5.0, neginf=-20.0), -20.0, 5.0)
    out[:, 1] = np.clip(np.nan_to_num(iso_arr, nan=0.0, posinf=5.0, neginf=-20.0), -20.0, 5.0)
    if s2fp_prob is not None and cand_fp_u8 is not None and cand_fp_u8.shape == (n, 256):
        cand_bits = np.unpackbits(cand_fp_u8, axis=-1, bitorder="big").astype(np.float32)
        out[:, 2:8] = compute_spec2fp_bit_agreement(s2fp_prob, cand_bits)
    out[:, 8] = _cand_col_f32(cands, "s_ret", 0.0)
    out[:, 9] = _cand_col_f32(cands, "c1_log_lr", 0.0)
    c1_sim = np.array(
        [
            float(c["c1_sim_max"])
            if (c.get("c1_sim_max") is not None and math.isfinite(float(c["c1_sim_max"])))
            else (float(c["s_c1"]) if (c.get("s_c1") is not None and math.isfinite(float(c["s_c1"]))) else 0.0)
            for c in cands
        ],
        dtype=np.float32,
    )
    out[:, 10] = np.clip(c1_sim, 0.0, 1.0)
    out[:, 11] = np.clip(_cand_col_f32(cands, "c1_frag_max", 0.0), 0.0, 1.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _cand_fp_u8_for_bag(
    cands: Sequence[Mapping[str, Any]],
    retriever: WholeDBRetriever | None,
) -> np.ndarray | None:
    """Gather ``(C, 256) uint8`` Morgan2 fingerprints with ZERO RDKit for indexed DB rows."""
    n = len(cands)
    if n == 0:
        return None
    out = np.zeros((n, 256), dtype=np.uint8)
    fp_u64 = getattr(retriever, "fp_u64", None) if retriever is not None else None
    n_fp = int(fp_u64.shape[0]) if fp_u64 is not None else 0

    need_pos: list[int] = []
    need_smis: list[str] = []
    db_pos: list[int] = []
    db_rows: list[int] = []
    for i, c in enumerate(cands):
        if "_writer_fp" in c:
            out[i] = c["_writer_fp"]
            continue
        r_abs = c.get("_isomer_row")
        if fp_u64 is not None and r_abs is not None and 0 <= int(r_abs) < n_fp:
            db_pos.append(i)
            db_rows.append(int(r_abs))
        else:
            smi = str(c.get("smiles") or "").strip()
            if smi:
                need_pos.append(i)
                need_smis.append(smi)

    if db_rows and fp_u64 is not None:
        arr_u64 = np.ascontiguousarray(fp_u64[np.asarray(db_rows, dtype=np.int64)], dtype=np.uint64)
        out[np.asarray(db_pos, dtype=np.int64)] = arr_u64.view(np.uint8).reshape(len(db_rows), 256)
    if need_smis:
        pack_u64, _ = pack_fp2048(need_smis)
        out[np.asarray(need_pos, dtype=np.int64)] = np.ascontiguousarray(pack_u64, dtype=np.uint64).view(np.uint8).reshape(
            len(need_smis), 256
        )
    return out


class ServeSpectraPacker:
    """Packs ``ServeScanRecord``s into ``PackedSpectra`` bit-identically to ``CompactSpectraAccumulator``."""

    def __init__(
        self,
        adduct_vocab: Sequence[str] = CANONICAL_ADDUCT_VOCAB,
        *,
        max_peaks: int = 128,
        power: float = 0.5,
        scan_selection: str | None = None,
    ) -> None:
        if scan_selection is not None and (scan_selection != "coverage-v1" or max_peaks != 128 or power != 0.5):
            raise ValueError("coverage-v1 requires 128 peaks and square-root intensity weights")
        self.scan_selection = scan_selection
        self.adduct_vocab = tuple(str(a) for a in adduct_vocab)
        self.ad = AdductVocab(list(self.adduct_vocab))
        self.max_peaks = int(max_peaks)
        self.power = float(power)

        self._carrier_h_tbl = np.zeros(len(self.ad.names), dtype=np.int64)
        self._carrier_key_to_aid: dict[tuple[int, tuple[tuple[str, int], ...]], int] = {}
        for i, nm in enumerate(self.ad.names):
            _, carrier = adduct_carrier(nm)
            self._carrier_h_tbl[i] = int(carrier.get("H", 0)) if carrier else 0
            ckey = (
                int(self.ad.charge[i]),
                tuple(sorted((k, int(v)) for k, v in (carrier or {}).items() if int(v) != 0)),
            )
            self._carrier_key_to_aid.setdefault(ckey, i)
        self._pos_fallback = self.ad.index.get("[M+H]+", 0)
        self._neg_fallback = self.ad.index.get("[M-H]-", self._pos_fallback)

    def resolve_adduct_id(self, raw_adduct: str) -> int:
        norm_ad = normalize_adduct_alias(raw_adduct)
        aid = self.ad.index.get(norm_ad)
        if aid is not None:
            return int(aid)
        try:
            parsed = parse_adduct(norm_ad)
            if parsed is not None:
                _, carrier = adduct_carrier(norm_ad)
                ckey = (
                    int(parsed.charge),
                    tuple(sorted((k, int(v)) for k, v in (carrier or {}).items() if int(v) != 0)),
                )
                aid = self._carrier_key_to_aid.get(ckey)
                if aid is not None:
                    return int(aid)
        except Exception:
            pass
        is_neg = norm_ad.endswith("-") or str(raw_adduct or "").strip().endswith("-")
        return int(self._neg_fallback if is_neg else self._pos_fallback)

    def pack_chunk(
        self,
        scans_per_bag: Sequence[Sequence[ServeScanRecord]],
        *,
        max_scans_per_bag: int = 4,
    ) -> tuple[PackedSpectra, list[np.ndarray], list[list[np.ndarray]], list[np.ndarray]]:
        """Pack one chunk of bags into a compact ``PackedSpectra`` + per-bag scan metadata."""
        mzs: list[np.ndarray] = []
        ws: list[np.ndarray] = []
        lens: list[int] = []
        adduct_ids: list[int] = []
        lib_ids: list[int] = []
        domain_ids: list[int] = []
        ces: list[np.ndarray] = []
        pmzs: list[float] = []
        charges: list[int] = []
        cmasses: list[float] = []
        chs: list[int] = []

        bag_sids: list[np.ndarray] = []
        bag_raw_mzs: list[list[np.ndarray]] = []
        bag_inst_ids: list[np.ndarray] = []

        cap_s = max(1, int(max_scans_per_bag))
        for recs in scans_per_bag:
            sids_b: list[int] = []
            rmz_b: list[np.ndarray] = []
            inst_b: list[int] = []
            for rec in recs:
                if len(sids_b) >= cap_s and self.scan_selection is None:
                    break
                mz_raw = np.asarray(rec.mz, dtype=np.float64)
                it_raw = np.asarray(rec.intensity, dtype=np.float32)
                if mz_raw.size == 0 or mz_raw.shape != it_raw.shape:
                    continue
                if rec.precursor_mz is None or not math.isfinite(float(rec.precursor_mz)) or float(rec.precursor_mz) <= 0.0:
                    continue
                pmz_val = float(rec.precursor_mz)
                ok_p = np.isfinite(mz_raw) & np.isfinite(it_raw) & (it_raw > 0.0) & (mz_raw > 0.0) & (mz_raw <= pmz_val + 2.0)
                if not np.any(ok_p):
                    continue
                mz_p = mz_raw[ok_p]
                it_p = it_raw[ok_p]
                if mz_p.size > self.max_peaks:
                    top = np.argpartition(-it_p, self.max_peaks)[: self.max_peaks]
                    mz_p = mz_p[top]
                    it_p = it_p[top]
                if mz_p.size > 1 and np.any(np.diff(mz_p) < 0.0):
                    ord_p = np.argsort(mz_p, kind="mergesort")
                    mz_p = mz_p[ord_p]
                    it_p = it_p[ord_p]
                w64 = it_p.astype(np.float64) ** self.power
                w_sum = float(w64.sum())
                if not math.isfinite(w_sum) or w_sum <= 0.0:
                    continue
                w32 = (w64 / w_sum).astype(np.float32)

                aid = self.resolve_adduct_id(str(rec.adduct))
                dom = _map_domain_name(rec.domain)
                ce_row = np.full((MAX_CE_VALUES,), np.nan, dtype=np.float32)
                ce_arr = np.asarray(rec.ce, dtype=np.float32).reshape(-1)
                if ce_arr.size > 0:
                    fin = ce_arr[np.isfinite(ce_arr) & (ce_arr > 0.0)]
                    if fin.size > 0:
                        k_ce = min(MAX_CE_VALUES, int(fin.size))
                        ce_row[:k_ce] = fin[:k_ce]

                sid = len(lens)
                mzs.append(mz_p)
                ws.append(w32)
                lens.append(int(mz_p.size))
                adduct_ids.append(aid)
                lib_ids.append(0)
                domain_ids.append(dom)
                ces.append(ce_row)
                pmzs.append(pmz_val)
                charges.append(int(self.ad.charge[aid]))
                cmasses.append(float(self.ad.carrier_mass[aid]))
                chs.append(int(self._carrier_h_tbl[aid]))

                sids_b.append(sid)
                rmz_b.append(mz_raw.astype(np.float32))
                inst_b.append(dom)

            bag_sids.append(np.asarray(sids_b, dtype=np.int64))
            bag_raw_mzs.append(rmz_b)
            bag_inst_ids.append(np.asarray(inst_b, dtype=np.int64))

        n = len(lens)
        if n == 0:
            packed = PackedSpectra(
                mz=np.zeros(0, dtype=np.float64),
                w=np.zeros(0, dtype=np.float32),
                off=np.zeros(1, dtype=np.int64),
                feat=None,
                adduct_id=np.zeros(0, dtype=np.int64),
                lib_id=np.zeros(0, dtype=np.int64),
                domain_id=np.zeros(0, dtype=np.int64),
                ce=np.zeros((0, MAX_CE_VALUES), dtype=np.float32),
                precursor_mz=np.zeros(0, dtype=np.float64),
                charge=np.zeros(0, dtype=np.int64),
                carrier_mass=np.zeros(0, dtype=np.float64),
                carrier_h=np.zeros(0, dtype=np.int64),
                kept=np.zeros(0, dtype=np.bool_),
            )
        else:
            lens_arr = np.asarray(lens, dtype=np.int64)
            packed = PackedSpectra(
                mz=np.concatenate(mzs).astype(np.float64),
                w=np.concatenate(ws).astype(np.float32),
                off=np.concatenate(([0], np.cumsum(lens_arr))).astype(np.int64),
                feat=None,
                adduct_id=np.asarray(adduct_ids, dtype=np.int64),
                lib_id=np.asarray(lib_ids, dtype=np.int64),
                domain_id=np.asarray(domain_ids, dtype=np.int64),
                ce=np.stack(ces, axis=0).astype(np.float32),
                precursor_mz=np.asarray(pmzs, dtype=np.float64),
                charge=np.asarray(charges, dtype=np.int64),
                carrier_mass=np.asarray(cmasses, dtype=np.float64),
                carrier_h=np.asarray(chs, dtype=np.int64),
                kept=np.ones(n, dtype=np.bool_),
            )
        if self.scan_selection is not None:
            from casmi.v33.scan_fusion import select_packed_scans

            return select_packed_scans(packed, bag_sids, bag_raw_mzs, bag_inst_ids, cap=cap_s)
        return packed, bag_sids, bag_raw_mzs, bag_inst_ids


def training_cache_binding(store: MolStore) -> dict[str, str]:
    """Bind append-only row identities and the full graph/fragment feature recipe.

    The first immutable index part fixes the row space, including across
    retries that added rows. The overlay digest includes the featuriser,
    selection algorithm, fragment limits and base layout.
    """
    overlay = getattr(store, "_overlay", None)
    if overlay is None or store.root is None:
        raise ValueError("Training export requires the generation-bound persistent heavy overlay")
    overlay.check(store)
    return {
        "root": str(store.root.resolve(strict=True)),
        "generation": overlay.generation,
        "heavy_3cut_v1": overlay.digest.hex(),
    }


class ServeMolCache:
    """On-the-fly ``MolStore`` backed by ``GraphRecordCache`` (zero RDKit on already-cached SMILES)."""

    def __init__(
        self,
        store_root: Path | None = None,
        *,
        workers: int = 4,
        use_heavy_3cut: bool = True,
        training_export: bool = False,
    ) -> None:
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        if store_root is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="casmi_v33_molstore_")
            root = Path(self._tmp_dir.name)
            self.cache = mol_cache(root)
        else:
            p = Path(store_root)
            self.cache = mol_cache(p)
        self.workers = max(1, int(workers))
        self.use_heavy_3cut = bool(use_heavy_3cut)
        self.training_export = training_export
        self.smi_to_row: dict[str, int] = {}
        self._ms: MolStore | None = None
        self._ms_len: int = -1

    def ensure_smiles(self, smiles: Sequence[str]) -> float:
        """Featurize any unseen SMILES into the backing ``GraphRecordCache`` and refresh ``MolStore``."""
        unseen = sorted({str(s).strip() for s in smiles if s and str(s).strip() not in self.smi_to_row})
        if not unseen:
            return 0.0
        t0 = time.perf_counter()
        idxs = np.asarray(
            featurise.ensure(pl.Series("smiles", unseen, dtype=pl.String), {"molstore": self.cache}, workers=self.workers)[
                "molstore"
            ],
            dtype=np.int64,
        )
        for s, idx in zip(unseen, idxs.tolist(), strict=True):
            self.smi_to_row[s] = int(idx)
        # Invalidate mmap view so newly committed rows are visible immediately.
        self._release_view()
        return time.perf_counter() - t0

    def _release_view(self) -> None:
        # The group-size cache points back to its MolStore. Break that cycle
        # before replacing a heavy view so its upgraded fragment LRU can die.
        if self._ms is not None and hasattr(self._ms, "_v33_group_size_cache"):
            del self._ms._v33_group_size_cache
        self._ms = None

    def view(self) -> MolStore:
        cur_n = len(self.cache)
        if self._ms is None or self._ms_len != cur_n:
            if self.training_export:
                self._ms = Heavy3CutMolStore(self.cache, persistent=True)
            else:
                self._ms = Heavy3CutMolStore(self.cache) if self.use_heavy_3cut else MolStore(self.cache)
            self._ms_len = cur_n
        return self._ms

    def close(self) -> None:
        self._release_view()
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None


# ---------------------------------------------------------------------------
# Stage-1 Assembly (with Full 6-Channel C1 Features & Optional Eval Exclusions)
# ---------------------------------------------------------------------------


def _assemble_v33_stage1(
    bag: CleanQueryBag,
    *,
    curated: CuratedCatalogue,
    retriever: WholeDBRetriever | None,
    reflib: Any = None,
    analog_store: DualSourceAnalogStore | None = None,
    spec2fp_scorer: Spec2FPv4WindowScorer | None = None,
    spec2fp_enc: QuerySpec2FPEncoding | None = None,
    mk_fn: Any,
    ppm_tol: float = 20.0,
    ppm_offset: float = 0.0,
    sigma_ppm: float = 2.0,
    max_db_candidates: int = 256,
    max_candidates: int = 608,
    curated_missing_min_cap: int = 16,
    c3_max_candidates: int = 48,
    use_c3_analog_delta_m: bool = True,
    precursor_hyp_cfg: PrecursorHypConfig | None = None,
    dynamic_k: bool = True,
    dynamic_k_max: int = 384,
    prepare_templates: bool = False,
    reflib_exclude_fn: Callable[[CleanQueryBag, Sequence[Any]], np.ndarray | None] | None = None,
) -> dict[str, Any]:
    """Assemble Stage-1 DB + Curated-Missing + Reflib-v2 C1 (all 6 fields) + Pass-1 ADM."""
    t0 = time.perf_counter()
    iso_scans = bag_iso_scans(bag)
    iso_obs = measure_bag_precursor_isotopes(iso_scans) if iso_scans else None
    hyp_cfg = precursor_hyp_cfg if precursor_hyp_cfg is not None else PrecursorHypConfig(enable_alt_hypotheses=True)
    hyps = generate_precursor_hypotheses(
        neutral_mass=bag.neutral_mass,
        precursor_mz=bag.precursor_mz,
        adduct=bag.adduct,
        neutral_mass_clusters=bag.neutral_mass_clusters if bag.neutral_mass_clusters else (),
        cfg=hyp_cfg,
    )

    reflib_scans = bag_to_reflib_scans(bag) if reflib is not None else []
    reflib_exclude: np.ndarray | None = None
    if reflib is not None and reflib_scans and reflib_exclude_fn is not None:
        reflib_exclude = reflib_exclude_fn(bag, reflib_scans)
        if reflib_exclude is None:
            raise ValueError(f"Missing replay exclusion rows for {bag.molecule_id}")

    t_c1_start = time.perf_counter()
    reflib_refs: list[dict[str, Any]] = []
    template_matches = None
    nb_fp_u64: np.ndarray | None = None
    nb_fp_pop: np.ndarray | None = None
    nb_sims: np.ndarray | None = None
    analog_seeds: list[tuple[str, float]] = []

    if reflib is not None and reflib_scans:
        if prepare_templates and type(reflib) is Reflib:
            reflib_refs, template_matches = search_references(reflib, reflib_scans, R=8, exclude=reflib_exclude)
        else:
            reflib_refs = list(reflib.refs(reflib_scans, R=8, exclude=reflib_exclude))
        if reflib_refs:
            mols = [int(r["mol"]) for r in reflib_refs]
            sims = np.array([float(r["sim"]) for r in reflib_refs], dtype=np.float64)
            fp_u8 = np.ascontiguousarray(reflib.mol_fp_u8[mols], dtype=np.uint8)
            nb_fp_u64 = np.ascontiguousarray(fp_u8.view(np.uint64).reshape(len(mols), 32))
            nb_fp_pop = np.asarray(reflib.mol_fp_pop[mols], dtype=np.int32)
            nb_sims = sims
            seen_s: set[str] = set()
            for r in reflib_refs:
                smi = str(reflib.smiles(int(r["mol"])) or "")
                if smi and smi not in seen_s:
                    seen_s.add(smi)
                    analog_seeds.append((smi, float(r["sim"])))
    elif analog_store is not None:
        pub_hits, e180_hits = analog_store.query_balanced_analogs(bag)
        all_hits = [*pub_hits, *e180_hits]
        if all_hits:
            idxs = [int(i) for i, _ in all_hits]
            nb_fp_u64 = np.asarray(analog_store.ref_fp_u64[idxs], dtype=np.uint64)
            nb_fp_pop = np.asarray(analog_store.ref_fp_pop[idxs], dtype=np.int32)
            nb_sims = np.array([float(s) for _, s in all_hits], dtype=np.float64)
            seen_s = set()
            for i, s in sorted(all_hits, key=lambda t: (-t[1], t[0])):
                smi = analog_store.ref_smiles[i] if i < len(analog_store.ref_smiles) else ""
                if smi and smi not in seen_s:
                    seen_s.add(smi)
                    analog_seeds.append((smi, float(s)))
    reflib_c1_s = time.perf_counter() - t_c1_start

    # Whole-DB Stage-1 retrieval
    cands: list[dict[str, Any]] = []
    seen_mk: set[str] = set()
    top_forms: list[str] = []

    if retriever is not None and bag.neutral_mass is not None:
        db_rows = retriever.retrieve(
            bag,
            curated=curated,
            ppm_tol=ppm_tol,
            ppm_offset=ppm_offset,
            sigma_ppm=sigma_ppm,
            max_db_candidates=max_db_candidates,
            nb_fp_u64=nb_fp_u64,
            nb_fp_pop=nb_fp_pop,
            nb_sims=nb_sims,
            iso_obs=iso_obs,
            top_formulas_out=top_forms,
            spec2fp_scorer=spec2fp_scorer,
            spec2fp_enc=spec2fp_enc,
            mk_fn=mk_fn,
            dynamic_k=dynamic_k,
            dynamic_k_max=dynamic_k_max,
            precursor_hyp_cfg=hyp_cfg,
        )
        for row in db_rows:
            smi = str(row.get("smiles") or "").strip()
            if not smi:
                continue
            mk_true = (mk_fn(smi) or row.get("metric_key") or "")[:14]
            if not mk_true or mk_true in seen_mk:
                continue
            row["metric_key"] = mk_true
            seen_mk.add(mk_true)
            cands.append(row)

    # Curated-missing injection
    if bag.neutral_mass is not None and curated.missing_masses.size > 0:
        miss_all: list[dict[str, Any]] = []
        for h in hyps:
            if h.is_alt and h.hyp_type not in {"radical_M", "na_h_swap"}:
                continue
            sub_m = curated.query_missing_by_mass(h.neutral_mass, ppm_tol=ppm_tol, ppm_offset=ppm_offset)
            for mr in sub_m:
                if h.is_alt:
                    mr["precursor_hyp_type"] = h.hyp_type
                    mr["is_alt_precursor_hyp"] = 1
                    mr["hyp_adduct"] = h.adduct
                    mr["hyp_neutral_mass"] = float(h.neutral_mass)
                    mr["hyp_log_prior"] = float(h.log_prior)
                else:
                    tag_declared_candidate(mr, adduct=bag.adduct, neutral_mass=h.neutral_mass)
                miss_all.append(mr)
        if miss_all:
            if spec2fp_scorer is not None and spec2fp_enc is not None:
                m_fp, _ = pack_fp2048([str(r["smiles"]) for r in miss_all])
                m_sret = spec2fp_scorer.score_fp_u64(spec2fp_enc, m_fp)
                for r, sr in zip(miss_all, m_sret.tolist(), strict=True):
                    r["s_ret"] = float(sr)
                miss_all.sort(key=lambda r: (-float(r.get("s_ret") or -1e9), -float(r.get("n_curated_dbs") or 0.0)))
            cap_miss = max(int(curated_missing_min_cap), max(0, int(max_candidates) - len(cands)))
            added_miss = 0
            for mr in miss_all:
                if added_miss >= cap_miss:
                    break
                smi = str(mr.get("smiles") or "").strip()
                if not smi:
                    continue
                mk_true = (mk_fn(smi) or mr.get("metric_key") or "")[:14]
                if not mk_true or mk_true in seen_mk:
                    continue
                mr["metric_key"] = mk_true
                seen_mk.add(mk_true)
                if getattr(retriever, "a1_context", None):
                    # Unknown membership supplies no positive evidence.
                    mr.setdefault("in_pubchem", 0.0)
                cands.append(mr)
                added_miss += 1

    # Reflib-v2 C1 injection + ALL 6 C1 features (including c1_lib_n & c1_isomer_density!)
    t_c1_feat = time.perf_counter()
    c1_max_sim = 0.0
    if reflib is not None and reflib_scans and hyps:
        hyp_pairs = [(h.hyp_type, float(h.neutral_mass)) for h in hyps]
        inj_rows = reflib.inject(reflib_scans, hyp_pairs, ppm=10.0, exclude=reflib_exclude)
        hyp_by_id = {h.hyp_type: h for h in hyps}
        for ir in inj_rows:
            smi = str(ir.get("smiles") or "").strip()
            if not smi:
                continue
            mk_pre = ir.get("metric_key")
            if isinstance(mk_pre, (bytes, bytearray)):
                mk_pre = mk_pre.decode("ascii", errors="ignore")
            mk_true = (str(mk_pre or "").strip() or (mk_fn(smi) or ""))[:14]
            if not mk_true or mk_true in seen_mk or len(cands) >= int(max_candidates):
                continue
            seen_mk.add(mk_true)
            h_obj = hyp_by_id.get(str(ir.get("hyp_id") or "declared"))
            is_np_c, n_cur_c = curated.lookup_prior(mk_true, mk_true)
            c_row: dict[str, Any] = {
                "smiles": smi,
                "metric_key": mk_true,
                "ik14": mk_true,
                "formula": str(ir.get("formula") or ""),
                "exact_mass": float(ir.get("neutral_mass") or 0.0),
                "in_coconut_or_lotus": 1.0 if is_np_c else 0.0,
                "n_curated_dbs": float(n_cur_c),
                "pc_lit": 0.0,
                "synonyms": 0.0,
                "n_cids": 0.0,
                "is_c3": 0.0,
                "s_c1": float(ir.get("c1_sim_max") or 0.0),
                "c1_sim_max": float(ir.get("c1_sim_max") or 0.0),
                "c1_frag_max": float(ir.get("c1_frag_max") or 0.0),
                "c1_n_matched": float(ir.get("c1_n_matched") or 0.0),
                "c1_n_matched_peaks": float(ir.get("c1_n_matched") or 0.0),
                "c1_log_lr": float(ir.get("c1_log_lr") or 0.0),
                "c1_lib_n": float(ir.get("c1_lib_n") or 0.0),
                "c1_isomer_density": float(ir.get("c1_isomer_density") or 0.0),
            }
            if h_obj is not None and h_obj.is_alt:
                c_row["precursor_hyp_type"] = h_obj.hyp_type
                c_row["is_alt_precursor_hyp"] = 1
                c_row["hyp_adduct"] = h_obj.adduct
                c_row["hyp_neutral_mass"] = float(h_obj.neutral_mass)
                c_row["hyp_log_prior"] = float(h_obj.log_prior)
            else:
                tag_declared_candidate(c_row, adduct=bag.adduct, neutral_mass=bag.neutral_mass or 0.0)
            if getattr(retriever, "a1_context", None):
                c_row["in_pubchem"] = 0.0
            cands.append(c_row)

        if cands:
            db_idxs = [i for i, c in enumerate(cands) if float(c.get("is_c3") or 0.0) <= 0.5]
            if db_idxs:
                db_mks = [str(cands[i]["metric_key"]).encode("ascii", errors="ignore") for i in db_idxs]
                db_masses = np.array([float(cands[i].get("exact_mass") or 0.0) for i in db_idxs], dtype=np.float64)
                c1_feat = reflib.features(reflib_scans, db_mks, db_masses, exclude=reflib_exclude)
                sim_max = np.asarray(c1_feat["c1_sim_max"], dtype=np.float64)
                frag_max = np.asarray(c1_feat.get("c1_frag_max", np.zeros(len(db_idxs))), dtype=np.float64)
                n_mat = np.asarray(c1_feat["c1_n_matched"], dtype=np.float64)
                log_lr = np.asarray(c1_feat["c1_log_lr"], dtype=np.float64)
                lib_n = np.asarray(c1_feat.get("c1_lib_n", np.zeros(len(db_idxs))), dtype=np.float64)
                iso_den = np.asarray(c1_feat.get("c1_isomer_density", np.zeros(len(db_idxs))), dtype=np.float64)
                for pos, idx_c in enumerate(db_idxs):
                    sm_v = float(sim_max[pos]) if math.isfinite(float(sim_max[pos])) else 0.0
                    cands[idx_c]["s_c1"] = sm_v
                    cands[idx_c]["c1_sim_max"] = sm_v
                    cands[idx_c]["c1_frag_max"] = float(frag_max[pos]) if math.isfinite(float(frag_max[pos])) else 0.0
                    nm_v = float(n_mat[pos]) if math.isfinite(float(n_mat[pos])) else 0.0
                    cands[idx_c]["c1_n_matched"] = nm_v
                    cands[idx_c]["c1_n_matched_peaks"] = nm_v
                    cands[idx_c]["c1_log_lr"] = float(log_lr[pos]) if math.isfinite(float(log_lr[pos])) else 0.0
                    cands[idx_c]["c1_lib_n"] = float(lib_n[pos]) if math.isfinite(float(lib_n[pos])) else 0.0
                    cands[idx_c]["c1_isomer_density"] = float(iso_den[pos]) if math.isfinite(float(iso_den[pos])) else 0.0
                    if sm_v > c1_max_sim:
                        c1_max_sim = sm_v
    reflib_c1_s += time.perf_counter() - t_c1_feat

    n_db = len(cands)

    # Pass-1 ADM C3 generation
    adm_mk_to_idx: dict[str, int] = {}
    spec2fp_brics_seeds: list[tuple[str, float]] = []
    n_adm = 0
    if use_c3_analog_delta_m and bag.neutral_mass is not None and c3_max_candidates > 0:
        cal_nm = recalibrate_mass(float(bag.neutral_mass), ppm_offset)
        op_donors: list[tuple[str, float]] = []
        if spec2fp_scorer is not None and spec2fp_enc is not None:
            if retriever is not None:
                op_donors.extend(retriever.query_spec2fp_op_mass_seeds(cal_nm, spec2fp_scorer, spec2fp_enc, top_k=16))
            if analog_store is not None:
                for ri, sr in analog_store.query_spec2fp_op_mass_donors(
                    cal_nm,
                    spec2fp_scorer,
                    spec2fp_enc,
                    tol_da=DEFAULT_SPEC2FP_OP_MASS_TOL_DA,
                    top_k=DEFAULT_SPEC2FP_OP_K,
                ):
                    smi_d = analog_store.ref_smiles[ri] if ri < len(analog_store.ref_smiles) else ""
                    if smi_d:
                        op_donors.append((smi_d, sr))
                for ri, sr in analog_store.query_spec2fp_mass_window_donors(
                    cal_nm,
                    spec2fp_scorer,
                    spec2fp_enc,
                    max_dm_da=DEFAULT_SPEC2FP_BRICS_DM_DA,
                    top_k=DEFAULT_SPEC2FP_BRICS_K,
                ):
                    smi_d = analog_store.ref_smiles[ri] if ri < len(analog_store.ref_smiles) else ""
                    if smi_d:
                        spec2fp_brics_seeds.append((smi_d, sr))
        modcos_seeds = [AnalogSeed(smiles=smi, sim=sim, source="analog") for smi, sim in analog_seeds[:8]]
        room_adm = min(int(c3_max_candidates), max(0, int(max_candidates) - len(cands)))
        if room_adm > 0:
            adm_rows = generate_adm_candidates_for_bag(
                cal_nm,
                modcos_seeds=modcos_seeds,
                spec2fp_op_donors=op_donors,
                seen_mk=seen_mk,
                mk_fn=mk_fn,
                ppm_tol=ppm_tol,
                c3_max_candidates=room_adm,
                spec2fp_scorer=spec2fp_scorer,
                spec2fp_enc=spec2fp_enc,
                candidate_formulas=top_forms[:8] if top_forms else None,
            )
            for ar in adm_rows:
                adm_mk_to_idx[str(ar["metric_key"])[:14]] = len(cands)
                cands.append(ar)
            n_adm = len(adm_rows)

    stage1_total_s = time.perf_counter() - t0
    return {
        "cands": cands,
        "seen_mk": seen_mk,
        "adm_mk_to_idx": adm_mk_to_idx,
        "iso_obs": iso_obs,
        "top_forms": top_forms,
        "reflib_scans": reflib_scans,
        "reflib_exclude": reflib_exclude,
        "reflib_refs": reflib_refs,
        "template_matches": template_matches,
        "analog_seeds": analog_seeds,
        "spec2fp_brics_seeds": spec2fp_brics_seeds,
        "spec2fp_enc": spec2fp_enc,
        "c1_max_sim": c1_max_sim,
        "n_db": n_db,
        "n_c3": n_adm,
        "n_adm": n_adm,
        "n_move": 0,
        "n_beam2step": 0,
        "n_brics": 0,
        "n_guided": 0,
        "n_isorefine": 0,
        "stage1_db_s": max(0.0, stage1_total_s - reflib_c1_s),
        "reflib_c1_s": reflib_c1_s,
    }


# ---------------------------------------------------------------------------
# Pass-1 Forward-v10 Scoring (Live ForwardPhysicsV5 inside JointForwardPairformerV33)
# ---------------------------------------------------------------------------


@torch.no_grad()
def score_pass1_forward_v10(
    forward_model: ForwardPhysicsV5,
    ms: MolStore,
    spectra: PackedSpectra,
    cand_mc_rows_per_bag: Sequence[np.ndarray],
    scan_ids_per_bag: Sequence[np.ndarray],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    identical_numerics: bool = True,
    edge_mult: int = 24,
    hits: int = 4,
    max_inst_per_batch: int = 1024,
    max_frag_slots: int = 160_000,
    max_pairs: int = 320_000,
    sparse_reads: bool = False,
    strict_no_failsafe: bool = False,
) -> tuple[list[np.ndarray], dict[str, int]]:
    """Score Stage-1 candidates with the checkpoint's live ``Forward-v10`` weights for C3 seeding.

    Uses fragment-slot & pair-budgeted batching + OOM bisection so peak
    VRAM stays comfortably within a single 16 GiB T4 even on 1,047 Da heavy natural products.
    """
    forward_model.eval()
    out_ll = [np.full(len(rows), -100.0, dtype=np.float64) for rows in cand_mc_rows_per_bag]
    stats = {"n_instances": 0, "n_fp32_fallbacks": 0, "n_oom_bisections": 0, "n_failed": 0}

    # Build flat list of valid (mol_row, scan_id, bag_i, cand_i) instances.
    inst_mc: list[int] = []
    inst_sid: list[int] = []
    inst_bi: list[int] = []
    inst_ci: list[int] = []
    for bi, (mc_rows, sids) in enumerate(zip(cand_mc_rows_per_bag, scan_ids_per_bag, strict=True)):
        if mc_rows.size == 0 or sids.size == 0:
            continue
        for ci, mr in enumerate(mc_rows.tolist()):
            if mr < 0:
                continue
            for sid in sids.tolist():
                inst_mc.append(mr)
                inst_sid.append(sid)
                inst_bi.append(bi)
                inst_ci.append(ci)
            out_ll[bi][ci] = 0.0

    total_inst = len(inst_mc)
    stats["n_instances"] = total_inst
    if total_inst == 0:
        return out_ll, stats

    mc_all = np.asarray(inst_mc, dtype=np.int64)
    sid_all = np.asarray(inst_sid, dtype=np.int64)
    bi_all = np.asarray(inst_bi, dtype=np.int64)
    ci_all = np.asarray(inst_ci, dtype=np.int64)

    def _score_slice(lo: int, hi: int) -> None:
        batch, matching, meta = pack_mol_scan_instances(
            ms,
            spectra,
            mc_all[lo:hi],
            sid_all[lo:hi],
            device,
            edge_mult=edge_mult,
            pin_memory=(device.type == "cuda"),
        )
        amp_on = bool(amp_dtype is not None and device.type == "cuda")
        with torch.amp.autocast(device.type, dtype=(amp_dtype or torch.float32), enabled=amp_on):
            res = score_bag_candidates_differentiable(
                forward_model,
                batch,
                matching,
                edges=meta["edges_cap"],
                hits=hits,
                frag_post_proj=None,
                frag_post_dim=0,
                identical_numerics=identical_numerics,
                return_pred_ions=False,
                return_absent_state=False,
                likelihood_only=True,
            )
        ll_vals = res["ll_fwd"][: hi - lo].detach().float().cpu().numpy()
        if not np.isfinite(ll_vals).all():
            raise FloatingPointError("Non-finite Pass-1 Forward-v10 scores under low-precision AMP")
        for k_local, val in enumerate(ll_vals.tolist()):
            idx = lo + k_local
            out_ll[int(bi_all[idx])][int(ci_all[idx])] += float(val)

    def _run_slice(lo: int, hi: int) -> None:
        try:
            _score_slice(lo, hi)
            return
        except torch.cuda.OutOfMemoryError:
            if hi - lo <= 1:
                if strict_no_failsafe:
                    raise
                out_ll[int(bi_all[lo])][int(ci_all[lo])] = -100.0
                stats["n_failed"] += 1
                return
        # Release the failed batch and traceback before allocating smaller batches.
        _clear_cuda_cache_safe()
        stats["n_oom_bisections"] += 1
        mid = (lo + hi) // 2
        _run_slice(lo, mid)
        _run_slice(mid, hi)

    visit_pass1_chunks(
        ms, mc_all, _run_slice, max_slots=max_frag_slots, max_pairs=max_pairs,
        max_instances=max_inst_per_batch, sparse_reads=sparse_reads,
    )

    return out_ll, stats


# ---------------------------------------------------------------------------
# Stage-6: JointForwardPairformerV33 Full-Slate Inference (with OOM Bisection)
# ---------------------------------------------------------------------------


@contextmanager
def full_slate_inference(
    model: JointForwardPairformerV33,
    bags: Sequence[JointBagSpec],
    *,
    fast_eval_kernels: bool | None = None,
) -> Iterator[int]:
    """Allow every assembled candidate through the training-time truncation guard.

    A multi-precursor union can exceed even max_candidates + IsoRefine. Use
    its observed width. Packing still pads only to each microbatch's widest
    bag, and the checkpoint configuration is restored even on scoring errors.
    """
    cfg = model.joint_cfg
    width = max((len(b.cand_mc_rows) for b in bags), default=0)
    active = replace(
        cfg,
        k_total=max(cfg.k_total, width),
        fast_eval_kernels=cfg.fast_eval_kernels if fast_eval_kernels is None else fast_eval_kernels,
    )
    try:
        model.joint_cfg = active
        yield active.k_total
    finally:
        model.joint_cfg = cfg


@torch.no_grad()
def score_joint_bags_v33(
    model: JointForwardPairformerV33,
    bags: Sequence[JointBagSpec],
    ms: MolStore,
    spectra: PackedSpectra,
    *,
    batch_size: int = 1,
    amp_dtype: torch.dtype | None = None,
    strict_no_failsafe: bool = False,
) -> tuple[list[dict[str, np.ndarray] | None], dict[str, int]]:
    """Run ``JointForwardPairformerV33`` ``eval()`` + ``torch.no_grad()`` over ``bags`` with OOM bisection."""
    model.eval()
    dev = model._device()
    n = len(bags)
    results: list[dict[str, np.ndarray] | None] = [None] * n
    stats = {"n_fp32_fallbacks": 0, "n_oom_bisections": 0, "n_failed": 0}
    k_cap = int(model.joint_cfg.k_total)
    if any(len(b.cand_mc_rows) > k_cap for b in bags):
        # Model-side truncation changes order. Indexing these scores against the
        # untruncated candidate list would silently assign scores to wrong keys.
        raise ValueError(f"Full-slate scoring requires k_total >= largest slate (got {k_cap})")

    def _score_sub(idxs: list[int]) -> None:
        sub_bags = [bags[i] for i in idxs]
        amp_on = bool(amp_dtype is not None and dev.type == "cuda")
        with torch.amp.autocast(dev.type, dtype=(amp_dtype or torch.float32), enabled=amp_on):
            out = model(sub_bags, ms, spectra, clear_priors=False)
        lt = out["ll_total"].detach().float().cpu().numpy()
        lp = out["ll_phys"].detach().float().cpu().numpy()
        dc = out["delta_ctx"].detach().float().cpu().numpy()
        lf = out["ll_fwd"].detach().float().cpu().numpy()
        sizes = np.asarray([len(b.cand_mc_rows) for b in sub_bags])
        shape = (len(idxs), int(sizes.max()))
        if any(a.shape != shape for a in (lt, lp, dc, lf)):
            raise ValueError("Score shape differs from the full serving slate")
        if "cand_valid" in out and not np.array_equal(
            out["cand_valid"].detach().cpu().numpy(), np.arange(shape[1]) < sizes[:, None]
        ):
            raise ValueError("Scored candidate mask differs from the full serving slate")
        for li, orig_i in enumerate(idxs):
            k_b = len(bags[orig_i].cand_mc_rows)
            lt_i = lt[li, :k_b].copy()
            lp_i = lp[li, :k_b].copy()
            dc_i = dc[li, :k_b].copy()
            lf_i = lf[li, :k_b].copy()
            if not all(np.isfinite(x).all() for x in (lt_i, lp_i, dc_i, lf_i)):
                raise FloatingPointError("Non-finite JointForwardPairformerV33 outputs under AMP")
            results[orig_i] = {
                "ll_total": lt_i,
                "ll_phys": lp_i,
                "delta_ctx": dc_i,
                "ll_fwd": lf_i,
            }

    def _run_sub(idxs: list[int]) -> None:
        try:
            _score_sub(idxs)
            return
        except torch.cuda.OutOfMemoryError:
            if len(idxs) <= 1:
                if strict_no_failsafe:
                    raise
                stats["n_failed"] += 1
                return
        _clear_cuda_cache_safe()
        stats["n_oom_bisections"] += 1
        mid = len(idxs) // 2
        _run_sub(idxs[:mid])
        _run_sub(idxs[mid:])

    step = max(1, int(batch_size))
    for i0 in range(0, n, step):
        _run_sub(list(range(i0, min(n, i0 + step))))

    return results, stats


# ---------------------------------------------------------------------------
# Pure-Similarity M=8 Template Retrieval (Serve & Eval Replay)
# ---------------------------------------------------------------------------


def retrieve_bag_templates_v33(
    reflib: Any,
    sketch_store: ReflibV10SketchStore | None,
    reflib_scans: Sequence[Any],
    *,
    query_pmz: float,
    max_templates: int = DEFAULT_N_TEMPLATES,
    sketch_dim: int = DEFAULT_SKETCH_DIM,
    exclude: np.ndarray | None = None,
    filter_query_copies: bool = False,
) -> list[TemplateSpectrum] | None:
    """Retrieve top-M ``TemplateSpectrum`` objects by pure spectral similarity (NO hardcoded |dM|/c1 quota)."""
    if reflib is None or sketch_store is None or not reflib_scans or max_templates <= 0:
        return None
    hits = retrieve_top_templates_pure_sim(
        reflib,
        reflib_scans,
        max_templates=int(max_templates),
        exclude=exclude,
        min_abs_dm=0.0,
        filter_query_copies=bool(filter_query_copies),
    )
    return _template_spectra(hits, sketch_store, query_pmz, sketch_dim)


def _template_spectra(
    hits: Sequence[dict[str, Any]],
    sketch_store: ReflibV10SketchStore,
    query_pmz: float,
    sketch_dim: int,
) -> list[TemplateSpectrum] | None:
    if not hits:
        return None
    out: list[TemplateSpectrum] = []
    for h in hits:
        ts = sketch_store.get_template_spectrum(
            int(h["spec"]),
            precursor_mz=float(h["precursor_mz"]),
            sim=float(h["sim"]),
            query_pmz=float(query_pmz),
            sketch_dim=int(sketch_dim),
        )
        if ts is not None:
            out.append(ts)
    return out if out else None


# ---------------------------------------------------------------------------
# Fail-Safe Ranking & Canonical Tie-Free Top-25 Emission
# ---------------------------------------------------------------------------


def _failsafe_rank_v33(
    cands: Sequence[Mapping[str, Any]],
    *,
    ll_fwd: np.ndarray | None = None,
    log_p_iso: np.ndarray | None = None,
    log_p_ppm: np.ndarray | None = None,
    top_k: int = 25,
    mk_fn: Any = None,
) -> list[str]:
    """Per-query fail-safe ranking using ``ll_fwd + prior`` (NEVER prior-free)."""
    eff_mk_fn = cached_metric_key_fn() if mk_fn is None else mk_fn
    if not cands:
        return guarantee_unique_top_k([], top_k=top_k, mk_fn=eff_mk_fn, strip_stereo=True)
    n = len(cands)
    ll_arr = np.where(np.isfinite(ll_fwd), ll_fwd, -50.0) if (ll_fwd is not None and ll_fwd.size == n) else np.zeros(n)
    iso_arr = np.where(np.isfinite(log_p_iso), log_p_iso, 0.0) if (log_p_iso is not None and log_p_iso.size == n) else np.zeros(n)
    ppm_arr = np.where(np.isfinite(log_p_ppm), log_p_ppm, 0.0) if (log_p_ppm is not None and log_p_ppm.size == n) else np.zeros(n)
    scored: list[tuple[float, str, str]] = []
    for i, c in enumerate(cands):
        smi = str(c.get("smiles") or "").strip()
        if not smi:
            continue
        mk = str(eff_mk_fn(smi) or c.get("metric_key") or smi)[:14]
        is_c3 = 1.0 if float(c.get("is_c3") or 0.0) > 0.5 else 0.0
        in_np = 1.0 if float(c.get("in_coconut_or_lotus") or 0.0) > 0.5 else 0.0
        n_cur = max(0.0, float(c.get("n_curated_dbs") or 0.0))
        pc_lit = max(0.0, float(c.get("pc_lit") or 0.0))
        syns = max(0.0, float(c.get("synonyms") or 0.0))
        n_cids = max(0.0, float(c.get("n_cids") or 0.0))
        s_c1 = max(0.0, float(c.get("s_c1") or 0.0))
        prior_sc = (
            (1.0 - is_c3)
            * (
                2.0 * in_np
                + 0.8 * math.log1p(n_cur)
                + 0.3 * math.log1p(pc_lit)
                + 0.4 * math.log1p(syns)
                + 0.4 * math.log1p(n_cids)
                + 8.0 * max(0.0, s_c1 - 0.70)
            )
            - 3.0 * is_c3
        )
        total = float(ll_arr[i]) + 0.5 * float(ppm_arr[i]) + 0.3 * float(iso_arr[i]) + prior_sc
        scored.append((_safe_score(total), mk, smi))
    scored.sort(key=lambda t: (-t[0], t[1], t[2]))
    return guarantee_unique_top_k([s for _, _, s in scored], top_k=top_k, mk_fn=eff_mk_fn, strip_stereo=True)


def rank_joint_predictions_top_k(
    cands: Sequence[Mapping[str, Any]],
    ll_total: np.ndarray,
    ll_phys: np.ndarray,
    *,
    top_k: int = 25,
    mk_fn: Any = None,
) -> list[str]:
    """Tie-free stereoisomer-merged top-K SMILES emission sorted by ``(-ll_total, -ll_phys, metric_key)``."""
    eff_mk_fn = cached_metric_key_fn() if mk_fn is None else mk_fn
    if np.shape(ll_total) != (len(cands),) or np.shape(ll_phys) != (len(cands),):
        raise ValueError("Candidate and score counts differ")
    if not np.isfinite(ll_total).all() or not np.isfinite(ll_phys).all():
        raise ValueError("Non-finite prediction scores cannot be ranked")
    best_by_mk: dict[str, tuple[float, float, str]] = {}
    for i, c in enumerate(cands):
        smi = str(c.get("smiles") or "").strip()
        if not smi:
            continue
        mk = str(eff_mk_fn(smi) or c.get("metric_key") or "")[:14]
        if not mk:
            continue
        st = _safe_score(float(ll_total[i]))
        sp = _safe_score(float(ll_phys[i]))
        prev = best_by_mk.get(mk)
        if prev is None or (st, sp) > (prev[0], prev[1]):
            # Only drawings consumed by guarantee_unique_top_k need stereo removal.
            best_by_mk[mk] = (st, sp, smi)
    ordered = sorted(best_by_mk.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0]))
    ranked_smis = [v[2] for _, v in ordered]
    return guarantee_unique_top_k(ranked_smis, top_k=top_k, mk_fn=eff_mk_fn, strip_stereo=True)


def write_submission_csv_atomic(
    rows_out: Sequence[tuple[str, Sequence[str]]],
    output_csv: Path,
    *,
    top_k: int = 25,
) -> Path:
    """Write exact Kaggle competition ``submission.csv`` (``molecule_id,smiles`` with ``;``-joined top-K)."""
    if top_k <= 0 or len({mid for mid, _ in rows_out}) != len(rows_out) or any(
        not str(mid).strip() or len(smis) != top_k or len(set(smis)) != top_k
        or any(not s or ";" in s for s in smis) for mid, smis in rows_out
    ):
        raise ValueError("Invalid submission roster or prediction width")
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp.{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["molecule_id", "smiles"])
        for mid, smis_k in rows_out:
            writer.writerow([str(mid), ";".join(str(s) for s in smis_k[: int(top_k)])])
    os.replace(tmp, out)
    return out


# ---------------------------------------------------------------------------
# Main End-to-End v33 Serving Orchestrator
# ---------------------------------------------------------------------------


def slate_file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def semantic_slate_digest(
    bag: JointBagSpec, meta: Mapping[str, Any], spectra: PackedSpectra, smi_to_row: Mapping[str, int],
) -> str:
    """Bind the ordered model inputs, independent of store numbering and chunk boundaries."""
    uid = meta["query_id"]
    if not uid or uid != bag.owner_id or bag.target != -1 or np.any(meta["is_true"]):
        raise ValueError(f"{uid}: expected an unlabelled serving bag")
    expected = [smi_to_row.get(smi, -1) for smi in meta["smiles"]]
    if not expected or min(expected) < 0 or not np.array_equal(bag.cand_mc_rows, expected):
        raise ValueError(f"{uid}: incorrect molecule row binding")
    # The drawing in each slot fixes the molecule. The actual packed scan fixes the scan.
    # The local seal checks store row numbers. Compare semantic values and
    # producer provenance across stores, independent of those row numbers.
    inputs = {
        k: v for k, v in vars(bag).items() if k not in ("cand_mc_rows", "scan_ids", "observation_sha256")
    }
    h = hashlib.sha256()
    _hash_value(h, (inputs, meta))
    _hash_packed_scans(h, uid, bag.scan_ids, spectra)
    return h.hexdigest()


def empty_slate_digest(uid: str, scan_ids: np.ndarray, spectra: PackedSpectra) -> str:
    """Bind a genuine retrieval miss to its input without inventing a model candidate."""
    h = hashlib.sha256()
    _hash_value(h, ("empty_support", uid))
    _hash_packed_scans(h, uid, scan_ids, spectra)
    return h.hexdigest()


def _served_metadata(bag: JointBagSpec, cands: Sequence[dict[str, Any]], mk_fn: Callable) -> dict[str, Any]:
    smiles = [str(c["smiles"]).strip() for c in cands]
    keys = [str(c.get("metric_key") or "").strip() for c in cands]
    issued = [str(mk_fn(s) or "")[:14] for s in smiles]
    if len(set(keys)) != len(keys) or not all(keys) or not all(issued):
        raise ValueError(f"{bag.owner_id}: missing or duplicate source keys or missing canonical key")
    routes = {
        "ADM": "in_analog_delta_m", "BRICS": "in_brics", "move_regio": "in_move_regio",
        "beam2step": "in_beam2step", "guided": "in_guided", "isorefine": "in_isorefine",
    }
    if any(c.get("in_writer") for c in cands):
        routes["writer"] = "in_writer"
    return {
        "query_id": bag.owner_id, "metric_keys": keys, "issued_keys": issued, "smiles": smiles,
        "formulas": [str(c.get("formula") or "") for c in cands],
        "is_true": np.zeros(len(cands), dtype=np.bool_), "is_c3": bag.is_gen,
        "c1_sim_max": bag.cand_phys_extra[:, 10],
        "c3_routes": {
            route: np.asarray([float(c.get(col) or 0) > 0.5 for c in cands], dtype=np.int8)
            for route, col in routes.items()
        },
    }


class ServeSlateCapture:
    """Observe stage 6 of the real runner. Only the offline writer bypasses stages 7–9."""

    def __init__(self, *, export_dir: Path | None = None, digest_path: Path | None = None,
                 provenance: Mapping[str, Any] | None = None, training_cache: Path | None = None,
                 audit_stages: bool = False):
        if (export_dir is None) == (digest_path is None):
            raise ValueError("Choose exactly one of export_dir and digest_path")
        self.export_dir = export_dir
        self.training_cache = training_cache
        self.binding: dict[str, str] | None = None
        self.a1_context: str | None = None
        if training_cache is not None:
            if export_dir is None or "catalogue_exclusions_sha256" not in (provenance or {}):
                raise ValueError("Shared training cache is restricted to masked assembly-only exports")
            root = training_cache.resolve(strict=True)
            if not root.is_dir() or root.is_relative_to(export_dir.resolve()) or export_dir.resolve().is_relative_to(root):
                raise ValueError("Training cache and export must be disjoint directories")
        if export_dir is not None:
            export_dir.mkdir(parents=True, exist_ok=False)
            digest_path = export_dir / "receipt.json"
        else:
            digest_path.parent.mkdir(parents=True, exist_ok=True)
            if digest_path.exists():
                raise FileExistsError(digest_path)
        self.digest_path = digest_path
        self.provenance = dict(provenance or {})
        self.trace = Rule4Trace() if audit_stages else None
        self.observations = None
        self.digests: dict[str, str] = {}
        self.empty_scan_ids: dict[str, list[int]] = {}
        self._spectra: list[PackedSpectra] = []
        self._scan_offset = 0
        self._keys: list[pl.DataFrame] = []

    def add_chunk(
        self, bags: Sequence[JointBagSpec], candidates: Sequence[list[dict[str, Any]]],
        spectra: PackedSpectra, mk_fn: Callable, smi_to_row: Mapping[str, int], *, k_cap: int,
        empty_scans: Mapping[int, tuple[str, np.ndarray]] | None = None,
    ) -> None:
        empty_scans = empty_scans or {}
        size = len(bags) + len(empty_scans)
        if len(bags) != len(candidates) or not empty_scans.keys() <= set(range(size)):
            raise ValueError("Misaligned slate capture")
        if empty_scans and not self.masked:
            raise ValueError("Only catalogue replay can certify empty support")
        metas = []
        supported = zip(bags, candidates, strict=True)
        for i in range(size):
            if i in empty_scans:
                uid, sids = empty_scans[i]
                if not uid or uid in self.digests:
                    raise ValueError(f"{uid}: missing or duplicate query")
                self.digests[uid] = empty_slate_digest(uid, sids, spectra)
                self.empty_scan_ids[uid] = (sids + self._scan_offset).tolist()
                continue
            bag, cands = next(supported)
            if len(cands) > k_cap or bag.owner_id in self.digests:
                raise ValueError(f"{bag.owner_id}: truncated slate or duplicate query")
            m = _served_metadata(bag, cands, mk_fn)
            if self.a1_context:
                m["a1_context"] = self.a1_context
            if self.trace is not None:
                self.trace.complete(bag, cands, m, spectra)
            if self.masked:
                # The judge permits a withheld key only if it was generated.
                # Reject a relabelled lookup even before the support file is written.
                generated = np.flatnonzero(m["is_c3"])
                routed = np.logical_or.reduce(tuple(m["c3_routes"].values()))
                if (
                    not np.array_equal(routed, m["is_c3"])
                    or any(cands[i].get("_isomer_row") is not None for i in generated)
                    or np.any(bag.ctx_feat[generated, 1:12])
                ):
                    raise ValueError(f"{bag.owner_id}: inconsistent generated candidate provenance")
            self.digests[bag.owner_id] = semantic_slate_digest(bag, m, spectra, smi_to_row)
            if self.export_dir is not None:
                metas.append(m)
                self._keys.append(pl.DataFrame({
                    "uid": bag.owner_id, "metric_key": m["metric_keys"], "smiles": m["smiles"],
                    "mk": m["issued_keys"],
                }))
            elif self.masked:
                # The external judge must distinguish scored proposals from
                # output padding and check catalogue absence across all bags.
                self._keys.append(pl.DataFrame({
                    "id": bag.owner_id, "source_key": m["metric_keys"],
                    "mk": m["issued_keys"], "is_c3": m["is_c3"],
                }))
        if self.export_dir is not None:
            # Never retain per-candidate tensors, templates or graph records between chunks.
            torch.save({
                "bags": [replace(b, scan_ids=b.scan_ids + self._scan_offset) for b in bags],
                "bag_meta": metas,
            }, self.export_dir / f"bags_shard_{len(self._spectra):05d}.pt")
            self._scan_offset += len(spectra.kept)
            self._spectra.append(spectra)

    @property
    def masked(self) -> bool:
        return "catalogue_exclusions_sha256" in self.provenance

    def finish(self, roster: Sequence[str]) -> None:
        if not roster or list(self.digests) != list(roster):
            raise ValueError("Incomplete or reordered query roster")
        receipt = {
            "version": 1, "provenance": self.provenance, "roster": list(roster),
            "digests": self.digests, "assembly_only": self.export_dir is not None,
        }
        if self.trace is not None:
            receipt["trace"] = self.trace.receipt(roster, assembly_only=self.export_dir is not None)
        if self.observations is not None:
            receipt["observations"] = self.observations
        if self.masked:
            receipt["empty_support"] = list(self.empty_scan_ids)
        if self.training_cache is not None:
            if not self.binding:
                raise ValueError("Missing training cache binding")
            receipt["training_cache"] = self.binding
        if self.a1_context:
            receipt["a1_context"] = self.a1_context
        if self.export_dir is not None:
            if self.masked:
                receipt["empty_scan_ids"] = self.empty_scan_ids
            # Only compact query spectra and columnar key bindings survive across chunks.
            dst = self.export_dir / "spectra"
            dst.mkdir()
            for field in fields(PackedSpectra):
                key = field.name
                parts = [getattr(s, key) for s in self._spectra]
                if key == "off":
                    arr = np.cumsum(np.concatenate([np.zeros(1, dtype=np.int64), *map(np.diff, parts)]))
                elif all(p is None for p in parts):
                    continue
                else:
                    arr = np.concatenate(parts)
                np.save(dst / f"{key}.npy", arr)
            keys = pl.concat(self._keys) if self._keys else pl.DataFrame(
                schema=dict.fromkeys(("uid", "metric_key", "smiles", "mk"), pl.String)
            )
            keys.write_parquet(self.export_dir / "issued_keys.parquet")
            self._spectra.clear()
            self._keys.clear()
            receipt["files"] = {
                str(p.relative_to(self.export_dir)): slate_file_sha256(p)
                for p in self.export_dir.rglob("*") if p.is_file()
            }
        elif self.masked:
            support = self.digest_path.with_suffix(".support.parquet")
            keys = pl.concat(self._keys) if self._keys else pl.DataFrame(
                schema={"id": pl.String, "source_key": pl.String, "mk": pl.String, "is_c3": pl.Boolean}
            )
            with support.open("xb") as f:
                keys.write_parquet(f)
            receipt["support_sha256"] = slate_file_sha256(support)
            self._keys.clear()
        # Write the completion marker only after every shard, store file, key and spectrum is bound.
        with self.digest_path.open("x", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2, allow_nan=False)


def run_v33_serving(
    *,
    bags: Sequence[CleanQueryBag],
    joint_model: JointForwardPairformerV33,
    adduct_vocab: Sequence[str] = CANONICAL_ADDUCT_VOCAB,
    curated: CuratedCatalogue,
    retriever: WholeDBRetriever | None = None,
    reflib: Any = None,
    sketch_store: ReflibV10SketchStore | None = None,
    analog_store: DualSourceAnalogStore | None = None,
    spec2fp_scorer: Spec2FPv4WindowScorer | None = None,
    brics_index: BRICSSynthonIndex | None = None,
    isorefine_runner: Any = None,
    mol_store_dir: Path | None = None,
    output_csv: Path,
    top_k: int = 25,
    ppm_tol: float = 20.0,
    ppm_sigma_floor: float = 2.0,
    pin_ppm_cal: bool = False,
    max_db_candidates: int = 256,
    max_candidates: int = 608,
    curated_missing_min_cap: int = 16,
    c3_max_candidates: int = 48,
    use_c3_analog_delta_m: bool = True,
    enable_move_regioisomers: bool = True,
    move_top_seeds: int = 5,
    move_top_k: int = 16,
    enable_beam2step: bool = True,
    beam2step_max_candidates: int = 32,
    brics_max_candidates: int = 64,
    enable_guided: bool = True,
    guided_top_refs: int = DEFAULT_GUIDED_TOP_REFS,
    guided_top_k_per_delta: int = DEFAULT_GUIDED_TOP_K_PER_DELTA,
    guided_ppm_tol: float = DEFAULT_GUIDED_PPM_TOL,
    max_guided_cands: int = DEFAULT_GUIDED_MAX_CANDIDATES,
    isorefine_max_candidates: int = 32,
    isorefine_sampling: str | None = None,
    enable_alt_hypotheses: bool = True,
    dynamic_k: bool = True,
    dynamic_k_max: int = 384,
    max_peaks_pack: int = 128,
    scan_selection: str | None = None,
    chunk_size: int = 32,
    joint_batch_size: int = 1,
    pass1_max_inst: int = 1024,
    workers: int = 4,
    use_heavy_3cut: bool = True,
    device: str = "auto",
    amp_dtype: torch.dtype | None = None,
    stage_deadline_s: float = DEFAULT_STAGE_DEADLINE_S,
    strict_no_failsafe: bool = False,
    reflib_exclude_fn: Callable[[CleanQueryBag, Sequence[Any]], np.ndarray | None] | None = None,
    filter_query_copies: bool = False,
    per_query_diag_out: list[dict[str, Any]] | None = None,
    slate_capture: ServeSlateCapture | None = None,
    writer_offers: WriterOffers | None = None,
    observation_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the full end-to-end ``v33`` serving pipeline (``test.parquet -> submission.csv``)."""
    t_start = time.perf_counter()
    eff_device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else str(device))
    if eff_device.type == "cuda" and torch.cuda.is_available():
        with suppress(Exception):
            torch.cuda.reset_peak_memory_stats(eff_device)

    joint_model = joint_model.to(eff_device).eval()
    jc = joint_model.joint_cfg
    if getattr(retriever, "a1_context", None) != jc.a1_context:
        raise ValueError("A1 context differs between retriever and checkpoint")
    if slate_capture is not None:
        slate_capture.a1_context = jc.a1_context
    pc = joint_model.pairformer.cfg
    # The replay subprocess has an isolated CASMI_CACHE_ROOT. Only a masked
    # training export may also read the shared, versioned spelling index.
    training_cache = slate_capture.training_cache if slate_capture is not None else None
    mk_fn = cached_metric_key_fn(cache_root=training_cache)
    n_writer_added = 0
    if writer_offers is not None:
        from casmi.v33.writer_union import WriterOffers

        if type(writer_offers) is not WriterOffers or reflib_exclude_fn is None or not strict_no_failsafe:
            raise ValueError("Writer offers require a strict globally masked replay")
        mk_fn = writer_offers.bind(bags, slate_capture, mk_fn)
    elif slate_capture is not None and "writer_offers_sha256" in slate_capture.provenance:
        raise ValueError("Declared writer release missing from masked replay")
    disable_alt_hyps = not enable_alt_hypotheses
    if type(enable_alt_hypotheses) is not bool or (
        slate_capture is not None
        and slate_capture.provenance.get("policy", {}).get("disable_alt_hyps", False) is not disable_alt_hyps
    ):
        raise ValueError("Alternative precursors differ from the registered replay policy")
    n_alt_pass1 = 0
    iso_replay = None
    if slate_capture is not None and (
        slate_capture.provenance.get("policy", {}).get("isorefine_sampling") != isorefine_sampling
    ):
        raise ValueError("IsoRefine sampling differs from the registered replay policy")
    if isorefine_sampling is not None:
        if (
            slate_capture is None or not slate_capture.masked or slate_capture.export_dir is not None
            or reflib_exclude_fn is None or isorefine_runner is None or isorefine_max_candidates != 32
        ):
            raise ValueError("IsoRefine sampling requires a complete masked development replay")
        iso_replay = IsoRefineReplay(isorefine_sampling)
    hyp_cfg = PrecursorHypConfig(enable_alt_hypotheses=enable_alt_hypotheses)
    if (
        slate_capture is not None
        and slate_capture.provenance.get("policy", {}).get("scan_selection") != scan_selection
    ):
        raise ValueError("Scan selection differs from the registered replay policy")
    spec_packer = ServeSpectraPacker(
        adduct_vocab=adduct_vocab, max_peaks=int(max_peaks_pack), power=0.5, scan_selection=scan_selection
    )

    assembly_only = slate_capture is not None and slate_capture.export_dir is not None
    trace = slate_capture.trace if slate_capture is not None else None
    if trace is not None and (slate_capture.masked or joint_batch_size != 1):
        raise ValueError("Rule 4 traces require unmasked single-bag inference")
    if getattr(joint_model.joint_cfg, "observations", None) and observation_binding is None:
        raise ValueError("Missing fresh serving inputs")
    if observation_binding is not None:
        from casmi.v33 import observations

        training_export = assembly_only and slate_capture.training_cache is not None
        expected = observations.binding(
            slate_capture.provenance if slate_capture else {}, training=training_export,
            disable_alt_hyps=not enable_alt_hypotheses, scan_selection=scan_selection,
        )
        if (
            observation_binding != expected or not pin_ppm_cal or spec2fp_scorer is None or reflib is None
            or (not training_export and joint_model.joint_cfg.observations != observations.PROFILE)
        ):
            raise ValueError("Fresh serving evidence differs from requested policy")
        if slate_capture is not None:
            slate_capture.observations = observation_binding
        if slate_capture is not None and slate_capture.masked:
            if reflib_exclude_fn is None:
                raise ValueError("Missing signed global copy mask")
        else:
            # Real queries have no owner identities. Remove all acquisition
            # copies before any references, analog seeds or C1 measurements.
            original_exclude = reflib_exclude_fn

            def exclude_copies(query, scans):
                copies = reflib.eval_exclusions(scans, ())
                if original_exclude is None:
                    return copies
                return np.union1d(copies, original_exclude(query, scans))

            reflib_exclude_fn = exclude_copies
    if slate_capture is not None:
        if not (strict_no_failsafe and pin_ppm_cal and use_heavy_3cut) or mol_store_dir is not None:
            raise ValueError("Slate replay requires strict pinned-ppm inference and a fresh Heavy3Cut store")
        if assembly_only:
            mol_store_dir = training_cache or slate_capture.export_dir / "molstore"

    if reflib_exclude_fn is not None:
        if not pin_ppm_cal:
            raise ValueError("Masked replay requires pinned ppm calibration to avoid unmasked library lookups")
        if reflib is None or analog_store is not None:
            raise ValueError("Masked replay requires the reference library without an unmasked analog store")

    if spec2fp_scorer is not None and analog_store is not None:
        analog_store.prepare_spec2fp_index(spec2fp_scorer)

    # 0. Matched-sigma_ppm batch precursor calibration
    t_cal0 = time.perf_counter()
    ppm_offset, ppm_n_matches, sigma_ppm = estimate_batch_ppm_offset(
        bags,
        reflib=reflib,
        analog_store=analog_store,
        sigma_floor=ppm_sigma_floor,
        pin_ppm_cal=pin_ppm_cal,
    )
    ppm_cal_wall_s = time.perf_counter() - t_cal0
    logger.info(
        "v33 ppm calibration: offset=%.3f ppm, sigma=%.3f ppm (floor=%.2f, pin=%s, n=%d)",
        ppm_offset,
        sigma_ppm,
        ppm_sigma_floor,
        pin_ppm_cal,
        ppm_n_matches,
    )

    shared = training_cache is not None
    mol_cache_mgr = ServeMolCache(mol_store_dir, workers=workers, use_heavy_3cut=use_heavy_3cut, training_export=shared)
    if shared:
        slate_capture.binding = training_cache_binding(mol_cache_mgr.view())

    timings: dict[str, float] = {
        "ppm_cal_wall_s": ppm_cal_wall_s,
        "spec2fp_wall_s": 0.0,
        "stage1_db_wall_s": 0.0,
        "reflib_c1_wall_s": 0.0,
        "mol_featurise_wall_s": 0.0,
        "pass1_v10_wall_s": 0.0,
        "pass2_c3_wall_s": 0.0,
        "pass2_isorefine_wall_s": 0.0,
        "templates_wall_s": 0.0,
        "context_pack_wall_s": 0.0,
        "joint_score_wall_s": 0.0,
        "csv_write_wall_s": 0.0,
    }

    n_fallbacks = 0
    n_fp32_fallbacks = 0
    n_oom_bisections = 0
    n_deadline_skips = 0
    n_cands_total = 0
    max_slate_size = 0
    n_c3_total = 0
    n_templates_total = 0
    n_pass1_instances = 0
    ll_total_means: list[float] = []
    ll_phys_means: list[float] = []
    delta_ctx_means: list[float] = []
    ll_fwd_means: list[float] = []
    errors: list[str] = []
    rows_out: list[tuple[str, list[str]]] = []

    try:
        step = max(1, int(chunk_size))
        for start in range(0, len(bags), step):
            chunk_bags = list(bags[start : start + step])
            past_deadline = (time.perf_counter() - t_start) >= float(stage_deadline_s)
            if past_deadline:
                n_deadline_skips += len(chunk_bags)

            # 1. Spec2FP-v4 batch encoding
            s2_encs: list[QuerySpec2FPEncoding | None] = [None] * len(chunk_bags)
            if spec2fp_scorer is not None and not past_deadline:
                t_s2 = time.perf_counter()
                try:
                    s2_encs = list(spec2fp_scorer.encode_clean_bags(chunk_bags))
                except Exception as exc:
                    if strict_no_failsafe:
                        raise
                    n_fallbacks += len(chunk_bags)
                    errors.append(f"chunk[{start}:{start + len(chunk_bags)}][spec2fp_enc]: {type(exc).__name__}: {exc}")
                timings["spec2fp_wall_s"] += time.perf_counter() - t_s2

            # 2. Stage-1 assembly (DB + Curated-Missing + Reflib-v2 C1 + Pass-1 ADM)
            assembled_list: list[dict[str, Any] | None] = [None] * len(chunk_bags)
            for i, bag in enumerate(chunk_bags):
                try:
                    asm = _assemble_v33_stage1(
                        bag,
                        curated=curated,
                        retriever=retriever,
                        reflib=reflib,
                        analog_store=analog_store,
                        spec2fp_scorer=spec2fp_scorer,
                        spec2fp_enc=s2_encs[i],
                        mk_fn=mk_fn,
                        ppm_tol=ppm_tol,
                        ppm_offset=ppm_offset,
                        sigma_ppm=sigma_ppm,
                        max_db_candidates=max_db_candidates,
                        max_candidates=max_candidates,
                        curated_missing_min_cap=curated_missing_min_cap,
                        c3_max_candidates=(0 if past_deadline else c3_max_candidates),
                        use_c3_analog_delta_m=(use_c3_analog_delta_m and not past_deadline),
                        precursor_hyp_cfg=hyp_cfg,
                        dynamic_k=dynamic_k,
                        dynamic_k_max=dynamic_k_max,
                        prepare_templates=(
                            sketch_store is not None and pc.use_template_track and not past_deadline and jc.max_templates > 0
                        ),
                        reflib_exclude_fn=reflib_exclude_fn,
                    )
                    assembled_list[i] = asm
                    timings["stage1_db_wall_s"] += float(asm["stage1_db_s"])
                    timings["reflib_c1_wall_s"] += float(asm["reflib_c1_s"])
                except Exception as exc:
                    if strict_no_failsafe:
                        raise
                    n_fallbacks += 1
                    errors.append(f"{bag.molecule_id}[stage1]: {type(exc).__name__}: {exc}")

            # 3. Pack query scans for this chunk & featurize Stage-1 SMILES into MolStore
            scans_chunk = [bag_to_serve_scans(bag) for bag in chunk_bags]
            packed_spec, bag_sids, bag_raw_mzs, bag_inst_ids = spec_packer.pack_chunk(
                scans_chunk, max_scans_per_bag=jc.max_scans_per_bag
            )

            s1_smis: list[str] = []
            for asm in assembled_list:
                if asm is not None:
                    for c in asm["cands"]:
                        if (slate_capture is not None or disable_alt_hyps) and is_alternative(c):
                            if disable_alt_hyps:
                                raise ValueError("Alternative precursor reached declared-only Pass-1")
                            n_alt_pass1 += 1
                        s = str(c.get("smiles") or "").strip()
                        if s:
                            s1_smis.append(s)
            timings["mol_featurise_wall_s"] += mol_cache_mgr.ensure_smiles(s1_smis)
            ms_view = mol_cache_mgr.view()

            # 4. Pass-1 Forward-v10 scoring (using joint_model.forward_model directly!)
            p1_ll_list: list[np.ndarray] = [
                np.zeros(len(asm["cands"]), dtype=np.float64) if asm is not None else np.zeros(0, dtype=np.float64)
                for asm in assembled_list
            ]
            use_pass2_c3 = (not past_deadline) and (
                (enable_move_regioisomers and move_top_k > 0)
                or (enable_beam2step and beam2step_max_candidates > 0 and spec2fp_scorer is not None)
                or (brics_index is not None and brics_max_candidates > 0)
                or (enable_guided and max_guided_cands > 0 and retriever is not None)
            )
            use_isorefine = (not past_deadline) and (isorefine_runner is not None and isorefine_max_candidates > 0)

            if (use_pass2_c3 or use_isorefine) and not past_deadline:
                p1_mc_rows: list[np.ndarray] = []
                for asm in assembled_list:
                    if asm is None or not asm["cands"]:
                        p1_mc_rows.append(np.zeros(0, dtype=np.int64))
                    else:
                        p1_mc_rows.append(
                            np.fromiter(
                                (mol_cache_mgr.smi_to_row.get(str(c.get("smiles") or "").strip(), -1) for c in asm["cands"]),
                                dtype=np.int64,
                                count=len(asm["cands"]),
                            )
                        )
                t_p1 = time.perf_counter()
                p1_ll_list, p1_stats = score_pass1_forward_v10(
                    joint_model.forward_model,
                    ms_view,
                    packed_spec,
                    p1_mc_rows,
                    bag_sids,
                    device=eff_device,
                    amp_dtype=amp_dtype,
                    identical_numerics=(not jc.fast_eval_kernels) and jc.identical_numerics,
                    edge_mult=jc.edge_mult,
                    hits=jc.hits,
                    max_inst_per_batch=pass1_max_inst,
                    sparse_reads=shared,
                    strict_no_failsafe=strict_no_failsafe,
                )
                timings["pass1_v10_wall_s"] += time.perf_counter() - t_p1
                n_pass1_instances += int(p1_stats["n_instances"])
                n_fallbacks += int(p1_stats["n_failed"])
                n_fp32_fallbacks += int(p1_stats["n_fp32_fallbacks"])
                n_oom_bisections += int(p1_stats["n_oom_bisections"])

            # 5. Pass-2 C3 generators + IsoRefine (outside max_candidates cap)
            pass1_scores_by_i: dict[int, np.ndarray | None] = {}
            if use_pass2_c3 or use_isorefine:
                for i, (bag, asm) in enumerate(zip(chunk_bags, assembled_list, strict=True)):
                    if asm is None or bag.neutral_mass is None:
                        continue
                    cands_p1 = asm["cands"]
                    ll_p1 = p1_ll_list[i]
                    if cands_p1 and ll_p1.size == len(cands_p1):
                        lp_iso, lp_ppm = compute_bag_iso_ppm_scores(
                            bag, cands_p1, asm["iso_obs"], ppm_offset=ppm_offset, sigma_ppm=sigma_ppm
                        )
                        pass1_scores_by_i[i] = ll_p1 + lp_iso + lp_ppm
                    else:
                        pass1_scores_by_i[i] = None

            if trace is not None:
                for i, (bag, asm) in enumerate(zip(chunk_bags, assembled_list, strict=True)):
                    forward_ll = p1_ll_list[i] if use_pass2_c3 or use_isorefine else None
                    trace.start(bag, asm, forward_ll, pass1_scores_by_i.get(i))

            if use_pass2_c3 or use_isorefine:
                p2_new_cands: dict[int, list[dict[str, Any]]] = {}
                if use_pass2_c3:
                    for i, (bag, asm) in enumerate(zip(chunk_bags, assembled_list, strict=True)):
                        if asm is None or bag.neutral_mass is None:
                            continue
                        t_c3 = time.perf_counter()
                        try:
                            new_p2, cnts_p2 = run_pass2_c3_for_bag(
                                bag,
                                cands=asm["cands"],
                                seen_mk=asm["seen_mk"],
                                adm_mk_to_idx=asm["adm_mk_to_idx"],
                                mk_fn=mk_fn,
                                pass1_scores=pass1_scores_by_i.get(i),
                                analog_seeds=asm["analog_seeds"],
                                spec2fp_brics_seeds=asm["spec2fp_brics_seeds"],
                                top_forms_fallback=asm["top_forms"],
                                brics_index=brics_index,
                                spec2fp_scorer=spec2fp_scorer,
                                spec2fp_enc=asm.get("spec2fp_enc"),
                                retriever=retriever,
                                ppm_offset=ppm_offset,
                                max_candidates=max_candidates,
                                enable_move_regioisomers=(enable_move_regioisomers and int(asm["n_db"]) > 0),
                                move_top_seeds=move_top_seeds,
                                move_top_k=move_top_k,
                                enable_beam2step=enable_beam2step,
                                beam2step_max_candidates=beam2step_max_candidates,
                                brics_max_candidates=brics_max_candidates,
                                enable_guided=enable_guided,
                                guided_top_refs=guided_top_refs,
                                guided_top_k_per_delta=guided_top_k_per_delta,
                                guided_ppm_tol=guided_ppm_tol,
                                max_guided_cands=max_guided_cands,
                            )
                            if new_p2:
                                p2_new_cands.setdefault(i, []).extend(new_p2)
                                asm["n_move"] += int(cnts_p2.get("n_move", 0))
                                asm["n_beam2step"] += int(cnts_p2.get("n_beam2step", 0))
                                asm["n_brics"] += int(cnts_p2.get("n_brics", 0))
                                asm["n_guided"] += int(cnts_p2.get("n_guided", 0))
                        except Exception as exc:
                            if strict_no_failsafe:
                                raise
                            n_fallbacks += 1
                            errors.append(f"{bag.molecule_id}[pass2_c3]: {type(exc).__name__}: {exc}")
                        timings["pass2_c3_wall_s"] += time.perf_counter() - t_c3

                if use_isorefine:
                    if iso_replay is not None:
                        iso_replay.before(chunk_bags, assembled_list, p2_new_cands)
                    iso_idxs: list[int] = []
                    iso_bags: list[CleanQueryBag] = []
                    iso_forms: list[str] = []
                    iso_seeds: list[list[str]] = []
                    for i, (bag, asm) in enumerate(zip(chunk_bags, assembled_list, strict=True)):
                        if asm is None or bag.neutral_mass is None:
                            continue
                        max_s_c1 = max(
                            float(asm.get("c1_max_sim") or 0.0),
                            max((float(c.get("s_c1") or 0.0) for c in asm["cands"]), default=0.0),
                        )
                        if max_s_c1 >= 0.98:
                            continue
                        bf, bseeds = select_isorefine_blind_seeds(
                            asm["cands"], pass1_scores=pass1_scores_by_i.get(i), k_seeds=4
                        )
                        if bf and bseeds:
                            if trace is not None:
                                trace.isorefine(bag.molecule_id, bf, bseeds)
                            iso_idxs.append(i)
                            iso_bags.append(bag)
                            iso_forms.append(bf)
                            iso_seeds.append(bseeds)
                    if iso_idxs:
                        t_iso = time.perf_counter()
                        try:
                            if iso_replay is None:
                                iso_props_list = isorefine_runner.decode_bags(
                                    iso_bags, iso_forms, iso_seeds, max_proposals=int(isorefine_max_candidates)
                                )
                            else:
                                iso_props_list = iso_replay.decode(
                                    isorefine_runner, iso_bags, iso_forms, iso_seeds, int(isorefine_max_candidates)
                                )
                            for local_i, props in zip(iso_idxs, iso_props_list, strict=True):
                                asm = assembled_list[local_i]
                                if asm is None or not props:
                                    continue
                                mk_to_c3_row: dict[str, dict[str, Any]] = {
                                    str(c["metric_key"])[:14]: c
                                    for c in asm["cands"]
                                    if float(c.get("is_c3") or 0.0) > 0.5
                                }
                                for c_p2 in p2_new_cands.get(local_i, ()):
                                    if float(c_p2.get("is_c3") or 0.0) > 0.5:
                                        mk_to_c3_row.setdefault(str(c_p2["metric_key"])[:14], c_p2)
                                room_iso = max(0, int(isorefine_max_candidates))
                                added_iso: list[dict[str, Any]] = []
                                for p in props:
                                    mk = str(p.metric_key)[:14]
                                    if mk in mk_to_c3_row:
                                        row_ex = mk_to_c3_row[mk]
                                        row_ex["in_isorefine"] = 1.0
                                        row_ex["c3_n_support"] = float(row_ex.get("c3_n_support") or 0.0) + float(p.n_draws)
                                        row_ex["c3_gen_score"] = max(float(row_ex.get("c3_gen_score") or 0.0), float(p.iso_score))
                                        continue
                                    if mk in asm["seen_mk"] or len(added_iso) >= room_iso:
                                        continue
                                    asm["seen_mk"].add(mk)
                                    added_iso.append(
                                        {
                                            "smiles": str(p.smiles),
                                            "metric_key": mk,
                                            "ik14": str(p.ik14)[:14],
                                            "formula": str(p.formula),
                                            "exact_mass": float(p.exact_mass),
                                            "route": "isorefine",
                                            "in_coconut_or_lotus": 0.0,
                                            "n_curated_dbs": 0.0,
                                            "pc_lit": 0.0,
                                            "synonyms": 0.0,
                                            "n_cids": 0.0,
                                            "is_c3": 1.0,
                                            "in_analog_delta_m": 0.0,
                                            "in_brics": 0.0,
                                            "in_move_regio": 0.0,
                                            "in_beam2step": 0.0,
                                            "in_isorefine": 1.0,
                                            "in_guided": 0.0,
                                            "c3_seed_sim": 0.0,
                                            "c3_op_prior": 0.0,
                                            "c3_n_support": float(p.n_draws),
                                            "c3_brics_synthon_freq": 0.0,
                                            "c3_brics_core_retention": 0.0,
                                            "c3_gen_score": float(p.iso_score),
                                            "s_c1": 0.0,
                                        }
                                    )
                                if added_iso:
                                    p2_new_cands.setdefault(local_i, []).extend(added_iso)
                                    asm["n_isorefine"] += len(added_iso)
                        except Exception as exc:
                            if strict_no_failsafe:
                                raise
                            n_fallbacks += max(1, len(iso_idxs))
                            errors.append(f"[pass2_isorefine]: {type(exc).__name__}: {exc}")
                        timings["pass2_isorefine_wall_s"] += time.perf_counter() - t_iso

                # Attach missing s_ret to Pass-2 C3 rows, append to asm["cands"], and featurize unseen Pass-2 SMILES
                p2_smis_new: list[str] = []
                for idx_local, new_b in p2_new_cands.items():
                    asm = assembled_list[idx_local]
                    if asm is None or not new_b:
                        continue
                    q_enc_p2 = asm.get("spec2fp_enc")
                    if spec2fp_scorer is not None and q_enc_p2 is not None:
                        miss_b = [
                            j
                            for j, cb in enumerate(new_b)
                            if cb.get("s_ret") is None or not math.isfinite(float(cb["s_ret"]))
                        ]
                        if miss_b:
                            b_fp, _ = pack_fp2048([str(new_b[j]["smiles"]) for j in miss_b])
                            b_sret = spec2fp_scorer.score_fp_u64(q_enc_p2, b_fp)
                            for km, jb in enumerate(miss_b):
                                new_b[jb]["s_ret"] = float(b_sret[km])
                    if disable_alt_hyps and any(map(is_alternative, new_b)):
                        raise ValueError("Alternative precursor reached declared-only Pass-2")
                    asm["cands"].extend(new_b)
                    asm["n_c3"] = int(asm["n_c3"]) + len(new_b)
                    for cb in new_b:
                        s = str(cb.get("smiles") or "").strip()
                        if s:
                            p2_smis_new.append(s)

                if p2_smis_new:
                    timings["mol_featurise_wall_s"] += mol_cache_mgr.ensure_smiles(p2_smis_new)
                    ms_view = mol_cache_mgr.view()

            # Append only after every native source (including Pass 2) has finished.
            # This also covers a genuinely empty base slate and leaves Pass-1 seeds unchanged.
            if writer_offers is not None:
                writer_smiles = []
                for bag, asm in zip(chunk_bags, assembled_list, strict=True):
                    if asm is None:
                        raise ValueError(f"{bag.molecule_id}: incomplete writer union")
                    writer_smiles.extend(writer_offers.append(bag.molecule_id, asm, mk_fn, spec2fp_scorer))
                if writer_smiles:
                    n_writer_added += len(writer_smiles)
                    timings["mol_featurise_wall_s"] += mol_cache_mgr.ensure_smiles(writer_smiles)
                    ms_view = mol_cache_mgr.view()

            # 6. Pure-similarity M=8 template retrieval + Context Tokens + JointBagSpec assembly
            joint_bags: list[JointBagSpec] = []
            joint_bag_local_idxs: list[int] = []
            joint_bag_valid_cands: list[list[dict[str, Any]]] = []
            empty_scans: dict[int, tuple[str, np.ndarray]] = {}

            for i, (bag, asm) in enumerate(zip(chunk_bags, assembled_list, strict=True)):
                if asm is None or bag_sids[i].size == 0:
                    continue
                if not asm["cands"]:
                    if slate_capture is not None and slate_capture.masked:
                        empty_scans[i] = (bag.molecule_id, bag_sids[i])
                    continue

                # Pure-similarity M=8 templates from reflib_v2 + reflib_v2_v10_sketches
                t_tpl = time.perf_counter()
                tmpls: list[TemplateSpectrum] | None = None
                if reflib is not None and sketch_store is not None and pc.use_template_track and not past_deadline:
                    q_pmz = float(packed_spec.precursor_mz[int(bag_sids[i][0])])
                    try:
                        matches = asm.get("template_matches")
                        if matches is not None:
                            hits = matches.select(jc.max_templates, filter_query_copies=filter_query_copies)
                            tmpls = _template_spectra(hits, sketch_store, q_pmz, pc.sketch_dim)
                        else:
                            tmpls = retrieve_bag_templates_v33(
                                reflib,
                                sketch_store,
                                asm["reflib_scans"],
                                query_pmz=q_pmz,
                                max_templates=jc.max_templates,
                                sketch_dim=pc.sketch_dim,
                                exclude=asm.get("reflib_exclude"),
                                filter_query_copies=filter_query_copies,
                            )
                        if tmpls:
                            n_templates_total += len(tmpls)
                    except Exception as exc:
                        if strict_no_failsafe:
                            raise
                        errors.append(f"{bag.molecule_id}[templates]: {type(exc).__name__}: {exc}")
                timings["templates_wall_s"] += time.perf_counter() - t_tpl

                # Build JointBagSpec (cand_phys_extra 12-dim + ctx_feat 24-dim + Rule-5 lock)
                t_ctx = time.perf_counter()
                cands_all = asm["cands"]
                valid_cands: list[dict[str, Any]] = []
                mc_rows_l: list[int] = []
                for c in cands_all:
                    smi = str(c.get("smiles") or "").strip()
                    mr = mol_cache_mgr.smi_to_row.get(smi, -1)
                    if mr >= 0:
                        valid_cands.append(c)
                        mc_rows_l.append(mr)
                if slate_capture is not None and len(valid_cands) != len(cands_all):
                    raise ValueError(f"{bag.molecule_id}: missing molecule row during replay")
                if not valid_cands:
                    timings["context_pack_wall_s"] += time.perf_counter() - t_ctx
                    continue

                lp_iso, lp_ppm = compute_bag_iso_ppm_scores(
                    bag, valid_cands, asm.get("iso_obs"), ppm_offset=ppm_offset, sigma_ppm=sigma_ppm
                )
                q_enc = asm.get("spec2fp_enc")
                s2_prob: np.ndarray | None = None
                cand_fp_u8: np.ndarray | None = None
                if q_enc is not None and getattr(q_enc, "z_rank", None) is not None:
                    zr = np.asarray(q_enc.z_rank, dtype=np.float32).reshape(-1)
                    s2_prob = (1.0 / (1.0 + np.exp(-np.clip(zr, -20.0, 20.0)))).astype(np.float32)
                    cand_fp_u8 = _cand_fp_u8_for_bag(valid_cands, retriever)

                if observation_binding is not None:
                    observations.complete_retrieval(valid_cands, spec2fp_scorer, q_enc, cand_fp_u8, s2_prob)
                cand_phys_extra = build_cand_phys_extra_12_from_cands(
                    valid_cands,
                    log_p_ppm=lp_ppm,
                    log_p_iso=lp_iso,
                    s2fp_prob=s2_prob,
                    cand_fp_u8=cand_fp_u8,
                )
                ctx_feat = build_ctx_feat_24_from_cands(valid_cands)

                fmap: dict[str, int] = {}
                forms_v = [str(c.get("formula") or "") for c in valid_cands]
                formula_ids = np.fromiter((fmap.setdefault(f, len(fmap)) for f in forms_v), dtype=np.int64, count=len(valid_cands))
                is_gen = np.fromiter(
                    (float(c.get("is_c3") or 0.0) > 0.5 for c in valid_cands), dtype=np.bool_, count=len(valid_cands)
                )
                # Defensive Rule-5 lock
                if np.any(is_gen):
                    ctx_feat[is_gen, 1] = 0.0
                cand_ik14 = tuple(str(c.get("ik14") or c.get("metric_key") or "")[:14].upper() for c in valid_cands)
                bag_formula = Counter(forms_v).most_common(1)[0][0] if any(forms_v) else ""

                jbag = JointBagSpec(
                    cand_mc_rows=np.asarray(mc_rows_l, dtype=np.int64),
                    formula_ids=formula_ids,
                    scan_ids=bag_sids[i],
                    target=-1,
                    cand_ik14=cand_ik14,
                    bag_formula=bag_formula,
                    owner_id=bag.molecule_id,
                    fold_id=-1,
                    weight=1.0,
                    cand_phys_extra=cand_phys_extra,
                    ctx_feat=ctx_feat,
                    is_gen=is_gen,
                    templates=tmpls,
                    scan_raw_mz=bag_raw_mzs[i],
                    scan_suppressed_mz=None,
                    scan_instrument_ids=bag_inst_ids[i],
                )
                if observation_binding is not None:
                    jbag = observations.seal(jbag, observation_binding)
                joint_bags.append(jbag)
                joint_bag_local_idxs.append(i)
                joint_bag_valid_cands.append(valid_cands)
                n_cands_total += len(valid_cands)
                max_slate_size = max(max_slate_size, len(valid_cands))
                n_c3_total += int(np.sum(is_gen))
                timings["context_pack_wall_s"] += time.perf_counter() - t_ctx

            with full_slate_inference(joint_model, joint_bags) as k_cap:
                if slate_capture is not None:
                    required = [i for i in range(len(chunk_bags)) if i not in empty_scans]
                    if past_deadline or joint_bag_local_idxs != required:
                        raise ValueError("Slate capture requires a complete query roster without deadline skips")
                    slate_capture.add_chunk(
                        joint_bags, joint_bag_valid_cands, packed_spec, mk_fn, mol_cache_mgr.smi_to_row,
                        k_cap=k_cap, empty_scans=empty_scans,
                    )
                    if assembly_only:
                        continue

                # 7. JointForwardPairformerV33 eval() no_grad() full-slate scoring
                scored_by_local: dict[int, tuple[list[dict[str, Any]], dict[str, np.ndarray]]] = {}
                if joint_bags and not past_deadline:
                    t_js = time.perf_counter()
                    with trace_model(
                        joint_model, joint_bags, [b.owner_id for b in joint_bags],
                        trace.model if trace is not None else None,
                    ):
                        j_outs, j_stats = score_joint_bags_v33(
                            joint_model,
                            joint_bags,
                            ms_view,
                            packed_spec,
                            batch_size=joint_batch_size,
                            amp_dtype=amp_dtype,
                            strict_no_failsafe=strict_no_failsafe,
                        )
                    timings["joint_score_wall_s"] += time.perf_counter() - t_js
                    n_fp32_fallbacks += int(j_stats["n_fp32_fallbacks"])
                    n_oom_bisections += int(j_stats["n_oom_bisections"])
                    for loc_i, v_cands, res_i in zip(joint_bag_local_idxs, joint_bag_valid_cands, j_outs, strict=True):
                        if res_i is not None:
                            scored_by_local[loc_i] = (v_cands, res_i)

            # 8. Finalize top-25 unique canonical metric_keys per query (or fail-safe if needed)
            for i, (bag, asm) in enumerate(zip(chunk_bags, assembled_list, strict=True)):
                if i in empty_scans:
                    # The CSV still needs 25 guesses. None is a scored proposal.
                    padding = guarantee_unique_top_k([], top_k=top_k, mk_fn=mk_fn, strip_stereo=True)
                    rows_out.append((bag.molecule_id, padding))
                elif i in scored_by_local:
                    v_cands, res_i = scored_by_local[i]
                    lt = res_i["ll_total"]
                    lp = res_i["ll_phys"]
                    dc = res_i["delta_ctx"]
                    lf = res_i["ll_fwd"]
                    ll_total_means.append(float(np.mean(lt)))
                    ll_phys_means.append(float(np.mean(lp)))
                    delta_ctx_means.append(float(np.mean(dc)))
                    ll_fwd_means.append(float(np.mean(lf)))
                    top_smis = rank_joint_predictions_top_k(v_cands, lt, lp, top_k=top_k, mk_fn=mk_fn)
                    rows_out.append((bag.molecule_id, top_smis))
                    if per_query_diag_out is not None:
                        per_query_diag_out.append(
                            {
                                "molecule_id": bag.molecule_id,
                                "n_cands": len(v_cands),
                                "n_c3": int(sum(1 for c in v_cands if float(c.get("is_c3") or 0.0) > 0.5)),
                                "ll_total_max": round(float(np.max(lt)), 4),
                                "ll_phys_max": round(float(np.max(lp)), 4),
                                "delta_ctx_std": round(float(np.std(dc)), 4),
                                "ll_fwd_max": round(float(np.max(lf)), 4),
                            }
                        )
                else:
                    if strict_no_failsafe and (asm is not None and len(asm["cands"]) > 0 and bag_sids[i].size > 0):
                        raise RuntimeError(f"FAIL-CLOSED: Joint scoring produced no result for {bag.molecule_id}")
                    n_fallbacks += 1
                    errors.append(f"{bag.molecule_id}[fallback]: no_joint_score")
                    cands_fb = asm["cands"] if asm is not None else []
                    lp_iso_fb, lp_ppm_fb = (
                        compute_bag_iso_ppm_scores(bag, cands_fb, asm.get("iso_obs"), ppm_offset=ppm_offset, sigma_ppm=sigma_ppm)
                        if (asm is not None and cands_fb)
                        else (None, None)
                    )
                    ll_fb = p1_ll_list[i] if (asm is not None and p1_ll_list[i].size == len(cands_fb)) else None
                    fb_smis = _failsafe_rank_v33(
                        cands_fb,
                        ll_fwd=ll_fb,
                        log_p_iso=lp_iso_fb,
                        log_p_ppm=lp_ppm_fb,
                        top_k=top_k,
                        mk_fn=mk_fn,
                    )
                    rows_out.append((bag.molecule_id, fb_smis))

        # 9. Atomic competition submission.csv write
        written_path = None
        if not assembly_only:
            t_csv = time.perf_counter()
            written_path = write_submission_csv_atomic(rows_out, output_csv, top_k=top_k)
            timings["csv_write_wall_s"] = time.perf_counter() - t_csv
        if shared and training_cache_binding(mol_cache_mgr.view()) != slate_capture.binding:
            raise ValueError("Training cache changed during export")
    finally:
        mol_cache_mgr.close()

    iso_report = iso_replay.receipt() if iso_replay is not None else None
    if slate_capture is not None:
        if errors or n_fallbacks or n_fp32_fallbacks or n_deadline_skips:
            raise ValueError("Refusing to certify a degraded slate replay")
        slate_capture.finish([bag.molecule_id for bag in bags])
    total_wall_s = time.perf_counter() - t_start
    return {
        "n_queries": len(bags) if assembly_only else len(rows_out),
        **({"scan_selection": scan_selection} if scan_selection is not None else {}),
        **({"isorefine_sampling": iso_report} if iso_report is not None else {}),
        **({"disable_alt_hyps": True} if disable_alt_hyps else {}),
        **({"n_alt_pass1": n_alt_pass1} if slate_capture is not None or disable_alt_hyps else {}),
        "assembly_only": assembly_only,
        "n_fallbacks": int(n_fallbacks),
        "n_fp32_fallbacks": int(n_fp32_fallbacks),
        "n_oom_bisections": int(n_oom_bisections),
        "n_deadline_skips": int(n_deadline_skips),
        "n_cands_total": int(n_cands_total),
        **({"n_writer_added": n_writer_added} if writer_offers is not None else {}),
        "max_slate_size": max_slate_size,
        "n_empty_support": len(slate_capture.empty_scan_ids) if slate_capture is not None else 0,
        "n_c3_total": int(n_c3_total),
        "n_templates_total": int(n_templates_total),
        "n_pass1_instances": int(n_pass1_instances),
        "ppm_offset": round(float(ppm_offset), 4),
        "sigma_ppm": round(float(sigma_ppm), 4),
        "ppm_n_matches": int(ppm_n_matches),
        "mean_ll_total": round(float(np.mean(ll_total_means)), 4) if ll_total_means else 0.0,
        "mean_ll_phys": round(float(np.mean(ll_phys_means)), 4) if ll_phys_means else 0.0,
        "mean_delta_ctx": round(float(np.mean(delta_ctx_means)), 4) if delta_ctx_means else 0.0,
        "mean_ll_fwd": round(float(np.mean(ll_fwd_means)), 4) if ll_fwd_means else 0.0,
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "peak_vram_mb": round(_peak_vram_mb(eff_device), 1),
        "device": str(eff_device),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "fp32",
        "timings_s": {k: round(float(v), 3) for k, v in timings.items()},
        "total_wall_s": round(float(total_wall_s), 3),
        "errors": errors,
        "output_csv": str(written_path) if written_path else None,
    }
