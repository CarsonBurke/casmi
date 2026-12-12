#!/usr/bin/env python3
"""Production End-to-End Joint Trainer for ``JointForwardPairformerV33``.

Trains ``ForwardPhysicsV5`` (Forward-v10) LIVE inside ``BilateralPairformerV33`` with gradients
flowing end-to-end from the listwise union-ranking loss through ``h_post(c, p)``, ``peak_ll``,
``p_pred``, and 6-ch posterior attribution straight back into Forward's atom/bond GNN, cascade DAG,
and local FG reactivity weights.

Key Features:
  - Hybrid ``K_grad / K_nograd`` training with bitwise-identical numerics (``identical_numerics=True``)
    and label-blind dynamic ``K_grad`` selection (``top K_top`` + uniform random fill).
  - Separate LR param groups: Forward GNN (``--fwd-gnn-lr``), Forward head (``--fwd-head-lr``),
    Pairformer NorMuon (``--muon-lr``) + AdamW (``--pairformer-lr``).
  - Per-step linear warmup + WSD / cosine decay, ``--grad-accum``, gradient clipping, BF16 AMP,
    EMA (``--ema-decay``), and L2-SP anchor with separate GNN multiplier (``--l2sp-gnn-mult``).
  - Exact detached-vs-joint apples-to-apples ablation via ``--freeze-forward`` and structure-prior
    guard via ``--freeze-gnn-embed``.
  - All mandatory owner-disjoint validation gates:
      1. ``eval``: full-context, cleared-prior, pure Stream-A, and live Forward ranking metrics.
      2. ``joint_sf_swap``: FULL JOINT (Forward + Pairformer) same-formula query-swap AUROC <= 0.52.
      3. ``train_truth_rival_bias``: training-truth ``ik14`` rival bias <= 0.15 nats.
      4. ``k_grad_probe_auc``: exact 0.0 bitwise parity & linear probe AUROC <= 0.52.
  - ``--profile-serve-latency``: benchmarks ``eval()`` + ``torch.no_grad()`` serve latency on ``K_total``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import resource
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any

_WT_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_WT_ROOT / "src"), str(_WT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from casmi.e2s.kpack import PackedSpectra
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
from casmi.molstore import Heavy3CutMolStore, MolStore, mol_cache
from casmi.oof_folds import (
    load_eval_panel_exclusions,
    norm_ik14_bytes,
    normalize_eval_panel_paths,
    oof_fold_for_skel_or_ik14,
    resolve_ik14_to_skel,
    verify_zero_overlap,
)
from casmi.v33.async_pack import (
    AsyncJointBatchPrefetcher,
    budgeted_slices,
    build_budgeted_batches,
    candidate_scan_work,
)
from casmi.v33.bilateral_packer import (
    DEFAULT_MAX_ABSENT_PEAKS,
    DEFAULT_MAX_OBS_PEAKS,
    DEFAULT_MAX_TMPL_PEAKS,
    DEFAULT_N_TEMPLATES,
    DEFAULT_SKETCH_DIM,
    TemplateSpectrum,
)
from casmi.v33.bilateral_pairformer import (
    CONTEXT_MODES,
    BilateralPairformerConfig,
    ModelEMA,
    V33OptimizerBundle,
    compute_lr_scale,
)
from casmi.v33.exchange import ExchangeEpoch, ExchangePool
from casmi.v33.forward_scoring import _extract_excluded_folds_from_cfg
from casmi.v33.joint_forward_pairformer import (
    ForwardL2SPAnchor,
    JointBagSpec,
    JointForwardPairformerConfig,
    JointForwardPairformerV33,
    audit_hybrid_vs_full_gradient_parity,
    audit_joint_same_formula_swap,
    audit_k_grad_numerics_parity,
    audit_train_truth_rival_bias,
    build_joint_v33_optimizers,
    evaluate_joint_v33_cleared_prior,
    joint_v33_loss,
    prewarm_mol_group_sizes,
)
from casmi.v33.validation_gates import check_all_validation_gates  # noqa: E402
from scripts.v33.verify_blind_split import verify_arm_a_split


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _strip_compiled_prefix(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("_orig_mod."): v for k, v in sd.items()}


def _load_joint_start(model: JointForwardPairformerV33, checkpoint: Mapping[str, Any]) -> None:
    """Warm-start both matched arms at the exact plain checkpoint predictions."""
    weights = checkpoint.get("ema_model_state_dict") or checkpoint.get("model_state_dict") or checkpoint
    sd = _strip_compiled_prefix(weights)
    cfg = checkpoint.get("joint_cfg")
    if (cfg or {}).get("precursor_physics") != model.joint_cfg.precursor_physics:
        raise ValueError("Initializer precursor physics differs from training")
    if (cfg or {}).get("a1_context") != model.joint_cfg.a1_context:
        raise ValueError("Initializer A1 context differs from training")
    if model.joint_cfg.observations:
        from casmi.v33.observations import checkpoint as observation_checkpoint

        if not cfg or observation_checkpoint(checkpoint) is None:
            raise ValueError("Fresh warm starts require the same measurement policy")
    branch = model.pairformer.cleavage
    prefix = "pairformer.cleavage."
    if (
        branch is not None
        and isinstance(cfg, Mapping)
        and cfg.get("cleavage_mode", "off") == "off"
        and not any(k.startswith(prefix) for k in sd)
    ):
        # Train a new residual from zero. Missing inherited parameters and
        # incomplete trained branches must still fail the strict load.
        torch.nn.init.zeros_(branch.update[-1].weight)
        sd.update({prefix + k: v for k, v in branch.state_dict().items()})
    model.load_state_dict(sd, strict=True)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def list_bag_shards(paths: Sequence[str | Path]) -> list[Path]:
    shards: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            shards.append(p)
        elif p.is_dir():
            found: list[Path] = []
            for pat in ("part-*.pt", "chunk_*.pt", "*.pt"):
                found = sorted(p.glob(pat))
                if found:
                    break
            if not found:
                raise FileNotFoundError(f"No .pt bag shards found in {p}")
            shards.extend(found)
        else:
            raise FileNotFoundError(f"Bag path does not exist: {p}")
    return shards


def _coerce_template(raw: Any) -> TemplateSpectrum:
    if isinstance(raw, TemplateSpectrum):
        return raw
    return TemplateSpectrum(
        mz=np.asarray(raw["mz"], dtype=np.float64),
        intensity=np.asarray(raw["intensity"], dtype=np.float32),
        precursor_mz=float(raw["precursor_mz"]),
        sim=float(raw.get("sim", 0.5)),
        dpmz=float(raw["dpmz"]) if raw.get("dpmz") is not None else None,
        sketch=np.asarray(raw["sketch"], dtype=np.float32) if raw.get("sketch") is not None else None,
    )


def _coerce_bag(raw: Any) -> JointBagSpec:
    if isinstance(raw, JointBagSpec):
        return raw
    d = dict(raw)
    tmpls = d.get("templates")
    if tmpls is not None:
        tmpls = [_coerce_template(t) for t in tmpls]
    ik14 = d.get("cand_ik14")
    if ik14 is not None:
        ik14 = tuple(str(x) for x in ik14)
    return JointBagSpec(
        cand_mc_rows=np.asarray(d["cand_mc_rows"], dtype=np.int64),
        formula_ids=np.asarray(d["formula_ids"], dtype=np.int64),
        scan_ids=np.asarray(d["scan_ids"], dtype=np.int64),
        target=int(d.get("target", -1)),
        cand_ik14=ik14,
        bag_formula=str(d.get("bag_formula", "")),
        owner_id=str(d.get("owner_id", "")),
        fold_id=int(d.get("fold_id", -1)) if d.get("fold_id") is not None else -1,
        weight=float(d.get("weight", 1.0)),
        cand_phys_extra=np.asarray(d["cand_phys_extra"], dtype=np.float32) if d.get("cand_phys_extra") is not None else None,
        ctx_feat=np.asarray(d["ctx_feat"], dtype=np.float32) if d.get("ctx_feat") is not None else None,
        is_gen=np.asarray(d["is_gen"], dtype=np.bool_) if d.get("is_gen") is not None else None,
        templates=tmpls,
        scan_raw_mz=d.get("scan_raw_mz"),
        scan_suppressed_mz=d.get("scan_suppressed_mz"),
        scan_instrument_ids=np.asarray(d["scan_instrument_ids"], dtype=np.int64) if d.get("scan_instrument_ids") is not None else None,
    )


def load_joint_bags(
    shard_path: Path, *, exchange_pool: ExchangePool | None = None, reach_audit: Any = None,
    audit_training_input: bool = False, validation_input: bool = False,
    validation_a1_context: str | None = None,
    validation_precursor_physics: str | None = None,
) -> list[JointBagSpec]:
    blob = torch.load(shard_path, map_location="cpu", weights_only=False)
    binding = blob.get("training_cache") if isinstance(blob, dict) else None
    if validation_input and binding is not None:
        raise ValueError("Training-only shared export cannot be a validation input")
    if audit_training_input and binding != getattr(reach_audit, "binding", None):
        raise ValueError("Shared full-slate training requires its matching --reach-manifest even at --w-outside=0")
    items = blob["bags"] if isinstance(blob, dict) and "bags" in blob else blob
    bags = [_coerce_bag(item) for item in items]
    meta = blob.get("bag_meta") if isinstance(blob, dict) else None
    if audit_training_input and reach_audit is None and any(m.get("precursor_physics") for m in (meta or [])):
        raise ValueError("Precursor physics training requires an authenticated --reach-manifest")
    if validation_input and (
        (validation_precursor_physics and (not meta or len(meta) != len(bags)))
        or any(m.get("precursor_physics") != validation_precursor_physics for m in (meta or []))
    ):
        raise ValueError("Validation precursor physics differs from training")
    if audit_training_input and reach_audit is None and any(m.get("a1_context") for m in (meta or [])):
        raise ValueError("Versioned A1 training requires an authenticated --reach-manifest")
    if validation_input and (
        (validation_a1_context and (not meta or len(meta) != len(bags)))
        or any(m.get("a1_context") != validation_a1_context for m in (meta or []))
    ):
        raise ValueError("Validation A1 context differs from training")
    if reach_audit is not None:
        reach_audit.observe(shard_path, bags, meta)
    if exchange_pool is not None:
        if meta is None or len(meta) != len(bags):
            raise ValueError(f"Exchange requires aligned bag_meta in {shard_path}")
        for bag, details in zip(bags, meta, strict=True):
            exchange_pool.add(bag, details)
    return bags


def load_packed_spectra(path: str | Path) -> PackedSpectra:
    p = Path(path)
    if p.suffix == ".pt":
        blob = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(blob, PackedSpectra):
            return blob
        return PackedSpectra(**blob)
    if hasattr(PackedSpectra, "load"):
        return PackedSpectra.load(p)
    raise ValueError(f"Unsupported PackedSpectra path: {p}")


def _validation_inputs(
    args: argparse.Namespace,
    val_shards: Sequence[Path],
    train_spectra: PackedSpectra,
    blind_split_sha256: str | None,
) -> tuple[list[JointBagSpec], PackedSpectra]:
    """Resolve the measurement namespace before any validation or latency probe.

    An export assigns compact, zero-based scan offsets from scratch. An offset
    can exist in both stores while naming entirely different measurements.
    Arm A is exceptional because its split binds a single shared store.
    """
    path = args.val_spectra_store
    if not val_shards:
        if path:
            raise ValueError("--val-spectra-store requires --val-bags")
        return [], train_spectra
    distinct = bool(path and Path(path).resolve() != Path(args.spectra_store).resolve())
    if blind_split_sha256 and distinct:
        raise ValueError("Arm A validation must use the registered spectra store")
    if args.reach_manifest and not distinct:
        raise ValueError("Export-local scan offsets require a separate --val-spectra-store with --val-bags")
    spectra = load_packed_spectra(path) if distinct else train_spectra
    bags = [
        bag for p in val_shards
        for bag in load_joint_bags(
            p, validation_input=True, validation_a1_context=getattr(args, "a1_context", None),
            validation_precursor_physics=getattr(args, "precursor_physics", None),
        )
    ]
    if not bags:
        raise ValueError("No validation bags in the input shards")
    ids = np.concatenate([b.scan_ids for b in bags])
    if (
        spectra.kept is None or any(not len(b.scan_ids) for b in bags)
        or np.any(ids < 0) or np.any(ids >= len(spectra.kept)) or not spectra.kept[ids].all()
    ):
        raise ValueError("Validation scans missing from the validation spectra store")
    return bags, spectra


def load_forward_checkpoint(ckpt_path: str | Path, device: torch.device) -> ForwardPhysicsV5:
    """Load a ``ForwardPhysicsV5`` checkpoint (flat or nested ``config.model`` + sibling ``config.json``) strictly."""
    ckpt_p = Path(ckpt_path)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    if not isinstance(ck, Mapping):
        raise ValueError(f"Forward checkpoint {ckpt_p} must be a dict")

    raw_cfg: dict[str, Any] = {}
    sib = ckpt_p.parent / "config.json"
    if sib.is_file():
        raw_cfg = json.loads(sib.read_text(encoding="utf-8"))
    if isinstance(ck.get("config"), Mapping):
        merged = dict(raw_cfg)
        merged.update(ck["config"])
        if isinstance(raw_cfg.get("model"), Mapping) and isinstance(ck["config"].get("model"), Mapping):
            m = dict(raw_cfg["model"])
            m.update(ck["config"]["model"])
            merged["model"] = m
        raw_cfg = merged
    if not raw_cfg:
        raise ValueError(f"Forward checkpoint {ckpt_p} missing 'config' (and no sibling config.json)")

    model_cfg = dict(raw_cfg.get("model", raw_cfg))
    adducts = tuple(str(a) for a in (raw_cfg.get("adducts") or model_cfg.get("adducts") or ()))
    if "adducts" in model_cfg and isinstance(model_cfg["adducts"], list):
        model_cfg["adducts"] = tuple(str(a) for a in model_cfg["adducts"])
    if bool(model_cfg.get("use_isotope_envelope", False)) and not model_cfg.get("adducts") and adducts:
        model_cfg["adducts"] = adducts
    if adducts and "n_adducts" not in model_cfg:
        model_cfg["n_adducts"] = len(adducts)

    valid_names = {f.name for f in fields(PhysicsV5Config)}
    cfg_clean = {k: v for k, v in model_cfg.items() if k in valid_names}
    cfg = PhysicsV5Config(**cfg_clean)
    model = ForwardPhysicsV5(cfg).to(device)

    sd = None
    for key in ("weights", "ema_model_state_dict", "ema", "model_state_dict", "model", "state_dict"):
        cand_sd = ck.get(key)
        if isinstance(cand_sd, Mapping) and cand_sd:
            sd = cand_sd
            break
    if sd is None:
        raise ValueError(f"Forward checkpoint {ckpt_p} missing weights/ema/model_state_dict")
    model.load_state_dict(_strip_compiled_prefix(sd), strict=True)
    return model


def _read_forward_ckpt_metadata(ckpt_path: str | Path) -> dict[str, Any]:
    """Read sibling config.json + checkpoint metadata dicts without loading weights onto GPU."""
    ckpt_p = Path(ckpt_path)
    meta: dict[str, Any] = {"ckpt_path": str(ckpt_p), "raw_cfg": {}, "ckpt_dict": {}}
    sib = ckpt_p.parent / "config.json"
    if sib.is_file():
        meta["raw_cfg"] = json.loads(sib.read_text(encoding="utf-8"))
        meta["config_json"] = str(sib)
    if ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        if isinstance(ck, Mapping):
            meta["ckpt_dict"] = {
                k: v for k, v in ck.items() if k not in ("weights", "model_state_dict", "ema_model_state_dict", "optimizer_state_dict")
            }
    return meta


def _extract_oof_details(raw_cfg: Mapping[str, Any], *, source_label: str) -> dict[str, Any]:
    """Extract excluded_folds, n_folds, eval_excluded_owners, and eval panel paths from a Forward config."""
    excluded_folds = _extract_excluded_folds_from_cfg(raw_cfg, source_label=source_label)
    oof_blocks: list[Mapping[str, Any]] = []
    if isinstance(raw_cfg.get("oof_exclusion"), Mapping):
        oof_blocks.append(raw_cfg["oof_exclusion"])
    rp = (raw_cfg.get("data_summary") or {}).get("real_pool") if isinstance(raw_cfg.get("data_summary"), Mapping) else None
    if isinstance(rp, Mapping) and isinstance(rp.get("oof_exclusion"), Mapping):
        oof_blocks.append(rp["oof_exclusion"])

    n_folds = int(raw_cfg.get("n_skeleton_folds", 4) or 4)
    eval_excluded_owners = int(raw_cfg.get("eval_excluded_owners", 0) or 0)
    panel_paths: list[Path] = list(
        normalize_eval_panel_paths(raw_cfg.get("exclude_eval_panels") or raw_cfg.get("exclude_eval_panel"))
    )
    has_oof_block = bool(excluded_folds) or bool(oof_blocks) or (eval_excluded_owners > 0) or bool(panel_paths)
    for blk in oof_blocks:
        if blk.get("n_skeleton_folds") is not None:
            n_folds = int(blk["n_skeleton_folds"])
        if blk.get("eval_excluded_owners") is not None:
            eval_excluded_owners = max(eval_excluded_owners, int(blk["eval_excluded_owners"]))
        for pk in ("exclude_eval_panels", "exclude_eval_panel"):
            if blk.get(pk):
                for p in normalize_eval_panel_paths(blk.get(pk)):
                    if p not in panel_paths:
                        panel_paths.append(p)
    return {
        "has_oof_block": has_oof_block,
        "excluded_folds": set(excluded_folds),
        "n_skeleton_folds": max(1, int(n_folds)),
        "eval_excluded_owners": int(eval_excluded_owners),
        "exclude_eval_panels": panel_paths,
        "init_ckpt": raw_cfg.get("init_ckpt"),
    }


def collect_forward_pretrain_truth_ik14s(forward_ckpt_path: str | Path) -> tuple[set[str], list[str]]:
    """Collect Forward pretrain truth ik14s from checkpoint metadata or sibling files if present."""
    ckpt_p = Path(forward_ckpt_path)
    meta = _read_forward_ckpt_metadata(ckpt_p)
    found: set[str] = set()
    sources: list[str] = []

    def _harvest_mapping(m: Mapping[str, Any], label: str) -> None:
        raw_list = m.get("train_truth_ik14s") or m.get("pretrain_truth_ik14s")
        if isinstance(raw_list, (list, tuple, set)):
            n0 = len(found)
            for item in raw_list:
                tok = str(item).strip()
                if tok:
                    found.add(tok)
            if len(found) > n0:
                sources.append(f"{label}:list")
        raw_file = m.get("train_truth_ik14_file") or m.get("pretrain_truth_ik14_file")
        if isinstance(raw_file, str) and raw_file.strip():
            fp = Path(raw_file.strip())
            if fp.is_file():
                for line in fp.read_text(encoding="utf-8").splitlines():
                    tok = line.strip()
                    if tok:
                        found.add(tok)
                sources.append(str(fp))

    if isinstance(meta.get("ckpt_dict"), Mapping):
        _harvest_mapping(meta["ckpt_dict"], str(ckpt_p))
        if isinstance(meta["ckpt_dict"].get("config"), Mapping):
            _harvest_mapping(meta["ckpt_dict"]["config"], f"{ckpt_p}:config")
    if isinstance(meta.get("raw_cfg"), Mapping):
        _harvest_mapping(meta["raw_cfg"], meta.get("config_json", str(ckpt_p)))

    for sib_name in ("train_truth_ik14s.txt", "train_truth_ik14.txt"):
        sp = ckpt_p.parent / sib_name
        if sp.is_file():
            for line in sp.read_text(encoding="utf-8").splitlines():
                tok = line.strip()
                if tok:
                    found.add(tok)
            sources.append(str(sp))

    return found, sources


def _resolve_isomers_dir(isomers_dir: str | Path | None, *, allow_unverified: bool = False) -> Path | None:
    """Resolve ``isomers_dir`` fail-closed (never silently skip skeleton checks unless ``allow_unverified``)."""
    raw = "auto" if isomers_dir is None else str(isomers_dir).strip()
    if not raw or raw.lower() == "none":
        if allow_unverified:
            return None
        raise RuntimeError(
            "FAIL-CLOSED: --isomers-dir none skips mandatory skeleton-disjoint verification! "
            "Provide --isomers-dir PATH, or pass --allow-unverified-forward-ckpt ONLY for synthetic smoke tests."
        )
    if raw.lower() == "auto":
        cand = Path("data/e2s/isomers")
        if (cand / "ik14.npy").is_file() and (cand / "skel.npy").is_file():
            return cand
        if allow_unverified:
            return None
        raise RuntimeError(
            f"FAIL-CLOSED: default isomers dir {cand} is missing ik14.npy or skel.npy! "
            "Pass --isomers-dir PATH for mandatory skeleton-disjoint verification "
            "(or --allow-unverified-forward-ckpt ONLY for synthetic smoke tests)."
        )
    cand = Path(raw)
    if not ((cand / "ik14.npy").is_file() and (cand / "skel.npy").is_file()):
        raise RuntimeError(f"FAIL-CLOSED: requested --isomers-dir {cand} is missing ik14.npy or skel.npy!")
    return cand


def _resolve_existing_panel_paths(panel_paths: Sequence[Path]) -> list[Path]:
    out: list[Path] = []
    for p in panel_paths:
        if p.is_file():
            out.append(p)
        elif (_WT_ROOT / p).is_file():
            out.append(_WT_ROOT / p)
    return out


def verify_joint_split_and_forward_ckpt_disjointness(
    train_bags: Iterable[JointBagSpec],
    val_bags: Sequence[JointBagSpec],
    forward_ckpt_path: str | Path,
    *,
    isomers_dir: str | Path | None = None,
    allow_unverified_forward_ckpt: bool = False,
    allow_in_sample_forward_train: bool = False,
    val_panel_excluded_in_ckpt: bool = False,
    reach_truths: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fail-closed owner / ik14 / skeleton disjointness + Forward checkpoint fold/panel audit.

    Enforces (fail-closed):
      1. Every train and val bag MUST have non-empty ``owner_id`` and valid ``cand_ik14`` (no silent skips!).
      2. ``train_owners ∩ val_owners == ∅`` AND ``train_truth_ik14 ∩ val_truth_ik14 == ∅``.
      3. Mandatory skeleton disjointness via ``casmi.oof_folds`` (missing ``isomers_dir`` raises ``RuntimeError``
         unless ``allow_unverified_forward_ckpt=True``).
      4. Val-vs-Forward exclusion: val bags MUST be strictly held out from Forward's training set — either
         every val fold is in Forward's ``excluded_folds``, OR every val truth ``ik14`` (and non-zero skeleton)
         is verified to be inside Forward's ``exclude_eval_panels`` on disk (with ``eval_excluded_owners > 0``).
         ALWAYS fails closed on val overlap!
      5. Train-vs-Forward relationship: fails closed if train folds overlap Forward's training folds unless
         ``allow_in_sample_forward_train=True`` (explicitly distinguishing OOF fold ckpts from full-data S1).
    """
    train_owners: set[str] = set()
    train_ik14_list: list[bytes] = []
    train_bag_meta: list[tuple[int, bytes]] = []
    n_train_bags = 0
    for idx, b in enumerate(train_bags):
        n_train_bags += 1
        oid = str(b.owner_id).strip()
        if not oid:
            raise RuntimeError(f"FAIL-CLOSED: train bag #{idx} has empty owner_id!")
        train_owners.add(oid)
        n_cands = int(len(b.cand_mc_rows))
        if b.cand_ik14 is None or len(b.cand_ik14) != n_cands:
            raise RuntimeError(
                f"FAIL-CLOSED: train bag #{idx} (owner={oid!r}) is missing cand_ik14 "
                f"(got {None if b.cand_ik14 is None else len(b.cand_ik14)}, expected {n_cands})!"
            )
        ik_b = b""
        if 0 <= b.target < n_cands:
            ik_b = norm_ik14_bytes(str(b.cand_ik14[b.target]))
            if not ik_b:
                raise RuntimeError(f"FAIL-CLOSED: train bag #{idx} (owner={oid!r}) has empty truth cand_ik14!")
            train_ik14_list.append(ik_b)
        if reach_truths is not None:
            # A missed answer still supervises the model. Audit raw and
            # competition identities without putting the truth in its inputs.
            canonical = norm_ik14_bytes(reach_truths[oid])
            train_ik14_list.append(canonical)
            ik_b = ik_b or canonical
        train_bag_meta.append((int(b.fold_id), ik_b))

    val_owners: set[str] = set()
    val_ik14_list: list[bytes] = []
    val_bag_meta: list[tuple[int, bytes]] = []
    for idx, b in enumerate(val_bags):
        oid = str(b.owner_id).strip()
        if not oid:
            raise RuntimeError(f"FAIL-CLOSED: val bag #{idx} has empty owner_id!")
        val_owners.add(oid)
        n_cands = int(len(b.cand_mc_rows))
        if b.cand_ik14 is None or len(b.cand_ik14) != n_cands:
            raise RuntimeError(
                f"FAIL-CLOSED: val bag #{idx} (owner={oid!r}) is missing cand_ik14 "
                f"(got {None if b.cand_ik14 is None else len(b.cand_ik14)}, expected {n_cands})!"
            )
        ik_b = b""
        if 0 <= b.target < n_cands:
            ik_b = norm_ik14_bytes(str(b.cand_ik14[b.target]))
            if not ik_b:
                raise RuntimeError(f"FAIL-CLOSED: val bag #{idx} (owner={oid!r}) has empty truth cand_ik14!")
            val_ik14_list.append(ik_b)
        val_bag_meta.append((int(b.fold_id), ik_b))

    # 1. Owner disjointness
    owner_overlap = sorted(train_owners & val_owners)
    if owner_overlap:
        raise RuntimeError(
            f"FAIL-CLOSED: train and val share {len(owner_overlap)} owner_id(s): {owner_overlap[:8]}!"
        )

    # 2. Truth ik14 disjointness
    train_ik_set = set(train_ik14_list)
    val_ik_set = set(val_ik14_list)
    ik_overlap = sorted(train_ik_set & val_ik_set)
    if ik_overlap:
        sample = [x.decode("ascii", errors="ignore") for x in ik_overlap[:8]]
        raise RuntimeError(
            f"FAIL-CLOSED: train and val share {len(ik_overlap)} truth ik14(s): {sample}!"
        )

    # 3. Skeleton disjointness via casmi.oof_folds (fail-closed if isomers_dir missing unless allow_unverified!)
    iso_dir = _resolve_isomers_dir(isomers_dir, allow_unverified=allow_unverified_forward_ckpt)
    skeleton_checked = False
    train_skel_map: dict[bytes, int] = {}
    val_skel_map: dict[bytes, int] = {}
    if iso_dir is not None and (train_ik_set or val_ik_set):
        t_uniq = np.asarray(sorted(train_ik_set), dtype="S14")
        v_uniq = np.asarray(sorted(val_ik_set), dtype="S14")
        t_sk, v_sk = resolve_ik14_to_skel([t_uniq, v_uniq], isomers_dir=iso_dir)
        train_skel_map = {bytes(k): int(s) for k, s in zip(t_uniq.tolist(), t_sk.tolist(), strict=True)}
        val_skel_map = {bytes(k): int(s) for k, s in zip(v_uniq.tolist(), v_sk.tolist(), strict=True)}
        if len(t_uniq) > 0 and len(v_uniq) > 0:
            val_sk_nonzero = {int(s) for s in v_sk.tolist() if int(s) != 0}
            verify_zero_overlap(
                t_uniq,
                t_sk,
                val_ik_set,
                val_sk_nonzero,
                label="joint_train_vs_val",
            )
            skeleton_checked = True

    # 4. Forward checkpoint oof_exclusion metadata audit
    meta = _read_forward_ckpt_metadata(forward_ckpt_path)
    cfg_sources: list[tuple[Mapping[str, Any], str]] = []
    if isinstance(meta.get("raw_cfg"), Mapping) and meta["raw_cfg"]:
        cfg_sources.append((meta["raw_cfg"], meta.get("config_json", str(forward_ckpt_path))))
    ck_dict = meta.get("ckpt_dict")
    if isinstance(ck_dict, Mapping):
        if isinstance(ck_dict.get("config"), Mapping):
            cfg_sources.append((ck_dict["config"], f"{forward_ckpt_path}:config"))
        cfg_sources.append((ck_dict, str(forward_ckpt_path)))

    fwd_excluded_folds: set[int] = set()
    n_skeleton_folds = 4
    eval_excluded_owners = 0
    exclude_eval_panels: list[Path] = []
    has_oof_meta = False
    init_ckpt_path: str | None = None
    for src_cfg, src_lbl in cfg_sources:
        det = _extract_oof_details(src_cfg, source_label=src_lbl)
        has_oof_meta = has_oof_meta or det["has_oof_block"]
        fwd_excluded_folds |= det["excluded_folds"]
        if det["has_oof_block"]:
            n_skeleton_folds = int(det["n_skeleton_folds"])
        eval_excluded_owners = max(eval_excluded_owners, int(det["eval_excluded_owners"]))
        for p in det["exclude_eval_panels"]:
            if p not in exclude_eval_panels:
                exclude_eval_panels.append(p)
        if init_ckpt_path is None and isinstance(det["init_ckpt"], str) and det["init_ckpt"].strip():
            init_ckpt_path = det["init_ckpt"].strip()

    # Infer folds per bag (explicit bag.fold_id when >= 0, else canonical skeleton/ik14 hash).
    def _resolve_folds(bag_meta: Sequence[tuple[int, bytes]], sk_map: dict[bytes, int]) -> tuple[set[int], int]:
        folds: set[int] = set()
        n_unresolved = 0
        for f, ik_b in bag_meta:
            if f >= 0:
                folds.add(int(f))
            elif ik_b:
                sk = int(sk_map.get(ik_b, 0))
                folds.add(oof_fold_for_skel_or_ik14(ik_b, sk, n_skeleton_folds))
            else:
                n_unresolved += 1
        return folds, n_unresolved

    train_folds, _ = _resolve_folds(train_bag_meta, train_skel_map)
    val_folds, n_val_unresolved_folds = _resolve_folds(val_bag_meta, val_skel_map)

    # 4a. Verify VAL exclusion from Forward's training set (ALWAYS fail-closed on overlap!).
    val_exclusion_status = "no_val_bags"
    if val_bags:
        existing_panels = _resolve_existing_panel_paths(exclude_eval_panels)
        val_in_excluded_panels = False
        panel_check_reason = ""
        if existing_panels and val_ik_set and eval_excluded_owners > 0:
            if iso_dir is not None:
                p_ik, p_sk, _ = load_eval_panel_exclusions(existing_panels, isomers_dir=iso_dir)
                val_sk_nz = {int(s) for s in val_skel_map.values() if int(s) != 0}
                ik_cov = val_ik_set.issubset(p_ik)
                sk_cov = val_sk_nz.issubset(p_sk)
                if ik_cov and sk_cov:
                    val_in_excluded_panels = True
                else:
                    miss_ik = len(val_ik_set - p_ik)
                    miss_sk = len(val_sk_nz - p_sk)
                    panel_check_reason = f"uncovered val truths in exclude_eval_panels: miss_ik14={miss_ik}, miss_skel={miss_sk}"
            elif allow_unverified_forward_ckpt:
                # Synthetic fallback only when isomers_dir was skipped under allow_unverified_forward_ckpt
                p_ik_direct: set[bytes] = set()
                for ep in existing_panels:
                    if ep.suffix == ".json":
                        pm = json.loads(ep.read_text(encoding="utf-8"))
                        for raw_v in (pm.get("truth_ik14_by_uid") or {}).values():
                            b_ik = norm_ik14_bytes(str(raw_v))
                            if b_ik:
                                p_ik_direct.add(b_ik)
                if val_ik_set.issubset(p_ik_direct):
                    val_in_excluded_panels = True
                else:
                    panel_check_reason = f"uncovered val ik14 in panel json: {len(val_ik_set - p_ik_direct)}"
        elif val_panel_excluded_in_ckpt:
            panel_check_reason = (
                f"exclude_eval_panels={list(map(str, exclude_eval_panels))!r} has {len(existing_panels)} existing file(s) "
                f"and eval_excluded_owners={eval_excluded_owners}"
            )

        if val_panel_excluded_in_ckpt:
            if not val_in_excluded_panels:
                raise RuntimeError(
                    f"FAIL-CLOSED: --val-panel-excluded-in-ckpt could NOT verify val_bags are excluded in "
                    f"{forward_ckpt_path} ({panel_check_reason})! Mere eval_excluded_owners > 0 is insufficient; "
                    "every val truth ik14 and non-zero skeleton must be covered by Forward's exclude_eval_panels."
                )
            val_exclusion_status = "verified_eval_panel_excluded"
        elif val_in_excluded_panels:
            val_exclusion_status = "verified_eval_panel_excluded"
        elif fwd_excluded_folds:
            if not val_folds or n_val_unresolved_folds > 0:
                if not allow_unverified_forward_ckpt:
                    raise RuntimeError(
                        f"FAIL-CLOSED: {n_val_unresolved_folds} val bag(s) lack both fold_id and cand_ik14[target] "
                        f"to verify against Forward checkpoint excluded_folds={sorted(fwd_excluded_folds)}!"
                    )
                val_exclusion_status = "unverified_override"
            elif not val_folds.issubset(fwd_excluded_folds):
                overlap_folds = sorted(val_folds - fwd_excluded_folds)
                raise RuntimeError(
                    f"FAIL-CLOSED: val_bags folds {sorted(val_folds)} overlap Forward checkpoint training folds! "
                    f"Forward checkpoint {forward_ckpt_path} only excluded folds {sorted(fwd_excluded_folds)} "
                    f"(leaked val folds: {overlap_folds})."
                )
            else:
                val_exclusion_status = "verified_oof_fold_excluded"
                # Also verify Stage-1 init_ckpt parent if its config.json is available.
                if init_ckpt_path is not None:
                    init_sib = Path(init_ckpt_path).parent / "config.json"
                    if init_sib.is_file():
                        init_cfg = json.loads(init_sib.read_text(encoding="utf-8"))
                        init_folds = _extract_excluded_folds_from_cfg(init_cfg, source_label=str(init_sib))
                        if not val_folds.issubset(init_folds):
                            raise RuntimeError(
                                f"FAIL-CLOSED: Stage-1 parent {init_sib} of {forward_ckpt_path} excluded folds "
                                f"{sorted(init_folds)}, missing val folds {sorted(val_folds)}!"
                            )
        elif allow_unverified_forward_ckpt:
            val_exclusion_status = "unverified_override"
        else:
            raise RuntimeError(
                f"FAIL-CLOSED: Forward checkpoint {forward_ckpt_path} has no oof_exclusion / excluded_folds "
                f"or verified exclude_eval_panels proving val_bags are held out from Forward's training set! "
                f"Use an OOF/panel-excluded Forward checkpoint, or pass --allow-unverified-forward-ckpt ONLY for synthetic smoke tests."
            )

    # 4b. Verify TRAIN-vs-Forward fold relationship (fail-closed if train overlaps Forward training folds
    #     unless --allow-in-sample-forward-train is explicitly set!).
    train_in_sample_folds = sorted(train_folds - fwd_excluded_folds)
    if train_in_sample_folds and not allow_in_sample_forward_train and not allow_unverified_forward_ckpt:
        raise RuntimeError(
            f"FAIL-CLOSED: train_bags folds {sorted(train_folds)} overlap Forward checkpoint training folds "
            f"{train_in_sample_folds} (Forward excluded_folds={sorted(fwd_excluded_folds)})! "
            "For OOF fold checkpoints, train strictly on Forward's excluded folds; for full-data truth-only S1 "
            "checkpoints validated on strictly excluded val/panels, pass --allow-in-sample-forward-train explicitly."
        )

    train_in_fwd_excluded = sorted(train_folds & fwd_excluded_folds)
    return {
        "n_train_bags": n_train_bags,
        "n_val_bags": len(val_bags),
        "n_train_owners": len(train_owners),
        "n_val_owners": len(val_owners),
        "owner_overlap": 0,
        "n_train_truth_ik14": len(train_ik_set),
        "n_val_truth_ik14": len(val_ik_set),
        "ik14_overlap": 0,
        "skeleton_checked": skeleton_checked,
        "isomers_dir": str(iso_dir) if iso_dir is not None else None,
        "forward_ckpt": str(forward_ckpt_path),
        "forward_has_oof_meta": has_oof_meta,
        "forward_excluded_folds": sorted(fwd_excluded_folds),
        "forward_n_skeleton_folds": n_skeleton_folds,
        "forward_eval_excluded_owners": eval_excluded_owners,
        "train_folds": sorted(train_folds),
        "val_folds": sorted(val_folds),
        "train_folds_in_sample_for_forward": train_in_sample_folds,
        "train_folds_also_excluded_from_forward": train_in_fwd_excluded,
        "allow_in_sample_forward_train": bool(allow_in_sample_forward_train),
        "val_exclusion_status": val_exclusion_status,
    }


def collect_train_truth_ik14s(
    joint_ik14s: set[str],
    shard_lengths: list[int],
    extra_file: str | None = None,
    forward_ckpt_path: str | Path | None = None,
) -> tuple[set[str], dict[str, Any]]:
    """Collect truth ik14s from joint train shards + explicit file + Forward pretrain checkpoint."""
    extra_ik14s: set[str] = set()
    pretrain_ik14s: set[str] = set()
    pretrain_sources: list[str] = []

    if extra_file:
        fp = Path(extra_file)
        if not fp.is_file():
            raise FileNotFoundError(f"--train-truth-ik14-file does not exist: {fp}")
        for line in fp.read_text(encoding="utf-8").splitlines():
            tok = line.strip()
            if tok:
                extra_ik14s.add(tok)
        pretrain_sources.append(str(fp))

    if forward_ckpt_path is not None:
        ckpt_ik, ckpt_srcs = collect_forward_pretrain_truth_ik14s(forward_ckpt_path)
        pretrain_ik14s |= ckpt_ik
        pretrain_sources.extend(ckpt_srcs)

    merged = joint_ik14s | extra_ik14s | pretrain_ik14s
    meta = {
        "shard_lengths": shard_lengths,
        "n_joint_train_truth_ik14s": len(joint_ik14s),
        "n_extra_file_ik14s": len(extra_ik14s),
        "n_ckpt_pretrain_ik14s": len(pretrain_ik14s),
        "n_merged_ik14s": len(merged),
        "has_pretrain_truths": bool(extra_ik14s or pretrain_ik14s),
        "pretrain_sources": pretrain_sources,
    }
    return merged, meta


def _count_optimizer_steps(
    work: dict[Path, list[int]], *, seed: int, epochs: int, batch_size: int, accum: int, max_cand_scans: int,
) -> int:
    """Reproduce the actual shuffle on counts only, including variable batches and epoch tails."""
    if max_cand_scans <= 0:
        micro = sum(math.ceil(len(w) / batch_size) for w in work.values())
        return math.ceil(micro / accum) * epochs
    rng = random.Random(seed)
    steps = 0
    for _ in range(epochs):
        order = list(work)
        rng.shuffle(order)
        micro = 0
        for path in order:
            counts = list(work[path])
            rng.shuffle(counts)
            micro += sum(1 for _ in budgeted_slices(counts, batch_size, max_cand_scans))
        steps += math.ceil(micro / accum)
    return steps


def _clip_groups(model: JointForwardPairformerV33) -> list[list[torch.nn.Parameter]]:
    """A shared clip scale lets even a detached head change the physical update."""
    heads = [model.pairformer.stream_b]
    outside = model.pairformer.outside_head
    if outside is not None and outside.detach:
        heads.append(outside)
    separate = [[p for p in head.parameters() if p.requires_grad] for head in heads if head is not None]
    excluded = {p for params in separate for p in params}
    physical = [p for p in model.parameters() if p.requires_grad and p not in excluded]
    return [physical, *separate]


class _BagGradientWindow:
    """Accumulate microbatch means in proportion to the bags they represent.

    The scan budget and shard boundaries can shorten any microbatch. Divide by
    the nominal size on backward, then correct once when the window closes,
    before adding any exchange gradient with its own denominator.
    """

    def __init__(self, nominal_bags: int):
        self.nominal_bags = nominal_bags
        self.n_bags = self.micro_steps = 0
        self.sums: dict[str, float] = {}

    def backward(self, loss: torch.Tensor, metrics: Mapping[str, float], n_bags: int) -> None:
        (loss / (self.nominal_bags / n_bags)).backward()
        self.n_bags += n_bags
        self.micro_steps += 1
        for key, value in metrics.items():
            self.sums[key] = self.sums.get(key, 0.0) + n_bags * value

    def finish(self, model: torch.nn.Module) -> dict[str, float]:
        if self.n_bags != self.nominal_bags:
            grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if grads:
                torch._foreach_mul_(grads, self.nominal_bags / self.n_bags)
        means = {key: value / self.n_bags for key, value in self.sums.items()}
        self.n_bags = self.micro_steps = 0
        self.sums.clear()
        return means


def build_configs_from_args(args: argparse.Namespace) -> tuple[BilateralPairformerConfig, JointForwardPairformerConfig]:
    from casmi.v33.observations import PROFILE

    prior_cols = tuple(int(t.strip()) for t in str(args.prior_clear_cols).split(",") if t.strip())
    pf_cfg = BilateralPairformerConfig(
        d_model=int(args.d_model),
        n_layers=int(args.n_layers),
        n_heads=int(args.n_heads),
        d_ff=int(args.d_ff),
        dropout=float(args.dropout),
        max_obs_peaks=int(args.max_obs_peaks),
        max_absent_peaks=0 if args.no_absent_peaks else int(args.max_absent_peaks),
        separate_precursor_peak=not bool(args.no_separate_precursor),
        use_absent_peaks=not bool(args.no_absent_peaks),
        use_template_track=not bool(args.no_templates),
        use_candidate_axis=not bool(args.no_candidate_axis),
        context_mode=str(args.context_mode),
        source_odds=bool(args.source_odds),
        source_conditioned=bool(getattr(args, "source_conditioned", False)),
        sketch_dim=int(args.sketch_dim),
        frag_post_dim=int(args.frag_post_dim),
        cand_phys_dim=int(args.cand_phys_dim),
        use_cand_phys=not bool(args.no_cand_phys),
        ctx_dim=int(args.ctx_dim),
        is_c3_col_idx=int(args.is_c3_col_idx),
        np_likeness_col_idx=int(args.np_likeness_col_idx),
        prior_clear_col_indices=prior_cols,
        prior_clear_prob=float(args.prior_clear_prob),
        learn_fwd_scale=bool(args.learn_fwd_scale),
        grad_checkpoint=bool(args.grad_checkpoint),
    )
    j_cfg = JointForwardPairformerConfig(
        observations=PROFILE if getattr(args, "fresh_observations", False) else None,
        k_total=int(args.k_total),
        k_grad=int(args.k_grad),
        grad_reuse_bytes=int(args.grad_reuse_mib) << 20,
        k_top_frac=float(args.k_top_frac),
        k_grad_truth_policy=str(args.k_grad_truth_policy),
        k_grad_estimator=str(args.k_grad_estimator),
        matched_k_grad_replay=bool(args.matched_k_grad_replay),
        ordered_grid_reductions=bool(args.ordered_grid_reductions),
        cleavage_mode=str(args.cleavage_mode),
        frag_post_dim=int(args.frag_post_dim),
        identical_numerics=not bool(args.no_identical_numerics),
        freeze_forward=bool(args.freeze_forward),
        freeze_gnn_embed=bool(args.freeze_gnn_embed),
        shuffle_template_correspondence=bool(args.shuffle_template_correspondence),
        max_scans_per_bag=int(args.max_scans_per_bag),
        measured_first=getattr(args, "measured_first", False),
        max_obs_peaks=int(args.max_obs_peaks),
        max_absent_peaks=0 if args.no_absent_peaks else int(args.max_absent_peaks),
        absent_min_p_pred=float(args.absent_min_p_pred),
        absent_rank_mode=str(args.absent_rank_mode),
        max_templates=int(args.max_templates),
        max_tmpl_peaks=int(args.max_tmpl_peaks),
        separate_precursor_peak=not bool(args.no_separate_precursor),
        w_phys=float(args.w_phys),
        w_sf=float(args.w_sf),
        w_aux_nll=float(args.w_aux_nll),
        w_occ_bce=float(args.w_occ_bce),
        w_outside=float(args.w_outside),
        a1_context=getattr(args, "a1_context", None),
        precursor_physics=getattr(args, "precursor_physics", None),
        detach_outside=bool(args.detach_outside),
        w_l2sp=float(args.w_l2sp),
        l2sp_mode=str(args.l2sp_mode),
        l2sp_gnn_mult=float(args.l2sp_gnn_mult),
        residual_l2=float(args.residual_l2),
        temperature=float(args.temperature),
    )
    return pf_cfg, j_cfg


def _numerics_probe(model, val_bags, ms, spectra, *, batch_size, max_auroc, seed, amp_bf16):
    return audit_k_grad_numerics_parity(
        model, val_bags[:max(1, min(4, batch_size))], ms, spectra,
        max_auroc=max_auroc, seed=seed + 1, amp_bf16=amp_bf16,
    )


def _replay_numerics(model, val_bags, ms, spectra, checkpoint, args):
    """Replay the checkpoint's fixed validation probe, optionally on both computation paths."""
    saved_args = checkpoint["training_args"]
    epoch = int(checkpoint["epoch"])
    seed = int(saved_args["seed"]) + epoch * 17
    cfg, device = model.joint_cfg, model._device()
    cuda = device.type == "cuda"
    modes = (False, True) if args.audit_k_grad_replay_pair else (cfg.matched_k_grad_replay,)
    cases = {}
    try:
        for matched in modes:
            name = "matched" if matched else "ordered" if cfg.ordered_grid_reductions else "normal"
            model.joint_cfg = replace(cfg, matched_k_grad_replay=matched)
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                baseline = torch.cuda.memory_allocated(device)
            start = time.perf_counter()
            with torch.random.fork_rng(devices=[device] if cuda else []):
                try:
                    probe = _numerics_probe(
                        model, val_bags, ms, spectra, batch_size=int(saved_args["val_batch_size"]),
                        max_auroc=float(args.k_grad_max_auroc), seed=seed, amp_bf16=not args.no_bf16,
                    )
                except RuntimeError as error:
                    # A rejected replacement is a failed diagnostic. No substitution
                    # is made, and the other case can still be measured independently.
                    if not args.audit_k_grad_replay_pair or not str(error).startswith("FAIL-CLOSED: pre-substitution"):
                        raise
                    probe = dict(passed=False, status="failed", error=str(error))
            case = {"k_grad_probe_auc": probe}
            if cuda:
                torch.cuda.synchronize(device)
                peak = torch.cuda.max_memory_allocated(device)
                case.update(
                    peak_allocated_bytes=peak, above_baseline_bytes=peak - baseline,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                )
            case["wall_s"] = time.perf_counter() - start
            cases[name] = case
            print(json.dumps({"event": "k_grad_numerics_only", "mode": name, **case}), flush=True)
    finally:
        model.joint_cfg = cfg
    report = dict(checkpoint_epoch=epoch, probe_seed=seed + 1, blind_split_sha256=checkpoint.get("blind_split_sha256"))
    report.update({"cases": cases} if args.audit_k_grad_replay_pair else next(iter(cases.values())))
    return report


def run_joint_validation_gates(
    model: JointForwardPairformerV33,
    val_bags: Sequence[JointBagSpec],
    ms: MolStore,
    spectra: PackedSpectra,
    *,
    train_truth_ik14s: set[str],
    batch_size: int = 8,
    swap_max_auroc: float = 0.52,
    swap_n_perms: int = 3,
    rival_bias_max_nats: float = 0.15,
    k_grad_max_auroc: float = 0.52,
    seed: int = 20261212,
    ema: ModelEMA | None = None,
    l2sp_anchor: ForwardL2SPAnchor | None = None,
    amp_bf16: bool = True,
) -> dict[str, Any]:
    """Run all mandatory owner-disjoint validation gates (using EMA weights when enabled)."""

    def _eval_all(m: JointForwardPairformerV33) -> dict[str, Any]:
        val_scores: dict[str, np.ndarray] = {}
        dev = m._device()
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_bf16 and dev.type == "cuda"):
            eval_res = evaluate_joint_v33_cleared_prior(
                m, val_bags, ms, spectra, batch_size=batch_size, full_scores_out=val_scores
            )
            swap_res = audit_joint_same_formula_swap(
                m,
                val_bags,
                ms,
                spectra,
                max_auroc=swap_max_auroc,
                n_perms=swap_n_perms,
                seed=seed,
                batch_size=batch_size,
            )
        bias_res = audit_train_truth_rival_bias(
            m,
            val_bags,
            ms,
            spectra,
            train_truth_ik14s,
            max_bias_nats=rival_bias_max_nats,
            batch_size=batch_size,
            score_override=val_scores["cleared_ll_phys"],
        )
        k_grad_res = _numerics_probe(
            m, val_bags, ms, spectra, batch_size=batch_size,
            max_auroc=k_grad_max_auroc, seed=seed, amp_bf16=amp_bf16,
        )
        out = {
            "eval": eval_res,
            "joint_sf_swap": swap_res,
            "train_truth_rival_bias": bias_res,
            "k_grad_probe_auc": k_grad_res,
        }
        if l2sp_anchor is not None:
            out["l2sp_drift"] = l2sp_anchor.relative_drift()
        return out

    if ema is not None:
        with ema.average_parameters(model):
            return _eval_all(model)
    return _eval_all(model)


@torch.no_grad()
def profile_serve_latency(
    model: JointForwardPairformerV33,
    sample_bags: Sequence[JointBagSpec],
    ms: MolStore,
    spectra: PackedSpectra,
    *,
    warmup: int = 2,
    repeats: int = 5,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Profile exact ``eval()`` + ``torch.no_grad()`` serve latency on ``K_total`` candidates."""
    was_train = model.training
    model.eval()
    dev = model._device()
    amp_on = bool(use_bf16 and dev.type == "cuda")
    bags_use = list(sample_bags[: max(1, min(len(sample_bags), 4))])

    try:
        for _ in range(max(0, int(warmup))):
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_on):
                _ = model(bags_use, ms, spectra)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        times_ms: list[float] = []
        for _ in range(max(1, int(repeats))):
            t0 = time.perf_counter()
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_on):
                _ = model(bags_use, ms, spectra)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_vram_gib = (
            float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3) if dev.type == "cuda" else 0.0
        )
    finally:
        if was_train:
            model.train()

    ms_per_call = float(np.median(times_ms))
    ms_per_bag = ms_per_call / float(len(bags_use))
    n_cands_mean = float(np.mean([min(len(b.cand_mc_rows), model.joint_cfg.k_total) for b in bags_use]))
    return {
        "device": str(dev),
        "bf16": amp_on,
        "k_total": int(model.joint_cfg.k_total),
        "mean_cands_per_bag": round(n_cands_mean, 1),
        "bags_per_call": len(bags_use),
        "median_ms_per_call": round(ms_per_call, 3),
        "ms_per_bag": round(ms_per_bag, 3),
        "peak_vram_gib": round(peak_vram_gib, 4),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train JointForwardPairformerV33 end-to-end (Live Forward-v10 + Pairformer)")
    # Data & checkpoint paths
    p.add_argument("--forward-ckpt", type=str, required=True, help="Pretrained ForwardPhysicsV5 (Forward-v10) checkpoint")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--mol-store", type=str, default=None, help="Path to MolStore directory (defaults to mol_cache())")
    source.add_argument(
        "--served-mol-cache", type=Path, help="Export's CSR mol_cache root, e.g. EXPORT/molstore",
    )
    source.add_argument(
        "--persistent-heavy-overlay", action="store_true",
        help="Share selected heavy three-cut records between host training runs under mol_cache()",
    )
    p.add_argument("--spectra-store", type=str, required=True, help="Path to PackedSpectra store (.pt or dir)")
    p.add_argument(
        "--val-spectra-store", help="PackedSpectra for --val-bags. Required with compact training exports.",
    )
    p.add_argument("--train-bags", nargs="+", required=True, help="One or more train JointBagSpec .pt shards/dirs")
    p.add_argument("--val-bags", type=str, default=None, help="Optional owner-disjoint val JointBagSpec .pt shard/dir")
    p.add_argument("--train-truth-ik14-file", type=str, default=None, help="Newline-delimited Forward pretrain + train truth ik14 list (required with --val-bags unless checkpoint embeds them)")
    p.add_argument("--isomers-dir", type=str, default="auto", help="Isomers dir with ik14.npy/skel.npy for mandatory skeleton-disjoint check ('auto' or path; 'none' requires --allow-unverified-forward-ckpt)")
    p.add_argument("--allow-unverified-forward-ckpt", action="store_true", help="ONLY for synthetic smoke tests: allow missing isomers-dir or missing Forward ckpt oof_exclusion")
    p.add_argument("--allow-in-sample-forward-train", action="store_true", help="Explicitly allow train_bags to overlap Forward ckpt training folds (e.g. full-data truth-only S1 validated on strictly excluded val/panel)")
    p.add_argument("--val-panel-excluded-in-ckpt", action="store_true", help="Require verified coverage of all val_bags ik14+skeletons in Forward ckpt exclude_eval_panels")
    p.add_argument("--allow-no-pretrain-truth-audit", action="store_true", help="ONLY for synthetic smoke tests: allow --val-bags without Forward pretrain truth ik14 list")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints & JSON logs")
    p.add_argument(
        "--init-joint-ckpt", type=str, default=None,
        help="Strict joint warm start. A new opt-in cleavage branch starts as an identity on plain checkpoints.",
    )

    # Hybrid K_grad / K_nograd & joint interface ablation axes
    p.add_argument("--k-total", type=int, default=128)
    p.add_argument("--k-grad", type=int, default=32)
    p.add_argument(
        "--ordered-grid-reductions", action="store_true",
        help="Use fixed-order FP32 row sums in discovery, selected gradients, auxiliary scoring and serving. "
             "This keeps compact K_grad packing and supports --grad-reuse-mib.",
    )
    p.add_argument(
        "--matched-k-grad-replay", action="store_true",
        help="Train with ordered reductions and serving-shaped Forward replay. K_grad selects the "
             "ranking gradients. Each replay still scores every candidate in its serving chunk.",
    )
    p.add_argument(
        "--audit-k-grad-numerics-only", action="store_true",
        help="Replay the validation numerics probe from --init-joint-ckpt and exit before optimizer construction.",
    )
    p.add_argument(
        "--audit-k-grad-replay-pair", action="store_true",
        help="Run the numerics-only probe on compact and shape-matched paths with one checkpoint load. "
             "Include --ordered-grid-reductions to compare shapes with both paths ordered.",
    )
    p.add_argument(
        "--cleavage-mode", choices=("off", "aligned", "independent"), default="off",
        help="Propagate evidence across candidate cleavage sites, or break cross-ion alignment in the matched null.",
    )
    p.add_argument("--k-top-frac", type=float, default=0.5)
    p.add_argument("--k-grad-truth-policy", type=str, default="label_blind", choices=("label_blind",))
    p.add_argument(
        "--k-grad-estimator", choices=("subset", "importance", "importance_cv"), default="subset",
        help="Weight sampled Forward gradients by inverse inclusion. importance_cv also uses the exact "
             "auxiliary truth pass for the direct likelihood part of the ranking loss. Both reserve "
             "at least one random slot on truncated gradient subsets.",
    )
    p.add_argument("--frag-post-dim", type=int, default=32, help="Dimension of differentiable h_post(c,p) (0 disables)")
    p.add_argument("--max-scans-per-bag", type=int, default=4)
    p.add_argument("--freeze-forward", action="store_true", help="Freeze Forward-v10 (exact detached-vs-joint ablation)")
    p.add_argument("--freeze-gnn-embed", action="store_true", help="Freeze Forward atom/bond GNN embeddings")
    p.add_argument("--no-identical-numerics", action="store_true", help="Disable identical_numerics mode (NOT recommended)")

    # Joint loss weights (all CLI ablation axes)
    p.add_argument("--w-phys", type=float, default=1.0)
    p.add_argument("--w-exchange", type=float, default=0.0, help="Matched-isomer assignment CE on ll_phys")
    p.add_argument("--w-exchange-single", type=float, default=0.0, help="Mean CE on both individual isomer decisions")
    p.add_argument(
        "--w-exchange-balance", type=float, default=0.0,
        help="Penalize a shared isomer preference while holding the assignment contrast fixed",
    )
    p.add_argument("--exchange-batch-pairs", type=int, default=4, help="Max pairs per auxiliary forward call")
    p.add_argument("--w-sf", type=float, default=0.5)
    p.add_argument("--w-aux-nll", type=float, default=0.1)
    p.add_argument("--w-occ-bce", type=float, default=0.05)
    p.add_argument("--w-outside", type=float, default=0.0, help="Loss weight for unreached truth probability")
    p.add_argument("--detach-outside", action="store_true", help="Read-only representation for absence fitting")
    p.add_argument("--reach-manifest", type=Path, help="Bind full training slates to issued keys and missing targets")
    p.add_argument("--w-l2sp", type=float, default=2.0)
    p.add_argument("--l2sp-mode", type=str, default="decoupled", choices=("decoupled", "additive"))
    p.add_argument("--l2sp-gnn-mult", type=float, default=5.0)
    p.add_argument("--residual-l2", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=1.0)

    # BilateralPairformerV33 architecture & context mode
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-obs-peaks", type=int, default=DEFAULT_MAX_OBS_PEAKS)
    p.add_argument("--max-absent-peaks", type=int, default=DEFAULT_MAX_ABSENT_PEAKS)
    p.add_argument(
        "--measured-first", action="store_true",
        help="Give measured peaks first claim on the combined peak budget, keeping the absence ceiling",
    )
    p.add_argument("--absent-min-p-pred", type=float, default=0.02, help="Use 0 to include all positive discovery ions")
    p.add_argument(
        "--absent-rank-mode", choices=("max_minus_median", "std", "two_sided_median", "occupancy_range"),
        default="max_minus_median",
        help="Use occupancy_range with --absent-min-p-pred 0 for learned non-observation contrasts",
    )
    p.add_argument("--max-templates", type=int, default=DEFAULT_N_TEMPLATES)
    p.add_argument("--max-tmpl-peaks", type=int, default=DEFAULT_MAX_TMPL_PEAKS)
    p.add_argument("--sketch-dim", type=int, default=DEFAULT_SKETCH_DIM)
    p.add_argument("--cand-phys-dim", type=int, default=16)
    p.add_argument("--ctx-dim", type=int, default=24)
    p.add_argument("--is-c3-col-idx", type=int, default=0)
    p.add_argument("--np-likeness-col-idx", type=int, default=1)
    p.add_argument("--prior-clear-cols", type=str, default="1,2,3,4,5,6,7,8,9,10,11")
    p.add_argument("--prior-clear-prob", type=float, default=0.5)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--source-odds", action="store_true", help="Factor catalogue and generated source probabilities")
    source.add_argument(
        "--source-conditioned", action="store_true",
        help="Calibrate physical source odds separately from within-source and formula preferences",
    )
    p.add_argument("--fresh-observations", action="store_true", help="Require the sealed, guarded stage-6 observation export")
    p.add_argument("--context-mode", type=str, default="dual_stream", choices=CONTEXT_MODES)
    p.add_argument("--no-templates", action="store_true")
    p.add_argument(
        "--shuffle-template-correspondence",
        action="store_true",
        help="Ablation: permute per-peak template fragment sketches within each template while keeping whole-mol similarity/m/z fixed",
    )
    p.add_argument("--no-absent-peaks", action="store_true")
    p.add_argument("--no-separate-precursor", action="store_true")
    p.add_argument("--no-candidate-axis", action="store_true")
    p.add_argument("--no-cand-phys", action="store_true")
    p.add_argument("--learn-fwd-scale", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument(
        "--grad-reuse-mib", type=int, default=0,
        help="Estimate MiB of extra activations to keep per backward instead of checkpointing Forward blocks. "
        "Zero keeps the checkpoint policy. Matched K_grad replay checkpoints whole chunks and ignores this allowance.",
    )

    # Optimizers, schedule, EMA, batching
    p.add_argument("--optim", type=str, default="normuon", choices=("normuon", "adamw"))
    p.add_argument("--fwd-gnn-lr", type=float, default=1e-5)
    p.add_argument("--fwd-head-lr", type=float, default=3e-5)
    p.add_argument("--pairformer-lr", type=float, default=1e-3)
    p.add_argument("--muon-lr", type=float, default=5e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--muon-wd", type=float, default=0.02)
    p.add_argument("--schedule", type=str, default="wsd", choices=("wsd", "cosine"))
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--stable-frac", type=float, default=0.70)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps (0 = full epochs)")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--val-batch-size", type=int, default=4)
    p.add_argument(
        "--validate-final-only", action="store_true",
        help="Fixed-horizon comparison. Audit split up front and run all EMA gates at the final epoch.",
    )
    p.add_argument("--async-pack-workers", type=int, default=0, help="Async CPU pre-pack worker threads (0 = legacy sync path)")
    p.add_argument("--prefetch-depth", type=int, default=4, help="Max in-flight prepacked host batches when --async-pack-workers > 0")
    p.add_argument("--max-cand-scans", type=int, default=0, help="Optional dynamic cand*scan budget per microbatch (0 = fixed --batch-size)")
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Runtime, gates & serve latency profiler
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--swap-max-auroc", type=float, default=0.52)
    p.add_argument("--swap-n-perms", type=int, default=3)
    p.add_argument("--rival-bias-max-nats", type=float, default=0.15)
    p.add_argument("--k-grad-max-auroc", type=float, default=0.52)
    p.add_argument("--profile-serve-latency", action="store_true", help="Benchmark eval() no_grad serve latency on K_total")
    p.add_argument("--profile-warmup", type=int, default=2)
    p.add_argument("--profile-repeats", type=int, default=5)
    p.add_argument(
        "--audit-hybrid-grad-parity",
        type=int,
        default=0,
        help="Compare hybrid K_grad vs exact all-candidate gradients on N real bags (0=disabled)",
    )
    p.add_argument(
        "--audit-hybrid-grad-max-k",
        type=int,
        default=64,
        help="Max K_total per bag during --audit-hybrid-grad-parity (keeps all-candidate grad within 32 GiB VRAM)",
    )
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.reach_manifest:
        manifest = json.loads(args.reach_manifest.read_bytes())
        if "precursor_physics" in manifest:
            args.precursor_physics = manifest["precursor_physics"]
        profile = manifest.get("a1_context")
        if profile is not None:
            args.a1_context = profile
    training_args = json.loads(json.dumps(vars(args), default=str))
    weights = (args.w_exchange, args.w_exchange_single, args.w_exchange_balance)
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Exchange weights must be finite and nonnegative")
    if args.fresh_observations and (
        not args.reach_manifest or args.val_bags or any(weights)
        or args.max_scans_per_bag != 4 or args.allow_in_sample_forward_train or args.allow_unverified_forward_ckpt
        or args.audit_hybrid_grad_parity
    ):
        raise ValueError(
            "Fresh observations require guarded full-slate training. Use raw replay for validation. "
            "Legacy validation, gradient subsampling audits and exchange bags lack aligned observations"
        )
    _seed_everything(int(args.seed))

    if args.audit_k_grad_replay_pair:
        args.audit_k_grad_numerics_only = True
    if args.audit_k_grad_numerics_only and (not args.init_joint_ckpt or not args.val_bags):
        parser.error("--audit-k-grad-numerics-only requires --init-joint-ckpt and --val-bags")
    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mol_store:
        ms: MolStore = MolStore(args.mol_store)
    elif args.served_mol_cache is not None:
        if not args.served_mol_cache.is_dir():
            raise ValueError(f"No served mol_cache at {args.served_mol_cache}")
        ms = Heavy3CutMolStore(mol_cache(args.served_mol_cache))
    else:
        raw_mc = mol_cache()
        if args.persistent_heavy_overlay:
            ms = Heavy3CutMolStore(raw_mc, persistent=True)
        else:
            ms = raw_mc if isinstance(raw_mc, MolStore) else Heavy3CutMolStore(raw_mc)
    spectra = load_packed_spectra(args.spectra_store)
    forward_model = load_forward_checkpoint(args.forward_ckpt, device)
    if args.init_joint_ckpt:
        jck = torch.load(args.init_joint_ckpt, map_location="cpu", weights_only=False, mmap=args.audit_k_grad_numerics_only)
    if args.audit_k_grad_numerics_only:
        pf_cfg = BilateralPairformerConfig(**jck["pairformer_cfg"])
        # Default to the saved numerical path. A paired diagnostic explicitly
        # exercises both paths and must validate the stricter one up front.
        saved_cfg = dict(jck["joint_cfg"])
        if args.matched_k_grad_replay or args.audit_k_grad_replay_pair:
            saved_cfg["matched_k_grad_replay"] = True
        if args.ordered_grid_reductions:
            saved_cfg["ordered_grid_reductions"] = True
        j_cfg = JointForwardPairformerConfig(**saved_cfg)
    else:
        pf_cfg, j_cfg = build_configs_from_args(args)
    model = JointForwardPairformerV33(forward_model, pf_cfg, j_cfg).to(device)

    # Capture frozen pretrain anchor BEFORE any fine-tuning or joint checkpoint overwrite.
    l2sp_anchor = (
        ForwardL2SPAnchor(model.forward_model, gnn_mult=j_cfg.l2sp_gnn_mult, device=device)
        if (not args.audit_k_grad_numerics_only and not j_cfg.freeze_forward and j_cfg.w_l2sp > 0.0)
        else None
    )

    if args.init_joint_ckpt:
        _load_joint_start(model, jck)

    train_shards = list_bag_shards(args.train_bags)
    val_shards = list_bag_shards([args.val_bags]) if args.val_bags else []
    blind_split_sha256 = verify_arm_a_split(
        forward_ckpt=args.forward_ckpt,
        train_shards=train_shards,
        val_bags=args.val_bags,
        val_shards=val_shards,
        spectra_store=args.spectra_store,
        train_truth_file=args.train_truth_ik14_file,
        warm_start=bool(args.init_joint_ckpt),
        init_split_sha256=jck.get("blind_split_sha256") if args.init_joint_ckpt else None,
    )
    val_bags, val_spectra = _validation_inputs(args, val_shards, spectra, blind_split_sha256)
    if val_bags and not args.audit_k_grad_numerics_only:
        prewarm_mol_group_sizes(ms, np.concatenate([b.cand_mc_rows for b in val_bags], axis=0))

    # Keep only the training identities and work counts already seen by the
    # disjointness audit. Avoid a second full read of all bag shards.
    audited_truths: set[str] = set()
    shard_work: dict[Path, list[int]] = {}
    exchange_pool = ExchangePool(spectra) if any(weights) else None
    if exchange_pool is not None and (j_cfg.k_total == 1 or args.exchange_batch_pairs < 1):
        raise ValueError("Exchange requires two candidate slots and positive --exchange-batch-pairs")

    from scripts.v33.reach_audit import ReachAudit

    if j_cfg.w_outside and not args.reach_manifest:
        raise ValueError("--w-outside requires --reach-manifest to distinguish misses from unlabelled bags")
    reach_audit = ReachAudit(
        args.reach_manifest, train_shards, j_cfg.k_total, mol_store=ms, spectra_root=Path(args.spectra_store),
        fresh_observations=args.fresh_observations,
        forward_ckpt=Path(args.forward_ckpt), max_scans=j_cfg.max_scans_per_bag,
    ) if args.reach_manifest else None
    if reach_audit is not None:
        reach_audit.verify_training_fit(
            jck.get("reach_manifest_sha256") if args.init_joint_ckpt else None,
            warm_start=bool(args.init_joint_ckpt),
        )
    if j_cfg.precursor_physics != getattr(reach_audit, "precursor_physics", None):
        raise ValueError("Precursor physics differs between model and training manifest")
    if j_cfg.a1_context != getattr(reach_audit, "a1_context", None):
        raise ValueError("A1 context differs between model and training manifest")
    reach_digest = reach_audit.digest if reach_audit is not None else None

    def _iter_train_bags() -> Iterable[JointBagSpec]:
        for sp in train_shards:
            if sp in shard_work:
                raise ValueError(f"Duplicate training shard: {sp}")
            bags = load_joint_bags(sp, exchange_pool=exchange_pool, reach_audit=reach_audit, audit_training_input=True)
            if not bags:
                continue
            work = []
            for bag in bags:
                yield bag
                work.append(candidate_scan_work(bag, j_cfg.k_total, j_cfg.max_scans_per_bag))
                if bag.cand_ik14 is not None and 0 <= bag.target < len(bag.cand_ik14):
                    audited_truths.add(str(bag.cand_ik14[bag.target]))
            shard_work[sp] = work

    disjointness_report = verify_joint_split_and_forward_ckpt_disjointness(
        _iter_train_bags(),
        val_bags,
        args.forward_ckpt,
        isomers_dir=args.isomers_dir,
        allow_unverified_forward_ckpt=bool(args.allow_unverified_forward_ckpt),
        allow_in_sample_forward_train=bool(args.allow_in_sample_forward_train),
        val_panel_excluded_in_ckpt=bool(args.val_panel_excluded_in_ckpt),
        reach_truths=reach_audit.truths if reach_audit is not None else None,
    )
    observation_fields = {}
    if reach_audit is not None:
        disjointness_report["reach_audit"] = reach_audit.finish()
        if args.fresh_observations:
            evidence = disjointness_report["reach_audit"]["observations"]
            if args.init_joint_ckpt and jck["observations"] != evidence:
                raise ValueError("Fresh warm start differs from the training proof")
            observation_fields["observations"] = evidence
        audited_truths.update(reach_audit.truths.values())
    disjointness_report["blind_split_sha256"] = blind_split_sha256
    print(json.dumps({"event": "disjointness_audit", **disjointness_report}), flush=True)

    if not shard_work:
        raise ValueError("No training bags in the input shards")
    train_shards = list(shard_work)
    train_truth_ik14s, truth_ik14_meta = collect_train_truth_ik14s(
        audited_truths, [len(w) for w in shard_work.values()],
        extra_file=args.train_truth_ik14_file,
        forward_ckpt_path=args.forward_ckpt,
    )
    if val_bags and not truth_ik14_meta["has_pretrain_truths"] and not bool(args.allow_no_pretrain_truth_audit):
        raise RuntimeError(
            "FAIL-CLOSED: --val-bags requires Forward pretrain truth ik14s (--train-truth-ik14-file or "
            "train_truth_ik14s metadata in --forward-ckpt) so audit_train_truth_rival_bias covers Forward "
            "pretrain memorisation! Pass --allow-no-pretrain-truth-audit ONLY for tiny synthetic smoke tests."
        )

    if args.audit_k_grad_numerics_only:
        report = _replay_numerics(model, val_bags, ms, val_spectra, jck, args)
        (out_dir / "k_grad_numerics.json").write_text(json.dumps(report, indent=2))
        return report

    if int(args.audit_hybrid_grad_parity) > 0 and int(args.epochs) <= 0:
        grad_bags = load_joint_bags(train_shards[0])
        grad_rep = audit_hybrid_vs_full_gradient_parity(
            model,
            grad_bags,
            ms,
            spectra,
            max_bags=int(args.audit_hybrid_grad_parity),
            max_k_total=int(args.audit_hybrid_grad_max_k),
            is_c3_col_idx=int(args.is_c3_col_idx),
            use_bf16=use_bf16,
            seed=int(args.seed),
        )
        print(json.dumps({"event": "hybrid_grad_parity", **grad_rep}), flush=True)
        (out_dir / "hybrid_grad_parity.json").write_text(json.dumps(grad_rep, indent=2))
        if not args.profile_serve_latency:
            return {"hybrid_grad_parity": grad_rep}

    if args.profile_serve_latency and int(args.epochs) <= 0:
        prof_bags = val_bags if val_bags else load_joint_bags(train_shards[0])
        prof = profile_serve_latency(
            model,
            prof_bags,
            ms,
            val_spectra,
            warmup=int(args.profile_warmup),
            repeats=int(args.profile_repeats),
            use_bf16=use_bf16,
        )
        print(json.dumps({"event": "serve_latency_profile", **prof}), flush=True)
        (out_dir / "serve_latency.json").write_text(json.dumps(prof, indent=2))
        return {"serve_latency": prof}

    opt_bundle = build_joint_v33_optimizers(
        model,
        optim=str(args.optim),
        fwd_gnn_lr=float(args.fwd_gnn_lr),
        fwd_head_lr=float(args.fwd_head_lr),
        pairformer_lr=float(args.pairformer_lr),
        muon_lr=float(args.muon_lr),
        weight_decay=float(args.weight_decay),
        muon_wd=float(args.muon_wd),
        compile_muon=(device.type == "cuda"),
        forward_l2sp_active=(l2sp_anchor is not None),
    )
    ema = ModelEMA(model, decay=float(args.ema_decay)) if float(args.ema_decay) > 0.0 else None

    bs = max(1, int(args.batch_size))
    accum = max(1, int(args.grad_accum))
    total_opt_steps = int(args.max_steps)
    if total_opt_steps <= 0:
        total_opt_steps = _count_optimizer_steps(
            shard_work, seed=int(args.seed), epochs=int(args.epochs),
            batch_size=bs, accum=accum, max_cand_scans=int(args.max_cand_scans),
        )

    n_params_total = sum(p.numel() for p in model.parameters())
    n_params_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        json.dumps(
            {
                "event": "init",
                "device": str(device),
                "bf16": use_bf16,
                "n_params_total": n_params_total,
                "n_params_trainable": n_params_train,
                "optim_partition": opt_bundle.partition_summary,
                "n_train_shards": len(train_shards),
                "schedule_steps": total_opt_steps,
                "async_pack_workers": int(args.async_pack_workers),
                "prefetch_depth": int(args.prefetch_depth),
                "max_cand_scans": int(args.max_cand_scans),
                "n_val_bags": len(val_bags),
                "n_train_truth_ik14s": len(train_truth_ik14s),
                "joint_cfg": asdict(j_cfg),
                "pairformer_cfg": asdict(pf_cfg),
            }
        ),
        flush=True,
    )

    clip_groups = _clip_groups(model)
    rng = random.Random(int(args.seed))
    gen = torch.Generator().manual_seed(int(args.seed))
    global_step = 0
    best_mrr = -1.0
    history: list[dict[str, Any]] = []
    t_start = time.monotonic()
    stop_early = False
    # Performance-only switch. No cache can cross into validation or a later fit.
    reuse_dir = os.environ.get("CASMI_FROZEN_GRID_DIR")
    frozen_reader = None
    if reuse_dir:
        from casmi.v33.frozen_grid import FrozenGrid

        if not args.validate_final_only or not j_cfg.freeze_forward:
            raise ValueError("Frozen grid reuse requires a frozen Forward and final-only validation")
        model.frozen_grid = FrozenGrid(model, ms, spectra, Path(reuse_dir))
        if args.async_pack_workers > 0:
            # The worker's ambient CPU autocast context does not describe
            # the trainer's device, precision or disabled-autocast dtype.
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                frozen_reader = model.frozen_grid.reader(model._device(), max(1, int(args.prefetch_depth)))

    for epoch in range(1, int(args.epochs) + 1):
        if stop_early:
            break
        shard_order = list(train_shards)
        rng.shuffle(shard_order)
        ep_loss_sum = 0.0
        ep_outside_sum = 0.0
        ep_steps = 0
        ep_bags = 0
        exchange = None
        if exchange_pool is not None:
            exchange = ExchangeEpoch(exchange_pool, seed=int(args.seed) + epoch * 65537)
            print(json.dumps({
                "event": "exchange_roster", "epoch": epoch,
                "train_bags": exchange_pool.n_bags, "positives": exchange_pool.n_positives,
                "eligible_scans": exchange_pool.n_known_ce, "pairs": len(exchange.pairs),
            }), flush=True)
        window = _BagGradientWindow(bs * accum)
        opt_bundle.zero_grad(set_to_none=True)

        for shard_idx, shard_path in enumerate(shard_order):
            if stop_early:
                break
            if reach_audit is not None:
                reach_audit.check_file(shard_path)
            bags = load_joint_bags(shard_path)
            use_async_pack = int(args.async_pack_workers) > 0 or int(args.max_cand_scans) > 0
            if len(bags) != len(shard_work[shard_path]):
                raise ValueError(f"Training shard changed after split audit: {shard_path}")
            # Async workers populate only the rows they actually need in
            # parallel. Prewarming an entire shard here can evict its own LRU
            # and stalls the GPU even for a short, capped run.
            if not use_async_pack:
                prewarm_mol_group_sizes(ms, np.concatenate([b.cand_mc_rows for b in bags], axis=0))
            rng.shuffle(bags)
            if use_async_pack:
                shard_batches = build_budgeted_batches(
                    bags,
                    max_bags=bs,
                    max_cand_scans=(int(args.max_cand_scans) if int(args.max_cand_scans) > 0 else None),
                    k_total=j_cfg.k_total,
                    max_scans_per_bag=j_cfg.max_scans_per_bag,
                )
                n_batches = len(shard_batches)
                prefetch_ctx: Any = AsyncJointBatchPrefetcher(
                    shard_batches,
                    ms,
                    spectra,
                    j_cfg,
                    pf_cfg,
                    training=True,
                    num_workers=int(args.async_pack_workers),
                    prefetch_depth=int(args.prefetch_depth),
                    seed=int(args.seed) + epoch * 10007 + shard_idx * 97,
                    frozen_reader=frozen_reader if epoch > 1 else None,
                )
                batch_iter: Any = enumerate(prefetch_ctx)
                prefetch_exec = None
            else:
                n_batches = max(1, int(math.ceil(len(bags) / bs)))
                prefetch_ctx = None
                batch_iter = ((bi, (bags[bi * bs : (bi + 1) * bs], None)) for bi in range(n_batches))
                prefetch_exec = ThreadPoolExecutor(max_workers=1) if hasattr(ms, "read_ahead") else None
            prefetch_fut = None
            try:
                for bi, (sub_bags, prepacked) in batch_iter:
                    if stop_early:
                        break
                    if not sub_bags:
                        continue
                    if prefetch_exec is not None and bi + 1 < n_batches and (prefetch_fut is None or prefetch_fut.done()):
                        next_bags = bags[(bi + 1) * bs : (bi + 2) * bs]
                        if next_bags:
                            next_mols = np.concatenate([b.cand_mc_rows for b in next_bags], axis=0)
                            prefetch_fut = prefetch_exec.submit(ms.read_ahead, next_mols, None, False)

                    model.train()
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        out = model(sub_bags, ms, spectra, generator=gen, prepacked_all=prepacked)
                        loss, m = joint_v33_loss(
                            out,
                            w_phys=j_cfg.w_phys,
                            w_sf=j_cfg.w_sf,
                            w_aux_nll=j_cfg.w_aux_nll,
                            w_occ_bce=j_cfg.w_occ_bce,
                            w_outside=j_cfg.w_outside,
                            w_l2sp=j_cfg.w_l2sp,
                            # Decoupled L2-SP is a diagnostic here. One pre-update
                            # value serves every bag sharing the same parameters.
                            l2sp_anchor=l2sp_anchor if j_cfg.l2sp_mode == "additive" else None,
                            l2sp_mode=j_cfg.l2sp_mode,
                            residual_l2=j_cfg.residual_l2,
                            temperature=j_cfg.temperature,
                        )

                    if not math.isfinite(m["loss"]):
                        raise FloatingPointError(f"Nonfinite loss in {shard_path} at batch {bi}")
                    is_last_batch = (bi == n_batches - 1) and (shard_path == shard_order[-1])
                    window.backward(loss, m, len(sub_bags))
                    ep_bags += len(sub_bags)
                    ep_loss_sum += m["loss"] * len(sub_bags)
                    if j_cfg.w_outside:
                        ep_outside_sum += m["l_outside"] * len(sub_bags)

                    if window.micro_steps >= accum or is_last_batch:
                        m = window.finish(model)
                        logging = args.log_every > 0 and (global_step + 1) % args.log_every == 0
                        if logging and l2sp_anchor is not None and j_cfg.l2sp_mode == "decoupled":
                            with torch.no_grad():
                                m["l_l2sp"] = l2sp_anchor.loss().item()
                        if exchange is not None:
                            exchange.backward(
                                model, ms, spectra,
                                processed_bags=ep_bags,
                                w_single=args.w_exchange_single,
                                w_exchange=args.w_exchange,
                                w_balance=args.w_exchange_balance,
                                batch_pairs=args.exchange_batch_pairs,
                                temperature=j_cfg.temperature,
                                use_bf16=use_bf16,
                            )
                        lr_scale = compute_lr_scale(
                            global_step,
                            total_opt_steps,
                            warmup_steps=int(args.warmup_steps),
                            schedule=str(args.schedule),
                            stable_frac=float(args.stable_frac),
                            min_lr_ratio=float(args.min_lr_ratio),
                        )
                        opt_bundle.set_lr_scale(lr_scale)
                        norms = [
                            torch.nn.utils.clip_grad_norm_(params, float(args.grad_clip), error_if_nonfinite=True)
                            for params in clip_groups if params and args.grad_clip > 0
                        ]
                        opt_bundle.step()
                        if l2sp_anchor is not None and j_cfg.l2sp_mode == "decoupled" and j_cfg.w_l2sp > 0.0:
                            l2sp_anchor.decoupled_step(
                                w_l2sp=j_cfg.w_l2sp,
                                lr_gnn=float(args.fwd_gnn_lr) * lr_scale,
                                lr_head=float(args.fwd_head_lr) * lr_scale,
                            )
                        opt_bundle.zero_grad(set_to_none=True)
                        if ema is not None:
                            ema.update(model)

                        global_step += 1
                        ep_steps += 1
                        if logging:
                            log_rec = {
                                "event": "step",
                                "epoch": epoch,
                                "step": global_step,
                                "lr_scale": round(lr_scale, 5),
                                "loss": round(m["loss"], 4),
                                "l_union": round(m["l_union"], 4),
                                "l_sf": round(m["l_sf"], 4),
                                "l_aux_nll": round(m["l_aux_nll"], 4),
                                "l_occ_bce": round(m["l_occ_bce"], 4),
                                "l_l2sp": round(m["l_l2sp"], 6),
                                "grad_norm": [round(float(n), 4) for n in norms],
                                "rss_mb": round(_peak_rss_mb(), 1),
                            }
                            if "l_outside" in m:
                                log_rec["l_outside"] = round(m["l_outside"], 4)
                            print(json.dumps(log_rec), flush=True)

                        if int(args.max_steps) > 0 and global_step >= int(args.max_steps):
                            stop_early = True
                            break
            finally:
                if prefetch_ctx is not None:
                    prefetch_ctx.close()
                    del shard_batches
                if prefetch_exec is not None:
                    prefetch_exec.shutdown(wait=False, cancel_futures=True)
            del bags, prefetch_ctx, batch_iter, prepacked, sub_bags
            gc.collect()

        ep_rec: dict[str, Any] = {
            "epoch": epoch,
            "steps": global_step,
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "train_loss": round(ep_loss_sum / max(1, ep_bags), 4),
            "rss_mb": round(_peak_rss_mb(), 1),
        }
        if exchange is not None:
            ep_rec["exchange"] = exchange.report()
        if j_cfg.w_outside:
            ep_rec["l_outside"] = ep_outside_sum / max(1, ep_bags)
        if l2sp_anchor is not None:
            ep_rec["l2sp_drift"] = l2sp_anchor.relative_drift()

        if reuse_dir:
            print(json.dumps({"event": "frozen_grid", "epoch": epoch, **model.frozen_grid.stats()}), flush=True)
            if epoch == args.epochs or stop_early:
                model.frozen_grid.close()
                model.frozen_grid = None
        if val_bags and (not args.validate_final_only or epoch == args.epochs or stop_early):
            val_report = run_joint_validation_gates(
                model,
                val_bags,
                ms,
                val_spectra,
                train_truth_ik14s=train_truth_ik14s,
                batch_size=int(args.val_batch_size),
                swap_max_auroc=float(args.swap_max_auroc),
                swap_n_perms=int(args.swap_n_perms),
                rival_bias_max_nats=float(args.rival_bias_max_nats),
                k_grad_max_auroc=float(args.k_grad_max_auroc),
                seed=int(args.seed) + epoch * 17,
                ema=ema,
                l2sp_anchor=l2sp_anchor,
                amp_bf16=(not bool(args.no_bf16)),
            )
            ep_rec["val"] = val_report
            gates_ok, failed_gates = check_all_validation_gates(val_report)
            ep_rec["gates_passed"] = gates_ok
            ep_rec["failed_gates"] = failed_gates
            val_mrr = float(val_report["eval"]["full_total"]["mrr25"])
            if val_mrr > best_mrr:
                if gates_ok:
                    best_mrr = val_mrr
                    ema_sd = None
                    if ema is not None:
                        with ema.average_parameters(model):
                            ema_sd = {k: v.detach().cpu().clone() for k, v in _strip_compiled_prefix(model.state_dict()).items()}
                    best_payload = {
                        "training_args": training_args,
                        "train_truth_ik14s": sorted(train_truth_ik14s),
                        "blind_split_sha256": blind_split_sha256,
                        "reach_manifest_sha256": reach_digest,
                        **observation_fields,
                        "epoch": epoch,
                        "step": global_step,
                        "joint_cfg": asdict(j_cfg),
                        "pairformer_cfg": asdict(pf_cfg),
                        "forward_cfg": asdict(model.forward_model.cfg),
                        "model_state_dict": {k: v.detach().cpu().clone() for k, v in _strip_compiled_prefix(model.state_dict()).items()},
                        "ema_model_state_dict": ema_sd,
                        "ema_state_dict": ema.state_dict() if ema is not None else None,
                        "val": val_report,
                        "gates_passed": gates_ok,
                        "failed_gates": failed_gates,
                    }
                    _atomic_torch_save(best_payload, out_dir / "best.pt")
                else:
                    print(
                        json.dumps(
                            {
                                "event": "best_ckpt_blocked",
                                "epoch": epoch,
                                "step": global_step,
                                "val_mrr25": round(val_mrr, 4),
                                "failed_gates": failed_gates,
                            }
                        ),
                        flush=True,
                    )

        history.append(ep_rec)
        print(json.dumps({"event": "epoch_end", **ep_rec}), flush=True)

    last_ema_sd = None
    if ema is not None:
        with ema.average_parameters(model):
            last_ema_sd = {k: v.detach().cpu().clone() for k, v in _strip_compiled_prefix(model.state_dict()).items()}
    last_payload = {
        "training_args": training_args,
        "train_truth_ik14s": sorted(train_truth_ik14s),
        "blind_split_sha256": blind_split_sha256,
        "reach_manifest_sha256": reach_digest,
        **observation_fields,
        "epoch": len(history),
        "step": global_step,
        "joint_cfg": asdict(j_cfg),
        "pairformer_cfg": asdict(pf_cfg),
        "forward_cfg": asdict(model.forward_model.cfg),
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in _strip_compiled_prefix(model.state_dict()).items()},
        "ema_model_state_dict": last_ema_sd,
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "optimizer_state_dict": opt_bundle.state_dict(),
        "history": history,
    }
    _atomic_torch_save(last_payload, out_dir / "last.pt")

    summary: dict[str, Any] = {
        "training_args": training_args,
        "blind_split_sha256": blind_split_sha256,
        "n_params_total": n_params_total,
        "n_params_trainable": n_params_train,
        "best_val_mrr25": best_mrr,
        "final_step": global_step,
        "freeze_forward": bool(j_cfg.freeze_forward),
        "disjointness_audit": disjointness_report,
        "truth_ik14_meta": truth_ik14_meta,
        "history": history,
    }
    if int(args.audit_hybrid_grad_parity) > 0:
        grad_bags = load_joint_bags(train_shards[0])
        grad_rep = audit_hybrid_vs_full_gradient_parity(
            model,
            grad_bags,
            ms,
            spectra,
            max_bags=int(args.audit_hybrid_grad_parity),
            max_k_total=int(args.audit_hybrid_grad_max_k),
            is_c3_col_idx=int(args.is_c3_col_idx),
            use_bf16=use_bf16,
            seed=int(args.seed),
        )
        print(json.dumps({"event": "hybrid_grad_parity", **grad_rep}), flush=True)
        (out_dir / "hybrid_grad_parity.json").write_text(json.dumps(grad_rep, indent=2))
        summary["hybrid_grad_parity"] = grad_rep
    if args.profile_serve_latency:
        prof_bags = val_bags if val_bags else load_joint_bags(train_shards[0])
        prof = profile_serve_latency(
            model,
            prof_bags,
            ms,
            val_spectra,
            warmup=int(args.profile_warmup),
            repeats=int(args.profile_repeats),
            use_bf16=use_bf16,
        )
        print(json.dumps({"event": "serve_latency_profile", **prof}), flush=True)
        summary["serve_latency"] = prof
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
