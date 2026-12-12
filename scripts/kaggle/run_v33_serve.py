#!/usr/bin/env python3
"""Dedicated Kaggle Serving Runner for ``JointForwardPairformerV33`` (v33-joint).

Unified single-model serving pipeline (NO stale Forward-v8 checkpoint or detached v32 ranker):
  1. Input sanitization & deduplication (abs CE, uncut isotope window, <= pmz+2.0 MS2 peaks).
  2. Matched ``sigma_ppm`` precursor calibration (``--ppm-sigma-floor 2.0`` / ``--pin-ppm-cal``).
  3. Stage-1 Whole-DB retrieval + Curated-Missing + ``reflib_v2`` C1 inject & 6-ch C1 features + Pass-1 ADM.
  4. Live Pass-1 ``Forward-v10`` scoring (using ``JointForwardPairformerV33.forward_model``) over an
     on-the-fly ``MolStore`` (zero RDKit on cached rows) + compact ``PackedSpectra``.
  5. Pass-2 C3 generators (``move_regio``, ``Beam-2Step``, ``BRICS``, ``guided``) + ``IsoRefine``
     (outside ``max_candidates`` cap, ``s_c1 >= 0.98`` skip).
  6. Pure-similarity ``M=8`` template retrieval from ``reflib_v2`` + ``reflib_v2_v10_sketches``
     (mmap-backed ``q_unif`` sketches, ZERO ``eval_exclusions`` at serve).
  7. Context tokens (24-dim ``ctx_feat`` with Rule-5 hard lock ``np_likeness=0`` on ``is_c3==1``) +
     static physics (12-dim ``cand_phys_extra`` with 6-dim Spec2FP bit agreement).
  8. Unified ``JointForwardPairformerV33`` ``eval()`` + ``torch.no_grad()`` scoring (``identical_numerics=True``,
     S9 T4-safe AMP + OOM bisection), writing atomic ``submission.csv`` (``molecule_id,smiles``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch

from casmi.c3.brics_synthon import BRICSSynthonIndex
from casmi.retrieval.a1_context import A1_CONTEXT
from casmi.retrieval.spec2fp_window import Spec2FPv4WindowScorer
from casmi.v32.input import discover_input_file, load_test_bags
from casmi.v32.retrieval import CuratedCatalogue, DualSourceAnalogStore, WholeDBRetriever
from casmi.v33.forward_scoring import ReflibV10SketchStore
from casmi.v33.isorefine_policy import POLICIES as ISOREFINE_POLICIES
from casmi.v33.serve_pipeline import (
    DEFAULT_STAGE_DEADLINE_S,
    ServeSlateCapture,
    build_joint_v33_from_forward_ckpt,
    load_joint_v33_checkpoint,
    resolve_serve_amp_dtype,
    run_v33_serving,
    slate_file_sha256,
)

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Dedicated v33 JointForwardPairformerV33 Kaggle Serving Runner")
    p.add_argument("--input-dir", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--test-parquet", type=Path, default=None)
    p.add_argument("--output-csv", type=Path, default=Path("submission.csv"))
    p.add_argument("--report-json", type=Path, default=None)

    replay = p.add_mutually_exclusive_group()
    replay.add_argument("--export-slates", type=Path, help="Export unlabelled stage-6 inputs only to a new directory")
    replay.add_argument(
        "--slate-digests", type=Path, help="Write ordered input hashes during a normal raw rerun"
    )
    p.add_argument("--audit-stages", action="store_true", help="Trace unmasked Rule 4 stages for independent comparison")
    p.add_argument(
        "--reference-exclusions",
        type=Path,
        help="Numeric reference rows per raw ID for Rule 4, or globally withheld for catalogue replay",
    )
    p.add_argument(
        "--catalogue-exclusions",
        type=Path,
        help="Development replay only. One global mask of isomer and curated row ordinals, with input hashes",
    )
    p.add_argument(
        "--training-export-cache",
        type=Path,
        help="Existing CSR cache root for a step-zero, masked training export only",
    )
    p.add_argument("--writer-offers", type=Path, help="Pinned raw V5 proposals for masked development only")
    p.add_argument("--fresh-observations", action="store_true", help="Seal a signed training export for fresh-v1")

    # Core v33 joint checkpoint (or Forward-v10 init for dry/verification runs)
    p.add_argument("--joint-ckpt", type=Path, default=None, help="Path to JointForwardPairformerV33 checkpoint (.pt)")
    p.add_argument(
        "--init-from-forward-ckpt",
        type=Path,
        default=None,
        help="Optional Forward-v10 ckpt to instantiate a fresh JointForwardPairformerV33 (verification only)",
    )
    p.add_argument("--no-ema", action="store_true", help="Load raw model_state_dict instead of ema_model_state_dict")
    p.add_argument("--spec2fp-ckpt", type=Path, default=None, help="Path to Spec2FP-v4 checkpoint")

    # Retrieval, template & reference stores
    p.add_argument("--isomers-index-dir", type=Path, default=None)
    p.add_argument("--isomers-morgan2-dir", type=Path, default=None)
    p.add_argument("--a1-priors", type=Path, default=None)
    p.add_argument(
        "--a1-context", choices=[A1_CONTEXT],
        help="Opt in for a step-zero training export. Serving inherits the checkpoint policy.",
    )
    p.add_argument("--curated-prior", type=Path, default=None)
    p.add_argument("--curated-missing", type=Path, default=None)
    p.add_argument("--reflib-v2", type=Path, default=None, help="Path to reflib_v2/ directory or reflib_v2.npz")
    p.add_argument(
        "--templates-store",
        type=Path,
        default=None,
        help="Path to reflib_v2_v10_sketches/ mmap store for pure-sim M=8 template retrieval",
    )
    p.add_argument("--analog-store", type=Path, default=None, help="Optional fallback DualSourceAnalogStore .npz")
    p.add_argument("--mol-store", type=Path, default=None, help="Optional persistent MolStore dir (default: temp dir)")

    # C3 generators
    p.add_argument("--brics-index", type=Path, default=None)
    p.add_argument("--isorefine-ckpt", type=Path, default=None)
    p.add_argument("--isorefine-trunk-ckpt", type=Path, default=None)
    p.add_argument("--disable-adm", action="store_true")
    p.add_argument("--disable-move-regio", action="store_true")
    p.add_argument("--disable-beam2step", action="store_true")
    p.add_argument("--enable-guided", dest="enable_guided", action="store_true", default=True)
    p.add_argument("--disable-guided", dest="enable_guided", action="store_false")
    p.add_argument("--disable-alt-hyps", action="store_true")
    p.add_argument("--precursor-physics", choices=("observed-ion-v1",))

    # Matched sigma_ppm & Stage-1/2 budgets
    p.add_argument("--ppm-tol", type=float, default=20.0)
    p.add_argument("--ppm-sigma-floor", type=float, default=2.0)
    p.add_argument("--pin-ppm-cal", action="store_true")
    p.add_argument("--top-k", type=int, default=25)
    p.add_argument("--max-db-candidates", type=int, default=256)
    p.add_argument("--max-candidates", type=int, default=608)
    p.add_argument("--curated-missing-min-cap", type=int, default=16)
    p.add_argument("--c3-max-candidates", type=int, default=48)
    p.add_argument("--move-top-seeds", type=int, default=5)
    p.add_argument("--move-top-k", type=int, default=16)
    p.add_argument("--beam2step-max-candidates", type=int, default=32)
    p.add_argument("--brics-max-candidates", type=int, default=64)
    p.add_argument("--max-guided-cands", type=int, default=48)
    p.add_argument("--guided-top-refs", type=int, default=8)
    p.add_argument("--guided-top-k-per-delta", type=int, default=12)
    p.add_argument("--guided-ppm-tol", type=float, default=12.0)
    p.add_argument("--isorefine-max-candidates", type=int, default=32)
    p.add_argument(
        "--isorefine-sampling", choices=ISOREFINE_POLICIES, help="Instrument a masked sampling comparison"
    )

    # Runtime & fail-safe controls
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument(
        "--scan-selection", choices=("coverage-v1",),
        help="Preserve the first precursor and maximize complementary TIC before the scan cap",
    )
    p.add_argument("--chunk-size", type=int, default=32)
    p.add_argument("--joint-batch-size", type=int, default=1)
    p.add_argument("--pass1-max-inst", type=int, default=1024)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--amp-dtype", type=str, default="auto", choices=("auto", "none", "fp32", "fp16", "bf16"))
    p.add_argument("--stage-deadline-s", type=float, default=DEFAULT_STAGE_DEADLINE_S)
    p.add_argument("--strict-no-failsafe", action="store_true")
    return p


def _load_reflib_v2(path: Path | None) -> Any:
    if path is None or not path.exists():
        return None
    from casmi.retrieval.reflib_v2 import Reflib

    return Reflib(path)


def _load_isorefine_runner(ckpt: Path | None, trunk_ckpt: Path | None, *, device: str) -> Any:
    if ckpt is None or not ckpt.is_file():
        return None
    from casmi.c3gen.isorefine_serve import IsoRefineServeRunner

    return IsoRefineServeRunner.load(ckpt, specuni_ckpt_path=trunk_ckpt, device=device)


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate field in exclusion file")
    return result


def _global_rows(rows: Any, name: str, *, limit: int = 2**63) -> np.ndarray:
    if (
        not isinstance(rows, list)
        or any(type(i) is not int or not 0 <= i < limit for i in rows)
        or any(i >= j for i, j in pairwise(rows))
    ):
        raise ValueError(f"{name}: expected strictly increasing integer row indices in range")
    ids = np.asarray(rows, dtype=np.int64)
    ids.setflags(write=False)
    return ids


def _read_exclusions(
    path: Path,
    uids: list[str],
    n_spec: int,
    *,
    expected_sha256: str | None = None,
    require_global: bool = False,
) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Reference exclusions changed during replay")
    masks = json.loads(raw, object_pairs_hook=_unique_fields)
    global_fields = {"version", "roster", "global_rows"}
    global_mask = isinstance(masks, dict) and set(masks) == global_fields
    if require_global:
        if (
            not global_mask
            or type(masks["version"]) is not int
            or masks["version"] != 1
            or not uids
            or len(set(uids)) != len(uids)
            or masks["roster"] != uids
        ):
            raise ValueError("Expected one global reference mask with the exact raw query roster")
        shared = _global_rows(masks["global_rows"], "global_rows", limit=n_spec)
        return dict.fromkeys(uids, shared)
    if global_mask:
        raise ValueError("Global reference mask requires catalogue exclusions")
    if not isinstance(masks, dict) or set(masks) != set(uids) or len(masks) != len(uids):
        raise ValueError("Reference masks and raw query roster differ")
    for uid, ids in masks.items():
        if not isinstance(ids, list) or any(type(i) is not int or i < 0 or i >= n_spec for i in ids):
            raise ValueError(f"{uid}: expected integer reference indices in range")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{uid}: repeated reference index")
    return {uid: np.asarray(ids, dtype=np.int64) for uid, ids in masks.items()}


def catalogue_input_hashes(
    test_pq: Path,
    reference_exclusions: Path,
    isomers_index_dir: Path,
    curated_prior: Path,
    curated_missing: Path,
    reflib_v2: Path,
) -> dict[str, str]:
    """Bind row ordinals to the exact query, library and catalogue identity tables.

    This verifies the source row spaces. The external judge owns alias closure
    and the decision which rows to withhold. No answers enter this process.
    """
    paths = {
        "test_pq": test_pq,
        "reference_exclusions": reference_exclusions,
        "curated_prior": curated_prior,
        "curated_missing": curated_missing,
    }
    for prefix, root, names in (
        ("isomers", isomers_index_dir, ("ik14", "group_off", "group_mass", "key_rows", "key")),
        ("reflib", reflib_v2, ("mol_metric_key", "mol_ik14", "spec_mol", "spec_orig_row")),
    ):
        paths.update({f"{prefix}/{name}.npy": root / f"{name}.npy" for name in names})
    return {name: slate_file_sha256(path) for name, path in paths.items()}


def _read_catalogue_exclusions(path: Path, expected: dict[str, str]) -> tuple[dict[str, np.ndarray], str]:
    """Read global numeric masks only. The loaders check bounds against the original row counts."""
    raw = path.read_bytes()
    payload = json.loads(raw, object_pairs_hook=_unique_fields)
    columns = ("isomer_rows", "curated_prior_rows", "curated_missing_rows")
    if (
        not isinstance(payload, dict)
        or set(payload) != {"version", "sha256", *columns}
        or type(payload["version"]) is not int
        or payload["version"] != 1
    ):
        raise ValueError("Unexpected catalogue mask schema")
    if payload["sha256"] != expected:
        raise ValueError("Catalogue mask and input fingerprints differ")
    masks = {name: _global_rows(payload[name], name) for name in columns}
    return masks, hashlib.sha256(raw).hexdigest()


def _require_masked_assets(args: argparse.Namespace) -> None:
    """Optional inference assets must not disappear silently from the masked comparison."""
    required = {
        "--spec2fp-ckpt": args.spec2fp_ckpt,
        "--brics-index": args.brics_index,
        "--isorefine-ckpt": args.isorefine_ckpt,
        "--isorefine-trunk-ckpt": args.isorefine_trunk_ckpt,
        "--a1-priors": args.a1_priors,
        "isomer fp.npy": (args.isomers_morgan2_dir or args.isomers_index_dir) / "fp.npy",
    }
    for name, path in required.items():
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Catalogue replay requires {name} ({path})")
    if args.templates_store is None or not args.templates_store.is_dir():
        raise FileNotFoundError(f"Catalogue replay requires --templates-store ({args.templates_store})")


def _check_requested_assets(args: argparse.Namespace) -> None:
    """An omitted optional feature is distinct from an explicitly requested but missing one."""
    for name in (
        "joint_ckpt", "spec2fp_ckpt", "curated_prior", "curated_missing", "brics_index",
        "isorefine_ckpt", "isorefine_trunk_ckpt", "a1_priors",
    ):
        path = getattr(args, name)
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Missing --{name.replace('_', '-')} file {path}")
    if args.reflib_v2 is not None and not args.reflib_v2.exists():
        raise FileNotFoundError(f"Missing --reflib-v2 at {args.reflib_v2}")
    if args.templates_store is not None and not args.templates_store.is_dir():
        raise FileNotFoundError(f"Missing --templates-store at {args.templates_store}")
    if args.isomers_morgan2_dir is not None and not (args.isomers_morgan2_dir / "fp.npy").is_file():
        raise FileNotFoundError(f"Missing --isomers-morgan2-dir/fp.npy under {args.isomers_morgan2_dir}")


def _check_isomer_rows(args: argparse.Namespace, retriever: WholeDBRetriever | None) -> None:
    if args.isomers_index_dir is None and args.isomers_morgan2_dir is None and args.a1_priors is None:
        return
    if retriever is None:
        raise ValueError("Requested isomer index is incomplete")
    n = len(retriever.ik14)
    if not n or int(retriever.group_off[-1]) != n or len(retriever.smiles_off) != n + 1:
        raise ValueError("Inconsistent structure and SMILES index row spaces")
    fp = retriever.fp_u64
    if fp is not None and (fp.shape != (n, 32) or fp.dtype != np.uint64):
        raise ValueError("Morgan2 row count or layout differs from the isomer index")
    prior = retriever.a1_u8
    if prior is not None and (prior.ndim != 2 or len(prior) != n or prior.shape[1] < 2 or prior.dtype != np.uint8):
        raise ValueError("Prior row count or layout differs from the isomer index")


def main(argv: Sequence[str] | None = None, *, reflib_exclude_fn: Callable | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    replay = args.export_slates is not None or args.slate_digests is not None
    if args.isorefine_sampling is not None and (
        args.catalogue_exclusions is None or args.slate_digests is None
        or args.training_export_cache is not None or args.isorefine_max_candidates != 32
    ):
        raise ValueError("IsoRefine sampling requires a full masked development replay with 32 proposals")
    if args.audit_stages and (
        not replay or args.reference_exclusions is None or args.catalogue_exclusions is not None
        or args.joint_batch_size != 1
    ):
        raise ValueError("--audit-stages requires single-bag unmasked reference replay")
    writer = None
    if args.writer_offers is not None and (
        args.catalogue_exclusions is None or args.slate_digests is None or args.training_export_cache is not None
    ):
        raise ValueError("Writer offers require a full masked development replay")
    if args.a1_context and args.training_export_cache is None:
        raise ValueError("Explicit A1 context is restricted to step-zero training exports")
    if args.training_export_cache is not None and (
        args.export_slates is None or args.catalogue_exclusions is None
    ):
        raise ValueError("Shared training cache is restricted to masked assembly-only exports")
    if args.catalogue_exclusions is not None and (
        not replay
        or args.reference_exclusions is None
        or args.reflib_v2 is None
        or args.isomers_index_dir is None
        or args.curated_prior is None
        or args.curated_missing is None
        or args.analog_store is not None
        or args.max_queries is not None
    ):
        raise ValueError(
            "Catalogue masks require full replay, reference exclusions and explicit catalogue files"
        )
    if args.catalogue_exclusions is None:
        _check_requested_assets(args)
    eff_dev_str = (
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else str(args.device)
    )
    eff_device = torch.device(eff_dev_str)
    amp_dtype = resolve_serve_amp_dtype(args.amp_dtype, eff_device)

    test_pq = args.test_parquet or discover_input_file(args.input_dir, "test.parquet")
    if test_pq is None or not test_pq.is_file():
        raise FileNotFoundError(
            f"Could not locate test.parquet (checked {args.test_parquet} and {args.input_dir})"
        )

    bags = load_test_bags(test_pq, max_queries=args.max_queries)
    logger.info("Loaded %d sanitized query bags from %s", len(bags), test_pq)

    capture = None
    excluded = None
    if replay:
        if (
            args.joint_ckpt is None
            or not args.joint_ckpt.is_file()
            or args.no_ema
            or not args.strict_no_failsafe
            or not args.pin_ppm_cal
            or args.mol_store is not None
            or reflib_exclude_fn is not None
        ):
            raise ValueError(
                "Replay requires a joint checkpoint, default EMA, strict pinned ppm and a fresh store"
            )
        skip = {
            "export_slates",
            "audit_stages",
            "slate_digests",
            "output_csv",
            "report_json",
            "input_dir",
            "test_parquet",
            "a1_context",
            "joint_ckpt",
            "reference_exclusions",
            "catalogue_exclusions",
            "training_export_cache",
            "writer_offers",
            "fresh_observations",
        }
        if args.precursor_physics is None:
            skip.add("precursor_physics")
        if args.scan_selection is None:
            skip.add("scan_selection")
        if args.isorefine_sampling is None:
            skip.add("isorefine_sampling")
        provenance = {
            "checkpoint_sha256": slate_file_sha256(args.joint_ckpt),
            "policy": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in skip
            },
        }
        if args.catalogue_exclusions is not None:
            _require_masked_assets(args)
            hashes = catalogue_input_hashes(
                test_pq,
                args.reference_exclusions,
                args.isomers_index_dir,
                args.curated_prior,
                args.curated_missing,
                args.reflib_v2,
            )
            excluded, digest = _read_catalogue_exclusions(args.catalogue_exclusions, hashes)
            if args.writer_offers is not None:
                from casmi.v33.writer_union import RECEIPT_SHA256, WriterOffers

                writer = WriterOffers.load(args.writer_offers, test_pq)
                provenance["writer_offers_sha256"] = RECEIPT_SHA256
            provenance.update(
                test_sha256=hashes["test_pq"],
                exclusions_sha256=hashes["reference_exclusions"],
                catalogue_exclusions_sha256=digest,
            )
        else:
            provenance.update(
                test_sha256=slate_file_sha256(test_pq),
                exclusions_sha256=slate_file_sha256(args.reference_exclusions)
                if args.reference_exclusions
                else None,
            )
        capture = ServeSlateCapture(
            export_dir=args.export_slates,
            digest_path=args.slate_digests,
            provenance=provenance,
            training_cache=args.training_export_cache,
            audit_stages=args.audit_stages,
        )
    min_k = int(args.max_candidates) + max(0, int(args.isorefine_max_candidates))
    if args.joint_ckpt is not None and args.joint_ckpt.is_file():
        joint_model, adducts, ckpt_meta = load_joint_v33_checkpoint(
            args.joint_ckpt,
            device=eff_device,
            prefer_ema=(not args.no_ema),
            min_k_total=min_k,
        )
    elif args.init_from_forward_ckpt is not None and args.init_from_forward_ckpt.is_file():
        joint_model, adducts, ckpt_meta = build_joint_v33_from_forward_ckpt(
            args.init_from_forward_ckpt,
            device=eff_device,
            min_k_total=min_k,
        )
    else:
        raise FileNotFoundError("Provide --joint-ckpt (or --init-from-forward-ckpt for verification)")
    from casmi.v33.observations import runtime as observation_runtime

    observation_binding = observation_runtime(args, ckpt_meta, capture)
    if excluded is not None:
        # Stage-6 training exports also wrap a trained OOF Forward at joint step zero.
        if not ckpt_meta.get("used_ema") or (args.slate_digests and (ckpt_meta.get("step") or 0) <= 0):
            raise ValueError("Catalogue replay requires EMA and raw scoring requires a trained joint model")
        if args.training_export_cache is not None and ckpt_meta.get("step") != 0:
            raise ValueError("Shared training cache requires a step-zero OOF Forward wrapper")
        if not joint_model.pairformer.cfg.use_template_track or joint_model.joint_cfg.max_templates <= 0:
            raise ValueError("Catalogue replay requires a template-enabled checkpoint")
    if args.a1_context:
        joint_model.joint_cfg = replace(joint_model.joint_cfg, a1_context=args.a1_context)
    a1_context = getattr(joint_model.joint_cfg, "a1_context", None)
    if a1_context:
        ckpt_meta["a1_context"] = a1_context
    logger.info("Loaded JointForwardPairformerV33: %s (amp=%s)", json.dumps(ckpt_meta), amp_dtype)

    spec2fp_scorer = (
        Spec2FPv4WindowScorer.from_checkpoint(args.spec2fp_ckpt, device=eff_dev_str)
        if (args.spec2fp_ckpt is not None and args.spec2fp_ckpt.is_file())
        else None
    )
    if excluded is None:
        curated = CuratedCatalogue.load(args.curated_prior, args.curated_missing)
    else:
        curated = CuratedCatalogue.load(
            args.curated_prior,
            args.curated_missing,
            exclude_prior_rows=excluded["curated_prior_rows"],
            exclude_missing_rows=excluded["curated_missing_rows"],
        )
    retriever = WholeDBRetriever.load(
        args.isomers_index_dir,
        isomers_morgan2_dir=args.isomers_morgan2_dir,
        a1_priors_path=args.a1_priors,
        **({"a1_context": a1_context} if a1_context else {}),
    )
    _check_isomer_rows(args, retriever)
    if excluded is not None:
        if retriever is None or retriever.fp_u64 is None or retriever.a1_u8 is None:
            raise ValueError("Catalogue masking requires a complete isomer index")
        retriever = retriever.without_rows(excluded["isomer_rows"])
    reflib = _load_reflib_v2(args.reflib_v2)
    if args.reference_exclusions is not None:
        if reflib_exclude_fn is not None or reflib is None or capture is None:
            raise ValueError("Rule-4 reference masks require a library, one mask source and replay mode")
        masks = _read_exclusions(
            args.reference_exclusions,
            [b.molecule_id for b in bags],
            reflib.n_spec,
            expected_sha256=capture.provenance["exclusions_sha256"],
            require_global=excluded is not None,
        )

        def _exclude(bag, scans):
            return masks[bag.molecule_id]

        reflib_exclude_fn = _exclude
    if reflib_exclude_fn is not None and reflib is None:
        raise ValueError("Masked replay requires the reference library")
    sketch_store = (
        ReflibV10SketchStore(args.templates_store)
        if (args.templates_store is not None and args.templates_store.is_dir())
        else None
    )
    analog_store = None if reflib is not None else DualSourceAnalogStore.load(args.analog_store)
    brics_index = (
        BRICSSynthonIndex.load(args.brics_index)
        if (args.brics_index is not None and args.brics_index.is_file())
        else None
    )
    isorefine_runner = _load_isorefine_runner(args.isorefine_ckpt, args.isorefine_trunk_ckpt, device=eff_dev_str)
    if excluded is not None and any(
        asset is None for asset in (spec2fp_scorer, brics_index, isorefine_runner, sketch_store)
    ):
        raise ValueError("Missing catalogue replay asset")
    if sketch_store is not None and (reflib is None or sketch_store.n_spectra != reflib.n_spec):
        raise ValueError("Template and reference spectrum row counts differ")

    report = run_v33_serving(
        bags=bags,
        joint_model=joint_model,
        adduct_vocab=adducts,
        curated=curated,
        retriever=retriever,
        reflib=reflib,
        reflib_exclude_fn=reflib_exclude_fn,
        sketch_store=sketch_store,
        analog_store=analog_store,
        spec2fp_scorer=spec2fp_scorer,
        brics_index=brics_index,
        isorefine_runner=isorefine_runner,
        mol_store_dir=args.mol_store,
        output_csv=args.output_csv,
        top_k=args.top_k,
        ppm_tol=args.ppm_tol,
        ppm_sigma_floor=args.ppm_sigma_floor,
        pin_ppm_cal=args.pin_ppm_cal,
        max_db_candidates=args.max_db_candidates,
        max_candidates=args.max_candidates,
        curated_missing_min_cap=args.curated_missing_min_cap,
        c3_max_candidates=args.c3_max_candidates,
        use_c3_analog_delta_m=(not args.disable_adm),
        enable_move_regioisomers=(not args.disable_move_regio),
        move_top_seeds=args.move_top_seeds,
        move_top_k=args.move_top_k,
        enable_beam2step=(not args.disable_beam2step),
        beam2step_max_candidates=args.beam2step_max_candidates,
        brics_max_candidates=args.brics_max_candidates,
        enable_guided=bool(args.enable_guided),
        guided_top_refs=args.guided_top_refs,
        guided_top_k_per_delta=args.guided_top_k_per_delta,
        guided_ppm_tol=args.guided_ppm_tol,
        max_guided_cands=args.max_guided_cands,
        isorefine_max_candidates=args.isorefine_max_candidates,
        **({"isorefine_sampling": args.isorefine_sampling} if args.isorefine_sampling is not None else {}),
        enable_alt_hypotheses=(not args.disable_alt_hyps),
        precursor_physics=args.precursor_physics,
        chunk_size=args.chunk_size,
        scan_selection=args.scan_selection,
        joint_batch_size=args.joint_batch_size,
        pass1_max_inst=args.pass1_max_inst,
        workers=args.workers,
        use_heavy_3cut=True,
        device=eff_dev_str,
        amp_dtype=amp_dtype,
        stage_deadline_s=args.stage_deadline_s,
        strict_no_failsafe=args.strict_no_failsafe,
        slate_capture=capture,
        **({"observation_binding": observation_binding} if observation_binding is not None else {}),
        **({"writer_offers": writer} if writer is not None else {}),
    )
    ckpt_meta["effective_k_total"] = max(ckpt_meta["effective_k_total"], report["max_slate_size"])
    report["checkpoint_meta"] = ckpt_meta
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "v33 serving done: %d queries, %d fallbacks, %d fp32_fb, %.2fs (peak RSS %.1f MB, VRAM %.1f MB) -> %s",
        report["n_queries"],
        report["n_fallbacks"],
        report["n_fp32_fallbacks"],
        report["total_wall_s"],
        report["peak_rss_mb"],
        report["peak_vram_mb"],
        report["output_csv"],
    )
    print(json.dumps(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
