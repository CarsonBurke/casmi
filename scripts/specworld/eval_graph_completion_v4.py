"""Fully Decoupled GPU-Saturated Eval for `GraphCompletionDecoder v4` (Core-Rewrite + Spectrum CFG)
head-to-head against `gc_real_distill_v3` on `z_np (204q, 96 heavy)` and `W1 C3/np (97q, 15 heavy)`
under BOTH `masked` and `v4clean`, using the EXACT SAME shared production donor builder and job planner
(`casmi.specworld.gc_serve.plan_gc_query_jobs`) as live serving.

ZERO CPU RDKit inside GPU leases:
  0. `--phase gpu_retrieve_se` (optional ~25s GPU): SpecEmbed-v3 donor retrieval for `masked` and `v4clean`
     (zero Atom-pLDDT donor scoring, matching live `gc_serve.py`!).
  1. `--phase cpu_donors` (`cpujob --threads 4`): resolves formulas via GCv3's guarded
     `resolve_query_formula_menu`, plans jobs strictly via `gc_serve.plan_gc_query_jobs`, emits versioned
     fail-closed `prep_receipt` (`casmi_gcv4_prep_receipt_v2`) + full `donor_copy_audit` across ALL admitted
     donor jobs, and builds the identical-planner capped heavy-16 timing probe workload.
  2. `--phase gpu_decode`: validates EVERY arm's versioned prep receipt & audit fail-closed, runs batch-order-
     and cap-independent GPU decode (`query_ids`, per-draw identity RNG, `(qid, formula)` FP keying), plus the
     live `torch.amp.autocast('cuda', dtype=torch.float16)` timing probe on the production donor planner.
  3. `--phase cpu_render` (`cpujob --threads 4`): parallel RDKit render, `(qid, formula)` FP scoring,
     provenance-preserving dedupe before capping, and probe CPU rendering + `summarize_fp16_graph_draws`.
  4. `--phase gpu_rerank`: validates mandatory donor audits (fail-closed, zero default-to-0), `SpecUni v29`
     reranking, portfolio unions, `W1` MRR + `SwapGuard`, hit provenance attribution, and forensic audit.

ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO sealed `H2` access.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import multiprocessing as mp
import pickle
import sys
import time
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numba
import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/library_open_v2").exists() else ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import compile_cache, usage  # noqa: E402
from casmi.absent.error_map_edit import DEFAULT_SPECTRA_STORE  # noqa: E402
from casmi.chem import ELEMENT_INDEX, MetricKeys  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore  # noqa: E402
from casmi.metric import grouped_rr  # noqa: E402
from casmi.plddt.mcs_data import mol_from_packed  # noqa: E402
from casmi.plddt.search import load_plddt_head, score_smiles_bags_plddt  # noqa: E402
from casmi.plddt.train import DEFAULT_SPECUNI_CKPT, load_frozen_specuni  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.bond_frontier import BondFrontierState  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.discrete_generator import (  # noqa: E402
    GraphCompletionConfig,
    GraphCompletionDecoder,
)
from casmi.specworld.gc_serve import (  # noqa: E402
    GraphCompletionServeConfig,
    _split_jobs_across_cfg_scales,
    build_partial_donors_v4_live,
    compute_gc_max_total_draws,
    plan_gc_formula_quotas,
    plan_gc_query_jobs,
    resolve_gc_amp_dtype,
    resolve_gc_query_cap,
    resolve_gc_serve_policy,
)
from casmi.specworld.graph_completion_data import (  # noqa: E402
    _build_store_adduct_lut,
    _build_store_pol_lut,
)
from scripts.specworld.diagnose_gc_v3_2x2_taxonomy import (  # noqa: E402
    FAST_DECODE_BUCKETS,
    _build_v4_forbid,
    _load_panels,
    _summarize_4bucket,
)
from scripts.specworld.eval_graph_completion import (  # noqa: E402
    DEFAULT_PLDDT_CKPT,
    _derangement,
    _formula_vec_and_mass,
    _load_fh_top2_map,
    _load_query_scans,
    _resolve_mkeys_and_fps,
    _soft_fp_tanimoto,
    compute_portfolio_union,
)
from scripts.specworld.eval_graph_completion_v3 import (  # noqa: E402
    _bucket_for_formula,
    _record_donor_forbid,
    _render_payload_chunk,
    _smiles_embargo_keys,
    resolve_query_formula_menu,
    retrieve_unified_specembed_v3_donors,
    summarize_fp16_graph_draws,
)

RDLogger.DisableLog("rdApp.*")

RETRIEVAL_RECEIPT_FORMAT: str = "casmi_gcv4_retrieval_receipt_v1"
PREP_RECEIPT_FORMAT: str = "casmi_gcv4_prep_receipt_v4"
HANDOFF_RECEIPT_FORMAT: str = "casmi_gcv4_handoff_receipt_v1"
FORMULA_GUARD_TAG: str = "resolve_query_formula_menu_blind_v3"
UNIFIED_DONOR_POLICY_TAG: str = "gc_serve_v4_unified"
REQUIRED_AUDIT_INT_FIELDS: tuple[str, ...] = (
    "n_queries_audited",
    "n_admitted_donor_jobs",
    "n_empty_start_jobs",
    "truth_copy_source_leaks",
    "truth_copy_full_subgraph_leaks",
    "embargo_leaks",
)
REQUIRED_REGIME_AUDIT_POOLS: tuple[str, ...] = (
    "z_np_Rret",
    "z_np_Fret",
    "w1_c3np_Rret",
    "w1_c3np_Fret",
)
DONOR_PROVENANCE_TAGS: frozenset[str] = frozenset(
    {"donor_full_regio", "donor_partial_same", "donor_partial_cross", "donor_partial"}
)


def compute_ordered_qids_sha256(qids: list[int]) -> str:
    h = hashlib.sha256()
    h.update(f"{len(qids)}\n".encode())
    for q in qids:
        h.update(f"{int(q)}\n".encode())
    return h.hexdigest()


def compute_panel_scan_identity_sha256(records: list[dict[str, Any]], spec_field: str) -> str:
    h = hashlib.sha256()
    h.update(f"{spec_field}|{len(records)}\n".encode())
    for rec in records:
        qid = int(rec["qid"])
        scans = ",".join(str(int(s)) for s in rec.get(spec_field, ()))
        h.update(f"{qid}|{scans}\n".encode())
    return h.hexdigest()


def compute_formula_provenance_sha256(entries: list[tuple[int, list[str], bool]]) -> str:
    h = hashlib.sha256()
    h.update(f"{len(entries)}\n".encode())
    for qid, forms, unres in entries:
        h.update(f"{int(qid)}|{'1' if unres else '0'}|{','.join(str(f) for f in forms)}\n".encode())
    return h.hexdigest()


def compute_planner_config_sha256(
    serve_cfg: GraphCompletionServeConfig,
    *,
    donor_policy: str = UNIFIED_DONOR_POLICY_TAG,
) -> str:
    payload = {
        "donor_policy": str(donor_policy),
        "k_per_query": int(serve_cfg.k_per_query),
        "k_empty_db": int(serve_cfg.k_empty_db),
        "max_donors": int(serve_cfg.max_donors),
        "draws_per_donor": int(serve_cfg.draws_per_donor),
        "draws_empty": int(serve_cfg.draws_empty),
        "rounds": int(serve_cfg.rounds),
        "cos_gate": round(float(serve_cfg.cos_gate), 6),
        "fallback_cos_gate": round(float(serve_cfg.fallback_cos_gate), 6),
        "temperatures": [round(float(x), 6) for x in serve_cfg.temperatures],
        "draw_atom_sq_budget": int(serve_cfg.draw_atom_sq_budget),
        "min_total_draws": int(serve_cfg.min_total_draws),
        "max_total_draws": int(serve_cfg.max_total_draws),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def compute_jobs_payload_sha256(
    jobs: list[tuple[Any, ...]],
    records: list[dict[str, Any]],
) -> str:
    h = hashlib.sha256()
    h.update(f"{len(jobs)}\n".encode())
    n_rec = len(records)
    for raw_j in jobs:
        qi, fi, quota, form, d_sub, n_dr, prov = _normalize_job_tuple(raw_j)
        if not (0 <= qi < n_rec):
            raise ValueError(f"Job query index qi={qi} out of range [0, {n_rec})")
        qid = int(records[qi]["qid"])
        h.update(f"{qi}|{qid}|{fi}|{quota}|{form}|{n_dr}|{prov}|".encode())
        if d_sub is None:
            h.update(b"EMPTY\n")
        else:
            da, db, dq = d_sub
            da_b = np.ascontiguousarray(da, dtype=np.int16).tobytes()
            db_b = np.ascontiguousarray(db, dtype=np.int8).tobytes()
            dq_b = np.ascontiguousarray(dq, dtype=np.int8).tobytes()
            h.update(f"{len(da)}|".encode())
            h.update(da_b)
            h.update(b"|")
            h.update(db_b)
            h.update(b"|")
            h.update(dq_b)
            h.update(b"\n")
    return h.hexdigest()


def compute_audit_summary_sha256(audit: Mapping[str, Any]) -> str:
    vals = {field: int(audit[field]) for field in REQUIRED_AUDIT_INT_FIELDS}
    return hashlib.sha256(json.dumps(vals, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_raw_retrieval_pool(
    records: list[dict[str, Any]],
    donors_list: list[Any],
    *,
    regime: str,
    panel: str,
    ret_tag: str,
    spec_field: str,
) -> dict[str, Any]:
    if len(records) != len(donors_list):
        raise ValueError(f"Retrieval count mismatch for {regime}/{panel}_{ret_tag}: {len(donors_list)} != {len(records)}")
    qids = [int(r["qid"]) for r in records]
    by_qid = {int(r["qid"]): d for r, d in zip(records, donors_list, strict=True)}
    if len(by_qid) != len(records):
        raise ValueError(f"Duplicate qids in retrieval records for {regime}/{panel}_{ret_tag}")
    return {
        "retrieval_receipt": {
            "format": RETRIEVAL_RECEIPT_FORMAT,
            "regime": str(regime),
            "panel": str(panel),
            "ret_tag": str(ret_tag),
            "spec_field": str(spec_field),
            "n_queries": len(qids),
            "ordered_qids_sha256": compute_ordered_qids_sha256(qids),
            "panel_scan_identity_sha256": compute_panel_scan_identity_sha256(records, spec_field),
        },
        "by_qid": by_qid,
    }


def validate_raw_retrieval_pool(
    raw_pool: Any,
    records: list[dict[str, Any]],
    *,
    regime: str,
    panel: str,
    ret_tag: str,
    spec_field: str,
) -> dict[int, list[Any]]:
    """Fail-closed validator for `gpu_retrieve_se` -> `cpu_donors` handoff (rejects bare positional lists!)."""
    ctx = f"{regime}/{panel}_{ret_tag}"
    if not isinstance(raw_pool, Mapping):
        raise ValueError(
            f"Legacy positional retrieval pool rejected for {ctx}: expected keyed mapping with `retrieval_receipt` "
            "(rebuild with `--phase gpu_retrieve_se`)"
        )
    receipt = raw_pool.get("retrieval_receipt")
    if not isinstance(receipt, Mapping):
        raise ValueError(f"Retrieval pool for {ctx} missing required `retrieval_receipt`")
    if str(receipt.get("format") or "") != RETRIEVAL_RECEIPT_FORMAT:
        raise ValueError(
            f"Unsupported retrieval_receipt format for {ctx}: got {receipt.get('format')!r}, "
            f"expected {RETRIEVAL_RECEIPT_FORMAT!r}"
        )
    for k, exp in (("regime", regime), ("panel", panel), ("ret_tag", ret_tag), ("spec_field", spec_field)):
        if str(receipt.get(k) or "") != str(exp):
            raise ValueError(f"Retrieval receipt mismatch for {ctx}: {k}={receipt.get(k)!r} != {exp!r}")
    exp_qids = [int(r["qid"]) for r in records]
    if int(receipt.get("n_queries", -1)) != len(exp_qids):
        raise ValueError(f"Retrieval receipt query count mismatch for {ctx}: {receipt.get('n_queries')} != {len(exp_qids)}")
    if str(receipt.get("ordered_qids_sha256") or "") != compute_ordered_qids_sha256(exp_qids):
        raise ValueError(f"Retrieval receipt ordered_qids_sha256 mismatch for {ctx}")
    if str(receipt.get("panel_scan_identity_sha256") or "") != compute_panel_scan_identity_sha256(records, spec_field):
        raise ValueError(f"Retrieval receipt panel_scan_identity_sha256 mismatch for {ctx}")
    by_qid = raw_pool.get("by_qid")
    if not isinstance(by_qid, Mapping):
        raise ValueError(f"Retrieval pool for {ctx} missing `by_qid` mapping")
    norm_by_qid = {int(k): v for k, v in by_qid.items()}
    if set(norm_by_qid.keys()) != set(exp_qids):
        raise ValueError(f"Retrieval pool `by_qid` keys do not match current panel qids for {ctx}")
    return norm_by_qid


def record_has_db_incumbents(rec: Mapping[str, Any]) -> bool:
    """Resolve actual DB-incumbent presence independently of usable donor seed availability
    (matching `serve_pass2_v14.py`: a query with DB rows still gets `k_per_query=24` even if
    0 usable donor SMILES survive!)."""
    if "has_db_incumbents" in rec and rec["has_db_incumbents"] is not None:
        return bool(rec["has_db_incumbents"])
    if "n_db_cands" in rec and rec["n_db_cands"] is not None:
        return int(rec["n_db_cands"]) > 0
    if "db_incumbent_count" in rec and rec["db_incumbent_count"] is not None:
        return int(rec["db_incumbent_count"]) > 0
    return bool(rec.get("seed_mks") or rec.get("seed_smiles"))


def _load_eval_panels() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load `z_np`, `npex`, and `W1 C3/np` panels with persisted `has_db_incumbents` resolved from
    actual DB candidate rows (`lists_s3.parquet` for W1) independently of usable donor seeds."""
    znp_records, npex_records, w1_c3_records = _load_panels()
    w1_lists_p = DATA_ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input/lists_s3.parquet"
    w1_db_bags: set[int] | None = None
    if w1_lists_p.is_file():
        w1_db_bags = {
            int(b)
            for b in pl.read_parquet(check_unsealed(w1_lists_p), columns=["bag_id"])["bag_id"].unique().to_list()
        }
    for rec in znp_records:
        if "has_db_incumbents" not in rec or rec["has_db_incumbents"] is None:
            rec["has_db_incumbents"] = record_has_db_incumbents(rec)
    for rec in w1_c3_records:
        if "has_db_incumbents" not in rec or rec["has_db_incumbents"] is None:
            if w1_db_bags is not None and "bag_id" in rec:
                rec["has_db_incumbents"] = int(rec["bag_id"]) in w1_db_bags
            else:
                rec["has_db_incumbents"] = record_has_db_incumbents(rec)
    return znp_records, npex_records, w1_c3_records


def compute_formula_quota_plan_sha256(
    plan_entries: list[tuple[int, bool, int, list[tuple[str, int]], bool]],
) -> str:
    h = hashlib.sha256()
    h.update(f"{len(plan_entries)}\n".encode())
    for qid, has_inc, k_cap, fq_list, unres in plan_entries:
        fq_str = ",".join(f"{fi}:{f}:{int(q)}" for fi, (f, q) in enumerate(fq_list))
        h.update(f"{int(qid)}|{'1' if has_inc else '0'}|{int(k_cap)}|{'1' if unres else '0'}|{fq_str}\n".encode())
    return h.hexdigest()


def build_arm_handoff_receipt(
    records: list[dict[str, Any]],
    *,
    regime: str,
    panel: str,
    arm_name: str,
    spec_field: str,
) -> dict[str, Any]:
    qids = [int(r["qid"]) for r in records]
    return {
        "format": HANDOFF_RECEIPT_FORMAT,
        "regime": str(regime),
        "panel": str(panel),
        "arm_name": str(arm_name),
        "spec_field": str(spec_field),
        "n_queries": len(qids),
        "ordered_qids_sha256": compute_ordered_qids_sha256(qids),
        "panel_scan_identity_sha256": compute_panel_scan_identity_sha256(records, spec_field),
    }


def validate_arm_handoff_cache(
    arm_data: Any,
    records: list[dict[str, Any]],
    *,
    data_key: str,
    regime: str,
    panel: str,
    arm_name: str,
    spec_field: str,
) -> dict[int, Any]:
    """Fail-closed validator for decode->render (`q_refs_by_qid`) and render->rerank (`dedup_by_qid`)
    handoffs: verifies ordered `(qid, scan_ids)` and rejects positional lists so all joins are strictly by `qid`."""
    ctx = f"{regime}/{arm_name}/{data_key}"
    if not isinstance(arm_data, Mapping):
        raise ValueError(f"Arm handoff payload for {ctx} is not a mapping")
    receipt = arm_data.get("handoff_receipt")
    if not isinstance(receipt, Mapping):
        raise ValueError(f"Legacy or unaudited arm handoff for {ctx}: missing required `handoff_receipt`")
    if str(receipt.get("format") or "") != HANDOFF_RECEIPT_FORMAT:
        raise ValueError(
            f"Unsupported handoff_receipt format for {ctx}: got {receipt.get('format')!r}, "
            f"expected {HANDOFF_RECEIPT_FORMAT!r}"
        )
    for k, exp in (("regime", regime), ("panel", panel), ("arm_name", arm_name), ("spec_field", spec_field)):
        if str(receipt.get(k) or "") != str(exp):
            raise ValueError(f"Handoff receipt mismatch for {ctx}: {k}={receipt.get(k)!r} != {exp!r}")
    exp_qids = [int(r["qid"]) for r in records]
    if int(receipt.get("n_queries", -1)) != len(exp_qids):
        raise ValueError(f"Handoff receipt query count mismatch for {ctx}: {receipt.get('n_queries')} != {len(exp_qids)}")
    if str(receipt.get("ordered_qids_sha256") or "") != compute_ordered_qids_sha256(exp_qids):
        raise ValueError(f"Handoff receipt ordered_qids_sha256 mismatch for {ctx}")
    if str(receipt.get("panel_scan_identity_sha256") or "") != compute_panel_scan_identity_sha256(records, spec_field):
        raise ValueError(f"Handoff receipt panel_scan_identity_sha256 mismatch for {ctx}")
    payload = arm_data.get(data_key)
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Legacy positional handoff payload rejected for {ctx}: expected `qid`-keyed mapping `{data_key}`"
        )
    norm_by_qid = {int(k): v for k, v in payload.items()}
    if set(norm_by_qid.keys()) != set(exp_qids):
        raise ValueError(f"Handoff `{data_key}` keys do not match current panel qids for {ctx}")
    return norm_by_qid


def _resolve_panel_formula_state(
    records: list[dict[str, Any]],
    *,
    fh_top2_map: dict[int, list[tuple[str, float]]] | None,
    serve_cfg: GraphCompletionServeConfig | None = None,
    formula_field: str = "blind_formula",
) -> tuple[
    list[tuple[int, list[str], bool]],
    list[tuple[int, bool, int, list[tuple[str, int]], bool]],
    list[int],
    dict[int, dict[int, tuple[str, int]]],
]:
    use_cfg = serve_cfg if serve_cfg is not None else GraphCompletionServeConfig()
    formula_entries: list[tuple[int, list[str], bool]] = []
    plan_entries: list[tuple[int, bool, int, list[tuple[str, int]], bool]] = []
    unresolved_qids: list[int] = []
    expected_plan_by_qid: dict[int, dict[int, tuple[str, int]]] = {}
    for rec in records:
        qid = int(rec["qid"])
        f_menu, _raw_q, unres = resolve_query_formula_menu(
            rec, formula_field=formula_field, fh_top2_map=fh_top2_map
        )
        has_inc = record_has_db_incumbents(rec)
        k_cap = resolve_gc_query_cap(has_db_incumbents=has_inc, cfg=use_cfg)
        f_menu_use, quotas = plan_gc_formula_quotas(f_menu, k_cap=k_cap)
        forms = [str(f) for f, _ in f_menu_use]
        fq_list = [(str(f), int(q)) for (f, _), q in zip(f_menu_use, quotas, strict=True)]
        if unres:
            unresolved_qids.append(qid)
        formula_entries.append((qid, forms, bool(unres)))
        plan_entries.append((qid, has_inc, int(k_cap), fq_list, bool(unres)))
        expected_plan_by_qid[qid] = {fi: (form, quota) for fi, (form, quota) in enumerate(fq_list)}
    return formula_entries, plan_entries, unresolved_qids, expected_plan_by_qid


def build_prep_receipt(
    *,
    regime: str,
    panel: str,
    ret_tag: str,
    spec_field: str,
    records: list[dict[str, Any]],
    formula_entries: list[tuple[int, list[str], bool]],
    unresolved_qids: list[int],
    jobs: list[tuple[Any, ...]],
    donor_copy_audit: Mapping[str, Any],
    serve_cfg: GraphCompletionServeConfig,
    plan_entries: list[tuple[int, bool, int, list[tuple[str, int]], bool]] | None = None,
    donor_policy: str = UNIFIED_DONOR_POLICY_TAG,
) -> dict[str, Any]:
    qids = [int(r["qid"]) for r in records]
    n_donor_jobs = 0
    n_empty_jobs = 0
    for raw_j in jobs:
        _qi, _fi, _q, _f, d_sub, _ndr, prov = _normalize_job_tuple(raw_j)
        if prov == "empty_start" and d_sub is None:
            n_empty_jobs += 1
        elif prov != "empty_start" and d_sub is not None:
            n_donor_jobs += 1
        else:
            raise ValueError(f"Inconsistent job provenance/donor_subgraph pair: prov={prov!r}, has_donor={d_sub is not None}")
    if plan_entries is None:
        # Derive plan_entries from records + formula_entries when called directly in fixtures
        plan_entries = []
        for rec, (qid_e, forms_e, unres_e) in zip(records, formula_entries, strict=True):
            has_inc = record_has_db_incumbents(rec)
            k_cap = resolve_gc_query_cap(has_db_incumbents=has_inc, cfg=serve_cfg)
            syn_menu = [(f, 0.5) for f in forms_e]
            fm_u, qts_u = plan_gc_formula_quotas(syn_menu, k_cap=k_cap)
            fq_u = [(str(f), int(q)) for (f, _), q in zip(fm_u, qts_u, strict=True)]
            plan_entries.append((int(qid_e), has_inc, int(k_cap), fq_u, bool(unres_e)))
    return {
        "format": PREP_RECEIPT_FORMAT,
        "formula_guard": FORMULA_GUARD_TAG,
        "donor_policy": str(donor_policy),
        "regime": str(regime),
        "panel": str(panel),
        "ret_tag": str(ret_tag),
        "spec_field": str(spec_field),
        "n_queries": len(qids),
        "ordered_qids_sha256": compute_ordered_qids_sha256(qids),
        "panel_scan_identity_sha256": compute_panel_scan_identity_sha256(records, spec_field),
        "formula_provenance_sha256": compute_formula_provenance_sha256(formula_entries),
        "formula_quota_plan_sha256": compute_formula_quota_plan_sha256(plan_entries),
        "planner_config_sha256": compute_planner_config_sha256(serve_cfg, donor_policy=donor_policy),
        "jobs_payload_sha256": compute_jobs_payload_sha256(jobs, records),
        "n_jobs": len(jobs),
        "n_donor_jobs": n_donor_jobs,
        "n_empty_jobs": n_empty_jobs,
        "audit_summary_sha256": compute_audit_summary_sha256(donor_copy_audit),
        "unresolved_formula_queries": len(unresolved_qids),
        "unresolved_formula_qids": [int(q) for q in unresolved_qids],
    }


def validate_donor_copy_audit(
    audit: Any,
    *,
    expected_n_queries: int | None = None,
    fail_on_embargo_leak: bool = False,
    context: str = "arm",
) -> dict[str, Any]:
    """Fail-closed validator for `donor_copy_audit` (NEVER defaults missing audit fields to 0!)."""
    if not isinstance(audit, Mapping):
        raise ValueError(f"Missing or invalid donor_copy_audit for {context} (refusing unaudited cache)")
    for field in REQUIRED_AUDIT_INT_FIELDS:
        if field not in audit or audit[field] is None or isinstance(audit[field], bool):
            raise ValueError(f"donor_copy_audit for {context} missing required integer field `{field}`")
        int(audit[field])
    if expected_n_queries is not None and int(audit["n_queries_audited"]) != int(expected_n_queries):
        raise ValueError(
            f"donor_copy_audit for {context} audited {audit['n_queries_audited']} queries != expected {expected_n_queries}"
        )
    if int(audit["truth_copy_source_leaks"]) > 0 or int(audit["truth_copy_full_subgraph_leaks"]) > 0:
        raise ValueError(
            f"donor_copy_audit for {context} detected truth-copy leak: "
            f"src={audit['truth_copy_source_leaks']} sub={audit['truth_copy_full_subgraph_leaks']}"
        )
    if fail_on_embargo_leak and int(audit["embargo_leaks"]) > 0:
        raise ValueError(
            f"donor_copy_audit for {context} detected {audit['embargo_leaks']} embargo leak(s) "
            f"(qids={audit.get('embargo_leaked_qids', [])})"
        )
    return dict(audit)


def _validate_jobs_against_receipt(
    jobs_raw: Any,
    records: list[dict[str, Any]],
    receipt: Mapping[str, Any],
    expected_plan_by_qid: dict[int, dict[int, tuple[str, int]]],
    audit: Mapping[str, Any],
    *,
    context: str,
    index_by_qid_lookup: dict[int, int] | None = None,
) -> None:
    if not isinstance(jobs_raw, list):
        raise ValueError(f"Prebuilt cache for {context} missing jobs list")
    n_donor = 0
    n_empty = 0
    remapped_jobs: list[tuple[Any, ...]] = []
    for raw_j in jobs_raw:
        qi, fi, quota, form, d_sub, n_dr, prov = _normalize_job_tuple(raw_j)
        if index_by_qid_lookup is not None:
            if qi not in index_by_qid_lookup:
                raise ValueError(f"Job query index qi={qi} not in probe records for {context}")
            local_qi = index_by_qid_lookup[qi]
        else:
            if not (0 <= qi < len(records)):
                raise ValueError(f"Job query index qi={qi} out of bounds [0, {len(records)}) for {context}")
            local_qi = qi
        qid = int(records[local_qi]["qid"])
        exp_slots = expected_plan_by_qid.get(qid, {})
        if fi not in exp_slots:
            raise ValueError(
                f"Job formula-slot mismatch for {context} qid={qid}: fi={fi} not in current plan slots {sorted(exp_slots)!r}"
            )
        exp_form, exp_quota = exp_slots[fi]
        if form != exp_form:
            raise ValueError(
                f"Job formula mismatch for {context} qid={qid} fi={fi}: job formula {form!r} != current guarded "
                f"formula {exp_form!r}"
            )
        if int(quota) != int(exp_quota):
            raise ValueError(
                f"Job quota mismatch for {context} qid={qid} fi={fi} ({form}): cached quota={quota} != "
                f"current planned quota={exp_quota}"
            )
        if prov == "empty_start":
            if d_sub is not None:
                raise ValueError(f"Job provenance/payload mismatch for {context} qid={qid}: empty_start has donor subgraph")
            n_empty += 1
        else:
            if d_sub is None:
                raise ValueError(f"Job provenance/payload mismatch for {context} qid={qid}: {prov!r} lacks donor subgraph")
            n_donor += 1
        remapped_jobs.append((local_qi, fi, quota, form, d_sub, n_dr, prov))

    if len(remapped_jobs) != int(receipt.get("n_jobs", -1)):
        raise ValueError(f"Prebuilt cache job count mismatch for {context}: {len(remapped_jobs)} != {receipt.get('n_jobs')}")
    if n_donor != int(receipt.get("n_donor_jobs", -1)) or n_donor != int(audit["n_admitted_donor_jobs"]):
        raise ValueError(
            f"Prebuilt cache donor job count mismatch for {context}: "
            f"actual={n_donor}, receipt={receipt.get('n_donor_jobs')}, audit={audit['n_admitted_donor_jobs']}"
        )
    if n_empty != int(receipt.get("n_empty_jobs", -1)) or n_empty != int(audit["n_empty_start_jobs"]):
        raise ValueError(
            f"Prebuilt cache empty job count mismatch for {context}: "
            f"actual={n_empty}, receipt={receipt.get('n_empty_jobs')}, audit={audit['n_empty_start_jobs']}"
        )
    actual_jobs_sha = compute_jobs_payload_sha256(remapped_jobs, records)
    if str(receipt.get("jobs_payload_sha256") or "") != actual_jobs_sha:
        raise ValueError(f"Prebuilt cache jobs_payload_sha256 mismatch for {context}")


def validate_prebuilt_arm_cache(
    pre_arm: Any,
    records: list[dict[str, Any]],
    *,
    regime: str,
    panel: str,
    ret_tag: str,
    spec_field: str | None = None,
    fh_top2_map: dict[int, list[tuple[str, float]]] | None = None,
    serve_cfg: GraphCompletionServeConfig | None = None,
    expected_donor_policy: str = UNIFIED_DONOR_POLICY_TAG,
) -> dict[str, Any]:
    """Fail-closed validator for a prebuilt donor arm cache: binds ordered `(qid, scan_ids)`,
    CURRENT runtime guarded formulas, planner config, serialized job payload SHA-256, and exact
    donor/empty audit counts."""
    ctx = f"{regime}/{panel}_{ret_tag}"
    eff_spec_field = spec_field if spec_field is not None else ("raw_spectra" if panel == "z_np" else "w1_spectra")
    if not isinstance(pre_arm, Mapping):
        raise ValueError(f"Prebuilt arm cache for {ctx} is not a mapping")
    receipt = pre_arm.get("prep_receipt")
    if not isinstance(receipt, Mapping):
        raise ValueError(
            f"Legacy or unaudited prebuilt cache for {ctx}: missing required `prep_receipt` "
            "(rebuild with `--phase cpu_donors`)"
        )
    if str(receipt.get("format") or "") != PREP_RECEIPT_FORMAT:
        raise ValueError(
            f"Unsupported prep_receipt format for {ctx}: got {receipt.get('format')!r}, expected {PREP_RECEIPT_FORMAT!r}"
        )
    if str(receipt.get("formula_guard") or "") != FORMULA_GUARD_TAG:
        raise ValueError(
            f"Prebuilt cache for {ctx} failed formula_guard check: got {receipt.get('formula_guard')!r}, "
            f"expected {FORMULA_GUARD_TAG!r}"
        )
    if str(receipt.get("donor_policy") or "") != str(expected_donor_policy):
        raise ValueError(
            f"Prebuilt cache for {ctx} donor_policy mismatch: got {receipt.get('donor_policy')!r}, "
            f"expected {expected_donor_policy!r}"
        )
    for k, exp in (("regime", regime), ("panel", panel), ("ret_tag", ret_tag), ("spec_field", eff_spec_field)):
        if str(receipt.get(k) or "") != str(exp):
            raise ValueError(f"Prebuilt cache receipt mismatch for {ctx}: {k}={receipt.get(k)!r} != {exp!r}")
    exp_qids = [int(r["qid"]) for r in records]
    if int(receipt.get("n_queries", -1)) != len(exp_qids):
        raise ValueError(
            f"Prebuilt cache receipt query count mismatch for {ctx}: {receipt.get('n_queries')} != {len(exp_qids)}"
        )
    if str(receipt.get("ordered_qids_sha256") or "") != compute_ordered_qids_sha256(exp_qids):
        raise ValueError(f"Prebuilt cache ordered_qids_sha256 mismatch for {ctx}")
    if str(receipt.get("panel_scan_identity_sha256") or "") != compute_panel_scan_identity_sha256(records, eff_spec_field):
        raise ValueError(f"Prebuilt cache panel_scan_identity_sha256 mismatch for {ctx}")

    if serve_cfg is not None:
        exp_p_sha = compute_planner_config_sha256(serve_cfg, donor_policy=expected_donor_policy)
        if str(receipt.get("planner_config_sha256") or "") != exp_p_sha:
            raise ValueError(f"Prebuilt cache planner_config_sha256 mismatch vs current serve config for {ctx}")

    # Recompute CURRENT guarded formulas + DB-incumbent state + resolved quotas and verify exact match!
    cur_f_entries, cur_plan_entries, cur_unres_qids, cur_expected_plan = _resolve_panel_formula_state(
        records, fh_top2_map=fh_top2_map, serve_cfg=serve_cfg
    )
    exp_f_sha = compute_formula_provenance_sha256(cur_f_entries)
    if str(receipt.get("formula_provenance_sha256") or "") != exp_f_sha:
        raise ValueError(f"Prebuilt cache formula_provenance_sha256 mismatch vs current guarded formulas for {ctx}")
    exp_qplan_sha = compute_formula_quota_plan_sha256(cur_plan_entries)
    if str(receipt.get("formula_quota_plan_sha256") or "") != exp_qplan_sha:
        raise ValueError(
            f"Prebuilt cache formula_quota_plan_sha256 mismatch vs current DB-incumbent/quota plan for {ctx}"
        )

    if "unresolved_formula_queries" not in pre_arm or "unresolved_formula_qids" not in pre_arm:
        raise ValueError(f"Prebuilt cache for {ctx} missing required unresolved_formula_queries/qids")
    u_cnt = int(pre_arm["unresolved_formula_queries"])
    u_qids = [int(q) for q in pre_arm["unresolved_formula_qids"]]
    if u_cnt != len(u_qids) or u_cnt != int(receipt.get("unresolved_formula_queries", -1)) or u_qids != cur_unres_qids:
        raise ValueError(f"Prebuilt cache unresolved_formula_queries mismatch vs current runtime state for {ctx}")

    audit = validate_donor_copy_audit(
        pre_arm.get("donor_copy_audit"),
        expected_n_queries=len(exp_qids),
        fail_on_embargo_leak=(regime == "v4clean"),
        context=ctx,
    )
    if str(receipt.get("audit_summary_sha256") or "") != compute_audit_summary_sha256(audit):
        raise ValueError(f"Prebuilt cache audit_summary_sha256 mismatch for {ctx}")

    _validate_jobs_against_receipt(
        pre_arm.get("jobs"),
        records,
        receipt,
        cur_expected_plan,
        audit,
        context=ctx,
    )
    return dict(receipt)


def validate_timing_probe_cache(
    probe_pre: Any,
    znp_records: list[dict[str, Any]] | None = None,
    *,
    regime: str,
    fh_top2_map: dict[int, list[tuple[str, float]]] | None = None,
    serve_cfg: GraphCompletionServeConfig | None = None,
    expected_donor_policy: str = UNIFIED_DONOR_POLICY_TAG,
) -> dict[str, Any]:
    """Fail-closed validator for the heavy-16 timing probe prep cache."""
    ctx = f"{regime}/timing_probe_heavy16"
    if not isinstance(probe_pre, Mapping):
        raise ValueError(f"Missing timing_probe_heavy16 cache for {regime}")
    receipt = probe_pre.get("prep_receipt")
    if not isinstance(receipt, Mapping):
        raise ValueError(f"Timing probe cache for {regime} missing required prep_receipt")
    if str(receipt.get("format") or "") != PREP_RECEIPT_FORMAT:
        raise ValueError(f"Timing probe cache for {regime} has unsupported format {receipt.get('format')!r}")
    if str(receipt.get("formula_guard") or "") != FORMULA_GUARD_TAG:
        raise ValueError(f"Timing probe cache for {regime} failed formula_guard check")
    if str(receipt.get("donor_policy") or "") != str(expected_donor_policy):
        raise ValueError(
            f"Timing probe cache for {regime} uses divergent donor_policy={receipt.get('donor_policy')!r} "
            f"!= {expected_donor_policy!r}"
        )
    if str(receipt.get("regime") or "") != str(regime):
        raise ValueError(f"Timing probe cache regime mismatch: {receipt.get('regime')!r} != {regime!r}")
    probe_qids = [int(q) for q in probe_pre.get("probe_qids", [])]
    if str(receipt.get("ordered_qids_sha256") or "") != compute_ordered_qids_sha256(probe_qids):
        raise ValueError(f"Timing probe ordered_qids_sha256 mismatch for {regime}")
    if not str(receipt.get("formula_provenance_sha256") or ""):
        raise ValueError(f"Timing probe missing formula_provenance_sha256 for {regime}")
    if serve_cfg is not None:
        exp_p_sha = compute_planner_config_sha256(serve_cfg, donor_policy=expected_donor_policy)
        if str(receipt.get("planner_config_sha256") or "") != exp_p_sha:
            raise ValueError(f"Timing probe planner_config_sha256 mismatch for {regime}")

    audit = validate_donor_copy_audit(
        probe_pre.get("donor_copy_audit"),
        expected_n_queries=len(probe_qids),
        fail_on_embargo_leak=(regime == "v4clean"),
        context=ctx,
    )
    if str(receipt.get("audit_summary_sha256") or "") != compute_audit_summary_sha256(audit):
        raise ValueError(f"Timing probe audit_summary_sha256 mismatch for {regime}")

    if znp_records is not None:
        qid_to_qi = {int(r["qid"]): qi for qi, r in enumerate(znp_records)}
        probe_recs: list[dict[str, Any]] = []
        qi_to_local: dict[int, int] = {}
        for local_i, qid in enumerate(probe_qids):
            if qid not in qid_to_qi:
                raise ValueError(f"Timing probe qid={qid} missing from current z_np panel")
            orig_qi = qid_to_qi[qid]
            probe_recs.append(znp_records[orig_qi])
            qi_to_local[orig_qi] = local_i
        if str(receipt.get("panel_scan_identity_sha256") or "") != compute_panel_scan_identity_sha256(probe_recs, "raw_spectra"):
            raise ValueError(f"Timing probe panel_scan_identity_sha256 mismatch for {regime}")
        cur_f_entries, cur_plan_entries, _cur_unres, cur_expected_plan = _resolve_panel_formula_state(
            probe_recs, fh_top2_map=fh_top2_map, serve_cfg=serve_cfg
        )
        if str(receipt.get("formula_provenance_sha256") or "") != compute_formula_provenance_sha256(cur_f_entries):
            raise ValueError(f"Timing probe formula_provenance_sha256 mismatch vs current guarded formulas for {regime}")
        if str(receipt.get("formula_quota_plan_sha256") or "") != compute_formula_quota_plan_sha256(cur_plan_entries):
            raise ValueError(
                f"Timing probe formula_quota_plan_sha256 mismatch vs current DB-incumbent/quota plan for {regime}"
            )
        _validate_jobs_against_receipt(
            probe_pre.get("probe_jobs"),
            probe_recs,
            receipt,
            cur_expected_plan,
            audit,
            context=ctx,
            index_by_qid_lookup=qi_to_local,
        )
    return dict(receipt)


def validate_regime_donor_audits(audits: Any, *, regime: str) -> dict[str, dict[str, Any]]:
    """Fail-closed validator for all 4 arm donor audits before summarizing `forensic_audit`."""
    if not isinstance(audits, Mapping):
        raise ValueError(f"Missing required `regime_donor_audits` for {regime} (refusing unaudited report)")
    validated: dict[str, dict[str, Any]] = {}
    for pool_k in REQUIRED_REGIME_AUDIT_POOLS:
        if pool_k not in audits:
            raise ValueError(f"Missing mandatory donor_copy_audit pool `{pool_k}` for {regime}")
        validated[pool_k] = validate_donor_copy_audit(
            audits[pool_k], fail_on_embargo_leak=(regime == "v4clean"), context=f"{regime}/{pool_k}"
        )
    return validated


def build_eval_serve_config(args: argparse.Namespace) -> GraphCompletionServeConfig:
    """Construct the exact shared `GraphCompletionServeConfig` used identically by live serving and eval
    (`k_per_query=24` with DB incumbents, `k_empty_db=32` when empty DB!)."""
    cfg_scales_cli: tuple[float, ...] | None = None
    if getattr(args, "cfg_scales", None):
        cfg_scales_cli = tuple(float(x.strip()) for x in str(args.cfg_scales).split(",") if x.strip())
    elif getattr(args, "cfg_scale", None) is not None:
        cfg_scales_cli = (float(args.cfg_scale),)
    rw_th_s = getattr(args, "rewrite_thresholds", "1e9,1.8,1.1,0.55")
    rw_th = tuple(float(x.strip()) for x in str(rw_th_s).split(",") if x.strip())
    return GraphCompletionServeConfig(
        k_per_query=int(getattr(args, "k_per_query", 24)),
        k_empty_db=int(getattr(args, "k_empty_db", 32)),
        max_donors=int(getattr(args, "max_donors", 12)),
        draws_per_donor=int(getattr(args, "draws_per_donor", 8)),
        draws_empty=int(getattr(args, "draws_empty", 16)),
        rounds=int(getattr(args, "rounds", 12)),
        cos_gate=float(getattr(args, "cos_gate", 0.70)),
        fallback_cos_gate=float(getattr(args, "fallback_cos_gate", 0.62)),
        seed=int(getattr(args, "seed", 20261205)),
        allow_core_rewrite=(False if bool(getattr(args, "no_core_rewrite", False)) else None),
        rewrite_thresholds=rw_th,
        max_round0_breaks=int(getattr(args, "max_round0_breaks", 5)),
        max_mid_breaks=int(getattr(args, "max_mid_breaks", 2)),
        cfg_scales=cfg_scales_cli,
    )


def build_partial_donors_v4(
    seed_smiles: list[str],
    target_formula: str,
    atom_scores: dict[str, np.ndarray] | None = None,
    cross_formula_donors: list[tuple[str, float, str]] | None = None,
    *,
    cos_gate: float = 0.70,
    fallback_cos_gate: float = 0.62,
    max_donors: int = 12,
    base_draws: int = 8,
    donor_forbid: set[str] | None = None,
    seed_mks: list[str] | None = None,
    key_cache: dict[str, tuple[str, str] | None] | None = None,
    return_provenance: bool = False,
) -> list[Any]:
    """Unified `GC v4` donor builder delegating directly to `gc_serve.build_partial_donors_v4_live`
    so eval and live serving construct identical donor subgraphs (zero Atom-pLDDT divergence)."""
    del atom_scores, seed_mks, key_cache
    return build_partial_donors_v4_live(
        seed_smiles,
        target_formula,
        cross_formula_donors=cross_formula_donors,
        cos_gate=cos_gate,
        fallback_cos_gate=fallback_cos_gate,
        max_donors=max_donors,
        base_draws=base_draws,
        exclude_keys=donor_forbid,
        return_provenance=return_provenance,
    )


def audit_admitted_donor_jobs(
    records: list[dict[str, Any]],
    admitted_by_qi: list[list[dict[str, Any]]],
    *,
    global_embargo_keys: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Audit ALL admitted donor jobs across EVERY query and EVERY donor channel (same-formula seeds
    AND cross-formula analogs; partial cores AND full regioisomer subgraphs)."""
    key_cache: dict[str, tuple[str, str] | None] = {}
    forbid_g = {str(k)[:14] for k in (global_embargo_keys or ()) if k}

    n_donor_jobs = 0
    n_empty_jobs = 0
    by_provenance: dict[str, int] = defaultdict(int)
    by_channel: dict[str, int] = defaultdict(int)
    truth_copy_source_leaks = 0
    truth_copy_source_leaks_by_channel: dict[str, int] = defaultdict(int)
    truth_copy_full_subgraph_leaks = 0
    embargo_leaks = 0
    leaked_qids: set[int] = set()
    embargo_leaked_qids: set[int] = set()
    unique_source_smiles: set[str] = set()

    for qi, rec in enumerate(records):
        qid = int(rec["qid"])
        truth_keys = {
            str(rec.get(col) or "")[:14]
            for col in ("truth_key", "truth_ik14")
            if str(rec.get(col) or "")[:14]
        }
        for ent in admitted_by_qi[qi]:
            prov = str(ent["provenance"])
            chan = str(ent["source_channel"])
            by_provenance[prov] += 1
            by_channel[chan] += 1
            if prov == "empty_start":
                n_empty_jobs += 1
                continue
            n_donor_jobs += 1
            src_smi = str(ent.get("source_smiles") or "")
            if src_smi:
                unique_source_smiles.add(src_smi)
                pair = _smiles_embargo_keys(src_smi, key_cache)
                if pair is not None:
                    mk14, ik14 = pair
                    if (mk14 and mk14 in truth_keys) or (ik14 and ik14 in truth_keys):
                        truth_copy_source_leaks += 1
                        truth_copy_source_leaks_by_channel[chan] += 1
                        leaked_qids.add(qid)
                    if forbid_g and ((mk14 and mk14 in forbid_g) or (ik14 and ik14 in forbid_g)):
                        embargo_leaks += 1
                        embargo_leaked_qids.add(qid)
            full_mk14 = str(ent.get("full_subgraph_mk14") or "")[:14]
            full_ik14 = str(ent.get("full_subgraph_ik14") or "")[:14]
            if (full_mk14 and full_mk14 in truth_keys) or (full_ik14 and full_ik14 in truth_keys):
                truth_copy_full_subgraph_leaks += 1
                leaked_qids.add(qid)

    return {
        "n_queries_audited": len(records),
        "n_admitted_donor_jobs": n_donor_jobs,
        "n_empty_start_jobs": n_empty_jobs,
        "n_unique_source_smiles": len(unique_source_smiles),
        "by_provenance": dict(sorted(by_provenance.items())),
        "by_channel": dict(sorted(by_channel.items())),
        "truth_copy_source_leaks": truth_copy_source_leaks,
        "truth_copy_source_leaks_by_channel": dict(sorted(truth_copy_source_leaks_by_channel.items())),
        "truth_copy_full_subgraph_leaks": truth_copy_full_subgraph_leaks,
        "embargo_leaks": embargo_leaks,
        "leaked_qids": sorted(leaked_qids),
        "embargo_leaked_qids": sorted(embargo_leaked_qids),
    }


def dedup_and_score_query_refs(
    qid: int,
    refs_q: list[tuple[int, int, str, int, float, str]],
    rendered_by_uid: dict[int, tuple[str, str, str, np.ndarray]],
    pred_fp_by_q_form: dict[tuple[int, str], np.ndarray],
    excl_mks: set[str],
) -> tuple[
    dict[int, tuple[int, dict[str, tuple[str, float, int, set[str], str]]]],
    dict[str, set[str]],
    int,
]:
    """Deduplicate rendered candidates per `(fi, mk)`, scoring strictly with `(qid, formula)`'s
    predicted fingerprint (NEVER formula #0's FP for formula #1!) and preserving donor vs empty-start
    provenance on every candidate."""
    by_fi_mk: dict[int, tuple[int, dict[str, tuple[str, float, int, set[str], str]]]] = {}
    pre_cap_provs_by_mk: dict[str, set[str]] = defaultdict(set)
    total_valid = 0

    for fi, quota, form, uid, sc, prov in refs_q:
        smi, ik14, mk, fp_arr = rendered_by_uid[uid]
        if not (smi and ik14):
            continue
        total_valid += 1
        if not mk or mk in excl_mks:
            continue
        pre_cap_provs_by_mk[mk].add(prov)
        if fi not in by_fi_mk:
            by_fi_mk[fi] = (quota, {})
        d_mk = by_fi_mk[fi][1]
        fp_q = pred_fp_by_q_form.get((qid, form))
        fp_bonus = 1.5 * _soft_fp_tanimoto(fp_q.astype(np.float32, copy=False), fp_arr) if fp_q is not None else 0.0
        sc_nat = float(sc) + fp_bonus
        prev = d_mk.get(mk)
        if prev is None:
            d_mk[mk] = (smi, sc_nat, 1, {prov}, prov)
        else:
            prev_smi, prev_sc, prev_cnt, prev_provs, prev_best_prov = prev
            merged_provs = set(prev_provs)
            merged_provs.add(prov)
            if sc_nat > prev_sc:
                d_mk[mk] = (smi, sc_nat, prev_cnt + 1, merged_provs, prov)
            else:
                d_mk[mk] = (prev_smi, prev_sc, prev_cnt + 1, merged_provs, prev_best_prov)

    return by_fi_mk, dict(pre_cap_provs_by_mk), total_valid


def summarize_hit_provenance(
    hit_qids: list[int],
    provs_by_qid: dict[int, set[str]],
) -> dict[str, Any]:
    """Attribute hits cleanly to donor rewriting vs empty-start generation."""
    donor_only = 0
    empty_only = 0
    both = 0
    donor_full_regio = 0
    donor_partial_same = 0
    donor_partial_cross = 0
    donor_partial = 0
    empty_start = 0
    by_qid: dict[str, list[str]] = {}

    for qid in hit_qids:
        ps = provs_by_qid.get(int(qid), set())
        by_qid[str(qid)] = sorted(ps)
        has_donor = bool(ps & DONOR_PROVENANCE_TAGS)
        has_empty = "empty_start" in ps
        if has_donor and has_empty:
            both += 1
        elif has_donor:
            donor_only += 1
        elif has_empty:
            empty_only += 1
        if "donor_full_regio" in ps:
            donor_full_regio += 1
        if "donor_partial_same" in ps:
            donor_partial_same += 1
        if "donor_partial_cross" in ps:
            donor_partial_cross += 1
        if ps & {"donor_partial_same", "donor_partial_cross", "donor_partial"}:
            donor_partial += 1
        if has_empty:
            empty_start += 1

    return {
        "n_hits": len(hit_qids),
        "donor_only": donor_only,
        "empty_only": empty_only,
        "both_donor_and_empty": both,
        "any_donor": donor_only + both,
        "donor_full_regio": donor_full_regio,
        "donor_partial_same": donor_partial_same,
        "donor_partial_cross": donor_partial_cross,
        "donor_partial_any": donor_partial,
        "empty_start_any": empty_start,
        "by_qid": by_qid,
    }


def _build_v4_jobs_worker(item: dict[str, Any]) -> dict[str, Any]:
    """Plan jobs for one query strictly through the shared production `gc_serve.plan_gc_query_jobs`."""
    RDLogger.DisableLog("rdApp.*")
    qi = int(item["qi"])
    f_menu: list[tuple[str, float]] = list(item["f_menu"])
    donor_forbid: set[str] | None = item["donor_forbid"]
    serve_cfg: GraphCompletionServeConfig = item["serve_cfg"]
    seed_smiles = list(item["seed_smiles"])
    seed_mks = list(item.get("seed_mks", []))
    has_db_incumbents = (
        bool(item["has_db_incumbents"])
        if "has_db_incumbents" in item and item["has_db_incumbents"] is not None
        else record_has_db_incumbents(item)
    )
    k_cap = (
        int(item["k_cap"])
        if item.get("k_cap") is not None
        else resolve_gc_query_cap(has_db_incumbents=has_db_incumbents, cfg=serve_cfg)
    )
    # NEVER treat raw `seed_mks` as canonical `metric_key`s: pass strictly as `raw_key_map` so
    # `_smiles_exclusion_keys` ALWAYS runs canonical tautomerization (`metric_key(smi)`)!
    raw_key_map = dict(zip(seed_smiles, seed_mks, strict=False)) if seed_mks else None

    f_menu_use, quotas, planned = plan_gc_query_jobs(
        f_menu=f_menu,
        seed_smiles=seed_smiles,
        cross_donors=list(item["cross_donors"]),
        donor_policy="v4",
        k_cap=k_cap,
        has_db_incumbents=has_db_incumbents,
        cfg=serve_cfg,
        exclude_keys=donor_forbid,
        raw_key_map=raw_key_map,
    )

    jobs: list[tuple[int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int, str]] = []
    empty_jobs: list[tuple[int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int, str]] = []
    admitted_meta: list[dict[str, Any]] = []

    for pj in planned:
        jobs.append((qi, pj.fi, pj.quota, pj.formula, pj.donor_subgraph, pj.n_draws, pj.provenance))
        full_mk14 = ""
        full_ik14 = ""
        if pj.provenance == "donor_full_regio" and pj.donor_subgraph is not None:
            try:
                st_f = BondFrontierState.from_formula(
                    pj.formula,
                    donor_atoms=pj.donor_subgraph[0],
                    donor_bonds=pj.donor_subgraph[1],
                    donor_charges=pj.donor_subgraph[2],
                )
                if st_f.is_complete:
                    _smi_f, ik_f, mk_f = st_f.render(compute_metric_key=True)
                    full_ik14 = str(ik_f or "")[:14]
                    full_mk14 = str(mk_f or "")[:14]
            except Exception:
                pass
        admitted_meta.append(
            {
                "fi": pj.fi,
                "formula": pj.formula,
                "provenance": pj.provenance,
                "source_smiles": pj.source_smiles,
                "source_channel": pj.source_channel,
                "n_draws": int(pj.n_draws),
                "full_subgraph_mk14": full_mk14,
                "full_subgraph_ik14": full_ik14,
            }
        )
    for fi, ((form, _fp), quota) in enumerate(zip(f_menu_use, quotas, strict=True)):
        empty_jobs.append((qi, fi, int(quota), str(form), None, int(serve_cfg.draws_empty), "empty_start"))
    return {
        "qi": qi,
        "f_menu_use": f_menu_use,
        "quotas": quotas,
        "jobs": jobs,
        "empty_jobs": empty_jobs,
        "admitted_meta": admitted_meta,
    }


def run_phase_gpu_retrieve_se(args: argparse.Namespace) -> None:
    """Fast (~25s GPU) SpecEmbed-v3 donor retrieval for `masked` and `v4clean` (zero Atom-pLDDT scoring,
    matching live `gc_serve.py`!)."""
    args.stage1_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)

    with usage.Scope() as sc:
        t0 = time.monotonic()
        sp_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        znp_records, npex_records, w1_c3_records = _load_eval_panels()
        v4_h2_forbid = _build_v4_forbid(znp_records, npex_records)

        out_by_regime: dict[str, dict[str, Any]] = {}
        for regime in ("masked", "v4clean"):
            forbid = v4_h2_forbid if regime == "v4clean" else None
            z_real = retrieve_unified_specembed_v3_donors(
                znp_records, sp_store, "raw_spectra", device,
                v4_clean_forbid=forbid, use_distill_bank=True, shuffle_spec=False,
            )
            z_shuf = retrieve_unified_specembed_v3_donors(
                znp_records, sp_store, "raw_spectra", device,
                v4_clean_forbid=forbid, use_distill_bank=True, shuffle_spec=True,
            )
            w1_real = retrieve_unified_specembed_v3_donors(
                w1_c3_records, sp_store, "w1_spectra", device,
                v4_clean_forbid=forbid, use_distill_bank=True, shuffle_spec=False,
            )
            w1_shuf = retrieve_unified_specembed_v3_donors(
                w1_c3_records, sp_store, "w1_spectra", device,
                v4_clean_forbid=forbid, use_distill_bank=True, shuffle_spec=True,
            )
            out_by_regime[regime] = {
                "z_se_real": build_raw_retrieval_pool(
                    znp_records, z_real, regime=regime, panel="z_np", ret_tag="Rret", spec_field="raw_spectra"
                ),
                "z_se_shuf": build_raw_retrieval_pool(
                    znp_records, z_shuf, regime=regime, panel="z_np", ret_tag="Fret", spec_field="raw_spectra"
                ),
                "w1_se_real": build_raw_retrieval_pool(
                    w1_c3_records, w1_real, regime=regime, panel="w1_c3np", ret_tag="Rret", spec_field="w1_spectra"
                ),
                "w1_se_shuf": build_raw_retrieval_pool(
                    w1_c3_records, w1_shuf, regime=regime, panel="w1_c3np", ret_tag="Fret", spec_field="w1_spectra"
                ),
            }
        peak_vram = round(torch.cuda.max_memory_reserved() / (1024**3), 3) if device.type == "cuda" else 0.0
        out_pkl = args.stage1_dir / "donors_raw.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump(
                {
                    "format": RETRIEVAL_RECEIPT_FORMAT,
                    "by_regime": out_by_regime,
                    "wall_s": round(time.monotonic() - t0, 2),
                    "vram_gib": peak_vram,
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(f"[gpu_retrieve_se DONE] saved {out_pkl} wall={time.monotonic()-t0:.1f}s vram={peak_vram} GiB", flush=True)
    print(f"[scope] {sc.report()}", flush=True)


def build_timing_probe_items(
    znp_records: list[dict[str, Any]],
    fh_znp: dict[int, list[tuple[str, float]]] | None,
    z_se_real_by_qid: Mapping[int, list[Any]],
    *,
    forbid_base: set[str] | None,
    serve_cfg: GraphCompletionServeConfig,
    max_queries: int = 16,
) -> tuple[
    list[dict[str, Any]],
    list[int],
    list[dict[str, Any]],
    list[tuple[int, list[str], bool]],
    list[tuple[int, bool, int, list[tuple[str, int]], bool]],
    int,
]:
    """Select up to `max_queries` resolved heavy `z_np` queries and build production-identical
    timing-probe worker items preserving actual DB-incumbent presence (`record_has_db_incumbents`)
    independently of usable donor availability."""
    probe_items: list[dict[str, Any]] = []
    probe_qids: list[int] = []
    probe_recs: list[dict[str, Any]] = []
    probe_formula_entries: list[tuple[int, list[str], bool]] = []
    probe_plan_entries: list[tuple[int, bool, int, list[tuple[str, int]], bool]] = []
    probe_unresolved_skipped = 0
    for qi, rec in enumerate(znp_records):
        if not rec.get("is_heavy_500"):
            continue
        f_menu, _raw_q, unresolved = resolve_query_formula_menu(
            rec, formula_field="blind_formula", fh_top2_map=fh_znp
        )
        if unresolved or not f_menu:
            probe_unresolved_skipped += 1
            continue
        qid = int(rec["qid"])
        has_db_inc = record_has_db_incumbents(rec)
        k_cap_q = resolve_gc_query_cap(has_db_incumbents=has_db_inc, cfg=serve_cfg)
        fm_use, qts_use = plan_gc_formula_quotas(f_menu, k_cap=k_cap_q)
        fq_list = [(str(f), int(q)) for (f, _), q in zip(fm_use, qts_use, strict=True)]
        probe_qids.append(qid)
        probe_recs.append(rec)
        probe_formula_entries.append((qid, [f for f, _ in fq_list], False))
        probe_plan_entries.append((qid, has_db_inc, int(k_cap_q), fq_list, False))
        probe_items.append(
            {
                "qi": qi,
                "f_menu": f_menu,
                "seed_smiles": rec.get("seed_smiles", []),
                "seed_mks": rec.get("seed_mks", []),
                "has_db_incumbents": has_db_inc,
                "donor_forbid": _record_donor_forbid(rec, forbid_base),
                "cross_donors": z_se_real_by_qid[qid],
                "serve_cfg": serve_cfg,
            }
        )
        if len(probe_items) >= int(max_queries):
            break
    return (
        probe_items,
        probe_qids,
        probe_recs,
        probe_formula_entries,
        probe_plan_entries,
        probe_unresolved_skipped,
    )


def run_phase_cpu_donors(args: argparse.Namespace) -> None:
    """Build `v4` prebuilt donor jobs on CPU (`cpujob --threads 4`, 0 GPU) using the shared production
    `gc_serve.plan_gc_query_jobs` planner (`k_per_query=24` with DB incumbents, `k_empty_db=32` when empty),
    guarded `resolve_query_formula_menu`, fail-closed `casmi_gcv4_prep_receipt_v3`, and full admitted-donor audit."""
    args.work_dir.mkdir(parents=True, exist_ok=True)
    serve_cfg = build_eval_serve_config(args)
    with usage.Scope() as sc:
        t0 = time.monotonic()
        with (args.stage1_dir / "donors_raw.pkl").open("rb") as fh:
            raw = pickle.load(fh)
        znp_records, npex_records, w1_c3_records = _load_eval_panels()
        v4_h2_forbid = _build_v4_forbid(znp_records, npex_records)
        fh_znp = _load_fh_top2_map("z_np")
        n_workers = args.workers if args.workers > 0 else max(1, min(4, compile_cache.grant()))
        ctx = mp.get_context("forkserver")

        prebuilt: dict[str, dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for regime in ("masked", "v4clean"):
                forbid_base = v4_h2_forbid if regime == "v4clean" else None
                d = raw["by_regime"][regime]
                prebuilt[regime] = {}
                z_se_real_by_qid: dict[int, list[Any]] = {}
                for panel, recs, fh_map, key_pref, spec_field in (
                    ("z_np", znp_records, fh_znp, "z", "raw_spectra"),
                    ("w1_c3np", w1_c3_records, None, "w1", "w1_spectra"),
                ):
                    for ret_tag in ("Rret", "Fret"):
                        raw_pool = d[f"{key_pref}_se_{'real' if ret_tag == 'Rret' else 'shuf'}"]
                        se_by_qid = validate_raw_retrieval_pool(
                            raw_pool,
                            recs,
                            regime=regime,
                            panel=panel,
                            ret_tag=ret_tag,
                            spec_field=spec_field,
                        )
                        if panel == "z_np" and ret_tag == "Rret":
                            z_se_real_by_qid = se_by_qid
                        items = []
                        unresolved_qids: list[int] = []
                        formula_entries: list[tuple[int, list[str], bool]] = []
                        plan_entries: list[tuple[int, bool, int, list[tuple[str, int]], bool]] = []
                        has_db_inc_by_qid: dict[int, bool] = {}
                        for qi, rec in enumerate(recs):
                            qid = int(rec["qid"])
                            f_menu, _raw_q, unresolved = resolve_query_formula_menu(
                                rec, formula_field="blind_formula", fh_top2_map=fh_map
                            )
                            has_db_inc = record_has_db_incumbents(rec)
                            has_db_inc_by_qid[qid] = has_db_inc
                            k_cap_q = resolve_gc_query_cap(has_db_incumbents=has_db_inc, cfg=serve_cfg)
                            fm_use, qts_use = plan_gc_formula_quotas(f_menu, k_cap=k_cap_q)
                            fq_list = [(str(f), int(q)) for (f, _), q in zip(fm_use, qts_use, strict=True)]
                            if unresolved:
                                unresolved_qids.append(qid)
                            formula_entries.append((qid, [f for f, _ in fq_list], bool(unresolved)))
                            plan_entries.append((qid, has_db_inc, int(k_cap_q), fq_list, bool(unresolved)))
                            items.append(
                                {
                                    "qi": qi,
                                    "f_menu": f_menu,
                                    "seed_smiles": rec.get("seed_smiles", []),
                                    "seed_mks": rec.get("seed_mks", []),
                                    "has_db_incumbents": has_db_inc,
                                    "donor_forbid": _record_donor_forbid(rec, forbid_base),
                                    "cross_donors": se_by_qid[qid],
                                    "serve_cfg": serve_cfg,
                                }
                            )
                        res_list = list(ex.map(_build_v4_jobs_worker, items, chunksize=4))
                        q_top0_form = [(r["f_menu_use"][0][0] if r["f_menu_use"] else "") for r in res_list]
                        admitted_by_qi = [r["admitted_meta"] for r in res_list]
                        arm_jobs = [j for r in res_list for j in r["jobs"]]
                        copy_audit = audit_admitted_donor_jobs(
                            recs,
                            admitted_by_qi,
                            global_embargo_keys=forbid_base,
                        )
                        # FAIL CLOSED immediately on any truth-copy or v4clean embargo violation!
                        validate_donor_copy_audit(
                            copy_audit,
                            expected_n_queries=len(recs),
                            fail_on_embargo_leak=(regime == "v4clean"),
                            context=f"{regime}/{panel}_{ret_tag}",
                        )
                        receipt = build_prep_receipt(
                            regime=regime,
                            panel=panel,
                            ret_tag=ret_tag,
                            spec_field=spec_field,
                            records=recs,
                            formula_entries=formula_entries,
                            plan_entries=plan_entries,
                            unresolved_qids=unresolved_qids,
                            jobs=arm_jobs,
                            donor_copy_audit=copy_audit,
                            serve_cfg=serve_cfg,
                            donor_policy=UNIFIED_DONOR_POLICY_TAG,
                        )
                        prebuilt[regime][f"{panel}_{ret_tag}"] = {
                            "prep_receipt": receipt,
                            "jobs": arm_jobs,
                            "q_top0_form": q_top0_form,
                            "has_db_incumbents_by_qid": has_db_inc_by_qid,
                            "unresolved_formula_queries": len(unresolved_qids),
                            "unresolved_formula_qids": unresolved_qids,
                            "donor_copy_audit": copy_audit,
                        }
                        print(
                            f"[cpu_donors] {regime:7s} {panel}_{ret_tag}: "
                            f"unresolved_formula={len(unresolved_qids)}/{len(recs)} "
                            f"donor_jobs={copy_audit['n_admitted_donor_jobs']} "
                            f"src_leaks={copy_audit['truth_copy_source_leaks']} "
                            f"sub_leaks={copy_audit['truth_copy_full_subgraph_leaks']} "
                            f"embargo_leaks={copy_audit['embargo_leaks']}",
                            flush=True,
                        )

                # Measure real single-threaded live donor construction via the EXACT SAME `plan_gc_query_jobs`!
                t_probe_don = time.monotonic()
                (
                    probe_items,
                    probe_qids,
                    probe_recs,
                    probe_formula_entries,
                    probe_plan_entries,
                    probe_unresolved_skipped,
                ) = build_timing_probe_items(
                    znp_records,
                    fh_znp,
                    z_se_real_by_qid,
                    forbid_base=forbid_base,
                    serve_cfg=serve_cfg,
                    max_queries=16,
                )
                probe_res = [_build_v4_jobs_worker(it) for it in probe_items]
                probe_donor_wall = time.monotonic() - t_probe_don
                probe_jobs = [j for r in probe_res for j in r["jobs"]]
                probe_admitted_by_qi = [r["admitted_meta"] for r in probe_res]
                probe_audit = audit_admitted_donor_jobs(
                    probe_recs,
                    probe_admitted_by_qi,
                    global_embargo_keys=forbid_base,
                )
                validate_donor_copy_audit(
                    probe_audit,
                    expected_n_queries=len(probe_recs),
                    fail_on_embargo_leak=(regime == "v4clean"),
                    context=f"{regime}/timing_probe_heavy16",
                )
                # Remap probe job `qi` to local `0..len(probe_recs)-1` when signing `jobs_payload_sha256`
                qi_to_local = {int(it["qi"]): loc_i for loc_i, it in enumerate(probe_items)}
                probe_jobs_local = [
                    (qi_to_local[j[0]], j[1], j[2], j[3], j[4], j[5], j[6]) for j in probe_jobs
                ]
                probe_receipt = build_prep_receipt(
                    regime=regime,
                    panel="z_np_probe_heavy16",
                    ret_tag="Rret",
                    spec_field="raw_spectra",
                    records=probe_recs,
                    formula_entries=probe_formula_entries,
                    plan_entries=probe_plan_entries,
                    unresolved_qids=[],
                    jobs=probe_jobs_local,
                    donor_copy_audit=probe_audit,
                    serve_cfg=serve_cfg,
                    donor_policy=UNIFIED_DONOR_POLICY_TAG,
                )
                prebuilt[regime]["timing_probe_heavy16"] = {
                    "prep_receipt": probe_receipt,
                    "probe_qids": probe_qids,
                    "probe_unresolved_skipped": probe_unresolved_skipped,
                    "probe_jobs": probe_jobs,
                    "has_db_incumbents_by_qid": {int(r["qid"]): record_has_db_incumbents(r) for r in probe_recs},
                    "donor_copy_audit": probe_audit,
                    "donor_build_wall_s": round(probe_donor_wall, 4),
                }

        out_pkl = args.work_dir / "v4_prebuilt_donors.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump(
                {
                    "format": PREP_RECEIPT_FORMAT,
                    "donor_policy": UNIFIED_DONOR_POLICY_TAG,
                    "planner_config_sha256": compute_planner_config_sha256(serve_cfg, donor_policy=UNIFIED_DONOR_POLICY_TAG),
                    "serve_cfg": {
                        "k_per_query": serve_cfg.k_per_query,
                        "k_empty_db": serve_cfg.k_empty_db,
                        "max_donors": serve_cfg.max_donors,
                        "draws_per_donor": serve_cfg.draws_per_donor,
                        "draws_empty": serve_cfg.draws_empty,
                        "cos_gate": serve_cfg.cos_gate,
                        "fallback_cos_gate": serve_cfg.fallback_cos_gate,
                    },
                    "prebuilt": prebuilt,
                    "wall_s": round(time.monotonic() - t0, 2),
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(f"[cpu_donors DONE] wall={time.monotonic()-t0:.1f}s saved {out_pkl}", flush=True)
    print(f"[scope] {sc.report()}", flush=True)


def _normalize_job_tuple(
    raw_job: tuple[Any, ...],
) -> tuple[int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int, str]:
    if len(raw_job) >= 7:
        qi, fi, quota, form, d_sub, n_dr, prov = raw_job[:7]
        return int(qi), int(fi), int(quota), str(form), d_sub, int(n_dr), str(prov)
    raise ValueError(f"Legacy 6-tuple job lacks mandatory provenance field (len={len(raw_job)})")


@torch.inference_mode()
def _decode_v4_arm(
    model: GraphCompletionDecoder,
    records: list[dict[str, Any]],
    sp_store: SpectrumStore,
    adduct_lut: np.ndarray,
    pol_lut: np.ndarray,
    spec_field: str,
    device: torch.device,
    pre: dict[str, Any],
    *,
    rounds: int,
    allow_core_rewrite: bool,
    rewrite_thresholds: tuple[float, ...],
    max_round0_breaks: int,
    max_mid_breaks: int,
    cfg_scales: tuple[float, ...],
    shuffle_spec: bool,
    seed: int,
    amp_dtype: torch.dtype = torch.float16,
    regime: str = "",
    panel: str = "",
    arm_name: str = "",
) -> dict[str, Any]:
    t0 = time.monotonic()
    n_q = len(records)
    perm = _derangement(n_q, seed=20269999) if (shuffle_spec and n_q > 1) else np.arange(n_q, dtype=np.int64)
    packed_specs = [
        _load_query_scans(sp_store, adduct_lut, pol_lut, [int(s) for s in records[int(perm[i])][spec_field]])
        for i in range(n_q)
    ]

    spec_items: list[tuple[int, str]] = []
    spec_key_to_idx: dict[tuple[int, str], int] = {}

    jobs_meta: list[tuple[int, int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int, str]] = []
    for raw_j in pre["jobs"]:
        qi, fi, quota, form, d_sub, n_dr, prov = _normalize_job_tuple(raw_j)
        sk = (qi, form)
        if sk not in spec_key_to_idx:
            spec_key_to_idx[sk] = len(spec_items)
            spec_items.append(sk)
        jobs_meta.append((qi, fi, quota, spec_key_to_idx[sk], form, d_sub, n_dr, prov))

    need_null = any(float(s) > 0.0 for s in cfg_scales)
    pred_fp_by_q_form: dict[tuple[int, str], np.ndarray] = {}
    unique_payloads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str]] = []
    sig_to_uid: dict[bytes, int] = {}
    q_refs_by_qid: dict[int, list[tuple[int, int, str, int, float, str]]] = {int(r["qid"]): [] for r in records}
    total_draws = 0
    total_completed = 0

    if spec_items:
        n_spec = len(spec_items)
        pmz_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_mz"] for qi, _ in spec_items])).to(device)
        pnl_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_nl"] for qi, _ in spec_items])).to(device)
        pint_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_int"] for qi, _ in spec_items])).to(device)
        padd_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_adduct"] for qi, _ in spec_items])).to(device)
        pce_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_ce"] for qi, _ in spec_items])).to(device)
        phce_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_has_ce"] for qi, _ in spec_items])).to(device)
        ppol_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_pol"] for qi, _ in spec_items])).to(device)
        pmask_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_mask"] for qi, _ in spec_items])).to(device)
        fvecs, pmasses = zip(*(_formula_vec_and_mass(f) for _, f in spec_items), strict=True)
        fvec_t = torch.from_numpy(np.stack(fvecs)).to(device)
        pmass_t = torch.from_numpy(np.asarray(pmasses, dtype=np.float32)).to(device)

        hq_chunks, hp_chunks, fp_chunks = [], [], []
        hq_null_chunks, hp_null_chunks = [], []
        null_pmask_t = torch.zeros_like(pmask_t) if need_null else None
        with torch.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda", cache_enabled=False):
            for s0 in range(0, n_spec, 128):
                s1 = min(s0 + 128, n_spec)
                hq_b, hp_b = model.encode_spectrum(
                    pmz_t[s0:s1], pnl_t[s0:s1], pint_t[s0:s1], padd_t[s0:s1],
                    pce_t[s0:s1], phce_t[s0:s1], ppol_t[s0:s1], pmask_t[s0:s1],
                    pmass_t[s0:s1], fvec_t[s0:s1],
                )
                hq_chunks.append(hq_b)
                hp_chunks.append(hp_b)
                fp_chunks.append(torch.sigmoid(model.fp_head(hq_b).float()).cpu().numpy())
                if null_pmask_t is not None:
                    hq_u, hp_u = model.encode_spectrum(
                        pmz_t[s0:s1], pnl_t[s0:s1], pint_t[s0:s1], padd_t[s0:s1],
                        pce_t[s0:s1], phce_t[s0:s1], ppol_t[s0:s1], null_pmask_t[s0:s1],
                        pmass_t[s0:s1], fvec_t[s0:s1],
                    )
                    hq_null_chunks.append(hq_u)
                    hp_null_chunks.append(hp_u)
        hq_all = torch.cat(hq_chunks, dim=0)
        hp_all = torch.cat(hp_chunks, dim=0)
        fp_all = np.concatenate(fp_chunks, axis=0)
        null_spec = (torch.cat(hq_null_chunks, dim=0), torch.cat(hp_null_chunks, dim=0)) if hq_null_chunks else None

        for sidx, (qi, form) in enumerate(spec_items):
            pred_fp_by_q_form[(int(records[qi]["qid"]), str(form))] = fp_all[sidx].astype(np.float16)

        by_bucket: dict[int, list[int]] = defaultdict(list)
        for j_idx, job in enumerate(jobs_meta):
            by_bucket[_bucket_for_formula(job[4])].append(j_idx)

        n_cfg = len(cfg_scales)
        for pass_i, cfg_s in enumerate(cfg_scales):
            for bi in sorted(by_bucket.keys()):
                j_list = by_bucket[bi]
                max_dr_batch = FAST_DECODE_BUCKETS[bi][1]
                pos = 0
                while pos < len(j_list):
                    cur_idxs: list[int] = []
                    cur_drs: list[int] = []
                    cur_dr = 0
                    while pos < len(j_list):
                        ji = j_list[pos]
                        full_dr = int(jobs_meta[ji][6])
                        base_d, rem_d = divmod(full_dr, n_cfg)
                        dr_j = base_d + (1 if pass_i < rem_d else 0)
                        if dr_j <= 0:
                            pos += 1
                            continue
                        if cur_idxs and cur_dr + dr_j > max_dr_batch:
                            break
                        cur_idxs.append(ji)
                        cur_drs.append(dr_j)
                        cur_dr += dr_j
                        pos += 1
                    if not cur_idxs:
                        continue

                    sub_forms = [jobs_meta[ji][4] for ji in cur_idxs]
                    sub_sidxs = [jobs_meta[ji][3] for ji in cur_idxs]
                    sub_qids = [int(records[jobs_meta[ji][0]]["qid"]) for ji in cur_idxs]
                    sub_dons = [jobs_meta[ji][5] for ji in cur_idxs]

                    # ZERO bucket/batch-sequence RNG salt: per-draw identity seed depends ONLY on
                    # (seed + pass_i * 1000003, qid, formula, donor_identity, abs_draw_idx)!
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda", cache_enabled=False):
                        out_g = model.sample_complete_graphs(
                            sub_forms,
                            pmz_t, pnl_t, pint_t, padd_t, pce_t, phce_t, ppol_t, pmask_t, pmass_t, fvec_t,
                            donor_subgraphs=sub_dons,
                            query_indices=sub_sidxs,
                            query_ids=sub_qids,
                            draws_per_job=cur_drs,
                            rounds=rounds,
                            temperatures=(0.25, 0.45, 0.70, 1.00),
                            allow_core_rewrite=allow_core_rewrite,
                            rewrite_thresholds=rewrite_thresholds,
                            max_round0_breaks=max_round0_breaks,
                            max_mid_breaks=max_mid_breaks,
                            cfg_scale=float(cfg_s),
                            seed=int(seed) + pass_i * 1000003,
                            precomputed_spec=(hq_all, hp_all),
                            precomputed_null_spec=(null_spec if float(cfg_s) > 0.0 else None),
                            max_total_draws=max_dr_batch,
                        )

                    for ji, want_d, row_g in zip(cur_idxs, cur_drs, out_g, strict=True):
                        qi, fi, quota, _, form_j, _, _, prov_j = jobs_meta[ji]
                        for item in row_g[:want_d]:
                            total_draws += 1
                            if item is None:
                                continue
                            total_completed += 1
                            az, bm, chg, vals, rem_h, ht, qt, form, sc = item
                            sig = az.tobytes() + bm.tobytes() + chg.tobytes() + vals.tobytes() + rem_h.tobytes()
                            uid = sig_to_uid.get(sig)
                            if uid is None:
                                uid = len(unique_payloads)
                                sig_to_uid[sig] = uid
                                unique_payloads.append((az, bm, chg, vals, rem_h, ht, qt, form))
                            q_refs_by_qid[int(records[qi]["qid"])].append((fi, quota, str(form_j), uid, float(sc), prov_j))

    wall_s = time.monotonic() - t0
    print(
        f"[v4 gpu_decode] n={n_q} shuf={shuffle_spec} rw={allow_core_rewrite} cfg={cfg_scales} "
        f"unres={int(pre['unresolved_formula_queries'])}: "
        f"draws={total_draws:,} comp={total_completed:,} uniq={len(unique_payloads):,} "
        f"gpu={wall_s:.1f}s ({total_draws / max(wall_s, 1e-3):.1f} dr/s)",
        flush=True,
    )
    eff_regime = regime or str(pre["prep_receipt"].get("regime") or "")
    eff_panel = panel or str(pre["prep_receipt"].get("panel") or "")
    eff_arm = arm_name or f"{eff_panel}_arm"
    return {
        "n_queries": n_q,
        "shuffle_spec": shuffle_spec,
        "seed": seed,
        "prep_receipt": pre["prep_receipt"],
        "handoff_receipt": build_arm_handoff_receipt(
            records,
            regime=eff_regime,
            panel=eff_panel,
            arm_name=eff_arm,
            spec_field=spec_field,
        ),
        "unresolved_formula_queries": int(pre["unresolved_formula_queries"]),
        "unresolved_formula_qids": list(pre["unresolved_formula_qids"]),
        "donor_copy_audit": pre["donor_copy_audit"],
        "total_draws": total_draws,
        "total_completed": total_completed,
        "n_unique_graphs": len(unique_payloads),
        "gpu_wall_s": round(wall_s, 2),
        "pred_fp_by_q_form": pred_fp_by_q_form,
        "unique_payloads": unique_payloads,
        "q_refs_by_qid": q_refs_by_qid,
    }


@torch.inference_mode()
def _run_real_capped_autocast_fp16_timing_probe(
    model: GraphCompletionDecoder,
    znp_records: list[dict[str, Any]],
    sp_store: SpectrumStore,
    adduct_lut: np.ndarray,
    pol_lut: np.ndarray,
    device: torch.device,
    probe_pre: dict[str, Any],
    *,
    rounds: int,
    allow_core_rewrite: bool,
    rewrite_thresholds: tuple[float, ...],
    max_round0_breaks: int,
    max_mid_breaks: int,
    cfg_scales: tuple[float, ...],
    seed: int,
    serve_cfg: GraphCompletionServeConfig | None = None,
    amp_dtype: torch.dtype = torch.float16,
) -> dict[str, Any]:
    """Measure the REAL capped production donor workload (`gc_serve.plan_gc_query_jobs`) on up to 16
    resolved heavy `z_np` queries under LIVE `torch.amp.autocast('cuda', dtype=torch.float16)`."""
    probe_jobs = [_normalize_job_tuple(j) for j in probe_pre.get("probe_jobs", [])]
    probe_qids = list(probe_pre.get("probe_qids", []))
    use_cfg = serve_cfg if serve_cfg is not None else GraphCompletionServeConfig()

    by_qf: dict[tuple[int, str], list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]]] = defaultdict(list)
    for qi, _fi, _quota, form, d_sub, n_dr, _prov in probe_jobs:
        by_qf[(qi, form)].append((d_sub, n_dr))

    n_donor_jobs = sum(1 for j in probe_jobs if j[6] != "empty_start")
    n_empty_jobs = sum(1 for j in probe_jobs if j[6] == "empty_start")
    need_null = any(float(s) > 0.0 for s in cfg_scales)

    qis_used = sorted({qi for qi, _ in by_qf})
    scans_by_qi = {
        qi: _load_query_scans(sp_store, adduct_lut, pol_lut, [int(s) for s in znp_records[qi]["raw_spectra"]])
        for qi in qis_used
    }

    probe_graphs: list[list[Any]] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_gpu0 = time.monotonic()

    for (qi, form), qf_jobs in sorted(by_qf.items()):
        qid = int(znp_records[qi]["qid"])
        sp = scans_by_qi[qi]
        fvec, pmass = _formula_vec_and_mass(form)
        n_heavy = max(1, int(round(float(fvec.sum() - fvec[ELEMENT_INDEX["H"]]))))
        max_draws_cap = compute_gc_max_total_draws(n_heavy, cfg=use_cfg)

        pmz_1 = torch.from_numpy(sp["peak_mz"][None]).to(device)
        pnl_1 = torch.from_numpy(sp["peak_nl"][None]).to(device)
        pint_1 = torch.from_numpy(sp["peak_int"][None]).to(device)
        padd_1 = torch.from_numpy(sp["peak_adduct"][None]).to(device)
        pce_1 = torch.from_numpy(sp["peak_ce"][None]).to(device)
        phce_1 = torch.from_numpy(sp["peak_has_ce"][None]).to(device)
        ppol_1 = torch.from_numpy(sp["peak_pol"][None]).to(device)
        pmask_1 = torch.from_numpy(sp["peak_mask"][None]).to(device)
        pmass_1 = torch.tensor([pmass], dtype=torch.float32, device=device)
        fvec_1 = torch.from_numpy(fvec[None]).to(device)

        null_spec = None
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda", cache_enabled=False):
            hq, hp = model.encode_spectrum(
                pmz_1, pnl_1, pint_1, padd_1, pce_1, phce_1, ppol_1, pmask_1, pmass_1, fvec_1
            )
            if need_null:
                hq_u, hp_u = model.encode_spectrum(
                    pmz_1, pnl_1, pint_1, padd_1, pce_1, phce_1, ppol_1,
                    torch.zeros_like(pmask_1), pmass_1, fvec_1,
                )
                null_spec = (hq_u, hp_u)

        cfg_passes = _split_jobs_across_cfg_scales(qf_jobs, cfg_scales)
        for pass_i, (cfg_s, sub_dons, sub_drs) in enumerate(cfg_passes):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda", cache_enabled=False):
                rows_g = model.sample_complete_graphs(
                    [form] * len(sub_drs),
                    pmz_1, pnl_1, pint_1, padd_1, pce_1, phce_1, ppol_1, pmask_1, pmass_1, fvec_1,
                    donor_subgraphs=sub_dons,
                    query_indices=[0] * len(sub_drs),
                    query_ids=[qid] * len(sub_drs),
                    draws=max(sub_drs),
                    draws_per_job=sub_drs,
                    rounds=rounds,
                    temperatures=use_cfg.temperatures,
                    allow_core_rewrite=allow_core_rewrite,
                    rewrite_thresholds=rewrite_thresholds,
                    max_round0_breaks=max_round0_breaks,
                    max_mid_breaks=max_mid_breaks,
                    cfg_scale=float(cfg_s),
                    seed=int(seed) + pass_i * 1000003,
                    precomputed_spec=(hq, hp),
                    precomputed_null_spec=(null_spec if float(cfg_s) > 0.0 else None),
                    max_total_draws=max_draws_cap,
                )
            probe_graphs.extend(rows_g)

    if device.type == "cuda":
        torch.cuda.synchronize()
    gpu_wall_s = time.monotonic() - t_gpu0
    return {
        "workload": "real_capped_gc_serve_v4_unified_autocast_fp16",
        "donor_policy": UNIFIED_DONOR_POLICY_TAG,
        "n_probe_queries": len(probe_qids),
        "probe_qids": probe_qids,
        "probe_unresolved_skipped": int(probe_pre.get("probe_unresolved_skipped", 0)),
        "n_probe_jobs": len(probe_jobs),
        "n_probe_donor_jobs": n_donor_jobs,
        "n_probe_empty_jobs": n_empty_jobs,
        "donor_build_wall_s": float(probe_pre.get("donor_build_wall_s", 0.0)),
        "gpu_decode_autocast_fp16_wall_s_5090": round(gpu_wall_s, 4),
        "graphs": probe_graphs,
    }


def _parse_cfg_scales(args: argparse.Namespace) -> tuple[float, ...]:
    if getattr(args, "cfg_scales", None):
        vals = tuple(float(x.strip()) for x in str(args.cfg_scales).split(",") if x.strip())
        if not vals:
            raise ValueError("--cfg-scales must contain at least one float")
        return vals
    return (float(args.cfg_scale),)


def _load_mcs_summary_optional(stage1_dir: Path, regime: str) -> dict[str, Any] | None:
    pkl_p = stage1_dir / "prebuilt_donors_mcs.pkl"
    if pkl_p.is_file():
        with pkl_p.open("rb") as fh:
            return pickle.load(fh)["mcs_summary"][regime]
    json_p = stage1_dir / "early_mcs_audit.json"
    if json_p.is_file():
        return json.loads(json_p.read_text())[regime]
    default_json_p = DATA_ROOT / "data/tmp/specworld_gc_v4_20261205/stage1/early_mcs_audit.json"
    if default_json_p.is_file():
        return json.loads(default_json_p.read_text())[regime]
    return None


def run_phase_gpu_decode(args: argparse.Namespace) -> None:
    out_dir = args.work_dir / f"{args.tag}_{args.regime}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)
    numba.set_num_threads(max(1, compile_cache.grant()))
    serve_cfg = build_eval_serve_config(args)

    with usage.Scope() as sc:
        t0 = time.monotonic()
        znp_records, _, w1_c3_records = _load_eval_panels()
        fh_znp = _load_fh_top2_map("z_np")

        with (args.work_dir / "v4_prebuilt_donors.pkl").open("rb") as fh:
            v4_pre = pickle.load(fh)
        if args.donor_mode == "v3_exact":
            with (args.stage1_dir / "prebuilt_donors_mcs.pkl").open("rb") as fh:
                s1_bundle = pickle.load(fh)
            pre_reg = s1_bundle["prebuilt"][args.regime]
            mcs_per_panel = s1_bundle["mcs_summary"][args.regime]
        else:
            pre_reg = v4_pre["prebuilt"][args.regime]
            mcs_per_panel = _load_mcs_summary_optional(args.stage1_dir, args.regime)

        # FAIL CLOSED on legacy / unaudited / mismatched caches BEFORE running ANY GPU decode!
        expected_policy_tag = UNIFIED_DONOR_POLICY_TAG if args.donor_mode == "v4_rewrite" else "v3_exact"
        validated_receipts: dict[str, dict[str, Any]] = {}
        for panel, recs, fh_map, spec_field in (
            ("z_np", znp_records, fh_znp, "raw_spectra"),
            ("w1_c3np", w1_c3_records, None, "w1_spectra"),
        ):
            for ret_tag in ("Rret", "Fret"):
                pool_k = f"{panel}_{ret_tag}"
                if pool_k not in pre_reg:
                    raise ValueError(f"Prebuilt cache for {args.regime} missing required arm pool `{pool_k}`")
                validated_receipts[pool_k] = validate_prebuilt_arm_cache(
                    pre_reg[pool_k],
                    recs,
                    regime=args.regime,
                    panel=panel,
                    ret_tag=ret_tag,
                    spec_field=spec_field,
                    fh_top2_map=fh_map,
                    serve_cfg=serve_cfg,
                    expected_donor_policy=expected_policy_tag,
                )
        probe_pre = v4_pre["prebuilt"][args.regime].get("timing_probe_heavy16")
        validate_timing_probe_cache(
            probe_pre,
            znp_records,
            regime=args.regime,
            fh_top2_map=fh_znp,
            serve_cfg=serve_cfg,
            expected_donor_policy=UNIFIED_DONOR_POLICY_TAG,
        )

        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        policy = resolve_gc_serve_policy(ckpt, serve_cfg)
        amp_dtype = resolve_gc_amp_dtype(force_fp16=not bool(getattr(args, "bf16", False)))
        cfg = GraphCompletionConfig.from_dict(ckpt["config"])
        model = GraphCompletionDecoder(cfg).to(device).eval()
        weights = ckpt.get("ema_model", ckpt["model"])
        cleaned = {k.removeprefix("_orig_mod."): v for k, v in weights.items()}
        model.load_state_dict(cleaned, strict=True)

        sp_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        adduct_lut = _build_store_adduct_lut(sp_store)
        pol_lut = _build_store_pol_lut(sp_store)

        rw_th = policy.rewrite_thresholds
        cfg_scales = policy.cfg_scales
        dec_kw = dict(
            rounds=serve_cfg.rounds,
            allow_core_rewrite=policy.allow_core_rewrite,
            rewrite_thresholds=rw_th,
            max_round0_breaks=policy.max_round0_breaks,
            max_mid_breaks=policy.max_mid_breaks,
            cfg_scales=cfg_scales,
            amp_dtype=amp_dtype,
        )
        arms: dict[str, dict[str, Any]] = {}
        for tag, ret_tag, shuf_dec in (
            ("Rret_Rdec", "Rret", False),
            ("Rret_Fdec", "Rret", True),
            ("Fret_Fdec", "Fret", True),
        ):
            aname = f"z_np_{tag}"
            arms[aname] = _decode_v4_arm(
                model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device,
                pre_reg[f"z_np_{ret_tag}"], shuffle_spec=shuf_dec, seed=serve_cfg.seed,
                regime=args.regime, panel="z_np", arm_name=aname, **dec_kw,
            )
        for tag, ret_tag, shuf_dec in (
            ("Rret_Rdec", "Rret", False),
            ("Rret_Fdec", "Rret", True),
            ("Fret_Fdec", "Fret", True),
        ):
            aname = f"w1_c3np_{tag}"
            arms[aname] = _decode_v4_arm(
                model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device,
                pre_reg[f"w1_c3np_{ret_tag}"], shuffle_spec=shuf_dec, seed=serve_cfg.seed,
                regime=args.regime, panel="w1_c3np", arm_name=aname, **dec_kw,
            )

        timing_probe = _run_real_capped_autocast_fp16_timing_probe(
            model,
            znp_records,
            sp_store,
            adduct_lut,
            pol_lut,
            device,
            probe_pre,
            rounds=serve_cfg.rounds,
            allow_core_rewrite=policy.allow_core_rewrite,
            rewrite_thresholds=rw_th,
            max_round0_breaks=policy.max_round0_breaks,
            max_mid_breaks=policy.max_mid_breaks,
            cfg_scales=cfg_scales,
            seed=serve_cfg.seed,
            serve_cfg=serve_cfg,
            amp_dtype=amp_dtype,
        )

        regime_donor_audits = {k: pre_reg[k]["donor_copy_audit"] for k in REQUIRED_REGIME_AUDIT_POOLS}
        unresolved_summary = {
            k: {
                "count": int(pre_reg[k]["unresolved_formula_queries"]),
                "qids": list(pre_reg[k]["unresolved_formula_qids"]),
            }
            for k in ("z_np_Rret", "w1_c3np_Rret")
        }

        peak_vram = round(torch.cuda.max_memory_reserved() / (1024**3), 3) if device.type == "cuda" else 0.0
        bundle = {
            "meta": {
                "ckpt": str(args.ckpt),
                "ckpt_step": int(ckpt.get("step", 0)),
                "regime": args.regime,
                "tag": args.tag,
                "donor_mode": args.donor_mode,
                "donor_policy": expected_policy_tag,
                "serve_policy": policy.to_dict(),
                "amp_dtype": str(amp_dtype),
                "k_per_query": int(serve_cfg.k_per_query),
                "k_empty_db": int(serve_cfg.k_empty_db),
                "prep_receipts": validated_receipts,
                "allow_core_rewrite": policy.allow_core_rewrite,
                "rewrite_thresholds": list(rw_th),
                "cfg_scale": float(cfg_scales[0]) if len(cfg_scales) == 1 else None,
                "cfg_scales": list(cfg_scales),
                "rounds": serve_cfg.rounds,
                "seed": serve_cfg.seed,
                "gpu_decode_wall_s": round(time.monotonic() - t0, 2),
                "gpu_decode_peak_vram_gib": peak_vram,
                "unresolved_formula_queries": unresolved_summary,
            },
            "mcs_per_panel": mcs_per_panel,
            "regime_donor_audits": regime_donor_audits,
            "arms": arms,
            "timing_probe": timing_probe,
        }
        out_pkl = out_dir / "v4_phase_a.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"[v4 gpu_decode DONE] {args.tag}_{args.regime} wall={bundle['meta']['gpu_decode_wall_s']}s "
            f"vram={peak_vram} GiB probe_gpu_fp16={timing_probe['gpu_decode_autocast_fp16_wall_s_5090']:.2f}s "
            f"saved {out_pkl}",
            flush=True,
        )
    print(f"[scope] {sc.report()}", flush=True)


def run_phase_cpu_render(args: argparse.Namespace) -> None:
    out_dir = args.work_dir / f"{args.tag}_{args.regime}"
    with usage.Scope() as scope:
        t0 = time.monotonic()
        with (out_dir / "v4_phase_a.pkl").open("rb") as fh:
            bundle = pickle.load(fh)
        validate_regime_donor_audits(bundle.get("regime_donor_audits"), regime=args.regime)
        znp_records, _, w1_c3_records = _load_eval_panels()
        n_workers = args.workers if args.workers > 0 else max(1, min(4, compile_cache.grant()))

        global_payloads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str]] = []
        sig_to_gid: dict[bytes, int] = {}
        arm_uid_to_gid: dict[str, list[int]] = {}
        for aname, adata in bundle["arms"].items():
            mapping: list[int] = []
            for p in adata["unique_payloads"]:
                az, bm, chg, vals, rem_h, ht, qt, form = p
                sig = az.tobytes() + bm.tobytes() + chg.tobytes() + vals.tobytes() + rem_h.tobytes()
                gid = sig_to_gid.get(sig)
                if gid is None:
                    gid = len(global_payloads)
                    sig_to_gid[sig] = gid
                    global_payloads.append(p)
                mapping.append(gid)
            arm_uid_to_gid[aname] = mapping

        print(
            f"[v4 cpu_render] {args.tag}_{args.regime} rendering {len(global_payloads):,} unique graphs on {n_workers} CPUs...",
            flush=True,
        )
        indexed = list(enumerate(global_payloads))
        chunks = [indexed[i : i + 128] for i in range(0, len(indexed), 128)]
        rendered: dict[int, tuple[str, str, str, np.ndarray]] = {}
        ctx = mp.get_context("forkserver")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for res_c in ex.map(_render_payload_chunk, chunks):
                for gid, smi, ik14, mk, fp_b in res_c:
                    rendered[gid] = (smi, ik14, mk, np.frombuffer(fp_b, dtype=np.uint8).copy())

        mk_store: MetricKeys | None = None
        with contextlib.suppress(Exception):
            mk_store = MetricKeys()
        seed_mk_cache: dict[str, str] = {}
        seed_fp_cache: dict[str, np.ndarray] = {}
        all_seed_smis = [s for r in (*znp_records, *w1_c3_records) for s in r.get("seed_smiles", [])]
        _resolve_mkeys_and_fps(all_seed_smis, seed_mk_cache, seed_fp_cache, mk_store, workers=n_workers)

        tp = bundle["timing_probe"]
        t_probe_ren = time.monotonic()
        probe_fp16_stats = summarize_fp16_graph_draws(tp["graphs"])
        probe_cpu_render_wall_s = time.monotonic() - t_probe_ren

        n_pq = max(1, int(tp["n_probe_queries"]))
        don_ms = round(1000.0 * float(tp["donor_build_wall_s"]) / n_pq, 1)
        gpu_ms = round(1000.0 * float(tp["gpu_decode_autocast_fp16_wall_s_5090"]) / n_pq, 1)
        ren_ms = round(1000.0 * probe_cpu_render_wall_s / n_pq, 1)
        tot_ms = round(don_ms + gpu_ms + ren_ms, 1)
        fp16_timing_report = {
            "workload": tp["workload"],
            "donor_policy": tp["donor_policy"],
            "n_probe_queries": int(tp["n_probe_queries"]),
            "probe_unresolved_skipped": int(tp["probe_unresolved_skipped"]),
            "n_probe_jobs": int(tp["n_probe_jobs"]),
            "n_probe_donor_jobs": int(tp["n_probe_donor_jobs"]),
            "n_probe_empty_jobs": int(tp["n_probe_empty_jobs"]),
            **probe_fp16_stats,
            "donor_build_wall_s": round(float(tp["donor_build_wall_s"]), 3),
            "gpu_decode_autocast_fp16_wall_s_5090": round(float(tp["gpu_decode_autocast_fp16_wall_s_5090"]), 3),
            "cpu_render_wall_s": round(probe_cpu_render_wall_s, 3),
            "donor_build_ms_per_query": don_ms,
            "gpu_decode_autocast_fp16_ms_per_query_5090": gpu_ms,
            "cpu_render_ms_per_query": ren_ms,
            "end_to_end_ms_per_query_5090": tot_ms,
            "measured_5090_end_to_end_400q_min": round(tot_ms * 400.0 / 60_000.0, 2),
            "measured_5090_gpu_only_400q_min": round(gpu_ms * 400.0 / 60_000.0, 2),
            "rough_t4_estimate": {
                "disclaimer": "Unmeasured rough scaling estimate from RTX 5090 autocast FP16; NOT a measured T4 benchmark.",
                "assumed_2xt4_vs_5090_gpu_slowdown_range": [1.5, 3.0],
                "rough_2xt4_gpu_only_400q_min_range": [
                    round(gpu_ms * 1.5 * 400.0 / 60_000.0, 2),
                    round(gpu_ms * 3.0 * 400.0 / 60_000.0, 2),
                ],
                "rough_2xt4_end_to_end_400q_min_range": [
                    round((don_ms + ren_ms + gpu_ms * 1.5) * 400.0 / 60_000.0, 2),
                    round((don_ms + ren_ms + gpu_ms * 3.0) * 400.0 / 60_000.0, 2),
                ],
            },
        }

        arms_rendered: dict[str, Any] = {}
        for aname, adata in bundle["arms"].items():
            is_z = aname.startswith("z_np")
            panel = "z_np" if is_z else "w1_c3np"
            spec_field = "raw_spectra" if is_z else "w1_spectra"
            recs = znp_records if is_z else w1_c3_records
            q_refs_by_qid = validate_arm_handoff_cache(
                adata,
                recs,
                data_key="q_refs_by_qid",
                regime=args.regime,
                panel=panel,
                arm_name=aname,
                spec_field=spec_field,
            )
            uid2gid = arm_uid_to_gid[aname]
            pred_fp_by_q_form: dict[tuple[int, str], np.ndarray] = adata["pred_fp_by_q_form"]

            dedup_by_qid: dict[int, dict[int, tuple[int, dict[str, tuple[str, float, int, set[str], str]]]]] = {}
            pre_cap_hits: list[int] = []
            pre_cap_hit_provs: dict[int, set[str]] = {}
            total_valid = 0

            rendered_local = {uid: rendered[gid] for uid, gid in enumerate(uid2gid)}
            for rec in recs:
                qid = int(rec["qid"])
                tkey = str(rec["truth_key"])
                excl = set(rec.get("seed_mks", []))
                for ss in rec.get("seed_smiles", []):
                    ms = seed_mk_cache.get(ss)
                    if ms:
                        excl.add(ms)
                by_fi_mk, pre_provs_by_mk, valid_q = dedup_and_score_query_refs(
                    qid, q_refs_by_qid[qid], rendered_local, pred_fp_by_q_form, excl
                )
                total_valid += valid_q
                if tkey in pre_provs_by_mk:
                    pre_cap_hits.append(qid)
                    pre_cap_hit_provs[qid] = set(pre_provs_by_mk[tkey])
                dedup_by_qid[qid] = by_fi_mk

            arms_rendered[aname] = {
                "meta": {
                    k: v
                    for k, v in adata.items()
                    if k not in ("pred_fp_by_q_form", "unique_payloads", "q_refs_by_qid", "handoff_receipt")
                },
                "handoff_receipt": build_arm_handoff_receipt(
                    recs,
                    regime=args.regime,
                    panel=panel,
                    arm_name=aname,
                    spec_field=spec_field,
                ),
                "total_valid": total_valid,
                "validity_rate": round(total_valid / max(int(adata["total_draws"]), 1), 5),
                "raw_hits_pre_cap": len(pre_cap_hits),
                "pre_cap_hit_qids": pre_cap_hits,
                "pre_cap_provenance": summarize_hit_provenance(pre_cap_hits, pre_cap_hit_provs),
                "dedup_by_qid": dedup_by_qid,
            }
            print(
                f"[v4 cpu_render] {args.tag}_{args.regime} {aname:20s} valid={total_valid:,}/{adata['total_draws']:,} "
                f"({arms_rendered[aname]['validity_rate']:.5f}) pre_cap={len(pre_cap_hits):2d} "
                f"(donor_only={arms_rendered[aname]['pre_cap_provenance']['donor_only']} "
                f"empty_only={arms_rendered[aname]['pre_cap_provenance']['empty_only']} "
                f"both={arms_rendered[aname]['pre_cap_provenance']['both_donor_and_empty']})",
                flush=True,
            )

        out_b = {
            "meta": bundle["meta"],
            "seed_mk_cache": seed_mk_cache,
            "arms": arms_rendered,
            "mcs_per_panel": bundle["mcs_per_panel"],
            "regime_donor_audits": bundle["regime_donor_audits"],
            "fp16_t4_safety": fp16_timing_report,
            "cpu_wall_s": round(time.monotonic() - t0, 2),
        }
        out_pkl = out_dir / "v4_phase_b.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump(out_b, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[v4 cpu_render DONE] wall={out_b['cpu_wall_s']}s fp16={json.dumps(fp16_timing_report)}", flush=True)
    print(f"[scope] {scope.report()}", flush=True)


def run_phase_gpu_rerank(args: argparse.Namespace) -> None:
    out_dir = args.work_dir / f"{args.tag}_{args.regime}"
    out_json = args.out if args.out is not None else (args.work_dir / f"eval_{args.tag}_{args.regime}.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)

    with usage.Scope() as sc:
        t0 = time.monotonic()
        with (out_dir / "v4_phase_b.pkl").open("rb") as fh:
            bdata = pickle.load(fh)
        # FAIL CLOSED if ANY mandatory donor_copy_audit pool or field is missing (zero default-to-0!)
        audits = validate_regime_donor_audits(bdata.get("regime_donor_audits"), regime=args.regime)

        sp_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        znp_records, _, w1_c3_records = _load_eval_panels()
        seed_mk_cache: dict[str, str] = bdata["seed_mk_cache"]

        scan_ids_z = sorted({int(s) for r in znp_records for s in r["raw_spectra"]})
        spectra_znp = PackedSpectra.build(sp_store, ids=np.asarray(scan_ids_z, dtype=np.int64), max_peaks=128)
        spectra_w1 = PackedSpectra.load(check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed/spectra"))
        specuni = load_frozen_specuni(DATA_ROOT / DEFAULT_SPECUNI_CKPT, device)
        plddt_head, _ = load_plddt_head(DATA_ROOT / DEFAULT_PLDDT_CKPT, device)

        def _cap_and_score(
            recs: list[dict[str, Any]],
            dedup_by_qid: Mapping[int, dict[int, tuple[int, dict[str, tuple[str, float, int, set[str], str]]]]],
            su_by_qid: dict[int, dict[str, dict]],
            use_specuni: bool,
        ) -> tuple[list[list[tuple[str, str, float]]], dict[str, Any]]:
            props_out: list[list[tuple[str, str, float]]] = []
            h8, h16, h25, h32, hh32 = [], [], [], [], []
            hit32_provs: dict[int, set[str]] = {}
            for rec in recs:
                qid = int(rec["qid"])
                tkey = str(rec["truth_key"])
                excl = set(rec.get("seed_mks", []))
                for ss in rec.get("seed_smiles", []):
                    ms = seed_mk_cache.get(ss)
                    if ms:
                        excl.add(ms)
                su_q = su_by_qid.get(qid, {}) if use_specuni else {}
                final_props: list[tuple[str, str, float, set[str]]] = []
                seen_mk: set[str] = set(excl)
                q_dedup = dedup_by_qid[qid]
                for fi in sorted(q_dedup.keys()):
                    quota, d_mk = q_dedup[fi]
                    if use_specuni and su_q:
                        def _kf(kv, _su=su_q):
                            smi_k, sc_k, cnt_k, _provs_k, _bp_k = kv[1]
                            st_k = _su.get(smi_k)
                            if st_k is not None and np.isfinite(st_k["ll_fwd"]):
                                return -(float(st_k["ll_fwd"]) + 0.15 * float(st_k["mol_score"]))
                            return -(sc_k + 0.15 * np.log1p(cnt_k) - 100.0)
                        ranked = sorted(d_mk.items(), key=_kf)
                    else:
                        ranked = sorted(d_mk.items(), key=lambda kv: -(kv[1][1] + 0.15 * np.log1p(kv[1][2])))
                    added = 0
                    for mk, (smi, sc_v, _cnt, provs_v, _bp_v) in ranked:
                        if mk in seen_mk:
                            continue
                        seen_mk.add(mk)
                        st_k = su_q.get(smi) if use_specuni else None
                        out_sc = float(st_k["ll_fwd"] + 0.15 * st_k["mol_score"]) if st_k is not None else float(sc_v)
                        final_props.append((mk, smi, out_sc, set(provs_v)))
                        added += 1
                        if added >= quota or len(final_props) >= 32:
                            break
                final_props = final_props[:32]
                props_out.append([(mk, smi, sc_v) for mk, smi, sc_v, _ps in final_props])
                if tkey in {x[0] for x in final_props[:8]}:
                    h8.append(qid)
                if tkey in {x[0] for x in final_props[:16]}:
                    h16.append(qid)
                if tkey in {x[0] for x in final_props[:25]}:
                    h25.append(qid)
                for mk, _smi, _sc_v, ps in final_props[:32]:
                    if mk == tkey:
                        h32.append(qid)
                        hit32_provs[qid] = ps
                        if rec.get("is_heavy_500"):
                            hh32.append(qid)
                        break
            return props_out, {
                "hits_8": len(h8),
                "hits_16": len(h16),
                "hits_25": len(h25),
                "hits_32": len(h32),
                "heavy_hits_32": len(hh32),
                "hit_qids_8": h8,
                "hit_qids_16": h16,
                "hit_qids_25": h25,
                "hit_qids_32": h32,
                "heavy_hit_qids_32": hh32,
                "provenance_32": summarize_hit_provenance(h32, hit32_provs),
            }

        report: dict[str, Any] = {
            **bdata["meta"],
            "cpu_wall_s": bdata["cpu_wall_s"],
            "fp16_t4_safety": bdata["fp16_t4_safety"],
        }
        w1_rr_props: list[list[tuple[str, str, float]]] = []

        for aname, adata in bdata["arms"].items():
            is_z = aname.startswith("z_np")
            panel = "z_np" if is_z else "w1_c3np"
            recs = znp_records if is_z else w1_c3_records
            spec_field = "raw_spectra" if is_z else "w1_spectra"
            pk_spec = spectra_znp if is_z else spectra_w1
            dedup_by_qid = validate_arm_handoff_cache(
                adata,
                recs,
                data_key="dedup_by_qid",
                regime=args.regime,
                panel=panel,
                arm_name=aname,
                spec_field=spec_field,
            )
            shuf = bool(adata["meta"]["shuffle_spec"])
            n_q = len(recs)
            perm = _derangement(n_q, seed=20269999) if (shuf and n_q > 1) else np.arange(n_q, dtype=np.int64)

            bags = []
            for qi, rec in enumerate(recs):
                qid = int(rec["qid"])
                cand_smis = list(
                    dict.fromkeys(
                        ent[0] for _, d_mk in dedup_by_qid[qid].values() for ent in d_mk.values()
                    )
                )
                scans = [int(s) for s in recs[int(perm[qi])][spec_field]]
                if cand_smis and scans:
                    bags.append({"qid": qid, "spectra": scans, "smiles": cand_smis})
            su_by_qid = (
                score_smiles_bags_plddt(
                    specuni, plddt_head, bags, pk_spec, out_dir / f"rr_{aname}", device,
                    batch_queries=4, chunk_k=32, need_atom_maps=False,
                )
                if bags
                else {}
            )
            _, nat_m = _cap_and_score(recs, dedup_by_qid, {}, use_specuni=False)
            rr_props, rr_m = _cap_and_score(recs, dedup_by_qid, su_by_qid, use_specuni=bool(su_by_qid))
            if aname == "w1_c3np_Rret_Rdec":
                w1_rr_props = rr_props
            if "unresolved_formula_queries" not in adata["meta"]:
                raise ValueError(f"Arm `{aname}` missing mandatory `unresolved_formula_queries`")
            report[aname] = {
                "total_draws": adata["meta"]["total_draws"],
                "unresolved_formula_queries": int(adata["meta"]["unresolved_formula_queries"]),
                "validity_rate": adata["validity_rate"],
                "raw_hits_pre_cap": adata["raw_hits_pre_cap"],
                "pre_cap_hit_qids": adata["pre_cap_hit_qids"],
                "pre_cap_provenance": adata["pre_cap_provenance"],
                "native": nat_m,
                "specuni_rerank": rr_m,
            }
            p32 = rr_m["provenance_32"]
            print(
                f"[v4 rerank] {args.tag}_{args.regime} {aname:20s} pre={adata['raw_hits_pre_cap']:2d} "
                f"nat@32={nat_m['hits_32']:2d} (H={nat_m['heavy_hits_32']:2d}) "
                f"su@8/16/25/32={rr_m['hits_8']:2d}/{rr_m['hits_16']:2d}/{rr_m['hits_25']:2d}/{rr_m['hits_32']:2d} "
                f"(H={rr_m['heavy_hits_32']:2d}, donor_only={p32['donor_only']}, empty_only={p32['empty_only']}, "
                f"both={p32['both_donor_and_empty']})",
                flush=True,
            )

        if bdata.get("mcs_per_panel") is not None:
            tax: dict[str, Any] = {}
            for pname in ("z_np", "w1_c3np"):
                arm = report[f"{pname}_Rret_Rdec"]
                tax[pname] = {
                    "all": _summarize_4bucket(
                        bdata["mcs_per_panel"][pname],
                        set(arm["pre_cap_hit_qids"]),
                        set(arm["specuni_rerank"]["hit_qids_32"]),
                        set(arm["specuni_rerank"]["hit_qids_25"]),
                        set(arm["native"]["hit_qids_32"]),
                        heavy_only=False,
                    ),
                    "heavy_500": _summarize_4bucket(
                        bdata["mcs_per_panel"][pname],
                        set(arm["pre_cap_hit_qids"]),
                        set(arm["specuni_rerank"]["hit_qids_32"]),
                        set(arm["specuni_rerank"]["hit_qids_25"]),
                        set(arm["native"]["hit_qids_32"]),
                        heavy_only=True,
                    ),
                }
            report["taxonomy_4bucket"] = tax

        mod_reg = "v4clean" if args.regime == "v4clean" else "masked"
        report["union_vs_portfolio_specuni_rerank"] = compute_portfolio_union(
            znp_records, w1_c3_records,
            report["z_np_Rret_Rdec"]["specuni_rerank"],
            report["w1_c3np_Rret_Rdec"]["specuni_rerank"],
            modular_regime=mod_reg,
        )

        if not args.skip_mrr and w1_rr_props:
            w1_in = check_unsealed(DATA_ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input")
            w1_pk = check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed")
            lists_in = pl.read_parquet(w1_in / "lists_s3.parquet")
            store_w1 = PackedStore(w1_pk / "packed")
            c3_bags = {int(r["bag_id"]) for r in w1_c3_records}
            lists_c3 = lists_in.filter(pl.col("bag_id").is_in(list(c3_bags))).sort("bag_id", "rank")
            row_smi_cache: dict[int, str] = {}
            db_by_bag: dict[int, list[tuple[str, str]]] = defaultdict(list)
            for r in lists_c3.iter_rows(named=True):
                bid = int(r["bag_id"])
                if len(db_by_bag[bid]) >= 64:
                    continue
                rid = int(r["row"])
                smi = row_smi_cache.get(rid)
                if smi is None:
                    mol = mol_from_packed(store_w1, rid)
                    smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False) if mol is not None else ""
                    row_smi_cache[rid] = smi
                if smi:
                    db_by_bag[bid].append((str(r.get("key") or r.get("ik14") or "")[:14], smi))

            def _score_mrr(props_l: list[list[tuple[str, str, float]]], tag: str, swap_spec: bool = False) -> dict[str, Any]:
                cands_db_gc: dict[int, list[tuple[str, str]]] = {}
                for qi, rec in enumerate(w1_c3_records):
                    qid, bid, tk = int(rec["qid"]), int(rec["bag_id"]), str(rec["truth_key"])
                    db_rows = [(mk, s) for mk, s in db_by_bag.get(bid, []) if mk != tk]
                    seen = {mk for mk, _ in db_rows}
                    comb = list(db_rows)
                    for mk, smi, _sc in props_l[qi]:
                        if mk not in seen:
                            seen.add(mk)
                            comb.append((mk, smi))
                    cands_db_gc[qid] = comb
                perm_w = _derangement(len(w1_c3_records), seed=20268888) if swap_spec else np.arange(len(w1_c3_records))
                q_bags = [
                    {
                        "qid": int(rec["qid"]),
                        "spectra": [int(s) for s in w1_c3_records[int(perm_w[qi])]["w1_spectra"]],
                        "smiles": [s for _, s in cands_db_gc[int(rec["qid"])]],
                    }
                    for qi, rec in enumerate(w1_c3_records)
                ]
                s_map = score_smiles_bags_plddt(
                    specuni, plddt_head, q_bags, spectra_w1, out_dir / f"mrr_{tag}", device, need_atom_maps=False
                )
                starts, q_rows, is_t, sc_l, k_l = [], [], [], [], []
                reach = 0
                for qi, rec in enumerate(w1_c3_records):
                    qid, tk = int(rec["qid"]), str(rec["truth_key"])
                    rows = cands_db_gc.get(qid, [])
                    if not rows:
                        continue
                    starts.append(len(is_t))
                    q_rows.append(qi)
                    sc_q = s_map.get(qid, {})
                    found = False
                    for mk, smi in rows:
                        t = mk == tk
                        if t:
                            found = True
                        st = sc_q.get(smi)
                        is_t.append(t)
                        sc_l.append(float(st["ll_fwd"] + 0.15 * st["mol_score"]) if st is not None else float("nan"))
                        k_l.append(mk)
                    if found:
                        reach += 1
                rr = np.zeros(len(w1_c3_records), dtype=np.float64)
                if starts:
                    sub_rr = grouped_rr(
                        np.asarray(starts, dtype=np.int64),
                        np.asarray(is_t, dtype=np.bool_),
                        np.asarray(sc_l, dtype=np.float64),
                        keys=np.asarray(k_l, dtype=object),
                    )
                    sub_rr = np.where(np.isnan(sub_rr), 0.0, sub_rr)
                    for si, qi in enumerate(q_rows):
                        rr[qi] = sub_rr[si]
                return {
                    "reach": int(reach),
                    "mrr_expected": round(float(rr.mean()), 5),
                    "top1": round(float((rr >= 0.999).mean()), 4),
                    "top10": round(float((rr >= 0.1).mean()), 4),
                }

            report["w1_c3np_mrr_reranked32"] = _score_mrr(w1_rr_props, "rr", swap_spec=False)
            report["w1_c3np_swapguard_perm_mrr"] = _score_mrr(w1_rr_props, "swapguard", swap_spec=True)

        tot_admitted_donor_jobs = sum(int(audits[k]["n_admitted_donor_jobs"]) for k in REQUIRED_REGIME_AUDIT_POOLS)
        tot_src_leaks = sum(int(audits[k]["truth_copy_source_leaks"]) for k in REQUIRED_REGIME_AUDIT_POOLS)
        tot_sub_leaks = sum(int(audits[k]["truth_copy_full_subgraph_leaks"]) for k in REQUIRED_REGIME_AUDIT_POOLS)
        tot_emb_leaks = sum(int(audits[k]["embargo_leaks"]) for k in REQUIRED_REGIME_AUDIT_POOLS)
        report["forensic_audit"] = {
            "scope": "all_admitted_donor_jobs_all_channels_all_panels",
            "regime": args.regime,
            "total_admitted_donor_jobs": tot_admitted_donor_jobs,
            "total_truth_copy_source_leaks": tot_src_leaks,
            "total_truth_copy_full_subgraph_leaks": tot_sub_leaks,
            "total_embargo_leaks": tot_emb_leaks,
            "by_arm_pool": audits,
            "z_np_hits_32": len(report["z_np_Rret_Rdec"]["specuni_rerank"]["hit_qids_32"]),
            "w1_c3np_hits_32": len(report["w1_c3np_Rret_Rdec"]["specuni_rerank"]["hit_qids_32"]),
        }
        report["rerank_wall_s"] = round(time.monotonic() - t0, 2)
        out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[v4 rerank DONE] saved {out_json}", flush=True)
    print(f"[scope] {sc.report()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        choices=("gpu_retrieve_se", "cpu_donors", "gpu_decode", "cpu_render", "gpu_rerank"),
        required=True,
    )
    ap.add_argument("--stage1-dir", type=Path, default=DATA_ROOT / "data/tmp/specworld_gc_v4_20261205/stage1")
    ap.add_argument("--work-dir", type=Path, default=DATA_ROOT / "data/tmp/specworld_gc_v4_20261205/eval_v4")
    ap.add_argument("--ckpt", type=Path, default=DATA_ROOT / "runs/specworld/gc_real_distill_v4/best.pt")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--regime", choices=("masked", "v4clean"), default="masked")
    ap.add_argument("--tag", type=str, default="gc_v4")
    ap.add_argument("--donor-mode", choices=("v3_exact", "v4_rewrite"), default="v4_rewrite")
    ap.add_argument("--no-core-rewrite", action="store_true")
    ap.add_argument("--rewrite-thresholds", type=str, default="1e9,1.8,1.1,0.55")
    ap.add_argument("--max-round0-breaks", type=int, default=5)
    ap.add_argument("--max-mid-breaks", type=int, default=2)
    ap.add_argument("--cfg-scale", type=float, default=None)
    ap.add_argument("--cfg-scales", type=str, default=None, help="Optional comma-separated split CFG schedule, e.g. '0.5,0.0'")
    ap.add_argument("--cos-gate", type=float, default=0.70)
    ap.add_argument("--fallback-cos-gate", type=float, default=0.62)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--k-per-query", type=int, default=24)
    ap.add_argument("--k-empty-db", type=int, default=32)
    ap.add_argument("--bf16", action="store_true", help="Override default live FP16 autocast with BF16")
    ap.add_argument("--draws-empty", type=int, default=16)
    ap.add_argument("--draws-per-donor", type=int, default=8)
    ap.add_argument("--max-donors", type=int, default=12)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--skip-mrr", action="store_true")
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    if args.phase == "gpu_retrieve_se":
        run_phase_gpu_retrieve_se(args)
    elif args.phase == "cpu_donors":
        run_phase_cpu_donors(args)
    elif args.phase == "gpu_decode":
        run_phase_gpu_decode(args)
    elif args.phase == "cpu_render":
        run_phase_cpu_render(args)
    else:
        run_phase_gpu_rerank(args)


if __name__ == "__main__":
    main()
