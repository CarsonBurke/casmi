#!/usr/bin/env python3
"""Production Panel Evaluator for ``JointForwardPairformerV33`` on ``eval_1012_v13cond`` / ``eval_1012``.

Loads a trained ``JointForwardPairformerV33`` checkpoint (preferring ``ema_model_state_dict``),
runs ``eval()`` + ``torch.no_grad()`` over converted ``JointBagSpec`` shards on GPU or CPU, and emits:
  1. One score row per source key including the canonical issued_key and catalogue-cleared
     control. An adjacent checksum receipt binds these diagnostics to the judged inputs and
     gate outcomes. The shared development register sees every publication,
     including failed diagnostics. Even a passing receipt never authorizes promotion or release.
  2. Comprehensive JSON report containing:
     - ``BoardClassMix_v13cond`` (`0.85 * C1C2 + 0.15 * C3_v13cond`) with paired family-cluster
       bootstrap 95% CIs vs optional ``--anchor-parquet`` (or live ``ll_fwd``).
     - ``BoardClassMix_exact`` (`0.85 * C1C2 + 0.15 * C3_238`) with paired family-cluster 95% CIs.
     - ``v13_C2(zp)`` from ``ll_phys`` alone (`all`, `sf`, `sf_no_c1`) with paired 95% CIs.
     - All 7 Rule-1 cells (`np250, np_lowlit, np_highlit, heavy550_notwin, pub, e180, c3`) +
       `cho_only` + `overall_915q` + `all_1012` with paired family-cluster bootstrap 95% CIs.
     - Per-route C3-truth MRR (`ADM, BRICS, move_regio, beam2step, guided, isorefine`), both
       inclusive and single-route exclusive, so no generator route's truths can be systematically buried.
     - Optional full vs train-policy (--compare-train-top-k) reinference, including misses and
       paired retention and rank effects on the same queries.
     - Built-in joint validation gates: ``evaluate_joint_v33_cleared_prior``,
       ``audit_joint_same_formula_swap``, and ``audit_train_truth_rival_bias``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import resource
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/db").is_dir() else _WT_ROOT.parents[1]
for _p in (str(_WT_ROOT / "src"), str(_WT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from casmi import _moved, receipt  # noqa: E402
from casmi.cache import KeyedStore  # noqa: E402
from casmi.e2s.kpack import PackedSpectra  # noqa: E402
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config  # noqa: E402
from casmi.metric import grouped_rr, place  # noqa: E402
from casmi.molstore import Heavy3CutMolStore, MolStore, mol_cache  # noqa: E402
from casmi.v33.bilateral_packer import TemplateSpectrum  # noqa: E402
from casmi.v33.bilateral_pairformer import BilateralPairformerConfig  # noqa: E402
from casmi.v33.joint_forward_pairformer import (  # noqa: E402
    JointBagSpec,
    JointForwardPairformerConfig,
    JointForwardPairformerV33,
    ValidationPrefetch,
    audit_joint_same_formula_swap,
    audit_train_truth_rival_bias,
    evaluate_joint_v33_cleared_prior,
    take_bag_candidates,
)
from scripts.v33.build_joint_bags_from_slates import _bag_shuffle_seed, select_topk_candidates  # noqa: E402

DATA = _DATA_ROOT / "data"
DEFAULT_PANEL_V1 = DATA / "cache/realistic_present_panel_v1.parquet"
DEFAULT_V13_REPLAY = DATA / "tmp/v13_baselines_20261209/w1_v13_c2off_nowrites.parquet"
DEFAULT_QUERIES = DATA / "splits/queries.parquet"
DEFAULT_REACH_ORDER = DATA / "tmp/reach_vs_order_20261211/per_query.parquet"
DEFAULT_V32_ROWS = DATA / "tmp/reach_vs_order_20261211/v32_rows.parquet"

CHO_RE = re.compile(r"^C\d*H\d*(?:O\d*)?$")

RULE1_CELLS: tuple[str, ...] = (
    "np250",
    "np_lowlit",
    "np_highlit",
    "heavy550_notwin",
    "pub",
    "e180",
    "c3",
)

REPORT_CELLS: tuple[str, ...] = (
    *RULE1_CELLS,
    "cho_only",
    "v13_C1",
    "v13_C2",
    "v13_C2_sf",
    "v13_C2_sf_no_c1",
    "v13_C1C2",
    "v13_C3",
    "v13_C2_C3_only",
    "v13_shared_c3_order",
    "c3_lost_to_db_top1",
    "single_pmz",
    "multi_pmz",
    "overall_915q",
    "all_1012",
)

C3_ROUTES: tuple[tuple[str, str], ...] = (
    ("ADM", "in_analog_delta_m"),
    ("BRICS", "in_brics"),
    ("move_regio", "in_move_regio"),
    ("beam2step", "in_beam2step"),
    ("guided", "in_guided"),
    ("isorefine", "in_isorefine"),
)

# Only the catalogue fields are zeroed. Routes, precursor hypotheses and C1 stay live.
CATALOGUE_PRIORS = tuple(range(1, 12))
PANEL_SCHEMA = "casmi.v33.panel.v1"
OOF_PARQUET_COLUMNS: tuple[str, ...] = (
    "qid",
    "metric_key",
    "smiles",
    "is_true",
    "is_c3",
    "ll_phys",
    "delta_ctx",
    "ll_total",
    "ll_fwd",
    "issued_key",
    "cleared_ll_total",
    "cleared_ll_phys",
)


class PanelInputs:
    """Hash each input once before use. Refuse a mixed receipt if any changed during scoring."""

    def __init__(self) -> None:
        self.identities: dict[Path, list[int]] = {}

    def watch(self, path: Path) -> None:
        identity = receipt.raw_file_identity(path)
        if self.identities.setdefault(path, identity) != identity:
            raise ValueError(f"Panel input changed during evaluation: {path}")

    def bind(self, path: Path | None) -> dict[str, str] | None:
        if path is None:
            return None
        self.watch(path)
        return {"path": str(path.resolve()), "sha256": receipt.file_digest(path)["sha256"]}

    def verify(self) -> None:
        for path, identity in self.identities.items():
            if receipt.raw_file_identity(path) != identity:
                raise ValueError(f"Panel input changed during evaluation: {path}")


def bind_scoring_code(inputs: PanelInputs) -> dict:
    """Pin both paths, including optional modules before they are imported lazily."""
    root = _WT_ROOT / "src" / "casmi"
    paths = {_moved.package_file(p, root) for p in (
        "cache.py", "heavy_overlay.py", "metric.py", "molstore.py", "e2s/kpack.py", "e2s/gpumatch.py",
        "eval/screen.py", "eval/cumulative.py",
    )}
    for package in ("v33", "forward"):
        paths.update(_moved.package_file(f"{package}/__init__.py", root).parent.rglob("*.py"))
    # An explicit CASMI_SRC/PYTHONPATH or an already-imported package can
    # otherwise run a second checkout while the receipt hashes this one.
    for name, module in tuple(sys.modules.items()):
        if (name == "casmi" or name.startswith("casmi.")) and getattr(module, "__file__", None):
            path = Path(module.__file__).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Foreign scoring module {name}: {path}")
            paths.add(path)
    # Record the code stack independently of which optional heads are active.
    # Each by its former name in the package, which receipts written before the layer layout used (`casmi._moved`)
    return {_moved.package_name(p.relative_to(root).as_posix()): inputs.bind(p) for p in sorted(paths)}


def bind_molecule_rows(
    inputs: PanelInputs, store: MolStore, bags: Sequence[JointBagSpec], metas: Sequence[Mapping[str, Any]]
) -> dict | None:
    """Check positional feature IDs against the exact drawing, before inference.

    A static array bundle has no SMILES index. It supports local diagnostics
    but cannot establish the row provenance required by the paired screen.
    """
    rows = np.concatenate([b.cand_mc_rows for b in bags])
    if rows.min() < 0 or rows.max() >= len(store.status):
        raise ValueError("Panel refers to unavailable molecule rows")
    if store.root is None:
        return None
    index = KeyedStore(store.root)
    # Appends preserve all earlier row IDs. Watch the immutable generation
    # marker rather than the changing size of the entire shared cache.
    parts = index.index_parts()
    if not parts:
        raise ValueError("Missing panel molecule index")
    inputs.watch(parts[0])
    packed = pl.DataFrame({"smiles": [s for m in metas for s in m["smiles"]], "row": rows})
    known = index.found(packed["smiles"])
    if packed.join(known, on=["smiles", "row"], how="semi").height != packed.height:
        raise ValueError("Panel molecule rows do not match the stored drawings")
    return {"root": str(store.root.resolve()), "generation": index.generation(), "n_rows": packed.height}


def _publish_file(path: Path, emit: Callable[[Path], None]) -> dict[str, str]:
    """Hash the staged bytes, so a concurrent writer cannot rebind this run to a different file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        staged = Path(f.name)
    try:
        emit(staged)
        digest = receipt.file_digest(staged)["sha256"]
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return {"path": str(path.resolve()), "sha256": digest}


def publish_diagnostics(
    rows: pl.DataFrame,
    report: dict[str, Any],
    out_parquet: Path | None,
    out_json: Path | None,
    inputs: PanelInputs,
    bindings: dict[str, Any],
    *,
    cells: Mapping[str, list[str]] | None = None,
    outcomes: Mapping[str, Mapping[str, float]] | None = None,
) -> None:
    """Publish the receipt last. Completed evaluations with failed gates are still diagnostics."""
    from casmi.eval import cumulative
    from casmi.eval.screen import register_publication

    sidecar = out_parquet.with_suffix(".receipt.json") if out_parquet else None
    outputs = [p for p in (out_parquet, sidecar, out_json) if p]
    resolved = {p.resolve() for p in outputs}
    if not outputs or len(resolved) != len(outputs) or resolved.intersection(p.resolve() for p in inputs.identities):
        raise ValueError("Panel outputs overlap each other or a bound input")
    if any(p.is_relative_to((DATA / cumulative.ROOT).resolve()) for p in resolved):
        raise ValueError("Panel outputs overlap the cumulative register")
    if out_parquet and (not bindings["packer_meta"] or not bindings["shards"]):
        raise ValueError("OOF publication requires packer meta.json and scored shards")
    owners = set(rows["qid"].unique())
    if rows.height != report["n_rows"] or len(owners) != report["n_bags"]:
        raise ValueError("Panel output counts disagree with the evaluation report")
    inputs.verify()
    # Even a JSON-only run or a later nonzero exit can influence selection.
    # Registration must succeed before the first output or console readout.
    roster = cells if cells is not None else {"all_1012": sorted(owners)}
    if not owners.issubset(roster["all_1012"]):
        raise ValueError("Panel output owners absent from the declared roster")
    bindings = dict(bindings, versions=receipt.versions())
    report["publication"] = register_publication(DATA, bindings, report, roster, outcomes)
    if out_parquet is None:
        assert out_json is not None
        _publish_file(out_json, lambda p: receipt.write(p, report))
        return
    assert sidecar is not None
    sidecar.unlink(missing_ok=True)
    oof = _publish_file(out_parquet, rows.select(OOF_PARQUET_COLUMNS).write_parquet)
    report_file = None
    if out_json is not None:
        report_file = _publish_file(out_json, lambda p: receipt.write(p, report))
    gates = report["validation_gates"]
    manifest = {
        **bindings,
        "schema": PANEL_SCHEMA,
        "diagnostic_only": True,
        "publication": report["publication"],
        "oof": oof,
        "report": report_file,
        "all_gates_passed": report["all_gates_passed"],
        "failed_gates": gates["failed_gates"],
        "n_gate_bags": gates["n_gate_bags"],
        "n_bags": report["n_bags"],
        "n_rows": report["n_rows"],
        "used_ema": report["checkpoint"]["used_ema"],
        "prior_clear_col_indices": list(CATALOGUE_PRIORS),
    }
    inputs.verify()
    receipt.write(sidecar, manifest)


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _strip_compiled_prefix(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("_orig_mod."): v for k, v in sd.items()}


# ---------------------------------------------------------------------------
# 1. Shard, Spectra & Checkpoint Loaders
# ---------------------------------------------------------------------------


def list_bag_shards(paths: Sequence[str | Path]) -> list[Path]:
    shards: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            shards.append(p)
        elif p.is_dir():
            found: list[Path] = []
            for pat in ("bags_shard_*.pt", "part-*.pt", "chunk_*.pt", "*.pt"):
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


def load_bags_and_meta(shard_paths: Sequence[Path]) -> tuple[list[JointBagSpec], list[dict[str, Any]]]:
    """Load `JointBagSpec` bags and parallel `bag_meta` from converter shards."""
    bags: list[JointBagSpec] = []
    metas: list[dict[str, Any]] = []
    for sp in shard_paths:
        blob = torch.load(sp, map_location="cpu", weights_only=False)
        if not isinstance(blob, dict) or "bag_meta" not in blob or "bags" not in blob:
            raise ValueError(f"{sp} lacks aligned bags and bag_meta, cannot identify scored keys")
        for raw_bag, meta in zip(blob["bags"], blob["bag_meta"], strict=True):
            bags.append(_coerce_bag(raw_bag))
            metas.append(dict(meta))
    validate_panel_bags(bags, metas)
    return bags, metas


def validate_panel_bags(
    bags: Sequence[JointBagSpec], metas: Sequence[Mapping[str, Any]], *, k_cap: int | None = None
) -> None:
    """Never identify a candidate by a pre-truncation slot or by a raw structure id."""
    seen: set[str] = set()
    for bag, m in zip(bags, metas, strict=True):
        qid = str(m["query_id"])
        if not qid or qid in seen:
            raise ValueError(f"Missing or duplicate query {qid!r}")
        seen.add(qid)
        if "owner_id" in m and str(m["owner_id"]) != str(bag.owner_id):
            raise ValueError(f"{qid}: acquisition owner does not match metadata")
        n = len(bag.cand_mc_rows)
        if n == 0 or (k_cap is not None and n > k_cap):
            raise ValueError(f"{qid}: {n} candidates cannot be scored under k_total={k_cap} without truncation")
        if any(len(m[k]) != n for k in ("metric_keys", "smiles", "formulas", "is_true", "is_c3")):
            raise ValueError(f"{qid}: candidate metadata length mismatch")
        if len(set(m["metric_keys"])) != n or not all(m["metric_keys"]):
            raise ValueError(f"{qid}: missing or duplicate source keys")
        actual = np.flatnonzero(m["is_true"]).tolist()
        if actual != ([] if bag.target == -1 else [bag.target]):
            raise ValueError(f"{qid}: target does not match metadata")
        if bag.is_gen is not None and not np.array_equal(bag.is_gen, m["is_c3"]):
            raise ValueError(f"{qid}: generated flags do not match metadata")
        for a in (bag.cand_ik14, bag.formula_ids, bag.cand_phys_extra, bag.ctx_feat, m.get("c1_sim_max"),
                  *(m.get("c3_routes") or {}).values()):
            if a is not None and len(a) != n:
                raise ValueError(f"{qid}: candidate array length mismatch")


def training_policy_bags(
    bags: Sequence[JointBagSpec],
    metas: Sequence[Mapping[str, Any]],
    slate_path: Path,
    top_k: int,
) -> tuple[list[JointBagSpec], list[dict[str, Any]]]:
    """Replay the converter's label-blind quotas and shuffle. Retain queries even if the truth is cut.

    Read source scores at original precision. The packed float32 s_ret may have collapsed ties,
    and internal model truncation uses a different policy. No label enters candidate selection.
    """
    if top_k <= 0:
        raise ValueError("Training policy requires top_k > 0")
    validate_panel_bags(bags, metas)
    if slate_path.is_dir():
        slate_path = slate_path / "assembled_candidates.parquet"
    names = pl.read_parquet_schema(slate_path)
    score = next((c for c in ("pass1_score", "ll_fwd", "s_ret") if c in names), None)
    if score is None:
        raise ValueError("Source slate lacks training-policy selection scores")
    cols = ["query_id", "metric_key", "smiles", "formula", "is_c3", score]
    raw = pl.read_parquet(slate_path, columns=cols)
    # Bind source keys to packed drawings, order-independent and with exact multiplicity.
    packed = pl.DataFrame({
        "query_id": [m["query_id"] for m in metas for _ in m["metric_keys"]],
        "metric_key": [k for m in metas for k in m["metric_keys"]],
        "smiles": [s for m in metas for s in m["smiles"]],
        "formula": [f for m in metas for f in m["formulas"]],
        "is_c3": np.concatenate([np.asarray(m["is_c3"], dtype=np.int64) for m in metas]),
        "_slot": np.concatenate([np.arange(len(b.cand_mc_rows)) for b in bags]),
    })
    matched = raw.with_columns(pl.col("is_c3").cast(pl.Int64)).join(
        packed, on=cols[:-1], how="inner", validate="1:1"
    )
    if matched.height != packed.height or matched.height != raw.height:
        raise ValueError("Source slate and packed candidate keys/drawings do not match")
    selected = select_topk_candidates(matched, top_k=top_k).sort(["query_id", "metric_key"])
    by_qid = dict(selected.group_by("query_id").agg("_slot").iter_rows())
    out_bags, out_metas = [], []
    for b, m in zip(bags, metas, strict=True):
        qid = str(m["query_id"])
        slots = np.asarray(by_qid[qid], dtype=np.int64)
        if slots.size != min(len(b.cand_mc_rows), top_k):
            raise ValueError(f"{qid}: incomplete training-policy selection")
        keep = np.random.default_rng(_bag_shuffle_seed(qid)).permutation(slots)
        out_bags.append(take_bag_candidates(b, keep))
        new = dict(m)
        for name in ("metric_keys", "smiles", "formulas"):
            new[name] = [m[name][j] for j in keep]
        for name in ("is_true", "is_c3", "c1_sim_max"):
            if m.get(name) is not None:
                new[name] = np.asarray(m[name])[keep]
        new["c3_routes"] = {k: np.asarray(a)[keep] for k, a in (m.get("c3_routes") or {}).items()}
        out_metas.append(new)
    validate_panel_bags(out_bags, out_metas, k_cap=top_k)
    return out_bags, out_metas


def load_packed_spectra(path: str | Path) -> PackedSpectra:
    p = Path(path)
    if p.suffix == ".pt":
        blob = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(blob, PackedSpectra):
            return blob
        return PackedSpectra(**blob)
    if p.suffix == ".npz":
        z = np.load(p, allow_pickle=False)
        fnames = list(PackedSpectra.__dataclass_fields__.keys())
        return PackedSpectra(**{k: (np.asarray(z[k]) if k in z.files else None) for k in fnames})
    if p.is_dir():
        return PackedSpectra.load(p)
    raise FileNotFoundError(f"Unsupported or missing PackedSpectra path: {p}")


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


def checkpoint_truths(checkpoint: Mapping[str, Any], verify_file: Path | None) -> set[str]:
    """The rival audit needs the union of pretraining and joint owners for this checkpoint."""
    keys = {str(k).strip().upper() for k in checkpoint.get("train_truth_ik14s", ()) if str(k).strip()}
    if not keys:
        raise ValueError("Missing train_truth_ik14s in checkpoint. Cannot verify training-truth rival bias")
    if verify_file is not None:
        expected = {s.strip().upper() for s in verify_file.read_text().splitlines() if s.strip()}
        if not expected or not expected.issubset(keys):
            raise ValueError("Training identity file inconsistent with checkpoint train_truth_ik14s")
    return keys


def load_joint_checkpoint(
    ckpt_path: Path,
    *,
    device: torch.device,
    prefer_ema: bool = True,
    eval_k_total: int = 0,
    max_bag_cands: int = 0,
    verify_train_truths: Path | None = None,
) -> tuple[JointForwardPairformerV33, dict[str, Any], set[str]]:
    """Load ``JointForwardPairformerV33`` checkpoint (preferring ``ema_model_state_dict``)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise ValueError(f"Joint checkpoint {ckpt_path} must be a dict")
    if "forward_cfg" not in ck or "pairformer_cfg" not in ck or "joint_cfg" not in ck:
        raise ValueError(
            f"Joint checkpoint {ckpt_path} must contain 'forward_cfg', 'pairformer_cfg', and 'joint_cfg'"
        )

    train_truths = checkpoint_truths(ck, verify_train_truths)
    fwd_cfg = PhysicsV5Config(**_clean_dataclass_dict(ck["forward_cfg"], PhysicsV5Config))
    # This mask is used only for the cleared control in eval mode, even if training used
    # narrower prior dropout. The checkpoint and the ordinary forward pass are unchanged.
    pf_args = _clean_dataclass_dict(ck["pairformer_cfg"], BilateralPairformerConfig)
    pf_args["prior_clear_col_indices"] = CATALOGUE_PRIORS
    pf_cfg = BilateralPairformerConfig(**pf_args)
    j_dict = _clean_dataclass_dict(ck["joint_cfg"], JointForwardPairformerConfig)

    if eval_k_total < 0 or 0 < eval_k_total < max_bag_cands:
        raise ValueError("Cannot truncate panel keys with --eval-k-total. Use --compare-train-top-k instead")
    if int(eval_k_total) > 0:
        j_dict["k_total"] = int(eval_k_total)
    elif int(max_bag_cands) > int(j_dict.get("k_total", 128)):
        j_dict["k_total"] = int(max_bag_cands)
    j_cfg = JointForwardPairformerConfig(**j_dict)

    fwd_model = ForwardPhysicsV5(fwd_cfg)
    model = JointForwardPairformerV33(fwd_model, pf_cfg, j_cfg)

    used_ema = bool(prefer_ema and ck.get("ema_model_state_dict") is not None)
    sd = ck["ema_model_state_dict"] if used_ema else ck.get("model_state_dict")
    if sd is None:
        raise ValueError(f"Joint checkpoint {ckpt_path} missing both 'ema_model_state_dict' and 'model_state_dict'")
    model.load_state_dict(_strip_compiled_prefix(sd), strict=True)
    model = model.to(device).eval()

    ck_meta = {
        "ckpt_path": str(ckpt_path.resolve()),
        "used_ema": used_ema,
        "epoch": ck.get("epoch"),
        "step": ck.get("step"),
        "effective_k_total": int(j_cfg.k_total),
    }
    return model, ck_meta, train_truths


# ---------------------------------------------------------------------------
# 2. Inference Over All Eval Bags
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_joint_inference(
    model: JointForwardPairformerV33,
    bags: Sequence[JointBagSpec],
    metas: Sequence[Mapping[str, Any]],
    ms: MolStore,
    spectra: PackedSpectra,
    *,
    batch_size: int = 1,
    use_bf16: bool = False,
    cleared_metrics: dict[str, Any] | None = None,
    prefetch: ValidationPrefetch | None = None,
) -> pl.DataFrame:
    """Score the panel and the cleared-prior control together, sharing all dual-stream physics."""
    model.eval()
    dev = model._device()
    validate_panel_bags(bags, metas, k_cap=int(model.joint_cfg.k_total))
    if any(meta.get("a1_context") != model.joint_cfg.a1_context for meta in metas):
        raise ValueError("Panel A1 context differs from checkpoint")
    scores: dict[str, np.ndarray] = {}
    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16 and dev.type == "cuda"):
        metrics = evaluate_joint_v33_cleared_prior(
            model, bags, ms, spectra, batch_size=batch_size, full_scores_out=scores, prefetch=prefetch
        )
    if cleared_metrics is not None:
        cleared_metrics.update(metrics)
    return scored_rows(metas, scores)


def scored_rows(metas: Sequence[Mapping[str, Any]], scores: Mapping[str, np.ndarray]) -> pl.DataFrame:
    """Check the entire packed mask, then flatten scores and metadata in the same order."""
    sizes = np.array([len(m["metric_keys"]) for m in metas])
    valid = np.asarray(scores["cand_valid"], dtype=bool)
    if valid.shape != (len(sizes), max(sizes)) or not np.array_equal(
        valid, np.arange(valid.shape[1])[None, :] < sizes[:, None]
    ):
        raise ValueError("Scored candidate mask differs from the packed slate")
    data: dict[str, Any] = {
        "qid": [m["query_id"] for m in metas for _ in m["metric_keys"]],
        "metric_key": [k for m in metas for k in m["metric_keys"]],
        "smiles": [s for m in metas for s in m["smiles"]],
        "formula": [f for m in metas for f in m["formulas"]],
    }
    for k, dtype in (("is_true", np.int64), ("is_c3", np.int64), ("c1_sim_max", np.float32)):
        data[k] = np.concatenate([m[k] if k in m else np.zeros(n) for m, n in zip(metas, sizes, strict=True)]).astype(dtype)
    for rname, col_name in C3_ROUTES:
        data[col_name] = np.concatenate([
            (m.get("c3_routes") or {}).get(rname, np.zeros(n, dtype=np.int8))
            for m, n in zip(metas, sizes, strict=True)
        ])
    for k in ("ll_phys", "delta_ctx", "ll_total", "ll_fwd", "cleared_ll_total", "cleared_ll_phys"):
        if scores[k].shape != valid.shape:
            raise ValueError(f"Score array {k} misaligned with candidate mask")
        data[k] = scores[k][valid].astype(np.float32, copy=False)
        if not np.isfinite(data[k]).all():
            raise ValueError(f"Nonfinite panel score in {k} for a valid candidate")
    return pl.DataFrame(data)


# ---------------------------------------------------------------------------
# 3. Exact Panel Cells, BoardClassMix, Paired Family Bootstrap & Per-Route C3 MRR
# ---------------------------------------------------------------------------


def _mol_id_from_uid(uid: str) -> int | None:
    if ":" not in uid:
        return None
    try:
        return int(str(uid).split(":")[1])
    except ValueError:
        return None


def build_panel_cells(
    df: pl.DataFrame,
    panel_meta: Mapping[str, Any],
    *,
    panel_v1_path: Path = DEFAULT_PANEL_V1,
    queries_path: Path = DEFAULT_QUERIES,
    v13_path: Path = DEFAULT_V13_REPLAY,
) -> dict[str, list[str]]:
    """Build all 7 Rule-1 cells + `cho_only` + `v13_C1/C2/C1C2/C3` + `overall_915q` + `all_1012`."""
    df_uids = sorted(str(u) for u in df["qid"].unique().to_list())
    df_uid_set = set(df_uids)
    meta_uids = [str(u) for u in panel_meta.get("uids_all", df_uids)]
    if len(set(meta_uids)) != len(meta_uids) or not df_uid_set.issubset(meta_uids):
        raise ValueError("Scored queries and declared roster disagree")
    uids = meta_uids
    # Keep roster members without a scored row in every applicable denominator.
    df_uid_set = set(uids)

    slices = panel_meta.get("slices_uids", {})
    c3_slices = panel_meta.get("c3_slices_uids", {})
    is_c3_meta = panel_meta.get("uid_is_c3_query", {})

    meta_of: dict[str, dict[str, Any]] = {}
    if panel_v1_path.is_file():
        pv = (
            pl.scan_parquet(panel_v1_path)
            .filter(pl.col("query_id").is_in(uids))
            .unique("query_id", keep="first")
            .collect()
        )
        if pv.height > 0:
            meta_of = {str(r["query_id"]): r for r in pv.iter_rows(named=True)}

    np_low: list[str] = []
    np_high: list[str] = []
    cho: list[str] = []
    tan: dict[str, float] = {}
    if meta_of:
        for u in uids:
            r = meta_of.get(u)
            if r is None:
                continue
            is_c3_u = bool(r.get("is_c3_query", is_c3_meta.get(u, False)))
            if r.get("truth_in_np_db") and not is_c3_u:
                (np_high if r.get("truth_has_lit") else np_low).append(u)
            if CHO_RE.match(str(r.get("formula") or "").strip()):
                cho.append(u)
            tan[u] = float(r.get("max_tan_to_lib") or 0.0)
    else:
        # Standalone / synthetic fallback using panel_meta slices or candidate formulas.
        np_low = [str(u) for u in slices.get("np_lowlit", slices.get("low_lit_low_fam_np_c2", [])) if str(u) in df_uid_set]
        np_high = [str(u) for u in slices.get("np_highlit", []) if str(u) in df_uid_set]
        for (u_raw,), g in df.filter(pl.col("is_true") == 1).group_by("qid", maintain_order=False):
            u = str(u_raw)
            if CHO_RE.match(str(g["formula"][0] or "").strip()):
                cho.append(u)

    h550_raw = [str(u) for u in slices.get("non_mh_and_heavy550", []) if str(u) in df_uid_set]
    heavy550_notwin = [u for u in h550_raw if tan.get(u, 0.0) < 0.99]

    # Exact C3_238 cell (invariant across eval_1012 & eval_1012_v13cond).
    if meta_of and len(meta_of) == len(uids):
        c3_238 = [u for u in uids if bool(meta_of[u].get("is_c3_query", False))]
    elif c3_slices.get("combined_c3"):
        c3_238 = [str(u) for u in c3_slices["combined_c3"] if str(u) in df_uid_set]
    else:
        c3_238 = [u for u in uids if bool(is_c3_meta.get(u, False))]

    # Exact v13 class partition (C1, C2, C3) for BoardClassMix_v13cond & v13_C2(zp).
    v13_c1: list[str] = []
    v13_c2: list[str] = []
    v13_c3: list[str] = []
    parsed_mids = [_mol_id_from_uid(u) for u in uids]
    if queries_path.is_file() and v13_path.is_file() and all(m is not None for m in parsed_mids):
        q_tbl = pl.read_parquet(queries_path, columns=["mol_id", "cls"]).with_row_index("qid")
        rep = pl.read_parquet(v13_path, columns=["qid", "cls"]).unique()
        if q_tbl["mol_id"].n_unique() != q_tbl.height or rep["qid"].n_unique() != rep.height:
            raise ValueError("Ambiguous query or v13 class assignment")
        qid_of = dict(zip(q_tbl["mol_id"].to_list(), q_tbl["qid"].to_list(), strict=True))
        by_qid = {int(r["qid"]): str(r["cls"]) for r in rep.iter_rows(named=True)}
        for u, mid in zip(uids, parsed_mids, strict=True):
            assert mid is not None
            cls_u = by_qid.get(qid_of.get(mid, -1))
            if cls_u == "C1":
                v13_c1.append(u)
            elif cls_u == "C2":
                v13_c2.append(u)
            elif cls_u == "C3":
                v13_c3.append(u)
            else:
                raise ValueError(f"Missing or invalid v13 class for {u!r}")
    else:
        # Fallback for synthetic / custom panels without v13 replay file.
        c3_set = set(c3_238)
        is_c1_meta = panel_meta.get("uid_is_c1", {})
        c1_set = {str(u) for u in slices.get("c1_48q", []) if str(u) in df_uid_set} | {
            u for u in uids if bool(is_c1_meta.get(u, False))
        }
        v13_c1 = [u for u in uids if u in c1_set and u not in c3_set]
        v13_c3 = list(c3_238)
        v13_c2 = [u for u in uids if u not in c1_set and u not in c3_set]

    # v13_C2_sf and v13_C2_sf_no_c1 breakdowns.
    c2_set = set(v13_c2)
    v13_c2_sf: list[str] = []
    v13_c2_sf_no_c1: list[str] = []
    if c2_set:
        for (u_raw,), g in df.filter(pl.col("qid").is_in(list(c2_set))).group_by("qid", maintain_order=False):
            u = str(u_raw)
            tr = g.filter(pl.col("is_true") == 1)
            if tr.height == 0:
                continue
            tf = str(tr["formula"][0] or "")
            sf_g = g.filter(pl.col("formula") == tf)
            if sf_g.height >= 2:
                v13_c2_sf.append(u)
                max_c1 = float(sf_g["c1_sim_max"].fill_null(0.0).max() or 0.0) if "c1_sim_max" in sf_g.columns else 0.0
                if max_c1 <= 0.0:
                    v13_c2_sf_no_c1.append(u)

    def _filt(xs: Sequence[Any], fallback: Sequence[str] = ()) -> list[str]:
        res = [str(x) for x in xs if str(x) in df_uid_set]
        return res if res else list(fallback)

    return {
        "np250": _filt(slices.get("timstof_np_250", [])),
        "np_lowlit": np_low,
        "np_highlit": np_high,
        "heavy550_notwin": heavy550_notwin,
        "pub": _filt(slices.get("writer_unexposed_pub", [])),
        "e180": _filt(slices.get("e180_clean", [])),
        "c3": c3_238,
        "cho_only": cho,
        "v13_C1": v13_c1,
        "v13_C2": v13_c2,
        "v13_C2_sf": v13_c2_sf,
        "v13_C2_sf_no_c1": v13_c2_sf_no_c1,
        "v13_C1C2": v13_c1 + v13_c2,
        "v13_C3": v13_c3,
        "v13_C2_C3_only": v13_c2 + v13_c3,
        "overall_915q": _filt(slices.get("overall_915q", []), fallback=uids),
        "all_1012": uids,
    }


def bind_issued_keys(
    df: pl.DataFrame, key_rows: pl.DataFrame | None, truth_keys: Mapping[str, str] | None = None,
) -> pl.DataFrame:
    """Resolve tautomer equivalents for readout only. Keep raw keys for score joins and selection."""
    if key_rows is None:
        return df.with_columns(pl.col("metric_key").alias("issued_key"))
    keys = key_rows.select(
        pl.col("uid").alias("qid"), "metric_key", "smiles", pl.col("mk").alias("issued_key")
    )
    bound = df.join(keys, on=["qid", "metric_key", "smiles"], how="left", validate="1:1", maintain_order="left")
    if bound["issued_key"].null_count() or (bound["issued_key"] == "").any():
        raise ValueError("Canonical key map does not cover all scored drawings")
    if truth_keys is None:
        # Replay compares ranked outputs without consulting the reference answers.
        return bound
    truth = pl.DataFrame({"qid": list(truth_keys), "_truth": list(truth_keys.values())})
    bound = bound.join(truth, on="qid", how="left", validate="m:1", maintain_order="left")
    if bound["_truth"].null_count():
        raise ValueError("Panel truth keys do not cover all scored drawings")
    return bound.with_columns((pl.col("issued_key") == pl.col("_truth")).cast(pl.Int64).alias("is_true")).drop("_truth")


def compute_query_metrics(
    df: pl.DataFrame,
    score_col: str,
    uids_all: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Expected RR@25 and Hit@1 per issued key, including absent or unscored truths as misses."""
    rr_map = dict.fromkeys(uids_all, 0.0)
    h1_map = dict.fromkeys(uids_all, 0.0)
    sf_win_map: dict[str, float] = {}
    sf_margin_map: dict[str, float] = {}
    result = {"rr": rr_map, "h1": h1_map, "sf_win": sf_win_map, "sf_margin": sf_margin_map}
    key = "issued_key" if "issued_key" in df.columns else "metric_key"
    # A submitted key gets its best finite drawing. Use the same rival set for all diagnostics.
    rows = (
        df.select("qid", key, "formula", "is_true", score_col)
        .filter(pl.col(score_col).is_finite())
        .group_by("qid", key)
        .agg(pl.col("formula").first(), pl.col("is_true").max(), pl.col(score_col).max())
        .sort("qid")
    )
    if not rows.height:
        return result
    qids = rows["qid"].to_numpy()
    starts = np.r_[0, np.flatnonzero(qids[1:] != qids[:-1]) + 1]
    scores = rows[score_col].to_numpy().astype(np.float64, copy=False)
    truth = rows["is_true"].to_numpy().astype(bool)
    formulas = rows["formula"].to_numpy()
    rr = grouped_rr(starts, truth, scores)
    for i, j, value in zip(starts, np.r_[starts[1:], rows.height], rr, strict=True):
        if np.isnan(value):
            continue
        u = str(qids[i])
        rr_map[u] = float(value)
        is_t = truth[i:j]
        t = i + int(np.argmax(is_t))
        if is_t.sum() != 1:
            raise ValueError(f"{u}: multiple distinct true keys")
        rivals = scores[i:j][~is_t]
        above, tied = place(rivals, scores[t])
        h1_map[u] = 0.0 if above.any() else 1.0 / (1 + int(tied.sum()))
        sf = formulas[i:j][~is_t] == formulas[t]
        if formulas[t] and sf.any():
            sf_margin_map[u] = float(scores[t] - rivals[sf].max())
            sf_win_map[u] = 0.0 if above[sf].any() else 1.0 / (1 + int(tied[sf].sum()))
    return result


def paired_family_bootstrap(
    val_a: Mapping[str, float],
    val_b: Mapping[str, float],
    uids: Sequence[str],
    uid_to_fam: Mapping[str, str],
    *,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Paired family-cluster bootstrap 95% CI for `mean(B) - mean(A)` over `uids`."""
    valid_u = [u for u in uids if u in val_a and u in val_b and math.isfinite(val_a[u]) and math.isfinite(val_b[u])]
    if not valid_u:
        return {"n": 0, "n_fam": 0, "mean_anchor": 0.0, "mean_model": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    fam_groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for u in valid_u:
        fam_groups[str(uid_to_fam.get(u, u))].append((float(val_a[u]), float(val_b[u])))
    fams = list(fam_groups.values())
    n_f = len(fams)
    fam_a = np.array([sum(x[0] for x in g) for g in fams], dtype=np.float64)
    fam_b = np.array([sum(x[1] for x in g) for g in fams], dtype=np.float64)
    fam_n = np.array([len(g) for g in fams], dtype=np.float64)
    mean_a = float(fam_a.sum() / fam_n.sum())
    mean_b = float(fam_b.sum() / fam_n.sum())

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_f, size=(int(n_boot), n_f))
    boot_n = fam_n[idx].sum(axis=1)
    boot_diff = (fam_b[idx].sum(axis=1) - fam_a[idx].sum(axis=1)) / np.maximum(boot_n, 1.0)
    lo, hi = np.quantile(boot_diff, [0.025, 0.975])
    return {
        "n": int(len(valid_u)),
        "n_fam": int(n_f),
        "mean_anchor": round(mean_a, 4),
        "mean_model": round(mean_b, 4),
        "delta": round(mean_b - mean_a, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
    }


def paired_family_bootstrap_bcm(
    val_a: Mapping[str, float],
    val_b: Mapping[str, float],
    c1c2_uids: Sequence[str],
    c3_uids: Sequence[str],
    uid_to_fam: Mapping[str, str],
    *,
    w_c1c2: float = 0.85,
    w_c3: float = 0.15,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Exact paired family-cluster bootstrap 95% CI for `w_c1c2 * mean(C1C2) + w_c3 * mean(C3)`."""
    u1 = [u for u in c1c2_uids if u in val_a and u in val_b and math.isfinite(val_a[u]) and math.isfinite(val_b[u])]
    u2 = [u for u in c3_uids if u in val_a and u in val_b and math.isfinite(val_a[u]) and math.isfinite(val_b[u])]
    if not u1 and not u2:
        return {
            "n_c1c2": 0,
            "n_c3": 0,
            "n_fam": 0,
            "bcm_anchor": 0.0,
            "bcm_model": 0.0,
            "delta": 0.0,
            "ci_lo": 0.0,
            "ci_hi": 0.0,
        }

    all_fams = sorted({str(uid_to_fam.get(u, u)) for u in u1} | {str(uid_to_fam.get(u, u)) for u in u2})
    f_idx = {f: i for i, f in enumerate(all_fams)}
    n_f = len(all_fams)

    s1_a = np.zeros(n_f, dtype=np.float64)
    s1_b = np.zeros(n_f, dtype=np.float64)
    n1 = np.zeros(n_f, dtype=np.float64)
    for u in u1:
        fi = f_idx[str(uid_to_fam.get(u, u))]
        s1_a[fi] += float(val_a[u])
        s1_b[fi] += float(val_b[u])
        n1[fi] += 1.0

    s2_a = np.zeros(n_f, dtype=np.float64)
    s2_b = np.zeros(n_f, dtype=np.float64)
    n2 = np.zeros(n_f, dtype=np.float64)
    for u in u2:
        fi = f_idx[str(uid_to_fam.get(u, u))]
        s2_a[fi] += float(val_a[u])
        s2_b[fi] += float(val_b[u])
        n2[fi] += 1.0

    m1_a = float(s1_a.sum() / n1.sum()) if n1.sum() > 0 else 0.0
    m1_b = float(s1_b.sum() / n1.sum()) if n1.sum() > 0 else 0.0
    m2_a = float(s2_a.sum() / n2.sum()) if n2.sum() > 0 else 0.0
    m2_b = float(s2_b.sum() / n2.sum()) if n2.sum() > 0 else 0.0
    bcm_a = float(w_c1c2 * m1_a + w_c3 * m2_a)
    bcm_b = float(w_c1c2 * m1_b + w_c3 * m2_b)

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_f, size=(int(n_boot), n_f))
    bn1 = n1[idx].sum(axis=1)
    bn2 = n2[idx].sum(axis=1)
    bm1_a = np.where(bn1 > 0, s1_a[idx].sum(axis=1) / np.maximum(bn1, 1.0), 0.0)
    bm1_b = np.where(bn1 > 0, s1_b[idx].sum(axis=1) / np.maximum(bn1, 1.0), 0.0)
    bm2_a = np.where(bn2 > 0, s2_a[idx].sum(axis=1) / np.maximum(bn2, 1.0), 0.0)
    bm2_b = np.where(bn2 > 0, s2_b[idx].sum(axis=1) / np.maximum(bn2, 1.0), 0.0)
    boot_diff = (w_c1c2 * bm1_b + w_c3 * bm2_b) - (w_c1c2 * bm1_a + w_c3 * bm2_a)
    lo, hi = np.quantile(boot_diff, [0.025, 0.975])
    return {
        "n_c1c2": int(len(u1)),
        "n_c3": int(len(u2)),
        "n_fam": int(n_f),
        "c1c2_anchor": round(m1_a, 4),
        "c1c2_model": round(m1_b, 4),
        "c3_anchor": round(m2_a, 4),
        "c3_model": round(m2_b, 4),
        "bcm_anchor": round(bcm_a, 4),
        "bcm_model": round(bcm_b, 4),
        "delta": round(bcm_b - bcm_a, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
    }


def compare_training_policy(
    full: pl.DataFrame,
    train: pl.DataFrame,
    cells: Mapping[str, list[str]],
    families: Mapping[str, str],
    full_metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    n_boot: int,
    seed: int,
    outcomes: dict[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Full minus policy. Separate reranking of old rivals from adding new rivals at full scores."""
    uids = cells["all_1012"]
    identical = ["qid", "metric_key", "smiles", "issued_key", "is_true"]
    restricted = full.join(train.select(identical), on=identical, how="semi")
    if restricted.height != train.height or set(train["qid"]) != set(full["qid"]):
        raise ValueError("Training-policy rows are not an aligned subset of the same full queries")
    full_hit = set(full.filter(pl.col("is_true") == 1)["qid"])
    kept = set(train.filter(pl.col("is_true") == 1)["qid"])
    has_train = {u: float(u in kept) for u in uids}
    has_full = {u: float(u in full_hit) for u in uids}
    boot = dict(n_boot=n_boot, seed=seed)
    report: dict[str, Any] = {
        "direction": "full minus training policy",
        "n_full_rows": full.height,
        "n_policy_rows": train.height,
        "coverage": {
            name: {
                "n_retained": len(kept.intersection(us)),
                "n_full": len(full_hit.intersection(us)),
                "recall": paired_family_bootstrap(has_train, has_full, us, families, **boot),
            }
            for name, us in cells.items()
        },
    }
    for score in ("ll_total", "ll_phys"):
        raw = compute_query_metrics(train, score, uids)["rr"]
        if outcomes is not None:
            outcomes["policy_" + score] = raw
        fixed = compute_query_metrics(restricted, score, uids)["rr"]
        live = full_metrics[score]["rr"]
        by_cell: dict[str, Any] = {}
        for name, us in cells.items():
            retained = [u for u in us if u in kept]
            by_cell[name] = {
                "all": paired_family_bootstrap(raw, live, us, families, **boot),
                "retained": paired_family_bootstrap(raw, live, retained, families, **boot),
                # At fixed issued keys, changed context includes fresh absent-ion discovery.
                "retained_context": paired_family_bootstrap(raw, fixed, retained, families, **boot),
                "retained_competition": paired_family_bootstrap(fixed, live, retained, families, **boot),
            }
        report[score] = {"cells": by_cell}
        for mix, c3 in (("BoardClassMix_v13cond", "v13_C3"), ("BoardClassMix_exact", "c3")):
            report[score][mix] = paired_family_bootstrap_bcm(
                raw, live, cells["v13_C1C2"], cells[c3], families, **boot
            )
    return report


def compute_per_route_c3_truth_mrr(
    df: pl.DataFrame,
    metrics_by_arm: Mapping[str, Mapping[str, dict[str, float]]],
    c3_uids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute inclusive AND single-route-exclusive C3-truth MRR@25 & Hit@1 for all 6 C3 routes.

    Covers `ADM, BRICS, move_regio, beam2step, guided, isorefine` so no single-generator truth
    can be systematically buried by overlap with higher-count generators.
    """
    c3_truth = df.filter((pl.col("is_true") == 1) & (pl.col("is_c3") == 1))
    if c3_uids is not None and len(c3_uids) > 0:
        c3_set = set(c3_uids)
        sub = c3_truth.filter(pl.col("qid").is_in(list(c3_set)))
        if sub.height > 0:
            c3_truth = sub

    route_qids_inc: dict[str, list[str]] = {rname: [] for rname, _ in C3_ROUTES}
    route_qids_exc: dict[str, list[str]] = {rname: [] for rname, _ in C3_ROUTES}

    for r in c3_truth.unique("qid", keep="first").iter_rows(named=True):
        qid = str(r["qid"])
        active = [rname for rname, cname in C3_ROUTES if cname in c3_truth.columns and int(r.get(cname) or 0) > 0]
        for rname in active:
            route_qids_inc[rname].append(qid)
        if len(active) == 1:
            route_qids_exc[active[0]].append(qid)

    def _summarize(qlist: Sequence[str]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": int(len(qlist))}
        for arm_name, arm_m in metrics_by_arm.items():
            rrs = [arm_m["rr"][q] for q in qlist if q in arm_m["rr"]]
            h1s = [arm_m["h1"][q] for q in qlist if q in arm_m["h1"]]
            out[arm_name] = {
                "mrr25": round(float(np.mean(rrs)), 4) if rrs else 0.0,
                "hit1": round(float(np.mean(h1s)), 4) if h1s else 0.0,
            }
        return out

    return {
        "n_c3_truth_queries": int(c3_truth["qid"].n_unique()),
        "inclusive": {rname: _summarize(route_qids_inc[rname]) for rname, _ in C3_ROUTES},
        "exclusive_single_route": {rname: _summarize(route_qids_exc[rname]) for rname, _ in C3_ROUTES},
    }


def declared_training_exposure(
    frame: pl.DataFrame, panel_meta: Mapping[str, Any], bags: Sequence[JointBagSpec],
    metas: Sequence[Mapping[str, Any]], train_keys: set[str],
) -> dict:
    """Audit declared positive overlap after scoring, pooling aliases across views and misses."""
    canonical = panel_meta.get("truth_key_by_uid", {})
    raw = panel_meta.get("truth_ik14_by_uid", {})
    aliases: dict[str, set[str]] = defaultdict(set)
    for bag, meta in zip(bags, metas, strict=True):
        q = meta["query_id"]
        aliases[q].update(k for k in (canonical.get(q), raw.get(q), meta.get("truth_ik14")) if k)
        if bag.target >= 0 and bag.cand_ik14 is not None:
            aliases[q].add(bag.cand_ik14[bag.target])
    for q, issued, key in frame.filter(pl.col("is_true") == 1).select("qid", "issued_key", "metric_key").iter_rows():
        aliases[q].update((issued, key))
    trained = {k[:14] for k in train_keys}
    hit = {q for q, keys in aliases.items() if any(str(k).strip().upper()[:14] in trained for k in keys)}
    shared = {canonical[q] for q in hit if canonical.get(q)}
    hit.update(q for q in aliases if canonical.get(q) in shared)
    return {
        "n_shared_queries": len(hit),
        "n_missing_identity": sum(not keys for keys in aliases.values()),
        "shared_queries_sha256": hashlib.sha256(json.dumps(sorted(hit)).encode()).hexdigest(),
    }


def _load_anchor_scores(
    anchor_path: Path,
    df_eval: pl.DataFrame,
    anchor_score_col: str | None = None,
) -> tuple[pl.DataFrame, str]:
    """Require the same candidate census before quoting an anchor delta."""
    adf = pl.read_parquet(anchor_path)
    q_col = next((c for c in ("qid", "query_id", "uid") if c in adf.columns), None)
    if q_col is None or "metric_key" not in adf.columns:
        raise ValueError(f"Anchor parquet {anchor_path} must contain (`qid`|`query_id`|`uid`) and `metric_key`")
    if anchor_score_col is not None:
        if anchor_score_col not in adf.columns:
            raise ValueError(f"--anchor-score-col {anchor_score_col!r} not in {anchor_path} ({adf.columns})")
        s_col = anchor_score_col
    else:
        s_col = next((c for c in ("score", "ll_total", "ll_phys", "ll_fwd", "ll_fwd_sum") if c in adf.columns), None)
        if s_col is None:
            raise ValueError(f"Could not infer score column from {anchor_path}; pass --anchor-score-col")
    drawings = [k for k in ("smiles", "issued_key") if k in adf.columns]
    sub = (
        adf.select(
            pl.col(q_col).cast(pl.String).alias("qid"),
            pl.col("metric_key").cast(pl.String).alias("metric_key"),
            *drawings,
            pl.col(s_col).cast(pl.Float64).alias("anchor_score"),
        )
    )
    by = ["qid", "metric_key", *drawings]
    joined = df_eval.join(sub, on=by, how="inner", validate="1:1", maintain_order="left")
    if joined.height != sub.height or joined.height != df_eval.height:
        raise ValueError("Anchor and panel require identical candidates. Evaluate separate slates on the common roster")
    if joined["anchor_score"].null_count() or not joined["anchor_score"].is_finite().all():
        raise ValueError("Missing or nonfinite anchor scores")
    return joined, f"anchor:{anchor_path.stem}:{s_col}"


# ---------------------------------------------------------------------------
# 4. Main Evaluation Orchestrator & CLI
# ---------------------------------------------------------------------------


def _panel_store(
    mol_store: Path | None, cache_root: str | None, persistent: bool | None
) -> tuple[Heavy3CutMolStore, bool]:
    """Shared CSR caches can bind a sparse selected-fragment overlay to their generation.

    Standalone stores have no such generation. Never write an overlay into them.
    """
    if mol_store is not None and (mol_store / "atom_feat.npy").is_file():
        if persistent:
            raise ValueError("Persistent heavy rows require a generation-bound CSRCache")
        return Heavy3CutMolStore(mol_store), False
    if mol_store is None and cache_root and Path(cache_root).is_dir():
        mol_store = Path(cache_root)
    use_overlay = persistent is not False
    source = mol_cache(mol_store) if mol_store is not None else mol_cache()
    return Heavy3CutMolStore(source, persistent=use_overlay), use_overlay


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Evaluate JointForwardPairformerV33 on eval_1012_v13cond / eval_1012")
    ap.add_argument("--ckpt", type=Path, required=True, help="Trained JointForwardPairformerV33 checkpoint (best.pt / last.pt)")
    ap.add_argument("--bags", type=Path, required=True, help="Converted JointBagSpec dir or .pt shard file")
    ap.add_argument("--spectra-store", type=Path, default=None, help="PackedSpectra dir/.npz/.pt (auto-detected under --bags)")
    ap.add_argument("--mol-store", type=Path, default=None, help="Optional MolStore dir (defaults to shared mol_cache())")
    ap.add_argument("--panel-meta", type=Path, default=None, help="Optional panel_meta.json (auto-detected from converter meta.json)")
    ap.add_argument("--panel-v1", type=Path, default=DEFAULT_PANEL_V1, help="Optional realistic_present_panel_v1.parquet")
    ap.add_argument("--queries-parquet", type=Path, default=DEFAULT_QUERIES, help="Optional splits/queries.parquet")
    ap.add_argument("--v13-replay", type=Path, default=DEFAULT_V13_REPLAY, help="Optional v13 baseline replay parquet")
    ap.add_argument("--anchor-parquet", type=Path, default=None, help="Optional anchor OOF parquet (e.g. v31_anchor 35660 or v32_zeroshot)")
    ap.add_argument("--anchor-score-col", type=str, default=None, help="Score column in --anchor-parquet (auto-detected if omitted)")
    ap.add_argument("--train-truth-ik14-file", type=Path, default=None, help="Verify checkpoint membership includes this training subset")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: writes oof_scores.parquet & panel_eval.json)")
    ap.add_argument("--out-parquet", type=Path, default=None, help="Explicit output OOF parquet path")
    ap.add_argument("--out-json", type=Path, default=None, help="Explicit output JSON report path")

    ap.add_argument("--no-ema", action="store_true", help="Use raw model_state_dict instead of ema_model_state_dict")
    ap.add_argument("--eval-k-total", type=int, default=0, help="Full panel capacity. Smaller than any bag is an error")
    ap.add_argument("--compare-train-top-k", type=int, default=0,
                    help="Also score train-policy slates at this K, retaining misses. Use 128 for Arm A")
    ap.add_argument("--policy-slate", type=Path, help="Original parquet for selection (default converter meta.slates)")
    ap.add_argument("--issued-keys", type=Path,
                    help="Canonical uid/metric_key/smiles/mk map (auto for eval_1012_v13cond)")
    ap.add_argument("--batch-size", type=int, default=1, help="Bags per eval batch (default 1 for 576-cand full slates)")
    ap.add_argument("--async-pack-workers", type=int, default=2, help="CPU packing workers (0 disables prefetch)")
    ap.add_argument("--prefetch-depth", type=int, default=2, help="Maximum queued host batches")
    ap.add_argument(
        "--persistent-heavy-overlay", action=argparse.BooleanOptionalAction, default=None,
        help="Reuse selected three-cut rows across panels (default on for shared CSR caches)",
    )
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000, help="Paired family-cluster bootstrap resamples")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--gate-max-bags", type=int, default=0, help="Optional bag cap for validation gates (0 = all bags)")
    ap.add_argument("--swap-max-auroc", type=float, default=0.52)
    ap.add_argument("--swap-n-perms", type=int, default=3)
    ap.add_argument("--rival-bias-max-nats", type=float, default=0.15)
    ap.add_argument(
        "--allow-failed-gates",
        action="store_true",
        help="Exit 0 even if one or more built-in joint validation gates fail or are vacuous (default: exit non-zero)",
    )
    return ap


def evaluate_joint_panel(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device(args.device)
    use_bf16 = (not bool(args.no_bf16)) and (device.type == "cuda")
    if args.async_pack_workers < 0 or args.prefetch_depth < 1:
        raise ValueError("Require nonnegative async-pack-workers and positive prefetch-depth")
    prefetch = ValidationPrefetch(args.async_pack_workers, args.prefetch_depth) if args.async_pack_workers else None

    bags_root = Path(args.bags)
    shard_paths = list_bag_shards([bags_root])
    inputs = PanelInputs()
    bindings = {
        "evaluator": inputs.bind(Path(__file__)),
        "scoring_code": bind_scoring_code(inputs),
        "checkpoint": inputs.bind(Path(args.ckpt)),
        "shards": [inputs.bind(p) for p in shard_paths],
    }
    bags, metas = load_bags_and_meta(shard_paths)
    if not bags:
        raise ValueError(f"No bags loaded from {bags_root}")

    # Auto-detect converter meta.json, spectra store, and panel_meta.json if omitted.
    conv_meta_dir = bags_root if bags_root.is_dir() else bags_root.parent
    conv_meta_path = next(
        (d / "meta.json" for d in (conv_meta_dir, conv_meta_dir.parent) if (d / "meta.json").is_file()),
        None,
    )
    if conv_meta_path is None and (args.out_parquet is not None or args.out_dir is not None):
        raise FileNotFoundError(f"Cannot bind OOF scores without packer meta.json for {bags_root}")
    bindings["packer_meta"] = inputs.bind(conv_meta_path)
    conv_meta = json.loads(conv_meta_path.read_bytes()) if conv_meta_path else {}

    spectra_path: Path | None = args.spectra_store
    if spectra_path is None:
        if conv_meta.get("spectra_path") and Path(conv_meta["spectra_path"]).exists():
            spectra_path = Path(conv_meta["spectra_path"])
        else:
            for cand_s in (
                conv_meta_dir / "spectra",
                conv_meta_dir / "spectra.npz",
                conv_meta_dir.parent / "spectra",
                conv_meta_dir.parent / "spectra.npz",
            ):
                if cand_s.exists():
                    spectra_path = cand_s
                    break
    if spectra_path is None:
        raise FileNotFoundError(f"Could not auto-detect PackedSpectra store for {bags_root}; pass --spectra-store")

    panel_meta_path: Path | None = args.panel_meta
    if panel_meta_path is None and conv_meta.get("panel_meta"):
        cand_pm = Path(conv_meta["panel_meta"])
        panel_meta_path = cand_pm if cand_pm.is_file() else _DATA_ROOT / cand_pm
    if panel_meta_path is not None and not panel_meta_path.is_file():
        raise FileNotFoundError(f"Declared panel metadata unavailable at {panel_meta_path}")
    bindings["panel_meta"] = inputs.bind(panel_meta_path)
    bindings["spectra"] = [
        inputs.bind(p)
        for p in (sorted(spectra_path.glob("*.npy")) if spectra_path.is_dir() else [spectra_path])
    ]
    panel_meta: dict[str, Any] = (
        json.loads(panel_meta_path.read_text(encoding="utf-8"))
        if (panel_meta_path is not None and panel_meta_path.is_file())
        else {}
    )

    policy_bags = None
    if args.compare_train_top_k:
        if conv_meta.get("top_k", 0) or conv_meta.get("drop_missed_truth", False):
            raise ValueError("Policy comparison requires full input slates including misses")
        source = args.policy_slate or conv_meta.get("slates")
        if not source:
            raise ValueError("--compare-train-top-k requires --policy-slate or converter meta.slates")
        slate_path = Path(source)
        if not slate_path.exists():
            slate_path = _DATA_ROOT / slate_path
        if slate_path.is_dir():
            slate_path = slate_path / "assembled_candidates.parquet"
        bindings["policy_slate"] = inputs.bind(slate_path)
        selector = _WT_ROOT / "scripts/v33/build_joint_bags_from_slates.py"
        functions = (select_topk_candidates, _bag_shuffle_seed)
        if any(Path(f.__code__.co_filename).resolve() != selector for f in functions):
            raise ValueError("Foreign training-policy selector")
        bindings["policy_selector"] = inputs.bind(selector)
        policy_bags, policy_metas = training_policy_bags(bags, metas, slate_path, int(args.compare_train_top_k))

    key_map = args.issued_keys
    if key_map is None and panel_meta_path is not None and panel_meta_path.parent.name == "eval_1012_v13cond":
        key_map = DEFAULT_V32_ROWS
    bindings["issued_keys"] = inputs.bind(key_map)
    key_rows = None if key_map is None else pl.read_parquet(key_map, columns=["uid", "metric_key", "smiles", "mk"])
    truth_keys = panel_meta.get("truth_key_by_uid", {})

    # Resolve output paths.
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = args.out_parquet if args.out_parquet is not None else (
        (args.out_dir / "oof_scores.parquet") if args.out_dir is not None else None
    )
    out_json = args.out_json if args.out_json is not None else (
        (args.out_dir / "panel_eval.json") if args.out_dir is not None else None
    )
    if out_parquet is None and out_json is None:
        raise ValueError("Specify --out-dir or at least one of --out-parquet / --out-json")

    ms, persistent = _panel_store(args.mol_store, conv_meta.get("mol_cache_root"), args.persistent_heavy_overlay)
    bindings["molecule_store"] = bind_molecule_rows(inputs, ms, bags, metas)
    bindings["scoring_mode"] = {
        "device": device.type,
        "bf16": use_bf16,
        "batch_size": int(args.batch_size),
        "swap_seed": int(args.seed) + 101,
        "swap_permutations": int(args.swap_n_perms),
        "persistent_heavy_overlay": persistent,
    }
    if persistent:
        bindings["heavy_overlay_recipe"] = inputs.bind(ms.root / "heavy_3cut_v1" / "recipe.json")
    spectra = load_packed_spectra(spectra_path)

    max_bag_cands = max(len(b.cand_mc_rows) for b in bags)
    model, ck_meta, train_ik14s = load_joint_checkpoint(
        Path(args.ckpt),
        device=device,
        prefer_ema=not bool(args.no_ema),
        eval_k_total=int(args.eval_k_total),
        max_bag_cands=max_bag_cands,
        verify_train_truths=args.train_truth_ik14_file,
    )

    if any(meta.get("precursor_physics") != model.joint_cfg.precursor_physics for meta in metas):
        raise ValueError("Panel precursor physics differs from checkpoint")

    t_inf0 = time.perf_counter()
    cleared_res: dict[str, Any] = {}
    df_full = run_joint_inference(
        model,
        bags,
        metas,
        ms,
        spectra,
        batch_size=int(args.batch_size),
        use_bf16=use_bf16,
        cleared_metrics=cleared_res,
        prefetch=prefetch,
    )
    inf_s = time.perf_counter() - t_inf0

    df_full = bind_issued_keys(df_full, key_rows, truth_keys)
    bindings["declared_training_exposure"] = declared_training_exposure(df_full, panel_meta, bags, metas, train_ik14s)

    # Build panel cells & family map.
    for name in ("panel_v1", "queries_parquet", "v13_replay"):
        source = Path(getattr(args, name))
        bindings[name] = inputs.bind(source if source.is_file() else None)
    cells = build_panel_cells(
        df_full,
        panel_meta,
        panel_v1_path=Path(args.panel_v1),
        queries_path=Path(args.queries_parquet),
        v13_path=Path(args.v13_replay),
    )
    # Single- vs multi-precursor split (max(scan_pmz) - min(scan_pmz) > 0.05 Da) from bag scans.
    df_uid_set = set(cells["all_1012"])
    single_pmz_uids: list[str] = []
    multi_pmz_uids: list[str] = []
    for bag, m in zip(bags, metas, strict=True):
        u = str(m["query_id"])
        if u not in df_uid_set:
            continue
        sids = np.asarray(bag.scan_ids, dtype=np.int64)
        if len(sids) > 1:
            pmzs = np.asarray(spectra.precursor_mz[sids], dtype=np.float64)
            is_multi = bool(float(np.max(pmzs) - np.min(pmzs)) > 0.05)
        else:
            is_multi = False
        (multi_pmz_uids if is_multi else single_pmz_uids).append(u)
    cells["single_pmz"] = single_pmz_uids
    cells["multi_pmz"] = multi_pmz_uids

    # Named v13-shared-candidate masked-C3 order cell (both v32 & v13 support truth)
    # and colleague's 66q "c3_lost_to_db_top1" arbitration cell.
    v13_shared_c3_uids: list[str] = []
    c3_lost_to_db_uids: list[str] = []
    if DEFAULT_REACH_ORDER.is_file():
        ro_df = pl.read_parquet(DEFAULT_REACH_ORDER)
        if {"uid", "masked_c3", "v32_post", "post_ship_oracle"}.issubset(set(ro_df.columns)):
            ro_sub = ro_df.filter(
                (pl.col("masked_c3") == True)  # noqa: E712
                & (pl.col("v32_post") == True)  # noqa: E712
                & (pl.col("post_ship_oracle") == True)  # noqa: E712
            )
            v13_shared_c3_uids = [str(u) for u in ro_sub["uid"].to_list() if str(u) in df_uid_set]
        if DEFAULT_V32_ROWS.is_file() and {"uid", "masked_c3", "v32_post", "v32_rank"}.issubset(set(ro_df.columns)):
            mc3_lost = set(
                ro_df.filter(
                    (pl.col("masked_c3") == True)  # noqa: E712
                    & (pl.col("v32_post") == True)  # noqa: E712
                    & (pl.col("v32_rank") > 1)
                )["uid"].to_list()
            )
            if mc3_lost:
                vr_df = pl.read_parquet(DEFAULT_V32_ROWS, columns=["uid", "score", "is_c3"])
                vr_top1 = (
                    vr_df.filter(pl.col("uid").is_in(list(mc3_lost)) & pl.col("score").is_not_null())
                    .sort(["uid", "score"], descending=[False, True])
                    .group_by("uid", maintain_order=True)
                    .first()
                )
                c3_lost_to_db_uids = [
                    str(u)
                    for u in vr_top1.filter(pl.col("is_c3") == 0)["uid"].to_list()
                    if str(u) in df_uid_set
                ]
    cells["v13_shared_c3_order"] = v13_shared_c3_uids
    cells["c3_lost_to_db_top1"] = c3_lost_to_db_uids
    uid_to_fam: dict[str, str] = {str(m["query_id"]): str(m.get("family_id", m["query_id"])) for m in metas}
    for u, f in (panel_meta.get("uid_to_family") or {}).items():
        uid_to_fam[str(u)] = str(f)

    uids_all = cells["all_1012"]
    df_eval = df_full
    anchor_label = "ll_fwd"
    anchor_col = "ll_fwd"
    if args.anchor_parquet is not None:
        bindings["anchor"] = inputs.bind(Path(args.anchor_parquet))
        df_eval, anchor_label = _load_anchor_scores(Path(args.anchor_parquet), df_eval, args.anchor_score_col)
        anchor_col = "anchor_score"

    metrics_by_arm: dict[str, dict[str, dict[str, float]]] = {
        "ll_total": compute_query_metrics(df_eval, "ll_total", uids_all),
        "ll_phys": compute_query_metrics(df_eval, "ll_phys", uids_all),
        "ll_fwd": compute_query_metrics(df_eval, "ll_fwd", uids_all),
    }
    if anchor_col == "anchor_score":
        metrics_by_arm["anchor"] = compute_query_metrics(df_eval, "anchor_score", uids_all)
        base_m = metrics_by_arm["anchor"]
    else:
        base_m = metrics_by_arm["ll_fwd"]

    outcomes = {name: metrics["rr"] for name, metrics in metrics_by_arm.items()}
    outcomes["anchor"] = base_m["rr"]
    outcomes["cleared_ll_total"] = compute_query_metrics(df_eval, "cleared_ll_total", uids_all)["rr"]
    outcomes["cleared_ll_phys"] = (
        outcomes["ll_phys"] if df_eval["ll_phys"].equals(df_eval["cleared_ll_phys"])
        else compute_query_metrics(df_eval, "cleared_ll_phys", uids_all)["rr"]
    )
    policy_report = None
    if policy_bags is not None:
        start = time.perf_counter()
        df_policy = run_joint_inference(
            model, policy_bags, policy_metas, ms, spectra, batch_size=int(args.batch_size), use_bf16=use_bf16,
            prefetch=prefetch,
        )
        policy_s = time.perf_counter() - start
        df_policy = bind_issued_keys(df_policy, key_rows, truth_keys)
        policy_report = compare_training_policy(
            df_full, df_policy, cells, uid_to_fam, metrics_by_arm, n_boot=int(args.n_boot), seed=int(args.seed),
            outcomes=outcomes,
        )
        policy_report.update(top_k=int(args.compare_train_top_k), source=str(slate_path), inference_s=round(policy_s, 2))
        del policy_bags, policy_metas, df_policy

    def _summarize_sf(m: Mapping[str, dict[str, float]], ulist: Sequence[str]) -> dict[str, Any]:
        wins = [m["sf_win"][u] for u in ulist if u in m["sf_win"]]
        margs = [m["sf_margin"][u] for u in ulist if u in m["sf_margin"]]
        return {
            "n_sf": len(wins),
            "sf_truth_wins_rate": round(float(np.mean(wins)), 4) if wins else 0.0,
            "sf_median_margin": round(float(np.median(margs)), 4) if margs else 0.0,
        }

    arms_report: dict[str, Any] = {}
    for arm_name in ("ll_total", "ll_phys", "ll_fwd"):
        am = metrics_by_arm[arm_name]
        cell_stats: dict[str, Any] = {}
        for cname in REPORT_CELLS:
            c_uids = cells.get(cname, [])
            cell_stats[cname] = {
                "mrr25": paired_family_bootstrap(
                    base_m["rr"], am["rr"], c_uids, uid_to_fam, n_boot=int(args.n_boot), seed=int(args.seed)
                ),
                "hit1": paired_family_bootstrap(
                    base_m["h1"], am["h1"], c_uids, uid_to_fam, n_boot=int(args.n_boot), seed=int(args.seed) + 1
                ),
                "sf_summary": _summarize_sf(am, c_uids),
            }
        bcm_v13 = paired_family_bootstrap_bcm(
            base_m["rr"],
            am["rr"],
            cells["v13_C1C2"],
            cells["v13_C3"],
            uid_to_fam,
            w_c1c2=0.85,
            w_c3=0.15,
            n_boot=int(args.n_boot),
            seed=int(args.seed) + 2,
        )
        bcm_exact = paired_family_bootstrap_bcm(
            base_m["rr"],
            am["rr"],
            cells["v13_C1C2"],
            cells["c3"],
            uid_to_fam,
            w_c1c2=0.85,
            w_c3=0.15,
            n_boot=int(args.n_boot),
            seed=int(args.seed) + 3,
        )
        arms_report[arm_name] = {
            "BoardClassMix_v13cond": bcm_v13,
            "BoardClassMix_exact": bcm_exact,
            "cells": cell_stats,
        }

    # Explicit headline section highlighting BoardClassMix_v13cond, BoardClassMix_exact, v13_C2(zp) (from ll_phys alone!),
    # and all 7 Rule-1 cells + cho_only + overall_915q.
    if model.pairformer.cfg.context_mode == "context_in_trunk":
        cleared_rr = outcomes["cleared_ll_phys"]
        zp = {
            label: paired_family_bootstrap(
                base_m["rr"], cleared_rr, cells[cell], uid_to_fam, n_boot=int(args.n_boot), seed=int(args.seed)
            )
            for label, cell in (("all", "v13_C2"), ("sf", "v13_C2_sf"), ("sf_no_c1", "v13_C2_sf_no_c1"))
        }
    else:
        zp = {
            "all": arms_report["ll_phys"]["cells"]["v13_C2"]["mrr25"],
            "sf": arms_report["ll_phys"]["cells"]["v13_C2_sf"]["mrr25"],
            "sf_no_c1": arms_report["ll_phys"]["cells"]["v13_C2_sf_no_c1"]["mrr25"],
        }
    headline = {
        "BoardClassMix_v13cond": arms_report["ll_total"]["BoardClassMix_v13cond"],
        "BoardClassMix_exact": arms_report["ll_total"]["BoardClassMix_exact"],
        "BoardClassMix_v13cond_ll_phys": arms_report["ll_phys"]["BoardClassMix_v13cond"],
        "BoardClassMix_exact_ll_phys": arms_report["ll_phys"]["BoardClassMix_exact"],
        "v13_C2_zp": zp,
        "rule1_cells_ll_total": {c: arms_report["ll_total"]["cells"][c]["mrr25"] for c in RULE1_CELLS},
        "rule1_cells_ll_phys": {c: arms_report["ll_phys"]["cells"][c]["mrr25"] for c in RULE1_CELLS},
        "cho_only": arms_report["ll_total"]["cells"]["cho_only"]["mrr25"],
        "overall_915q": arms_report["ll_total"]["cells"]["overall_915q"]["mrr25"],
    }

    per_route_c3 = compute_per_route_c3_truth_mrr(df_eval, metrics_by_arm, c3_uids=cells.get("v13_C3") or cells.get("c3"))

    # C1-only template ablation: re-score v13_C1 bags with templates zeroed so template-driven C1 lift is isolated.
    c1_uid_set = set(cells.get("v13_C1", []))
    c1_template_ablation: dict[str, Any] = {"n_c1": len(c1_uid_set)}
    if c1_uid_set:
        c1_bags_notpl: list[JointBagSpec] = []
        c1_metas_notpl: list[dict[str, Any]] = []
        for bag, m in zip(bags, metas, strict=True):
            if str(m["query_id"]) in c1_uid_set:
                c1_bags_notpl.append(replace(bag, templates=None))
                c1_metas_notpl.append(m)
        if c1_bags_notpl:
            df_c1_notpl = run_joint_inference(
                model,
                c1_bags_notpl,
                c1_metas_notpl,
                ms,
                spectra,
                batch_size=int(args.batch_size),
                use_bf16=use_bf16,
                prefetch=prefetch,
            )
            df_c1_notpl = bind_issued_keys(df_c1_notpl, key_rows, truth_keys)
            c1_u_list = [str(m["query_id"]) for m in c1_metas_notpl]
            for arm_k in ("ll_total", "ll_phys"):
                m_notpl = compute_query_metrics(df_c1_notpl, arm_k, c1_u_list)
                c1_template_ablation[arm_k] = paired_family_bootstrap(
                    m_notpl["rr"],
                    metrics_by_arm[arm_k]["rr"],
                    c1_u_list,
                    uid_to_fam,
                    n_boot=int(args.n_boot),
                    seed=int(args.seed) + 77,
                )

    # Stream-B DB-prior swap diagnostic on colleague's 66 c3_lost_to_db_top1 queries:
    # swap DB-prior ctx_feat columns (non-route/non-c1 DB priors) between the top-ll_total DB rival
    # and the generated truth, verifying whether the score gap tracks spectral fit vs DB prior.
    c3_db_uid_set = set(cells.get("c3_lost_to_db_top1", []))
    c3_db_prior_swap: dict[str, Any] = {"n_cell": len(c3_db_uid_set), "n_tested": 0}
    if c3_db_uid_set:
        orig_scores_by_q: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for (q_raw,), g in df_full.filter(pl.col("qid").is_in(list(c3_db_uid_set))).group_by("qid", maintain_order=False):
            orig_scores_by_q[str(q_raw)] = (
                g["ll_total"].to_numpy().astype(np.float64),
                g["ll_phys"].to_numpy().astype(np.float64),
            )
        swap_bags: list[JointBagSpec] = []
        swap_metas: list[dict[str, Any]] = []
        swap_pairs: list[tuple[str, int, int, float, float, float]] = []
        pf_cfg_m = model.pairformer.cfg
        prior_cols = sorted(
            {
                *CATALOGUE_PRIORS,
                int(pf_cfg_m.np_likeness_col_idx),
                *(int(c) for c in pf_cfg_m.prior_clear_col_indices),
            }
        )
        for bag, m in zip(bags, metas, strict=True):
            u = str(m["query_id"])
            if u not in c3_db_uid_set or bag.target is None or int(bag.target) < 0 or bag.ctx_feat is None:
                continue
            sc_pair = orig_scores_by_q.get(u)
            if sc_pair is None or len(sc_pair[0]) != len(bag.cand_mc_rows):
                continue
            ll_tot_q, ll_phy_q = sc_pair
            t_i = int(bag.target)
            is_g = np.asarray(bag.is_gen, dtype=np.bool_) if bag.is_gen is not None else np.zeros(len(bag.cand_mc_rows), dtype=np.bool_)
            db_idx = np.flatnonzero(~is_g)
            if db_idx.size == 0 or t_i >= len(bag.cand_mc_rows):
                continue
            db_top = int(db_idx[int(np.argmax(ll_tot_q[db_idx]))])
            if db_top == t_i:
                continue
            ctx_sw = np.array(bag.ctx_feat, copy=True)
            valid_pcols = [c for c in prior_cols if 0 <= c < ctx_sw.shape[1]]
            if not valid_pcols:
                continue
            tmp_t = ctx_sw[t_i, valid_pcols].copy()
            ctx_sw[t_i, valid_pcols] = ctx_sw[db_top, valid_pcols]
            ctx_sw[db_top, valid_pcols] = tmp_t
            swap_bags.append(replace(bag, ctx_feat=ctx_sw))
            swap_metas.append(m)
            swap_pairs.append(
                (
                    u,
                    t_i,
                    db_top,
                    float(ll_phy_q[t_i] - ll_phy_q[db_top]),
                    float(ll_tot_q[t_i] - ll_tot_q[db_top]),
                    float(ll_phy_q[t_i]),
                )
            )
        if swap_bags:
            df_sw = run_joint_inference(
                model,
                swap_bags,
                swap_metas,
                ms,
                spectra,
                batch_size=int(args.batch_size),
                use_bf16=use_bf16,
                prefetch=prefetch,
            )
            sw_by_q: dict[str, np.ndarray] = {}
            for (q_raw,), g in df_sw.group_by("qid", maintain_order=False):
                sw_by_q[str(q_raw)] = g["ll_total"].to_numpy().astype(np.float64)
            orig_wins, sw_wins, phys_wins, d_gaps, phys_better_orig_win, phys_better_sw_win = [], [], [], [], [], []
            for u, t_i, db_top, d_phys, d_orig, _ in swap_pairs:
                sw_tot = sw_by_q.get(u)
                if sw_tot is None or max(t_i, db_top) >= len(sw_tot):
                    continue
                d_sw = float(sw_tot[t_i] - sw_tot[db_top])
                orig_wins.append(1.0 if d_orig > 0.0 else 0.0)
                sw_wins.append(1.0 if d_sw > 0.0 else 0.0)
                phys_wins.append(1.0 if d_phys > 0.0 else 0.0)
                d_gaps.append(d_sw - d_orig)
                if d_phys > 0.0:
                    phys_better_orig_win.append(1.0 if d_orig > 0.0 else 0.0)
                    phys_better_sw_win.append(1.0 if d_sw > 0.0 else 0.0)
            c3_db_prior_swap.update(
                {
                    "n_tested": len(orig_wins),
                    "prior_cols_swapped": prior_cols,
                    "frac_truth_better_ll_phys": round(float(np.mean(phys_wins)), 4) if phys_wins else 0.0,
                    "orig_truth_beats_db_rate": round(float(np.mean(orig_wins)), 4) if orig_wins else 0.0,
                    "swapped_truth_beats_db_rate": round(float(np.mean(sw_wins)), 4) if sw_wins else 0.0,
                    "mean_delta_gap_on_swap": round(float(np.mean(d_gaps)), 4) if d_gaps else 0.0,
                    "when_phys_favors_truth_n": len(phys_better_orig_win),
                    "when_phys_favors_truth_orig_win_rate": round(float(np.mean(phys_better_orig_win)), 4) if phys_better_orig_win else 0.0,
                    "when_phys_favors_truth_swapped_win_rate": round(float(np.mean(phys_better_sw_win)), 4) if phys_better_sw_win else 0.0,
                }
            )

    # Built-in joint validation gates (ALWAYS executed — never skipped; fails closed on failure or vacuity!).
    gate_bags = bags[: int(args.gate_max_bags)] if int(args.gate_max_bags) > 0 else bags
    offsets = np.cumsum([len(b.cand_mc_rows) for b in gate_bags])
    score_ov = np.split(df_full["cleared_ll_phys"].to_numpy()[: offsets[-1]], offsets[:-1])
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        swap_res = audit_joint_same_formula_swap(
            model,
            gate_bags,
            ms,
            spectra,
            max_auroc=float(args.swap_max_auroc),
            n_perms=int(args.swap_n_perms),
            seed=int(args.seed) + 101,
            batch_size=max(1, int(args.batch_size)),
            prefetch=prefetch,
        )
    swap_phys_res = dict(swap_res["ll_phys"]) if isinstance(swap_res.get("ll_phys"), Mapping) else swap_res
    swap_total_res = dict(swap_res["ll_total"]) if isinstance(swap_res.get("ll_total"), Mapping) else swap_res
    rival_res = audit_train_truth_rival_bias(
        model,
        gate_bags,
        ms,
        spectra,
        train_ik14s,
        max_bias_nats=float(args.rival_bias_max_nats),
        batch_size=max(1, int(args.batch_size)),
        score_override=score_ov,
    )

    # Strict non-vacuous + pass verification across ALL 3 gates (including both ll_phys & ll_total swap)!
    cleared_ok = all(
        (int(cleared_res[k]["n_scored"]) > 0 and math.isfinite(float(cleared_res[k]["mrr25"])))
        for k in ("full_total", "cleared_prior_total", "stream_a_phys", "forward_live")
    )
    swap_non_vacuous = (
        int(swap_res.get("n_matched_bags", 0)) > 0
        and int(swap_res.get("n_pairs", 0)) > 0
        and swap_res.get("status") != "vacuous"
    )
    swap_phys_ok = swap_non_vacuous and bool(swap_phys_res.get("passed", False))
    swap_total_ok = swap_non_vacuous and bool(swap_total_res.get("passed", False))
    rival_non_vacuous = (
        len(train_ik14s) > 0
        and rival_res.get("status") != "vacuous"
        and int(rival_res.get("n_compared_bags", 0)) > 0
        and int(rival_res.get("n_seen_rivals", 0)) > 0
        and int(rival_res.get("n_unseen_rivals", 0)) > 0
    )
    rival_ok = bool(rival_res.get("passed", False)) and rival_non_vacuous

    gate_checks = {
        "cleared_prior_non_vacuous": bool(cleared_ok),
        "swap_non_vacuous": bool(swap_non_vacuous),
        "swap_ll_phys_passed": bool(swap_phys_ok),
        "swap_ll_total_passed": bool(swap_total_ok),
        "train_truth_rival_bias_non_vacuous": bool(rival_non_vacuous),
        "train_truth_rival_bias_passed": bool(rival_ok),
    }
    failed_gates = [name for name, ok in gate_checks.items() if not ok]
    all_gates_passed = len(failed_gates) == 0

    validation_gates: dict[str, Any] = {
        "all_gates_passed": bool(all_gates_passed),
        "gate_checks": gate_checks,
        "failed_gates": failed_gates,
        "n_gate_bags": len(gate_bags),
        "n_train_truth_ik14s": len(train_ik14s),
        "cleared_prior_eval": cleared_res,
        "joint_same_formula_swap": swap_res,
        "joint_same_formula_swap_ll_phys": swap_phys_res,
        "joint_same_formula_swap_ll_total": swap_total_res,
        "train_truth_rival_bias": rival_res,
    }

    report: dict[str, Any] = {
        "checkpoint": ck_meta,
        "declared_training_exposure": bindings["declared_training_exposure"],
        "scoring_mode": bindings["scoring_mode"],
        "bags_path": str(bags_root),
        "spectra_path": str(spectra_path),
        "panel_meta_path": str(panel_meta_path) if panel_meta_path is not None else None,
        "anchor": anchor_label,
        "issued_keys": str(key_map) if key_map is not None else "source metric_key",
        "training_policy": policy_report,
        "oof_parquet": str(out_parquet.resolve()) if out_parquet is not None else None,
        "diagnostic_only": True,
        "n_bags": len(bags),
        "n_rows": int(df_full.height),
        "all_gates_passed": bool(all_gates_passed),
        "cell_counts": {k: len(v) for k, v in cells.items()},
        "headline": headline,
        "arms": arms_report,
        "per_route_c3_truth_mrr": per_route_c3,
        "c1_template_ablation": c1_template_ablation,
        "c3_db_prior_swap_66": c3_db_prior_swap,
        "validation_gates": validation_gates,
        "host_packing": {
            "persistent_heavy_overlay": persistent,
            "prefetch": asdict(prefetch) if prefetch else None,
        },
        "timing": {
            "inference_s": round(inf_s, 2),
            "total_wall_s": round(time.perf_counter() - t0, 2),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
        },
    }

    publish_diagnostics(
        df_full, report, out_parquet, out_json, inputs, bindings, cells=cells, outcomes=outcomes
    )

    print(
        f"[eval_joint_v33_panel] DONE in {report['timing']['total_wall_s']}s | "
        f"BCM_v13cond={headline['BoardClassMix_v13cond']['bcm_model']:.4f} "
        f"(d={headline['BoardClassMix_v13cond']['delta']:+.4f}) | "
        f"BCM_exact={headline['BoardClassMix_exact']['bcm_model']:.4f} | "
        f"v13_C2(zp)={headline['v13_C2_zp']['all']['mean_model']:.4f} | "
        f"diagnostic_only=True | all_gates_passed={all_gates_passed} (failed={failed_gates}) | "
        f"out={out_json or out_parquet}",
        flush=True,
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = evaluate_joint_panel(args)
    if (not bool(report.get("all_gates_passed", False))) and (not bool(args.allow_failed_gates)):
        failed = report.get("validation_gates", {}).get("failed_gates", [])
        print(
            f"[eval_joint_v33_panel] FAIL-CLOSED: validation gate(s) failed or vacuous: {failed}. "
            f"Pass --allow-failed-gates to override.",
            file=sys.stderr,
            flush=True,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
