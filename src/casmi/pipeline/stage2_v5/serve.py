"""Portable Kaggle-safe Stage2-v5.2 serving seam and configurable engine registry (`active-v7`).

Guarantees:
  1. Runtime assertion banning disallowed `pc_sids` features (Kaggle DB parity + SID audit).
  2. Exact `SpreadFloors` + `FeatureSpec` + LightGBM `.txt` model serialization and scoring.
  3. Configurable `EngineRegistry` (`engines.json`) with SHA-256 verification so E2E v10.1,
     Forward-v4.5-hybrid-dag, and TreeCross-v7b slot in cleanly with zero code changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi import receipt
from casmi.stage2_v5.features import (
    ARMS,
    GRAPH_PREFIX,
    FeatureSpec,
    PanelFeatureCache,
    SpreadFloors,
    build_features,
    drop_writer_features,
)

if TYPE_CHECKING:
    from casmi.isoformer.fp_sidecar import FpSidecar

STAGE2_FORMAT = "casmi-stage2-v52-serving-v1"
REGISTRY_FORMAT = "casmi-active-v7-engines-v1"
DISALLOWED_FEATURES = ("pc_sids", "cap_pc_sids", "cap_sid_qgap", "cap_sid_fgap")
REQUIRED_ENGINES = (
    "writer_v5",
    "writer_v4",
    "core_decorator",
    "verifier_omni",
    "e2e",
    "e2e_backbone",
    "forward",
    "treecross",
)


def validate_kaggle_safe_spec(spec: FeatureSpec) -> None:
    """Enforce zero `pc_sids` / disallowed-feature contract at export AND inference time."""
    if spec.arm not in ARMS:
        raise ValueError(f"unknown Stage2-v5 arm: {spec.arm}")
    bad = [f for f in spec.names if "sid" in f.lower() or any(tok in f for tok in DISALLOWED_FEATURES)]
    if bad:
        raise ValueError(f"Stage2-v5.2 Kaggle serving bans pc_sids features, found: {bad}")
    if len(spec.names) != len(spec.monotone):
        raise ValueError("FeatureSpec names/monotone length mismatch")


def _validate_feature_extension(spec: FeatureSpec, extension: str) -> None:
    from casmi.stage2_v5 import clean_writer_features
    from casmi.stage2_v5.union_features import FEATURE_VERSION, UNION_FEATURE_NAMES, UNION_MONOTONE

    suffixes = {
        FEATURE_VERSION: (UNION_FEATURE_NAMES, UNION_MONOTONE),
        clean_writer_features.FEATURE_VERSION: (clean_writer_features.FEATURE_NAMES, clean_writer_features.MONOTONE),
    }
    names, monotone = suffixes.get(extension, ((), ()))
    if not names or spec.names[-len(names):] != names or spec.monotone[-len(names):] != monotone:
        raise ValueError("unknown or inconsistent Stage2 feature extension")


def export_stage2_bundle(
    out_dir: Path,
    booster: lgb.Booster,
    spec: FeatureSpec,
    floors: SpreadFloors,
    *,
    tag: str,
    metrics: dict | None = None,
    inputs: dict[str, Path] | None = None,
    feature_extension: str | None = None,
) -> Path:
    """Export a self-contained, SHA-256-sealed Kaggle-safe Stage2-v5.2 ranker artifact."""
    validate_kaggle_safe_spec(spec)
    if feature_extension is not None:
        _validate_feature_extension(spec, feature_extension)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.txt"
    booster.save_model(str(model_path))
    manifest_path = out_dir / "stage2_v5.json"
    payload = {
        "format": STAGE2_FORMAT,
        "tag": tag,
        "model": model_path.name,
        "model_digest": receipt.file_digest(model_path),
        "spec": {
            "names": list(spec.names),
            "monotone": list(spec.monotone),
            "arm": spec.arm,
            "include_s1": bool(spec.include_s1),
            "include_shelf_flag": bool(spec.include_shelf_flag),
            "swap_clean": bool(spec.swap_clean),
        },
        "spread_floors": {
            "cols": list(floors.cols),
            "floors": [float(v) for v in np.asarray(floors.floors, dtype=np.float64)],
        },
        "metrics": metrics or {},
    }
    if inputs:
        payload["inputs"] = {k: receipt.file_digest(p) for k, p in inputs.items() if p.is_file()}
    if feature_extension is not None:
        payload["feature_extension"] = feature_extension
    receipt.write(manifest_path, payload)
    return manifest_path


class Stage2V5Ranker:
    """Drop-in Kaggle-safe Stage2-v5.2 LightGBM ranker with exact `SpreadFloors` binding."""

    def __init__(self, bundle_dir: Path):
        self.bundle_dir = Path(bundle_dir)
        manifest = json.loads((self.bundle_dir / "stage2_v5.json").read_text())
        if manifest.get("format") != STAGE2_FORMAT:
            raise ValueError(f"unsupported Stage2-v5 bundle format: {manifest.get('format')}")
        model_path = self.bundle_dir / manifest["model"]
        if receipt.file_digest(model_path) != manifest["model_digest"]:
            raise ValueError("Stage2-v5 LightGBM model digest mismatch")
        sp = manifest["spec"]
        self.spec = FeatureSpec(
            names=tuple(sp["names"]),
            monotone=tuple(int(x) for x in sp["monotone"]),
            arm=str(sp["arm"]),
            include_s1=bool(sp["include_s1"]),
            include_shelf_flag=bool(sp["include_shelf_flag"]),
            swap_clean=bool(sp.get("swap_clean", False)),
        )
        validate_kaggle_safe_spec(self.spec)
        self.feature_extension = manifest.get("feature_extension")
        if self.feature_extension is not None:
            _validate_feature_extension(self.spec, self.feature_extension)
        sf = manifest["spread_floors"]
        self.floors = SpreadFloors(
            cols=tuple(str(c) for c in sf["cols"]),
            floors=np.asarray(sf["floors"], dtype=np.float64),
        )
        self.tag = str(manifest.get("tag", "stage2-v5.2"))
        self.booster = lgb.Booster(model_file=str(model_path))
        if tuple(self.booster.feature_name()) != self.spec.names:
            raise ValueError("LightGBM booster feature names differ from signed FeatureSpec")

    @property
    def uses_graph(self) -> bool:
        return any(name.startswith(GRAPH_PREFIX) for name in self.spec.names)

    def score_frame(
        self, rows: pl.DataFrame, queries: pl.DataFrame, *,
        mask_writer: bool = False, fp_sidecar: FpSidecar | None = None,
    ) -> np.ndarray:
        """Build exact Stage2-v5.2 features using bound `SpreadFloors` and predict ranker scores.

        Safe against unsorted `rows` or unsorted `queries`: sorts stably by `qid` internally and restores
        predictions to the caller's exact input row order.
        """
        if rows.is_empty():
            return np.empty(0, dtype=np.float64)
        q_sorted = queries.sort("qid")
        sort_keys = ["qid", "ik14"] if self.uses_graph or self.feature_extension is not None else ["qid"]
        indexed = rows.with_row_index("__orig_idx__").sort(*sort_keys, maintain_order=True)
        orig_idx = indexed["__orig_idx__"].to_numpy()
        r_sorted = indexed.drop("__orig_idx__")
        if self.uses_graph:
            if fp_sidecar is None:
                raise ValueError("Stage2 structural consensus requires a packed fingerprint sidecar")
            from casmi.stage2_v5.consensus_panel import attach_consensus

            r_sorted = attach_consensus(
                r_sorted, sidecar=fp_sidecar, swap_clean=self.spec.swap_clean, mask_writer=mask_writer,
            )
        cache = PanelFeatureCache.from_panel(r_sorted, q_sorted)
        X, built_spec = build_features(
            r_sorted,
            q_sorted,
            self.floors,
            arm=self.spec.arm,
            include_s1=self.spec.include_s1,
            include_shelf_flag=self.spec.include_shelf_flag,
            swap_clean=self.spec.swap_clean,
            cache=cache,
        )
        if self.feature_extension is not None:
            from casmi.stage2_v5 import clean_writer_features
            from casmi.stage2_v5.union_features import augment_features

            transform = (
                clean_writer_features.clean_features
                if self.feature_extension == clean_writer_features.FEATURE_VERSION else augment_features
            )
            X, built_spec = transform(r_sorted, X, built_spec)
        if built_spec.names != self.spec.names:
            raise ValueError("runtime Stage2-v5 feature list differs from signed model contract")
        if mask_writer:
            X = drop_writer_features(X, self.spec)
        preds_sorted = np.asarray(self.booster.predict(X), dtype=np.float64)
        out = np.empty(len(preds_sorted), dtype=np.float64)
        out[orig_idx] = preds_sorted
        return out


def _safe_relpath(bundle_dir: Path, rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"unsafe bundle relative path: {rel}")
    resolved = (bundle_dir / p).resolve()
    root = bundle_dir.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"bundle path escapes root: {rel}")
    return resolved


def build_engine_registry(
    engines: dict[str, dict],
    *,
    stage2_bundle: Path | None = None,
    c3_placement: Path | None = None,
    c3_pool: str = "equal_48",
    c3_width: int = 48,
) -> dict:
    """Build a SHA-256-verified configurable multi-engine pointer manifest (`engines.json`).

    Each entry in `engines` maps role -> `{"path": Path | str, "version": str, "precision": str, "notes": str}`.
    Allows hot-swapping E2E v10.1, Forward-v4.5-hybrid-dag, or TreeCross-v7b via CLI with zero code edits.
    """
    missing = [k for k in REQUIRED_ENGINES if k not in engines]
    if missing:
        raise ValueError(f"active-v7 engine registry missing required roles: {missing}")
    entries: dict[str, dict] = {}
    for role, cfg in engines.items():
        p = Path(cfg["path"])
        if not p.is_file():
            raise FileNotFoundError(f"engine checkpoint for role={role} does not exist: {p}")
        rel = str(cfg.get("bundle_relpath", f"engines/{role}/{p.name}"))
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError(f"unsafe bundle_relpath for {role}: {rel}")
        dig = receipt.file_digest(p)
        entries[role] = {
            "version": str(cfg["version"]),
            "precision": str(cfg.get("precision", "fp32")),
            "bundle_relpath": rel,
            "bytes": dig["bytes"],
            "sha256": dig["sha256"],
            "hot_swappable": bool(cfg.get("hot_swappable", True)),
            "notes": str(cfg.get("notes", "")),
        }
    out = {
        "format": REGISTRY_FORMAT,
        "c3": {
            "pool": c3_pool,
            "width": int(c3_width),
            "placement": receipt.file_digest(c3_placement) if c3_placement and c3_placement.is_file() else None,
        },
        "stage2_v5": receipt.file_digest(stage2_bundle / "stage2_v5.json")
        if stage2_bundle and (stage2_bundle / "stage2_v5.json").is_file()
        else None,
        "engines": entries,
        "total_engine_bytes": sum(e["bytes"] for e in entries.values()),
        "total_engine_mib": round(sum(e["bytes"] for e in entries.values()) / 2**20, 2),
    }
    return out


def verify_engine_registry(bundle_dir: Path, registry_path: Path | None = None) -> dict:
    """Verify every engine checkpoint & optional placement/Stage2 manifest inside a staged active-v7 bundle."""
    rpath = registry_path or (bundle_dir / "engines.json")
    reg = json.loads(rpath.read_text())
    if reg.get("format") != REGISTRY_FORMAT:
        raise ValueError(f"unsupported engine registry format: {reg.get('format')}")
    engines = reg.get("engines", {})
    missing = [k for k in REQUIRED_ENGINES if k not in engines]
    if missing:
        raise ValueError(f"engine registry missing required roles: {missing}")
    for role, info in engines.items():
        staged = _safe_relpath(bundle_dir, info["bundle_relpath"])
        if not staged.is_file():
            raise FileNotFoundError(f"staged engine file missing for {role}: {staged}")
        dig = receipt.file_digest(staged)
        if dig["sha256"] != info["sha256"] or dig["bytes"] != info["bytes"]:
            raise ValueError(f"staged engine digest mismatch for {role}: {staged}")
    c3_dig = reg.get("c3", {}).get("placement")
    if c3_dig is not None:
        pm = bundle_dir / "placement-v7/model.json"
        if not pm.is_file() or receipt.file_digest(pm) != c3_dig:
            raise ValueError("staged placement-v7/model.json digest mismatch against engines.json")
    s2_dig = reg.get("stage2_v5")
    if s2_dig is not None:
        sm = bundle_dir / "stage2_v5/stage2_v5.json"
        if not sm.is_file() or receipt.file_digest(sm) != s2_dig:
            raise ValueError("staged stage2_v5/stage2_v5.json digest mismatch against engines.json")
    return reg
