"""Portable Kaggle-safe Stage2-v5.2 serving seam and configurable engine registry (`active-v7`).

Guarantees:
  1. Runtime assertion banning disallowed `pc_sids` features (Kaggle DB parity + SID audit).
  2. Exact `SpreadFloors` + `FeatureSpec` + LightGBM `.txt` model serialization and scoring.
  3. Configurable `EngineRegistry` (`engines.json`) with SHA-256 verification so E2E v10.1,
     Forward-v4.5-hybrid-dag, and TreeCross-v7b slot in cleanly with zero code changes.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi import receipt
from scripts.stage2_v5.features import (
    ARMS,
    FeatureSpec,
    PanelFeatureCache,
    SpreadFloors,
    build_features,
    drop_writer_features,
)

STAGE2_FORMAT = "casmi-stage2-v52-serving-v1"
REGISTRY_FORMAT = "casmi-active-v7-engines-v1"
DISALLOWED_FEATURES = ("pc_sids", "cap_pc_sids", "cap_sid_qgap", "cap_sid_fgap")
REQUIRED_ENGINES = ("writer_v5", "writer_v4", "core_decorator", "verifier_omni", "e2e", "forward", "treecross")


def validate_kaggle_safe_spec(spec: FeatureSpec) -> None:
    """Enforce zero `pc_sids` / disallowed-feature contract at export AND inference time."""
    if spec.arm not in ARMS:
        raise ValueError(f"unknown Stage2-v5 arm: {spec.arm}")
    bad = [f for f in spec.names if any(tok in f for tok in DISALLOWED_FEATURES)]
    if bad:
        raise ValueError(f"Stage2-v5.2 Kaggle serving bans pc_sids features, found: {bad}")
    if len(spec.names) != len(spec.monotone):
        raise ValueError("FeatureSpec names/monotone length mismatch")


def export_stage2_bundle(
    out_dir: Path,
    booster: lgb.Booster,
    spec: FeatureSpec,
    floors: SpreadFloors,
    *,
    tag: str,
    metrics: dict | None = None,
    inputs: dict[str, Path] | None = None,
) -> Path:
    """Export a self-contained, SHA-256-sealed Kaggle-safe Stage2-v5.2 ranker artifact."""
    validate_kaggle_safe_spec(spec)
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
        sf = manifest["spread_floors"]
        self.floors = SpreadFloors(
            cols=tuple(str(c) for c in sf["cols"]),
            floors=np.asarray(sf["floors"], dtype=np.float64),
        )
        self.tag = str(manifest.get("tag", "stage2-v5.2"))
        self.booster = lgb.Booster(model_file=str(model_path))
        if tuple(self.booster.feature_name()) != self.spec.names:
            raise ValueError("LightGBM booster feature names differ from signed FeatureSpec")

    def score_frame(self, rows: pl.DataFrame, queries: pl.DataFrame, *, mask_writer: bool = False) -> np.ndarray:
        """Build exact Stage2-v5.2 features using bound `SpreadFloors` and predict ranker scores."""
        cache = PanelFeatureCache.from_panel(rows, queries)
        X, built_spec = build_features(
            rows,
            queries,
            self.floors,
            arm=self.spec.arm,
            include_s1=self.spec.include_s1,
            include_shelf_flag=self.spec.include_shelf_flag,
            swap_clean=self.spec.swap_clean,
            cache=cache,
        )
        if built_spec.names != self.spec.names:
            raise ValueError("runtime Stage2-v5 feature list differs from signed model contract")
        if mask_writer:
            X = drop_writer_features(X, self.spec)
        return np.asarray(self.booster.predict(X), dtype=np.float64)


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
        dig = receipt.file_digest(p)
        entries[role] = {
            "version": str(cfg["version"]),
            "precision": str(cfg.get("precision", "fp32")),
            "source_path": str(p),
            "bundle_relpath": str(cfg.get("bundle_relpath", f"engines/{role}/{p.name}")),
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
    """Verify every engine checkpoint inside a staged active-v7 bundle matches its signed SHA-256."""
    rpath = registry_path or (bundle_dir / "engines.json")
    reg = json.loads(rpath.read_text())
    if reg.get("format") != REGISTRY_FORMAT:
        raise ValueError(f"unsupported engine registry format: {reg.get('format')}")
    for role, info in reg["engines"].items():
        staged = bundle_dir / info["bundle_relpath"]
        if not staged.is_file():
            raise FileNotFoundError(f"staged engine file missing for {role}: {staged}")
        dig = receipt.file_digest(staged)
        if dig["sha256"] != info["sha256"] or dig["bytes"] != info["bytes"]:
            raise ValueError(f"staged engine digest mismatch for {role}: {staged}")
    return reg
