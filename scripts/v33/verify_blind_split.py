"""Bind the Arm A training path to the predeclared split before loading validation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from scripts.v33.blind_split import BAGS, FORWARD, _sha

# Recorded at split creation. Recomputing this from the local manifest alone
# would silently accept a regenerated split after inspecting its outcomes.
ARM_A_SHA256 = "6a15a883cf4d652ff1e5e6a7f0548df181304e6f7634121ee1271ac7aee2a368"
TRAIN = BAGS / "pretrain_25k_fold1_only/train"
SPECTRA = BAGS / "pretrain_25k/spectra"
TRUTHS = BAGS / "foldA_pretrain_truth_ik14.txt"


def _matches(path: Path, suffix: Path) -> bool:
    return path.parts[-len(suffix.parts) :] == suffix.parts


def _check_hash(path: Path, expected: str) -> None:
    if _sha(path) != expected:
        raise ValueError(f"Arm A split digest mismatch for {path}")


def _check_shards(files: Sequence[Path], expected: dict[str, str], role: str) -> None:
    if not expected or len(files) != len(expected) or {p.name for p in files} != expected.keys():
        raise ValueError(f"expected exactly the registered {role} files")
    for path in files:
        _check_hash(path, expected[path.name])


def verify_arm_a_split(
    *,
    forward_ckpt: str | Path,
    train_shards: Sequence[Path],
    val_bags: str | Path | None,
    val_shards: Sequence[Path],
    spectra_store: str | Path,
    train_truth_file: str | Path | None,
    warm_start: bool,
    init_split_sha256: str | None,
) -> str | None:
    """Only the frozen Arm A inputs may use its development roster and claim its split."""
    forward = Path(forward_ckpt).resolve()
    validation = Path(val_bags).resolve() if val_bags else None
    paired = _matches(forward.parent, FORWARD.parent) and any(
        _matches(p.resolve().parent, TRAIN) for p in train_shards
    )
    manifest = validation.parent / "manifest.json" if validation else None
    has_split = validation is not None and validation.name == "dev" and manifest.is_file()
    if not (paired or has_split):
        return None
    if not has_split:
        raise ValueError("Arm A requires --val-bags data/tmp/v33_blind_20261211/dev to reserve confirmation")
    raw = manifest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != ARM_A_SHA256:
        raise ValueError("Arm A split manifest differs from the frozen receipt")
    if warm_start and init_split_sha256 != digest:
        raise ValueError("joint initializer lacks matching Arm A split digest")
    if not train_truth_file:
        raise ValueError("Arm A requires its registered Forward training truth file")
    split = json.loads(raw)
    inputs = split["inputs_sha256"]
    _check_hash(forward, inputs[str(FORWARD)])
    _check_hash(forward.with_name("config.json"), inputs[str(FORWARD.with_name("config.json"))])
    _check_hash(Path(train_truth_file), inputs[str(TRUTHS)])

    def registered(directory: Path) -> dict[str, str]:
        return {Path(p).name: sha for p, sha in inputs.items() if Path(p).parent == directory}

    _check_shards(train_shards, registered(TRAIN), "training")
    _check_shards(val_shards, split["dev_sha256"], "development")
    _check_shards(list(Path(spectra_store).glob("*.npy")), registered(SPECTRA), "acquisition")
    return digest
