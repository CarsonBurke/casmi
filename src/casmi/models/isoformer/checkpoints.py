"""Withdrawal and compatibility checks for IsoFormer checkpoints."""

from collections.abc import Mapping
from pathlib import Path

import torch

from casmi import receipt
from casmi.isoformer import backbone

# Every distinct weight file from runs/isoformer/stage2-full. Checking the
# bytes also catches renamed copies and weights staged in serving bundles.
RETRACTED_STAGE2 = frozenset({
    "36ce108fb9a32924543163682c7a593eb512014ac9be71bcfb70f9fa4f7418b1",
    "5cec0e14f8b8ad4db8347b86ec2b26309ba0484cfd8d12e2b9eeb39d52178d47",
    "6577df599b6559745c4133cad978aac7f2c629c6bf84850444c6930e9da3668b",
    "965cef7644af1933e4c2c440a30519579231968b73c2ec6cfa26228f1547364a",
    "f83d6675232d8f4b70e2c7445cf0ef7a333d33f255ca6402c5070e94a58daea0",
})


def checkpoint_digest(path: Path) -> dict:
    """Return the file witness after excluding the withdrawn Stage 2 release."""
    for location in (path, path.resolve()):
        if any(parent.parts[-2:] == ("isoformer", "stage2-full") for parent in location.parents):
            raise ValueError(f"{path}: retracted IsoFormer Stage 2 checkpoint (formula-padding leak)")
    identity = receipt.file_digest(path)
    if identity["sha256"] in RETRACTED_STAGE2:
        raise ValueError(f"{path}: retracted IsoFormer Stage 2 checkpoint (formula-padding leak)")
    return identity


ROW_CONTEXT_FORMAT = 1


def row_context_metadata(enabled: bool) -> dict[str, int]:
    """Stamp training state only when the running extractor has the corrected row mask."""
    if not enabled:
        return {}
    if getattr(backbone, "ROW_CONTEXT_FORMAT", None) != ROW_CONTEXT_FORMAT:
        raise RuntimeError("IsoFormer row-context training requires the padding-safe backbone extractor")
    return {"row_context_format": ROW_CONTEXT_FORMAT}


def require_checkpoint(state: Mapping, path: Path) -> None:
    """Reject pre-fix row-context weights, including renamed checkpoints and resumable state."""
    config = state.get("model_config", {})
    has_context = config.get("row_context", False) or any(
        key.startswith("row_context.") for key in state.get("model", {})
    )
    if has_context:
        version = state.get("row_context_format")
        if type(version) is not int or version != ROW_CONTEXT_FORMAT:
            raise ValueError(
                f"{path}: IsoFormer row-context checkpoint predates the padding fix or has "
                "an unsupported row-context format. Use weights trained with the corrected extractor."
            )
        row_context_metadata(True)


def load_checkpoint(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=False)
    require_checkpoint(state, path)
    return state


def require_frozen_backbone(state: Mapping, path: Path) -> None:
    """Reject trained overlays in entry points that use the base Omni as recorded."""
    mode = state.get("train_config", {}).get("unfreeze_backbone_mode", "none")
    if mode != "none" or state.get("backbone_state") is not None:
        raise ValueError(f"{path}: this path requires a frozen Omni backbone without a trained overlay")
