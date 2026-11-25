"""Compatibility contract for IsoFormer checkpoints with formula-row context."""

from __future__ import annotations

from pathlib import Path

import torch

from casmi.isoformer import backbone

ROW_CONTEXT_FORMAT = 1


def row_context_metadata(enabled: bool) -> dict[str, int]:
    """Stamp training state only when the running extractor has the corrected row mask."""
    if not enabled:
        return {}
    if getattr(backbone, "ROW_CONTEXT_FORMAT", None) != ROW_CONTEXT_FORMAT:
        raise RuntimeError("IsoFormer row-context training requires the padding-safe backbone extractor")
    return {"row_context_format": ROW_CONTEXT_FORMAT}


def require_checkpoint(state: dict, path: Path) -> None:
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
