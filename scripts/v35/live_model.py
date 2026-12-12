"""Score complete acquisition slates from supplied FoldA arrays and fitted V35 weights."""

from __future__ import annotations

import hashlib
import io
from pickle import UnpicklingError

import numpy as np
import torch

from casmi.v35.choice import ARMS, PeakCompetition
from scripts.v35.train import prepare


def _restore(arm, state, device):
    model = PeakCompetition(arm)
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError(f"Unexpected state fields for {arm}")
    for name, tensor in state.items():
        if (
            type(tensor) is not torch.Tensor
            or tensor.device.type != "cpu"
            or tensor.dtype != torch.float32
            or tensor.layout != torch.strided
            or tensor.shape != expected[name].shape
            or not tensor.is_contiguous()
            or tensor.requires_grad
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"Invalid fitted tensor {arm}.{name}")
    model.load_state_dict(state, strict=True)
    return model.to(device=device, dtype=torch.float64).eval().requires_grad_(False)


def load(weights_bytes: bytes, sha256: str, device: str | torch.device) -> dict[str, PeakCompetition]:
    """Verify immutable bytes against the caller's pin before decoding tensor-only state."""
    if type(weights_bytes) is not bytes or hashlib.sha256(weights_bytes).hexdigest() != sha256:
        raise ValueError("Wrong V35 weights digest")
    try:
        weights = torch.load(io.BytesIO(weights_bytes), map_location="cpu", weights_only=True)
    except (EOFError, UnpicklingError, RuntimeError, IndexError) as exc:
        raise ValueError("Invalid V35 weights archive") from exc
    if not isinstance(weights, dict) or tuple(weights) != ARMS:
        raise ValueError("Wrong V35 model roster")
    # The constructors initialize temporary parameters before strict restoration.
    with torch.random.fork_rng(devices=[]):
        return {arm: _restore(arm, weights[arm], device) for arm in ARMS}


def _check(data):
    if data.keys() != {"start", "ion_off", "obs", "global"}:
        raise ValueError("Unexpected V35 inference fields")
    for name in ("start", "ion_off"):
        a = data[name]
        if not isinstance(a, np.ndarray) or a.ndim != 1 or not a.size or a.dtype != np.int64:
            raise ValueError(f"Invalid {name} offsets")
    for name in ("obs", "global"):
        a = data[name]
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.float32:
            raise ValueError(f"Invalid {name} matrix")
        # Normalization would silently replace invalid measurements with zeros.
        for i in range(0, len(a), 65536):
            if not np.isfinite(a[i : i + 65536]).all():
                raise ValueError(f"Nonfinite {name} evidence")


@torch.no_grad()
def score(models, data, device: str | torch.device) -> dict[str, np.ndarray]:
    """Return float64 logits per scan and distinct drawing, before slot aggregation."""
    if tuple(models) != ARMS or any(
        not isinstance(m, PeakCompetition) or m.arm != arm or m.training for arm, m in models.items()
    ):
        raise ValueError("Wrong V35 inference models")
    _check(data)
    # Keep the signed plan's padding, float32 normalization and complete (1–42) rival sets.
    batches = prepare(data, device, training=False)
    n = len(data["global"])
    if not n:
        return {arm: np.empty(0, dtype=np.float64) for arm in ARMS}
    slots = np.concatenate([b.slots.ravel() for b in batches])
    if np.any((slots < -1) | (slots >= n)) or not np.all(np.bincount(slots + 1, minlength=n + 1)[1:] == 1):
        raise ValueError("Incomplete V35 candidate assignment")

    def predict(batch):
        inputs = batch.x.double(), batch.g.double(), batch.w.double(), batch.valid
        return torch.stack([model(*inputs) for model in models.values()]).flatten(1)

    # One host transfer and one shared scatter for the entire menu.
    values = torch.cat([predict(batch) for batch in batches], dim=1).cpu().numpy()
    live = slots >= 0
    if not np.isfinite(values[:, live]).all() or not np.isneginf(values[:, ~live]).all():
        raise ValueError("Invalid V35 logits or padding")
    restored = np.empty((len(ARMS), n), dtype=np.float64)
    restored[:, slots[live]] = values[:, live]
    return dict(zip(ARMS, restored, strict=True))
