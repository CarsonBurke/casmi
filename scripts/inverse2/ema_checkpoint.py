"""A resumable inverse checkpoint (last.pt) as a read checkpoint of its EMA weights, in best.pt's format.

The EMA keeps one average per model parameter, in model.parameters() order (casmi.training.EMA). Buffers come from
the raw state.

    ema_checkpoint.py LAST.pt OUT.pt

Run with PYTHONPATH=<the run's training src>.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse.model import InverseConfig, InverseModel


def main() -> None:
    last, out = Path(sys.argv[1]), Path(sys.argv[2])
    state = torch.load(last, map_location="cpu", weights_only=False)
    model = InverseModel(InverseConfig(**state["config"]["model"]))
    model.load_state_dict(state["model"])
    params = list(model.parameters())
    avg = state["ema"]["avg"]
    if len(avg) != len(params) or any(a.shape != p.shape for a, p in zip(avg, params, strict=True)):
        raise ValueError("the EMA averages do not line up with the model's parameters")
    with torch.no_grad():
        for p, a in zip(params, avg, strict=True):
            p.copy_(a)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": state["config"], "step": state["step"], "weights": "ema",
                "source": str(last.resolve()), "ema_n": float(state["ema"]["n"])}, out)
    print(f"step {state['step']} EMA ({float(state['ema']['n']):.0f} updates) -> {out}; "
          f"scale {model.log_scale.exp().item():.2f}")


if __name__ == "__main__":
    main()
