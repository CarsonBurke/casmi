"""Bounded static best/last EMA comparison for the three audited baseline runs.

The baseline-specific EMA order was independently checked against frozen source.
No model is constructed or executed. This cannot identify developmental semantics.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def group(name):
    if name.startswith("mol.fp."):
        return "fingerprint"
    if name.startswith("mol.graph."):
        return "inverse_graph"
    if name.startswith("spec."):
        return "spectrum"
    if name.startswith("cross."):
        return "cross"
    if name.startswith("mol."):
        return "molecule"
    if name.startswith("cond."):
        return "conditions"
    if name.startswith(("offset_ppm", "log_sigma")):
        return "measurement_calibration"
    return "other_heads"


def main():
    torch.set_num_threads(2)
    result = {
        "method": "Static within-run best EMA versus final EMA; baseline-only floating state order checked against staged EMA helper. No model execution.",
        "limits": [
            "Parameter drift does not establish activation drift, overfitting cause, or recursive generalization."
        ],
        "script_sha256": digest(Path(__file__)),
        "runs": {},
    }
    for name in ["inverse/v3_frag", "inverse/v3_mined8x", "forward/v2"]:
        base = Path("runs") / name
        best = torch.load(base / "best.pt", map_location="cpu", weights_only=False, mmap=True)
        last = torch.load(base / "last.pt", map_location="cpu", weights_only=False, mmap=True)
        if best["config"] != last["config"]:
            raise ValueError(f"Best/final configs differ: {name}")
        if name.startswith("forward") and last["config"].get("model", {}).get("film_centre", False):
            raise ValueError("EMA mapping does not apply to centered-forward buffers")
        floats = [(n, t) for n, t in last["model"].items() if t.is_floating_point()]
        averages = last["ema"]["avg"]
        if len(floats) != len(averages):
            raise ValueError(f"EMA length mismatch: {name}")
        aggregates = defaultdict(lambda: {"best_energy": 0.0, "delta_energy": 0.0, "n": 0})
        tensors = {}
        for (n, raw), ema in zip(floats, averages, strict=True):
            before = best["model"][n]
            if raw.shape != ema.shape or before.shape != ema.shape:
                raise ValueError(f"EMA shape mismatch: {name}/{n}")
            a, b = before.double(), ema.double()
            energy = float(a.square().sum())
            delta = float((b - a).square().sum())
            aggregate = aggregates[group(n)]
            aggregate["best_energy"] += energy
            aggregate["delta_energy"] += delta
            aggregate["n"] += a.numel()
            tensors[n] = {
                "shape": list(a.shape),
                "best_energy": energy,
                "delta_energy": delta,
                "relative_l2": (delta / energy) ** 0.5 if energy else None,
            }
            if n in {"log_sigma_ppm", "log_sigma_abs", "offset_ppm", "log_scale"}:
                tensors[n].update(best_ema=a.tolist(), last_ema=b.tolist(), last_raw=raw.tolist())
        for a in aggregates.values():
            a["relative_l2"] = (a["delta_energy"] / a["best_energy"]) ** 0.5 if a["best_energy"] else None
        result["runs"][name] = {
            "best_step": best["step"],
            "last_step": last["step"],
            "ema_coordinates": len(floats),
            "configs_equal": True,
            "files": {
                part: {"path": str(base / f"{part}.pt"), "sha256": digest(base / f"{part}.pt")}
                for part in ["best", "last"]
            },
            "groups": dict(aggregates),
            "tensors": tensors,
        }
    target = Path("data/tmp/weight_reading_20261107/endpoint_controls.json")
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(target)


if __name__ == "__main__":
    main()
