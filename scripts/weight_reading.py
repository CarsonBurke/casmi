"""Inspect checkpoint tensors without importing or executing a CASMI model.

This is bounded static artifact inspection, not an inference/training harness.
Names are treated as labels; coordinate semantics require independent verification.
"""

import argparse
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import torch


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def describe(x):
    a = x.detach().float()
    result = {"shape": list(x.shape), "dtype": str(x.dtype), "n": x.numel()}
    if not x.is_floating_point():
        result["values"] = x.tolist()
        return result
    finite = torch.isfinite(a)
    result["nonfinite"] = int((~finite).sum())
    if not finite.all():
        return result
    result.update(
        mean=float(a.mean()),
        std=float(a.std(unbiased=False)),
        rms=float(a.square().mean().sqrt()),
        minimum=float(a.min()),
        maximum=float(a.max()),
        zero=int((a == 0).sum()),
        negative_fraction=float((a < 0).float().mean()),
    )
    if a.numel() <= 2048:
        result["values"] = a.tolist()
    if a.ndim == 2:
        for axis, name in [(1, "rows"), (0, "cols")]:
            energy = a.square().sum(axis)
            indices = energy.argsort(descending=True)
            total = max(float(energy.sum()), 1e-30)
            result[name] = {
                "norms": energy.sqrt().tolist(),
                "top_indices": indices[:12].tolist(),
                "top1_energy_fraction": float(energy[indices[:1]].sum()) / total,
                "top10_energy_fraction": float(energy[indices[:10]].sum()) / total,
                "zero": int((energy == 0).sum()),
            }
        rows = sorted(set(range(min(3, a.shape[0]))) | set(result["rows"]["top_indices"][:3]))
        cols = sorted(set(range(min(8, a.shape[1]))) | set(result["cols"]["top_indices"][:4]))
        result["excerpt"] = {"rows": rows, "cols": cols, "values": a[rows][:, cols].tolist()}
        # Small, exact matrix geometry only; no forward passes or activations.
        if max(a.shape) <= 768 and min(a.shape) > 1:
            singular = torch.linalg.svdvals(a)
            energy = singular.square()
            p = energy / energy.sum().clamp_min(1e-30)
            result["spectrum"] = {
                "singular_values": singular.tolist(),
                "stable_rank": float(energy.sum() / energy[0].clamp_min(1e-30)),
                "energy_effective_rank": float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum())),
                "top1_energy_fraction": float(p[0]),
                "top8_energy_fraction": float(p[:8].sum()),
            }
    return result


def pair_geometry(a, b):
    af, bf = a.float().flatten(), b.float().flatten()
    d = af - bf
    return {
        "relative_l2": float(d.norm() / bf.norm().clamp_min(1e-30)),
        "cosine": float(torch.nn.functional.cosine_similarity(af, bf, dim=0)),
        "equal_fraction": float((af == bf).float().mean()),
        "delta_rms": float(d.square().mean().sqrt()),
    }


def derived(s):
    r = {}
    for name, x in s.items():
        if not x.is_floating_point():
            continue
        if name.endswith("qkv.weight"):
            q, k, v = x.chunk(3, 0)
            d = q.shape[0]
            heads = []
            # Eight is documented before this audit; layout is an assumption.
            for h in range(8):
                sl = slice(h * d // 8, (h + 1) * d // 8)
                qh, kh, vh = q[sl], k[sl], v[sl]
                bilinear = qh.T @ kh / math.sqrt(d // 8)
                heads.append(
                    {
                        "q_norm": float(qh.norm()),
                        "k_norm": float(kh.norm()),
                        "v_norm": float(vh.norm()),
                        "qk_frobenius": float(bilinear.norm()),
                        "qk_trace": float(bilinear.trace()),
                    }
                )
            r[name] = {"heads_assuming_contiguous_qkv_8_heads": heads}
        if name.endswith("ffn.0.weight"):
            other = name.replace("ffn.0.weight", "ffn.2.weight")
            if other in s:
                down = s[other]
                leverage = x.norm(dim=1) * down.norm(dim=0)
                idx = leverage.argsort(descending=True)
                r[name] = {
                    "neuron_norm_product_top_indices": idx[:12].tolist(),
                    "neuron_norm_product_top_values": leverage[idx[:12]].tolist(),
                    "top10_fraction_of_sum": float(leverage[idx[:10]].sum() / leverage.sum()),
                    "median_norm_product": float(leverage.median()),
                }
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("checkpoints", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    result = {
        "method": "static CPU tensor inspection; no model code or forward passes",
        "created_utc": datetime.now(UTC).isoformat(),
        "script_sha256": digest(__file__),
        "torch_version": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
        "checkpoints": {},
    }
    states = {}
    for path in args.checkpoints:
        c = torch.load(path, map_location="cpu", weights_only=False)
        s = c.get("model")
        if s is None:
            s = {f"fold{i}.{n}": x for i, fold in enumerate(c["folds"]) for n, x in fold.items()}
        states[path] = s
        result["checkpoints"][path] = {
            "sha256": digest(path),
            "bytes": Path(path).stat().st_size,
            "step": c.get("step"),
            "weights": c.get("weights"),
            "floating_coordinates": sum(x.numel() for x in s.values() if x.is_floating_point()),
            "tensors": {n: describe(x) for n, x in s.items()},
            "derived": derived(s),
        }
    if len(states) >= 2:
        first, second = list(states)[:2]
        result["comparison"] = {
            "numerator": first,
            "reference": second,
            "tensors": {
                n: pair_geometry(x, states[second][n])
                for n, x in states[first].items()
                if x.is_floating_point() and n in states[second] and x.shape == states[second][n].shape
            },
        }
    target = args.out / "tensor_audit.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(target)
    for path, c in result["checkpoints"].items():
        print(path, c["sha256"], c["floating_coordinates"])


if __name__ == "__main__":
    main()
