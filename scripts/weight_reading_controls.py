"""Independent static checkpoint controls; imports no CASMI implementation.

Run from repository root with .venv/bin/python path/to/independent_controls.py.
CPU artifact algebra only: no model construction, inference, training, or CUDA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

PATHS = {
    "inverse": "runs/inverse/v3_mined8x/best.pt",
    "forward": "runs/forward/v2/best.pt",
    "readout": "data/models/readout_fwd_v2_g.pt",
}


def svd_info(x: torch.Tensor, details: bool = False):
    x = x.double()
    u, d, vh = torch.linalg.svd(x, full_matrices=False)
    energy = d.square()
    probabilities = energy / energy.sum()
    nonzero = probabilities[probabilities > 0]
    result = {
        "shape": list(x.shape),
        "singular_values": d.tolist(),
        "stable_rank": float(1 / probabilities[0]),
        "participation_rank": float(1 / probabilities.square().sum()),
        "energy_entropy_rank": float(torch.exp(-(nonzero * nonzero.log()).sum())),
        "top1_energy_fraction": probabilities[0].item(),
        "top4_energy_fraction": probabilities[:4].sum().item(),
        "top8_energy_fraction": probabilities[:8].sum().item(),
        "rank_at_90pct_energy": int((probabilities.cumsum(0) < 0.9).sum() + 1),
        "rank_at_99pct_energy": int((probabilities.cumsum(0) < 0.99).sum() + 1),
    }
    if details:
        result.update(left_top=u[:, 0].tolist(), right_top=vh[0].tolist())
    return result, u, d, vh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("data/tmp/weight_reading_20261107/independent_controls.json")
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoints = {
        key: torch.load(path, map_location="cpu", weights_only=False) for key, path in PATHS.items()
    }
    inverse = checkpoints["inverse"]["model"]
    forward = checkpoints["forward"]["model"]
    result = {
        "method": (
            "Static float64 small-matrix CPU SVD, two torch threads, no source/model execution. "
            "Product and centering in float64; original norm concentration reductions in stored float32. "
            "Energy entropy rank uses squared singular values. Compatible projection product and "
            "linear compositions are conditional algebra, not activation ranks or network behavior."
        ),
        "paths": PATHS,
        "sha256": {key: hashlib.sha256(Path(path).read_bytes()).hexdigest() for key, path in PATHS.items()},
    }
    for label, x in [
        ("cross_frag_in", inverse["cross.frag_in.weight"]),
        ("forward_item_out", forward["item_out.weight"]),
    ]:
        info, u, d, vh = svd_info(x, True)
        mean = x.double().mean(0)
        info.update(
            row_mean_energy_fraction=float(len(x) * mean.square().sum() / x.double().square().sum()),
            left_top_mean_alignment_abs=float(abs(u[:, 0].sum() / math.sqrt(len(x)))),
            right_top_mean_direction_alignment_abs=float(abs(torch.dot(vh[0], mean) / mean.norm())),
            centered=svd_info(x.double() - mean)[0],
        )
        if label == "cross_frag_in":
            info.update(
                row_norms=x.norm(dim=1).tolist(),
                exact_zero_rows=(x.abs().sum(1) == 0).nonzero().flatten().tolist(),
                top_singular_row_coordinates=(u[:, 0] * d[0]).tolist(),
            )
        result[label] = info

    spec_out = inverse["spec.out.weight"].double()
    mol_out = inverse["mol.out.weight"].double()
    product = svd_info(spec_out.T @ mol_out)[0]
    product["components"] = {key: svd_info(inverse[key])[0] for key in ["spec.out.weight", "mol.out.weight"]}
    product["biases"] = {
        key: {
            "norm": inverse[key].norm().item(),
            "mean": inverse[key].mean().item(),
            "min": inverse[key].min().item(),
            "max": inverse[key].max().item(),
        }
        for key in ["spec.out.bias", "mol.out.bias"]
    }
    product["linear_bias_terms"] = {
        "spec_input_direction_norm": (spec_out.T @ inverse["mol.out.bias"].double()).norm().item(),
        "mol_input_direction_norm": (mol_out.T @ inverse["spec.out.bias"].double()).norm().item(),
        "constant": torch.dot(inverse["spec.out.bias"].double(), inverse["mol.out.bias"].double()).item(),
    }
    result["compatible_projection_product"] = product

    folds = []
    proxies = []
    for index, state in enumerate(checkpoints["readout"]["folds"]):
        x = state["h.2.weight"].double()
        score = state["h.4.weight"].double().flatten()
        info, u, d, vh = svd_info(x, True)
        alignment = float(torch.dot(score, u[:, 0]) / score.norm())
        linear_proxy = vh[0] @ state["h.0.weight"].double()
        oriented_proxy = linear_proxy * (1 if alignment >= 0 else -1)
        aligned = x * score.sign()[:, None]
        coherence = aligned.sign().sum(0).abs() / len(x)
        info.update(
            fold=index,
            score_norm=score.norm().item(),
            score_left_top_alignment_signed=alignment,
            score_energy_in_top_left_singular_vector=alignment**2,
            score_energy_in_top4_left_singular_vectors=float(
                (score @ u[:, :4]).square().sum() / score.square().sum()
            ),
            row_sign_coherence=(x.sign().sum(1).abs() / x.shape[1]).tolist(),
            fully_sign_coherent_row_count=int((x.sign().sum(1).abs() == x.shape[1]).sum()),
            h0_column_norms=state["h.0.weight"].norm(dim=0).tolist(),
            top_right_through_h0_linear_proxy=linear_proxy.tolist(),
            h4_h2_h0_linear_proxy=(score @ x @ state["h.0.weight"].double()).tolist(),
            a=state["a"].item(),
            bias_h4=state["h.4.bias"].item(),
            score_sign_aligned_row_mean=aligned.mean(0).tolist(),
            score_sign_aligned_row_coherence_by_column=coherence.tolist(),
            score_sign_aligned_mean_column_coherence=coherence.mean().item(),
            score_sign_aligned_fully_coherent_columns=int((coherence == 1).sum()),
            score_oriented_top_right_through_h0_proxy=oriented_proxy.tolist(),
        )
        folds.append(info)
        proxies.append(oriented_proxy)
    result["readout_folds"] = folds
    proxies = torch.stack(proxies)
    normalized = torch.nn.functional.normalize(proxies, dim=1)
    result["readout_proxy_summary"] = {
        "mean_score_oriented_top_right_through_h0": proxies.mean(0).tolist(),
        "pairwise_cosine": (normalized @ normalized.T).tolist(),
        "note": (
            "Pure linear-composition proxy; intervening nonlinearities prevent functional "
            "attribution or monotonicity claims."
        ),
    }

    # Coordinate meanings were checked by a separate reviewer only after the
    # weight-first predictions were frozen. No CASMI module is imported here.
    periods = torch.exp(torch.linspace(math.log(0.001), math.log(2000), 64, dtype=torch.float64))
    frequency = {}
    for name, tensor, groups in [
        ("peak_mass", inverse["spec.peak_in.0.weight"], [0, 64]),
        ("neutral_loss", inverse["spec.peak_in.0.weight"], [128, 192]),
        ("precursor", inverse["spec.cond.0.weight"], [0, 64]),
    ]:
        energy = sum(tensor[:, start : start + 64].double().square().sum(0) for start in groups)
        frequency[name] = {
            "periods_da": periods.tolist(),
            "energy": energy.tolist(),
            "energy_fraction": (energy / energy.sum()).tolist(),
            "top_indices": energy.argsort(descending=True)[:16].tolist(),
        }
    result["frequency"] = frequency
    formula = forward["formula_lin.weight"].double()
    result["formula_count_presence"] = {
        "elements": ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se", "Na", "K", "As"],
        "count_norms": formula[:, :16].norm(dim=0).tolist(),
        "presence_norms": formula[:, 16:].norm(dim=0).tolist(),
        "paired_cosines": torch.nn.functional.cosine_similarity(
            formula[:, :16], formula[:, 16:], dim=0
        ).tolist(),
    }
    active = inverse["cross.frag_in.weight"][:31].double()
    result["cross_frag_in"]["active_rows_only"] = svd_info(active)[0]
    result["cross_frag_in"]["active_rows_centered"] = svd_info(active - active.mean(0))[0]
    result["calibration"] = {
        "domain_order": ["timstof", "qtof", "orbitrap", "itft", "iontrap", "qqq", "unknown", "other"],
        "sigma_ppm": forward["log_sigma_ppm"].double().exp().tolist(),
        "sigma_abs_da": forward["log_sigma_abs"].double().exp().item(),
        "offset_ppm_negative_positive": forward["offset_ppm"].tolist(),
    }
    result["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    concentration = []
    for label, state in [("inverse", inverse), ("forward", forward)]:
        for key, x in state.items():
            if x.ndim != 2 or not x.is_floating_point():
                continue
            energy = x.square().sum()
            rows = x.square().sum(1)
            columns = x.square().sum(0)
            concentration.append(
                {
                    "model": label,
                    "tensor": key,
                    "shape": list(x.shape),
                    "top_row_energy_fraction": float(rows.max() / energy),
                    "top_row_index": int(rows.argmax()),
                    "top_column_energy_fraction": float(columns.max() / energy),
                    "top_column_index": int(columns.argmax()),
                    "max_min_row_norm_ratio": float((rows.max() / rows.min()).sqrt())
                    if rows.min() > 0
                    else None,
                    "max_min_column_norm_ratio": float((columns.max() / columns.min()).sqrt())
                    if columns.min() > 0
                    else None,
                }
            )
    result["matrix_concentration"] = sorted(
        concentration, key=lambda row: row["top_column_energy_fraction"], reverse=True
    )
    output = args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {output} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
