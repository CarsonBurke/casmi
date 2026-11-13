"""Pure probability audit of grid-origin effects; never executes a neural model.

The smoothed target below is a prospective counterexample/control, not the frozen
production observation law. This module does not change any scoring/training code.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import xlogy

from casmi.forward.v4 import major_hurdle
from casmi.forward.v4_data import interval_probability


def binned_gaussian(edges, mean, sigma):
    mass = interval_probability((edges[:-1] - mean) / sigma, (edges[1:] - mean) / sigma)
    return mass / mass.sum()


def divergence(p, q):
    midpoint = (p + q) / 2
    js = .5 * np.sum(xlogy(p, np.divide(p, midpoint, out=np.ones_like(p), where=midpoint > 0))
                      + xlogy(q, np.divide(q, midpoint, out=np.ones_like(q), where=midpoint > 0)))
    reverse = np.sum(xlogy(p, p / q))
    return float(js), float(reverse)


def pair_case(*, sigma: float, width: float, phase: float, observation: float,
              smoothed_target: bool, true_mass: float = 100., rival_mass: float = 100.002,
              end: float = 200., eta: float = .02) -> dict:
    middle = np.arange(phase, end, width)
    edges = np.unique(np.r_[0., middle[(middle > 0) & (middle < end)], end])
    uniform = np.diff(edges) / end
    if smoothed_target:
        empirical = binned_gaussian(edges, observation, sigma)
    else:
        empirical = np.zeros(len(edges) - 1)
        empirical[np.searchsorted(edges, observation, side="right") - 1] = 1.
    target = (1 - eta) * empirical + eta * uniform
    p_true, p_rival = (binned_gaussian(edges, mean, sigma) for mean in (true_mass, rival_mass))
    true_js, true_kl = divergence(p_true, target)
    rival_js, rival_kl = divergence(p_rival, target)
    return {"grid_width": width, "phase": phase, "observation": observation,
            "target": "gaussian_smoothed_counterfactual" if smoothed_target else "frozen_centroid_delta",
            "true_js": true_js, "rival_js": rival_js, "true_minus_rival_neg_js": rival_js - true_js,
            "true_reverse_kl": true_kl, "rival_reverse_kl": rival_kl,
            "true_minus_rival_neg_reverse_kl": rival_kl - true_kl,
            "continuous_true_minus_rival_log_density": ((observation - rival_mass) ** 2
                                                         - (observation - true_mass) ** 2) / (2 * sigma ** 2)}


def unobserved_phase_audit(*, sigma: float, width: float = .01, missing_mass: float = .45) -> dict:
    """Same isolated absent ion, different origin of the fixed resolution grid.

    The other .55 of a normalized prediction can be placed at a far observed ion;
    it contributes none of these unobserved-bin statistics. No target change is
    required to demonstrate this independent finite-resolution approximation.
    """
    rows = []
    for fraction in np.arange(8) / 8:
        phase = fraction * width
        middle = np.arange(phase, 200., width)
        edges = np.unique(np.r_[0., middle[(middle > 0) & (middle < 200)], 200.])
        p = missing_mass * binned_gaussian(edges, 100., sigma)
        rows.append({"phase": float(phase), "unobserved_total": float(p.sum()),
                     "unobserved_l2": float(np.square(p).sum()), "unobserved_max": float(p.max()),
                     "unobserved_hurdle": float(major_hurdle(torch.as_tensor(p)).sum())})
    names = ("unobserved_total", "unobserved_l2", "unobserved_max", "unobserved_hurdle")
    return {"missing_ion_mean": 100., "missing_ion_mass": missing_mass, "sigma": sigma, "grid_width": width,
            "phases": rows,
            "range": {name: {"min": min(r[name] for r in rows), "max": max(r[name] for r in rows),
                              "max_over_min": max(r[name] for r in rows) / min(r[name] for r in rows)}
                      for name in names},
            "interpretation": "Bin-level concentration is alias-invariant but not grid-origin invariant for one physical ion. The production hurdle approximates missing-major-peak evidence at the declared fixed resolution; this audit changes no production math."}


def audit(reference: dict) -> dict:
    ppm = float(np.exp(np.asarray(reference["log_sigma_ppm"])[0]))
    absolute = float(np.exp(reference["log_sigma_abs"]))
    sigma = float(np.hypot(100 * ppm * 1e-6, absolute))
    rows = [pair_case(sigma=sigma, width=width, phase=fraction * width,
                      observation=100 + jitter, smoothed_target=smoothed)
            for width in (.01, .002, .001) for fraction in (0., .25, .5, .75)
            for jitter in (-1e-6, 1e-6) for smoothed in (False, True)]
    primary = [r for r in rows if r["grid_width"] == .01 and r["phase"] == 0.]
    return {"scope": "Pure-math grid/target audit, not model performance; candidate masses and measurement width fixed.",
            "checkpoint_domain": 0, "sigma_ppm": ppm, "sigma_abs": absolute, "sigma_at_mz100": sigma,
            "background_eta": .02, "true_mass": 100., "rival_mass": 100.002,
            "jitter_da": 1e-6, "jitter_over_sigma": 1e-6 / sigma,
            "primary_boundary_cases": primary, "phase_resolution_cases": rows,
            "unobserved_phase_audit": unobserved_phase_audit(sigma=sigma),
            "interpretation": "Centroid-to-cell targets can jump under tiny within-resolution m/z jitter. Smoothing/phase averaging would change the recipe and must be versioned before any quality evidence."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    result = audit(manifest["measurement_reference"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "phase_resolution_cases"}, indent=2))


if __name__ == "__main__":
    main()
