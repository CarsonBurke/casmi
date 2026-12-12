"""Static singular-value participation and embedding exposure. No receiver or network execution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from scripts.discovery import adaptive_fit, fit_projection, join_issue, refit_spectra_features
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt


def participation(input_gram, output_gram):
    """Return ||AB||_F^4 / ||(AB)^T AB||_F^2 from A^T A and B B^T."""
    m = input_gram.astype(float) @ output_gram.astype(float)
    return float(m.trace() ** 2 / np.einsum("ij,ji", m, m))


def exposure(x):
    freq = np.bincount(x.indices, minlength=x.width)
    energy = np.zeros(x.width, float)
    for start in range(0, len(x.indices), 1 << 20):
        rows = slice(start, start + (1 << 20))
        energy += np.bincount(x.indices[rows], weights=np.square(x.values[rows]), minlength=x.width)
    return freq, energy


def audit(state, freq, energy):
    mass = state["mass"].numpy()
    raw = state["log_odds.weight"].numpy()
    q = state["query.weight"].numpy()
    c = state["structure.0.weight"].numpy()
    out = {}
    identity = np.eye(mass.shape[1])
    for k, base in [("flat", np.ones_like(freq)), ("frequency", freq), ("power", energy)]:
        z = mass * np.sqrt(base / base.mean()).astype("f")[:, None]
        gram = z.T @ z
        out[k] = dict(
            mass=participation(gram, identity),
            explicit=participation(gram, raw.T @ raw),
            query=participation(gram, q.T @ q),
            learned=participation(gram, q.T @ (c @ c.T) @ q),
        )
    rows = np.sqrt(np.einsum("ij,ij->i", mass, mass) / mass.shape[1])
    out["support"] = {}
    boundaries = (0, 1, 10, 100, 1000, 10000, len(freq) * 2)
    for lo, hi in zip(boundaries, boundaries[1:], strict=False):
        mask = (freq >= lo) & (freq < hi)
        if mask.any():
            out["support"][lo] = dict(
                n=int(mask.sum()),
                rms=np.quantile(rows[mask], [0.1, 0.5, 0.9]).tolist(),
                power=float(energy[mask].sum() / energy.sum()),
            )
    out["channels"] = []
    e = energy * rows**2
    base = refit_spectra_features.BASE
    for start, end in zip(base, base[1:], strict=False):
        region = slice(start, end)
        out["channels"].append(
            dict(
                n=int(end - start),
                absent=int((freq[region] == 0).sum()),
                max_support=int(freq[region].max()),
                mass=float(energy[region].sum() / energy.sum()),
                projected=float(e[region].sum() / e.sum()),
            )
        )
    return out


def inspect():
    fit = adaptive_fit.ROOT / "fit"
    receipt = read_receipt(fit / "fit.json", join_issue.ADAPTIVE_FIT)
    path = fit / "weights.pt"
    require(data.digest(path) == receipt["weights"], "weight authorization")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["structure"]
    x = fit_projection.load().spectra
    require(len(x) == 70902 and x.width == 65536, "wrong role")
    return audit(state, *exposure(x))


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = inspect()
    report.update(
        fit=join_issue.ADAPTIVE_FIT, code=data.digest(__file__), process=usage.process(), scope=scope.report()
    )
    print(json.dumps(report, allow_nan=False))
    out = Path("data/tmp/discovery_trajectory_20261212/weights.json")
    out.parent.mkdir(exist_ok=True)
    with out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
