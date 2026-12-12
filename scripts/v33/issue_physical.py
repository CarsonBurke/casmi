"""Inference-only physical pair calibration. The array route needs only NumPy.

    issuer = PhysicalIssuer.load("conditional.json")
    scores = issuer.issue(forward, store, spectra, scan_ids, candidate_rows, device)

There is one signed margin per observation. Positive favors candidate zero.
The live backend is imported only by issue(). score_grid() accepts a populated
PhysicalGrid and score() accepts the projected peak and global observations.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORWARD = "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee"
FROZEN = "82065f5997e7d04b5d74f5dca0d0a2ab6b3efaaccbb64a328a7fe96e2bf727eb"
PACKAGE = "8d2e6058e087109b12288aee2828f25e2f21108cc7d82df99022190f010eb2a7"
SCHEMA = "casmi.v34.physical.v1"
OBS = (
    "matched",
    "posterior",
    "llr",
    "peak_ll",
    "p_pred",
    "log_p_pred",
    "missing",
    "w_safe",
    "ll_norm",
    "intensity_residual",
    "water",
    "nl64",
    "cut_depth",
    "edge_entropy",
    "ll_obs",
    "ll_fwd",
)
GLOBAL = ("ll_fwd", "ll_obs", "unmatched_mass", "smooth_log_m")


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _package(contents):
    """Accept only the original signed archive or its exact inference subset."""
    digest = hashlib.sha256(contents).hexdigest()
    if digest == FROZEN:
        a = json.loads(contents)
        take = [j for j, name in enumerate(a["columns"]) if not name.startswith("pooled.")]
        payload = {
            "schema": SCHEMA,
            "forward": a["bindings"]["forward"],
            "columns": [a["columns"][j] for j in take],
            "scale": [a["scale"][j] for j in take],
            "beta": a["arms"]["conditional"]["beta"],
        }
        contents = json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    _check(hashlib.sha256(contents).hexdigest() == PACKAGE, "unregistered physical calibration")
    return contents


def _check_observations(a, g, off):
    _check(
        a.dtype == g.dtype == np.float32 and off.dtype == np.int64,
        "expected float32 evidence and int64 offsets",
    )
    _check(
        g.ndim == 3 and g.shape[1:] == (2, 4) and a.ndim == 3 and a.shape[1:] == (2, 16), "wrong channel axes"
    )
    _check(off.shape == (len(g) + 1,) and off[0] == 0 and off[-1] == len(a), "wrong offsets")
    sizes = np.diff(off)
    _check(((sizes >= 0) & (sizes <= 48)).all(), "not the selected top-48 projection")
    _check(np.isfinite(a).all() and np.isfinite(g).all(), "nonfinite physical projection")
    _check(
        ((a[:, :, 0] == 0) | (a[:, :, 0] == 1)).all() and np.array_equal(a[:, :, 6], a[:, :, 4] == 0),
        "invalid support flags",
    )
    _check((a[:, :, 4] >= 0).all() and (a[:, :, 7] >= 0).all(), "negative p or weight")
    _check(np.allclose(a[:, 0, 7], a[:, 1, 7], atol=1e-6, rtol=1e-5), "different observation weights")
    _check(np.array_equal(a[:, :, 14:], np.repeat(g[:, :, 1::-1], sizes, axis=0)), "mixed scan and peak rows")
    return sizes


def _diff(a):
    return a[:, 0] - a[:, 1]


def _reduce(obs, g, sizes):
    """Odd coordinates in the frozen conditional order. No pooled arm or incident counts."""
    scan = np.repeat(np.arange(len(g)), sizes)

    def total(v):
        return np.bincount(scan, weights=v, minlength=len(g)).astype(float, copy=False)

    cols = dict(zip(("raw", "obs", "unmatched", "smooth"), _diff(g.astype(float)).T, strict=True))
    m, post, llr, ll, p, _, missing, w, gain, res, water, nl, cuts, entropy = (
        obs[:, :, :14].astype(float).transpose(2, 0, 1)
    )
    w = w.mean(axis=1)
    usable = w > 0
    valid = (m > 0) & (missing == 0) & usable[:, None]
    both = valid.all(axis=1)
    supports = (("unique", valid.sum(axis=1) == 1), ("shared", both))
    norm = total(w * w)
    wt = w / np.sqrt(norm[scan].clip(min=1e-16))
    uniform = usable / np.sqrt(total(usable)[scan].clip(min=1.0))

    def add(key, v, mask):
        delta = _diff(v) * mask
        cols[key] = total(delta * uniform)
        cols[key + "_w"] = total(delta * wt)

    for key, v in (
        ("matched", m),
        ("posterior", post),
        ("llr", llr.clip(-5, 12)),
        ("gain", gain),
        ("ll", ll),
        ("entropy", entropy),
        ("cuts", cuts),
        ("water", water),
        ("nl64", nl),
        ("certain", np.maximum(llr - 6, 0)),
        ("weak", np.minimum(llr, 1)),
        ("posterior_entropy", post * entropy),
        ("posterior_water", post * water),
    ):
        for group, mask in supports:
            add("evidence." + group + "." + key, v, mask)

    # Both alternatives use the same shrinkage estimate from this scan alone.
    common = both * post.min(axis=1) * np.sqrt(w)
    shift = total(common * res.mean(axis=1).clip(-5, 5)) / (0.25 + total(common))
    center = res - shift[scan, None]
    root = np.sqrt(p)
    for key, v in (
        ("res", res),
        ("absolute", abs(res)),
        ("under", np.maximum(res - np.log(8), 0)),
        ("over", np.maximum(-res - np.log(8), 0)),
        ("robust", np.tanh(res / 2)),
        ("posterior_error", post * abs(res)),
        ("centered_abs", abs(center)),
        ("centered_shape", np.tanh(center / 2)),
        ("positive_p", root),
        ("imbalance", (w[:, None] - p) / (w[:, None] + p + 1e-8)),
    ):
        measured = v * valid
        for group, mask in supports:
            add("conditional." + group + "." + key, measured, mask)

    def cosine(v):
        return total(v * w) / np.sqrt((total(v**2) * norm).clip(min=1e-18))

    for key, v in (("cos", p), ("cos_sqrt", root)):
        for marker, mask in (("", valid), ("shared.", both[:, None])):
            pred = v * mask
            cols["conditional." + marker + key] = cosine(pred[:, 0]) - cosine(pred[:, 1])
    return cols


def _queries(ids, rows):
    ids, rows = np.asarray(ids), np.asarray(rows)
    _check(ids.ndim == 1 and len(ids) > 0 and rows.shape == (len(ids), 2), "expected two graphs per scan")
    _check(
        ids.dtype == rows.dtype == np.int64 and (ids >= 0).all() and (rows >= 0).all(), "invalid lookup ids"
    )
    return ids, rows


def _array(a):
    if isinstance(a, np.ndarray):
        return a
    return a.detach().cpu().numpy()


class PhysicalIssuer:
    """FoldA physical evidence plus the fixed 100-coordinate conditional calibration."""

    def __init__(self, contents: bytes):
        self.package = _package(contents)
        data = json.loads(self.package)
        _check(data["schema"] == SCHEMA and data["forward"] == FORWARD, "wrong forward model")
        self.names = tuple(data["columns"])
        self.scale = np.array(data["scale"])
        self.beta = np.array(data["beta"])
        self.shared = np.array([not k.startswith("conditional.unique.") for k in self.names])
        for a in (self.scale, self.beta, self.shared):
            a.setflags(write=False)

    @classmethod
    def load(cls, path):
        return cls(Path(path).read_bytes())

    def score(self, obs, g, off):
        """Read projected float32 peak and scan channels and int64 ragged offsets."""
        sizes = _check_observations(obs, g, off)
        z = np.empty((len(g), len(self.names)), dtype=float, order="F")
        # Keep peak scratch bounded. Run matrix products once for the whole roster.
        for start in range(0, len(g), 512):
            end = min(len(g), start + 512)
            cols = _reduce(obs[off[start] : off[end]], g[start:end], sizes[start:end])
            _check(cols.keys() == set(self.names), "wrong physical basis")
            for j, name in enumerate(self.names):
                z[start:end, j] = cols[name]
        raw = z[:, 0].copy()
        np.clip(z / self.scale, -8, 8, out=z)
        _check(np.isfinite(z).all(), "invalid score features")
        return {
            "raw": raw,
            "conditional": raw + z @ self.beta,
            "shared": raw + z[:, self.shared] @ self.beta[self.shared],
        }

    def score_grid(self, grid, ids, rows):
        """Reuse already projected, deduplicated per-scan, per-graph Forward evidence."""
        ids, rows = _queries(ids, rows)
        obs, g, off = grid.pairs(ids, rows, return_off=True)
        return self.score(_array(obs), _array(g), _array(off))

    def issue(self, model, ms, spectra, ids, rows, device):
        """Score from an externally authenticated FoldA model, MolStore and PackedSpectra."""
        from scripts.v33.physical_grid import score_unique

        ids, rows = _queries(ids, rows)
        _check(not model.training, "expected frozen Forward inference")
        grid = score_unique(model, ms, spectra, ids, rows, device)
        return self.score_grid(grid, ids, rows)
