"""Score anonymous physical choices under a frozen difficulty-weighted fit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.v34 import nomination_model as base
from scripts.v34.nomination_model import sha as digest
from scripts.v34.slate_physics import require
from scripts.v35 import provenance, slates

SCHEMA = "casmi.v35.hard-nominees.v1"
ARMS = ("uniform", "gap", "stable", "placebo", "censored")
ROOT = Path("data/tmp/v35_hard_nominees_20261211")
FIT = ROOT / "fit.json"
N_FEATURES = 108


def load(fit_path, sha):
    """Authenticate the feature map, fit role and complete treatment menu."""
    payload = Path(fit_path).read_bytes()
    require(hashlib.sha256(payload).hexdigest() == sha, "changed hard nominee fit")
    meta = json.loads(payload)
    require(
        meta["schema"] == SCHEMA
        and meta["grid_sha"] == provenance.FIT
        and meta["model"] == slates.MODEL
        and meta["fit_role"] == "fit"
        and meta["allow_promotion"] is False
        and meta["issuer"] == digest(__file__)
        and meta["features"] == digest(base.__file__)
        and tuple(meta["arms"]) == tuple(meta["weights"]) == ARMS,
        "wrong training source or menu",
    )
    scale = np.array(meta["scale"], dtype=float)
    beta = np.array([meta["weights"][k] for k in ARMS], dtype=float).T
    require(
        beta.shape == (N_FEATURES, len(ARMS))
        and scale.shape == (N_FEATURES,)
        and np.isfinite(scale).all()
        and np.isfinite(beta).all()
        and (scale > 0).all(),
        "invalid fitted coefficients",
    )
    return scale, beta


def shared_weights(start, off, obs):
    """Return a float32 measurement per peak, repeated identically across drawings."""
    size = np.diff(start)
    count = np.diff(off)
    lengths = count[start[:-1]]
    require(
        ((lengths >= 0) & (lengths <= 48)).all() and np.array_equal(np.repeat(lengths, size), count),
        "misaligned peak grids",
    )
    shared = lengths.cumsum() - lengths
    index = np.arange(len(obs)) + np.repeat(np.repeat(shared, size) - off[:-1], count)
    weight = obs[:, 7]
    mean = np.bincount(index, weights=weight) / np.repeat(size, lengths)
    require(
        (weight >= 0).all() and np.allclose(mean[index], weight, rtol=1e-5, atol=1e-6),
        "nonshared measured weights",
    )
    return mean.astype(np.float32)[index]


def features(start, ion_off, obs, global_scores):
    """Reconcile measured weights without modifying read-only caller arrays."""
    require(
        start.ndim == 1
        and len(start) >= 2
        and start[0] == 0
        and (np.diff(start) > 0).all()
        and start.dtype.kind == ion_off.dtype.kind == "i"
        and ion_off.shape == (start[-1] + 1,)
        and ion_off[0] == 0
        and obs.shape == (ion_off[-1], 16)
        and global_scores.shape == (start[-1], 4),
        "invalid choice axes",
    )
    x = np.empty((len(global_scores), N_FEATURES))
    i = 0
    while i < len(start) - 1:
        j = max(i + 1, np.searchsorted(start, start[i] + 4096, side="right") - 1)
        a, b = start[i], start[j]
        scans = start[i : j + 1] - a
        off = ion_off[a : b + 1] - ion_off[a]
        block = obs[ion_off[a] : ion_off[b]].copy()
        block[:, 7] = shared_weights(scans, off, block)
        x[a:b] = base.features(scans, off, block, global_scores[a:b])
        i = j
    return x


def predict(model, start, ion_off, obs, global_scores):
    """A score per candidate. No difficulty estimates or labels enter deployment."""
    scale, beta = model
    x = features(start, ion_off, obs, global_scores)
    values = base.design(x, scale) @ beta + global_scores[:, :1]
    require(
        values.shape == (start[-1], len(ARMS)) and np.isfinite(values).all(),
        "invalid score vector",
    )
    return dict(zip(ARMS, values.T, strict=True))
