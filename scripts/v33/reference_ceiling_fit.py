"""Calibrate a candidate-antisymmetric analogue contrast on non-diagnostic components."""

from __future__ import annotations

import json

import numpy as np
from numba import config, set_num_threads
from sklearn.linear_model import LogisticRegression

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.usage import process
from scripts.discovery.lineage import cached_bits
from scripts.v33 import reference_ceiling_inventory as index
from scripts.v33 import reference_ceiling_pairs as assay
from scripts.v33 import reference_ceiling_transfer as model
from scripts.v33 import response_checks_run as signed
from scripts.v33 import response_source as source
from scripts.v33.reference_ceiling_center import contrast

CHANNELS = (
    "mean",
    "max",
    "strongest",
    "strongest_gap",
    "transfer",
    "covariance",
    "correlation",
    "residual_covariance",
    "residual_correlation",
)
NAMES = [kind + "_" + name for kind in ("morgan", "exclusive") for name in CHANNELS]


def associations(similarity, observed):
    """Control for greater overall similarity to *both* candidates under an edit."""
    x, y = similarity
    signal = observed**2
    differential = x - y
    order = np.argsort(-observed, kind="stable")
    top = order[0]
    out = [
        differential.mean(),
        x.max() - y.max(),
        differential[top],
        differential[top] * (observed[top] - observed[order[1]]),
        model.transfer(similarity, observed),
    ]
    common = x + y
    common -= common.mean()
    response = signal - signal.mean()
    differential = differential - differential.mean()
    for adjust in (False, True):
        if adjust:
            norm = max(1e-9, common @ common)
            differential -= common * (common @ differential / norm)
            response -= common * (common @ response / norm)
        dot = response @ differential
        scale = np.sqrt((response @ response) * (differential @ differential))
        out.extend([dot / len(observed), dot / max(1e-8, scale)])
    return out


def supported(sim):
    """Require one measured strongest donor. Never use library row order as evidence."""
    if len(sim) < 2 or not np.isfinite(sim).all():
        return False
    peak = np.max(sim)
    return peak > 0 and np.count_nonzero(sim == peak) == 1


def features(bits, fp, sim):
    """Fail closed on a silent scan or a tied winner."""
    return registered_features(bits, fp, sim) if supported(sim) else np.zeros(len(NAMES))


def registered_features(bits, fp, sim):
    """Original 37165 estimator, for fixed-fit reproduction and ablation only."""
    if len(sim) < 2:
        return np.zeros(len(NAMES))
    tan = model.tanimoto(bits, fp)
    unique = bits & ~bits[::-1]
    count = np.bitwise_count(unique).sum(1)
    overlap = np.bitwise_count(unique[:, None, :] & fp).sum(2)
    fraction = overlap / np.maximum(1, count[:, None])
    return np.array(associations(tan, sim) + associations(fraction, sim))


def fit(train):
    """Row i contains both independent decisions for a single matched pair."""
    require(train.ndim == 3 and train.shape[1:] == (2, len(NAMES)), "wrong fit inputs")
    x = train.reshape(-1, len(NAMES))
    scale = np.sqrt((x**2).mean(axis=0))
    scale[scale < 1e-7] = 1
    classifier = LogisticRegression(C=0.10, fit_intercept=False, solver="lbfgs", tol=1e-9, max_iter=500)
    classifier.fit(x / scale, np.tile([1, 0], len(train)))
    require(classifier.n_iter_[0] < 500, "fit did not converge")
    return classifier.coef_[0] / scale


def issue(inv, rows):
    raw = index.physical_scans()
    modes = np.where(rows["mode"].to_numpy() == "negative", 2, 1)
    require(np.array_equal(modes[::2], modes[1::2]), "inconsistent polarity")
    bits = cached_bits(rows["smiles"])
    keys = rows["key"].to_numpy().reshape(-1, 2)
    chosen, _ = inv.nearest(bits, modes, np.repeat(keys, 2, axis=0))
    x = np.zeros((len(rows), len(NAMES)))
    for j, sid in enumerate(rows["scan_id"]):
        i = j // 2
        section = slice(2 * i, 2 * i + 2)
        scan = index.as_scan(raw, sid, modes[j] == 2)
        donors, scores = inv.donors([scan], chosen[section], keys[i])
        x[j] = registered_features(bits[section], inv.fp[donors], scores)
    require(np.isfinite(x).all(), "nonfinite response")
    return x.reshape(-1, 2, len(NAMES))


def main():
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    pairs, rows, _ = signed.load()
    assigned = source.roles(pairs)
    close = (pairs["similarity"].to_numpy() >= 0.5) & (pairs["domain"].to_numpy() == "timstof")
    learn = close & ~assigned.diagnose
    examine = close & assigned.diagnose
    groups = pairs["component"].to_numpy()
    require((learn.sum(), examine.sum()) == (1064, 239), "wrong roles")
    require(not set(groups[learn]) & set(groups[examine]), "component overlap")
    lib = index.library()
    allowed = assay.inventory(lib, rows.filter(np.repeat(learn | assigned.diagnose, 2)))
    inv = model.Inventory.make(lib, allowed)
    beta = fit(issue(inv, rows.filter(np.repeat(learn, 2))))
    x = issue(inv, rows.filter(np.repeat(examine, 2)))
    groups = groups[examine]
    base = x[:, :, NAMES.index("morgan_transfer")]
    scores = x @ beta
    result = dict(
        available=int(allowed.sum()),
        fit=1064,
        coefficients=dict(zip(NAMES, beta.tolist(), strict=True)),
        base=assay.measure(base, groups),
        calibrated=assay.measure(scores, groups),
        paired=contrast(groups, scores, base),
        usage=process(),
        allow_promotion=False,
    )
    index.ROOT.mkdir(exist_ok=True)
    (index.ROOT / "fit.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(result["base"], result["calibrated"], result["paired"], result["usage"])


if __name__ == "__main__":
    main()
