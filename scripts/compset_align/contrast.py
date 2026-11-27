"""Fixed peak evidence and competition within a same-formula candidate set."""

from __future__ import annotations

import numpy as np

TIGHT_PPM = 5.0
TIGHT_DA = 0.001
TIGHT_EVIDENCE = np.exp(-0.5)
ARMS = ("binary_tight", "pointwise", "set_spread", "set_odds")


def ppm_evidence(delta_ppm: np.ndarray, mz: np.ndarray) -> np.ndarray:
    """Relative Gaussian match evidence on the inherited tight mass scale.

    The rows are candidates and the columns are aligned observed peaks.
    Either sign of a calibrated ppm residual is accepted. Missing peak
    matches have zero evidence. The scale combines the 5 ppm and 1 mDa
    windows of the fixed two-cut support control.
    """
    residual = np.asarray(delta_ppm, dtype=np.float64)
    peaks = np.asarray(mz, dtype=np.float64)
    if residual.ndim != 2 or peaks.shape != (residual.shape[1],):
        raise ValueError("residuals must be candidate by peak on the observed m/z axis")
    if not np.isfinite(peaks).all() or (peaks <= 0).any():
        raise ValueError("peak m/z values must be finite and positive")
    scale = np.maximum(TIGHT_PPM, TIGHT_DA * 1e6 / peaks)
    finite = np.where(np.isfinite(residual), residual, np.inf)
    # Beyond 40 standard deviations the Gaussian rounds to zero. Limiting
    # the exponent's inputs also avoids overflow for an extreme sentinel.
    distance = np.minimum(np.abs(finite / scale), 40.0)
    return np.exp(-0.5 * np.square(distance))


def _identity_rows(rows: np.ndarray, keys: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | slice]:
    if keys is None:
        return rows, slice(None)
    ids, inverse = np.unique(keys, return_inverse=True)
    if len(ids) == len(rows):
        return rows, slice(None)
    collapsed = np.zeros((len(ids), rows.shape[1]), dtype=rows.dtype)
    np.maximum.at(collapsed, inverse, rows)
    return collapsed, inverse


def score_scan(
    evidence: np.ndarray,
    intensity: np.ndarray,
    keys: np.ndarray | None = None,
    *,
    supported: np.ndarray | None = None,
    intensity_power: float = 0.5,
) -> dict[str, np.ndarray]:
    """Score one aligned scan for one formula, without any learned parameters.

    Evidence ranges from zero (no peak support) to one (exact match). Every
    valid candidate uses the same normalization of the observed intensity.
    Repeated metric keys compete once using their best drawing at each peak.
    Entire unavailable candidate rows return NaN and stay out of comparisons.

    The pointwise control integrates log(1 + 4q). Set arms subtract the
    across-candidate mean of that log evidence at each peak, then weight by
    2 SD(q) or by max(q) minus mean(q). The latter gives more relative
    emphasis to a precise minority match. Centering terms makes the set
    outputs zero-mean within each formula. The weights make competition
    exactly neutral when all candidates share the same evidence.
    """
    values = np.asarray(evidence, dtype=np.float64)
    weight = np.asarray(intensity, dtype=np.float64)
    if values.ndim != 2 or weight.shape != (values.shape[1],):
        raise ValueError("evidence must be candidate by peak on the intensity axis")
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("intensity must be finite and nonnegative")
    if not np.isfinite(intensity_power) or intensity_power <= 0:
        raise ValueError("intensity power must be finite and positive")
    n_rows = values.shape[0]
    if keys is not None:
        keys = np.asarray(keys, dtype=str)
        if keys.shape != (n_rows,):
            raise ValueError("expected one metric key per candidate row")
    use = slice(None) if supported is None else np.asarray(supported, dtype=bool)
    if supported is not None and use.shape != (n_rows,):
        raise ValueError("expected one validity flag per candidate row")
    rows = values[use]
    if not np.isfinite(rows).all() or (rows < 0).any() or (rows > 1).any():
        raise ValueError("supported peak evidence must be finite and in [0, 1]")
    scores = {name: np.full(n_rows, np.nan) for name in ARMS}
    if not len(rows):
        return scores

    rows, scatter = _identity_rows(rows, None if keys is None else keys[use])
    weight = np.sqrt(weight) if intensity_power == 0.5 else weight**intensity_power
    norm = weight.sum()
    if norm > 0:
        weight /= norm
    terms = np.log1p(4.0 * rows)
    light = np.einsum("ku,u->k", rows >= TIGHT_EVIDENCE, weight)
    base = np.einsum("ku,u->k", terms, weight)

    # The separate peak relevance and zero-mean contrast preserve both
    # absolute scan normalization and cross-formula neutrality.
    spread = 2.0 * rows.std(axis=0)
    odds = rows.max(axis=0) - rows.mean(axis=0)
    terms -= terms.mean(axis=0)
    competitive = np.einsum("ku,u->k", terms, weight * spread)
    minority = np.einsum("ku,u->k", terms, weight * odds)
    for name, score in zip(ARMS, (light, base, competitive, minority), strict=True):
        scores[name][use] = score[scatter]
    return scores
