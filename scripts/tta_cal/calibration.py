"""Acquisition-only calibration for the frozen Forward-v3.1 replay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# 13C - 12C spacing in Da for singly charged ions. An isotope difference
# can constrain differential jitter, while a shared absolute mass error cancels.
C13 = 1.003354835
CE_GRID = np.array([10., 20., 30., 40., 55., 70.])
PRIOR = np.array([30., 45., 22., 0.])  # intercept, depth, survival, precursor nuisance
IDENTITY_KNOBS = np.array([0., 0., 0., 0., 1.], dtype=np.float32)
KNOB_NAMES = (
    "offset_ppm_delta", "log_sigma_ppm_delta", "log_sigma_abs_delta",
    "noise_logit_delta", "objective_intensity_gamma",
)


@dataclass(frozen=True)
class ObservationSample:
    """Clean physical inputs and summaries independent of any candidate identities."""

    scan: np.ndarray
    ce: np.ndarray
    features: np.ndarray
    n_products: np.ndarray
    survival: np.ndarray
    weak: np.ndarray
    contrast: np.ndarray
    # One jitter estimate for each usable scan and mass bracket, so more
    # crowded scans cannot dominate a panel's acquisition comparison.
    abs_jitter: np.ndarray
    ppm_jitter: np.ndarray
    domain: np.ndarray | None = None
    source: str | None = None

    @property
    def usable(self) -> np.ndarray:
        return (self.n_products >= 4) & np.isfinite(self.features).all(axis=1)


@dataclass(frozen=True)
class CalibrationPatch:
    scan: np.ndarray
    ce: np.ndarray
    constant_ce: np.ndarray
    knobs: np.ndarray
    report: dict

    def subset(self, scan_ids: np.ndarray) -> CalibrationPatch:
        """Project one physical patch onto a constituent right or swap panel."""
        scans = _ids(scan_ids)
        positions = np.searchsorted(self.scan, scans)
        if np.any(positions >= len(self.scan)) or not np.array_equal(self.scan[positions], scans):
            raise ValueError("requested scan is outside the calibrated physical patch")
        return CalibrationPatch(scans, self.ce[positions], self.constant_ce[positions], self.knobs[positions],
                                self.report | {"projected_scans": len(scans)})

    def save(self, path: Path) -> None:
        # The replay consumes only numerical acquisition arrays.
        np.savez(path, scan=self.scan, ce=self.ce, constant_ce=self.constant_ce, knobs=self.knobs)


def _ids(scan_ids) -> np.ndarray:
    ids = np.asarray(scan_ids)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("physical scan IDs must be a vector of integers")
    return np.unique(ids.astype(np.int64, copy=False))


def _isotope_jitter(mz: np.ndarray, intensity: np.ndarray) -> tuple[float, float]:
    """Principal C13-compatible pairs on an already sorted subprecursor grid."""
    if len(mz) < 6:
        return np.nan, np.nan
    pos = np.searchsorted(mz, mz + C13)
    hi, lo = np.minimum(pos, len(mz) - 1), np.maximum(pos - 1, 0)
    dhi, dlo = mz[hi] - mz - C13, mz[lo] - mz - C13
    take_hi = np.abs(dhi) < np.abs(dlo)
    partner = np.where(take_hi, hi, lo)
    residual = np.where(take_hi, dhi, dlo)
    ratio = intensity[partner] / intensity
    # Tight plausibility and a faint +1 peak avoid treating the nearest
    # unrelated product as a calibrant. This remains a differential proxy.
    good = ((mz >= 55.) & (np.abs(residual) <= .006) &
            (intensity >= .05 * intensity.max()) & (ratio >= .015) & (ratio <= .55))
    low = good & (mz < 230.)
    high = good & (mz >= 280.)
    abs_jitter = float(np.median(np.abs(residual[low]))) if low.any() else np.nan
    ppm_jitter = float(np.median(np.abs(residual[high]) * 1.e6 / mz[high])) if high.any() else np.nan
    return abs_jitter, ppm_jitter


def _summarize(mz: np.ndarray, intensity: np.ndarray, precursor: float) -> tuple:
    if not np.isfinite(precursor) or precursor <= 1.:
        return (np.full(len(PRIOR), np.nan), 0, np.nan, np.nan, np.nan, np.nan, np.nan)
    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz >= 1.) & (intensity > 0.)
    mz, intensity = mz[valid], intensity[valid].astype(np.float64)
    tolerance = max(.01, 25.e-6 * precursor)
    products = mz < precursor - tolerance
    p_mz, p_it = mz[products], intensity[products]
    if len(p_mz) < 4:
        return (np.full(len(PRIOR), np.nan), len(p_mz), np.nan, np.nan, np.nan, np.nan, np.nan)
    anchors = intensity[np.abs(mz - precursor) <= tolerance]
    # A missing precursor may be deliberately cleared by acquisition or
    # preprocessing. It is censored evidence, never a measured zero.
    survival = float(anchors.sum() / (anchors.sum() + p_it.sum())) if len(anchors) else np.nan
    survival_term = .50 - np.sqrt(survival) if np.isfinite(survival) else 0.
    w = np.sqrt(p_it)
    depth = float(np.average(1. - p_mz / precursor, weights=w))
    features = np.array([1., depth - .35, survival_term, np.log(precursor / 400.)])
    # Count weak products and measure dynamic range in intensity-free units.
    # Neither identifies a detector floor without a reference assumption.
    rel = p_it / p_it.max()
    weak = float(np.mean(rel < .03))
    quantiles = np.quantile(np.log(rel), [.15, .85])
    contrast = float(quantiles[1] - quantiles[0])
    if np.any(np.diff(p_mz) < 0.):
        order = np.argsort(p_mz, kind="stable")
        p_mz, p_it = p_mz[order], p_it[order]
    abs_jitter, ppm_jitter = _isotope_jitter(p_mz, p_it)
    return features, len(p_mz), survival, weak, contrast, abs_jitter, ppm_jitter


def collect(raw, scan_ids) -> ObservationSample:
    """Read peak positions, intensities, measured precursor m/z and recorded CE."""
    scans = _ids(scan_ids)
    if not len(scans) or scans[0] < 0 or scans[-1] >= len(raw.precursor_mz):
        raise ValueError("scan selection is outside the observed acquisition store")
    measurements = [_summarize(*raw.peaks(int(s)), raw.precursor_mz[s]) for s in scans]
    features, count, survival, weak, contrast, abs_jitter, ppm_jitter = zip(*measurements, strict=True)
    source = getattr(raw, "path", None)
    domain = getattr(raw, "domain_id", None)
    return ObservationSample(scans, np.asarray(raw.ce[scans], dtype=np.float32).copy(),
                             np.stack(features), np.asarray(count), np.asarray(survival), np.asarray(weak),
                             np.asarray(contrast), np.asarray(abs_jitter), np.asarray(ppm_jitter),
                             np.asarray(domain)[scans] if domain is not None else None,
                             str(Path(source).resolve()) if source is not None else None)


def _single_energy(ce: np.ndarray) -> np.ndarray:
    """A calibration anchor has one distinct finite acquisition energy."""
    finite = np.isfinite(ce)
    low = np.min(np.where(finite, ce, np.inf), axis=1)
    high = np.max(np.where(finite, ce, -np.inf), axis=1)
    return np.where((low == high) & (low >= 5.) & (low <= 90.), low, np.nan).astype(np.float64)


def _energy_calibration(reference: ObservationSample | None) -> tuple[np.ndarray, float, float, int]:
    if reference is None:
        return PRIOR.copy(), 30., 11., 0
    metadata = _single_energy(reference.ce)
    keep = reference.usable & np.isfinite(metadata)
    n = int(keep.sum())
    if n < 32:
        return PRIOR.copy(), 30., 11., n
    x, y = reference.features[keep], metadata[keep]
    center = float(np.clip(np.median(y), CE_GRID[0], CE_GRID[-1]))
    prior = PRIOR.copy()
    prior[0] = center
    parameter = prior.copy()
    regularization = np.array([2., 15., 15., 16.])
    # Small Huber regression with physical sign constraints and the
    # preregistered prior. This reads reference acquisition metadata only.
    for _ in range(6):
        residual = np.abs(y - x @ parameter)
        weight = np.minimum(1., 10. / np.maximum(residual, 1.e-8))
        system = (x * weight[:, None]).T @ x + np.diag(regularization)
        target = x.T @ (weight * y) + regularization * prior
        parameter = np.linalg.solve(system, target)
        parameter = np.clip(parameter, [5., 0., 0., -20.], [90., 115., 60., 20.])
    spread = float(np.clip(1.4826 * np.median(np.abs(y - x @ parameter)), 8., 20.))
    return parameter, center, spread, n


def _effective_energy(sample: ObservationSample, parameter: np.ndarray, center: float, width: float) -> np.ndarray:
    quality = np.minimum(1., np.sqrt(sample.n_products / 16.))
    inferred = center + quality * (sample.features @ parameter - center)
    # Posterior mean on the physical grid, with broad uncertainty for sparse
    # scans and a weak middle prior. A center is not a calibrated vendor eV.
    local_width = width * (1.5 - .5 * quality)
    posterior = -.5 * ((inferred[:, None] - CE_GRID) / local_width[:, None]) ** 2
    posterior -= .125 * ((center - CE_GRID) / width) ** 2
    posterior -= np.max(posterior, axis=1, keepdims=True)
    weights = np.exp(posterior)
    return weights @ CE_GRID / weights.sum(axis=1)


def _sample_stat(values: np.ndarray) -> tuple[float | None, int]:
    valid = values[np.isfinite(values)]
    return (float(np.median(valid)) if len(valid) else None, len(valid))


def _observation(sample: ObservationSample, reference: ObservationSample | None) -> tuple[np.ndarray, dict]:
    params = IDENTITY_KNOBS.copy()
    target = {k: _sample_stat(getattr(sample, k)) for k in ("abs_jitter", "ppm_jitter", "weak", "contrast")}
    if reference is None:
        return params, {"target": target, "reference": None}
    ref = {k: _sample_stat(getattr(reference, k)) for k in target}
    for position, metric, floor in ((1, "ppm_jitter", .35), (2, "abs_jitter", 1.0e-4)):
        x, nx = target[metric]
        y, ny = ref[metric]
        if min(nx, ny) >= 24:
            # Jitter combines the errors of both ions and any centroiding.
            # Reference-relative change and shrinkage avoid reinterpreting it
            # as the model's absolute fragment mass sigma.
            params[position] = np.clip(.5 * np.log(max(x, floor) / max(y, floor)), -.28, .28)
    target_weak, nt = target["weak"]
    ref_weak, nr = ref["weak"]
    if min(nt, nr) >= 24:
        bounded = np.clip([target_weak, ref_weak], .025, .975)
        logits = np.log(bounded / (1. - bounded))
        params[3] = np.clip(.25 * (logits[0] - logits[1]), -.35, .35)
    x, nx = target["contrast"]
    y, ny = ref["contrast"]
    if min(nx, ny) >= 24 and min(x, y) >= .25:
        params[4] = np.exp(np.clip(.5 * np.log(y / x), -.10, .10))
    return params, {"target": target, "reference": ref}


def _masked_metadata(sample: ObservationSample, estimate: np.ndarray, prior: float) -> dict:
    y = _single_energy(sample.ce)
    keep = sample.usable & np.isfinite(y)
    if not keep.any():
        return {"scans": 0}
    x, y = estimate[keep], y[keep]
    varying = np.std(x) > 1.e-8 and np.std(y) > 1.e-8
    return {"scans": len(y), "inferred_mae": float(np.mean(np.abs(x - y))),
            "constant_mae": float(np.mean(np.abs(prior - y))),
            "pearson": float(np.corrcoef(x, y)[0, 1]) if varying else None}


def _coverage(sample: ObservationSample) -> dict:
    known = np.isfinite(sample.ce).any(axis=1)
    anchors = sample.usable & np.isfinite(_single_energy(sample.ce))
    group = {"all": np.ones(len(known), dtype=bool)}
    if sample.domain is not None:
        group |= {str(d): sample.domain == d for d in np.unique(sample.domain)}
    return {
        name: {"scans": int(take.sum()), "usable": int((take & sample.usable).sum()),
               "recorded_ce": int((take & known).sum()), "single_energy_anchors": int((take & anchors).sum()),
               "precursor_detected": int((take & np.isfinite(sample.survival)).sum())}
        for name, take in group.items()
    }


def build_patch(raw, scan_ids, *, reference: ObservationSample | None = None) -> CalibrationPatch:
    """Infer only missing CE and independently estimate conservative observation deltas.

    Candidate labels, formulae, spectra-to-candidate row joins and model
    scores never enter this path. The target panel is measured transductively.
    Its known CE is kept and used only to evaluate the acquisition proxy.
    """
    sample = collect(raw, scan_ids)
    if (reference is not None and sample.source is not None and sample.source == reference.source
            and np.intersect1d(sample.scan, reference.scan).size):
        raise ValueError("CE metadata reference shares physical scan ordinals with the target")
    coefficient, center, width, n_reference = _energy_calibration(reference)
    estimate = _effective_energy(sample, coefficient, center, width)
    fill = sample.usable & ~np.isfinite(sample.ce).any(axis=1)
    inferred, constant = sample.ce.copy(), sample.ce.copy()
    inferred[fill, 0], constant[fill, 0] = estimate[fill], center
    params, observation = _observation(sample, reference)
    report = {
        "scans": len(sample.scan), "recorded_ce": int(np.isfinite(sample.ce).any(axis=1).sum()),
        "inferred_ce": int(fill.sum()), "abstained_missing_ce": int((~fill & ~np.isfinite(sample.ce).any(axis=1)).sum()),
        "precursor_detected": int(np.isfinite(sample.survival).sum()),
        "reference_energy_anchors": n_reference,
        "energy_reference": "fixed grid prior" if n_reference < 32 else "pooled independent acquisition metadata",
        "target_domain_coverage": _coverage(sample),
        "reference_domain_coverage": _coverage(reference) if reference is not None else None,
        "ce_coefficients": coefficient.tolist(),
        "ce_grid": CE_GRID.tolist(), "ce_constant": center, "ce_width": width,
        "ce_quantiles": np.quantile(estimate[fill], [.1, .5, .9]).tolist() if fill.any() else None,
        "known_ce_masked": _masked_metadata(sample, estimate, center),
        "knob_names": list(KNOB_NAMES), "observation_knobs": params.tolist(), "observation": observation,
        "mass_offset": "unchanged: no independently verified absolute lock mass",
    }
    knobs = np.broadcast_to(params, (len(sample.scan), len(params))).copy()
    return CalibrationPatch(sample.scan, inferred, constant, knobs, report)
