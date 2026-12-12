"""Joint likelihood of one V35 reader arm's pre-mean candidate contrasts.

The experiment uses synthetic inputs only. No fitted parameters or priors
are loaded. An authenticated caller would supply complete raw scan groups
and the selected arm's scan-major output of live_model.score.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class Acquisition:
    """Physical identity and nested conditions. Payload excludes row and spectrum IDs."""

    identity: str
    payload: bytes
    channel: tuple[int, int, int]
    dose: tuple[float, ...]

    def __post_init__(self):
        if not (
            isinstance(self.identity, str)
            and self.identity.strip() == self.identity
            and self.identity
            and isinstance(self.payload, bytes)
            and self.payload
            and isinstance(self.channel, tuple)
            and len(self.channel) == 3
            and all(type(x) is int for x in self.channel)
            and min(self.channel[:2]) >= 0
            and self.channel[2] != 0
            and isinstance(self.dose, tuple)
            and all(np.isfinite(x) and x > 0 for x in self.dose)
            and tuple(sorted(set(self.dose))) == self.dose
        ):
            raise ValueError("Unresolved acquisition identity or conditions")


def _ids(a, size=None):
    a = np.asarray(a)
    if a.ndim != 1 or a.dtype != np.int64 or (a < 0).any() or (size is not None and len(a) != size):
        raise ValueError("Invalid integer axis")
    return a


def measurements(spectra, identities):
    """Hash the retained physical bytes once per packed scan on the original sparse axis.

    Use stable pre-packing IDs when available. Repeated IDs with inconsistent
    measurements, or identical physical arrays with conflicting metadata, are
    ambiguous and rejected within an owner. Grouping ignores library and order.
    """
    n = len(spectra.kept)
    off = _ids(spectra.off, n + 1)
    mz = np.asarray(spectra.mz, dtype="<f8")
    w = np.asarray(spectra.w, dtype="<f8")
    if (
        isinstance(identities, (bytes, str))
        or len(identities) != n
        or off[0] != 0
        or off[-1] != len(mz)
        or (np.diff(off) < 0).any()
        or mz.ndim != 1
        or mz.shape != w.shape
        or not np.isfinite(mz).all()
        or not np.isfinite(w).all()
        or (w < 0).any()
        or np.shape(spectra.precursor_mz) != (n,)
        or np.ndim(spectra.ce) != 2
        or len(spectra.ce) != n
        or any(
            np.shape(a) != (n,) or np.asarray(a).dtype.kind not in "iu"
            for a in (spectra.domain_id, spectra.adduct_id, spectra.charge)
        )
    ):
        raise ValueError("Incomplete packed acquisition axes")
    result = [None] * n
    for i in np.flatnonzero(spectra.kept):
        precursor = spectra.precursor_mz[i]
        if not np.isfinite(precursor) or precursor <= 0:
            raise ValueError("Invalid precursor mass")
        h = hashlib.sha256(np.asarray(precursor, dtype="<f8").tobytes())
        sl = slice(off[i], off[i + 1])
        h.update(mz[sl].tobytes())
        h.update(w[sl].tobytes())
        channel = (int(spectra.domain_id[i]), int(spectra.adduct_id[i]), int(spectra.charge[i]))
        row = spectra.ce[i]
        levels = np.unique(row[np.isfinite(row) & (row > 0)])
        result[i] = Acquisition(identities[i], h.digest(), channel, tuple(levels.tolist()))
    return tuple(result)


@dataclass(frozen=True, init=False, eq=False)
class Design:
    """Per-owner scan axis. An input alias maps to the same latent recording."""

    first: np.ndarray
    index: np.ndarray
    setting: np.ndarray
    channel: np.ndarray

    def __init__(self, scans):
        scans = tuple(scans)
        seen_id, content = {}, {}
        for i, scan in enumerate(scans):
            if not isinstance(scan, Acquisition):
                raise ValueError("Missing physical scan")
            if seen_id.setdefault(scan.identity, scan.payload) != scan.payload:
                raise ValueError("Conflicting physical records for repeated acquisition")
            item = (scan.channel, scan.dose, i)
            if content.setdefault(scan.payload, item)[:2] != item[:2]:
                raise ValueError("Inconsistent metadata for a copied spectrum")
        if not content:
            raise ValueError("Empty acquisition group")
        # Canonical physical order keeps floating reductions independent of scan order.
        keys = sorted(content)
        unique = {k: i for i, k in enumerate(keys)}
        settings, channels = {}, {}
        dose, channel = [], []
        for k in keys:
            c, d, _ = content[k]
            if (c, d) not in settings:
                settings[c, d] = len(settings)
                channel.append(channels.setdefault(c, len(channels)))
            dose.append(settings[c, d])
        for field, values in (
            ("first", [content[k][2] for k in keys]),
            ("index", [unique[scan.payload] for scan in scans]),
            ("setting", dose),
            ("channel", channel),
        ):
            arr = np.asarray(values, dtype=np.int64)
            arr.flags.writeable = False
            object.__setattr__(self, field, arr)

    def contrasts(self, scores):
        """Preserve all candidates. Optional leading axes are independent owners."""
        if (
            not isinstance(scores, np.ndarray)
            or scores.dtype != np.float64
            or scores.ndim < 2
            or scores.shape[-2] != len(self.index)
            or not 1 <= scores.shape[-1] <= 42
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Incomplete scan-by-candidate logits")
        x = scores[..., self.first, :]
        if len(self.first) < len(self.index) and not np.array_equal(x[..., self.index, :], scores):
            raise ValueError("Conflicting logits for identical acquisitions")
        with np.errstate(over="raise", invalid="raise"):
            return x - x.mean(axis=-1, keepdims=True)


@dataclass(frozen=True)
class Model:
    signal: float
    owner: float
    channel: float
    dose: float
    noise: float

    def __post_init__(self):
        if (
            not np.isfinite([self.signal, self.owner, self.channel, self.dose, self.noise]).all()
            or min(self.owner, self.channel, self.dose) < 0
            or self.noise <= 0
        ):
            raise ValueError("Invalid covariance or signal")

    def precision(self, design):
        """C⁻¹1 on unique scans by three nested rank-one updates, linear in scan count."""
        d, c = design.setting, design.channel
        count = np.bincount(d)
        within = 1 / (self.noise + self.dose * count)
        per_channel = np.bincount(c, weights=within * count)
        given_owner = within / (1 + self.channel * per_channel[c])
        weights = given_owner[d] / (1 + self.owner * (given_owner @ count))
        if not np.isfinite(weights).all() or not (weights > 0).all():
            raise ValueError("Invalid conditional precision")
        return weights

    def likelihood(self, design, scores):
        """Centered log likelihood and expected true vs rival log likelihood advantage."""
        x = design.contrasts(scores)
        precision = self.precision(design)
        result = (self.signal * precision) @ x
        information = self.signal**2 * precision.sum() if x.shape[-1] > 1 else 0.0
        if not np.isfinite(result).all() or not np.isfinite(information):
            raise ValueError("Nonfinite joint contrast")
        return result, information


def _group_sum(x, index):
    out = np.zeros((int(index.max()) + 1, *x.shape[1:]))
    np.add.at(out, index, x)
    return out


def _moments(design, residual):
    """Owner-normalized residual products by the most specific shared effect.

    Squared group sums minus finer squared sums give ordered pair products
    across the finer groups without materializing a scan-by-scan matrix.
    """
    n, scans, width = residual.shape
    x = residual.transpose(1, 0, 2)
    by_dose = _group_sum(x, design.setting)
    by_channel = _group_sum(by_dose, design.channel)
    count = np.bincount(design.setting)
    channel_count = _group_sum(count, design.channel)
    norms = [np.vdot(a, a) for a in (by_channel.sum(axis=0), by_channel, by_dose, x)]
    pairs = np.array([scans**2, channel_count @ channel_count, count @ count, scans])
    pairs = pairs - np.r_[pairs[1:], 0]
    products = norms - np.r_[norms[1:], 0.0]
    valid = pairs > 0
    return np.divide(products, pairs * (width - 1), out=np.zeros(4), where=valid), n * valid


def fit(batches):
    """Fit one reader arm on labeled batches of owners sharing a relative design.

    Each entry is (design, float64[owners, scans, drawings], int64[owners]).
    Every owner contributes once to each estimable moment. The caller supplies
    training-only examples with a present answer and at least two drawings.
    """
    from scipy.optimize import nnls

    batches = tuple(batches)
    total = count = 0
    for design, scores, target in batches:
        x = design.contrasts(scores)
        target = _ids(target, len(x))
        k = x.shape[-1]
        if x.ndim != 3 or not len(x) or k < 2 or (target >= k).any():
            raise ValueError("Invalid training choice or missing answer")
        total += x[np.arange(len(x)), :, target].mean(axis=1).sum() * (k / (k - 1))
        count += len(x)
    if not count:
        raise ValueError("Empty training data")
    signal = total / count
    moments, support = np.zeros((2, 4))
    for design, scores, target in batches:
        residual = design.contrasts(scores)
        residual += signal / scores.shape[-1]
        residual[np.arange(len(scores)), :, target] -= signal
        numer, weight = _moments(design, residual)
        moments += numer
        support += weight
    if not (support > 0).all():
        raise ValueError("Unidentified covariance components")
    # Nonnegative variance increments are equivalent to ordered moments.
    root = np.sqrt(support)
    variances = nnls(root[:, None] * np.tri(4), moments / root)[0]
    if variances[-1] <= np.finfo(float).eps * variances.sum():
        raise ValueError("Unidentified independent noise")
    return Model(float(signal), *map(float, variances))


class BlockResult(NamedTuple):
    scores: np.ndarray
    unique_scans: np.ndarray
    information: np.ndarray


def score_block(model, scores, block, start, order, *, groups, slot_owner, slot_rows, scans):
    """Consume one live_model.score arm after grid.project and before grid.means.

    Pass the original scan groups and slot arrays to detect partial owners.
    Assign the returned vectors at block.slots. Unsupported slots retain NaN.
    Information is the expected log likelihood advantage over any fixed rival.
    """
    owners = _ids(slot_owner)
    rows = _ids(slot_rows, len(owners))
    slots = _ids(block.slots)
    off = _ids(block.off, len(slots) + 1)
    ids = _ids(block.ids)
    graphs = _ids(block.rows, len(ids))
    order = _ids(order, len(ids))
    active_ids = np.unique(ids)
    start = _ids(start, len(active_ids) + 1)
    if (
        not len(slots)
        or (slots >= len(rows)).any()
        or (owners >= len(groups)).any()
        or off[0]
        or off[-1] != len(ids)
        or np.any(np.diff(off) < 0)
        or start[0]
        or not isinstance(scores, np.ndarray)
        or scores.dtype != np.float64
        or scores.shape != (start[-1],)
        or np.any(np.diff(start) <= 0)
        or not np.isfinite(scores).all()
        or (ids >= len(scans)).any()
    ):
        raise ValueError("Invalid native scan or drawing axes")
    wanted = owners[slots]
    count = np.bincount(owners, minlength=len(groups))
    unique, begins, sizes = np.unique(wanted, return_index=True, return_counts=True)
    if (
        np.any(np.diff(wanted) < 0)
        or len(np.unique(slots)) != len(slots)
        or not np.array_equal(sizes, count[unique])
    ):
        raise ValueError("Incomplete owner roster")
    result = np.full(len(slots), np.nan)
    observed = np.zeros(len(slots), dtype=np.int64)
    info = np.zeros(len(slots))
    visited = np.zeros(len(active_ids), dtype=bool)
    size_per_slot = np.diff(off)
    for owner, begin, size in zip(unique, begins, sizes, strict=True):
        raw_group = groups[owner]
        group = _ids(raw_group) if len(raw_group) else np.empty(0, dtype=np.int64)
        ix = slice(begin, begin + size)
        if not np.all(size_per_slot[ix] == len(group)):
            raise ValueError("Incomplete slot measurements")
        if not len(group):
            continue
        drawing, inverse = np.unique(rows[slots[ix]], return_inverse=True)
        scan = np.searchsorted(active_ids, group)
        span = slice(off[begin], off[begin + size])
        if (
            len(np.unique(group)) != len(group)
            or (scan >= len(active_ids)).any()
            or visited[scan].any()
            or not np.array_equal(active_ids[scan], group)
            or np.any(start[scan + 1] - start[scan] != len(drawing))
            or not np.all(ids[span].reshape(size, -1) == group)
            or not np.all(graphs[span].reshape(size, -1) == rows[slots[ix], None])
            or not np.array_equal(order[span].reshape(size, -1), start[scan] + inverse[:, None])
        ):
            raise ValueError("Inconsistent scan-major grid")
        visited[scan] = True
        design = Design([scans[i] for i in group])
        x = scores[start[scan, None] + np.arange(len(drawing))]
        pooled, info[ix] = model.likelihood(design, x)
        result[ix] = pooled[inverse]
        observed[ix] = len(design.first)
    if not visited.all() or not np.isfinite(info).all():
        raise ValueError("Missing scan or nonfinite information")
    return BlockResult(result, observed, info)
