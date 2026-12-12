"""Calibrate inventory and generated leaves on a common physical energy scale."""

from __future__ import annotations

import numpy as np

from casmi.inverse import conditional_innovation_price as physical
from casmi.inverse import conditional_native
from casmi.inverse.analog_memory_presence import Classes, _sum
from casmi.inverse.analog_memory_writer import corroboration


class Posterior:
    """Rows are owners, columns are DB, C, W. Padding has group -1 and zero physical energy.

    'base' is the complete measured catalogue prior followed by C/W offer log
    priors relative to the catalogue. Native is unscaled Structure energy.
    """

    def __init__(self, groups, native, base, absolute, alias, gain, settings):
        if groups.ndim != 2 or gain.ndim != 2:
            raise ValueError("unmatched offer axes")
        n, k = gain.shape
        width = groups.shape[1] - 2 * k
        pad = groups < 0
        if not (
            n
            and k
            and width > 0
            and len(groups) == n
            and groups.dtype.kind == "i"
            and (groups >= -1).all()
            and native.shape == base.shape == absolute.shape == groups.shape
            and native.dtype == absolute.dtype == np.float32
            and base.dtype == np.float64
            and np.isfinite(native).all()
            and np.isfinite(absolute).all()
            and not native[pad].any()
            and not absolute[pad].any()
            and np.isfinite(base[~pad]).all()
            and not base[pad].any()
            and alias.shape == (n, 2 * k)
            and alias.dtype.kind == "i"
            and np.isfinite(gain).all()
            and (gain >= 0).all()
        ):
            raise ValueError("bad proposal projection")
        a, b, sigma = map(float, settings)
        if not (0 <= a <= 1 and 0 <= b <= 1 and sigma == 0):
            raise ValueError("non-scalar calibration")
        self.settings = (a, b, sigma)
        self.native = native.astype(np.float64) * conditional_native.NATIVE
        self.absolute = absolute
        self.groups = groups
        self.base = base
        self.active = (~pad).copy()
        self.active[:, width:] &= alias >= 0
        self.gain = gain
        self.width, self.k = width, k
        self.wide = Classes.build(alias[:, k:], k)
        self.cross = Classes.build(alias, 2 * k)
        self.within = self.cross.conditioned(groups[:, width:])
        self.mixed = self.cross is not self.within
        # Each owner uses its own measured composition inventory.
        cap = max(int(groups.max()) + 1, 1)
        code = np.arange(n, dtype=np.int64)[:, None] * cap + groups
        measured = code[:, :width][self.active[:, :width]]
        covered = np.isin(code[:, width + k :], measured, kind="sort")
        self.covered = covered & self.active[:, width + k :]
        self.support = (~self.covered) | (gain > 0)
        self.between = absolute.astype(np.float64) - b * self.native
        self.within_effect = absolute.astype(np.float64) - a * self.native
        prior = np.where(self.active[:, :width], base[:, :width], -np.inf)
        self.free = _sum(prior, 1)[:, None]
        self.corrected = _sum(prior + self.between[:, :width], 1)[:, None]

    def _restore(self, before, active):
        """Compute one within-formula normalizer over every currently admitted leaf."""
        group = np.where(active, self.groups, -1)
        result = physical.price(group, self.native, before, self.absolute, self.settings)
        return np.where(active, result, -np.inf)

    def price(self, mode="external", limit=None):
        """Gate W prior to acquisition with early, and after its support estimate with external."""
        if mode not in ("db", "c", "cw", "raw", "free", "paths", "missing", "external", "early"):
            raise ValueError("unknown source law")
        w, k = self.width, self.k
        if limit is None:
            limit = k
        if not isinstance(limit, int) or not 0 < limit <= k:
            raise ValueError("unsupported exposure")
        stock = self.active.copy()
        stock[:, w + limit : w + k] = False
        stock[:, w + k + limit :] = False
        before = self.base.copy()
        c = stock[:, w : w + k]
        y = stock[:, w + k :]
        if mode == "db":
            c[:] = False
        before[:, w : w + k] += self.free
        if mode in ("db", "c"):
            y[:] = False
        else:
            if mode == "early":
                y &= self.support
            raw = before[:, w + k :]
            offered = np.where(y, raw, -np.inf)
            old = _sum(self.wide.distinct(offered), 1)
            new = _sum(self.wide.distinct(offered + self.between[:, w + k :]), 1)
            preserved = self.corrected + (old - new)[:, None]
            if mode == "cw":
                raw += preserved
            elif mode == "raw":
                raw += preserved + self.gain
            elif mode == "free":
                raw += self.free + self.gain
            else:
                raw[:] = corroboration(raw, self.gain, preserved, self.free)
            if mode in ("external", "missing"):
                y &= self.support if mode == "external" else ~self.covered
        # Collapse identical keys at the same composition using the corrected
        # conditional energy, then expose distinct charged forms together.
        within = before[:, w:] + self.within_effect[:, w:]
        keep = self.within.distinct(np.where(stock[:, w:], within, -np.inf))
        stock[:, w:] &= np.isfinite(keep)
        scores = self._restore(before, stock)
        if self.mixed:
            active = np.isfinite(self.cross.distinct(scores[:, w:]))
            changed = np.flatnonzero((active != stock[:, w:]).any(1))
            if len(changed):
                stock[:, w:] = active
                group = np.where(stock[changed], self.groups[changed], -1)
                values = physical.price(
                    group, self.native[changed], before[changed], self.absolute[changed], self.settings
                )
                scores[changed] = np.where(stock[changed], values, -np.inf)
        return scores
