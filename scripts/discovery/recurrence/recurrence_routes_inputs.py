"""Authenticated measurement-only surfaces for sparse recurrent paths."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import (
    fit_routes,
    fit_routes_bridge,
    fit_routes_two,
    observed_ion_tail,
    panel_spectra,
    path_scan_table,
    recurrence_routes_match,
    rel_ions,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PATHS = "971f9dc664767c0bea35b77e91b8ba53fbfe617e365905ff03b6b1096c67368f"


def fit():
    """Open the existing geometries and scan addresses. Never load targets or prices."""
    doc, columns = fit_routes_two.manifest(PATHS)
    first, spec = fit_routes_bridge._manifest(doc["binding"]["bridge"])
    fields = ("physical", "owner", "position", "index", "channel", "whole", "cut_off", "cuts", "mask")
    cols, _ = fit_routes_bridge._read(first, {k: spec[k] for k in fields}, {"axis", "bridge", "virtual"})
    rows = SimpleNamespace(**cols)
    second, _ = fit_routes_two._read(
        [c for c in columns if c.path.name in ("ring_off", "ring", "group")], None, min(4, grant())
    )
    info, scan_cols = path_scan_table.columns("fit")
    scans, peaks, retained = (scan_cols[k].read()[0] for k in ("scans", "peaks", "retained"))
    ions = rel_ions.load_fit()
    require(
        data.sha(rows.index) == doc["index"]
        and len(rows.owner) == len(rows.index)
        and np.array_equal(rows.index > 0, rows.position >= 0)
        and data.sha(ions.owners) == info["roster"]
        and data.sha(ions.values) == info["values"]
        and np.array_equal(ions.valid, retained >= 0)
        and scans[-1] == len(peaks) - 1
        and peaks[-1] == info["peaks"],
        "crossed retained address or geometry",
    )
    return SimpleNamespace(
        rows=rows,
        geometry=recurrence_routes_match.geometry(rows, SimpleNamespace(**second)),
        ions=ions,
        scans=scans,
        peaks=peaks,
        retained=retained,
        receipt=doc,
    )


def merge(batches):
    def together(k):
        return np.concatenate([getattr(b, k) for b in batches])

    def offsets(key):
        counts = np.concatenate([np.diff(getattr(b, key)) for b in batches])
        return np.r_[np.int32(0), counts.cumsum(dtype=np.int32)]

    names = (*panel_spectra.COLUMNS, "ce", "mz", "intensity")
    return panel_spectra.TrainingBatch(
        **{k: together(k) for k in names},
        owner_offsets=offsets("owner_offsets"),
        peak_off=offsets("peak_off"),
        _vocab=batches[0]._vocab,
    )


def local(source, selected, b):
    """Bind a detached contiguous or sparse FIT slice to the original virtual positions."""
    scans = b.owner_offsets.astype(np.int32, copy=False)
    peaks = b.peak_off.astype(np.int32, copy=False)
    lengths = np.diff(scans)
    physical = np.arange(len(b)) + np.repeat(source.scans[selected] - scans[:-1], lengths)
    require(
        np.array_equal(source.ions.owners[selected], b.owners)
        and np.array_equal(source.scans[selected + 1] - source.scans[selected], lengths)
        and np.array_equal(np.diff(peaks), source.peaks[physical + 1] - source.peaks[physical]),
        "different physical scans",
    )
    retained = source.retained[selected]
    disp = peaks[scans[:-1]] - source.peaks[source.scans[selected]]
    retained = np.where(retained >= 0, retained + disp[:, None], np.int32(-1))
    where = np.searchsorted(peaks[1:], np.maximum(0, retained), side="right")
    src = source.ions.values[selected]
    supported = retained >= 0
    require(
        np.array_equal(b.mz[retained[supported]].astype(np.float32), src[:, :, 0][supported])
        and np.array_equal((where - scans[:-1, None])[supported], src[:, :, 5][supported]),
        "changed raw peak coordinates",
    )
    rows = source.rows
    lo, hi = np.searchsorted(rows.owner, [selected, selected + 1])
    owners = np.repeat(np.arange(len(selected), dtype=np.int32), hi - lo)
    start = np.cumsum(hi - lo) - (hi - lo)
    take = np.arange(len(owners)) + np.repeat(lo - start, hi - lo)
    v = SimpleNamespace(
        source=SimpleNamespace(values=src, index=rows.physical[selected]),
        owner=owners,
        index=rows.index[take],
        position=rows.position[take],
        channel=rows.channel[take],
        whole=rows.whole,
    )
    # The 39839 projection supplies all retained addresses. Only missing
    # pair incidence and the original fractional-intensity denominator remain.
    pmz = b.precursor_mz.astype(np.float64, copy=False)
    mz = b.mz.astype(np.float64, copy=False)
    total = np.add.reduceat(b.intensity.astype(np.float64, copy=False), peaks[:-1])
    per = np.diff(peaks)
    fraction = (b.intensity / np.repeat(total, per)).astype(np.float32)
    flags = np.where(mz <= np.repeat(pmz, per) - 0.55, observed_ion_tail.FRAGMENT, 0).astype(np.uint8)
    flags[retained[supported]] |= observed_ion_tail.RETAINED
    _, pairs = observed_ion_tail._link(scans, peaks, pmz, mz, b.adduct_id, b.ce, flags, fraction)
    x = SimpleNamespace(scans=scans, peaks=peaks, total=total, retained=retained, pairs=pairs, flags=flags)
    return v, x, take


def sample(source, count=384):
    selected = fit_routes.select(count)
    parts = [batch for _, batch in fit_routes.blocks(selected)]
    batch = merge(parts)
    v, x, take = local(source, selected, batch)
    return v, x, batch, take
