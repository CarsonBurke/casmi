"""Replay both locked policies without source identifiers and issue two matched controls.

Only the routes and an aggregate receipt leave this process. The judge runs separately.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery.far_panel_replay import RELEASE, bound, check_binding, load
from scripts.discovery.far_proposer import (
    INDEX_SHA,
    SIGNAL,
    Search,
    _pair_ranges,
    _score,
    centroids,
    donor_cosines,
    ordered,
    owner_index,
    product,
    spectra,
    support,
)
from scripts.discovery.far_proposer_grammar import BASE, drawings, index, load_index, require, sha
from scripts.discovery.far_proposer_judge import DEST, ISSUED, lock

OUT = Path("data/tmp/bridge_checks_20261211")
Y = "ms2_normalized_intensities"
PHYSICAL = ("precursor_mz", "adduct", "ms2_mzs", Y)
POLICIES = ("query", "placebo", "visible", "precursor")


def shuffle_visible(scans):
    """Hold excluded peaks fixed. Positivity, norm, range and count in each window are conserved."""
    rng = np.random.default_rng(834731)
    stream = []
    for precursor, mz, y in scans.select("precursor_mz", "ms2_mzs", Y).iter_rows():
        mz, y = np.asarray(mz), np.asarray(y)
        keep = (mz > 12) & (mz < precursor - 1.5) & (y > 0)
        y[keep] = rng.permutation(y[keep])
        stream.append(y.tolist())
    return scans.with_columns(pl.Series(Y, stream, dtype=scans.schema[Y]))


def anonymous(scans):
    """Order, source IDs and auxiliary columns are disposable. The owner partition must survive."""
    _, groups = owner_index(scans)
    return scans.select(*PHYSICAL).with_columns(pl.Series("molecule_id", groups)).reverse()


def peak_overlap(query, fit, width=8):
    """No polarity or precursor filtering. Compare position and intensity runs across roles."""

    def fingerprints(scans):
        for mz, y in scans.select("ms2_mzs", Y).iter_rows():
            mz, y = np.asarray(mz), np.asarray(y)
            require(len(mz) == len(y) > 0 and np.isfinite(mz + y).all(), "malformed peaks")
            order = np.argsort(mz, kind="stable")
            peaks = np.column_stack((mz[order], y[order]))
            yield peaks.tobytes(), np.round(peaks * (1e4, 1e6)).astype("<i8")

    def segments(peaks):
        if len(peaks) >= width:
            # Adjacent sorted peaks, at 0.1 mDa and 1e-6 normalized intensity resolution.
            for run in np.lib.stride_tricks.sliding_window_view(peaks, width, axis=0):
                yield run.tobytes()

    full, pieces = {}, {}
    for i, (scan, peaks) in enumerate(fingerprints(query)):
        full.setdefault(scan, set()).add(i)
        for piece in segments(peaks):
            pieces.setdefault(piece, set()).add(i)
    whole, partial = set(), set()
    for scan, peaks in fingerprints(fit):
        if scan in full:
            whole.update(full[scan])
        for piece in segments(peaks):
            if piece in pieces:
                partial.update(pieces[piece])
    return {"identical_scans": len(whole), "shared_runs": len(partial), "width": width}


def rebuild(fit, owners):
    """Check that every side, list of donors, attachment prior and cosine input is reproducible."""
    names, groups = owner_index(fit)
    require(names.equals(owners["molecule_id"]), "fit owner mismatch")
    x = spectra(fit.select(*PHYSICAL))
    with np.load(DEST / SIGNAL[0]) as observed:
        expected = dict(data=x.data, indices=x.indices, indptr=x.indptr, owner=groups)
        require(set(observed) == set(expected), "spectral payload")
        for key, array in expected.items():
            require(np.array_equal(observed[key], array), "training spectrum drift")
    graphs = list(drawings(owners["smiles"]))
    require(all(g is not None for g in graphs), "missing donor")
    table, counts = index(graphs)
    require(table.equals(load_index(BASE, INDEX_SHA)), "foreign sides or training statistics")
    return table, counts, np.asarray([len(g[0]) for g in graphs], np.int32)


def ranking(spec, scans, cosine):
    """The precursor baseline retains the same side prevalence and bridge compatibility terms."""
    centres = centroids(scans)
    if not len(centres):
        return [], 0
    ranges, size = _pair_ranges(spec.mass, centres)
    donor = np.zeros_like(spec.prior) if cosine is None else np.maximum.reduceat(cosine[spec.idx], spec.off)
    side = spec.prior if cosine is None else spec.prior + support(scans, spec.grid)[spec.rep]
    scores, pairs = _score(ranges, size, spec.mass, centres, spec.atom, spec.allowed, side, donor)
    return ordered(scores, pairs, spec.drawings), size


def issue(scans, spec, size, *, expected=None, precursor=False):
    raw = anonymous(scans)
    names, _ = owner_index(raw)
    require(len(size) == len(names), "owner count")
    offer = np.full((len(names), 25), -1, np.int64)
    cosine = [None] * len(names) if precursor else donor_cosines(raw, DEST / SIGNAL[0])
    for q, group, row in zip(
        names, raw.partition_by("molecule_id", maintain_order=True), cosine, strict=True
    ):
        pairs, count = ranking(spec, group, row)
        require(count == size[q], "mass eligibility changed")
        if expected is not None:
            replay = [product(spec.drawings[a], spec.drawings[b]) for a, b in pairs]
            require(expected[q] == replay, "offer is not reconstructible from physical inputs")
        offer[q, : len(pairs)] = [a * len(spec.mass) + b for a, b in pairs]
    return offer


def main():
    scope = usage.Scope()
    files, size = lock()
    refs = bound(RELEASE)
    require(not OUT.exists(), "use a new output location")
    fit = load("fit/scans.parquet")
    table, counts, heavy = rebuild(fit, load("fit/owners.parquet"))
    spec = Search(table)
    routes = {}
    for name, path in files.items():
        check_binding(path, name, refs["outputs"])
        raw = load(name + "/test.parquet")
        roster, _ = owner_index(raw)
        response = pl.read_parquet(path)
        require(roster.equals(response["molecule_id"]), "issued roster")
        routes[name] = issue(raw, spec, size, expected=response["smiles"].to_list())
    raw = load("query/test.parquet")
    shuffled = shuffle_visible(raw)
    routes["visible"] = issue(shuffled, spec, size)
    routes["precursor"] = issue(raw, spec, size, precursor=True)
    require(set(routes) == set(POLICIES), "missing policy")
    overlap = peak_overlap(raw, fit)
    OUT.mkdir()
    np.savez_compressed(OUT / "routes.npz", heavy=heavy, **routes)
    report = {
        "release": RELEASE,
        "issued": ISSUED,
        "index": INDEX_SHA,
        "recomputed": counts,
        "replayed_per_arm": len(size),
        "changed_visible_scans": int((shuffled[Y] != raw[Y]).sum()),
        "overlap": overlap,
        "routes": sha(OUT / "routes.npz"),
        "policy_sha256": {k: hashlib.sha256(x.tobytes()).hexdigest() for k, x in routes.items()},
        "source": sha(Path(__file__)),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(OUT / "issue.json", report)
    print(sha(OUT / "issue.json"), report)


if __name__ == "__main__":
    main()
