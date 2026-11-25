"""Measure candidate-independent isotope-like peak spacing on sealed clean-z scans."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest

C3 = Path("tmp/c3_search_20261124/inputs")
DIAGNOSIS = Path("tmp/c3_formula_20261125/diagnosis/stage/stage.json")
FITTED = Path("tmp/c3_formula_fit_20261125/read/read.json")
POOLS = {"z_np": 204, "z_other": 534}
SHIFTS = {"m1": 1.003354835, "m2_heavy": 1.997, "m2_c2": 2.00670967}
SIDEBANDS = (0., -.027, -.039, .027, .039)
PAIR_TOL = .003
ANCHOR_BASE_FRACTION = .05
SATELLITE_RATIO = (.005, .80)
ANCHORS = ("precursor", "fragment")


def _matches(mz: np.ndarray, weight: np.ndarray, anchors: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target = mz[anchors, None] + offsets
    right = np.minimum(np.searchsorted(mz, target), len(mz) - 1)
    left = np.maximum(right - 1, 0)
    rows = np.where(abs(mz[left] - target) <= abs(mz[right] - target), left, right)
    base = weight[anchors, None]
    ratio = weight[rows] / base
    pairs = (abs(mz[rows] - target) <= PAIR_TOL) & (ratio >= SATELLITE_RATIO[0]) & (ratio <= SATELLITE_RATIO[1])
    # Count a satellite once per scan, channel and offset, even in a dense peak cluster.
    mass = [weight[np.unique(rr[keep])].sum() for rr, keep in zip(rows.T, pairs.T, strict=True)]
    shape = (len(SHIFTS), len(SIDEBANDS))
    return pairs.any(axis=0).reshape(shape), np.array(mass).reshape(shape)


def _scan_summary(data: Path, scans: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    root = data / "corpus/spectra_store"
    mz, intensity, ptr = (np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                          for name in ("mz", "intensity", "peak_off"))
    shape = (len(scans), len(ANCHORS), len(SHIFTS), len(SIDEBANDS))
    hits = np.zeros(shape, dtype=bool)
    satellite = np.zeros(shape, dtype=np.float64)
    availability = np.zeros((len(scans), 3), dtype=bool)
    offsets = (np.array(tuple(SHIFTS.values()))[:, None] + SIDEBANDS).ravel()
    physical = hashlib.sha256()
    for i, (row, precursor) in enumerate(scans.select("spectrum_row", "precursor_mz").iter_rows()):
        lo, hi = ptr[row:row + 2]
        m = np.asarray(mz[lo:hi], dtype="<f8")
        w = np.asarray(intensity[lo:hi], dtype="<f8")
        physical.update(np.array([row, len(m)], dtype="<i8").tobytes())
        physical.update(m.tobytes())
        physical.update(w.tobytes())
        valid = np.isfinite(m) & np.isfinite(w) & (w > 0)
        m, w = m[valid], w[valid]
        if not len(m):
            continue
        if np.any(np.diff(m) < 0):
            order = np.argsort(m, kind="stable")
            m, w = m[order], w[order]
        w /= w.sum()
        anchors = w >= ANCHOR_BASE_FRACTION * w.max()
        pre = np.flatnonzero(anchors & (abs(m - precursor) <= max(.005, 20e-6 * precursor)))
        if pre.size:
            pre = pre[[w[pre].argmax()]]
        frag = np.flatnonzero(anchors & (m < precursor - 3.))
        availability[i] = pre.size > 0, frag.size > 0, ((m >= precursor + .85) & (m <= precursor + 2.2)).any()
        for loc, base in enumerate((pre, frag)):
            hits[i, loc], satellite[i, loc] = _matches(m, w, base, offsets)
    return hits, satellite, availability, physical.hexdigest()


def census(data: Path, stage: Path, fitted: Path) -> dict:
    c3 = data / C3 / "manifest.json"
    c3_meta = read_json(c3)
    panels = c3.with_name("panels.json")
    require_digest(panels, c3_meta["inputs"][str(panels.resolve())])
    panel_queries = read_json(panels)["outputs"]["queries.parquet"]
    roster = require_digest(panels.with_name("queries.parquet"), {key: panel_queries[key] for key in ("bytes", "sha256")})
    queries = (pl.read_parquet(roster, columns=["panel", "qid", "pool", "spectra"])
               .filter(panel="clean_z").drop("panel").sort("qid"))
    if queries["qid"].is_duplicated().any() or dict(queries.group_by("pool").len().iter_rows()) != POOLS:
        raise ValueError("the sealed clean-z bag denominator changed")

    diagnosis = read_json(stage)
    require_digest(c3, diagnosis["inputs"]["c3"])
    meta = require_digest(data / "corpus/spectra_store/meta.parquet", diagnosis["config"]["catalogue"]["precursors"])
    tape = require_digest(stage.with_name("scans.parquet"), diagnosis["outputs"]["scans.parquet"])
    scans = pl.read_parquet(tape, columns=["qid", "spectrum_row", "precursor_mz", "charge", "scan_status"]).sort("spectrum_row")
    ledger = (queries.explode("spectra", empty_as_null=False).rename({"spectra": "spectrum_row"})
              .select("qid", "spectrum_row").sort("spectrum_row"))
    if (not ledger.equals(scans.select(ledger.columns)) or scans.height != 2282 or scans["spectrum_row"].is_duplicated().any()
            or scans["charge"].abs().min() != 1 or scans["charge"].abs().max() != 1
            or not (scans["scan_status"] == "usable").all() or not scans["precursor_mz"].is_finite().all()
            or scans["precursor_mz"].min() <= 0):
        raise ValueError("the census requires the 2,282 sealed singly charged physical scans")
    hits, satellite, availability, peak_digest = _scan_summary(data, scans)

    # Held ranks enter only the final aggregation, after every peak pair is fixed.
    fit_meta = read_json(fitted)
    labels = require_digest(fitted.with_name("per-query.parquet"), fit_meta["outputs"]["per-query.parquet"])
    ranks = pl.read_parquet(labels, columns=["qid", "pool", "fitted"]).sort("qid")
    if not ranks.select("qid", "pool").equals(queries.select("qid", "pool")):
        raise ValueError("the sealed fitted ranks must cover exactly the census bags")
    results = []
    for (pool,), panel in ranks.group_by("pool", maintain_order=True):
        top5 = (panel["fitted"] <= 5).fill_null(False)
        for scope, bags in (("all", panel), ("fitted_top5_hit", panel.filter(top5)), ("fitted_top5_miss", panel.filter(~top5))):
            take = scans["qid"].is_in(bags["qid"].implode()).to_numpy()
            qids = scans["qid"].to_numpy()[take]
            cuts = []
            for loc, anchor in enumerate(ANCHORS):
                for j, isotope in enumerate(SHIFTS):
                    present, weights = hits[take, loc, j], satellite[take, loc, j]
                    right = present[:, 0]
                    cuts.append({"anchor": anchor, "offset": isotope, "right_scans": int(right.sum()),
                                 "sideband_mean_scans": float(present[:, 1:].sum(axis=0).mean()),
                                 "right_bags": int(len(np.unique(qids[right]))),
                                 "right_mean_tic_fraction": float(weights[:, 0].mean()),
                                 "sideband_mean_tic_fraction": float(weights[:, 1:].mean())})
            results.append({"pool": pool, "scope": scope, "bags": len(bags), "scans": int(take.sum()),
                            "scans_with_precursor_anchor": int(availability[take, 0].sum()),
                            "scans_with_fragment_anchor": int(availability[take, 1].sum()),
                            "scans_with_peaks_above_precursor": int(availability[take, 2].sum()), "offsets": cuts})

    return receipt.receipt({"c3": c3, "panels": panels, "roster": roster, "diagnosis": stage, "scan_tape": tape,
                            "corpus_metadata": meta, "fitted": fitted, "fitted_ranks": labels}, {
        "format": "c3-isotope-spacing-census-v1", "scan_count": len(scans), "ordered_peak_bytes_sha256": peak_digest,
        "peak_digest_contract": "scan ordinal, raw peak count, raw masses, raw intensities, canonical LE 64-bit",
        "isotope_like_offsets_da": SHIFTS, "sidebands_da": SIDEBANDS[1:], "pair_tolerance_da": PAIR_TOL,
        "anchor_min_base_peak_fraction": ANCHOR_BASE_FRACTION, "satellite_intensity_ratio_bounds": SATELLITE_RATIO,
        "precursor_anchor_tolerance": "max(5 mDa, 20 ppm)", "fragment_anchor_ceiling": "precursor − 3 Da",
        "process": usage.process(), "summary": results,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--stage", type=Path, default=DIAGNOSIS)
    parser.add_argument("--fitted", type=Path, default=FITTED)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = census(args.data, args.data / args.stage, args.data / args.fitted)
    if args.out is None:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        receipt.write(args.out, result)


if __name__ == "__main__":
    main()
