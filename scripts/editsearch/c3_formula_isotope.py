"""Add observed isotope-envelope cues to a sealed C3 formula feature tape."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.chem import ELEMENTS, formula_vector, parse_adduct
from casmi.forward.isotopes import C13_DELTA, ISOTOPES, NUCLIDES
from casmi.generate.formula_score import select_peaks
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_formula_fit_features import BAGS, FORMAT, ROSTER_FORMAT, VIEWS, _files
from scripts.editsearch.c3_formula_rank import _diagnosis, _physical
from scripts.editsearch.c3_macro_inputs import CORPUS_META
from scripts.editsearch.c3_neighbor_inputs import C3

CHEM = [f"chem_{element}" for element in ELEMENTS]
FEATURES = (
    "ms2_iso_precursor_m1_ratio",
    "ms2_iso_precursor_m1_log_residual",
    "ms2_iso_precursor_m1_abs_residual",
    "ms2_iso_precursor_m2_ratio",
    "ms2_iso_precursor_m2_log_residual",
    "ms2_iso_precursor_m2_abs_residual",
    "ms2_iso_precursor_m2_heavy_abs_residual",
    "ms2_iso_fragment_m1_ratio",
    "ms2_iso_fragment_m1_excess",
)
RADIUS = .003  # Da, matching the centroid spacing census
SIDEBAND = .030  # Da
HEAVY_BOUNDARY = 2.001
CENTROID_GAP = .001
FLOOR = .025
ROOT_PPM = 30.
ROOT_STRENGTH = .02
FRAGMENT_STRENGTH = .05
MIN_RATIO = .005
MAX_FRAGMENT_RATIO = .8
MAX_PRECURSOR_RATIO = 4.
ORDER1 = (0.9968, 1.0064)
ORDER2 = (1.9936, 2.0128)


def _resolved_band(delta: float) -> int | None:
    if delta <= HEAVY_BOUNDARY - CENTROID_GAP:
        return 0
    if delta >= HEAVY_BOUNDARY + CENTROID_GAP:
        return 1
    return None


def _split_second_order() -> tuple[np.ndarray, list[tuple[int, int, int, float]]]:
    """Distribute M+2 ratios over the same windows as resolved centroids."""
    direct = np.zeros((2, len(ELEMENTS)))
    single = []
    for i, element in enumerate(ELEMENTS):
        nuclides = NUCLIDES.get(element)
        if not nuclides:
            continue
        middle, abundance = nuclides[0]
        for mass, weight in nuclides[1:]:
            delta = mass - middle
            if round(delta) == 1:
                single.append((i, delta, weight / abundance))
            elif round(delta) == 2 and (band := _resolved_band(delta)) is not None:
                direct[band, i] += weight / abundance
    pairs = []
    for k, (i, di, wi) in enumerate(single):
        for j, dj, wj in single[k:]:
            band = _resolved_band(di + dj)
            if band is not None:
                pairs.append((band, i, j, wi * wj / (2 if i == j else 1)))
    return direct, pairs


RESOLVED_DIRECT, RESOLVED_PAIRS = _split_second_order()


def expected(counts: np.ndarray, split: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Natural satellite ratios and optional heavy fraction of the resolved M+2 bands."""
    m1 = counts @ ISOTOPES[:, 0]
    m2 = counts @ ISOTOPES[:, 4] + .5 * (m1**2 - counts @ ISOTOPES[:, 2])
    if not split:
        return m1, m2, None
    resolved = counts @ RESOLVED_DIRECT.T
    for band, a, b, weight in RESOLVED_PAIRS:
        resolved[:, band] += weight * counts[:, a] * (counts[:, b] - (a == b))
    total = resolved.sum(axis=1)
    fraction = np.divide(resolved[:, 0], total, out=np.zeros_like(total), where=total > 0)
    return m1, m2, fraction


def _band(mz: np.ndarray, lo: float, hi: float) -> slice:
    left = mz.searchsorted(lo)
    right = mz.searchsorted(hi, side="right")
    return slice(left, right)


def _satellite(mz: np.ndarray, signal: np.ndarray, anchor: float, abundance: float,
               delta: tuple[float, float], *, upper: float) -> tuple[float, slice]:
    lo, hi = anchor + delta[0] - RADIUS, anchor + delta[1] + RADIUS
    band = _band(mz, lo, hi)
    real = signal[band].sum()
    sham = max(signal[_band(mz, lo - SIDEBAND, hi - SIDEBAND)].sum(),
               signal[_band(mz, lo + SIDEBAND, hi + SIDEBAND)].sum())
    ratio = (real - sham) / abundance
    if ratio < MIN_RATIO or ratio > upper:
        return np.nan, band
    return float(ratio), band


def _precursor(mz: np.ndarray, signal: np.ndarray, pmz: float, high_res: bool) -> tuple[float, float, float]:
    width = ROOT_PPM * 1e-6 * pmz
    window = _band(mz, pmz - width, pmz + width)
    if window.start == window.stop:
        return np.nan, np.nan, np.nan
    index = window.start + signal[window].argmax()
    abundance = signal[index]
    if abundance < ROOT_STRENGTH * signal.max():
        return np.nan, np.nan, np.nan
    anchor = mz[index]
    m1, _ = _satellite(mz, signal, anchor, abundance, ORDER1, upper=MAX_PRECURSOR_RATIO)
    m2, band = _satellite(mz, signal, anchor, abundance, ORDER2, upper=MAX_PRECURSOR_RATIO)
    fraction = np.nan
    if high_res and np.isfinite(m2):
        peak = mz[band] - anchor
        intensity = signal[band]
        heavy = intensity[peak <= HEAVY_BOUNDARY - CENTROID_GAP].sum()
        light = intensity[peak >= HEAVY_BOUNDARY + CENTROID_GAP].sum()
        # Two independent centroids are required. Do not assign a blended or missing M+2 centroid to a sub-band.
        if heavy >= MIN_RATIO * abundance and light >= MIN_RATIO * abundance and heavy + light >= .9 * intensity.sum():
            fraction = heavy / (heavy + light)
    return m1, m2, float(fraction)


def _fragment(mz: np.ndarray, signal: np.ndarray, upper: float) -> float:
    maximum = signal.max()
    useful = (signal >= FRAGMENT_STRENGTH * maximum) & (mz >= 30.) & (mz + C13_DELTA + RADIUS < upper - 1.6)
    observed = []
    for index in np.flatnonzero(useful):
        anchor = mz[index]
        # A satellite is considered once, starting from the lower member of a plausible envelope.
        earlier = signal[_band(mz, anchor - C13_DELTA - RADIUS, anchor - C13_DELTA + RADIUS)]
        if earlier.size and signal[index] <= MAX_FRAGMENT_RATIO * earlier.max():
            continue
        ratio, _ = _satellite(mz, signal, anchor, signal[index], (C13_DELTA, C13_DELTA), upper=MAX_FRAGMENT_RATIO)
        if np.isfinite(ratio):
            observed.append(ratio)
    # The largest qualified ratio supplies weak capacity evidence. Fragment isolation can suppress satellites.
    return max(observed, default=np.nan)


def observe(mz: np.ndarray, signal: np.ndarray, pmz: float, high_res: bool, upper: float) -> np.ndarray:
    valid = np.isfinite(mz) & np.isfinite(signal) & (signal > 0)
    if not np.any(valid):
        return np.full(4, np.nan)
    mz, signal = mz[valid], signal[valid].astype(np.float64)
    if np.any(mz[1:] < mz[:-1]):
        order = np.argsort(mz)
        mz, signal = mz[order], signal[order]
    return np.asarray([*_precursor(mz, signal, pmz, high_res), _fragment(mz, signal, upper)])


@cache
def _delta(adduct: str) -> tuple[int, np.ndarray]:
    ion = parse_adduct(adduct)
    if ion is None:
        raise ValueError(f"Unsupported signed isotope adduct {adduct}")
    return ion.n_mol, formula_vector(dict(ion.delta)).astype(np.float64)


def _score(counts: np.ndarray, observed: list[tuple[str, np.ndarray]]) -> np.ndarray:
    totals = np.zeros((len(counts), len(FEATURES)), dtype=np.float64)
    coverage = np.zeros(totals.shape, dtype=np.int16)
    for adduct, (root1, root2, sub_band, frag1) in observed:
        if not np.any(np.isfinite((root1, root2, sub_band, frag1))):
            continue
        copies, delta = _delta(adduct)
        ion = copies * counts + delta
        valid = np.all(ion >= 0, axis=1)
        m1, m2, heavy_fraction = expected(np.maximum(ion, 0.), np.isfinite(sub_band))
        measured = []
        if np.isfinite(root1):
            residual = np.log(root1 + FLOOR) - np.log(m1 + FLOOR)
            measured.extend([(0, root1), (1, residual), (2, abs(residual))])
        if np.isfinite(root2):
            residual = np.log(root2 + FLOOR) - np.log(np.maximum(m2, 0.) + FLOOR)
            measured.extend([(3, root2), (4, residual), (5, abs(residual))])
        if heavy_fraction is not None:
            measured.append((6, abs(sub_band - heavy_fraction)))
        if np.isfinite(frag1):
            excess = np.maximum(0., np.log(frag1 + FLOOR) - np.log(m1 + FLOOR))
            measured.extend([(7, frag1), (8, excess)])
        for col, value in measured:
            totals[:, col] += np.where(valid, value, 0.)
            coverage[:, col] += valid
    return np.divide(totals, coverage, out=np.full(totals.shape, np.nan, dtype=np.float32), where=coverage > 0)


def _append(table: pl.DataFrame, observations: dict) -> pl.DataFrame:
    qid = table["qid"].to_numpy()
    counts = table.select(CHEM).to_numpy().astype(np.float64)
    edges = np.r_[0, np.flatnonzero(qid[1:] != qid[:-1]) + 1, len(qid)]
    result = np.full((len(table), len(FEATURES)), np.nan, dtype=np.float32)
    for begin, end in zip(edges[:-1], edges[1:], strict=True):
        if begin < end and (obs := observations.get(qid[begin])):
            result[begin:end] = _score(counts[begin:end], obs)
    return table.with_columns(pl.Series(name, result[:, i], nan_to_null=True) for i, name in enumerate(FEATURES))


def _raw_digest(selected: pl.DataFrame, scans: pl.DataFrame, pairs: pl.DataFrame, array, menu: pl.DataFrame) -> str:
    """Reproduce the base scorer's ordered per-batch hash of selected raw arrays."""
    off, mass, intensity = array
    digests = hashlib.sha256()
    with_menu = set(menu["qid"])
    for batch in selected.iter_slices(BAGS):
        qids = list(batch["qid"])
        if with_menu.isdisjoint(qids):
            continue
        rows = scans.filter(pl.col("qid").is_in(pl.Series(qids).implode()))["spectrum_row"]
        donors = pairs.filter(pl.col("spectrum_row").is_in(rows.implode()))["foreign_row"].drop_nulls()
        chunk = hashlib.sha256()
        for row in sorted(set(rows) | set(donors)):
            begin, end = off[row:row + 2]
            chunk.update(np.array([row, begin, end], dtype="<i8").tobytes())
            chunk.update(mass[begin:end].tobytes())
            chunk.update(intensity[begin:end].tobytes())
        digests.update(chunk.hexdigest().encode())
    return digests.hexdigest()


def _observations(scans: pl.DataFrame, pairs: pl.DataFrame, array, queries: pl.DataFrame) -> dict:
    off, mass, intensity = array
    values = {row: (qid, adduct, pmz, high) for qid, row, adduct, pmz, high in
              scans.select("qid", "spectrum_row", "adduct", "precursor_mz", "high_res").iter_rows()}
    results = {name: defaultdict(list) for name in VIEWS}

    def read(row, limit):
        _, _, pmz, high = values[row]
        begin, end = off[row:row + 2]
        return observe(mass[begin:end], intensity[begin:end], pmz, high, limit)

    for row, (qid, adduct, pmz, _) in values.items():
        results["right"][qid].append((adduct, read(row, pmz)))
    matched = defaultdict(int)
    for row, foreign, donor_mass in pairs.filter("paired_used").select(
            "spectrum_row", "foreign_row", "foreign_precursor").iter_rows():
        qid, adduct, pmz, _ = values[row]
        donor_qid, donor_adduct, donor_pmz, _ = values[foreign]
        if qid == donor_qid or adduct != donor_adduct or donor_mass != donor_pmz:
            raise ValueError("The signed foreign pair does not reproduce the physical donor")
        limit = min(pmz, donor_pmz)
        results["right_matched"][qid].append((adduct, read(row, limit)))
        results["perm"][qid].append((adduct, read(foreign, limit)))
        matched[qid] += 1
        for member in (row, foreign):
            a, b = off[member:member + 2]
            if not len(select_peaks(mass[a:b], intensity[a:b], limit)[0]):
                raise ValueError("The isotope features require the exact eligible paired views")
    for qid, paired in queries.select("qid", "matched").iter_rows():
        if paired != matched[qid]:
            raise ValueError("The isotope view grouping differs from the signed base tape")
    return results


def stage(data: Path, base: Path, roster: Path, diagnosis: Path, prior: Path, out: Path) -> None:
    base_path = base / "manifest.json"
    manifest = read_json(base_path)
    if manifest["config"]["format"] != FORMAT:
        raise ValueError("Expected the signed base formula feature tape")
    paths = {
        "roster": roster / "manifest.json", "diagnosis": diagnosis / "stage.json",
        "previous_rank": prior / "stage.json", "c3": data / C3 / "manifest.json",
    }
    for name, path in paths.items():
        require_digest(path, manifest["inputs"][name])
    inputs = {**paths, "isotope_base": base_path}
    if ISOTOPES.shape[0] != len(CHEM):
        raise ValueError("The isotope abundance table does not match elemental candidate counts")

    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest, usage.Scope() as scope:
        prior_report = read_json(paths["previous_rank"])
        pair_path, = _files(prior, prior_report, ["pairs.parquet"])
        require_digest(pair_path, manifest["config"].get("certified_pairing", prior_report["outputs"]["pairs.parquet"]))
        pairs = pl.read_parquet(pair_path)
        roster_report = read_json(paths["roster"])
        if roster_report["config"]["format"] != ROSTER_FORMAT:
            raise ValueError("The isotope tape requires the signed strict held-series roster")
        fit_path, = _files(roster, roster_report, ["scans.parquet"])
        fit = pl.read_parquet(fit_path)
        diagnosed, held, panels = _diagnosis(diagnosis, data)
        require_digest(panels, roster_report["inputs"]["c3_panels"])
        held_scans = _physical(data, diagnosis, diagnosed, held)
        columns = ["qid", "spectrum_row", "adduct", "precursor_mz", "high_res"]
        scans = pl.concat([fit.select(columns), held_scans.select(columns)], how="vertical_relaxed")
        if scans["spectrum_row"].is_duplicated().any() or not scans["precursor_mz"].is_finite().all():
            raise ValueError("The isotope scan tape is not one-to-one with the sealed owners")
        queries_path, truth, right = _files(base, manifest, ["queries.parquet", "fit_truths.parquet",
                                                             "features-right.parquet"])
        queries = pl.read_parquet(queries_path).sort("pool", "qid")
        nominal_tape = pl.scan_parquet(right).select("qid").unique().collect()
        store = data / CORPUS_META.parent
        array = tuple(np.load(store / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                      for name in ("peak_off", "mz", "intensity"))
        peak_hash = _raw_digest(queries, scans, pairs, array, nominal_tape)
        if peak_hash != manifest["config"]["peak_bytes"]:
            raise ValueError("The raw isotope acquisition bytes no longer match the signed formula tape")
        observations = _observations(scans, pairs, array, queries)
        counts = {}
        names = ("queries.parquet", "fit_truths.parquet", *(f"features-{view}.parquet" for view in VIEWS))
        for name in names[:2]:
            # Preserve the exact bytes and bindings without copying or reading label contents.
            (dest / name).symlink_to((queries_path if name == "queries.parquet" else truth).resolve())
        for view, name in zip(VIEWS, names[2:], strict=True):
            path = right if view == "right" else _files(base, manifest, [name])[0]
            parquet = pq.ParquetFile(path)
            writer = None
            totals = np.zeros(len(FEATURES), dtype=np.int64)
            try:
                for batch in parquet.iter_batches(batch_size=65536):
                    added = _append(pl.from_arrow(batch), observations[view])
                    totals += len(added) - np.asarray(added.select(*FEATURES).null_count().row(0))
                    arrow = added.to_arrow()
                    if writer is None:
                        writer = pq.ParquetWriter(dest / name, arrow.schema, compression="zstd")
                    writer.write_table(arrow)
            finally:
                if writer is not None:
                    writer.close()
            if writer is None:
                raise ValueError(f"Empty signed base view: {view}")
            counts[view] = dict(zip(FEATURES, totals.tolist(), strict=True))
        result = receipt.receipt(inputs | {"isotope_pairs": pair_path}, {
            **manifest["config"], "scope": scope.report(), "isotope_features": list(FEATURES),
            "isotope_parameters": {
                "root_ppm": ROOT_PPM, "root_strength": ROOT_STRENGTH, "fragment_strength": FRAGMENT_STRENGTH,
                "radius_da": RADIUS, "sideband_da": SIDEBAND, "heavy_boundary_da": HEAVY_BOUNDARY,
                "centroid_gap_da": CENTROID_GAP,
                "minimum_ratio": MIN_RATIO, "max_fragment_ratio": MAX_FRAGMENT_RATIO,
                "max_precursor_ratio": MAX_PRECURSOR_RATIO, "ratio_floor": FLOOR,
            },
            "isotope_present_rows": counts,
        })
        result["inputs"] = {**manifest["inputs"], **result["inputs"]}
        result["outputs"] = {name: receipt.file_digest(dest / name) for name in names}
        receipt.write(dest / "manifest.json", result)
    print(counts, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    for option in ("base", "roster", "diagnosis", "prior", "out"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    stage(*(getattr(args, option).resolve() for option in ("data", "base", "roster", "diagnosis", "prior", "out")))


if __name__ == "__main__":
    main()
