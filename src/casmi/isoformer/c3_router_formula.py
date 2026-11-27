"""Serving half of the fitted 20 ppm C3 formula posterior.

The source protocol is scripts/editsearch/c3_formula_predict.py. This reader
uses only precursor and fragment observations, the native formula window,
and the frozen fitted coefficients. The serialized fit inputs are receipts
and weights, with no query labels or precomputed request output.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numba
import numpy as np
import polars as pl

from casmi.chem import ELEMENTS, hill, parse_adduct
from casmi.compile_cache import grant
from casmi.generate.formula_loss import loss_edges
from casmi.generate.formula_score import (
    FEATURES,
    N_FEATURES,
    PEAK_CAP,
    SIGMA_ABS,
    SIGMA_PPM,
    ion_channels,
    select_peaks,
    spectral_scores,
)
from casmi.receipt import file_digest

FIT_FORMAT = "c3-formula-fit-v1"
FEATURE_FORMAT = "c3-formula-fit-features-v1"
PPM = 20.
CHUNK = 128
CHEM = [f"chem_{name}" for name in ELEMENTS]
PHYSICS = [f"ms2_{name}" for name in FEATURES]
RESIDUALS = [
    "abs_ppm", "signed_ppm", "abs_da", "scan_ppm_min",
    "scan_ppm_median", "scan_ppm_max", "precursor_mass",
]
RANK_SCHEMA = {
    "qid": pl.Int64, "formula": pl.String, "score": pl.Float64,
    "posterior": pl.Float64, "rank": pl.UInt32,
}


def _require(path: Path, expected: dict) -> Path:
    if file_digest(path) != expected:
        raise ValueError(f"C3 formula asset digest mismatch: {path.name}")
    return path


def _fit_assets(fitted: Path, features: Path, index: Path):
    fit = json.loads((fitted / "manifest.json").read_text())
    feature_path = _require(features / "manifest.json", fit["inputs"]["features"])
    tape = json.loads(feature_path.read_text())
    if (fit["config"]["format"] != FIT_FORMAT or tape["config"]["format"] != FEATURE_FORMAT
            or tape["config"]["ppm"] != PPM):
        raise ValueError("fitted formula posterior needs the registered 20 ppm inputs")
    winner = fit["config"]["winner"]
    cfg = fit["config"]["fit"][winner]
    model_path = _require(fitted / f"{winner}.txt", fit["outputs"][f"{winner}.txt"])
    temperature = float(cfg["temperature"])
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("invalid C3 formula temperature")
    paths = [_require(index / file, tape["inputs"][f"native_{name}"])
             for name, file in (("index", "meta.json"), ("mass", "group_mass.npy"), ("formula", "group_formula.npy"))]
    masses, vectors = (np.load(path, mmap_mode="r", allow_pickle=False) for path in paths[1:])
    if masses.ndim != 1 or vectors.shape != (len(masses), len(ELEMENTS)):
        raise ValueError("fitted formula index has inconsistent arrays")
    return lgb.Booster(model_file=str(model_path)), tuple(cfg["columns"]), temperature, masses, vectors


def _measure(queries: pl.DataFrame, store: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    scans = queries.explode("spectra", empty_as_null=False).rename({"spectra": "spectrum_row"})
    if scans["spectrum_row"].is_duplicated().any() or scans["spectrum_row"].null_count():
        raise ValueError("every scan must belong to one query")
    ids = scans.select("spectrum_row")
    meta = (
        pl.scan_parquet(store / "meta.parquet").with_row_index("spectrum_row")
        .select(pl.col("spectrum_row").cast(pl.Int64), "adduct", "precursor_mz")
        .join(ids.lazy(), how="semi", on="spectrum_row").collect()
    )
    if len(meta) != len(scans):
        raise ValueError("C3 formula input has a scan outside the spectrum store")
    measured = scans.join(meta, on="spectrum_row", validate="1:1")
    adducts = {a: parse_adduct(a) for a in meta["adduct"].drop_nulls().unique()}
    neutral = [
        adducts[name].neutral_mass(mz)
        if name in adducts and adducts[name] is not None and mz is not None and np.isfinite(mz) and mz > 0
        else None
        for name, mz in measured.select("adduct", "precursor_mz").iter_rows()
    ]
    measured = measured.with_columns(neutral_mass=pl.Series(neutral, dtype=pl.Float64))
    mass = (
        measured.group_by("qid").agg(query_mass=pl.col("neutral_mass").median())
        .filter(pl.col("query_mass").is_finite() & (pl.col("query_mass") > 0))
    )
    supported = [name for name in adducts if ion_channels(name) is not None]
    ions = measured.filter(
        pl.col("adduct").is_in(supported) & pl.col("neutral_mass").is_finite()
        & (pl.col("neutral_mass") > 0)
    ).sort("qid", "adduct", "spectrum_row")
    return queries.select("qid").join(mass, on="qid", how="left", validate="1:1").sort("qid"), ions


def _features(base, vectors, scored):
    base = base.with_columns(
        [pl.Series(name, vectors[:, i], dtype=pl.Int16) for i, name in enumerate(CHEM)]
        + [pl.Series(name, scored[:, i], dtype=pl.Float32) for i, name in enumerate(PHYSICS)]
    ).with_columns(pl.col(*RESIDUALS, *PHYSICS).cast(pl.Float32))
    carbon = pl.col("chem_C").clip(lower_bound=1)
    halogens = pl.sum_horizontal("chem_F", "chem_Cl", "chem_Br", "chem_I")
    hetero = pl.sum_horizontal([name for name in CHEM if name not in ("chem_C", "chem_H")])
    return base.with_columns(
        ms2_graph_gap=pl.col("ms2_graph") - pl.col("ms2_graph").max().over("qid"),
        ms2_graph_rank=pl.col("ms2_graph").rank("average", descending=True).over("qid").cast(pl.Float32),
        ms2_root_gap=pl.col("ms2_root_signal") - pl.col("ms2_root_signal").max().over("qid"),
        ms2_error_common=(pl.col("signed_ppm") + pl.col("ms2_ppm_mean")).abs(),
        menu_size=pl.len().over("qid").cast(pl.Float32),
        chem_h_per_c=(pl.col("chem_H") / carbon).cast(pl.Float32),
        chem_o_per_c=(pl.col("chem_O") / carbon).cast(pl.Float32),
        chem_hetero_per_c=(hetero / carbon).cast(pl.Float32),
        chem_dbe=(1 + (2 * pl.col("chem_C") + pl.col("chem_N") - pl.col("chem_H") - halogens) / 2).cast(pl.Float32),
    )


def _pack(scans, qids, spectrum):
    offset, mz, intensity = spectrum
    by_qid = {key[0]: value for key, value in scans.group_by("qid", maintain_order=True)}
    views, groups = [0], [0]
    charges, precursors, channels, n_channels = [], [], [], []
    peaks, weights, lengths, links, losses = [], [], [], [], []
    for qid in qids:
        if qid in by_qid:
            for (adduct,), part in by_qid[qid].group_by("adduct", maintain_order=True):
                sign, signal, carriers = ion_channels(adduct)
                channels.append(np.pad(carriers, ((0, 2 - len(carriers)), (0, 0))))
                precursors.append(signal)
                charges.append(sign)
                n_channels.append(len(carriers))
                for row, pmz in part.select("spectrum_row", "precursor_mz").iter_rows():
                    region = slice(int(offset[row]), int(offset[row + 1]))
                    m, w = select_peaks(mz[region], intensity[region], pmz)
                    edge, loss = loss_edges(m, SIGMA_PPM, SIGMA_ABS)
                    pad = PEAK_CAP - len(m)
                    peaks.append(np.pad(m, (0, pad)))
                    weights.append(np.pad(w, (0, pad)))
                    lengths.append(len(m))
                    links.append(np.pad(edge, ((0, pad), (0, 0)), constant_values=-1))
                    losses.append(np.pad(loss, ((0, pad), (0, 0)), constant_values=-1))
                views.append(len(lengths))
        groups.append(len(channels))
    return tuple(np.asarray(a) for a in (
        views, np.zeros(len(lengths), dtype=np.int64), groups, charges, precursors,
        channels, n_channels, peaks, weights, lengths, links, losses,
    ))


def _predict_part(queries, scans, spectrum, masses, vectors, names, workers):
    obs = queries["query_mass"].to_numpy()
    valid = np.isfinite(obs) & (obs > 0)
    lo = np.searchsorted(masses, obs[valid] * (1 - PPM * 1e-6))
    hi = np.searchsorted(masses, obs[valid] * (1 + PPM * 1e-6))
    if not np.any(hi > lo):
        return None
    dense = np.repeat(np.flatnonzero(valid), hi - lo)
    groups = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi, strict=True)])
    qids = queries["qid"].to_numpy()
    local = obs[dense]
    exact = masses[groups]
    signed = (exact / local - 1) * 1e6
    base = pl.DataFrame({
        "qid": qids[dense], "formula": [names(int(g)) for g in groups],
        "abs_ppm": abs(signed), "signed_ppm": signed, "abs_da": abs(exact - local), "precursor_mass": local,
    })
    chemistry = vectors[groups].astype(np.int64)
    scored = np.zeros((len(base), N_FEATURES))
    residual = np.zeros((len(dense), 3), np.float64)
    if len(scans):
        size = np.prod(1 + chemistry[:, [e != "H" for e in ELEMENTS]], axis=1)
        order = np.argsort(-size, kind="stable")
        order = np.concatenate([order[i::workers] for i in range(workers)])
        read = spectral_scores(chemistry, dense, order, *_pack(scans, qids, spectrum), True)
        scored = read[:, 8:8+N_FEATURES]
        if not np.isfinite(read).all():
            raise ValueError("non-finite formula precursor or fragment evidence")
        offsets = np.searchsorted(dense, np.arange(len(qids) + 1))
        for (qid,), part in scans.group_by("qid"):
            query = int(np.searchsorted(qids, qid))
            a, b = offsets[query:query+2]
            error = (exact[a:b, None] / part["neutral_mass"].to_numpy()[None, :] - 1.) * 1e6
            residual[a:b, 0] = np.min(np.abs(error), axis=1)
            residual[a:b, 1] = np.median(error, axis=1)
            residual[a:b, 2] = np.max(np.abs(error), axis=1)
    base = base.with_columns([pl.Series(name, residual[:, i]) for i, name in enumerate(RESIDUALS[3:6])])
    return _features(base, chemistry, scored)


def predict(queries: pl.DataFrame, spectra: Path, fitted: Path, features: Path, index: Path,
            *, workers: int | None = None) -> pl.DataFrame:
    """Apply the frozen posterior to measured query scan ordinals."""
    q = queries.select("qid", "spectra").cast({"qid": pl.Int64, "spectra": pl.List(pl.Int64)})
    if q.null_count().sum_horizontal().item() or q["qid"].is_duplicated().any():
        raise ValueError("each C3 formula input needs one unique qid and scan list")
    if q.is_empty():
        return pl.DataFrame(schema=RANK_SCHEMA)
    model, feature_names, temperature, masses, vectors = _fit_assets(fitted, features, index)
    available = min(grant(), numba.config.NUMBA_NUM_THREADS, 4)
    threads = max(1, min(workers or available, available))
    numba.set_num_threads(threads)
    q, scans = _measure(q, spectra)
    spectrum = tuple(np.load(spectra / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                     for name in ("peak_off", "mz", "intensity"))
    names = lru_cache(32768)(lambda i: hill({e: int(n) for e, n in zip(ELEMENTS, vectors[i], strict=True) if n}))
    output = []
    for part in q.iter_slices(CHUNK):
        block = _predict_part(part, scans.join(part.select("qid"), on="qid", how="semi").sort(
            "qid", "adduct", "spectrum_row"), spectrum, masses, vectors, names, threads)
        if block is None:
            continue
        block = block.sort("qid", "abs_ppm", "formula")
        values = block.select(pl.col(*feature_names).cast(pl.Float32)).to_numpy(order="c")
        if np.isinf(values).any():
            raise ValueError("formula features may be missing but may not be infinite")
        score = model.predict(values, num_threads=threads)
        _, groups = np.unique(block["qid"].to_numpy(), return_counts=True)
        offsets = np.r_[0, np.cumsum(groups)[:-1]]
        centered = score - np.repeat(np.maximum.reduceat(score, offsets), groups)
        weight = np.exp(centered / temperature)
        posterior = weight / np.repeat(np.add.reduceat(weight, offsets), groups)
        output.append(
            block.select("qid", "formula", "abs_ppm").with_columns(
                score=pl.Series(score), posterior=pl.Series(posterior),
            ).sort("qid", "score", "abs_ppm", "formula", descending=[False, True, False, False])
            .with_columns(rank=pl.col("formula").cum_count().over("qid")).select(*RANK_SCHEMA)
        )
    return pl.concat(output).cast(RANK_SCHEMA) if output else pl.DataFrame(schema=RANK_SCHEMA)
