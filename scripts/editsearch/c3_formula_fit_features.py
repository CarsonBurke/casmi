"""Seal full 20 ppm formula menus and acquisition-physics feature tapes."""

from __future__ import annotations

import argparse
import hashlib
from functools import lru_cache
from pathlib import Path

import numba
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.chem import ELEMENTS, hill
from casmi.compile_cache import grant
from casmi.generate.formula_competition import FIELDS as COMPETITION_FIELDS
from casmi.generate.formula_competition import WIDTH as COMPETITION_WIDTH
from casmi.generate.formula_competition import competition
from casmi.generate.formula_score import FEATURES, N_FEATURES, spectral_scores
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_formula_rank import _diagnosis, _edges, _families, _foreign, _pack, _physical
from scripts.editsearch.c3_macro_inputs import CORPUS_META
from scripts.editsearch.c3_mixed_pack import ISOMERS, copy_guard
from scripts.editsearch.c3_neighbor_inputs import C3

FORMAT = "c3-formula-fit-features-v1"
ROSTER_FORMAT = "c3-formula-fit-input-v1"
PPM = 20.
BAGS = 160
VIEWS = ("right", "right_matched", "perm")
PHYSICS = [f"ms2_{name}" for name in FEATURES]
CHEM = [f"chem_{name}" for name in ELEMENTS]
RATIOS = ["chem_h_per_c", "chem_o_per_c", "chem_hetero_per_c", "chem_dbe"]
RESIDUALS = ["abs_ppm", "signed_ppm", "abs_da", "scan_ppm_min", "scan_ppm_median", "scan_ppm_max",
             "precursor_mass"]
DRIFT = ["graph", "graph_linear", "dominant", "root_signal", "ppm_spread", "support_linear", "veto_top2"]


def _files(root: Path, signed: dict, names: list[str]) -> list[Path]:
    return [require_digest(root / name, signed["outputs"][name]) for name in names]


def _vector_formula(row: np.ndarray) -> str:
    return hill({e: int(n) for e, n in zip(ELEMENTS, row, strict=True) if n})


def _formula_menu(q: pl.DataFrame, masses: np.ndarray, names) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Search sorted formula groups once per mass, without drawing counts."""
    query, groups = [], []
    for dense, obs in enumerate(q["query_mass"]):
        if obs is not None and np.isfinite(obs) and obs > 0:
            lo, hi = np.searchsorted(masses, [obs * (1 - PPM * 1e-6), obs * (1 + PPM * 1e-6)])
            query.extend([dense] * (hi - lo))
            groups.extend(range(lo, hi))
    dense = np.asarray(query, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64)
    observed = q["query_mass"].to_numpy()[dense]
    exact = masses[groups]
    signed = (exact / observed - 1) * 1e6
    return pl.DataFrame({
        "qid": q["qid"].to_numpy()[dense], "pool": q["pool"].to_numpy()[dense],
        "formula": [names(int(group)) for group in groups], "signed_ppm": signed, "abs_ppm": abs(signed),
        "abs_da": abs(exact - observed), "precursor_mass": observed,
    }, schema_overrides={"formula": pl.String}), dense, groups


def _scan_residuals(scans: pl.DataFrame, q: pl.DataFrame, dense: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Per-scan precursor errors, summarized without the known molecular mass."""
    names = {key[0]: rows["neutral_mass"].to_numpy() for key, rows in scans.group_by("qid")}
    result = np.zeros((len(dense), 3), np.float64)
    for i, qid in enumerate(q["qid"]):
        current = names.get(qid)
        if current is None:
            continue
        lo, hi = np.searchsorted(dense, [i, i + 1])
        error = (mass[lo:hi, None] / current[None, :] - 1.) * 1e6
        result[lo:hi, 0] = np.min(np.abs(error), axis=1)
        result[lo:hi, 1] = np.median(error, axis=1)
        result[lo:hi, 2] = np.max(np.abs(error), axis=1)
    return result


def _feature_rows(base, vectors, scored):
    rows = base.with_columns(
        [pl.Series(name, vectors[:, i], dtype=pl.Int16) for i, name in enumerate(CHEM)]
        + [pl.Series(name, scored[:, i], dtype=pl.Float32) for i, name in enumerate(PHYSICS)]
    )
    key = ["pool", "qid"]
    numerical = [*RESIDUALS, *PHYSICS]
    carbon = pl.col("chem_C").clip(lower_bound=1)
    halogens = pl.sum_horizontal("chem_F", "chem_Cl", "chem_Br", "chem_I")
    hetero = pl.sum_horizontal([name for name in CHEM if name not in ("chem_C", "chem_H")])
    return rows.with_columns(pl.col(numerical).cast(pl.Float32)).with_columns(
        ms2_graph_gap=pl.col("ms2_graph") - pl.col("ms2_graph").max().over(key),
        ms2_graph_rank=pl.col("ms2_graph").rank("average", descending=True).over(key).cast(pl.Float32),
        ms2_root_gap=pl.col("ms2_root_signal") - pl.col("ms2_root_signal").max().over(key),
        ms2_error_common=(pl.col("signed_ppm") + pl.col("ms2_ppm_mean")).abs(),
        menu_size=pl.len().over(key).cast(pl.Float32),
        chem_h_per_c=(pl.col("chem_H") / carbon).cast(pl.Float32),
        chem_o_per_c=(pl.col("chem_O") / carbon).cast(pl.Float32),
        chem_hetero_per_c=(hetero / carbon).cast(pl.Float32),
        chem_dbe=(1 + (2 * pl.col("chem_C") + pl.col("chem_N") - pl.col("chem_H") - halogens) / 2).cast(pl.Float32),
    ).select("pool", "qid", "formula", *RESIDUALS, *CHEM, *RATIOS, *PHYSICS,
             "ms2_graph_gap", "ms2_graph_rank", "ms2_root_gap", "ms2_error_common", "menu_size")


def _batch(q, scans, pairs, store, masses, vectors, names, workers, recalibrate=False, compare=False):
    base, dense, groups = _formula_menu(q, masses, names)
    if base.is_empty():
        return {}, pl.DataFrame(schema={"qid": pl.Int64, "matched": pl.UInt32, "scans": pl.UInt32}), "", 0
    arrays, digest, coverage = _pack(scans, q["qid"].to_numpy(), store, pairs)
    chemistry = vectors[groups].astype(np.int64)
    size = np.prod(1 + chemistry[:, [e != "H" for e in ELEMENTS]], axis=1)
    order = np.argsort(-size, kind="stable")
    order = np.concatenate([order[i::workers] for i in range(workers)])
    observed = base["precursor_mass"].to_numpy()
    calibration = np.column_stack((observed, masses[groups] - observed)) if recalibrate else None
    peak_out, peak_off = None, None
    if compare:
        query_views = arrays[0][arrays[2]]
        peak_off = np.r_[0, np.cumsum(np.diff(query_views)[dense])]
        peak_out = np.zeros((peak_off[-1], arrays[-3].shape[1]), dtype=np.float32)
    scores = spectral_scores(chemistry, dense, order, *arrays, *_edges(arrays[-3], arrays[-1]), True,
                             calibration, peak_out, peak_off)
    relative = None
    if compare:
        candidate_off = np.r_[0, np.cumsum(np.bincount(dense, minlength=len(q)))]
        relative = competition(peak_out, peak_off, candidate_off, query_views, arrays[1], arrays[-2], arrays[-1])
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite formula scan features")
    current = _scan_residuals(scans, q, dense, masses[groups])
    base = base.with_columns([pl.Series(name, current[:, i]) for i, name in enumerate(RESIDUALS[3:6])])
    count = coverage.group_by("qid").agg(matched=pl.col("paired_used").sum(), scans=pl.len())
    matched = count.filter(pl.col("matched") > 0).select("qid")
    frames = {}
    for i, view in enumerate(VIEWS):
        if i == 0 or len(matched):
            first = 8 + i * N_FEATURES
            frame = _feature_rows(base, chemistry, scores[:, first : first + N_FEATURES])
            if relative is not None:
                frame = frame.with_columns([
                    pl.Series(f"ms2_competition_{field}", relative[:, i * COMPETITION_WIDTH + col], dtype=pl.Float32)
                    for col, field in enumerate(COMPETITION_FIELDS)
                ])
            frames[view] = frame if i == 0 else frame.join(matched, on="qid", how="semi")
    return frames, count, digest, int(size.sum())


def _native(data: Path, audit: Path):
    baseline = read_json(audit / "manifest.json")
    path = require_digest(data / ISOMERS / "meta.json", baseline["inputs"]["isomer_index"])
    paths = [path.with_name(n + ".npy") for n in ("group_mass", "group_formula")]
    mass, formula = (np.load(p, mmap_mode="r", allow_pickle=False) for p in paths)
    if (formula.ndim != 2 or formula.shape != (len(mass), len(ELEMENTS))
            or not np.all(np.diff(mass) >= 0)):
        raise ValueError("Invalid native formula mass index")
    return mass, formula, {"native_index": path, "native_mass": paths[0], "native_formula": paths[1]}


def _merge_evidence(old: pl.DataFrame, new: pl.DataFrame, drift: bool) -> pl.DataFrame:
    key = ["pool", "qid", "formula", *RESIDUALS]
    if not old.select(key).equals(new.select(key)):
        raise ValueError("Extra evidence must use the same physical precursor and formula groups")
    if not drift:
        return old.with_columns(new.select(pl.col("^ms2_competition_.*$")).get_columns())
    rescaled = [new[f"ms2_{name}"].rename(f"ms2_drift_{name}") for name in DRIFT]
    return old.with_columns(rescaled).with_columns(ms2_drift_gain=pl.col("ms2_drift_graph") - pl.col("ms2_graph"))


def _verify_pairing(prior: Path, prior_meta: dict, pairs: pl.DataFrame) -> dict:
    path, = _files(prior, prior_meta, ["pairs.parquet"])
    expected = (pl.read_parquet(path, columns=pairs.columns).drop_nulls("foreign_row")
                .sort("spectrum_row"))
    if not pairs.equals(expected):
        raise ValueError("The foreign assignment differs from the signed physical permutation")
    return prior_meta["outputs"][path.name]


def stage(data: Path, roster: Path, diagnosis: Path, audit: Path, prior: Path, out: Path,
          drift_from: Path | None = None, competition_from: Path | None = None) -> None:
    workers = min(grant(), numba.config.NUMBA_NUM_THREADS)
    numba.set_num_threads(workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest, usage.Scope() as scope:
        roster_meta = read_json(roster / "manifest.json")
        if roster_meta["config"]["format"] != ROSTER_FORMAT:
            raise ValueError("Formula fitting requires the strict held-series roster")
        prior_meta = read_json(prior / "stage.json")
        diagnosis_meta, held, panels = _diagnosis(diagnosis, data)
        require_digest(panels, roster_meta["inputs"]["c3_panels"])
        c3 = data / C3 / "manifest.json"
        require_digest(c3, prior_meta["inputs"]["c3"])
        require_digest(diagnosis / "stage.json", prior_meta["inputs"]["diagnosis"])
        fit_path, scans_path = _files(roster, roster_meta, ["queries.parquet", "scans.parquet"])
        fit = pl.read_parquet(fit_path)
        targets = fit.select("qid", "pool", "formula")
        rows = ("qid", "pool", "query_mass")
        queries = pl.concat([
            fit.select(*rows, issued_formula=pl.lit(None, pl.String)),
            held.select(*rows, issued_formula="formula"),
        ]).sort("pool", "qid")
        if queries["qid"].is_duplicated().any():
            raise ValueError("Formula supervision and held queries overlap by physical owner")
        fit_scans = pl.read_parquet(scans_path).join(fit.select("qid", "pool"), on="qid", validate="m:1")
        held_scans = (_physical(data, diagnosis, diagnosis_meta, held)
                      .join(pl.read_parquet(require_digest(diagnosis / "scans.parquet",
                                                         diagnosis_meta["outputs"]["scans.parquet"]),
                                          columns=["spectrum_row", "neutral_mass"]),
                            on="spectrum_row", validate="1:1"))
        columns = ["qid", "pool", "spectrum_row", "neutral_mass", "precursor_mz", "adduct", "domain", "lib", "high_res"]
        scans = pl.concat([fit_scans.select(columns), held_scans.select(columns)], how="vertical_relaxed")
        if (scans["spectrum_row"].is_duplicated().any() or scans["neutral_mass"].null_count()
                or scans["precursor_mz"].null_count()):
            raise ValueError("The scan tape is not one-to-one with the sealed owners")
        _, identities = _families(panels, held)
        roots, _, copy_proof = copy_guard(data, panels)
        pairs = _foreign(held_scans, identities, roots)
        certified_pairing = _verify_pairing(prior, prior_meta, pairs)
        physical = data / CORPUS_META.parent
        mass, vectors, inputs = _native(data, audit)
        inputs |= {"roster": roster / "manifest.json", "diagnosis": diagnosis / "stage.json",
                   "c3": c3, "previous_rank": prior / "stage.json", "catalogue": audit / "manifest.json"}
        readers = {}
        basis = drift_from or competition_from
        if basis is not None:
            original = read_json(basis / "manifest.json")
            if original["config"]["format"] != FORMAT or original["config"]["ppm"] != PPM:
                raise ValueError("Extra features require the same signed base feature format")
            for role, path in inputs.items():
                require_digest(path, original["inputs"][role])
            for view in VIEWS:
                path, = _files(basis, original, [f"features-{view}.parquet"])
                readers[view] = pq.ParquetFile(path)
            inputs["drift_base" if drift_from else "competition_base"] = basis / "manifest.json"
        name = lru_cache(32768)(lambda i: _vector_formula(vectors[i]))
        writers = {}
        groups_read = dict.fromkeys(VIEWS, 0)
        counts, digests = [], []
        total_rows = dict.fromkeys(VIEWS, 0)
        total_combos = 0
        try:
            for row, group in enumerate(queries.iter_slices(BAGS)):
                selected = scans.join(group.select("qid"), on="qid", how="semi")
                local = pairs.join(selected.select("spectrum_row"), on="spectrum_row", how="semi")
                tapes, count, digest, combos = _batch(group, selected, local, physical, mass, vectors, name, workers,
                                                      drift_from is not None, competition_from is not None)
                counts.append(count)
                digests.append(digest)
                total_combos += combos
                for view, table in tapes.items():
                    if basis is not None:
                        previous = pl.from_arrow(readers[view].read_row_group(groups_read[view]))
                        table = _merge_evidence(previous, table, drift_from is not None)
                        groups_read[view] += 1
                    arr = table.to_arrow()
                    if view not in writers:
                        writers[view] = pq.ParquetWriter(dest / f"features-{view}.parquet", arr.schema,
                                                         compression="zstd")
                    writers[view].write_table(arr)
                    total_rows[view] += len(table)
                if row % 8 == 0:
                    print(row, total_rows, total_combos, flush=True)
        finally:
            for writer in writers.values():
                writer.close()
        queries.join(pl.concat(counts), on="qid", how="left", validate="1:1").with_columns(
            pl.col("matched", "scans").fill_null(0)).write_parquet(dest / "queries.parquet")
        targets.write_parquet(dest / "fit_truths.parquet")
        peak_hash = hashlib.sha256("".join(digests).encode()).hexdigest()
        if basis is not None and (peak_hash != original["config"]["peak_bytes"]
                                  or any(groups_read[view] != readers[view].num_row_groups for view in VIEWS)):
            raise ValueError("Extra evidence changed paired peaks or omitted formula groups")
        manifest = receipt.receipt(inputs, {"format": FORMAT, "ppm": PPM, "rows": total_rows, "workers": workers,
                                            "heavy_partitions": total_combos, "copy_guard": copy_proof,
                                            "peak_bytes": peak_hash, "precursor_drift_features": drift_from is not None,
                                            "competition_features": competition_from is not None,
                                            "certified_pairing": certified_pairing,
                                            "scope": scope.report()})
        manifest["outputs"] = {p.name: receipt.file_digest(p) for p in dest.glob("*.parquet")}
        receipt.write(dest / "manifest.json", manifest)
    print(total_rows, total_combos, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    for option in ("roster", "diagnosis", "audit", "prior", "out"):
        parser.add_argument("--" + option, required=True, type=Path)
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument("--drift-from", type=Path)
    extra.add_argument("--competition-from", type=Path)
    a = parser.parse_args()
    stage(*(getattr(a, option).resolve() for option in ("data", "roster", "diagnosis", "audit", "prior", "out")),
          drift_from=None if a.drift_from is None else a.drift_from.resolve(),
          competition_from=None if a.competition_from is None else a.competition_from.resolve())


if __name__ == "__main__":
    main()
