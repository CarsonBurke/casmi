"""Rank sealed clean-z formula menus by precursor and fragment ion likelihood."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numba
import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.chem import ELEMENTS, formula_vector, parse_formula
from casmi.compile_cache import grant
from casmi.generate.formula_loss import loss_edges
from casmi.generate.formula_score import (
    PEAK_CAP,
    SIGMA_ABS,
    SIGMA_PPM,
    SIGNAL,
    ion_channels,
    select_peaks,
    spectral_scores,
)
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_read import _truth_path
from scripts.editsearch.c3_formula_diagnose import FORMAT as DIAGNOSIS
from scripts.editsearch.c3_macro_inputs import CORPUS_META
from scripts.editsearch.c3_mixed_pack import copy_guard
from scripts.editsearch.c3_neighbor_inputs import C3
from scripts.iso_rag.c1_census import output

FORMAT = "c3-formula-rank-v1"
SCHEMA = {"qid": pl.Int64, "arm": pl.String, "formula": pl.String, "rank": pl.UInt32, "score": pl.Float64}
SIZES = {"z_np": 204, "z_other": 534}
ARMS = ("precursor", "raw", "density", "right", "right_matched", "perm")
LOSS_ARMS = ("loss", "loss_matched", "loss_perm")
RESERVED_ARMS = ("reserved", "reserved_matched", "reserved_perm")
PPM_SCALE = 5.
INDEPENDENT_PEAKS = 8.
MAX_RELATIVE = .02
DRAWS = 4000


def _diagnosis(root: Path, data: Path) -> tuple[dict, pl.DataFrame, Path]:
    manifest = read_json(root / "stage.json")
    if manifest["config"]["format"] != DIAGNOSIS:
        raise ValueError("Expected the signed clean-z diagnosis")
    require_digest(data / C3 / "manifest.json", manifest["inputs"]["c3"])
    panels = data / C3 / "panels.json"
    truth_stage = read_json(data / C3 / "manifest.json")
    require_digest(panels, truth_stage["inputs"][str(panels.resolve())])
    q_path = require_digest(root / "queries.parquet", manifest["outputs"]["queries.parquet"])
    q = pl.read_parquet(q_path).sort("qid")
    if dict(q.group_by("pool").len().iter_rows()) != SIZES or q["qid"].is_duplicated().any():
        raise ValueError("Formula rank requires the complete signed 738-bag roster")
    return manifest, q, panels


def _physical(data: Path, diagnosis: Path, signed: dict, q: pl.DataFrame) -> pl.DataFrame:
    path = require_digest(diagnosis / "scans.parquet", signed["outputs"]["scans.parquet"])
    scans = pl.read_parquet(path, columns=["qid", "spectrum_row", "adduct", "precursor_mz", "scan_status"])
    roster = q.select("qid", "spectra").explode("spectra", empty_as_null=False)
    if (scans["spectrum_row"].is_duplicated().any()
            or not scans.select("qid", "spectrum_row").sort("spectrum_row").equals(
                roster.rename({"spectra": "spectrum_row"}).sort("spectrum_row").cast({"spectrum_row": pl.Int64}))):
        raise ValueError("The precursor tape must reproduce the sealed physical scan ordinals")
    meta = require_digest(data / CORPUS_META, signed["config"]["catalogue"]["precursors"])
    metadata = (pl.scan_parquet(meta).with_row_index("spectrum_row")
                .select(pl.col("spectrum_row").cast(pl.Int64), "mol_id", "domain", "lib", "high_res")
                .join(scans.select("spectrum_row").lazy(), on="spectrum_row", how="semi").collect())
    scans = scans.join(metadata, on="spectrum_row", validate="1:1")
    if len(roster) != len(scans) or not (scans["mol_id"].cast(pl.Int64) == scans["qid"]).all():
        raise ValueError("Scan owners differ from the signed clean-z query roster")
    return (scans.filter(scan_status="usable").join(q.select("qid", "pool"), on="qid", validate="m:1")
            .filter(pl.col("adduct").is_in([a for a in scans["adduct"].drop_nulls().unique() if ion_channels(a)]))
            .sort("qid", "adduct", "spectrum_row"))


def _families(panels: Path, q: pl.DataFrame) -> tuple[Path, pl.DataFrame]:
    matches = [(Path(path), stamp) for path, stamp in read_json(panels)["inputs"].items()
               if Path(path).name.startswith("scaffolds_") and Path(path).suffix == ".parquet"]
    if len(matches) != 1:
        raise ValueError("Expected a signed scaffold projection")
    path, stamp = matches[0]
    require_digest(path, stamp)
    rows = (pl.scan_parquet(path).select(pl.col("mol_id").cast(pl.Int64).alias("qid"), "key", "scaffold")
            .join(q.select("qid").lazy(), on="qid", how="semi").collect())
    result = q.select("qid").join(rows, on="qid", validate="1:1").sort("qid")
    if len(result) != len(q) or result["key"].null_count():
        raise ValueError("The signed scaffold table does not cover every query")
    return path, result


def assign_foreign(masses: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximum-coverage one-to-one matching, then minimize log precursor distance."""
    gap = np.abs(np.log(masses[:, None] / masses[None, :]))
    peers = allowed & (gap <= np.log1p(MAX_RELATIVE))
    a, b = linear_sum_assignment(np.where(peers, gap, 1e6))
    valid = peers[a, b]
    return a[valid], b[valid]


def _foreign(scans: pl.DataFrame, identities: pl.DataFrame, roots: np.ndarray) -> pl.DataFrame:
    d = dict(zip(identities["qid"], identities.select("key", "scaffold").iter_rows(), strict=True))
    q_roots = defaultdict(set)
    for qid, row in scans.select("qid", "spectrum_row").iter_rows():
        q_roots[qid].add(int(roots[row]))
    result = []
    for _, part in scans.sort("spectrum_row").group_by("pool", "adduct", "domain", "high_res"):
        rows = part["spectrum_row"].to_numpy()
        masses = part["precursor_mz"].to_numpy()
        qids = part["qid"].to_list()
        valid = np.zeros((len(rows), len(rows)), dtype=bool)
        for a, left in enumerate(qids):
            left_key, left_scaffold = d[left]
            for b in range(a):
                right = qids[b]
                right_key, right_scaffold = d[right]
                valid[a, b] = valid[b, a] = (
                    left != right and left_key != right_key and (not left_scaffold or left_scaffold != right_scaffold)
                    and q_roots[left].isdisjoint(q_roots[right]))
        a, b = assign_foreign(masses, valid)
        result.extend((int(rows[i]), int(rows[j]), float(masses[j]), float(abs(masses[i] / masses[j] - 1)))
                      for i, j in zip(a, b, strict=True))
    return pl.DataFrame(result, schema={"spectrum_row": pl.Int64, "foreign_row": pl.Int64,
                                       "foreign_precursor": pl.Float64, "relative_distance": pl.Float64},
                        orient="row").sort("spectrum_row")


def _pack(scans: pl.DataFrame, qids: np.ndarray, store: Path, pairs: pl.DataFrame) -> tuple[tuple, str, pl.DataFrame]:
    offsets, mz, intensities = (np.load(store / f"{f}.npy", mmap_mode="r", allow_pickle=False)
                                for f in ("peak_off", "mz", "intensity"))
    loaded = {}
    digest = hashlib.sha256()
    for row in sorted(set(scans["spectrum_row"]) | set(pairs["foreign_row"])):
        head, tail = int(offsets[row]), int(offsets[row + 1])
        mass, intensity = np.asarray(mz[head:tail]), np.asarray(intensities[head:tail])
        for a in (np.array([row, head, tail], dtype="<i8"), mass, intensity):
            digest.update(a.tobytes())
        loaded[row] = mass, intensity
    groups_off = np.zeros(len(qids) + 1, dtype=np.int64)
    view_off = [0]
    channels, precursor, n_channels, charge = [], [], [], []
    view_arm, masses, weights, lengths, paired_rows = [], [], [], [], []
    by_query = {key[0]: value for key, value in scans.join(pairs, on="spectrum_row", how="left", validate="1:1")
                .group_by("qid", maintain_order=True)}

    def add(view: tuple[np.ndarray, np.ndarray], arm: int):
        values, intensity = view
        pad = PEAK_CAP - len(values)
        masses.append(np.pad(values, (0, pad)))
        weights.append(np.pad(intensity, (0, pad)))
        view_arm.append(arm)
        lengths.append(len(values))

    for i, qid in enumerate(qids):
        if qid in by_query:
            for (adduct,), scans_by_ion in by_query[qid].group_by("adduct", maintain_order=True):
                sign, signal, carriers = ion_channels(adduct)
                channels.append(np.pad(carriers, ((0, 2 - len(carriers)), (0, 0))))
                precursor.append(signal)
                charge.append(sign)
                n_channels.append(len(carriers))
                for row, pmz, donor, other in scans_by_ion.select(
                        "spectrum_row", "precursor_mz", "foreign_row", "foreign_precursor").iter_rows():
                    add(select_peaks(*loaded[row], pmz), 0)
                    if donor is not None:
                        limit = min(pmz, other)
                        right = select_peaks(*loaded[row], limit)
                        wrong = select_peaks(*loaded[donor], limit)
                        if len(right[0]) and len(wrong[0]):
                            add(right, 1)
                            add(wrong, 2)
                            paired_rows.append(row)
                view_off.append(len(lengths))
        groups_off[i + 1] = len(channels)
    arrays = (view_off, view_arm, groups_off, charge, precursor, channels, n_channels, masses, weights, lengths)
    coverage = (scans.select("qid", "pool", "spectrum_row", "lib").join(pairs, on="spectrum_row", how="left")
                .with_columns(paired_used=pl.col("spectrum_row").is_in(pl.Series(paired_rows, dtype=pl.Int64).implode())))
    return tuple(np.asarray(a) for a in arrays), digest.hexdigest(), coverage.sort("spectrum_row")


def _rank_members(candidates: pl.DataFrame, spectra: np.ndarray) -> pl.DataFrame:
    base = -.5 * (candidates["abs_ppm"].to_numpy() / PPM_SCALE) ** 2
    scores = [base, spectra[:, 0], *(base + INDEPENDENT_PEAKS * s for s in spectra[:, 1:].T)]
    rows = candidates.select("qid", "formula", "abs_ppm")
    arms = ARMS if spectra.shape[1] == 5 else ARMS + LOSS_ARMS
    return pl.concat([
        rows.with_columns(pl.lit(arm).alias("arm"), score=pl.Series(score))
        .sort("qid", "score", "abs_ppm", "formula", descending=[False, True, False, False])
        .with_columns(rank=pl.col("formula").cum_count().over("qid")).select(*SCHEMA)
        for arm, score in zip(arms, scores, strict=True)
    ]).sort("qid", "arm", "rank")


def _reserve_guard(ranks: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    """Promote the incumbent formula when it already belongs to the fixed menu."""
    mapping = dict(zip(("loss", "loss_matched", "loss_perm"), RESERVED_ARMS, strict=True))
    return (ranks.filter(pl.col("arm").is_in(list(mapping)))
            .join(queries.select("qid", issued="formula"), on="qid", validate="m:1")
            .with_columns(reserve=(pl.col("formula") == pl.col("issued")).fill_null(False),
                          arm=pl.col("arm").replace_strict(mapping))
            .sort("qid", "arm", "reserve", "rank", descending=[False, False, True, False])
            .with_columns(rank=pl.col("formula").cum_count().over("qid", "arm"))
            .with_columns(score=-pl.col("rank").cast(pl.Float64)).select(*SCHEMA))


def _edges(masses: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    links, losses = [], []
    for view, size in zip(masses, lengths, strict=True):
        parent, loss = loss_edges(view[:size], SIGMA_PPM, SIGMA_ABS)
        pad = ((0, PEAK_CAP - size), (0, 0))
        links.append(np.pad(parent, pad, constant_values=-1))
        losses.append(np.pad(loss, pad, constant_values=-1))
    return np.stack(links), np.stack(losses)


def stage(data: Path, diagnosis: Path, audit: Path, out: Path, losses: bool = False) -> None:
    with usage.Scope() as scope:
        signed, queries, panels = _diagnosis(diagnosis, data)
        source = read_json(audit / "manifest.json")
        if source["format"] != "c3-open-catalogue-audit-v1" or source["inputs"]["slates"] != signed["inputs"]["slates"]:
            raise ValueError("Native formula menus and scans must bind the same macro slates")
        windows = output(audit, source, "formula-windows.parquet")
        candidates = (pl.scan_parquet(windows).filter(panel="clean_z", source="db_live_index")
                      .select("qid", "formula", "abs_ppm").collect().sort("qid", "formula"))
        if (candidates.select("qid", "formula").is_duplicated().any()
                or candidates.join(queries.select("qid"), on="qid", how="anti").height
                or not candidates["abs_ppm"].is_finite().all()):
            raise ValueError("Native formula tape must have unique candidates and finite precursor residuals")
        scans = _physical(data, diagnosis, signed, queries)
        path, identities = _families(panels, queries)
        roots, _, copy_proof = copy_guard(data, panels)
        eligible = _foreign(scans, identities, roots)
        store = data / CORPUS_META.parent
        if str(store.resolve()) != read_json(panels)["config"]["spectra"]["clean_z"]:
            raise ValueError("Diagnosis and spectra store have different ordinal roles")
        arrays, peak_digest, paired = _pack(scans, queries["qid"].to_numpy(), store, eligible)
        dense = np.searchsorted(queries["qid"].to_numpy(), candidates["qid"].to_numpy())
        vectors = {f: formula_vector(parse_formula(f)) for f in candidates["formula"].unique()}
        formula = np.stack([vectors[f] for f in candidates["formula"]]).astype(np.int64)
        size = np.prod(1 + formula[:, [e != "H" for e in ELEMENTS]], axis=1)
        # Scatter heavy hypotheses across the native scheduler's contiguous partitions.
        workers = min(grant(), numba.config.NUMBA_NUM_THREADS)
        numba.set_num_threads(workers)
        expensive = np.argsort(-size, kind="stable")
        order = np.concatenate([expensive[i::workers] for i in range(workers)])
        print(f"Scoring {len(formula):,} formulas, {int(size.sum()):,} heavy partitions, {int(arrays[-1].sum()):,} peaks.", flush=True)
        edges = _edges(arrays[-3], arrays[-1]) if losses else ()
        scores = spectral_scores(formula, dense, order, *arrays, *edges)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite spectrum formula evidence")
        ranks = _rank_members(candidates, scores)
        if losses:
            ranks = pl.concat([ranks, _reserve_guard(ranks, queries)]).sort("qid", "arm", "rank")
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        tables = {"ranks.parquet": ranks, "pairs.parquet": paired}
        for name, frame in tables.items():
            frame.write_parquet(dest / name)
        stamp = receipt.receipt({"diagnosis": diagnosis / "stage.json", "source_audit": audit / "manifest.json",
                                 "c3": data / C3 / "manifest.json", "scaffolds": path},
                                {"format": FORMAT, "copy_guard": copy_proof, "selected_raw_peak_sha256": peak_digest,
                                 "pair_max_relative_gap": MAX_RELATIVE, "peak_cap": PEAK_CAP,
                                 "sigma_ppm": SIGMA_PPM, "sigma_abs": SIGMA_ABS, "signal_mixture": SIGNAL,
                                 "precursor_ppm_scale": PPM_SCALE, "effective_peaks": INDEPENDENT_PEAKS,
                                 "arms": ARMS + LOSS_ARMS + RESERVED_ARMS if losses else ARMS,
                                 "workers": workers, "hypotheses": len(formula), "heavy_partitions": int(size.sum()),
                                 "scope": scope.report()})
        stamp["outputs"] = {f: receipt.file_digest(dest / f) for f in tables}
        receipt.write(dest / "stage.json", stamp)


def _intervals(frame: pl.DataFrame, left: str, right: str) -> dict:
    families = frame.group_by("family").agg(
        n=pl.len(), **{f"d{k}": ((pl.col(left) <= k).fill_null(False).cast(pl.Int64)
                                 - (pl.col(right) <= k).fill_null(False).cast(pl.Int64)).sum() for k in (1, 3, 5, 10)}
    ).sort("family")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(families), (DRAWS, len(families)))
    sizes = families["n"].to_numpy()[idx].sum(axis=1)
    return {str(k): (families[f"d{k}"].sum() / len(frame),
                      *np.quantile(families[f"d{k}"].to_numpy()[idx].sum(axis=1) / sizes, [.025, .975]).tolist())
            for k in (1, 3, 5, 10)}


def read(data: Path, diagnosis: Path, staged: Path, out: Path) -> None:
    with usage.Scope() as scope:
        _, q, panels = _diagnosis(diagnosis, data)
        stage_path = staged / "stage.json"
        stage_receipt = read_json(stage_path)
        if stage_receipt["config"]["format"] != FORMAT:
            raise ValueError("Unexpected spectral formula stage")
        require_digest(diagnosis / "stage.json", stage_receipt["inputs"]["diagnosis"])
        require_digest(data / C3 / "manifest.json", stage_receipt["inputs"]["c3"])
        path, families = _families(panels, q)
        require_digest(path, stage_receipt["inputs"]["scaffolds"])
        ranks = pl.read_parquet(require_digest(staged / "ranks.parquet", stage_receipt["outputs"]["ranks.parquet"]))
        pairs = pl.read_parquet(require_digest(staged / "pairs.parquet", stage_receipt["outputs"]["pairs.parquet"]))
        truth_path = _truth_path(data / C3)
        truth = pl.read_parquet(truth_path, columns=["panel", "pool", "qid", "formula"]).filter(
            (pl.col("panel") == "clean_z") & pl.col("pool").is_in(list(SIZES))).sort("qid").cast({"qid": pl.Int64})
        if not q.select("qid", "pool").equals(truth.select("qid", "pool")):
            raise ValueError("Late labels must have identical query geometry")
        hit = ranks.join(truth.select("qid", "formula"), on=["qid", "formula"], validate="m:1")
        counts = pairs.group_by("qid").agg(matched=pl.col("paired_used").sum(), scans=pl.len())
        per_query = (truth.rename({"formula": "truth_formula"}).join(
            q.select("qid", issued="formula"), on="qid", validate="1:1").join(
                families.with_columns(family=pl.when(pl.col("scaffold").str.len_chars() > 0).then("scaffold")
                                      .otherwise("key")).select("qid", "family"), on="qid", validate="1:1")
            .join(counts, on="qid", how="left", validate="1:1")
            .join(hit.select("qid", "arm", "rank").pivot(on="arm", index="qid", values="rank"),
                  on="qid", how="left", validate="1:1")
            .with_columns(pl.col("matched", "scans").fill_null(0))
            .with_columns(guarded=pl.when(pl.col("issued") == pl.col("truth_formula")).then(1)).sort("qid"))
        reports = {}
        groups = ("all", "matched")
        modes = ("guarded", *stage_receipt["config"].get("arms", ARMS))
        for pool in SIZES:
            panel = per_query.filter(pool=pool)
            reports[pool] = {}
            for group in groups:
                f = panel if group == "all" else panel.filter(pl.col("matched") > 0)
                entry = {"n": len(f), "families": f["family"].n_unique(),
                         "scans": int(f["scans"].sum()), "matched_scans": int(f["matched"].sum())}
                for mode in modes:
                    entry[mode] = {"menu": f[mode].is_not_null().sum(),
                                   **{str(k): (f[mode] <= k).sum() for k in (1, 3, 5, 10)}}
                entry["paired_intervals"] = {
                    "right_vs_precursor": _intervals(f, "right", "precursor"),
                    "right_vs_density": _intervals(f, "right", "density"),
                    "right_matched_vs_perm": _intervals(f, "right_matched", "perm"),
                }
                if "loss" in modes:
                    entry["paired_intervals"] |= {
                        "loss_vs_right": _intervals(f, "loss", "right"),
                        "loss_matched_vs_perm": _intervals(f, "loss_matched", "loss_perm"),
                        "reserved_vs_loss": _intervals(f, "reserved", "loss"),
                        "reserved_matched_vs_perm": _intervals(f, "reserved_matched", "reserved_perm"),
                    }
                reports[pool][group] = entry
        matching = (pairs.filter("paired_used").group_by("pool").agg(
            p50_rel=pl.col("relative_distance").median(), p95_rel=pl.col("relative_distance").quantile(.95))
            .sort("pool").to_dicts())
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        per_query.write_parquet(dest / "per-query.parquet")
        stamp = receipt.receipt({"stage": stage_path, "truth": truth_path},
                                {"format": FORMAT, "report": reports, "matching": matching, "scope": scope.report()})
        stamp["outputs"] = {"per-query.parquet": receipt.file_digest(dest / "per-query.parquet")}
        receipt.write(dest / "read.json", stamp)
    for pool, report in reports.items():
        print(pool, {arm: [report["all"][arm][str(k)] for k in (1, 3, 5, 10)] for arm in modes}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--diagnosis", type=Path, required=True)
    sub = parser.add_subparsers(dest="phase", required=True)
    issue = sub.add_parser("stage")
    issue.add_argument("--audit", type=Path, required=True)
    issue.add_argument("--out", type=Path, required=True)
    issue.add_argument("--loss-graph", action="store_true")
    report = sub.add_parser("read")
    report.add_argument("--stage", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "stage":
        stage(args.data.resolve(), args.diagnosis.resolve(), args.audit.resolve(), args.out.resolve(), args.loss_graph)
    else:
        read(args.data.resolve(), args.diagnosis.resolve(), args.stage.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
