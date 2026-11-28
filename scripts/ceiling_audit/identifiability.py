"""Measure held query/rival entropy overlap with independent same-key repeats."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.data.domains import DOMAIN_INDEX
from casmi.data.splits import CLASS_MIX
from casmi.forward.refit import require_reference_prefix
from casmi.spectra import LIBS, SpectrumStore
from casmi.spectral import entropy_similarity
from scripts.analog_ctx.coverage import copies_from_store
from scripts.bench.series_copies import Reference, audit
from scripts.frag_physics.roster import Inputs, read
from scripts.iso_rag.c1_census import HISTORICAL_PROCESSED, source_snapshots
from scripts.iso_rag.reference_guard import copy_components
from scripts.librival.likelihood import gather_peaks

PANELS = {"w1": 1713, "np500-k128": 500, "h1-k128": 154, "z_np": 204}
EXTERNAL_PANELS = ("np500-k128", "h1-k128")
PEAK_FILES = ("peak_off.npy", "mz.npy", "intensity.npy")
WIDE = Path("tmp/iso_rag_20261125/wide-donors")
LEDGERS = Path("tmp/lead_ideas_20261126")
Z = Path("tmp/c3_search_20261124/inputs")
LIBRARY = Path("library/spectra_store")
COLS = ("qid", "truth_key", "truth_formula", "spectra")
LIBRARY_META = ("spec_id", "mol_id", "mode", "precursor_mz", "adduct_id", "domain_id",
                "high_res", "lib_id", "n_peaks")
UNKNOWN_DOMAIN = DOMAIN_INDEX["unknown"]
REFERENCE_LIBRARIES = frozenset(LIBS) - {"unknown"} | {"massbank_ext"}
DRAWS = 2000


def roster(data: Path, inputs: Inputs) -> tuple[pl.DataFrame, dict[str, Path]]:
    frames, stores = [], {}
    for panel in ("w1", *EXTERNAL_PANELS):
        lane = data / WIDE / f"{panel}-input"
        manifest = read(inputs.bind(lane / "input.json"))
        bag_spec = manifest["tables"]["bags"]
        bags = pl.read_parquet(inputs.bind(lane / bag_spec["path"], bag_spec["digest"]))
        path = data / LEDGERS / f"error_budget_{panel}.parquet"
        w1_sha = "c33ec6a1ae824c054a0ccee927d26b609953c8798b51fc7664fa06668e9cced5"
        ledger = pl.read_parquet(inputs.bind(path, w1_sha if panel == "w1" else None))
        ledger = ledger.filter("guarded")
        if panel == "w1":
            ledger = ledger.filter(~pl.col("any_candidate_identity_donor"))
        if (ledger.join(bags, on=["bag_id", "spectra"], how="anti").height
                or ledger.height != PANELS[panel] or ledger["qid"].n_unique() != ledger.height):
            raise ValueError(f"{panel}: roster differs from the signed acquisition tape")
        frames.append(ledger.select(*COLS, pl.col("cls") if panel == "w1" else pl.lit(None).cast(pl.String).alias("cls"))
                      .with_columns(panel=pl.lit(panel), qid=pl.col("qid").cast(pl.Int64)))
        store = manifest["stores"]["query_store"]
        stores[panel] = Path(store["path"])
        signed_files = ("adducts.txt", "meta.parquet", "ce.npy")
        if panel in EXTERNAL_PANELS:
            signed_files += PEAK_FILES
        for file in signed_files:
            inputs.bind(stores[panel] / file, store["files"][file])

    manifest = read(inputs.bind(data / Z / "panels.json"))
    z_query = inputs.bind(data / Z / "queries.parquet", manifest["outputs"]["queries.parquet"]["sha256"])
    z_truth = inputs.bind(data / Z / "truths.parquet", manifest["outputs"]["truths.parquet"]["sha256"])
    z = (pl.scan_parquet(z_query).filter(panel="clean_z", pool="z_np")
         .join(pl.scan_parquet(z_truth), on=["panel", "pool", "qid", "formula"], validate="1:1")
         .select("qid", "spectra", truth_formula="formula", truth_key="mkey").collect())
    if z.height != PANELS["z_np"] or z["truth_key"].null_count():
        raise ValueError("z_np: truth keys differ from the signed roster")
    frames.append(z.select(*COLS, pl.lit("z_np").alias("panel"), pl.lit("C3").alias("cls")))
    stores["z_np"] = Path(manifest["config"]["spectra"]["clean_z"])
    return pl.concat(frames, how="diagonal").sort("panel", "qid"), stores


def selected_rows(queries: pl.DataFrame, name: str) -> np.ndarray:
    return queries.filter(panel=name)["spectra"].explode(empty_as_null=False).unique().sort().to_numpy()


def versioned_ce(lib: Path, data: Path, inputs: Inputs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stamp = (lib / "mz.npy").stat()
    version = data / "libmatch/store/k128" / f"mz.npy.{stamp.st_size}.{stamp.st_mtime_ns}"
    return tuple(np.load(inputs.bind(version / f"{name}.npy"), mmap_mode="r")
                 for name in ("ce_unit", "ce_lo", "ce_hi"))


def labelled_references(data: Path, queries: pl.DataFrame, lib: SpectrumStore,
                        energy: tuple[np.ndarray, np.ndarray, np.ndarray], inputs: Inputs) -> pl.DataFrame:
    owner_path = inputs.bind(data / "library/structures.parquet")
    owners = pl.read_parquet(owner_path, columns=["mol_id", "key", "formula", "smiles"]).filter(
        pl.col("formula").is_in(queries["truth_formula"].unique().implode())
    )
    atlas = pl.read_parquet(inputs.bind(data / "tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet"),
                            columns=["mol_id", "smiles", "metric_key"])
    owners = (owners.join(atlas, on=["mol_id", "smiles"], how="left", validate="1:1")
              .select("mol_id", "formula", pl.coalesce("metric_key", "key").alias("key"),
                      pl.col("metric_key").is_not_null().alias("atlas_bound")))
    manifest = read(inputs.bind(data / "library/library.json"))
    meta = pl.read_parquet(lib.path / "meta.parquet", columns=[*LIBRARY_META, "lib"])
    if (manifest["format"] != 2 or manifest["added"]["lib"] != "massbank_ext"
            or set(meta["lib"].unique()) - REFERENCE_LIBRARIES):
        raise ValueError("reference release differs from the approved competition plus MassBank source")
    units, lo, hi = energy
    if len(units) != len(lib) or meta.height != len(lib):
        raise ValueError("reference CE and peak stores have different physical ordinals")
    refs = (meta.with_row_index("ref_row")
            .select("ref_row", "mol_id", "lib_id", "domain_id", "high_res", "adduct_id", "n_peaks")
            .join(owners, on="mol_id", how="inner", validate="m:1")
            .filter(pl.col("key").str.len_bytes() == 14).sort("ref_row"))
    rows = refs["ref_row"].to_numpy()
    unit = units[rows]
    known = (unit > 0) & np.isfinite(lo[rows]) & np.isfinite(hi[rows])
    ce_lo = np.where(known, np.round(np.where(known, lo[rows], 0) / 5), -1).astype(np.int32)
    ce_hi = np.where(known, np.round(np.where(known, hi[rows], 0) / 5), -1).astype(np.int32)
    return refs.with_columns(ce_unit=pl.Series(np.where(known, unit, 0)), ce_lo5=pl.Series(ce_lo),
                             ce_hi5=pl.Series(ce_hi))


def compact_external_copies(lib: SpectrumStore, lib_modes: pl.Series, refs: pl.DataFrame, store: SpectrumStore,
                            scans: np.ndarray, before: np.ndarray) -> tuple[np.ndarray, dict]:
    """Replay processed copy guards for a separate physical query store."""
    ref_rows = refs["ref_row"].to_numpy()
    rows = ref_rows[(~before[ref_rows]) & (refs["n_peaks"].to_numpy() >= 8)]
    ref_off, ref_mz, ref_int = gather_peaks(rows, lib.peak_off, lib.mz, lib.intensity)
    query_off, query_mz, query_int = gather_peaks(scans, store.peak_off, store.mz, store.intensity)
    meta = pl.concat([lib_modes.gather(rows), store.meta["mode"].gather(scans)]).to_frame()
    raw = Reference(meta, np.r_[lib.precursor_mz[rows], store.precursor_mz[scans]],
                    np.r_[ref_mz, query_mz], np.r_[ref_int, query_int], np.r_[ref_off, ref_off[-1] + query_off[1:]])
    hits, counts = audit(raw, np.arange(len(rows), len(raw)), np.arange(len(raw)) < len(rows))
    return rows[hits["reference_row"].to_numpy()], counts


def copy_guard(data: Path, queries: pl.DataFrame, paths: dict[str, Path], stores: dict[str, SpectrumStore],
               lib: SpectrumStore, refs: pl.DataFrame, inputs: Inputs) -> tuple[np.ndarray, np.ndarray, dict]:
    analog = read(inputs.bind(data / "tmp/analog_ctx_20261124/coverage/coverage.json"))["guard"]
    signed_mirror = analog["mirrors"]
    meta = pl.read_parquet(inputs.bind(lib.path / "meta.parquet", signed_mirror["serving_meta"]), columns=list(LIBRARY_META))
    exact, registered, proofs = source_snapshots(data, meta, signed_mirror)
    legacy = pl.read_parquet(inputs.bind(data / HISTORICAL_PROCESSED, analog["processed_copy_input"]),
                             columns=["kind", "row"]).filter(kind="processed")["row"].to_numpy()
    w1_dir = data / WIDE / "w1-input"
    stage = read(inputs.bind(w1_dir / "stage.json"))
    contained = "contained-copy-witnesses.parquet"
    w1_extra = pl.read_parquet(inputs.bind(w1_dir / contained, stage["outputs"][contained]))
    all_pairs = np.concatenate((registered, w1_extra.select("query_row", "reference_row").to_numpy()))
    components = copy_components(exact, all_pairs)
    corpus = paths["w1"]
    require_reference_prefix(pl.read_parquet(corpus / "meta.parquet", columns=["spec_id", "mol_id"]), meta)
    if paths["z_np"].resolve() != corpus.resolve():
        raise ValueError("z_np acquisition rows do not address the signed corpus")
    w1 = np.union1d(selected_rows(queries, "w1"), selected_rows(queries, "z_np"))
    other_copy = [copies_from_store(lib, stores[panel], selected_rows(queries, panel))
                  for panel in EXTERNAL_PANELS]
    blocked = np.unique(np.concatenate((w1, legacy, *other_copy)))
    before = np.isin(components, components[blocked])
    # Scan only still-eligible formula references against the selected corpus acquisitions.
    keep = np.zeros(len(lib), dtype=bool)
    ref_ids = refs["ref_row"].to_numpy()
    keep[ref_ids] = (~before[ref_ids]) & (refs["n_peaks"].to_numpy() >= 8)
    raw = Reference(meta.select("mode"), lib.precursor_mz, lib.mz, lib.intensity, lib.peak_off)
    extra, counts = audit(raw, w1, keep)
    blocked = np.union1d(blocked, extra["reference_row"].to_numpy())
    final = np.isin(components, components[blocked])
    external = {}
    for panel in EXTERNAL_PANELS:
        formulas = queries.filter(panel=panel)["truth_formula"].unique().implode()
        subset = refs.filter(pl.col("formula").is_in(formulas))
        found, external[panel] = compact_external_copies(
            lib, meta["mode"], subset, stores[panel], selected_rows(queries, panel), final
        )
        final |= np.isin(components, components[found])
    return components, final, {"registered": proofs, "exact_receipt": signed_mirror, "replay": counts,
                               "external_replay": external, "processed_extra": extra.height,
                               "blocked_reference_rows": int(final.sum())}

REFERENCE_CELLS = ("adduct_id", "lib_id", "domain_id", "high_res", "ce_unit", "ce_lo5", "ce_hi5")
QUERY_SCHEMA = {"panel": pl.String, "qid": pl.Int64, "cls": pl.String, "truth_key": pl.String,
                "truth_formula": pl.String, "query_scans": pl.Int64, "physical_rivals": pl.Int64,
                "independent_rivals": pl.Int64, "matched_rivals": pl.Int64, "tested_rivals": pl.Int64,
                "separated_rivals": pl.Int64, "overlap_rivals": pl.Int64, "placebo_contrasts": pl.Int64,
                "placebo_separated": pl.Int64, "query_domain_rivals": pl.Int64, "known_ce_rivals": pl.Int64}
PAIR_SCHEMA = {"panel": pl.String, "qid": pl.Int64, "rival_key": pl.String, "independent_reference": pl.Boolean,
               "match_cells": pl.Int64, "test_cells": pl.Int64, "separated_cells": pl.Int64,
               "matched_pair_wins": pl.Float64, "query_domain_cells": pl.Int64, "known_ce_cells": pl.Int64,
               "replicate_scale_status": pl.String}


def reference_buckets(refs: pl.DataFrame, components: np.ndarray, blocked: np.ndarray) -> tuple[dict, dict, dict, int]:
    """Keep three independent same-key acquisitions per physical reference condition."""
    rows = refs["ref_row"].to_numpy()
    kept = (refs.with_columns(copy_group=pl.Series(components[rows]))
            .filter(pl.Series(~blocked[rows] & (refs["n_peaks"].to_numpy() >= 3))))
    conflicted = kept.group_by("copy_group").agg(pl.col("key").n_unique()).filter(pl.col("key") > 1)
    kept = kept.join(conflicted.select("copy_group"), on="copy_group", how="anti", maintain_order="left")
    selected = (kept.filter(pl.col("adduct_id") >= 0)
                .unique(["formula", "key", *REFERENCE_CELLS, "copy_group"], keep="first", maintain_order=True)
                .group_by("formula", "key", *REFERENCE_CELLS, maintain_order=True)
                .agg(pl.col("ref_row").head(3)))
    physical = {formula: set(keys) for formula, keys in refs.group_by("formula").agg(pl.col("key").unique()).iter_rows()}
    candidates = {formula: set(keys) for formula, keys in kept.group_by("formula").agg(pl.col("key").unique()).iter_rows()}
    buckets = defaultdict(lambda: defaultdict(dict))
    for formula, key, *cell, rows in selected.iter_rows():
        buckets[formula][key][tuple(cell)] = rows
    return physical, candidates, buckets, len(conflicted)


def fragment_arrays(store: SpectrumStore, row: int) -> tuple[np.ndarray, np.ndarray]:
    mz, intensity = store.peaks(row)
    limit = np.searchsorted(mz, store.precursor_mz[row] - 1.6)
    return mz[:limit], intensity[:limit]


def score_cell(q: tuple[np.ndarray, np.ndarray], lib: SpectrumStore, row: int, fine: bool) -> float | None:
    mz, intensity = fragment_arrays(lib, row)
    if len(mz) < 3 or not np.any(intensity > 0):
        return None
    da, ppm = (0.01, 10.0) if fine else (0.3, 0.0)
    return entropy_similarity(*q, mz, intensity, da, ppm)


def evaluate(row: dict, store: SpectrumStore, lib: SpectrumStore, physical: set, candidates: set,
             by_key: dict, cache: dict, energy: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
             ) -> tuple[tuple, list[tuple]]:
    truth = row["truth_key"]
    panel, qid = row["panel"], row["qid"]
    own = by_key.get(truth, {})
    rivals = physical - {truth}
    independent = candidates - {truth}
    counts = defaultdict(lambda: [0, 0, 0, 0.0, 0, 0])
    placebo, separated = 0, 0
    cells = defaultdict(list)
    for key in independent:
        for cell, (reference, *_) in by_key.get(key, {}).items():
            if cell in own:
                cells[cell].append((key, reference))

    def score(scan: int, q: tuple[np.ndarray, np.ndarray], reference: int, fine: bool) -> float | None:
        addr = (store.path, scan, reference)
        if addr not in cache:
            cache[addr] = score_cell(q, lib, reference, fine)
        return cache[addr]

    # No max-similarity selection. Every matching query scan tests the
    # same metadata-selected reference for each rival in each condition.
    for scan in row["spectra"]:
        adduct = int(store.adduct_id[scan])
        if store.adducts.names != lib.adducts.names:
            label = store.meta["adduct"][scan]
            adduct = lib.adducts.index.get(label, -1)
        q = fragment_arrays(store, scan)
        if adduct < 0 or len(q[0]) < 3 or not np.any(q[1] > 0):
            continue

        ce = None
        if energy is not None:
            units, lo, hi = energy
            if units[scan] > 0 and np.isfinite(lo[scan]) and np.isfinite(hi[scan]):
                ce = (units[scan], round(float(lo[scan]) / 5), round(float(hi[scan]) / 5))
        for cell, others in cells.items():
            if cell[0] != adduct:
                continue
            fine = bool(store.high_res[scan] and cell[3])
            same_domain = (cell[2] != UNKNOWN_DOMAIN and store.domain_id[scan] == cell[2]
                           and store.high_res[scan] == cell[3])
            reps = [score(scan, q, ref, fine) for ref in own[cell]]
            reps = [sim for sim in reps if sim is not None]
            if not reps:
                continue
            if len(reps) >= 3:
                placebo += 1
                separated += reps[2] < min(reps[:2])
            for key, ref in others:
                sim = score(scan, q, ref, fine)
                if sim is None:
                    continue
                c = counts[key]
                c[0] += 1
                c[3] += (sim < reps[0]) + .5 * (sim == reps[0])
                if len(reps) >= 2:
                    c[1] += 1
                    c[2] += sim < min(reps[:2])
                    c[4] += int(same_domain)
                    c[5] += int(same_domain and ce == cell[4:])
    pairs = []
    for key in sorted(rivals):
        match, tests, below, wins, same_domain, same_ce = counts.get(key, (0, 0, 0, 0.0, 0, 0))
        status = "separated" if below else ("overlap" if tests else "unsupported")
        pairs.append((panel, qid, key, key in independent, match, tests, below, wins, same_domain, same_ce, status))
    q = (panel, qid, row["cls"], truth, row["truth_formula"], len(row["spectra"]), len(rivals), len(independent),
         sum(c[0] > 0 for c in counts.values()), sum(c[1] > 0 for c in counts.values()),
         sum(c[2] > 0 for c in counts.values()), sum(c[1] > 0 and c[2] == 0 for c in counts.values()),
         placebo, int(separated), sum(c[4] > 0 for c in counts.values()), sum(c[5] > 0 for c in counts.values()))
    return q, pairs


def readout(queries: pl.DataFrame, board: bool = False) -> dict:
    metrics = (
        ("any_measured", pl.col("physical_rivals") > 0, pl.lit(1)),
        ("any_matched", pl.col("matched_rivals") > 0, pl.lit(1)),
        ("any_tested", pl.col("tested_rivals") > 0, pl.lit(1)),
        ("any_same_query_domain", pl.col("query_domain_rivals") > 0, pl.lit(1)),
        ("any_same_known_query_ce", pl.col("known_ce_rivals") > 0, pl.lit(1)),
        ("any_overlap", pl.col("overlap_rivals") > 0, pl.lit(1)),
        ("any_overlap_possible_measured", (pl.col("overlap_rivals") > 0)
         | (pl.col("physical_rivals") > pl.col("tested_rivals")), pl.lit(1)),
        ("any_overlap_qualified", pl.col("overlap_rivals") > 0, pl.col("tested_rivals") > 0),
        ("tested_pair_share", pl.col("tested_rivals"), pl.col("physical_rivals")),
        ("separated_pairs", pl.col("separated_rivals"), pl.col("tested_rivals")),
        ("replicate_placebo_separated", pl.col("placebo_separated"), pl.col("placebo_contrasts")),
    )
    cols = [expr.cast(pl.Int64).alias(f"{name}_{i}")
            for name, successes, total in metrics for i, expr in enumerate((successes, total))]
    weights = CLASS_MIX if board else {name: len(block) / len(queries)
                                     for (name,), block in queries.group_by("cls")}
    by_class = queries.partition_by("cls", as_dict=True)
    if not all((name,) in by_class for name in weights):
        return {"unsupported_board_weight": sum(w for name, w in weights.items() if (name,) not in by_class)}
    rng = np.random.default_rng(0)
    bootstrap = np.zeros((DRAWS, len(cols)))
    point = np.zeros(len(cols))
    counts = np.zeros(len(cols), np.int64)
    for name in sorted(weights, key=str):
        cell = by_class[(name,)].sort("qid").select(cols).to_numpy()
        point += weights[name] * cell.mean(axis=0)
        counts += cell.sum(axis=0)
        for start in range(0, DRAWS, 128):
            block = bootstrap[start:start + 128]
            sample = rng.integers(len(cell), size=(len(block), len(cell)))
            block += weights[name] * cell[sample].mean(axis=1)
    out = {}
    for i, (name, _, _) in enumerate(metrics):
        successes, total = point[2*i:2*i+2]
        if total == 0:
            out[name] = None
            continue
        num, den = bootstrap[:, 2*i:2*i+2].T
        supported = den > 0
        low, high = np.quantile(num[supported] / den[supported], [.025, .975])
        out[name] = {"rate": successes / total, "ci95": [float(low), float(high)],
                     "n": int(counts[2*i+1]), "n_successes": int(counts[2*i]),
                     "empty_bootstrap_draws": int((~supported).sum())}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope(whole=True) as scope:
        queries, paths = roster(args.data, inputs)
        lib = SpectrumStore(args.data / LIBRARY)
        stores = {panel: SpectrumStore(path) if panel in EXTERNAL_PANELS else lib
                  for panel, path in paths.items()}
        energy = versioned_ce(lib.path, args.data, inputs)
        refs = labelled_references(args.data, queries, lib, energy, inputs)
        print(f"{len(queries)} queries, {len(refs)} formula-bound reference rows", flush=True)
        components, blocked, guard = copy_guard(args.data, queries, paths, stores, lib, refs, inputs)
        physical, candidates, buckets, conflicts = reference_buckets(refs, components, blocked)
        q_records, p_records, cache = [], [], {}
        for row in queries.iter_rows(named=True):
            panel, formula = row["panel"], row["truth_formula"]
            q, p = evaluate(row, stores[panel], lib, physical.get(formula, set()),
                            candidates.get(formula, set()), buckets.get(formula, {}), cache,
                            energy if stores[panel] is lib else None)
            q_records.append(q)
            p_records.extend(p)
        measured = pl.DataFrame(q_records, schema=QUERY_SCHEMA, orient="row")
        pairs = pl.DataFrame(p_records, schema=PAIR_SCHEMA, orient="row")
        panels = {panel: readout(measured.filter(panel=panel)) for panel in PANELS}
        panels["board_w1"] = readout(measured.filter(panel="w1"), board=True)
        for filename, frame in (("identifiability_queries.parquet", measured), ("identifiability_pairs.parquet", pairs)):
            frame.write_parquet(args.out / filename)
    description = ("A rival is separated when its entropy similarity falls below both independent truth acquisitions "
                   "in any measured reference condition. Overlap means no qualified measured cell separated the rival. "
                   "Both outcomes are conditional on acquisition and comparator coverage.")
    result = {
        "definition": description, "panels": panels, "copy_guard": guard, "inputs": inputs.digests,
        "physical_comparisons": len(cache), "reference_rows": refs.height, "cross_label_copy_groups": conflicts,
        "query_ce_source": {"w1": "library", "z_np": "library", "np500-k128": None, "h1-k128": None},
        "library_peak_identity": {name: receipt.file_identity(lib.path / name) for name in PEAK_FILES},
        "reference_rows_atlas_bound": refs["atlas_bound"].sum(), "query_cells": measured.group_by("panel", "cls").len().to_dicts(),
        "usage": scope.report(), "process": usage.process(),
    }
    (args.out / "identifiability.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"panels": panels, "usage": result["usage"], "process": result["process"]}, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("POLARS_MAX_THREADS", os.environ.get("MLQ_CPUS", "2"))
    main()
