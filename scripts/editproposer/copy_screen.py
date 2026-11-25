"""Remove measured edit-pair owners with a contained acquisition copy of a held spectrum."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.cache import write_part
from casmi.forward.refit import selection_copy_mask
from scripts.bench import series_copies
from scripts.bench.series_copies import MIN_PEAKS, Reference, audit
from scripts.setrank.transfer_guard import ARRAYS, H1_STORE, NP_STORE

ANALOG = Path("tmp/analog_ctx_20261124/coverage/coverage.json")
CORPUS = Path("corpus/spectra_store")
C3 = Path("tmp/c3_search_20261124/inputs")
SIM = Path("tmp/simdata_20261124/guard-v2/manifest.json")
H1_COMPACT = Path("tmp/simdata_20261124/h1-compact")
H1_RAW = Path("splits/panel_policy_fresh.parquet")
W1 = Path("splits/queries.parquet")


@dataclass(frozen=True)
class Selection:
    panel: str
    store: Reference
    rows: np.ndarray


def checked(path: Path, digest: dict) -> Path:
    if receipt.file_digest(path) != {key: digest[key] for key in ("bytes", "sha256")}:
        raise ValueError(f"copy-screen input changed: {path}")
    return path


def c3_input(data: Path, manifest: dict, relative: Path) -> Path:
    inputs = manifest["inputs"]
    matches = [value for name, value in inputs.items() if name.endswith(f"/data/{relative.as_posix()}")]
    if len(matches) != 1:
        raise ValueError(f"copy-screen source missing from the C3 receipt: {relative}")
    return checked(data / relative, matches[0])


def rows_for_bags(bags: pl.DataFrame, owner: str, store: Reference, panel: str) -> np.ndarray:
    row_lists = bags["spectra"]
    if not isinstance(row_lists.dtype, pl.List) or not row_lists.dtype.inner.is_integer():
        raise ValueError(f"{panel}: acquisition IDs must be integer lists")
    if row_lists.null_count() or row_lists.list.eval(pl.element().is_null()).list.any().any():
        raise ValueError(f"{panel}: missing acquisition IDs")
    rows = row_lists.explode(empty_as_null=False).to_numpy().astype(np.int64, copy=False)
    owners = np.repeat(bags[owner].to_numpy(), row_lists.list.len().to_numpy())
    if not len(rows) or rows.min() < 0 or rows.max() >= len(store):
        raise ValueError(f"{panel}: acquisitions do not address the signed store")
    if not np.array_equal(store.meta["mol_id"].to_numpy()[rows], owners):
        raise ValueError(f"{panel}: stored acquisitions do not bind to the declared owners")
    return np.unique(rows)


def read_raw_h1(path: Path) -> Reference:
    rows = pl.read_parquet(path, columns=["key", "mode", "precursor_mz", "mz", "intensity", "n_peaks"])
    sizes = rows["mz"].list.len().to_numpy()
    if (rows["key"].n_unique() != 156 or rows["key"].null_count() or
            not np.array_equal(sizes, rows["n_peaks"].to_numpy()) or
            not np.array_equal(sizes, rows["intensity"].list.len().to_numpy())):
        raise ValueError("H1's original held spectrum bytes do not bind to their roster")
    if rows["mz"].list.eval(pl.element().diff() < 0).list.any().any():
        raise ValueError("H1's original held peaks must be sorted by m/z")
    meta = rows.select("mode", "precursor_mz")
    return Reference(meta, meta["precursor_mz"].to_numpy(), rows["mz"].explode(empty_as_null=False).to_numpy(),
                     rows["intensity"].explode(empty_as_null=False).to_numpy(), np.r_[0, sizes.cumsum()])


def read_inputs(data: Path, guard: Path):
    path = guard / "guard.json"
    guard_manifest = json.loads(path.read_text())
    owner_file = checked(guard / "eligible-owners.parquet", guard_manifest["outputs"]["eligible-owners.parquet"])
    fit = pl.read_parquet(owner_file)
    if fit["mol_id"].n_unique() != len(fit) or fit["scans"].list.len().min() in (None, 0):
        raise ValueError("the guarded fit must have one nonempty acquisition bag per measured owner")
    c3_path = data / C3 / "panels.json"
    c3 = json.loads(c3_path.read_text())
    c3_q = checked(data / C3 / "queries.parquet", c3["outputs"]["queries.parquet"])
    c3_bags = pl.read_parquet(c3_q)
    if dict(c3_bags.group_by("pool").len().iter_rows()) != {"z_np": 204, "z_other": 534, "np500": 500}:
        raise ValueError("C3-search held query coverage changed")
    sim_path = data / SIM
    sim = json.loads(sim_path.read_text())
    input_corpus = sim["inputs"][str(CORPUS / "meta.parquet")]
    if input_corpus != guard_manifest["binding"]["inputs"]["corpus_meta"]:
        raise ValueError("the fit guard indexes another corpus acquisition release")
    checked(data / CORPUS / "meta.parquet", input_corpus)
    c3_input(data, c3, NP_STORE / "meta.parquet")
    analog_path = data / ANALOG
    analog = json.loads(analog_path.read_text())
    checked(data / H1_STORE / "meta.parquet", analog["inputs"]["h1"]["spectrum_meta"])
    corpus, np500, h1 = (Reference.open(data / name) for name in (CORPUS, NP_STORE, H1_STORE))
    w1_path = checked(data / W1, sim["inputs"][str(W1)])
    w1 = pl.read_parquet(w1_path, columns=["mol_id", "spectra"])
    if len(w1) != 2750:
        raise ValueError("W1 held query coverage changed")
    z = c3_bags.filter(panel="clean_z")
    # These original measured views were excluded from inference because they
    # copy other acquisitions. They still belong on the held side of this screen.
    quarantine = c3["stats"]["quarantined_acquisitions"]
    restored = pl.DataFrame({"qid": [int(qid) for qid in quarantine], "spectra": list(quarantine.values())},
                            schema={"qid": pl.Int64, "spectra": pl.List(pl.Int64)})
    if restored.join(z.select("qid"), on="qid", how="anti").height:
        raise ValueError("a quarantined acquisition is missing its clean-z owner")
    z = pl.concat([z.select("qid", "spectra"), restored])

    h1_manifest = data / H1_COMPACT / "manifest.json"
    h1_query_signature = json.loads(h1_manifest.read_text())["inputs"]["queries.parquet"]
    if h1_query_signature != analog["inputs"]["h1"]["queries.parquet"]:
        raise ValueError("the H1 query sidecar differs from the signed acquisition release")
    h1_q = checked(data / H1_COMPACT / "queries.parquet", h1_query_signature)
    h1_bags = pl.read_parquet(h1_q, columns=["mol_id", "spectra"])
    if len(h1_bags) != 154 or len(h1_bags["spectra"].explode(empty_as_null=False).unique()) != len(h1):
        raise ValueError("the native H1 held query coverage changed")
    h1_raw_path = checked(data / H1_RAW, sim["inputs"][str(H1_RAW)])
    h1_raw = read_raw_h1(h1_raw_path)
    fit_rows = rows_for_bags(fit.rename({"scans": "spectra"}), "mol_id", corpus, "fit")
    held = [
        Selection("clean_z", corpus, rows_for_bags(z, "qid", corpus, "clean_z")),
        Selection("w1", corpus, rows_for_bags(w1, "mol_id", corpus, "W1")),
        Selection("np500", np500, rows_for_bags(c3_bags.filter(panel="np500"), "qid", np500, "np500")),
        Selection("h1_native", h1, rows_for_bags(h1_bags, "mol_id", h1, "H1")),
        Selection("h1_original", h1_raw, np.arange(len(h1_raw), dtype=np.int64)),
    ]
    if len(np.intersect1d(fit_rows, np.union1d(held[0].rows, held[1].rows), assume_unique=True)):
        raise ValueError("fit contains an original held corpus acquisition")
    inputs = {"guard": path, "fit_owners": owner_file, "c3_panel_manifest": c3_path, "c3_queries": c3_q,
              "simdata_guard": sim_path, "w1_queries": w1_path, "h1_compact_manifest": h1_manifest,
              "h1_compact_queries": h1_q, "h1_original_spectra": h1_raw_path,
              "analog_acquisition_manifest": analog_path, "copy_detector": Path(series_copies.__file__),
              "corpus_spectra": [data / CORPUS / file for file in ARRAYS],
              "np500_native_spectra": [data / NP_STORE / file for file in ARRAYS],
              "h1_native_spectra": [data / H1_STORE / file for file in ARRAYS]}
    return fit, Selection("fit", corpus, fit_rows), held, len(restored["spectra"].explode(empty_as_null=False)), inputs


@njit(cache=True)
def _gather(src, offsets, rows, dst, dst_off):
    for i, row in enumerate(rows):
        dst[dst_off[i]:dst_off[i + 1]] = src[offsets[row]:offsets[row + 1]]


def selected_reference(selections: list[Selection]) -> tuple[Reference, np.ndarray]:
    sizes = [(item.store.peak_off[item.rows + 1] - item.store.peak_off[item.rows]).astype(np.int64)
             for item in selections]
    where = np.r_[0, np.cumsum([len(item.rows) for item in selections])]
    off = np.r_[0, np.cumsum(np.concatenate(sizes))]
    mz = np.empty(off[-1], dtype=np.float64)
    intensity = np.empty(off[-1], dtype=np.float32)
    meta = []
    for i, item in enumerate(selections):
        segment = off[where[i]:where[i + 1] + 1]
        _gather(item.store.mz, item.store.peak_off, item.rows, mz, segment)
        _gather(item.store.intensity, item.store.peak_off, item.rows, intensity, segment)
        meta.append(item.store.meta[item.rows].select("mode", "precursor_mz"))
    rows = pl.concat(meta, how="vertical_relaxed")
    return Reference(rows, rows["precursor_mz"].to_numpy(), mz, intensity, off), where


def filter_owners(fit: pl.DataFrame, fit_selection: Selection, held: list[Selection]) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    store, where = selected_reference([fit_selection, *held])
    n_fit = int(where[1])
    scores, counts = audit(store, np.arange(n_fit, len(store), dtype=np.int64), np.arange(len(store)) < n_fit)
    fit_rows = fit_selection.rows[scores["reference_row"].to_numpy()]
    fit_owner = fit_selection.store.meta["mol_id"].to_numpy()[fit_rows]
    rows = scores["query_row"].to_numpy()
    ns = np.searchsorted(where[2:], rows, side="right")
    held_rows = np.concatenate([item.rows for item in held])[rows - n_fit]
    row_sizes = np.diff(store.peak_off)
    witnesses = pl.DataFrame({
        "panel": pl.Series([item.panel for item in held], dtype=pl.String)[ns],
        "held_row": held_rows,
        "fit_row": fit_rows,
        "fit_owner": fit_owner,
        "cosine": scores["cosine"],
        "held_peaks": row_sizes[rows],
        "fit_peaks": row_sizes[scores["reference_row"].to_numpy()],
    }).sort("panel", "held_row", "fit_row")
    blocked = witnesses.select(pl.col("fit_owner").cast(fit.schema["mol_id"]).alias("mol_id")).unique()
    clean = fit.join(blocked, on="mol_id", how="anti", maintain_order="left")
    counts |= {
        "fit_input_scans": n_fit, "fit_input_owners": len(fit), "direct_removed_owners": len(blocked),
        "matched_fit_scans": witnesses["fit_row"].n_unique(), "witness_pairs": len(witnesses),
        "unequal_peak_witness_pairs": witnesses.filter(pl.col("held_peaks") != pl.col("fit_peaks")).height,
        "held_input_scans": {item.panel: len(item.rows) for item in held},
        "panel_matches": witnesses.group_by("panel").agg(
            pl.len().alias("witness_pairs"), pl.col("fit_owner").n_unique().alias("matched_fit_owners"),
        ).sort("panel").to_dicts(),
    }
    return clean, witnesses, counts


def close_registered_mirrors(data: Path, clean: pl.DataFrame, selected: Selection,
                             witnesses: pl.DataFrame, c3: dict) -> tuple[pl.DataFrame, dict]:
    roots = witnesses["fit_row"].unique().sort().to_numpy()
    if not len(roots):
        return clean, {}
    store_meta = selected.store.meta
    blocked, manifest = selection_copy_mask(data, store_meta.select("spec_id", "mol_id"), roots)
    signed = c3["stats"]["mirror"]
    if manifest["arrays"] != signed["arrays"] or manifest["serving_meta"] != signed["serving_meta"]:
        raise ValueError("additional copy closure differs from the signed serving mirror graph")
    fit_candidates = selected.rows[blocked[selected.rows]]
    owners = (store_meta[fit_candidates].select("mol_id").unique()
              .with_columns(pl.col("mol_id").cast(clean.schema["mol_id"])))
    remaining = clean.join(owners, on="mol_id", how="anti", maintain_order="left")
    return remaining, manifest | {"additional_removed_owners": len(clean) - len(remaining)}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--guard", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        fit, selected, held, restored, inputs = read_inputs(args.data, args.guard)
        clean, witnesses, counts = filter_owners(fit, selected, held)
        c3 = json.loads(inputs["c3_panel_manifest"].read_text())
        clean, mirror = close_registered_mirrors(args.data, clean, selected, witnesses, c3)
        counts |= {"fit_clean_owners": len(clean), "fit_clean_scans": int(clean["scans"].list.len().sum()),
                   "removed_owners": len(fit) - len(clean), "new_mirror_closure": mirror}
        paths = [args.out / name for name in ("copy-clean-owners.parquet", "copy-witnesses.parquet")]
        for path, table in zip(paths, (clean, witnesses), strict=True):
            write_part(table, path)
        report = {
            "binding": receipt.receipt(inputs, {"copy_min_peaks": MIN_PEAKS, "precursor_tolerance": series_copies.PREC,
                                               "peak_tolerance": series_copies.TOL, "min_cosine": series_copies.ICOS}),
            "stats": counts | {"restored_quarantined_scans": restored},
            "outputs": {path.name: receipt.file_digest(path) for path in paths},
        }
    report["usage"] = scope.report()
    receipt.write(args.out / "copy-screen.json", report)
    print(json.dumps(report["stats"], indent=2), flush=True)


if __name__ == "__main__":
    main()
