"""Search the signed library for spectrum analogs under a joint evaluation embargo."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.analog_evidence import peak_evidence, shift_usable
from casmi.analogs import AnalogIndex, TOL_DA, _clean, _published, search_analogs
from casmi.chem import formula_mass, metric_keys, morgan_cache, pack_morgan, parse_formula, tanimoto
from casmi.compile_cache import grant
from casmi.data.held_panels import BENCH, CLEAN_SERIES, PANELS, _store_rows, exclusion
from casmi.data.mirrors import copies_in
from casmi.forward.refit import selection_copy_mask
from casmi.spectra import SpectrumStore
from casmi.studies.netseed import modified_cosine, weights

SIMDATA = Path("tmp/simdata_20261124")
NP500 = Path("tmp/verifier_20261122/np500")
H1 = Path("tmp/lead/h1e2e")
PANELS_INPUT = {
    "np500": ("np500-native", Path("bench/np-series/input-v1/input/spectra_store")),
    "clean-z": ("clean-z-compact", Path("corpus/spectra_store")),
    "h1": ("h1-compact", H1 / "run/tree/data/test/spectra_store"),
}
K = 25
RADIUS = (0.7, 0.8, 0.9)


def checked(path: Path, digest: dict) -> Path:
    if receipt.file_digest(path) != digest:
        raise ValueError(f"input differs from the signed population: {path}")
    return path


def index_for(data: Path, library: SpectrumStore) -> AnalogIndex:
    descriptor, index = _published(data / "eval/analog_index")
    for name, expected in descriptor["definition"]["inputs"].items():
        checked(library.path / name, expected)
    return index


def spectrum_inputs(path: Path) -> dict:
    files = {}
    for name in ("peak_off.npy", "mz.npy", "intensity.npy"):
        stat = (path / name).stat()
        files[name] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}
    files["adducts.txt"] = receipt.file_digest(path / "adducts.txt")
    return files


def panel_inputs(data: Path, name: str, inputs: dict) -> tuple[pl.DataFrame, Path]:
    directory, spectra_path = PANELS_INPUT[name]
    root = data / SIMDATA / directory
    prep = json.loads((root / "manifest.json").read_text())
    inputs[name] = {}
    for file in ("queries.parquet", "panel.parquet"):
        checked(root / file, prep["inputs"][file])
        inputs[name][file] = prep["inputs"][file]
    queries = pl.read_parquet(root / "queries.parquet")
    if name == "h1":
        path = data / H1 / "truth.parquet"
        keys = pl.read_parquet(path).rename({"key": "mkey"})
        chemistry_path = data / "splits/panel_policy_fresh.parquet"
        chemistry = pl.read_parquet(chemistry_path, columns=["key", "drawing", "formula"]).unique()
        chemistry = chemistry.rename({"key": "mkey", "drawing": "smiles"})
        truth = keys.join(chemistry, on="mkey", validate="m:1")
        queries = queries.join(truth, on="molecule_id", validate="1:1")
    elif name == "np500":
        path = data / NP500 / "query_list.parquet"
        truth = pl.read_parquet(path, columns=["qid", "key", "smiles", "formula"]).rename({"key": "mkey"})
        queries = queries.join(truth, on="qid", validate="1:1")
    else:
        path = root / "panel.parquet"
        truth = pl.read_parquet(path, columns=["qid", "mkey", "smiles"])
        chemistry_path = data / "corpus/structures.parquet"
        chemistry = pl.read_parquet(chemistry_path, columns=["mol_id", "formula"])
        queries = queries.join(truth, on="qid", validate="1:1").join(chemistry, on="mol_id", validate="1:1")
    expected = {"np500": 500, "clean-z": 688, "h1": 154}[name]
    if queries.height != expected or queries["qid"].n_unique() != expected or queries["mkey"].n_unique() != expected:
        raise ValueError(f"{name}: failed to bind distinct held-out truths and acquisitions")
    inputs[name]["truth"] = receipt.file_digest(path)
    inputs[name]["spectrum_meta"] = receipt.file_digest(data / spectra_path / "meta.parquet")
    inputs[name]["spectrum_payload"] = spectrum_inputs(data / spectra_path)
    return queries.sort("qid"), data / spectra_path


def copies_from_store(library: SpectrumStore, query: SpectrumStore, rows: np.ndarray) -> np.ndarray:
    sizes = np.diff(query.peak_off)[rows]
    offsets = np.r_[0, sizes.cumsum()]
    peaks = np.repeat(query.peak_off[rows] - offsets[:-1], sizes) + np.arange(offsets[-1])
    return copies_in(library, query.mz[peaks], query.intensity[peaks], offsets, query.precursor_mz[rows],
                     query.meta["mode"].to_numpy()[rows], n_min=1)


def reference_guard(data: Path, library: SpectrumStore, panels: dict, workers: int) -> tuple[pl.DataFrame, np.ndarray, dict]:
    guard_root = data / SIMDATA / "guard-v2"
    guard_file = guard_root / "manifest.json"
    guard = json.loads(guard_file.read_text())
    if guard["format"] != 2:
        raise ValueError("the reference embargo requires the signed simdata guard v2")
    for name in ("library/structures.parquet", "splits/panel_policy_fresh.parquet",
                 "splits/queries.parquet", str(NP500 / "query_list.parquet")):
        checked(data / name, guard["inputs"][name])
    outer_name = "outer-keys.parquet"
    outer = pl.read_parquet(checked(guard_root / outer_name, guard["outputs"][outer_name]))["metric_key"]
    for queries, _ in panels.values():
        if not queries["mkey"].is_in(outer.implode()).all():
            raise ValueError("a held-out query is absent from the global metric-key embargo")
    archive_name = "tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet"
    archive = pl.read_parquet(checked(data / archive_name, guard["inputs"][archive_name]),
                              columns=["smiles", "metric_key"]).unique()
    reference = pl.read_parquet(data / "library/structures.parquet", columns=["mol_id", "key", "smiles", "formula"])
    reference = reference.join(archive, on="smiles", how="left", validate="m:1", maintain_order="left")
    missing = reference.filter(pl.col("metric_key").is_null())["smiles"].unique()
    if len(missing):
        keyed = missing.to_frame().with_columns(extension_key=pl.Series(np.char.decode(metric_keys(missing, workers), "ascii")))
        reference = (reference.join(keyed, on="smiles", how="left", validate="m:1", maintain_order="left")
                     .with_columns(pl.coalesce("metric_key", "extension_key").alias("metric_key")).drop("extension_key"))
    if reference["metric_key"].null_count() or (reference["metric_key"].str.len_bytes() != 14).any():
        raise ValueError("unresolved reference metric keys")
    if not np.array_equal(reference["mol_id"], np.arange(reference.height)):
        raise ValueError("reference structure rows do not address owner IDs")
    bad_owners = reference.select(pl.col("metric_key").is_in(outer.implode()) | pl.col("key").is_in(outer.implode())).to_series().to_numpy()
    forbidden = bad_owners[library.mol_id].copy()

    held = exclusion(CLEAN_SERIES, corpus=data / "corpus", bench=data / "bench")
    forbidden[:len(held.spectra)] |= held.spectra
    meta = library.meta.select("spec_id", "mol_id")
    for name in CLEAN_SERIES:
        for path, digest in PANELS[name].scans:
            path = data / "bench" / path.relative_to(BENCH)
            if receipt.file_digest(path)["sha256"] != digest:
                raise ValueError(f"registered series rows changed: {path}")
            embargo = pl.read_parquet(path, columns=["spectrum_row", "spec_id", "mol_id"])
            forbidden[_store_rows(embargo, meta, path)] = True

    processed_path = data / "tmp/mirror_20261120/c1_rows.parquet"
    processed = (pl.read_parquet(processed_path, columns=["row", "kind"])
                 .filter(pl.col("kind") == "processed")["row"].to_numpy())
    if np.any((processed < 0) | (processed >= len(library))):
        raise ValueError("processed copy rows do not address the library")
    forbidden[processed] = True
    external = {}
    for name, (queries, query_path) in panels.items():
        rows = queries["spectra"].explode(empty_as_null=False).drop_nulls().unique().sort().to_numpy()
        if query_path == data / PANELS_INPUT["clean-z"][1]:
            if not forbidden[rows].all():
                raise ValueError("a clean-z physical scan is missing from the reference embargo")
            continue
        copy = copies_from_store(library, SpectrumStore(query_path), rows)
        forbidden[copy] = True
        external[name] = len(copy)
    blocked, mirrors = selection_copy_mask(data, meta, np.flatnonzero(forbidden))
    if not blocked[forbidden].all():
        raise ValueError("copy closure lost a directly embargoed row")
    return reference, blocked, {
        "guard": receipt.file_digest(guard_file), "outer_keys": len(outer), "extension_drawings_rekeyed": len(missing),
        "reference_owners_excluded_by_key": int(bad_owners.sum()), "reference_rows_excluded_before_closure": int(forbidden.sum()),
        "reference_rows_excluded": int(blocked.sum()), "reference_rows": len(library),
        "processed_copy_input": receipt.file_digest(processed_path), "external_direct_copies": external, "mirrors": mirrors,
    }


@lru_cache(maxsize=4096)
def exact_mass(formula: str) -> float:
    return formula_mass(parse_formula(formula))


def donor_rows(hits: pl.DataFrame, queries: pl.DataFrame, query: SpectrumStore,
               library: SpectrumStore, reference: pl.DataFrame, workers: int) -> pl.DataFrame:
    hits = hits.join(reference.select("mol_id", "metric_key", "formula", "smiles").rename(
        {"formula": "ref_formula", "smiles": "ref_smiles"}).cast({"mol_id": pl.Int64}), on="mol_id", validate="m:1")
    hits = (hits.sort(["qid", "sim", "mol_id"], descending=[False, True, False])
            .unique(["qid", "metric_key"], keep="first", maintain_order=True)
            .join(queries.select("qid", "mkey", "formula", "smiles"), on="qid", validate="m:1", maintain_order="left"))
    if not hits.height:
        raise ValueError("the guarded search returned no physical analogs")
    if (hits["mkey"] == hits["metric_key"]).any():
        raise ValueError("a returned analog has its query's metric key")

    cache = morgan_cache()
    qrows = cache.rows(queries["smiles"], workers=workers)
    donors = hits.select("mol_id", "ref_smiles").unique("mol_id").sort("mol_id")
    drows = cache.rows(donors["ref_smiles"], workers=workers)
    idx, _, off = cache.arrays()
    qfp = dict(zip(queries["qid"], pack_morgan(idx, off, qrows), strict=True))
    dfp = dict(zip(donors["mol_id"], pack_morgan(idx, off, drows), strict=True))

    @lru_cache(maxsize=4096)
    def cleaned(is_query: bool, row: int) -> tuple[np.ndarray, np.ndarray]:
        store = query if is_query else library
        peaks = _clean(*store.peaks(row), store.precursor_mz[row])
        return peaks, weights(peaks[:, 1])

    def adduct(store: SpectrumStore, row: int) -> str:
        i = store.adduct_id[row]
        return store.adducts.names[i] if i >= 0 else ""

    values = []
    for qid, mol, qr, dr, qformula, dformula in hits.select(
            "qid", "mol_id", "query_row", "lib_row", "formula", "ref_formula").iter_rows():
        qp, qw = cleaned(True, qr)
        dp, dw = cleaned(False, dr)
        observed = float(query.precursor_mz[qr] - library.precursor_mz[dr])
        delta = exact_mass(qformula) - exact_mass(dformula)
        cosine, matched = modified_cosine(qp[:, 0], qw, dp[:, 0], dw, observed, TOL_DA)
        compatible = shift_usable(adduct(query, qr), adduct(library, dr), delta)
        compatible = compatible and abs(observed - delta) <= TOL_DA
        evidence = peak_evidence(qp, dp, float(query.precursor_mz[qr]), delta, compatible, len(qp))
        direct, shift = evidence[:, 3] > 0, evidence[:, 5] > 0
        tan = float(tanimoto(qfp[qid][None, :], dfp[mol][None, :])[0, 0])
        values.append((cosine, matched, delta, observed, compatible, int((direct & ~shift).sum()),
                       int((shift & ~direct).sum()), int((direct & shift).sum()), tan))
    return hits.hstack(pl.DataFrame(values, orient="row", schema=[
        "modified_cosine", "matching_peaks", "formula_delta", "measured_delta", "shift_usable",
        "direct_only", "shift_only", "direct_and_shift", "truth_tanimoto",
    ])).drop("mkey", "smiles")


def coverage(queries: pl.DataFrame, hits: pl.DataFrame) -> dict:
    counts = {}
    for radius in (None, *RADIUS):
        admitted = hits if radius is None else hits.filter(pl.col("truth_tanimoto") < radius)
        agg = admitted.group_by("qid").agg(
            top_k=pl.len(), cos_04=(pl.col("modified_cosine") >= 0.4).sum(),
            cos_06=(pl.col("modified_cosine") >= 0.6).sum(),
            mixed=((pl.col("direct_only") > 0) & (pl.col("shift_only") > 0)).any(),
            shifted=(pl.col("shift_only") > 0).any(),
        )
        agg = queries.select("qid").join(agg, on="qid", how="left").fill_null(0).fill_null(False)
        counts["all" if radius is None else f"tan_lt_{radius}"] = {
            col: {str(k): int((agg[col] >= k).sum()) for k in (1, 3, 5)}
            for col in ("top_k", "cos_04", "cos_06")
        } | {"shifted_queries": int(agg["shifted"].sum()), "mixed_queries": int(agg["mixed"].sum())}
    return {"queries": queries.height, "scans": queries["spectra"].list.len().sum(), "coverage": counts}


def build(data: Path, out: Path, workers: int) -> dict:
    inputs: dict = {}
    panels = {name: panel_inputs(data, name, inputs) for name in PANELS_INPUT}
    library = SpectrumStore(data / "library/spectra_store")
    index = index_for(data, library)
    inputs["reference_spectrum_payload"] = spectrum_inputs(library.path)
    reference, blocked, guard = reference_guard(data, library, panels, workers)
    print(f"embargoed {blocked.sum():,} physical reference rows from {len(library):,}", flush=True)
    exclude_rows = np.flatnonzero(blocked)
    parts = {}
    for name, (queries, path) in panels.items():
        query = SpectrumStore(path)
        flat = queries["spectra"].explode(empty_as_null=False).drop_nulls().to_numpy()
        if len(flat) != queries["spectra"].list.len().sum() or (flat < 0).any() or (flat >= len(query)).any():
            raise ValueError(f"{name}: invalid physical scan ids")
        if "mol_id" in queries.columns:
            owners = queries.explode("spectra")["mol_id"].to_numpy()
            if not np.array_equal(query.mol_id[flat], owners):
                raise ValueError(f"{name}: query scan owner mismatch")
        hits = search_analogs(queries.select("qid", "spectra"), query, index, workers, k_analogs=K,
                              rows=True, query_rows=True, exclude_index_rows=exclude_rows)
        if blocked[hits["lib_row"].to_numpy()].any() or not np.array_equal(
                library.mol_id[hits["lib_row"].to_numpy()], hits["mol_id"]):
            raise ValueError("returned analog did not address an admitted library owner")
        hits = donor_rows(hits, queries, query, library, reference, workers)
        hits.write_parquet(out / f"{name}-donors.parquet")
        parts[name] = coverage(queries, hits)
        if name == "clean-z":
            z_np = queries.filter(pl.col("pool") == "z_np")
            parts["z_np"] = coverage(z_np, hits.join(z_np.select("qid"), on="qid", how="semi"))
        print(json.dumps({name: parts[name]}, sort_keys=True), flush=True)
    return {"sources": receipt.source_digests(), "index_generation": index.path.name,
            "index": receipt.file_digest(data / "eval/analog_index/index.json"),
            "inputs": inputs, "guard": guard, "k": K, "panels": parts,
            "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.glob("*.parquet"))}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".coverage-") as scratch:
        stage = Path(scratch) / "result"
        stage.mkdir()
        with usage.Scope() as scope:
            result = build(args.data.resolve(), stage, grant())
        result["usage"] = scope.report()
        receipt.write(stage / "coverage.json", result)
        stage.rename(args.out)


if __name__ == "__main__":
    main()
