"""Pack the blind zero-delta z_np parents and matched query-spectrum control."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

from casmi import receipt, usage
from casmi.cache import CACHE
from casmi.chem import formula_mass, parse_formula
from casmi.compile_cache import grant
from casmi.generate.site_actions import switch_actions
from casmi.spectra import SpectrumStore
from scripts.editproposer.features import Graphs, graph_sites, pack_peaks, select_scans, spectral_sites
from scripts.editproposer.pack import packed_fields, store_case
from scripts.editproposer.supply import SEARCH, signed

LANES = ("db", "analog_any", "analog_delta", "writer")
LIMIT = 8


def matched_permutation(mass: np.ndarray, adduct: np.ndarray, scans: np.ndarray,
                        density: np.ndarray, formula: np.ndarray) -> np.ndarray:
    """Assign every live query a different donor while matching observed acquisition conditions."""
    live = np.flatnonzero(scans > 0)
    perm = np.arange(len(mass), dtype=np.int64)
    if len(live) < 2:
        return perm
    mass, adduct, size, density, formula = (x[live] for x in (mass, adduct, scans, density, formula))
    cost = (120 * abs(np.log(mass[:, None] / mass)) + 50 * (adduct[:, None] != adduct)
            + 4 * abs(size[:, None] - size) + 2 * abs(density[:, None] - density)
            + 6 * (formula[:, None] != formula))
    np.fill_diagonal(cost, np.inf)
    rows, donors = linear_sum_assignment(cost)
    perm[live[rows]] = live[donors]
    return perm


def blind(data: Path):
    directory = data / SEARCH / "inputs"
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    q_path = signed(directory, "queries.parquet", manifest)
    seed_path = signed(directory, "seeds.parquet", manifest)
    queries = pl.read_parquet(q_path).filter(pl.col("pool") == "z_np").sort("qid")
    if len(queries) != 204:
        raise ValueError("held input must contain the complete frozen 204-query roster")
    seeds = (pl.read_parquet(seed_path).filter(pl.col("seed_ok") & (pl.col("rank") <= LIMIT)
                                              & pl.col("source").is_in(LANES))
             .join(queries.select("panel", "qid", target_formula=pl.col("formula")),
                   on=["panel", "qid"], validate="m:1")
             .filter(pl.col("formula") == pl.col("target_formula"))
             .with_columns(lane=pl.col("source").replace_strict(dict(zip(LANES, range(len(LANES)), strict=True))))
             .sort("qid", "lane", "rank", "mkey").unique(["qid", "mkey"], keep="first", maintain_order=True))
    return queries, seeds, {"blind_manifest": manifest_path, "queries": q_path, "seeds": seed_path}


def build(data: Path, q: pl.DataFrame, parents: pl.DataFrame):
    spectra = SpectrumStore(data / "corpus/spectra_store")
    lists = [tuple(x) for x in q["spectra"]]
    primary = [select_scans(spectra, rows) for rows in lists]
    first = np.fromiter((rows[0] if len(rows) else 0 for rows in primary), np.int64)
    mass = np.array([formula_mass(parse_formula(x)) for x in q["formula"]])
    n_scan = np.array([len(rows) for rows in primary])
    density = np.log1p(np.diff(spectra.peak_off)[first])
    perm = matched_permutation(mass, spectra.adduct_id[first], n_scan, density, q["formula"].to_numpy())
    observed = {qid: pack_peaks(spectra, rows, f) for qid, rows, f in q.select("qid", "spectra", "formula").iter_rows()}
    swapped = {qid: pack_peaks(spectra, lists[j], f) for (qid, f), j in
               zip(q.select("qid", "formula").iter_rows(), perm, strict=True)}
    qid = q["qid"].to_numpy()
    formulas = q["formula"].to_numpy()
    q = q.with_columns(perm_from=pl.Series(qid[perm]), perm_exact_formula=pl.Series(
        (formulas[perm] == formulas) & (qid[perm] != qid),
    ), perm_mass_gap=pl.Series(np.abs(mass[perm] - mass)))
    cache = Graphs(parents["smiles"].unique().sort(), CACHE, grant())
    arrays = packed_fields(len(parents), 96, 0)
    arrays.pop("actions")
    arrays.pop("action_valid")
    arrays["permuted_site"] = np.zeros((*arrays["atom_valid"].shape, 2), dtype=np.float16)
    arrays["permuted_peaks"] = np.zeros_like(arrays["peaks"])
    arrays["permuted_peak_valid"] = np.zeros_like(arrays["peak_valid"])
    stats = Counter()
    cases, lists, menu_sizes = [], [], []
    for group in parents.partition_by("smiles", maintain_order=True):
        g = cache.open(group.item(0, "smiles"))
        if g is None:
            stats["unavailable_graphs"] += group.height
            continue
        graph, drawn = g
        menu = switch_actions(graph).astype(np.int16)
        if not len(menu):
            stats["empty_menus"] += group.height
            continue
        sites = graph_sites(graph, drawn)
        for case in group.iter_rows(named=True):
            real, false = observed[case["qid"]], swapped[case["qid"]]
            if not real.valid.any():
                stats["empty_spectra"] += 1
                continue
            i = len(cases)
            # Store the graph and peaks once, with separately packed disjoint
            # spectral controls. Menus are stored contiguously after the cases.
            store_case(arrays, i, graph, sites, real, menu[:0])
            arrays["permuted_site"][i, :len(graph)] = spectral_sites(sites, false)[:, -2:]
            arrays["permuted_peaks"][i] = false.features
            arrays["permuted_peak_valid"][i] = false.valid
            cases.append({k: case[k] for k in ("panel", "qid", "source", "rank", "mkey", "smiles")})
            lists.append(menu)
            menu_sizes.append(len(menu))
    if not cases:
        raise ValueError("no blind held cases are supported")
    arrays = {name: x[:len(cases)] for name, x in arrays.items()}
    arrays["actions"] = np.concatenate(lists)
    arrays["action_off"] = np.r_[0, np.cumsum(menu_sizes)]
    stats.update(scored_parents=len(cases), legal_actions=len(arrays["actions"]),
                 exact_formula_permutations=int(q["perm_exact_formula"].sum()),
                 permuted_median_mass_gap=float(q["perm_mass_gap"].median()))
    return q, pl.DataFrame(cases).with_row_index("case"), arrays, dict(stats)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if CACHE.parent.resolve() != (args.data / "cache").resolve():
        p.error("set CASMI_CACHE_ROOT to the shared data/cache")
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        q, parents, inputs = blind(args.data)
        q, sites, arrays, stats = build(args.data, q, parents)
        qa, sp, pack = (args.out / name for name in ("queries.parquet", "parents.parquet", "held.npz"))
        q.write_parquet(qa)
        sites.write_parquet(sp)
        np.savez(pack, **arrays)
        root = args.data / "corpus/spectra_store"
        inputs["spectra"] = [root / name for name in ("meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy", "ce.npy", "adducts.txt")]
        inputs["feature_source"] = Path(__file__).with_name("features.py")
        manifest = {"binding": receipt.receipt(inputs, {"lanes": LANES, "per_lane": LIMIT, "formula_delta": 0}),
                    "outputs": {path.name: receipt.file_digest(path) for path in (qa, sp, pack)}, "stats": stats}
    manifest["usage"] = scope.report()
    receipt.write(args.out / "held.json", manifest)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
