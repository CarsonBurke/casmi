"""Extract exact edit targets from copy-clean measured pairs and pack static inputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import CACHE
from casmi.chem import ELEMENTS
from casmi.compile_cache import grant
from casmi.generate.site_actions import positive_actions, switch_actions
from casmi.spectra import SpectrumStore
from scripts.editproposer.features import (
    ATOM_FEATURES,
    MAX_ATOMS,
    PEAK_FEATURES,
    PEAKS,
    Graphs,
    graph_sites,
    pack_peaks,
    spectral_sites,
)

ACTIONS = 512


def packed_fields(n: int, atoms: int, actions: int) -> dict[str, np.ndarray]:
    return {
        "atom_features": np.zeros((n, atoms, ATOM_FEATURES), np.float16),
        "atom_valid": np.zeros((n, atoms), bool),
        "bonds": np.zeros((n, atoms, atoms), np.uint8),
        "peaks": np.zeros((n, PEAKS, PEAK_FEATURES), np.float16),
        "peak_valid": np.zeros((n, PEAKS), bool),
        "delta": np.zeros((n, len(ELEMENTS)), np.float16),
        "actions": np.zeros((n, actions, 5), np.int16),
        "action_valid": np.zeros((n, actions), bool),
    }


def store_case(arrays: dict, i: int, graph, sites, peaks, actions: np.ndarray) -> None:
    n = len(graph)
    arrays["atom_features"][i, :n] = spectral_sites(sites, peaks)
    arrays["atom_valid"][i, :n] = True
    arrays["bonds"][i, :n, :n] = graph.bonds
    arrays["peaks"][i] = peaks.features
    arrays["peak_valid"][i] = peaks.valid
    if len(actions):
        arrays["actions"][i, :len(actions)] = actions
        arrays["action_valid"][i, :len(actions)] = True


def sample_actions(positive: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    """Retain all aliases of the child key and sample only the negatives."""
    pos, neg = np.flatnonzero(positive), np.flatnonzero(~positive)
    if not len(pos) or len(pos) > limit:
        raise ValueError("an action pack needs all positives to fit in its training width")
    if len(positive) <= limit:
        return np.arange(len(positive))
    return np.sort(np.r_[pos, rng.choice(neg, size=limit - len(pos), replace=False)])


def require_role(path: Path, manifest: dict) -> None:
    if manifest["outputs"][path.name] != receipt.file_digest(path):
        raise ValueError(f"input digest changed: {path}")


def registered_pairs(supply: Path, guard: Path, copy: Path) -> tuple[pl.DataFrame, dict]:
    paths = {"pairs": supply / "source-pairs.parquet", "supply": supply / "supply.json",
             "guard": guard / "guard.json", "owners": guard / "eligible-owners.parquet",
             "copy_screen": copy / "copy-screen.json", "clean_owners": copy / "copy-clean-owners.parquet"}
    manifests = {k: json.loads(paths[k].read_text()) for k in ("supply", "guard", "copy_screen")}
    require_role(paths["pairs"], manifests["supply"])
    require_role(paths["owners"], manifests["guard"])
    require_role(paths["clean_owners"], manifests["copy_screen"])
    if manifests["guard"]["binding"]["inputs"]["pairs"] != receipt.file_digest(paths["pairs"]):
        raise ValueError("guard was not run on this pair inventory")
    inputs = manifests["copy_screen"]["binding"]["inputs"]
    if receipt.file_digest(paths["guard"]) not in inputs.values():
        raise ValueError("the copy screen did not consume this registered guard")
    owners = pl.read_parquet(paths["clean_owners"])
    clean = (pl.read_parquet(paths["pairs"])
             .join(owners.select(parent_id=pl.col("mol_id"), parent_exact=pl.col("metric_key")), on="parent_id", validate="m:1")
             .join(owners.select("scans", child_id=pl.col("mol_id"), child_exact=pl.col("metric_key")),
                   on="child_id", validate="m:1")
             .filter(pl.col("parent_exact") != pl.col("child_exact"))
             .sort("parent_id", "child_id"))
    if clean.is_empty() or clean["scans"].list.len().min() < 1:
        raise ValueError("no measured pair has two clean endpoints and query spectra")
    return clean, paths


def build(data: Path, cases: pl.DataFrame):
    store = data / "corpus/spectra_store"
    spec = SpectrumStore(store)
    smiles = pl.concat([cases["parent_smiles"], cases["child_smiles"]]).unique().sort()
    graphs = Graphs(smiles, CACHE, grant())
    # Fit uses cap-padded arrays. A parent menu and its one-cut pattern are
    # reused for all children, while the acquisitions are placed by child.
    fields = packed_fields(cases.height, MAX_ATOMS, ACTIONS)
    target = np.zeros((cases.height, ACTIONS), bool)
    rng = np.random.default_rng(0)
    stats = Counter()

    @lru_cache(maxsize=2048)
    def child(drawing: str):
        return graphs.open(drawing)

    @lru_cache(maxsize=1024)
    def spectra(scans: tuple[int, ...], formula: str):
        return pack_peaks(spec, scans, formula)

    selected = []
    for group in cases.partition_by("parent_id", maintain_order=True):
        parent = graphs.open(group.item(0, "parent_smiles"))
        if parent is None:
            stats["invalid_parent"] += len(group)
            continue
        graph, drawn = parent
        menu = switch_actions(graph)
        sites = graph_sites(graph, drawn)
        for q in group.iter_rows(named=True):
            if (truth := child(q["child_smiles"])) is None:
                stats["invalid_child"] += 1
                continue
            positive = positive_actions(graph, truth[0], q["child_exact"], actions=menu)
            if not positive.any():
                stats["no_exact_action"] += 1
                continue
            scans = tuple(q["scans"])
            if not np.all(spec.mol_id[list(scans)] == q["child_id"]):
                raise ValueError("query spectrum ordinals do not belong to its measured fit child")
            peaks = spectra(scans, q["formula"])
            if not peaks.valid.any():
                stats["no_peak_support"] += 1
                continue
            take = sample_actions(positive, ACTIONS, rng)
            i = len(selected)
            store_case(fields, i, graph, sites, peaks, menu[take])
            target[i, :len(take)] = positive[take]
            stats["fit_pairs"] += 1
            stats["full_legal_actions"] += len(menu)
            stats["positive_actions"] += positive.sum().item()
            selected.append({k: q[k] for k in ("parent_id", "child_id", "parent_exact", "child_exact", "source")})
    if not selected:
        raise ValueError("no exact one-switch supervised pair survived")
    used = len(selected)
    width = ((int(fields["atom_valid"][:used].sum(1).max()) + 15) // 16) * 16
    for name in ("atom_features", "atom_valid"):
        fields[name] = fields[name][:, :width]
    fields["bonds"] = fields["bonds"][:, :width, :width]
    return {k: v[:used] for k, v in fields.items()} | {"positive": target[:used]}, pl.DataFrame(selected), dict(stats)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for dir_ in ("data", "supply", "guard", "copy", "out"):
        p.add_argument(f"--{dir_}", type=Path, required=True)
    args = p.parse_args()
    if CACHE.parent.resolve() != (args.data / "cache").resolve():
        p.error("set CASMI_CACHE_ROOT to the shared data/cache")
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        cases, inputs = registered_pairs(args.supply, args.guard, args.copy)
        fields, pairs, stats = build(args.data, cases)
        array_path, pair_path = (args.out / name for name in ("train.npz", "pairs.parquet"))
        np.savez(array_path, **fields)
        pairs.write_parquet(pair_path)
        spec = args.data / "corpus/spectra_store"
        inputs["spectrum_arrays"] = [spec / name for name in
                                      ("meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy", "ce.npy", "adducts.txt")]
        inputs["feature_source"] = Path(__file__).with_name("features.py")
        binding = receipt.receipt(inputs, {"atoms": fields["atom_valid"].shape[1], "actions": ACTIONS})
        copy = json.loads(inputs["copy_screen"].read_text())["binding"]["inputs"]["corpus_spectra"]
        if binding["inputs"]["spectrum_arrays"][:len(copy)] != copy:
            raise ValueError("spectrum payload changed after the contained-copy screen")
        report = {"binding": binding,
                  "outputs": {path.name: receipt.file_digest(path) for path in (array_path, pair_path)},
                  "stats": stats | {"eligible_pairs": len(cases)}}
    report["usage"] = scope.report()
    receipt.write(args.out / "pack.json", report)
    print(json.dumps(report["stats"]), flush=True)


if __name__ == "__main__":
    main()
