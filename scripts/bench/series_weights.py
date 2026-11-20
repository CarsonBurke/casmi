"""Freeze the two series panels' coverage, obscurity weights and design precision."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from statistics import NormalDist

import numpy as np
import polars as pl
from numba import set_num_threads

from casmi import receipt, usage
from casmi.aligned.novelty import nearest
from casmi.cache import CACHE, FingerprintCache, locked
from casmi.chem import MORGAN_BITS, MORGAN_RADIUS, _morgan_bits_chunk, pack_morgan, tanimoto
from casmi.data.mirrors import groups
from casmi.eval.report import (
    COVERAGE_EDGES,
    NO_SPECTRA_SHARE,
    POPULARITY_EDGES,
    coverage_bin,
    popularity_bin,
    query_weights,
)

PANELS = ("enveda-series", "np-series")
CLUSTER_SIM = 0.90
PAIRED_SD = (0.25, 0.30)
POWER_FACTOR = NormalDist().inv_cdf(.975) + NormalDist().inv_cdf(.80)


def signed(path: Path, expected: dict) -> Path:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"frozen input changed: {path}")
    return path


def panel_queries(bench: Path, arm: str, guard: dict) -> tuple[pl.DataFrame, dict]:
    split = bench / arm / "v1/manifest.json"
    split_digest = receipt.file_digest(split)
    if split_digest not in guard["panels"].values():
        raise ValueError(f"{arm} split is absent from the joint guard")
    outputs = json.loads(split.read_text())["outputs"]
    queries = pl.read_parquet(signed(split.parent / "queries.parquet", outputs["queries.parquet"]))
    domain = pl.col("domain") if "domain" in queries else pl.lit("enveda").alias("domain")
    queries = queries.select("qid", "mol_id", "key", "np_db", domain)

    prior = bench / arm / "prior-v1/report.json"
    binding = json.loads(prior.read_text())
    if binding["split"] != split_digest:
        raise ValueError(f"{arm} prior binds a different selection")
    popularity = pl.read_parquet(signed(prior.parent / "per-query.parquet", binding["per_query"]),
                                 columns=["qid", "truth_pop"])
    queries = queries.join(popularity, on="qid", how="left", validate="1:1")
    if queries.height != popularity.height or not queries["truth_pop"].is_finite().fill_null(False).all():
        raise ValueError(f"{arm} truth popularity does not cover every selected owner")
    return queries.sort("qid").with_columns(panel=pl.lit(arm)), {"split": split_digest, "prior": receipt.file_digest(prior)}


def reference_mask(path: Path, guard: Path, binding: dict, processed: list[Path]) -> tuple[np.ndarray, dict, dict]:
    ref_sig = binding["reference"]
    ref = pl.read_parquet(signed(path, ref_sig), columns=["spec_id", "mol_id"])
    owner = ref["mol_id"].to_numpy()
    kept = np.ones(len(ref), dtype=bool)
    guard_sig = receipt.file_digest(guard)
    additions = {}
    vetoes = [(guard.parent / "held-reference-scans.parquet", binding["outputs"]["held-reference-scans.parquet"])]
    for directory in processed:
        manifest = directory / "manifest.json"
        extra = json.loads(manifest.read_text())
        if (extra["sparse_guard"] != guard_sig or extra["reference"]["meta.parquet"] != ref_sig
                or extra["split"] not in binding["panels"].values()):
            raise ValueError(f"the processed-copy audit binds a different reference or panel: {directory}")
        vetoes.append((directory / "extra-reference-scans.parquet", extra["outputs"]["extra-reference-scans.parquet"]))
        additions[str(directory)] = receipt.file_digest(manifest)
    for path, digest in vetoes:
        veto = pl.read_parquet(signed(path, digest), columns=["spectrum_row", "spec_id", "mol_id"])
        rows = veto["spectrum_row"].to_numpy()
        identity = veto.select("spec_id", "mol_id")
        if not identity.equals(ref[rows].cast(identity.schema)):
            raise ValueError(f"reference indices disagree with the served ordinal: {path}")
        kept[rows] = False
    owners = np.unique(owner[kept])
    scope = {"serving_scans": len(ref), "retained_scans": int(kept.sum()), "retained_owners": len(owners)}
    return owners, scope, {"reference": ref_sig, "guard": guard_sig, "processed": additions}


def nearest_library(
    data: Path, library: pl.DataFrame, owners: np.ndarray, target: np.ndarray, fps: np.ndarray,
) -> tuple[np.ndarray, dict]:
    anchor_owners = owners[owners < len(fps)]
    has_fp = np.any(fps, axis=1)
    anchored = anchor_owners[has_fp[anchor_owners]]
    fallback = np.setdiff1d(owners, anchored, assume_unique=True)
    qfp = fps[target]
    if not has_fp[target].all() or np.intersect1d(target, owners).size:
        raise ValueError("the held truths need valid fingerprints and must be absent from retained reference")
    usable = np.zeros(len(fps), bool)
    usable[anchored] = True
    similarities = nearest(qfp, fps, usable)
    report = {"anchor_owners": int(usable.sum()), "fallback_owners": len(fallback),
              "extra_library_owners": int((owners >= len(fps)).sum())}
    if len(fallback):
        # Anchors omit structures outside isomer admission. Use the shared cache for those and the library tail.
        cache = FingerprintCache(data / "cache" / CACHE.name / f"morgan{MORGAN_RADIUS}-{MORGAN_BITS}",
                                 _morgan_bits_chunk, val_dtype=None)
        literals = library[fallback]["smiles"]
        misses = literals.n_unique() - len(cache.found(literals))
        rows = cache.rows(literals, workers=1)
        idx, _, off = cache.arrays()
        packed = pack_morgan(idx, off, rows)
        present = np.any(packed, axis=1)
        report |= {"cache_misses": misses, "unfingerprinted_owners": int((~present).sum()),
                   "fallback_fingerprints_sha256": hashlib.sha256(packed.tobytes()).hexdigest()}
        np.maximum(similarities, nearest(qfp, packed, present), out=similarities)
    return similarities, report


def joint_clusters(fps: np.ndarray) -> tuple[np.ndarray, int]:
    """Find all exact inclusive-threshold edges, then take their joint connected components."""
    left, right = [], []
    for start in range(0, len(fps), 32):
        end = min(start + 32, len(fps))
        a, b = np.where(tanimoto(fps[start:end], fps[start:]) >= CLUSTER_SIM)
        upper = a < b
        left.append(a[upper] + start)
        right.append(b[upper] + start)
    a, b = np.concatenate(left), np.concatenate(right)
    return groups(len(fps), a, b), len(a)


def precision(w: np.ndarray, cluster: np.ndarray) -> dict:
    w = w / w.sum()
    group_weights = np.bincount(cluster, weights=w)
    iid = 1 / np.square(w).sum()
    grouped = 1 / np.square(group_weights).sum()
    return {"iid_n_eff": float(iid), "cluster_n_eff": float(grouped),
            "iid_mde": [float(POWER_FACTOR * sd / np.sqrt(iid)) for sd in PAIRED_SD],
            "cluster_mde": [float(POWER_FACTOR * sd / np.sqrt(grouped)) for sd in PAIRED_SD],
            "max_query_share": float(w.max()), "max_cluster_share": float(group_weights.max()),
            "top_ten_query_share": float(np.sort(w)[-10:].sum())}


def support(q: pl.DataFrame) -> dict:
    c = q["coverage_bin"].to_numpy()
    p = q["popularity_bin"].to_numpy()
    n = np.zeros_like(NO_SPECTRA_SHARE, dtype=np.int64)
    np.add.at(n, (c, p), 1)
    weights = q["weight"].to_numpy()
    cluster = q["cluster"].to_numpy()
    weight_by_cell = np.zeros_like(NO_SPECTRA_SHARE)
    np.add.at(weight_by_cell, (c, p), weights)
    return {"rows": len(q), "clusters": int(np.unique(cluster).size),
            "largest_cluster": int(np.bincount(cluster).max()),
            "occupied_cells": int(np.count_nonzero(n)),
            "reference_mass_supported": float(NO_SPECTRA_SHARE[n > 0].sum() / NO_SPECTRA_SHARE.sum()),
            "cell_counts": n.tolist(), "whole_arm_cell_weights": weight_by_cell.tolist(),
            "whole_arm_weight": float(weights.sum()), "nearest_library_median": q["nn_lib"].median(),
            "nearest_library_max": q["nn_lib"].max(),
            "unweighted": precision(np.ones(len(q)), cluster), "obscurity_1": precision(weights, cluster)}


def build(data: Path, guard: Path, processed: list[Path]) -> tuple[pl.DataFrame, dict]:
    binding = json.loads(guard.read_text())
    bench = data / "bench"
    inputs = [panel_queries(bench, arm, binding) for arm in PANELS]
    queries = pl.concat([q for q, _ in inputs])
    target = queries["mol_id"].to_numpy()

    columns = ["mol_id", "key", "smiles"]
    corpus_path = signed(data / "corpus/structures.parquet", binding["corpus"])
    library_path = data / "library/structures.parquet"
    library_sig = receipt.file_digest(library_path)
    corpus = pl.read_parquet(corpus_path, columns=columns)
    library = pl.read_parquet(library_path, columns=columns)
    anchor = data / "e2s/isomers/anchors"
    anchor_sig = receipt.file_digest(anchor / "manifest.json")
    fps = np.load(signed(anchor / "fp.npy", binding["fingerprints"]), mmap_mode="r", allow_pickle=False)
    if (fps.shape != (len(corpus), MORGAN_BITS // 64) or fps.dtype != np.uint64
            or json.loads((anchor / "manifest.json").read_text())["corpus"] != binding["corpus"]
            or not corpus.equals(library.head(len(corpus)))
            or not np.array_equal(library["mol_id"].to_numpy(), np.arange(len(library)))
            or library["key"].null_count() or library["key"].is_duplicated().any()
            or queries["key"].is_duplicated().any()
            or not queries.select("mol_id", "key").equals(corpus[target].select("mol_id", "key"))):
        raise ValueError("the corpus, serving owners, panel keys and anchor ordinals disagree")

    owners, reference, ref_binding = reference_mask(data / "library/spectra_store/meta.parquet", guard, binding, processed)
    nn_lib, fingerprints = nearest_library(data, library, owners, target, fps)
    cluster, edges = joint_clusters(fps[target])
    joined = queries.with_columns(pl.Series("nn_lib", nn_lib), pl.Series("cluster", cluster),
                                  popularity_bin(pl.col("truth_pop")).alias("popularity_bin"))
    joined = joined.with_columns(coverage_bin(pl.col("nn_lib")).alias("coverage_bin"))

    panels, parts = {}, []
    for arm in PANELS:
        q = joined.filter(pl.col("panel") == arm)
        weight_input = q.with_columns(pool=pl.lit(arm), cls=pl.lit("C2"))
        weights = query_weights(weight_input, q.select("qid", "truth_pop"), obscurity=1,
                                pools={arm: 1.0}, class_mix={"C2": 1.0})
        q = q.join(weights.rename({"w": "weight"}), on="qid", validate="1:1", maintain_order="left")
        parts.append(q)
        panels[arm] = {
            "all": support(q),
            "np_db": {str(key[0]).lower(): support(subset) for key, subset in q.group_by("np_db")},
            "domain": {key[0]: support(subset) for key, subset in q.group_by("domain")},
        }
    scoped = pl.concat(parts)
    cells = [np.array(panels[arm]["all"]["cell_counts"]) > 0 for arm in PANELS]
    common = np.logical_and.reduce(cells)
    common_rows = scoped.filter(pl.Series(common[scoped["coverage_bin"].to_numpy(), scoped["popularity_bin"].to_numpy()]))
    cross_panel = scoped.group_by("cluster").agg(pl.col("panel").n_unique()).filter(pl.col("panel") > 1)
    return scoped, {
        "inputs": ref_binding | {"corpus": binding["corpus"], "library_structures": library_sig,
                                "anchor_manifest": anchor_sig, "fingerprints": binding["fingerprints"],
                                "panels": {arm: item[1] for arm, item in zip(PANELS, inputs, strict=True)}},
        "design": {"cluster_similarity": CLUSTER_SIM, "paired_sd": PAIRED_SD,
                   "alpha_two_sided": .05, "power": .80, "normal_mde_factor": POWER_FACTOR,
                   "cluster_variance_assumption": "perfect within-cluster correlation; independent across clusters",
                   "weights": "query_weights recalibrated per whole arm; strata use inherited weights",
                   "nearest_library": "all distinct serving owners with at least one unvetoed scan",
                   "coverage_edges": COVERAGE_EDGES, "popularity_edges": POPULARITY_EDGES,
                   "target_shares": NO_SPECTRA_SHARE.tolist()},
        "reference": reference | fingerprints,
        "joint_clusters": {"edges": edges, "components": int(np.unique(cluster).size),
                           "cross_panel_components": len(cross_panel),
                           "largest_component": int(np.bincount(cluster).max())},
        "common_support": {"occupied_cells": int(common.sum()),
                           "reference_mass": float(NO_SPECTRA_SHARE[common].sum() / NO_SPECTRA_SHARE.sum()),
                           "rows": {arm: int((common_rows["panel"] == arm).sum()) for arm in PANELS}},
        "panels": panels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--guard", type=Path, required=True, help="Joint guard manifest.json")
    parser.add_argument("--processed", type=Path, action="append", default=[], help="Signed additive veto directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    set_num_threads(4)
    out = args.out.resolve()
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as stage:
            stage = Path(stage)
            per_query = stage / "per-query.parquet"
            with usage.Scope(whole=True, interval=0.05) as scope:
                q, report = build(args.data.resolve(), args.guard.resolve(), [p.resolve() for p in args.processed])
                q.write_parquet(per_query)
            receipt.write(stage / "report.json", report | {"scope": scope.report(), "process": usage.process(),
                          "per_query": receipt.file_digest(per_query), "source": receipt.source_digests(),
                          "versions": receipt.versions(("numpy", "polars", "numba", "scipy", "rdkit"))})
            stage.rename(out)
    print(out / "report.json")


if __name__ == "__main__":
    main()
