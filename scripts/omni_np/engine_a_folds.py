"""Publish four query-OOF roles over the signed Omni V4 positive corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.data.mirrors import groups
from casmi.forward.refit import physical_rows, signed
from scripts.omni_np.fitrows import CORPUS_KEYS, SCAN_META, scan_rows
from scripts.omni_np.v4_corpus import V4_SCOPE

BASE = Path("tmp/omni_np_v4_20261125")
OUT = Path("tmp/omni_engine_a_20261125/folds")
FORMAT = "casmi.omni.engine-a.query-folds.v1"
FOLDS = 4


def inputs(data: Path, corpus: Path, rivals: Path) -> tuple[dict, dict[str, Path], dict]:
    """Match the fit and rival receipts before opening their signed role files."""
    fit_path, rival_path = corpus / "manifest.json", rivals / "manifest.json"
    fit, rival = (json.loads(path.read_text()) for path in (fit_path, rival_path))
    fit_digest = receipt.file_digest(fit_path)
    report = fit["report"]
    if (fit.get("format") != 3 or fit.get("scope") != V4_SCOPE
            or rival.get("scope") != "omni-np-v4-rivals" or rival.get("fitrows") != fit_digest
            or not report.get("final_owner_mirror_closure")
            or not report["overlap"] or any(report["overlap"].values())
            or not rival["overlap"] or any(rival["overlap"].values())):
        raise ValueError("Engine A requires the signed zero-overlap V4 corpus and its bound rival receipt")

    paths = {"corpus": fit_path, "rivals": rival_path}
    digests = {"corpus": fit_digest, "rivals": receipt.file_digest(rival_path)}
    corpus_roles = {
        "members": "members.parquet",
        "copy_components": "copy-components.npz",
        "blocked_keys": "blocked-keys.parquet",
        "blocked_owners": "blocked-owners.npy",
        "blocked_scans": "blocked-copy-scans.npy",
    }
    for role, name in corpus_roles.items():
        expected = fit["outputs"][name]
        paths[role], digests[role] = signed(corpus / name, expected), expected
    for role, name in (("keys", CORPUS_KEYS), ("spectra", SCAN_META)):
        expected = rival["inputs"][str(Path("data") / name)]
        paths[role], digests[role] = signed(data / name, expected), expected
    return fit, paths, {role: digests[role] | {"path": str(path)} for role, path in paths.items()}


def component_keys(n_keys: int, scan_keys: np.ndarray, root_ids: np.ndarray, n_roots: int) -> np.ndarray:
    """Connect key nodes through only the copy roots spanning multiple normalized keys."""
    smallest_key = np.full(n_roots, n_keys, dtype=np.int64)
    np.minimum.at(smallest_key, root_ids, scan_keys)
    representative = smallest_key[root_ids]
    other = scan_keys != representative
    edges = np.unique(np.column_stack((representative[other], scan_keys[other])), axis=0)
    return groups(n_keys, edges[:, 0], edges[:, 1])


def folds_for(keys: np.ndarray, component: np.ndarray) -> np.ndarray:
    """Hash the lexically least normalized key of each connected component."""
    first, seen = np.unique(component, return_inverse=True)
    by_component = np.fromiter(
        (hashlib.sha256(key.encode("ascii")).digest()[0] % FOLDS for key in keys[first]),
        dtype=np.uint8, count=len(first),
    )
    return by_component[seen]


def split_sizes(values: np.ndarray, labels: np.ndarray, groups_count: int) -> tuple[np.ndarray, int]:
    """Return one fold number per group and the count of groups with inconsistent routes."""
    low = np.full(groups_count, FOLDS, dtype=np.uint8)
    high = np.zeros(groups_count, dtype=np.uint8)
    np.minimum.at(low, labels, values)
    np.maximum.at(high, labels, values)
    return low, int(np.count_nonzero(low != high))


def route(members: pl.DataFrame, keys: pl.DataFrame, spectra: pl.DataFrame, copy_scan: np.ndarray,
          copy_root: np.ndarray, blocked_keys: pl.Series, blocked_owners: np.ndarray,
          blocked_scans: np.ndarray, expected: dict) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Route every eligible physical scan, retaining its exact owner and normalized key."""
    owners = (members.filter(pl.col("spectra").list.len() > 0)
              .join(keys, on=["mol_id", "formula"], how="left", validate="1:1", maintain_order="left"))
    if len(owners) != expected["fit_owners"] or owners["mol_id"].is_duplicated().any():
        raise ValueError("the owner table does not reproduce the signed V4 positive population")
    if not owners["metric_key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all():
        raise ValueError("a fit owner lacks a unique corrected metric key")
    if (owners["metric_key"].is_in(blocked_keys.implode()).any()
            or np.isin(owners["mol_id"].to_numpy(), blocked_owners).any()):
        raise ValueError("a held identity or owner appears in the fit rows")

    scans, positions = scan_rows(owners, spectra)
    if (len(scans) != expected["fit_scans"] or len(np.unique(scans)) != len(scans)
            or not np.array_equal(scans, copy_scan)
            or copy_root.shape != scans.shape or copy_root.dtype.kind not in "iu"
            or (copy_root < 0).any() or (copy_root > scans).any()):
        raise ValueError("the acquisition-copy map does not bind every distinct physical fit scan")
    held = np.zeros(len(spectra), dtype=bool)
    held[blocked_scans] = True
    if held[scans].any() or held[copy_root].any():
        raise ValueError("a held acquisition or its copy appears in the fit rows")
    is_e180 = (spectra["lib_id"].to_numpy()[scans] == expected["physical_source"]["e180_lib_id"])
    source_counts = (int(is_e180.sum()), int(len(scans) - is_e180.sum()))
    if source_counts != (expected["physical_source"]["e180_scans"], expected["physical_source"]["public_scans"]):
        raise ValueError("physical scan sources do not reproduce the signed V4 counts")

    key_values, owner_keys = np.unique(owners["metric_key"].to_numpy(), return_inverse=True)
    scan_keys = owner_keys[positions]
    roots, root_ids = np.unique(copy_root, return_inverse=True)
    components = component_keys(len(key_values), scan_keys, root_ids, len(roots))
    key_fold = folds_for(key_values, components)
    owner_fold = key_fold[owner_keys]
    scan_fold = key_fold[scan_keys]
    root_fold, split_roots = split_sizes(scan_fold, root_ids, len(roots))
    _, split_keys = split_sizes(scan_fold, scan_keys, len(key_values))
    if split_keys or split_roots:
        raise ValueError("a normalized key or a registered acquisition-copy root spans folds")
    component_size = np.bincount(components, minlength=len(key_values))
    component_scans = np.bincount(components[scan_keys], minlength=len(key_values))
    counts = {}
    for name, labels in (
        ("scans", scan_fold), ("owners", owner_fold), ("metric_keys", key_fold), ("copy_roots", root_fold),
        ("components", key_fold[component_size > 0]), ("e180_scans", scan_fold[is_e180]),
        ("public_scans", scan_fold[~is_e180]),
    ):
        counts[name] = np.bincount(labels, minlength=FOLDS)
    if not counts["scans"].all():
        raise ValueError("the registered fold hash produced an empty acquisition role")
    folds = []
    for fold in range(FOLDS):
        held = {name: int(value[fold]) for name, value in counts.items()}
        fit = {name: int(value.sum()) - held[name] for name, value in counts.items()}
        folds.append({"fold": fold, "query": held, "fit": fit})

    routes = pl.DataFrame({
        "scan": scans, "mol_id": owners["mol_id"].to_numpy()[positions],
        "metric_key": pl.Series(key_values.tolist(), dtype=pl.String).gather(scan_keys),
        "copy_root": copy_root, "fold": scan_fold, "e180_scan": is_e180,
    }).sort("scan")
    mapping = pl.DataFrame({
        "metric_key": key_values.tolist(), "component_key": key_values[components].tolist(), "fold": key_fold,
    })
    summary = {
        "counts": {name: int(value.sum()) for name, value in counts.items()},
        "folds": folds,
        "largest_component_metric_keys": int(component_size.max()),
        "largest_component_scans": int(component_scans.max()),
        "overlap": {"key_fold_splits": split_keys, "copy_root_fold_splits": split_roots,
                    "held_keys": 0, "held_owners": 0, "held_copy_scans": 0},
    }
    return routes, mapping, summary


def build(data: Path, corpus: Path, rivals: Path, stage: Path) -> dict:
    fit, paths, digests = inputs(data, corpus, rivals)
    members = pl.read_parquet(paths["members"], columns=["mol_id", "formula", "spectra"])
    keys = pl.read_parquet(paths["keys"], columns=["mol_id", "formula", "metric_key"]).cast({"mol_id": pl.Int64})
    spectra = pl.read_parquet(paths["spectra"], columns=["mol_id", "lib_id"])
    held_keys = pl.read_parquet(paths["blocked_keys"], columns=["metric_key"])["metric_key"]
    held_owners = np.load(paths["blocked_owners"], allow_pickle=False)
    held_scans = physical_rows(np.load(paths["blocked_scans"], allow_pickle=False), len(spectra), "held scans")
    with np.load(paths["copy_components"], allow_pickle=False) as copies:
        routes, mapping, report = route(members, keys, spectra, copies["scan"], copies["root"], held_keys,
                                        held_owners, held_scans, fit["report"])
    outputs = {"routes.parquet": routes, "keys.parquet": mapping}
    for name, frame in outputs.items():
        frame.write_parquet(stage / name)
    return {
        "format": FORMAT, "inputs": digests, "outputs": {name: receipt.file_digest(stage / name) for name in outputs},
        "assignment": "sha256(first lexicographic metric_key in key-copy connected component)[0] % 4",
        "scope": "query-OOF routes; each teacher must exclude the query fold in its complete fit ancestry",
        "inherited_v4_overlap": fit["report"]["overlap"],
        "source": receipt.source_digests() | {__name__: receipt.file_digest(Path(__file__))["sha256"]},
        "versions": receipt.versions(),
        **report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--rivals", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = args.data.resolve()
    corpus = args.corpus or data / BASE / "corpus"
    rivals = args.rivals or data / BASE / "rivals"
    out = args.out or data / OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        stage = Path(tmp)
        with usage.Scope() as scope:
            report = build(data, corpus, rivals, stage)
        receipt.write(stage / "manifest.json", report | {"usage": scope.report()})
        stage.rename(out)
    print(json.dumps({name: report[name] for name in ("counts", "folds", "overlap")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
