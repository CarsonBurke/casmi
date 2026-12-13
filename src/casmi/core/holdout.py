from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from casmi.core.receipt import differences, file_digest

ROOT = Path(__file__).resolve().parents[3]
STRUCTURES = ROOT / "data/corpus/structures.parquet"
SPLIT_FILES = ("train_excluded_mols.npy", "train_excluded_spectra.npy", "val_spectra.npy", "queries.parquet")
IDENTITY = ("splits", "held_out", "queries")


def key_digest(keys: Iterable[str | None]) -> str:
    return hashlib.sha256("\n".join(sorted({k for k in keys if k is not None})).encode()).hexdigest()


def held_out_keys(splits: Path, structures: Path = STRUCTURES) -> np.ndarray:
    keys = pl.read_parquet(structures, columns=["key"])["key"]
    queries = pl.read_parquet(splits / "queries.parquet", columns=["key"])["key"]
    return np.unique(np.r_[queries.to_numpy(), keys.gather(np.load(splits / "train_excluded_mols.npy")).to_numpy()])


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def split_binding(splits: Path, exclusions: Path | None = None, *, negatives: bool = True,
                  selection: Path | None = None, structures: Path = STRUCTURES) -> dict[str, Any]:
    held_out = np.load(splits / "train_excluded_mols.npy")
    keys = pl.read_parquet(structures, columns=["mol_id", "key"])
    assert (keys["mol_id"].to_numpy() == np.arange(keys.height)).all(), f"{structures} is not indexed by mol id"
    return {"splits": {name: file_digest(splits / name)["sha256"] for name in SPLIT_FILES},
            "held_out": key_digest(keys["key"].gather(held_out).to_list()),
            "queries": key_digest(pl.read_parquet(splits / "queries.parquet", columns=["key"])["key"].to_list()),
            "negatives": (file_digest(exclusions)["sha256"] if exclusions else "") if negatives else None,
            "selected_on": selection_digest(selection)}


def selection_digest(manifest: Path | None) -> str | None:
    if manifest is None:
        return None
    dev = json.loads(manifest.read_text())["inputs"]["dev_queries"]["path"]
    return key_digest(pl.read_parquet(resolve(dev), columns=["key"])["key"].to_list())


def same_path(a: str | Path, b: str | Path) -> bool:
    return resolve(a).resolve() == resolve(b).resolve()


def recorded_selection(ckpt: Path, config: Mapping[str, Any]) -> str | None:
    manifest = config.get("ranking_manifest")
    if not manifest:
        return None
    try:
        return selection_digest(resolve(manifest))
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(f"{ckpt} was picked by ranking manifest {manifest}, which cannot be read now ({error!r}); "
                         "its selection cannot be checked") from error


def require_kept_from(ckpt: Path, state: Mapping[str, Any], run: Mapping[str, Any], splits: str,
                      legacy_negatives: str | None, *, selection: bool = True) -> None:
    bound = state.get("split_binding")
    if bound is None:
        recorded = state["config"]["splits"]
        if not same_path(recorded, splits):
            raise ValueError(f"{ckpt} was trained on {recorded}, not {splits}")
        seen = legacy_negatives
        print(f"{ckpt} predates split bindings: split path {recorded} checked, its contents and held-out identity "
              f"unverified", flush=True)
    else:
        changed = differences({k: bound[k] for k in IDENTITY}, {k: run[k] for k in IDENTITY})
        if changed:
            raise ValueError(f"{ckpt} was kept from other held-out data; differs in {', '.join(changed)}")
        seen = bound["negatives"]
    if selection:
        selected_on = bound["selected_on"] if bound is not None and "selected_on" in bound else \
            recorded_selection(ckpt, state["config"])
        if selected_on is not None and selected_on != run["selected_on"]:
            raise ValueError(f"{ckpt} was picked on development queries ({selected_on}) other than this run's "
                             f"({run['selected_on'] or 'none'}); the choice of its weights would carry into this run")
    if seen is not None and seen != run["negatives"]:
        raise ValueError(f"{ckpt} trained on negatives under other exclusions ({seen or 'held-out-key masks'}, "
                         f"not {run['negatives'] or 'held-out-key masks'})")


def exclusion_shortfall(root: Path, run_manifest: Path, initialiser_manifest: Path) -> list[str]:
    run, initial = (json.loads((root / path).read_text()) for path in (run_manifest, initialiser_manifest))

    def mask(record: dict, rows: int):
        if file_digest(root / record["path"])["sha256"] != record["sha256"]:
            raise ValueError(f"frozen negative exclusion mask changed: {record['path']}")
        values = np.load(root / record["path"])
        if values.dtype != np.bool_ or values.shape != (rows,):
            raise ValueError(f"invalid negative exclusion mask dtype or shape: {record['path']}")
        return values

    def digests(manifest: dict) -> dict[str, str]:
        return {name: record["sha256"] for name, record in manifest["corrected_splits"].items()}

    shortfall = [] if digests(run) == digests(initial) else ["corrected splits differ"]
    for name, source in initial["sources"].items():
        other = run["sources"].get(name)
        if other is None:
            shortfall.append(f"{name}: not in the run manifest")
            continue
        if (other["rows"], other["table"]["sha256"]) != (source["rows"], source["table"]["sha256"]):
            shortfall.append(f"{name}: another table")
            continue
        for field, record in source.items():
            if not field.endswith("_mask"):
                continue
            if field not in other:
                shortfall.append(f"{name}/{field}: not in the run manifest")
                continue
            if missed := int((mask(record, source["rows"]) & ~mask(other[field], other["rows"])).sum()):
                shortfall.append(f"{name}/{field}: {missed} rows excluded only for the initialiser")
    return shortfall


def initialised_binding(ckpt: Path, state: Mapping[str, Any], run: Mapping[str, Any], splits: str,
                        legacy_negatives: str | None, exclusions: Path | None = None) -> dict[str, Any]:
    bound = state.get("split_binding")
    seen = bound["negatives"] if bound is not None else legacy_negatives
    effective = dict(run)
    if seen == "" and run["negatives"]:
        effective["negatives"] = ""
    elif seen and run["negatives"] and seen != run["negatives"] and exclusions is not None:
        located = state["config"].get("negative_exclusions")
        if not located or not resolve(located).is_file() or file_digest(resolve(located))["sha256"] != seen:
            raise ValueError(f"{ckpt} trained on negatives under exclusions {seen}, which its config's manifest "
                             f"({located or 'none'}) no longer is; whether this run's contain them cannot be checked")
        if shortfall := exclusion_shortfall(ROOT, exclusions, resolve(located)):
            raise ValueError(f"{ckpt} trained on negatives under exclusions {located}, which this run's {exclusions} "
                             f"does not contain: {'; '.join(shortfall)}")
        effective["negatives"] = seen
    require_kept_from(ckpt, state, effective, splits, legacy_negatives)
    return effective


def binding_changes(state: Mapping[str, Any], run: Mapping[str, Any]) -> list[str]:
    bound = state.get("split_binding")
    return [] if bound is None else differences(dict(bound), {k: run.get(k) for k in bound})
