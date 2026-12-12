"""What a trained model was kept from, as a checkpoint records it, and the check an initialiser passes.

A run is kept from its split directory (`casmi.data.splits`: the C2/C3 query and validation structures, the C1
query spectra and their mirrors, the validation spectra) and, when it trains on negatives, from the decoys of those
structures' metric keys (`casmi.inverse.train.MoleculeData`, narrowed further by an audited negative-exclusion
manifest, `casmi.inverse.provenance`). A model started from another one's weights inherits whatever that one saw:
masks applied downstream do not remove it. So an initialiser must have been kept from what the run is kept from.

A split path names a directory, not its contents (a regenerated split keeps its path), and mol ids index the
corpus as it was built, so a checkpoint's split binding records

  splits     sha256 of each split file (`SPLIT_FILES`)
  held_out   sha256 of the sorted metric keys of the structures kept from training (`train_excluded_mols`)
  queries    sha256 of the sorted metric keys of the evaluation queries
  negatives  sha256 of the negative-exclusion manifest; "" for MoleculeData's held-out-key masks alone; None for
             a trainer that sees no negatives (`casmi.forward.train`)
  selected_on  sha256 of the sorted metric keys of the development queries of the ranking manifest that picks the
             run's best weights (`ranking_manifest`); None when no evaluation query picks them (the split's
             validation spectra, pretraining's own held-out pool). The FCP manifest's development queries are
             evaluation queries (`queries`).

An initialiser passes (`require_kept_from`) when its splits, held-out and query identities equal the run's, it saw
no negatives or saw them under exactly the run's exclusions (a stricter manifest is refused too), and it was picked
on no development queries or on exactly the run's set of them: weights picked on evaluation queries carry that
choice into every run started from them. Checkpoints written before they carried a binding record only their split
path (`config["splits"]`) and ranking manifest; one of those passes on the same split directory and compatible
negatives and selection (its manifest as it is now), and its held-out identity is reported as unverified, so
historical recipes still run. A run started from a whole model under exclusions that provably contain the
initialiser's records the initialiser's (`initialised_binding`). A resumed checkpoint must carry the resuming run's
binding (`binding_changes`).

An evaluation of a checkpoint on a run's held-out data (`casmi.inverse.train` `evaluate`,
`casmi.studies.fwd_isomer`) checks the same, but not how its weights were picked, which it does not inherit.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from casmi.receipt import differences, file_digest

ROOT = Path(__file__).resolve().parents[3]
STRUCTURES = ROOT / "data/corpus/structures.parquet"
SPLIT_FILES = ("train_excluded_mols.npy", "train_excluded_spectra.npy", "val_spectra.npy", "queries.parquet")
IDENTITY = ("splits", "held_out", "queries")  # what a binding must equal; negatives and selection compare apart


def key_digest(keys: Iterable[str | None]) -> str:
    """sha256 of a set of metric keys, independent of their order and repeats."""
    return hashlib.sha256("\n".join(sorted({k for k in keys if k is not None})).encode()).hexdigest()


def held_out_keys(splits: Path, structures: Path = STRUCTURES) -> np.ndarray:
    """Keys no training role may hold under the split directory `splits`, sorted and distinct: every query's (C1
    included: their molecules are not in `train_excluded_mols.npy`) and every excluded molecule's (C2/C3 queries and
    the validation molecules)."""
    keys = pl.read_parquet(structures, columns=["key"])["key"]
    queries = pl.read_parquet(splits / "queries.parquet", columns=["key"])["key"]
    return np.unique(np.r_[queries.to_numpy(), keys.gather(np.load(splits / "train_excluded_mols.npy")).to_numpy()])


def resolve(path: str | Path) -> Path:
    """A recorded path: absolute, or relative to the repository root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def split_binding(splits: Path, exclusions: Path | None = None, *, negatives: bool = True,
                  selection: Path | None = None, structures: Path = STRUCTURES) -> dict[str, Any]:
    """The split binding of a run kept from the split directory `splits`: a trainer of negatives (`negatives`)
    under the negative-exclusion manifest `exclusions` (None: MoleculeData's held-out-key masks alone), or one
    that sees no negatives, whose best weights the ranking manifest `selection` picks (None: the validation
    spectra)."""
    held_out = np.load(splits / "train_excluded_mols.npy")
    keys = pl.read_parquet(structures, columns=["mol_id", "key"])
    assert (keys["mol_id"].to_numpy() == np.arange(keys.height)).all(), f"{structures} is not indexed by mol id"
    return {"splits": {name: file_digest(splits / name)["sha256"] for name in SPLIT_FILES},
            "held_out": key_digest(keys["key"].gather(held_out).to_list()),
            "queries": key_digest(pl.read_parquet(splits / "queries.parquet", columns=["key"])["key"].to_list()),
            "negatives": (file_digest(exclusions)["sha256"] if exclusions else "") if negatives else None,
            "selected_on": selection_digest(selection)}


def selection_digest(manifest: Path | None) -> str | None:
    """`selected_on` for weights picked by the ranking manifest `manifest` (None: on the validation spectra)."""
    if manifest is None:
        return None
    dev = json.loads(manifest.read_text())["inputs"]["dev_queries"]["path"]
    return key_digest(pl.read_parquet(resolve(dev), columns=["key"])["key"].to_list())


def same_path(a: str | Path, b: str | Path) -> bool:
    """Whether two recorded paths name one directory ("data/splits", "./data/splits/", its absolute path)."""
    return resolve(a).resolve() == resolve(b).resolve()


def recorded_selection(ckpt: Path, config: Mapping[str, Any]) -> str | None:
    """`selected_on` of a checkpoint that did not record it, from the ranking manifest its config names, as that
    manifest is now (unverified)."""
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
    """Raise unless the checkpoint `state` (loaded from `ckpt`) was kept from what a run of split binding `run`
    and split path `splits` is kept from and, with `selection` (an initialiser, which carries the choice of its
    weights into the run), no evaluation query picked it but the run's own development queries.
    `legacy_negatives` is the `negatives` its trainer had before checkpoints carried a binding.

    Negatives and selection compare by equality: a checkpoint that saw no negatives passes any run, one that saw
    them passes only a run under the same exclusions (a stricter manifest is refused too), and one picked on
    development queries passes only a run picked on the same set of them."""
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
        # Bindings of 2026-10-24 did not record `selected_on`; neither did checkpoints before them.
        selected_on = bound["selected_on"] if bound is not None and "selected_on" in bound else \
            recorded_selection(ckpt, state["config"])
        if selected_on is not None and selected_on != run["selected_on"]:
            raise ValueError(f"{ckpt} was picked on development queries ({selected_on}) other than this run's "
                             f"({run['selected_on'] or 'none'}); the choice of its weights would carry into this run")
    if seen is not None and seen != run["negatives"]:
        raise ValueError(f"{ckpt} trained on negatives under other exclusions ({seen or 'held-out-key masks'}, "
                         f"not {run['negatives'] or 'held-out-key masks'})")


def initialised_binding(ckpt: Path, state: Mapping[str, Any], run: Mapping[str, Any], splits: str,
                        legacy_negatives: str | None, exclusions: Path | None = None) -> dict[str, Any]:
    """The split binding of a run of binding `run`, under the negative-exclusion manifest `exclusions` (None:
    MoleculeData's held-out-key masks alone), that starts from the whole model `state` (loaded from `ckpt`), after
    `require_kept_from`.

    A run whose exclusions provably cover the initialiser's passes, and records the initialiser's `negatives` as
    its own: the weaker exclusion its weights were exposed to. Every negative the run draws from a table the
    initialiser also drew from passes the initialiser's exclusions, and a table the run adds (mined or generated
    rivals) passes the run's own audited masks, so nothing held out reaches it beyond what the initialiser carries.
    That holds

    - for an initialiser trained under the held-out-key masks alone (""): a run's negatives always pass those
      masks, and an audited manifest only narrows them;
    - for one trained under a manifest that the run's manifest contains (`casmi.inverse.provenance.
      exclusion_shortfall`), located by the initialiser's config and verified against its recorded digest.

    Every other difference raises as in `require_kept_from`; a manifest that is not a superset raises with where
    it falls short."""
    bound = state.get("split_binding")
    seen = bound["negatives"] if bound is not None else legacy_negatives
    effective = dict(run)
    if seen == "" and run["negatives"]:
        effective["negatives"] = ""
    elif seen and run["negatives"] and seen != run["negatives"] and exclusions is not None:
        from casmi.inverse.provenance import exclusion_shortfall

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
    """What of a resumed checkpoint's split binding differs from the resuming run's `run` (none for a checkpoint
    without one); a binding written before a field existed is compared on the fields it has."""
    bound = state.get("split_binding")
    return [] if bound is None else differences(dict(bound), {k: run.get(k) for k in bound})
