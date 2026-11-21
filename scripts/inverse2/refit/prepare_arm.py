"""Prepare an inverse2 arm of bench's guard-clean inverse refit with bench's own preparation code.

`split-only` (S0): training excludes only the standard evaluation split (data/splits/train_excluded_*), not the
series-guard v2 and whole-source v2 owners and scans that bench's `split_arrays` unions in. Everything else is bench's
`refit_inverse.prepare` unchanged:
- checkpoint selection keeps bench's guarded val set (asserted byte-equal to bench's inverse-prepared/splits), whose
  owners all sit inside the standard train_excluded_mols, so selection stays disjoint from training;
- the same protected key set (held series v2 panels, whole-source v2, Zenodo confirmation keys and their audited
  aliases) drives fresh negative masks with the scaffold veto (no reuse: split-only reaches formulas bench never
  checked), so no protected structure is ever a negative;
- the runtime is bench's sealed source (bench's inverse-prepared/runtime/src, bench src at 143efe1, via the verified
  copy at paths.TOOL_SRC), not this worktree's;
- the recipe is bench's (runs/inverse/v3_frag/config.json, RECIPE_SHA), and the written config.json must differ from
  bench's inverse-prepared/config.json only in splits, negative_exclusions and run_dir.

Run with PYTHONPATH=<paths.TOOL_SRC>:<this worktree>.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from casmi import receipt
from scripts.inverse2.refit import refit_inverse as base
from scripts.inverse2.refit.paths import BENCH_COMMIT, BENCH_PREPARED, DATA, RECIPE, TOOL_SRC

ALLOWED_CONFIG_CHANGES = {"splits", "negative_exclusions", "run_dir"}
guarded_split_arrays = base.split_arrays
original_prepare = base.prepare
facts: dict = {}


def split_only_arrays(legacy_owners: np.ndarray, legacy_scans: np.ndarray, val: np.ndarray,
                      owners: np.ndarray, scans: np.ndarray, owner_at: np.ndarray) -> dict:
    """The standard split for training; bench's guarded selection scans for checkpoint selection."""
    guarded = guarded_split_arrays(legacy_owners, legacy_scans, val, owners, scans, owner_at)
    selection = guarded["val_spectra.npy"]
    if not np.array_equal(selection, np.load(BENCH_PREPARED / "splits/val_spectra.npy")):
        raise ValueError("the guarded selection scans differ from bench's sealed preparation")
    if not np.isin(owner_at[selection], legacy_owners).all():
        raise ValueError("a selection owner would be trainable under the standard split")
    for name, rows in (("train_excluded_mols.npy", guarded["train_excluded_mols.npy"]),
                       ("train_excluded_spectra.npy", guarded["train_excluded_spectra.npy"])):
        if not np.array_equal(rows, np.load(BENCH_PREPARED / "splits" / name)):
            raise ValueError(f"bench's guarded {name} is not reproduced from the same inputs")
    trainable = np.ones(len(owner_at), bool)
    trainable[legacy_scans] = False
    trainable &= ~np.isin(owner_at, legacy_owners)
    guarded_trainable = np.ones(len(owner_at), bool)
    guarded_trainable[guarded["train_excluded_spectra.npy"]] = False
    guarded_trainable &= ~np.isin(owner_at, guarded["train_excluded_mols.npy"])
    facts.update(
        released_owners=int(np.setdiff1d(guarded["train_excluded_mols.npy"], legacy_owners).size),
        released_scans_before_usability=int((trainable & ~guarded_trainable).sum()),
        guarded_trainable_scans_before_usability=int(guarded_trainable.sum()),
        split_only_trainable_scans_before_usability=int(trainable.sum()),
        selection_scans=len(selection),
        selection_owners=int(np.unique(owner_at[selection]).size),
    )
    return {"train_excluded_mols.npy": legacy_owners, "train_excluded_spectra.npy": legacy_scans,
            "val_spectra.npy": selection}


def prepare_split_only(data: Path, recipe: Path, run: Path, out: Path, published: Path, workers: int,
                       reuse: Path | None = None, loader_workers: int | None = None) -> dict:
    if reuse is not None:
        raise ValueError("split-only masks are built fresh")
    report = original_prepare(data, recipe, run, out, published, workers, None, loader_workers)
    ours, theirs = json.loads((out / "config.json").read_text()), json.loads((BENCH_PREPARED / "config.json").read_text())
    if ours.keys() != theirs.keys() or {k for k in ours if ours[k] != theirs[k]} - ALLOWED_CONFIG_CHANGES:
        raise ValueError("the split-only recipe differs from bench's beyond its inputs and run directory")
    report["arm"] = {
        "name": "split-only", "training_exclusions": "standard evaluation split only (data/splits)",
        "selection": "bench's guarded val_spectra.npy", "negatives": "fresh masks from bench's protected keys + scaffold veto",
        "bench_commit": BENCH_COMMIT, "bench_prepared": receipt.file_digest(BENCH_PREPARED / "manifest.json"),
        "runtime_source": str(TOOL_SRC), "driver": receipt.file_digest(Path(__file__)), **facts,
    }
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arm", choices=("split-only",))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    a = p.parse_args()
    if Path(base.__file__).resolve().parent != Path(__file__).resolve().parent:
        raise ValueError("drive the copied bench preparation beside this file")
    import casmi
    if Path(casmi.__file__).resolve().parents[1] != TOOL_SRC:
        raise ValueError(f"run with PYTHONPATH={TOOL_SRC} first")
    base.WORKTREE = TOOL_SRC.parent  # prepare() copies WORKTREE/src as the runtime: bench's sealed source
    base.split_arrays = split_only_arrays
    base.prepare = prepare_split_only
    # Bench's base preparation recorded delivery workers=1; the loader-proof variant sets 2 as bench's did.
    sys.argv = [sys.argv[0], "prepare", "--data", str(DATA), "--recipe", str(RECIPE), "--run", str(a.run),
                "--out", str(a.out), "--workers", str(a.workers), "--loader-workers", "1"]
    base.main()


if __name__ == "__main__":
    main()
