"""The negative mask of the switch decoys (casmi.data.switch_decoys) under S1-P's protected population, and the
arm manifest that adds it to S1-P's.

The veto is bench's `negative_masks` (refit_inverse.py) over the one table, with no owner or formula scope, keyed
through main's skeleton gate in the three runs of lists_masks.py, whose `gate_keys` and `emit_targets` this reuses:
every row whose drawing has a protected metric key (novel-z's population, prepare_arm.novel_z_population: a superset
of S1-P's), carries a Zenodo confirmation formula, or has a held specific Murcko scaffold (CandidateGuard) is masked,
for training and for selection alike. The table is new, so its split-level ("legacy") mask is all False: the
held-out owners' keys are masked by the trainer itself (MoleculeData), and the evaluated truths and their
one-switch neighbourhoods were never drawn (casmi.data.switch_decoys' exclusions).
1. `--emit DIR` (bench's sealed tool source): the drawings the shared literal cache lacks, and the targets.
2. `../refit/list_keys.py DIR` (main's source): their keys through `keys_sharing`.
3. `--keys DIR --out OUT` (bench's sealed tool source): the masks in OUT, and OUT/negative-identity.json: S1-P's
   manifest (every split and source as it is) with the `switch` source added.

    PYTHONPATH=<paths.TOOL_SRC>:<this worktree> python scripts/inverse2/editft/switch_masks.py --emit DIR
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.inverse2.refit import lists_masks, prepare_arm
from scripts.inverse2.refit import refit_inverse as base
from scripts.inverse2.refit.paths import BENCH_COMMIT, DATA, SCRATCH, TOOL_SRC

TABLE = "data/decoys/switch1.parquet"
SOURCE = "switch"
S1P = SCRATCH / "s1-novel-z/inverse-prepared/negative-identity.json"


def legacy(directory: Path) -> dict:
    """The table's record with an all-False split-level mask, written to `directory` (negative_masks' `base`)."""
    rows = pl.scan_parquet(DATA.parent / TABLE).select(pl.len()).collect().item()
    zeros = directory / f"{SOURCE}-legacy.npy"
    if not zeros.exists():
        np.save(zeros, np.zeros(rows, bool))
    return {"sources": {SOURCE: {"rows": rows, "table": base.record(DATA.parent / TABLE, Path(TABLE)),
                                 "corrected_exclusion_mask": base.record(zeros)}}}


def veto(phase: str, directory: Path, out: Path, published: Path, workers: int, record: dict) -> dict:
    from scripts.inverse2.refit.refit_rank_data import CandidateGuard

    keys, heavy, external, _, _, _ = prepare_arm.novel_z_population(DATA)
    sources = legacy(directory)
    lists_masks.gate_keys(phase, directory, DATA, keys, {SOURCE: TABLE}, record)
    base.SOURCES = (SOURCE,)  # negative_masks and scaffold_veto iterate the module's source names
    original = base.scaffold_veto

    def scaffold_veto(con, work, guard, workers):
        # Its drawings are the UNION of the sources' (distinct); a single source has no UNION, and a drawing that
        # is the neighbour of two owners would repeat, which its cache read refuses. The same table twice is its
        # distinct drawings.
        base.SOURCES = (SOURCE, SOURCE)
        try:
            return original(con, work, guard, workers)
        finally:
            base.SOURCES = (SOURCE,)

    base.scaffold_veto = scaffold_veto
    record["protected_keys"] = keys.len()
    return base.negative_masks(DATA, out, published, sources, keys, heavy, external, workers,
                               scaffold_guard=CandidateGuard.read(DATA))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    phase = p.add_mutually_exclusive_group(required=True)
    phase.add_argument("--emit", type=Path, metavar="DIR")
    phase.add_argument("--keys", type=Path, metavar="DIR")
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    a = p.parse_args()
    import casmi

    if Path(casmi.__file__).resolve().parents[1] != TOOL_SRC:
        raise ValueError(f"run with PYTHONPATH={TOOL_SRC} first")
    if a.emit is not None:
        directory = a.emit.resolve()
        directory.mkdir(parents=True, exist_ok=False)
        record = {"population": "novel-z", "builder": receipt.file_digest(Path(__file__)), "table": TABLE}
        with tempfile.TemporaryDirectory(prefix=".emit-", dir=directory) as scratch:
            try:
                veto("emit", directory, Path(scratch), Path(scratch), a.workers, record)
            except lists_masks.Emitted:
                pass
            else:
                raise RuntimeError("negative_masks keyed nothing in-process; nothing to emit")
        receipt.write(directory / "emit.json", record | {
            "files": {name: receipt.file_digest(directory / name) for name in ("missing.parquet", "targets.parquet")}})
        print(json.dumps(record, indent=1))
        return
    if a.out is None:
        p.error("--keys builds the masks: give --out")
    out = a.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as scratch:
        stage = Path(scratch) / "out"
        stage.mkdir()
        gate = {}
        with usage.Scope(whole=True) as meter:
            built = veto("keys", a.keys.resolve(), stage, out, a.workers, gate)
        entry = built["sources"][SOURCE]
        manifest = base.read_json(S1P)
        if SOURCE in manifest["sources"]:
            raise ValueError(f"{S1P} already has a {SOURCE} source")
        manifest["sources"][SOURCE] = entry
        manifest["switch_extension"] = {
            "bench_commit": BENCH_COMMIT, "builder": receipt.file_digest(Path(__file__)),
            "bench_builder": receipt.file_digest(Path(base.__file__)), "extends": receipt.file_digest(S1P),
            "extends_path": str(S1P), "population": "novel-z", "owner_scope": "all rows", "key_gate": gate,
            "usage": meter.report(), **{k: v for k, v in built.items() if k != "sources"}}
        receipt.write(stage / "negative-identity.json", manifest)
        stage.rename(out)
    print(json.dumps({k: v for k, v in entry.items() if k not in ("table", "corrected_exclusion_mask",
                                                                    "selection_exclusion_mask")} | {
        "manifest": str(out / "negative-identity.json")}, indent=1))


if __name__ == "__main__":
    main()
