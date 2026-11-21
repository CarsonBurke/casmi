"""Negative masks for the list objective's mined and generated tables, with bench's protected keys and scaffold veto.

main's casmi.inverse.train trains `objective="lists"` on mined (data/decoys/mined.parquet) and generated
(data/decoys/generated_far.parquet) rivals and needs a negative-identity manifest with those two sources
(EXCLUSION_NAMES; provenance.negative_exclusion_masks checks rows, table and mask digests, and applies only
`corrected_exclusion_mask`). Bench's preparation covers decoys, foreign and hard only, and vets non-decoy rows of
selection owners alone (`mol_id IN selection_owners` in refit_inverse.negative_masks). In bench's guarded preparation
that is 11,842 of 4,315,215 foreign rows and 23,607 of 8,546,490 hard rows: every other foreign or hard row (those of
training owners) carries only the split-level mask of the base audit, with no protected-key, Zenodo-formula or
held-scaffold veto. Harmless while the recipe samples no foreign or hard rows (v3_frag: foreign=hard=0), but a run
that enables either source on that manifest would train on unvetted rows. List training draws the mined and generated
rows of every training owner as negatives, so this runs `negative_masks` over those two tables with no owner scope:
every row whose literal drawing has a protected metric key, carries a Zenodo confirmation formula, or has a held
specific scaffold is vetoed, on top of the split-level masks of data/tmp/inv_sameformula_20261108/exclusions (whose
decoys/foreign/hard entries and corrected splits are bench's base audit's exactly; checked here).

The vetoes do not depend on the split (no owner scope), so one pass serves every arm. The two tables' masks go to
<out>/masks; each `--arm NAME=PREPARED=DEST` writes DEST/negative-identity.json, the arm's own manifest plus the two
sources, with the arm's splits and masks copied beside it so the manifest stays valid if its source directory goes.

Not yet run. The key-equality step is the one to replace: in negative_masks, a row is a key candidate when its
formula's heavy composition is a protected one (`key_candidate`), each distinct candidate drawing is keyed through
the legacy literal cache (`checked`, keying what is `missing` in-process), and a row is vetoed when its key joins
`protected`. For these tables that keys ~440k uncached drawings (~10k CPU-s, mostly generated_far's). A skeleton-gated
primitive (two structures can share a metric key only if they share a metal-cut heavy-atom skeleton) plugs in by
narrowing `key_candidate` to drawings whose skeleton is a protected structure's and answering key equality for those
alone; the scaffold and confirmation-formula vetoes and the mask/manifest writing stay as they are.

Run with PYTHONPATH=<paths.TOOL_SRC>:<this worktree>.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from casmi import receipt, usage
from scripts.inverse2.refit import refit_inverse as base
from scripts.inverse2.refit.paths import BENCH_COMMIT, DATA, TOOL_SRC

LEGACY = DATA / "tmp/inv_sameformula_20261108/exclusions/negative_identity_audit.json"
LEGACY_SHA = "bc804c80a610a3c7985f54a2c6e58707c2e8985a5ae09b09c8e8bb350d32195c"
LISTS = ("mined", "generated")
TABLES = {"mined": "data/decoys/mined.parquet", "generated": "data/decoys/generated_far.parquet"}


def legacy_sources() -> dict:
    """The split-level mined and generated masks, after checking that their audit extends bench's base audit."""
    audit = base.read_json(base.bound(LEGACY, LEGACY_SHA))
    baseline_path = DATA / base.AUDIT / "negative_identity_audit.json"
    baseline = base.read_json(base.bound(baseline_path, base.BASE_SHA))
    if audit["extends"] != {"path": str(baseline_path.relative_to(DATA.parent)), "sha256": base.BASE_SHA}:
        raise ValueError("the mined/generated audit does not extend bench's base audit")
    if audit["corrected_splits"] != baseline["corrected_splits"] or any(
            audit["sources"][name] != baseline["sources"][name] for name in base.SOURCES):
        raise ValueError("the mined/generated audit's other sources or splits differ from bench's base audit")
    sources = {}
    for name in LISTS:
        entry = audit["sources"][name]
        if entry["table"]["path"] != TABLES[name]:
            raise ValueError(f"{name} masks address {entry['table']['path']}, not main's {TABLES[name]}")
        for field in ("table", "corrected_exclusion_mask"):
            base.bound(DATA.parent / entry[field]["path"], entry[field]["sha256"])
        sources[name] = entry
    return {"sources": sources}


def write_arm(name: str, prepared: Path, stage: Path, published: Path, lists: dict, record: dict) -> dict:
    """The arm's negative-identity manifest with the list sources, written to `stage` with every file it names, for
    publication at `published`."""
    binding = base.check_prepared(prepared)
    manifest = base.read_json(prepared / "negative-identity.json")
    (stage / "splits").mkdir(parents=True)

    def copy(source: Path, signed: dict, relative: str) -> dict:
        shutil.copyfile(base.bound(source, signed["sha256"]), stage / relative)
        return base.record(stage / relative, published / relative)

    for split, entry in manifest["corrected_splits"].items():
        manifest["corrected_splits"][split] = copy(Path(entry["path"]), entry, f"splits/{split}")
    for source, entry in manifest["sources"].items():
        for field, kind in (("corrected_exclusion_mask", "train"), ("selection_exclusion_mask", "selection")):
            entry[field] = copy(Path(entry[field]["path"]), entry[field], f"{source}-{kind}.npy")
    manifest["sources"] |= lists["sources"]
    manifest["lists_extension"] = record | {"arm": name, "prepared": receipt.file_digest(prepared / "manifest.json"),
                                            "prepared_path": str(prepared), "run": binding["run"]}
    receipt.write(stage / "negative-identity.json", manifest)
    return {"manifest": receipt.file_digest(stage / "negative-identity.json"),
            "negative_exclusions": str(published / "negative-identity.json"), "splits": str(published / "splits")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", action="append", required=True, metavar="NAME=PREPARED=DEST")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    a = p.parse_args()
    import casmi
    from scripts.inverse2.refit.refit_rank_data import CandidateGuard

    if Path(casmi.__file__).resolve().parents[1] != TOOL_SRC:
        raise ValueError(f"run with PYTHONPATH={TOOL_SRC} first")
    arms = {name: (Path(prepared).resolve(), Path(dest).resolve())
            for name, prepared, dest in (item.split("=", 2) for item in a.arm)}
    if "out" in arms:
        raise ValueError("'out' names the shared stage")
    out = a.out.resolve()
    for path in (out, *(dest for _, dest in arms.values())):
        if path.exists():
            raise FileExistsError(path)
        if path.parent != out.parent:
            raise ValueError(f"{path} must sit beside {out}, where the outputs are staged")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as scratch:
        stage = Path(scratch) / "out"
        masks = stage / "masks"
        masks.mkdir(parents=True)
        with usage.Scope(whole=True) as meter:
            keys, heavy, external, owners, scans, _ = base.protected_population(DATA)
            base.SOURCES = LISTS  # negative_masks and scaffold_veto iterate the module's source names
            # No ordinary_formulas or selection_owners: every row of both tables is in scope.
            lists = base.negative_masks(DATA, masks, out / "masks", legacy_sources(), keys, heavy, external,
                                        a.workers, scaffold_guard=CandidateGuard.read(DATA))
        record = {"bench_commit": BENCH_COMMIT, "builder": receipt.file_digest(Path(__file__)),
                  "bench_builder": receipt.file_digest(Path(base.__file__)), "legacy_audit": base.record(LEGACY),
                  "protected_keys": keys.len(), "owner_scope": "all rows", "usage": meter.report(),
                  **{k: v for k, v in lists.items() if k != "sources"},
                  "sources": {name: {k: v for k, v in entry.items() if k in ("rows", "composition_candidates",
                                                                               "selection_veto", "training_veto")}
                              for name, entry in lists["sources"].items()}}
        arms_written = {name: write_arm(name, prepared, Path(scratch) / name, dest, lists, record)
                        for name, (prepared, dest) in arms.items()}
        receipt.write(stage / "manifest.json", record | {"arms": arms_written, "files": {
            str(path.relative_to(stage)): receipt.file_digest(path) for path in sorted(stage.rglob("*")) if path.is_file()}})
        stage.rename(out)
        for name, (_, dest) in arms.items():
            (Path(scratch) / name).rename(dest)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
