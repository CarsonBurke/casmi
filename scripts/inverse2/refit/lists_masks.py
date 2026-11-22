"""Negative masks for every table the list objective draws from, with bench's protected keys and scaffold veto.

main's casmi.inverse.train trains `objective="lists"` on mined (data/decoys/mined.parquet) and generated
(data/decoys/generated_far.parquet) rivals and needs a negative-identity manifest with those two sources
(EXCLUSION_NAMES; provenance.negative_exclusion_masks checks rows, table and mask digests, and applies only
`corrected_exclusion_mask`). Bench's preparation covers decoys, foreign and hard only, and vets non-decoy rows of
selection owners alone (`mol_id IN selection_owners` in refit_inverse.negative_masks). In bench's guarded preparation
that is 11,842 of 4,315,215 foreign rows and 23,607 of 8,546,490 hard rows: every other foreign or hard row (those of
training owners) carries only the split-level mask of the base audit, with no protected-key, Zenodo-formula or
held-scaffold veto. Harmless while the recipe samples no foreign or hard rows (v3_frag: foreign=hard=0), but a run
that enables either source on that manifest would train on unvetted rows. List training draws every training owner's
generated, mined and hard rows and the anchor formula's decoy rows (casmi.inverse.lists), so bench's scoped masks leak
protected compounds into the lists (19 reachable decoy and hard rows under the S1 arm's masks; red-team,
data/tmp/inverse2_20261121/redteam-masks). This runs `negative_masks` over all five tables with no owner or formula
scope: every row whose literal drawing has a protected metric key, carries a Zenodo confirmation formula, or has a
held specific scaffold is vetoed, on top of the split-level masks of data/tmp/inv_sameformula_20261108/exclusions
(whose decoys/foreign/hard entries and corrected splits are bench's base audit's exactly; checked here).

The vetoes do not depend on the split (no owner scope), so one pass serves every arm. The five tables' masks go to
<out>/masks; each `--arm NAME=PREPARED=DEST` writes DEST/negative-identity.json: the arm's own manifest, with each of
decoys/foreign/hard masked by the union of the arm's mask and the unscoped one, and mined/generated added. Every
split and mask it names is written beside it, so the manifest stays valid if its source directories go.

Key equality goes through main's skeleton-gated gate (`casmi.chem.keys_sharing`, cpufast 15a91eb6), in three runs:
in negative_masks, a row is a key candidate when its formula's heavy composition is a protected one
(`key_candidate`), each distinct candidate drawing is looked up in the legacy literal cache (`checked`), and what is
`missing` there (~465k drawings for mined and generated alone) would be keyed in-process (~10k CPU-s).
1. `--emit DIR` (bench's sealed tool source) stops at that point and writes DIR/missing.parquet (the drawings, in
   negative_masks' order, with their table formula) and DIR/targets.parquet (each protected key, with every SMILES
   the corpus or the library holds for it, and its formulas).
2. `list_keys.py DIR` (main's source) answers key equality for the missing drawings with keys_sharing against the
   targets' SMILES. A drawing whose skeleton no target shares can hold no protected key, and gets a null key. A
   protected key with no SMILES anywhere falls back to full keying of the drawings of its heavy composition. A sample
   of the gated-out drawings is fully keyed as a check, and none may hold a protected key. It writes DIR/keys.parquet.
3. `--keys DIR` (bench's sealed tool source) reruns with those keys in place of in-process keying, after checking
   that the missing drawings are exactly the emitted ones. The gated keys never enter the shared literal cache: a
   null there would mean "RDKit gives none".
The scaffold and confirmation-formula vetoes and the mask and manifest writing are bench's, unchanged.
`--population` picks the protected keys: bench's guarded population, or novel-z's superset
(prepare_arm.novel_z_population, the S1 splits).

`--extend BUILT --arm ...` writes more arms from a finished build (BUILT, an `--out` of `--keys`) without rerunning the
veto: its masks are checked against BUILT's manifest and unioned into each arm as above. The vetoes have no owner
scope, so they hold for any arm whose protected population is BUILT's or a subset of it (bench's guarded population
is a subset of novel-z's by construction, `prepare_arm.novel_z_population`); `--population` must be BUILT's.

Run with PYTHONPATH=<paths.TOOL_SRC>:<this worktree>.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.inverse2.refit import prepare_arm
from scripts.inverse2.refit import refit_inverse as base
from scripts.inverse2.refit.paths import BENCH_COMMIT, DATA, TOOL_SRC

LEGACY = DATA / "tmp/inv_sameformula_20261108/exclusions/negative_identity_audit.json"
LEGACY_SHA = "bc804c80a610a3c7985f54a2c6e58707c2e8985a5ae09b09c8e8bb350d32195c"
LISTS = ("mined", "generated")
TABLES = {"mined": "data/decoys/mined.parquet", "generated": "data/decoys/generated_far.parquet"}
BASE_SOURCES = base.SOURCES  # bench's sources; negative_masks is pointed at ALL below
ALL = (*BASE_SOURCES, *LISTS)
POPULATIONS = {"bench": prepare_arm.guarded_population, "novel-z": prepare_arm.novel_z_population}
# DuckDB's budget for the veto. Bench's 768 MB holds its scoped tables, but scaffold_veto's in-memory TEMP union of
# the reachable drawings over all five unscoped tables (~32M rows) does not fit it.
DUCKDB_MEMORY = "4GB"


class Emitted(Exception):
    """negative_masks stopped once its missing drawings were written (`--emit`)."""


def emit_targets(data: Path, keys: pl.Series, out: Path) -> dict:
    """Each protected key with every SMILES and formula the corpus (by stored or audited key) or the library holds."""
    archived = pl.read_parquet(base.bound(data / base.AUDIT / "corrected_corpus_metric_keys.parquet",
                                          base.CORPUS_KEYS_SHA), columns=["smiles", "key", "metric_key", "formula"])
    library = pl.read_parquet(data / "library/structures.parquet", columns=["key", "smiles", "formula"])
    zenodo = pl.read_parquet(base.bound(data / base.ZENODO, base.ZENODO_SHA), columns=["key", "formula"])
    wanted = keys.unique().implode()
    rows = pl.concat([
        archived.filter(pl.col("key").is_in(wanted)).select("key", "smiles", "formula"),
        archived.filter(pl.col("metric_key").is_in(wanted)).select(key="metric_key", smiles="smiles", formula="formula"),
        library.filter(pl.col("key").is_in(wanted)).select("key", "smiles", "formula"),
        zenodo.filter(pl.col("key").is_in(wanted)).select("key", smiles=pl.lit(None, pl.String), formula="formula"),
    ]).unique()
    rows = keys.unique().to_frame("key").join(rows, on="key", how="left")
    rows.write_parquet(out / "targets.parquet")
    with_smiles = rows.filter(pl.col("smiles").is_not_null())["key"].n_unique()
    return {"protected_keys": keys.n_unique(), "keys_with_smiles": with_smiles,
            "keys_without_smiles": keys.n_unique() - with_smiles, "target_rows": rows.height}


def gate_keys(phase: str, directory: Path, data: Path, keys: pl.Series, tables: dict, record: dict) -> None:
    """Replace negative_masks' in-process keying of the drawings missing from the literal cache (`cached_values`)."""
    import casmi.cache
    from casmi.eval.candidates import _keys

    original = casmi.cache.cached_values

    def keying_only(replacement):
        """negative_masks' metric keying alone: the scaffold veto's structure fields keep the shared cache."""
        def cached_values(cache, values, fn, schema, workers):
            return replacement(cache, values, fn, schema, workers) if fn is _keys else \
                original(cache, values, fn, schema, workers)
        return cached_values

    def emitted(cache, missing, fn, schema, workers):
        formulas = pl.concat([pl.scan_parquet(data.parent / path).select("smiles", "formula")
                              .filter(pl.col("smiles").is_in(pl.Series(missing).implode())).collect()
                              for path in tables.values()]).group_by("smiles").agg(pl.col("formula").unique())
        frame = pl.DataFrame({"smiles": missing}).with_row_index("order").join(formulas, on="smiles", how="left")
        frame.sort("order").drop("order").write_parquet(directory / "missing.parquet")
        record.update(missing=len(missing), **emit_targets(data, keys, directory))
        raise Emitted

    def gated(cache, missing, fn, schema, workers):
        answered = pl.read_parquet(directory / "keys.parquet")
        if answered["smiles"].to_list() != list(missing):
            raise ValueError("the missing drawings differ from those list_keys.py answered")
        record.update(gate=receipt.file_digest(directory / "keys.json"), missing=len(missing))
        return answered.select("smiles", pl.col("key").cast(pl.String))

    casmi.cache.cached_values = keying_only(emitted if phase == "emit" else gated)


def roomier_db() -> None:
    """Give negative_masks' DuckDB connection DUCKDB_MEMORY in place of key_fill's limit."""
    from scripts.inverse2.refit import key_fill

    original = key_fill._db

    def _db(path, scratch, **kwargs):
        con = original(path, scratch, **kwargs)
        con.execute(f"SET memory_limit = '{DUCKDB_MEMORY}'")
        return con

    key_fill._db = _db


def legacy_sources() -> dict:
    """The split-level masks of all five tables, after checking that their audit extends bench's base audit."""
    audit = base.read_json(base.bound(LEGACY, LEGACY_SHA))
    baseline_path = DATA / base.AUDIT / "negative_identity_audit.json"
    baseline = base.read_json(base.bound(baseline_path, base.BASE_SHA))
    if audit["extends"] != {"path": str(baseline_path.relative_to(DATA.parent)), "sha256": base.BASE_SHA}:
        raise ValueError("the mined/generated audit does not extend bench's base audit")
    if audit["corrected_splits"] != baseline["corrected_splits"] or any(
            audit["sources"][name] != baseline["sources"][name] for name in BASE_SOURCES):
        raise ValueError("the mined/generated audit's other sources or splits differ from bench's base audit")
    sources = {}
    for name in ALL:
        entry = audit["sources"][name]
        if name in TABLES and entry["table"]["path"] != TABLES[name]:
            raise ValueError(f"{name} masks address {entry['table']['path']}, not main's {TABLES[name]}")
        for field in ("table", "corrected_exclusion_mask"):
            base.bound(DATA.parent / entry[field]["path"], entry[field]["sha256"])
        sources[name] = entry
    return {"sources": sources}


def tables(legacy: dict) -> dict:
    """Each source's table path, relative to the repository root."""
    return {name: entry["table"]["path"] for name, entry in legacy["sources"].items()}


def write_arm(name: str, prepared: Path, stage: Path, published: Path, masks: Path, lists: dict, record: dict) -> dict:
    """The arm's negative-identity manifest with the unscoped vetoes (`lists`, whose masks are staged in `masks`), written
    to `stage` with every file it names, for publication at `published`."""
    binding = base.check_prepared(prepared)
    manifest = base.read_json(prepared / "negative-identity.json")
    (stage / "splits").mkdir(parents=True)

    def copy(source: Path, signed: dict, relative: str) -> dict:
        shutil.copyfile(base.bound(source, signed["sha256"]), stage / relative)
        return base.record(stage / relative, published / relative)

    for split, entry in manifest["corrected_splits"].items():
        manifest["corrected_splits"][split] = copy(Path(entry["path"]), entry, f"splits/{split}")
    if set(manifest["sources"]) != set(BASE_SOURCES):
        raise ValueError(f"arm {name} masks {sorted(manifest['sources'])}, not bench's {sorted(BASE_SOURCES)}")
    for source in ALL:
        unscoped = lists["sources"][source]
        entry = manifest["sources"].get(source, {"rows": unscoped["rows"], "table": unscoped["table"]})
        if (entry["rows"], entry["table"]) != (unscoped["rows"], unscoped["table"]):
            raise ValueError(f"arm {name}'s {source} mask addresses another table")
        for field, kind in (("corrected_exclusion_mask", "train"), ("selection_exclusion_mask", "selection")):
            mask = np.load(masks / f"{source}-{kind}.npy")
            if field in entry:  # bench's scoped mask for the arm's splits: keep everything it excludes
                mask |= np.load(base.bound(Path(entry[field]["path"]), entry[field]["sha256"]))
            np.save(stage / f"{source}-{kind}.npy", mask)
            entry[field] = base.record(stage / f"{source}-{kind}.npy", published / f"{source}-{kind}.npy")
            entry[f"{kind}_excluded"] = int(mask.sum())
        manifest["sources"][source] = entry
    manifest["lists_extension"] = record | {"arm": name, "prepared": receipt.file_digest(prepared / "manifest.json"),
                                            "prepared_path": str(prepared), "run": binding["run"]}
    receipt.write(stage / "negative-identity.json", manifest)
    return {"manifest": receipt.file_digest(stage / "negative-identity.json"),
            "negative_exclusions": str(published / "negative-identity.json"), "splits": str(published / "splits")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--population", choices=tuple(POPULATIONS), required=True)
    phase = p.add_mutually_exclusive_group(required=True)
    phase.add_argument("--emit", type=Path, metavar="DIR", help="write the missing drawings and targets, then stop")
    phase.add_argument("--keys", type=Path, metavar="DIR", help="build the masks with list_keys.py's answers in DIR")
    phase.add_argument("--extend", type=Path, metavar="BUILT", help="write --arm manifests from BUILT's masks")
    p.add_argument("--out", type=Path)
    p.add_argument("--arm", action="append", default=[], metavar="NAME=PREPARED=DEST")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    a = p.parse_args()
    import casmi
    from scripts.inverse2.refit.refit_rank_data import CandidateGuard

    if Path(casmi.__file__).resolve().parents[1] != TOOL_SRC:
        raise ValueError(f"run with PYTHONPATH={TOOL_SRC} first")
    if a.keys is not None and (a.out is None or not a.arm):
        p.error("--keys builds masks: give --out and at least one --arm")
    if a.emit is not None:
        emit(a)
        return
    if a.extend is not None:
        if not a.arm or a.out is not None:
            p.error("--extend writes --arm manifests beside BUILT; give no --out")
        extend(a)
        return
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
            keys, heavy, external, owners, scans, _ = POPULATIONS[a.population](DATA)
            gate, legacy = {}, legacy_sources()
            gate_keys("keys", a.keys.resolve(), DATA, keys, tables(legacy), gate)
            base.SOURCES = ALL  # negative_masks and scaffold_veto iterate the module's source names
            roomier_db()
            # No ordinary_formulas or selection_owners: every row of every table is in scope.
            lists = base.negative_masks(DATA, masks, out / "masks", legacy, keys, heavy, external,
                                        a.workers, scaffold_guard=CandidateGuard.read(DATA))
        record = {"bench_commit": BENCH_COMMIT, "builder": receipt.file_digest(Path(__file__)),
                  "bench_builder": receipt.file_digest(Path(base.__file__)), "legacy_audit": base.record(LEGACY),
                  "protected_keys": keys.len(), "population": a.population, "key_gate": gate,
                  "owner_scope": "all rows", "usage": meter.report(),
                  **{k: v for k, v in lists.items() if k != "sources"},
                  "sources": {name: {k: v for k, v in entry.items() if k in ("rows", "composition_candidates",
                                                                               "selection_veto", "training_veto")}
                              for name, entry in lists["sources"].items()}}
        arms_written = {name: write_arm(name, prepared, Path(scratch) / name, dest, masks, lists, record)
                        for name, (prepared, dest) in arms.items()}
        receipt.write(stage / "manifest.json", record | {"arms": arms_written, "files": {
            str(path.relative_to(stage)): receipt.file_digest(path) for path in sorted(stage.rglob("*")) if path.is_file()}})
        stage.rename(out)
        for name, (_, dest) in arms.items():
            (Path(scratch) / name).rename(dest)
    print(json.dumps(record, indent=2))


def extend(a) -> None:
    """Write `a.arm`'s manifests from the masks of the finished build `a.extend` (module docstring)."""
    built = a.extend.resolve()
    record = base.read_json(built / "manifest.json")
    if record["population"] != a.population:
        raise ValueError(f"{built} vetoes the {record['population']} population, not {a.population}")
    if record["owner_scope"] != "all rows":
        raise ValueError(f"{built}'s vetoes are scoped ({record['owner_scope']}); they hold only for its own arms")
    masks = built / "masks"
    for name, signed in record["files"].items():
        if name.startswith("masks/"):
            base.bound(built / name, signed["sha256"])
    legacy = legacy_sources()
    lists = {"sources": {source: {"rows": record["sources"][source]["rows"],
                                  "table": legacy["sources"][source]["table"]} for source in ALL}}
    arms = {name: (Path(prepared).resolve(), Path(dest).resolve())
            for name, prepared, dest in (item.split("=", 2) for item in a.arm)}
    for name, (_, dest) in arms.items():
        if name in record["arms"]:
            raise ValueError(f"{built} already has an arm {name}")
        if dest.exists():
            raise FileExistsError(dest)
        if dest.parent != built.parent:
            raise ValueError(f"{dest} must sit beside {built}, where the outputs are staged")
    shared = {k: v for k, v in record.items() if k not in ("arms", "files")} | {
        "extended_by": receipt.file_digest(Path(__file__)), "extends": receipt.file_digest(built / "manifest.json"),
        "extends_path": str(built)}
    with tempfile.TemporaryDirectory(prefix=f".{built.name}-extend-", dir=built.parent) as scratch:
        written = {name: write_arm(name, prepared, Path(scratch) / name, dest, masks, lists, shared)
                   for name, (prepared, dest) in arms.items()}
        for name, (_, dest) in arms.items():
            (Path(scratch) / name).rename(dest)
    print(json.dumps(written, indent=2))


def emit(a) -> None:
    """Run negative_masks up to its in-process keying, writing what it would key (`gate_keys`)."""
    from scripts.inverse2.refit.refit_rank_data import CandidateGuard

    directory = a.emit.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    record = {"population": a.population, "builder": receipt.file_digest(Path(__file__))}
    keys, heavy, external, _, _, _ = POPULATIONS[a.population](DATA)
    legacy = legacy_sources()
    gate_keys("emit", directory, DATA, keys, tables(legacy), record)
    base.SOURCES = ALL
    with tempfile.TemporaryDirectory(prefix=".emit-", dir=directory) as scratch:
        try:
            base.negative_masks(DATA, Path(scratch), Path(scratch), legacy, keys, heavy, external,
                                a.workers, scaffold_guard=CandidateGuard.read(DATA))
        except Emitted:
            pass
        else:
            raise RuntimeError("negative_masks keyed nothing in-process; nothing to emit")
    receipt.write(directory / "emit.json", record | {
        "files": {name: receipt.file_digest(directory / name) for name in ("missing.parquet", "targets.parquet")}})
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
