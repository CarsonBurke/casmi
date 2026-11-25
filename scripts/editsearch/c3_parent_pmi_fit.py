"""Project the measured-only writer fit complement for clean C3 parent PMI."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.aligned.pack import ROLE_TRAIN
from casmi.aligned.retriever_fit import PACK_ARRAYS, PURPOSE, seal_release
from casmi.data.mirrors import groups
from casmi.omni.startup import file_identity
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_mixed_pack import FORMAT as RECIPIENT_FORMAT
from scripts.editsearch.c3_mixed_pack import LIB_META, copy_guard
from scripts.editsearch.c3_preference_pack import ATLAS, c3_key_scan_inputs, read_admission


def owner_copy_components(owners: np.ndarray, copies: np.ndarray) -> np.ndarray:
    """Close both exact acquisition copies and all acquisitions of each physical owner."""
    n = len(owners)
    if copies.shape != (n,) or (copies < 0).any() or (copies >= n).any():
        raise ValueError("copy roots do not address the registered owner rows")
    _, first, inv = np.unique(owners, return_index=True, return_inverse=True)
    rows = np.arange(n, dtype=np.int32)
    link = first[inv].astype(np.int32, copy=False)
    additional = rows != link
    edges = rows != copies
    return groups(n, np.r_[rows[additional], rows[edges]], np.r_[link[additional], copies[edges]])


def project_roles(roles, pack_owners, pack_specs, physical_owners, allowed_scans, blocked_owners):
    if ((pack_owners < 0).any() or (pack_owners >= len(blocked_owners)).any()
            or (pack_specs < 0).any() or (pack_specs >= len(physical_owners)).any()
            or len(pack_specs) != len(roles)):
        raise ValueError("writer-relative and corpus scan coordinates disagree")
    return ((roles & ROLE_TRAIN) != 0) & allowed_scans[pack_specs] & ~blocked_owners[pack_owners]


def stage(data: Path, pack: Path, c3: Path, recipients: Path, out: Path) -> dict:
    parent = recipients / "meta.json"
    approved = read_json(parent)
    guard_path = pack / "fit_guard.json"
    guard = read_json(guard_path)
    c3_inputs = c3_key_scan_inputs(c3)
    expected = approved["inputs"]
    if (approved["format"] != RECIPIENT_FORMAT or expected["c3"] != receipt.file_digest(c3)
            or expected["fit_guard"] != receipt.file_digest(guard_path)):
        raise ValueError("recipient tape does not bind this C3 universe and native guarded pack")
    q = pl.read_parquet(require_digest(recipients / "queries.parquet", approved["outputs"]["queries.parquet"]))
    joint, rag, veto, valid, denied, _, admission = read_admission(data, c3, c3_inputs)
    copies, veto_roots, closure = copy_guard(data, c3)
    if closure != expected["copy_closure"]:
        raise ValueError("recipient tape used a different full physical copy closure")
    source = require_digest(data / LIB_META, rag["stores"]["reference_store"]["files"]["meta.parquet"])
    library = pl.read_parquet(source, columns=["mol_id"])["mol_id"].to_numpy()
    atlas_path = require_digest(data / ATLAS, joint["inputs"][str(ATLAS)])
    atlas = pl.read_parquet(atlas_path, columns=["mol_id", "metric_key"])
    recipient_keys = q["metric_key"].unique()
    blocked = pl.concat([veto, recipient_keys]).unique()
    bad_owners = np.union1d(denied, atlas.filter(pl.col("metric_key").is_in(blocked.implode()))["mol_id"])
    bad_owners = np.union1d(bad_owners, q["mol_id"].to_numpy())
    components = owner_copy_components(library, copies)
    phys_denied = np.isin(copies, veto_roots, kind="table") | np.isin(library, bad_owners, kind="table")
    q_scans = q["spectra"].explode(empty_as_null=False).to_numpy()
    if (q_scans < 0).any() or (q_scans >= len(library)).any():
        raise ValueError("recipient scans point outside the signed library")
    phys_denied[q_scans] = True
    held_components = np.unique(components[phys_denied])
    allow = np.zeros(len(library), dtype=bool)
    allow[valid] = ~np.isin(components[valid], held_components, kind="table")

    roles = np.load(require_digest(pack / "s_role.npy", guard["overlays"]["s_role.npy"]), mmap_mode="r")
    molecules = pl.read_parquet(require_digest(pack / "molecules.parquet", guard["overlays"]["molecules.parquet"]))
    spectrum_path = require_digest(pack / "spectra.parquet", expected["pack_spectra"])
    scan = pl.read_parquet(spectrum_path, columns=["spec_id", "mol"])
    scan_owners = scan["mol"].to_numpy()
    declared = np.load(pack / "s_mol.npy", mmap_mode="r")
    scans = scan["spec_id"].to_numpy()
    if (not np.array_equal(scan_owners, declared) or (scan_owners < 0).any() or (scan_owners >= len(molecules)).any()
            or (scans < 0).any() or (scans >= len(library)).any()
            or not np.array_equal(molecules["mol_id"].to_numpy()[scan_owners], library[scans])):
        raise ValueError("writer scans do not resolve to the registered physical owner")
    metric = (molecules.with_row_index("ordinal").select("ordinal", "mol_id", "key", "train")
              .join(atlas, on="mol_id", how="left", validate="m:1", maintain_order="left"))
    local_veto = metric.select((~pl.col("train") | pl.col("metric_key").is_null()
                                | pl.col("metric_key").is_in(blocked.implode()) | pl.col("key").is_in(blocked.implode()))
                               .alias("veto"))["veto"].to_numpy()
    spells = np.diff(np.load(pack / "m_sp.npy", mmap_mode="r"))
    local_veto = local_veto | (spells <= 0)
    train = project_roles(roles, scan_owners, scans, library, allow, local_veto)
    fit_mols = np.zeros(len(molecules), bool)
    fit_mols[scan_owners[train]] = True
    if not train.any() or np.intersect1d(components[scans[train]], held_components).size:
        raise ValueError("recipient-complement projection could not certify a measured fit")
    counts = {
        "recipients": len(q), "recipient_owner_keys": len(recipient_keys), "recipient_physical_scans": len(q_scans),
        "physical_library_scans": len(library), "owner_copy_components_vetoed": len(held_components),
        "train_scans": int(train.sum()), "train_owners": int(fit_mols.sum()),
        "removed_base_train_scans": int(((roles & ROLE_TRAIN) > 0).sum() - train.sum()),
        "removed_base_train_owners": int(molecules["train"].sum() - fit_mols.sum()),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        identities = {name: file_identity(pack / name) for name in PACK_ARRAYS}
        for name in PACK_ARRAYS:
            (dest / name).symlink_to((pack / name).resolve(strict=True))
        np.save(dest / "s_role.npy", train.astype(np.uint8) * ROLE_TRAIN, allow_pickle=False)
        molecules.with_columns(train=pl.Series(fit_mols)).write_parquet(dest / "molecules.parquet")
        pl.read_parquet(require_digest(pack / "queries.parquet", guard["overlays"]["queries.parquet"]), n_rows=0).write_parquet(
            dest / "queries.parquet")
        # The formula-only stream draws the same measured owners in Batches.
        for name, values in {
            "prior_off": np.zeros(1, np.int64), "prior_tok": np.empty(0, np.uint8), "prior_np": np.empty(0, bool),
            "prior_formula": np.empty((0, np.load(pack / "m_formula.npy", mmap_mode="r").shape[1]), np.int16),
            "prior_held": np.empty(0, bool),
        }.items():
            np.save(dest / f"{name}.npy", values, allow_pickle=False)
        overlays = {p.name: receipt.file_digest(p) for p in dest.iterdir() if not p.is_symlink()}
        proof = receipt.receipt({"fit_recipients": parent, "base_guard": guard_path, "c3": c3,
                                 "library": source, "atlas": atlas_path},
                                {"role": PURPOSE, "no_synthetic": True, "measured_formula_only": True,
                                 "fixed_final": True})
        proof.update(format=1, purpose=PURPOSE, inputs=proof["inputs"] | admission | {"copy_closure": closure},
                     overlays=overlays, physical_arrays=identities, counts=counts)
        fingerprint = sha256()
        for name, binding in sorted(overlays.items()):
            fingerprint.update(name.encode())
            fingerprint.update(binding["sha256"].encode())
        fingerprint.update(proof["inputs"]["fit_recipients"]["sha256"].encode())
        fingerprint.update(closure["v3_proof"]["sha256"].encode())
        proof["cohort_sha256"] = fingerprint.hexdigest()
        receipt.write(dest / "fit_guard.json", proof)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="phase")
    prep = sub.add_parser("prepare")
    for name in ("data", "pack", "c3", "recipients", "out"):
        prep.add_argument(f"--{name}", required=True, type=Path)
    seal = sub.add_parser("seal")
    for name in ("pack", "run", "out"):
        seal.add_argument(f"--{name}", required=True, type=Path)
    a = parser.parse_args()
    if a.phase == "prepare":
        with usage.Scope() as used:
            print(stage(a.data.resolve(), a.pack.resolve(), a.c3.resolve(), a.recipients.resolve(), a.out.resolve()), flush=True)
        receipt.write(a.out / "usage.json", used.report())
    else:
        seal_release(a.pack, a.run, a.out)


if __name__ == "__main__":
    main()
