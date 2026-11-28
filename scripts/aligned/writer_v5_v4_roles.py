"""Rebind Writer V5 targets, templates, prior rows and selection to signed V4 roles."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
from pyarrow import parquet

from casmi import receipt, usage
from casmi.aligned.pack import ROLE_S1, ROLE_TRAIN, WriterPack, key_ids
from casmi.chem import MetricKeys

SOURCE = Path("data/tmp/writer_analog_20261124/wpack2_p128_guarded")
V4 = Path("data/tmp/omni_np_v4_20261125/corpus")
AUDIT = Path("data/tmp/path_ion_full_20261126/audit.json")
AUDIT_SHA = "d8a259944a2681eb9e31eeb9c765c6a9b9378c0b899af7db8b6521b45db3f7ec"
CORPUS_META = Path("data/corpus/spectra_store/meta.parquet")
NORMALIZED = Path("data/tmp/v13/execution_root_v4/arrays/keys.npy")
NORMALIZED_SHA = "922013dfab43244ee496981ccf9b7ff488ae5416b7b8d5bbe5276db9aae628cc"
PRIOR = Path("data/denovo/corpus/corpus.parquet")
PRIOR_SHA = "5d85231e82859be88a2c398ee18ef3d56709c083029688b4437c5673b6bab2db"
OUTER = Path("data/tmp/codex_fwd_v45_hybrid_dag_20261127/held-report/query_rr.parquet")
PANELS = {"w1": 2750, "h1-k128": 154, "np500-k128": 500}
FORMAT = "casmi-writer-v5-v4-roles-v1"
OVERLAYS = ("s_role.npy", "prior_held.npy", "molecules.parquet", "queries.parquet")


def _bind(path: Path, expected) -> dict:
    observed = receipt.file_digest(path)
    if (observed["sha256"] != expected if isinstance(expected, str) else observed != expected):
        raise ValueError(f"{path} differs from its signed source")
    return observed


def _calibration_key(key: str) -> bool:
    """Match the repository's SpecWorld V4 held key partition."""
    digest = hashlib.blake2s(key.encode("ascii"), digest_size=4, person=b"specgen1").digest()
    return int.from_bytes(digest, "little") % 64 == 0


def _set_mask(values, block):
    """Membership with bounded work on sorted fixed-width keys and scan ordinals."""
    bad = np.unique(block)
    if not len(bad):
        return np.zeros(len(values), dtype=bool)
    index = np.searchsorted(bad, values)
    return bad[np.minimum(index, len(bad) - 1)] == values


def _key_vector(values: pl.Series) -> np.ndarray:
    if values.null_count() or not values.str.contains(r"^[A-Z]{14}$").all():
        raise ValueError("expected defined 14-letter normalized metric keys")
    return values.to_numpy().astype("S14")


def _normalized_prior(out, inputs):
    inputs[PRIOR] = _bind(PRIOR, PRIOR_SHA)
    if NORMALIZED.is_file():
        inputs[NORMALIZED] = _bind(NORMALIZED, NORMALIZED_SHA)
        corpus_mask = ~pl.read_parquet(PRIOR, columns=["excluded"])["excluded"].to_numpy()
        normalized = np.load(NORMALIZED, mmap_mode="r", allow_pickle=False)
        if normalized.dtype != np.dtype("S14") or normalized.shape != corpus_mask.shape:
            raise ValueError("frozen normalized keys no longer address the physical prior")
        return normalized[corpus_mask], {"source": "frozen normalized prior", "missing": 0}
    store = MetricKeys()
    index = store.generation()
    values = np.lib.format.open_memmap(out / "normalized_prior.npy", mode="w+", dtype="S14", shape=(8_378_423,))
    used = 0
    with parquet.ParquetFile(PRIOR) as source:
        for batch in source.iter_batches(batch_size=1 << 20, columns=["smiles", "excluded"]):
            smiles = pl.from_arrow(batch).filter(~pl.col("excluded"))["smiles"]
            known = store.held(smiles)
            hits = (smiles.to_frame().join(known, on="smiles", how="left", maintain_order="left")["key"]
                    .fill_null(b"").to_numpy().astype("S14"))
            values[used:used + len(hits)] = hits
            used += len(hits)
    if used != len(values) or store.generation() != index:
        raise ValueError("prior row population or metric cache generation changed")
    values.flush()
    coverage = {"source": "shared normalized key store", "generation": index, "missing": int((values == b"").sum())}
    return values, coverage


def _veto_prior(pack, forbidden, normalized):
    """Exclude keys in both the original as-drawn and frozen normalized identities."""
    added = pl.read_parquet(pack.path / "prior_added.parquet", columns=["key"])["key"]
    prior_key = np.load(pack.path / "prior_key.npy", mmap_mode="r", allow_pickle=False)
    if (len(normalized) != pack.build["prior"]["corpus_rows"]
            or len(prior_key) != len(normalized) + len(added)
            or len(prior_key) != len(pack.prior_held)
            or not np.array_equal(prior_key[-len(added):], key_ids(added))):
        raise ValueError("normalized keys and WriterPack prior use different row addresses")
    keys = np.r_[normalized, _key_vector(added)]
    bad_drawn = key_ids(pl.Series([key.decode("ascii") for key in np.unique(forbidden)]))
    veto = np.array(pack.prior_held, copy=True)
    for lo in range(0, len(veto), 1 << 18):
        sl = slice(lo, lo + (1 << 18))
        veto[sl] |= (keys[sl] == b"") | _set_mask(keys[sl], forbidden) | _set_mask(prior_key[sl], bad_drawn)
    return veto


def _roles(source, inputs, out):
    native = WriterPack(source)
    if native.guard is None or native.build["sample"] or native.build["prior"]["held_out_by_metric_key"]:
        raise ValueError("expected the original complete guarded writer pack and exact prior ordering")
    audit = json.loads(AUDIT.read_text())
    fit = audit["fit_binding"]
    if any(audit["overlap"].values()) or fit["inventory_owners"] != 240_400 or fit["inventory_scans"] != 1_601_698:
        raise ValueError("V4 audit has an overlap or changed fitted roles")
    inputs[AUDIT] = _bind(AUDIT, AUDIT_SHA)
    manifest_path = V4 / "manifest.json"
    inputs[manifest_path] = _bind(manifest_path, fit["corpus"])
    manifest = json.loads(manifest_path.read_text())

    def v4file(name):
        path = V4 / name
        inputs[path] = _bind(path, manifest["outputs"][name])
        return path

    blocked = pl.read_parquet(v4file("blocked-keys.parquet"))["metric_key"]
    blocked_owners = np.load(v4file("blocked-owners.npy"), allow_pickle=False)
    blocked_scans = np.load(v4file("blocked-copy-scans.npy"), allow_pickle=False)
    truth_rows = (pl.scan_parquet(OUTER).filter(pl.col("panel").is_in(list(PANELS)))
                  .select("panel", "qid", "truth_key").unique().collect())
    panel_counts = {}
    for name, count in PANELS.items():
        truth = truth_rows.filter(panel=name)
        if truth.height != count or truth["qid"].n_unique() != count or truth["truth_key"].n_unique() != count:
            raise ValueError(f"outer truth roster changed: {name}")
        if not _set_mask(_key_vector(truth["truth_key"]), _key_vector(blocked)).all():
            raise ValueError(f"signed V4 keys miss the original outer embargo: {name}")
        panel_counts[name] = count
    inputs[OUTER] = receipt.file_digest(OUTER)

    keys_path = next(Path(p) for p in audit["inputs"] if p.endswith("/corrected_corpus_metric_keys.parquet"))
    inputs[keys_path] = _bind(keys_path, audit["inputs"][str(keys_path)])
    inputs[CORPUS_META] = _bind(CORPUS_META, audit["inputs"][str(CORPUS_META)])
    raw = pl.read_parquet(CORPUS_META, columns=["mol_id", "lib"])
    members_path = v4file("members.parquet")
    _bind(members_path, fit["members"])
    members = (pl.read_parquet(members_path, columns=["mol_id", "spectra"])
               .filter(pl.col("spectra").list.len() > 0)
               .join(pl.read_parquet(keys_path, columns=["mol_id", "metric_key"]), on="mol_id", how="left",
                     validate="1:1"))
    member_keys = _key_vector(members["metric_key"])
    if (members.height != fit["inventory_owners"] or _set_mask(member_keys, _key_vector(blocked)).any()
            or _set_mask(members["mol_id"].to_numpy(), blocked_owners).any()):
        raise ValueError("signed V4 measured targets contain blocked keys or owners")
    is_held = np.array([_calibration_key(k) for k in members["metric_key"].to_list()])
    scan_rows = members.with_columns(held=pl.Series(is_held)).explode("spectra", empty_as_null=False)
    ids = scan_rows["spectra"].to_numpy()
    raw_owners = raw["mol_id"].to_numpy()
    eligible_libs = ~raw["lib"].str.to_lowercase().str.contains(r"nist|pc_sids|unknown").fill_null(True).to_numpy()
    if (len(ids) != fit["inventory_scans"] or len(np.unique(ids)) != len(ids) or ids.min() < 0
            or ids.max() >= raw.height or not np.array_equal(raw_owners[ids], scan_rows["mol_id"].to_numpy())
            or _set_mask(ids, blocked_scans).any() or not eligible_libs[ids].all()):
        raise ValueError("signed V4 measured roles contain a blocked or mismatched acquisition")
    roots = np.full(raw.height, -1, dtype=np.int64)
    with np.load(v4file("copy-components.npz"), allow_pickle=False) as cc:
        if not np.array_equal(np.sort(ids), np.sort(cc["scan"])):
            raise ValueError("V4 copy graph addresses another scan inventory")
        roots[cc["scan"]] = cc["root"]
    if (roots[ids] < 0).any():
        raise ValueError("missing V4 copy groups")

    held_ids = ids[scan_rows["held"].to_numpy()]
    held_roots = np.unique(roots[held_ids])
    copy_owner = raw_owners[ids[_set_mask(roots[ids], held_roots)]]
    explicit_owner = np.union1d(blocked_owners, copy_owner)
    forbidden = np.unique(np.r_[_key_vector(blocked), member_keys[is_held],
                                member_keys[_set_mask(members["mol_id"].to_numpy(), copy_owner)]])
    donor_ids = pl.read_parquet(v4file("donor-members.parquet"), columns=["spectra"])["spectra"]
    donor_ids = donor_ids.explode(empty_as_null=False).to_numpy()
    if _set_mask(donor_ids, blocked_scans).any() or not _set_mask(donor_ids, ids).all():
        raise ValueError("V4 donor role leaves signed allowed scans")

    pack_spectra_path = source / "spectra.parquet"
    inputs[pack_spectra_path] = receipt.file_digest(pack_spectra_path)
    sp = pl.read_parquet(pack_spectra_path, columns=["spec_id", "mol"])
    sp_ids = sp["spec_id"].to_numpy()
    pack_mol = np.asarray(native.s_mol)
    corpus_owner = native.molecules["mol_id"].to_numpy()
    mol_keys = _key_vector(native.molecules["key"])
    same_key = np.zeros(len(corpus_owner), dtype=bool)
    owner_keys = members.select("mol_id", "metric_key")
    joined = (native.molecules.select(pl.col("mol_id").cast(pl.Int64), "key")
              .with_row_index("pack_owner").join(owner_keys, on="mol_id", how="left", validate="1:1"))
    same_key[joined["pack_owner"].to_numpy()] = (joined["key"] == joined["metric_key"]).fill_null(False).to_numpy()
    if (sp_ids.min() < 0 or sp_ids.max() >= raw.height or not np.array_equal(sp["mol"].to_numpy(), pack_mol)
            or not np.array_equal(raw_owners[sp_ids], corpus_owner[pack_mol])):
        raise ValueError("writer pack rows no longer address the same raw corpus")
    legacy = (np.asarray(native.s_role) & ROLE_TRAIN) > 0
    spellings = native.molecules["spellings"].to_numpy() > 0
    canon = native.molecules["canonical"].to_numpy()
    keep = spellings & same_key & ~_set_mask(mol_keys, forbidden) & ~_set_mask(corpus_owner, explicit_owner)
    train_mask = legacy & keep[pack_mol] & _set_mask(sp_ids, ids)
    train_owners = np.bincount(pack_mol[train_mask], minlength=len(corpus_owner)) > 0
    if (train_owners & ~native.molecules["train"].to_numpy()).any():
        raise ValueError("new fit uses a historically rejected owner")
    dev_mask = same_key[pack_mol] & canon[pack_mol] & _set_mask(sp_ids, held_ids) & ~_set_mask(mol_keys, _key_vector(blocked))[pack_mol]
    if _set_mask(roots[sp_ids[train_mask]], roots[sp_ids[dev_mask]]).any():
        raise ValueError("internal selection and fit share a physical copy group")
    eligible_donors = train_mask & _set_mask(sp_ids, donor_ids)

    roles = np.zeros(len(sp_ids), dtype=np.uint8)
    roles[train_mask] = ROLE_TRAIN
    roles[dev_mask] = ROLE_S1
    molecules = native.molecules.with_columns(train=pl.Series(train_owners))
    dev = (pl.DataFrame({"pack_row": np.flatnonzero(dev_mask), "mol": pack_mol[dev_mask].astype(np.int64)})
           .join(molecules.select("mol_id", "e180").with_row_index("mol").with_columns(pl.col("mol").cast(pl.Int64)),
                 on="mol", how="inner", validate="m:1")
           .group_by("mol", "mol_id", "e180").agg(pl.col("pack_row").cast(pl.Int64).sort().alias("spectra"))
           .sort("mol_id")
           .select(set=pl.lit("s1"), qid=pl.col("mol_id").cast(pl.Int64), mol_id=pl.col("mol_id").cast(pl.Int64),
                   pool=pl.when("e180").then(pl.lit("e180")).otherwise(pl.lit("other")), cls=pl.lit(""),
                   spectra=pl.col("spectra"), mol=pl.col("mol")))
    if not (dev.height and train_mask.any() and eligible_donors.any()):
        raise ValueError("the V4 intersection left fit, selection or donor roles empty")
    queries = pl.concat([dev, dev.with_columns(set=pl.lit("eval"))])
    normalized, normalized_source = _normalized_prior(out, inputs)
    prior_held = _veto_prior(native, forbidden, normalized)
    counts = {
        "signed_v4_owners": members.height, "signed_v4_scans": len(ids),
        "fit_owners": int(train_owners.sum()), "fit_scans": int(train_mask.sum()),
        "donor_owners": int(np.unique(pack_mol[eligible_donors]).size), "donor_scans": int(eligible_donors.sum()),
        "held_owners": dev.height, "held_scans": int(dev_mask.sum()), "held_candidates": int(is_held.sum()),
        "held_copy_excluded_nonheld_owners": int(len(np.setdiff1d(copy_owner, members["mol_id"].to_numpy()[is_held]))),
        "excluded_prior_rows": int(prior_held.sum()), "new_excluded_prior_rows": int((prior_held & ~native.prior_held).sum()),
        "normalized_prior": normalized_source,
        "outer_keys": panel_counts,
    }
    return native, roles, molecules, queries, prior_held, roots[sp_ids], eligible_donors, forbidden, counts


def build(out: Path, source: Path, scope) -> dict:
    source = source.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pack = out / "pack"
    pack.mkdir()
    inputs = {source / "fit_guard.json": receipt.file_digest(source / "fit_guard.json")}
    native, roles, mols, queries, veto, roots, donors, forbidden, counts = _roles(source, inputs, out)
    for path in source.iterdir():
        if path.is_file() and path.name not in {*OVERLAYS, "fit_guard.json"}:
            (pack / path.name).symlink_to(path.resolve())
    np.save(pack / "s_role.npy", roles)
    np.save(pack / "prior_held.npy", veto)
    mols.write_parquet(pack / "molecules.parquet")
    queries.write_parquet(pack / "queries.parquet")
    np.save(out / "copy_roots.npy", roots)
    np.save(out / "donor_rows.npy", np.flatnonzero(donors).astype(np.int32))
    np.save(out / "forbidden_keys.npy", forbidden)
    overlays = {name: receipt.file_digest(pack / name) for name in OVERLAYS}
    content = sorted(d["sha256"] for d in [*inputs.values(), *overlays.values()])
    guard = {
        "format": 1, "cohort_sha256": hashlib.sha256("\n".join(content).encode()).hexdigest(),
        "purpose": FORMAT, "selection": None,
        "inputs": {"v4_corpus": inputs[V4 / "manifest.json"], "parent_pack": native.guard["cohort_sha256"]},
        "counts": counts, "overlays": overlays,
    }
    receipt.write(pack / "fit_guard.json", guard)
    output_files = ["pack/fit_guard.json", "copy_roots.npy", "donor_rows.npy", "forbidden_keys.npy"]
    if (out / "normalized_prior.npy").is_file():
        output_files.append("normalized_prior.npy")
    stamp = {
        "format": FORMAT, "zero_exposure": True, "counts": counts, "cohort_sha256": guard["cohort_sha256"],
        "inputs": {str(k): v for k, v in inputs.items()}, "scope": scope.report(),
        "spectra": inputs[source / "spectra.parquet"],
        "pack": {n: receipt.file_identity(pack / n) for n in sorted(p.name for p in pack.iterdir()) if n not in OVERLAYS},
        "outputs": {name: receipt.file_digest(out / name) for name in output_files},
    }
    receipt.write(out / "roles.json", stamp)
    open_roles(out)
    return stamp


def open_roles(out: Path) -> dict:
    """Verify the writer custody and input address before training, synthesis or inference."""
    out = Path(out)
    roles = json.loads((out / "roles.json").read_text())
    if roles["format"] != FORMAT or roles["zero_exposure"] is not True:
        raise ValueError("expected the clean Writer V5 role pack")
    for name, proof in roles["outputs"].items():
        _bind(out / name, proof)
    pack = out / "pack"
    guard = json.loads((pack / "fit_guard.json").read_text())
    if guard["cohort_sha256"] != roles["cohort_sha256"] or guard.get("purpose") != FORMAT:
        raise ValueError("writer pack guard does not share the V4 census")
    for name, proof in (guard["overlays"] | {"spectra.parquet": roles["spectra"]}).items():
        _bind(pack / name, proof)
    for name, identity in roles["pack"].items():
        if receipt.file_identity(pack / name) != identity:
            raise ValueError(f"writer immutable input changed: {name}")
    return roles


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not os.getenv("MLQ_JOB_ID"):
        ap.error("run the role pack through cpujob")
    with usage.Scope(whole=True) as scope:
        print(json.dumps(build(args.out, args.source, scope)["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
