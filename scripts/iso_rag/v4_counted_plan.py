"""Rebatch signed Omni V4 units into the exact native Stage 3 training plan."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.checkpoint import save_atomic
from casmi.e2s.ktrain import keys_of
from casmi.isoformer.data import fit_unit_batches
from casmi.isoformer.model import IsoFormerConfig
from casmi.isoformer.stage3 import stage3_binding
from casmi.isoformer.stage3_data import load_stage3_splits, save_stage3_plan
from casmi.isoformer.train import _load_or_pack_plan, _plan_binding
from casmi.isoformer.train_s3 import Stage3TrainConfig, _joint_fit_binding, _make_s2_train_cfg, _s3_geometry
from casmi.omni import data as odata, startup
from casmi.omni.train import training_lists
from scripts.iso_rag.flash_sidecars import check_prefix
from scripts.iso_rag.v4_fit_projection import fit_projection, verify_projected_presence
from scripts.iso_rag.v4_preflight import NATIVE, V4, open_sidecar, read, v4_splits, verified
from scripts.iso_unfreeze.donor_plan import _edge_identity, _geometry, _missing
from scripts.omni_np.assemble import recipe
from scripts.omni_np.fitrows import CORPUS_KEYS
from scripts.omni_np.v4_plan_audit import JOINT_OVERLAP

FLASH = Path("tmp/iso_rag_20261125/v4-flash-sidecars")
BACKBONE = Path("runs/omni/omni-np/v4-joint/ema_15528.pt")


def remap_units(us: odata.UnitStream, source: odata.Lists, target: odata.Lists, groups) -> odata.UnitStream:
    """Preserve every acquisition and candidate role when split-relative column offsets change."""
    group = np.repeat(us.group, us.n)
    local = us.col - source.g_off[group]
    col = target.g_off[group] + local
    if (local < 0).any() or (us.col >= source.g_off[group + 1]).any() or (col >= target.g_off[group + 1]).any():
        raise ValueError("a native column falls outside its inherited formula group")
    for field in ("row", "kind", "owner", "key", "near", "logw"):
        if not np.array_equal(getattr(source, field)[us.col], getattr(target, field)[col]):
            raise ValueError(f"the inherited split changed candidate {field}")
    if groups.held[us.member].any() or not np.array_equal(groups.group[us.member], np.repeat(us.group, us.k)):
        raise ValueError("a native unit crosses its formula-group split")
    truth = col[np.repeat(us.c_off[:-1], us.k) + us.truth]
    if ((target.kind[truth] != odata.TRUTH).any()
            or not np.array_equal(target.owner[truth], groups.mol_id[us.member])
            or not np.array_equal(target.row[truth], groups.list_row[us.member])):
        raise ValueError("a native donor label refers to another owner or drawing")
    return replace(us, col=col)


def corrected_roles(us, lists, corrected, mined) -> tuple[pl.Series, pl.DataFrame]:
    """Resolve even the mined keys absent from the packed list vocabulary."""
    cols = np.unique(us.col)
    genuine = cols[lists.kind[cols] == odata.TRUTH]
    negatives = cols[lists.kind[cols] != odata.TRUTH]
    truths = corrected.join(pl.DataFrame({"mol_id": lists.owner[genuine]}).cast({"mol_id": corrected.schema["mol_id"]}),
                            on="mol_id", how="right")
    slots = pl.DataFrame({"group": np.searchsorted(lists.g_off, negatives, side="right") - 1,
                          "row": lists.row[negatives], "column": negatives}
                         ).cast({name: mined.schema[name] for name in ("group", "row")})
    rivals = slots.join(mined, on=["group", "row"], how="left", validate="1:1")
    if truths["key"].null_count() or rivals["key"].null_count():
        raise ValueError("a reused native donor lacks a corrected metric key")
    return truths["key"].unique(), rivals.select("column", "key")


def require_disjoint(fit: pl.Series, val: pl.Series, role: str) -> None:
    if fit.is_in(val.implode()).any():
        raise ValueError(f"the inherited validation truth leaked into {role}")


def exclude_rival_units(us: odata.UnitStream, columns: np.ndarray) -> odata.UnitStream:
    if not len(columns):
        return us
    bad = np.logical_or.reduceat(np.isin(us.col, columns), us.c_off[:-1])
    return us.take(np.flatnonzero(~bad))


def build(data: Path, out: Path) -> dict:
    omni, flash, s3 = (data / path for path in (V4, FLASH, NATIVE))
    groups, selection, mined = omni / "joint/groups", data / "e2s/ksel", omni / "rivals/lists.parquet"
    edges = omni / "joint-coverage/edges.npz"
    audit_path = omni / "joint-plan-audit.json"
    audit = read(audit_path)
    if audit["overlap"] != JOINT_OVERLAP:
        raise ValueError("V4 startup archive has unaudited training roles")
    archive = verified(data.parent / audit["archive_path"], audit["archive"])
    paths = {name: verified(data.parent / name, digest) for name, digest in audit["inputs"].items()}
    copy_scans = paths[str(Path("data") / V4 / "corpus/blocked-copy-scans.npy")]
    corrected = paths[str(Path("data") / CORPUS_KEYS)]
    recipe_path = paths[str(Path("data") / V4 / "joint-donors/recipe.json")]
    joint = verified(omni / "joint/manifest.json", audit["fit_binding"])
    _edge_identity(edges, groups / "packed")

    flash_manifest = read(flash / "manifest.json")
    veto = verified(flash / "blocked-fit-bags.parquet", flash_manifest["fit_exclusions"])
    native, s3_cache = out / "donor-plan.pt", out / "s3-plan.pt"
    cfg = Stage3TrainConfig(groups=str(groups), sel=str(selection), lists_s2_path=str(mined),
                            edges_s2_path=str(edges), plan_s2_cache=str(native), s3_dir=str(s3),
                            fit_exclusions=str(veto), donor_plan_receipt=str(out / "layout.json"),
                            epochs=2, fixed_steps=9576, s2_max_units=2, s3_max_units=4,
                            strict_split=True, library_flash_analog=True, library_donor_readout=True,
                            library_separate_alignments=True, use_cand_ev=False, hits=32)
    checkpoint = data.parent / BACKBONE
    final = checkpoint.with_name("result.json")
    final_result = read(final)
    if (final_result["status"] != "done" or final_result["step"] != 15528
            or final_result["archive"] != audit["archive"]
            or final_result["joint_plan_proof"] != receipt.file_digest(audit_path)):
        raise ValueError("the terminal Omni V4 result uses another native plan")
    backbone = receipt.file_digest(checkpoint)["sha256"]
    cfg = replace(cfg, backbone_ckpt=str(checkpoint), backbone_sha256=backbone)
    s2_cfg = _make_s2_train_cfg(cfg, IsoFormerConfig(), checkpoint)
    split = v4_splits(data)
    _, source_lists = training_lists(replace(recipe(recipe_path), groups=str(groups), sel=str(selection), mined=str(mined)))
    metadata = read(archive)
    archived = startup.load_plan(archive.parent, metadata)
    if archived.rank.matched is None:
        raise ValueError("the native plan does not identify its matched units")
    info = metadata["record"]["info"]["units"]
    if info["fitted_epochs"] != [0, 1]:
        raise ValueError("expected two independent native ordinary epochs")
    boundary = int(archived.rank.ends[info["epoch_steps"] - 1])
    fit_epochs, val = [], None
    for start, end in ((0, boundary), (boundary, len(archived.rank))):
        segment = archived.rank.slice(start, end)
        in_val = np.isin(segment.group, split.val_groups)
        selected = segment.take(np.flatnonzero(~segment.matched & ~in_val))
        fit_epochs.append(remap_units(selected, source_lists, split.lists_train, split.g_train))
        if val is None:
            selected = segment.take(np.flatnonzero(~segment.matched & in_val))
            val = remap_units(selected, source_lists, split.lists_val, split.g_val)
    if not np.array_equal(np.unique(val.group), split.val_groups):
        raise ValueError("the counted development epoch omits an inherited validation group")

    blocked = np.load(copy_scans, mmap_mode="r", allow_pickle=False)
    raw_spectra = data / "corpus/spectra_store"
    keys = pl.read_parquet(corrected, columns=["mol_id", "metric_key"]).rename({"metric_key": "key"})
    negatives = pl.read_parquet(mined, columns=["group", "row", "key"])
    corrected_roles(val, split.lists_val, keys, negatives)
    owner_keys = keys.join(pl.DataFrame({"mol_id": split.g_val.mol_id[~split.g_val.held]})
                           .cast({"mol_id": keys.schema["mol_id"]}), on="mol_id", how="semi")
    bags = pl.read_parquet(s3 / "bags.parquet", columns=["bag_id", "group", "truth_key"])
    s3_val_bags = bags.filter(pl.col("group").is_in(pl.Series(split.val_groups).implode()))
    held_keys = pl.concat([owner_keys["key"], s3_val_bags["truth_key"]]).unique().sort()
    exclusions = []
    for epoch, us in enumerate(fit_epochs):
        truths, rivals = corrected_roles(us, split.lists_train, keys, negatives)
        require_disjoint(truths, held_keys, "S2 fit positives")
        threats = rivals.filter(pl.col("key").is_in(held_keys.implode()))["column"].to_numpy()
        fit_epochs[epoch] = exclude_rival_units(us, threats)
        exclusions.append({"rival_columns": len(threats), "units": len(us) - len(fit_epochs[epoch])})
    s3_fit, s3_val, *_ = load_stage3_splits(
        s3, split.val_groups, max_units=cfg.s3_max_units, require_inherited_val=True,
        extra_selection_keys=owner_keys["key"], blocked_bags=pl.read_parquet(veto, columns=["bag_id"])["bag_id"],
        raw_spectra_store=raw_spectra)
    inherited = s3_val_bags["bag_id"]
    if not pl.Series(s3_val.query_to_bag).is_in(inherited.implode()).all():
        raise ValueError("the strict Stage 3 plan left the inherited formula split")
    if not len(s3_fit.rs.ends) < cfg.fixed_steps <= cfg.epochs * len(s3_fit.rs.ends):
        raise ValueError("the registered optimizer budget must use both native S2 epochs")
    for scans in [*(us.spec for us in fit_epochs), val.spec, s3_fit.rs.i_spec, s3_val.rs.i_spec]:
        if np.isin(scans, blocked).any():
            raise ValueError("a physical scan violates the Omni V4 copy embargo")
    fit_scans = np.unique(np.concatenate([*(us.spec for us in fit_epochs), s3_fit.rs.i_spec]))
    val_scans = np.unique(np.concatenate([val.spec, s3_val.rs.i_spec]))
    if np.intersect1d(fit_scans, val_scans, assume_unique=True).size:
        raise ValueError("the inherited split shares fit and development acquisitions")

    packed_rows = pl.DataFrame({"bag_id": np.repeat(s3_fit.query_to_bag[s3_fit.rs.u_query], np.diff(s3_fit.rs.u_off)),
                                "row": s3_fit.rs.row})
    candidates = pl.read_parquet(s3 / "lists_s3.parquet", columns=["bag_id", "row", "key"])
    realized = candidates.join(packed_rows.cast({k: candidates.schema[k] for k in packed_rows.columns}),
                               on=["bag_id", "row"], how="semi")
    require_disjoint(realized["key"], held_keys, "S3 fit candidates")

    def batch(us, lists):
        packed = fit_unit_batches(us, lists, split.ct, max_units=cfg.s2_max_units,
                                  rank_pairs=s2_cfg.rank_pairs, cands=64, members=6, require_geometry=True)
        pair_keys = odata.unit_keys(us, lists)
        return packed, _geometry(packed, len(packed[2])) | {"pairs": len(pair_keys), "missing_occurrences": 0}

    train, s2_summaries = zip(*(batch(us, split.lists_train) for us in fit_epochs), strict=True)
    val_pack, s2_val_summary = batch(val, split.lists_val)

    with np.load(edges, allow_pickle=False) as counted:
        s2_widest, hits2 = int(counted["widest"]), int(counted["hits"])
    with np.load(s3 / "edges.npz", allow_pickle=False) as counted:
        s3_widest, hits3 = int(counted["widest"]), int(counted["hits"])
        s3_keys = counted["keys"]
    if not max(s2_widest, s3_widest) <= cfg.hits <= min(hits2, hits3):
        raise ValueError("the registered isotope window has no count witness")
    s3_pairs = {}
    for name, stage in (("fit", s3_fit), ("val", s3_val)):
        pairs = np.unique(keys_of(stage.rs.i_mol, stage.rs.i_spec))
        if len(_missing(pairs, s3_keys)):
            raise ValueError(f"strict Stage 3 {name} has an uncounted pair")
        s3_pairs[name] = len(pairs)

    key_path = out / "internal-val-truth-keys.parquet"
    pl.DataFrame({"key": held_keys}).write_parquet(key_path)
    save_atomic({"epochs": cfg.epochs, "binding": _plan_binding(s2_cfg), "val_pack": val_pack,
                 "train_epochs": train}, native)
    save_stage3_plan(s3_cache, s3_fit, s3_val)
    inputs = {"archive": archive, "archive_payload": archive.with_name("plan.npz"), "archive_roles": audit_path,
              "donor_manifest": joint, "members": groups / "members.parquet", "candidates": groups / "cands.parquet",
              "spectra_offsets": groups / "spectra/off.npy", "selection": selection / "s2.parquet", "lists": mined,
              "edge_manifest": edges.with_suffix(".json"), "edges": edges, "blocked_bags": veto,
              "copy_scans": copy_scans, "corrected_keys": corrected, "plan": native, "s3_plan": s3_cache,
              "backbone_checkpoint": checkpoint, "backbone_result": final,
              "raw_peak_offsets": raw_spectra / "peak_off.npy", "internal_val_keys": key_path}
    proof = {"steps": cfg.fixed_steps, "s3_units": cfg.s3_max_units, "donor_missing": 0,
             "donor_widest": s2_widest, "s3_widest": s3_widest, "s3_inputs": stage3_binding(s3, s3 / "edges.npz"),
             "s2_fit": s2_summaries, "s2_val": s2_val_summary, "s3_fit": _s3_geometry(s3_fit),
             "s3_val": _s3_geometry(s3_val), "s3_pairs": s3_pairs,
             "s3_bags": [s3_fit.n_bags, s3_val.n_bags], "s3_batches": [len(s3_fit.rs.ends), len(s3_val.rs.ends)],
             "internal_val_groups": len(split.val_groups), "internal_val_backbone_exposure": True,
             "fit_val_scan_overlap": 0, "fit_internal_val_key_overlap": 0, "v4_blocked_scans_used": 0,
             "fit_s2_veto": exclusions}
    veto_digest = receipt.file_digest(veto)
    layout = out / ".layout-check.json"
    _load_or_pack_plan(split, s2_cfg, require_cached=True)
    cached_fit, cached_val, *_ = load_stage3_splits(s3, split.val_groups, plan=s3_cache, raw_spectra_store=raw_spectra)
    projections = {}
    for width in (4, 25):
        source = flash / f"fit-r{width}"
        sidecar = out / source.name
        signed = flash_manifest["sidecars"][source.name]
        original = verified(source / "manifest.json", signed["manifest"])
        if read(original)["inputs"]["blocked-fit-bags.parquet"] != veto_digest:
            raise ValueError("the fit exclusions differ from the exact Flash sidecar")
        spec = Path(signed["input_spec"])
        projections[source.name] = fit_projection(source, sidecar, spec, held_keys, val_scans)
        opened = open_sidecar(spec, sidecar, flash_analog=True)
        if opened.donor.shape[1] != width or not np.isin(s3_fit.query_to_bag, opened.bag_ids).all():
            raise ValueError("the signed Flash view does not cover the planned fit")
        verify_projected_presence(opened, sidecar / "inherited-donor-veto.parquet")
        inputs[f"fit_r{width}"] = sidecar / "manifest.json"
    check_prefix(out, projections)
    proof["checked_flash_widths"] = [4, 25]
    proof["fit_donor_veto"] = projections
    witness = receipt.receipt(inputs, proof)
    receipt.write(layout, witness)
    for width in (4, 25):
        sidecar = out / f"fit-r{width}"
        arm = replace(cfg, library_sidecar=str(sidecar), donor_plan_receipt=str(layout))
        _joint_fit_binding(arm, cached_fit, cached_val, backbone, veto_digest,
                           receipt.file_digest(sidecar / "manifest.json"), raw_spectra_store=raw_spectra)
    layout.unlink()
    return witness


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".v4-counted-") as scratch:
        stage = Path(scratch) / "fit"
        stage.mkdir()
        with usage.Scope() as scope:
            result = build(args.data.resolve(), stage)
        result["config"]["usage"] = scope.report()
        receipt.write(stage / "layout.json", result)
        stage.rename(out)
    print(json.dumps(result["config"]), flush=True)


if __name__ == "__main__":
    main()
