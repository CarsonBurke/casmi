"""Seal the physical full-corpus positives and measure the archived likelihood dose."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from casmi.omni import startup
from scripts.omni_np.fitrows import CORPUS, CORPUS_KEYS, CORPUS_KEYS_SHA, GROUPS, SCAN_META, bound
from scripts.omni_np.v4_likelihood import corpus_binding, plan_metadata, positive_groups, tape
from scripts.path_ion_fit.guard import ROOT, open_fit, panel_keys
from scripts.path_ion_full.pack import open_epoch

FORMAT = "path-ion-full-audit-v1"
FIT_GUARD = Path("data/tmp/path_ion_fit_20261126/fit-guard.json")
MLE_PROOF = Path("runs/omni/omni-np/v4-mle/likelihood-ancestry.json")
V2_RESULT = Path("runs/forward/path-ion-v2-heavy-slate/result.json")
BASE_GUARD = Path("data/tmp/simdata_20261124/guard-v2/manifest.json")
V4_CORPUS = ROOT / "corpus"
EPOCH = Path("data/tmp/path_ion_full_20261126/epoch")
OVERLAP = {
    "outer_metric_keys", "series_veto_keys", "series_veto_owners", "copy_veto_scans",
    "original_ledger_drawing_mismatch", "raw_packed_owner_mismatch", "invalid_packed_acquisition",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def open_audit(path: Path) -> dict:
    """Reopen an audit only while its canonical inputs and all-zero embargo still hold."""
    saved = read(path)
    fit = saved["fit_binding"]
    if (saved["format"] != FORMAT or Path(saved["corpus"]).resolve() != V4_CORPUS.resolve()
            or set(saved["overlap"]) != OVERLAP or any(saved["overlap"].values())
            or not saved["series_scope"] or saved["held"]["unique_keys"] != 3406
            or saved["inventory"]["unique_scans"] != fit["inventory_scans"]
            or saved["inventory"]["unique_owners"] != fit["inventory_owners"]
            or corpus_binding(Path(saved["corpus"])) != fit):
        raise ValueError("the full PathIon corpus lacks a current zero-exposure audit")
    epoch = saved["epoch"]
    epoch_path = Path(epoch["path"])
    if (epoch["scans"] != fit["inventory_scans"] or epoch["mismatched_physical_pairs"]
            or receipt.file_digest(epoch_path / "manifest.json") != epoch["manifest"]
            or receipt.file_digest(epoch_path / "roster.npy") != epoch["roster"]):
        raise ValueError("the complete physical epoch no longer matches the exposure audit")
    return saved


def physical_metadata(data: Path, scan_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    meta = pl.read_parquet(scan_path, columns=["mol_id", "lib_id", "lib", "adduct"])
    owner = meta["mol_id"].to_numpy()
    structures = pl.read_parquet(data / CORPUS, columns=["mol_id", "mass"])
    if not np.array_equal(structures["mol_id"].to_numpy(), np.arange(len(structures))):
        raise ValueError("neutral masses do not index physical corpus owners")
    mass = structures["mass"].to_numpy()[owner]
    if not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("the physical spectra refer to invalid neutral masses")
    e180 = (meta["lib"] == "enveda-180").to_numpy()
    sodium = (meta["adduct"] == "[M+Na]+").fill_null(False).to_numpy()
    chloride = (meta["adduct"] == "[M+Cl]-").fill_null(False).to_numpy()
    heavy = mass >= 550
    return owner, meta["lib_id"].to_numpy(), {
        "public": ~e180, "e180": e180, "heavy_ge550": heavy, "public_heavy_ge550": ~e180 & heavy,
        "heavy_ge650": mass >= 650, "sodium": sodium, "chloride": chloride,
        "heavy_sodium": heavy & sodium, "heavy_chloride": heavy & chloride,
    }


def dose(scans: np.ndarray, owner: np.ndarray, strata: dict) -> dict:
    distinct = np.unique(scans)
    return {
        "draws": len(scans), "unique_scans": len(distinct), "unique_owners": len(np.unique(owner[distinct])),
        **{name: {"draws": int(mask[scans].sum()), "unique_scans": int(mask[distinct].sum())}
           for name, mask in strata.items()},
    }


def full_inventory(data: Path, manifest: dict, fit: dict, good, owner: np.ndarray, library: np.ndarray) -> dict:
    scan = good.spec
    layout = fit["layout"]
    counts = np.diff(good.spec_off)
    active = counts > 0
    group_ids = good.mol_id[active]
    for directory, ledger in (("pack", "packed_files"), ("spectra", "spectrum_files")):
        for name, identity in layout[ledger].items():
            if startup.file_identity(Path(layout[directory]) / name) != identity:
                raise ValueError(f"signed native {directory} input changed: {name}")

    original_path = signed(data / GROUPS / "members.parquet", manifest["inputs"][str(GROUPS / "members.parquet")])
    original = pl.read_parquet(original_path, columns=["mol_id", "row"])
    drawn = pl.DataFrame({"mol_id": group_ids, "row": good.row[active]})
    drawing_miss = len(drawn.join(original, on=["mol_id", "row"], how="anti"))
    keys_path = bound(data / CORPUS_KEYS, CORPUS_KEYS_SHA)
    keys = pl.read_parquet(keys_path, columns=["mol_id", "metric_key"])
    if not np.array_equal(keys["mol_id"].to_numpy(), np.arange(len(keys))):
        raise ValueError("corrected keys do not index physical corpus owners")
    fit_keys = keys["metric_key"].gather(group_ids)
    if (fit_keys.str.len_bytes().fill_null(0) != 14).any():
        raise ValueError("a positive drawing has no corrected metric key")
    key_path = signed(V4_CORPUS / "blocked-keys.parquet", manifest["outputs"]["blocked-keys.parquet"])
    blocked = pl.read_parquet(key_path)["metric_key"]
    base = read(signed(BASE_GUARD, manifest["inputs"]["guard"]))
    held, panels = panel_keys(data, base, blocked)
    owner_path = signed(V4_CORPUS / "blocked-owners.npy", manifest["outputs"]["blocked-owners.npy"])
    veto_owners = np.load(owner_path, allow_pickle=False)
    veto = np.load(V4_CORPUS / "blocked-copy-scans.npy", allow_pickle=False)
    spec_pack = Path(layout["spectra"])
    kept = np.load(spec_pack / "kept.npy", mmap_mode="r", allow_pickle=False)
    packed_lib = np.load(spec_pack / "lib_id.npy", mmap_mode="r", allow_pickle=False)
    if scan.min() < 0 or scan.max() >= len(owner) or len(owner) != len(kept) or len(packed_lib) != len(kept):
        raise ValueError("a positive acquisition is outside the native scan pack")
    overlap = {
        "outer_metric_keys": int(fit_keys.is_in(held.implode()).sum()),
        "series_veto_keys": int(fit_keys.is_in(blocked.implode()).sum()),
        "series_veto_owners": int(np.intersect1d(group_ids, veto_owners).size),
        "copy_veto_scans": int(np.intersect1d(scan, veto).size),
        "original_ledger_drawing_mismatch": drawing_miss,
        "raw_packed_owner_mismatch": int(np.count_nonzero(owner[scan] != np.repeat(group_ids, counts[active]))),
        "invalid_packed_acquisition": int(np.count_nonzero(~kept[scan] | (packed_lib[scan] != library[scan]))),
    }
    if any(overlap.values()) or len(held) != 3406:
        raise ValueError(f"corpus exposure audit failed: {overlap}, held keys={len(held)}")
    return {
        "overlap": overlap, "held": {"unique_keys": len(held), "panels": panels},
        "series_scope": manifest["report"]["series_scope"],
        "veto": {"keys": len(blocked), "owners": len(veto_owners), "copy_scans": len(veto)},
        "inputs": {str(path): receipt.file_digest(path) for path in (original_path, keys_path, key_path,
                                                                    owner_path, BASE_GUARD)},
    }


def archive_mle(fit: dict, scans: np.ndarray, owner: np.ndarray, strata: dict) -> tuple[dict, dict]:
    proof = read(MLE_PROOF)
    path = ROOT / "mle-plan"
    binding = proof["fit_binding"]
    meta = plan_metadata(path, archive=binding["plan"])
    _, tape_manifest = tape(path, meta)
    audited_dose = meta["audit"] | {key: fit[key] for key in ("overlap", "final_owner_mirror_closure")}
    if (not proof["stage_complete"] or proof["initializer"] is not None
            or proof["step"] != proof["schedule"] or proof["step"] != meta["steps"]
            or proof["audit"] != audited_dose or meta["fit_binding"] != fit
            or any(binding[key] != fit[key] for key in ("corpus", "members", "copy_closure"))
            or binding["tape"] != tape_manifest["payload"] or binding["phase_boundary"] != meta["phase_boundary"]):
        raise ValueError("the completed V4 MLE proof does not bind the full positive archive")
    width_a, width_b, boundary = meta["a_steps"], meta["b_steps"], meta["phase_boundary"]
    if width_a > boundary or width_b > meta["steps"] - boundary:
        raise ValueError("the reported unique dose requires both full A and B archive rotations")
    nll = startup.load_plan(path, meta["payload"]).nll
    if nll is None or len(nll.ends) != width_a + width_b or nll.spec_off[nll.ends[-1]] != len(nll.spec):
        raise ValueError("the signed archive lacks its full likelihood-only population")
    end_a = nll.spec_off[nll.ends[width_a - 1]]
    result = {"A": dose(nll.spec[:end_a], owner, strata), "B": dose(nll.spec[end_a:], owner, strata),
              "union": dose(nll.spec, owner, strata), "executed_draws": meta["audit"]["fixed_schedule"]}
    expected = meta["audit"]["archive"]
    if (result["union"]["unique_scans"] != expected["distinct_scans"]
            or result["A"]["unique_scans"] != expected["distinct_scans_A"]
            or result["B"]["unique_scans"] != expected["distinct_scans_B"]
            or np.setdiff1d(nll.spec, scans).size):
        raise ValueError("reconstructed MLE exposure does not match the original physical census")
    result["unseen_inventory_scans"] = len(scans) - result["union"]["unique_scans"]
    return result, {str(p): receipt.file_digest(p) for p in (MLE_PROOF, path / "manifest.json")}


def path_v2(scans: np.ndarray, owner: np.ndarray, strata: dict, fit: dict) -> tuple[dict, dict]:
    proof = read(V2_RESULT)
    guard = read(signed(FIT_GUARD, proof["guard"]))
    plan, steps = open_fit(FIT_GUARD)
    solo, rank = plan.nll, plan.rank
    if (guard["inputs"]["positive"] != fit["corpus"] or proof["initializer"] is not None
            or solo is None or rank is None or rank.matched is None or steps.stop != proof["step"]
            or steps.stop != len(solo.ends) or steps.stop != len(rank.ends)):
        raise ValueError("PathIon v2 completed fit, archive and full positive parent differ")

    results = {}
    for step in (3000, steps.stop):
        solo_scans = solo.spec[:solo.spec_off[solo.ends[step - 1]]]
        selected = rank.slice(0, rank.ends[step - 1])
        measured = (selected.truth >= 0) & (selected.truth < np.repeat(selected.n, selected.k))
        valid = np.repeat(measured, np.diff(selected.spec_off))
        ordinary = np.repeat(np.repeat(~selected.matched, selected.k), np.diff(selected.spec_off))
        both = np.concatenate((solo_scans, selected.spec[valid]))
        rank_cells = np.repeat(np.diff(selected.c_off), np.diff(selected.spec_off[selected.m_off]))
        widths = np.repeat(np.repeat(selected.n, selected.k), np.diff(selected.spec_off))
        wide = ordinary & (widths >= 60)
        results[str(step)] = {
            "solo": dose(solo_scans, owner, strata),
            "ordinary_rank": dose(selected.spec[valid & ordinary], owner, strata),
            "ordinary_rank_width_ge60": dose(selected.spec[valid & wide], owner, strata),
            "matched_rank": dose(selected.spec[valid & ~ordinary], owner, strata),
            "union": dose(both, owner, strata),
            "rank_units": len(selected), "matched_units": int(selected.matched.sum()),
            "rank_cell_scan_draws": {"ordinary": int(rank_cells[ordinary].sum()),
                                     "matched": int(rank_cells[~ordinary].sum())},
        }
        if np.setdiff1d(both, scans).size:
            raise ValueError("PathIon v2 uses a physical acquisition outside the new full corpus")
    last = results[str(steps.stop)]
    expected = guard["exposure"]
    if (last["solo"]["draws"] != expected["solo_scan_draws"]
            or last["ordinary_rank"]["draws"] + last["matched_rank"]["draws"] != expected["rank_scan_draws"]
            or last["union"]["unique_scans"] != expected["distinct_acquisitions"]):
        raise ValueError("PathIon v2 likelihood positives differ from the executed source guard")
    return results, {str(p): receipt.file_digest(p) for p in (V2_RESULT, FIT_GUARD)}


def verify_epoch(path: Path, fit: dict, groups) -> dict:
    epoch = open_epoch(path, expected_corpus=fit)
    expected_order = np.argsort(groups.spec, kind="stable")
    expected_drawing = np.repeat(groups.row, np.diff(groups.spec_off))[expected_order]
    actual_order = np.argsort(epoch.roster[:, 1], kind="stable")
    actual = epoch.roster[actual_order]
    wrong = int(np.count_nonzero((actual[:, 1] != groups.spec[expected_order])
                                | (actual[:, 0] != expected_drawing)))
    if wrong:
        raise ValueError(f"the staged epoch changes {wrong} safe drawing/acquisition pairs")
    return {"path": str(path), "manifest": epoch.receipt, "roster": receipt.file_digest(path / "roster.npy"),
            "steps": len(epoch), "scans": len(actual), "mismatched_physical_pairs": wrong}


def build(epoch_path: Path) -> dict:
    data = Path("data")
    manifest = read(V4_CORPUS / "manifest.json")
    fit = corpus_binding(V4_CORPUS)
    groups = positive_groups(V4_CORPUS)
    scan_path = data / SCAN_META
    owner, library, strata = physical_metadata(data, scan_path)
    audit = full_inventory(data, manifest, fit, groups, owner, library)
    scans = groups.spec
    inventory = dose(scans, owner, strata)
    if (inventory["unique_scans"] != fit["inventory_scans"] or inventory["unique_owners"] != fit["inventory_owners"]
            or inventory["public"]["unique_scans"] != fit["physical_source"]["public_scans"]
            or inventory["e180"]["unique_scans"] != fit["physical_source"]["e180_scans"]):
        raise ValueError("full positive inventory disagrees with its release receipt")

    donor_path = signed(V4_CORPUS / "donor-members.parquet", manifest["outputs"]["donor-members.parquet"])
    donor = pl.read_parquet(donor_path, columns=["mol_id", "spectra"])
    donor_scans = donor["spectra"].explode(empty_as_null=False).to_numpy()
    removed = np.setdiff1d(scans, donor_scans, assume_unique=True)
    donor_report = manifest["report"]["donor_projection"]
    if (len(donor) != len(groups.mol_id) or len(donor_scans) != donor_report["retained_scans"]
            or len(removed) != donor_report["removed_mixed_source_scans"] or not strata["e180"][removed].all()
            or len(np.unique(donor_scans)) != len(donor_scans) or np.setdiff1d(donor_scans, scans).size):
        raise ValueError("the donor-only view must remove exactly the recorded mixed-owner Enveda scans")

    epoch = verify_epoch(epoch_path, fit, groups)
    mle, mle_inputs = archive_mle(fit, scans, owner, strata)
    v2, v2_inputs = path_v2(scans, owner, strata, fit)
    return audit | {
        "format": FORMAT, "corpus": str(V4_CORPUS), "fit_binding": fit, "inventory": inventory,
        "archive_mle": mle, "v2": v2, "donor_projection": donor_report, "epoch": epoch,
        "inputs": audit["inputs"] | mle_inputs | v2_inputs | {
            str(p): receipt.file_digest(p) for p in (scan_path, data / CORPUS, donor_path)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epoch", type=Path, default=EPOCH)
    args = parser.parse_args()
    with usage.Scope() as scope:
        value = build(args.epoch)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out, value | {"usage": scope.report()})
    print(json.dumps({name: value[name] for name in ("inventory", "overlap", "donor_projection", "epoch")},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
