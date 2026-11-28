"""Read same-panel K16 archives and qualify candidate C3 control receipts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.pack import key_ids
from casmi.forward.refit import signed
from casmi.specworld.data import check_unsealed
from scripts.specworld.evaluate_latent_flow import _panel_digest, _select_panel

FORMAT = "casmi-specworld-locked-c3-control-v1"
K = 16
STRATA = ("heavy_atom_band", "ring_band")
AR_READ_FORMAT = "casmi-specworld-gen-ar-locked-development-v1"
V3_READ_FORMAT = "casmi-specworld-discrete-bridge-v3-locked-report"
ARMS = {
    "formula": ("formula", "formula"),
    "spectrum": ("spectrum", "spectrum"),
    "posterior": ("spectrum_substructure", "spectrum_substructure"),
    "full": ("full", "spectrum_substructure_analog_graph"),
}
BASE = Path("data/tmp")


def _read(path):
    path = check_unsealed(path)
    return path, json.loads(path.read_text())


def _bound(path, digest, files, role):
    path = signed(check_unsealed(path), digest)
    files[role] = path
    return path


def _array(path):
    return np.load(check_unsealed(path), mmap_mode="r", allow_pickle=False)


def _panel(gate, files):
    path, report = _read(gate)
    if report["gate"]["passed"] is not True:
        raise ValueError("matched comparison requires the passed Gate-1 record")
    ledger = _bound(path.with_name("held.parquet"), report["outputs"]["held_ledger"], files, "gate_held")
    files["gate"] = path
    locked = pl.read_parquet(ledger).filter(pl.col("gate_split") == "locked")
    return _select_panel(locked.select(
        "owner", "key", "heavy_atoms", "cycle_rank", *STRATA, "charged", "aromatic",
    ))


def _read_draws(path, owner, lane, keys, panel):
    rows = pl.read_parquet(path, columns=[owner, lane, "draw", *keys]).rename({owner: "owner", lane: "arm"})
    draws = {}
    for arm in rows["arm"].unique():
        values = rows.filter(pl.col("arm") == arm).sort("owner", "draw")
        if (values.height != panel.height * K
                or not np.array_equal(values["owner"].to_numpy(), np.repeat(panel["owner"].to_numpy(), K))
                or not np.array_equal(values["draw"].to_numpy(), np.tile(np.arange(K), panel.height))):
            raise ValueError(f"{arm}: draw archive does not cover the exact locked K{K} panel")
        draws[arm] = {
            name: np.asarray(values[name].fill_null("").to_list(), dtype="U14").reshape(-1, K) for name in keys
        }
    return draws


def _archive_inputs(args, panel, files):
    ar_path, ar = _read(args.ar / "locked-report.json")
    v3_path, v3 = _read(args.gen_v3 / "development.json")
    decode_path, decode = _read(args.gen_v3_decode / "decode.json")
    files.update(ar_receipt=ar_path, v3_read=v3_path)
    _bound(decode_path, v3["inputs"]["decode_receipt"], files, "v3_decode")
    if (ar["config"]["format"] != AR_READ_FORMAT or ar["config"]["draws"] != K
            or v3["format"] != V3_READ_FORMAT or v3["draws"] != K or decode["draws"] != K
            or any(report["panel_digest"] != _panel_digest(panel) for report in (ar, v3, decode))):
        raise ValueError("archive is outside the frozen Gate-1, locked K16 protocol")
    inputs = {
        "gate": receipt.file_digest(files["gate"]), "gate_held_ledger": receipt.file_digest(files["gate_held"]),
    }
    if (ar["locked_binding"] != inputs or ar["inputs"]["locked_gate"] != inputs["gate"]
            or ar["inputs"]["locked_gate_ledger"] != inputs["gate_held_ledger"]
            or any(report["inputs"][name] != value for report in (v3, decode) for name, value in inputs.items())
            or v3["inputs"]["generator_checkpoint"] != decode["inputs"]["generator_checkpoint"]):
        raise ValueError("locked inputs or gen-v3 checkpoint differ between the signed receipts")
    a_draws = _bound(args.ar / "generator-rollouts.parquet", ar["outputs"]["locked_draws"], files, "ar_draws")
    d_draws = _bound(args.gen_v3 / "draws.parquet", v3["outputs"]["draws"], files, "v3_draws")
    roles = _bound(args.gen_v3_decode / "roles.parquet", decode["outputs"]["roles"], files, "v3_roles")
    q = _bound(args.gen_v3 / "queries.parquet", v3["outputs"]["queries"], files, "v3_queries")
    query_columns = ["owner", "arm", "raw_hit", "projected_hit", "raw_valid", "projected_valid",
                     "raw_unique", "projected_unique", "raw_full_ms", "projected_full_ms"]
    return ar, decode, pl.read_parquet(roles).sort("owner"), pl.read_parquet(q, columns=query_columns), (
        _read_draws(a_draws, "qid", "split", ["key"], panel),
        _read_draws(d_draws, "owner", "arm", ["raw_key", "projected_key"], panel),
    )


def _role_match(args, panel, roles, ar, decode, files):
    if not roles.select(panel.columns).cast(panel.schema).equals(panel):
        raise ValueError("gen-v3 roles are detached from the locked panel")
    ar_plan = _bound(args.ar_roles / "roles.json", ar["inputs"]["ar_roles"], files, "ar_roles")
    ar_meta = json.loads(ar_plan.read_text())
    bank_path = _bound(args.ar_bank / "pack.json", ar_meta["role_binding"]["resident_scan_pack"], files, "ar_bank")
    bank = json.loads(bank_path.read_text())
    arrays = {name: _array(_bound(args.ar_roles / f"{name}.npy", ar_meta["files"][name], files, f"ar_{name}"))
              for name in ("owner", "views", "donors", "formula")}
    scan_ids = _array(_bound(args.ar_bank / "scan_ids.npy", bank["files"]["scan_ids"], files, "ar_scan_ids"))
    owners = arrays["owner"]
    qids = panel["owner"].to_numpy()
    selected = np.searchsorted(owners, qids)
    if (np.diff(owners) <= 0).any() or (selected >= len(owners)).any():
        raise ValueError("AR roles omit locked owners")
    if (not np.array_equal(owners[selected], qids)
            or not np.array_equal(arrays["formula"][selected], np.asarray(roles["formula"].to_list()))):
        raise ValueError("AR stored formulas differ from gen-v3 locked oracle prompts")

    def raw_scans(ordinals):
        return [tuple(scan for scan in row if scan >= 0) for row in scan_ids[ordinals[0, selected]]]

    ar_views, ar_donors = raw_scans(arrays["views"]), raw_scans(arrays["donors"])
    v3_views, v3_donors = (
        [tuple(id_ for id_ in row if id_ >= 0) for row in roles[name].to_list()]
        for name in ("query_scans", "donor_scans")
    )
    if ar_views != v3_views:
        raise ValueError("gen-v3 and AR scan acquisitions differ on locked owners")
    matched = np.array([a == b for a, b in zip(ar_donors, v3_donors, strict=True)])
    v3_binding = decode["recipe"]["snapshot"]
    keep = ("max_scans", "max_peaks", "max_analogs", "analog_peaks")
    mz_path = check_unsealed(args.ar_bank / "mz.npy")
    resident_mz = _array(mz_path)
    if resident_mz.shape[0] != len(scan_ids) or mz_path.stat().st_size != bank["files"]["mz"]["bytes"]:
        raise ValueError("AR resident peak layout differs from the bound scan bank")
    return matched, np.array(list(map(len, ar_donors))), np.array(list(map(len, v3_donors))), {
        "owners_with_equal_physical_query_scans": len(ar_views),
        "physical_query_scans": sum(map(len, ar_views)), "owners_with_equal_formula": panel.height,
        "ar_caps": {key: ar_meta["fit_binding"][key] for key in keep},
        "ar_resident_query_peaks": resident_mz.shape[1],
        "gen_v3_caps": {key: v3_binding[key] for key in keep},
    }


def _tally(keys, truth):
    valid = (keys != "").sum(1)
    unique = np.array([len(set(draws) - {""}) for draws in keys])
    return (keys == truth[:, None]).any(1), valid, unique


def _paired(reference, control, strata, rng):
    """Stratified paired resampling via multinomial outcome counts per fixed cell."""
    if len(reference) == 0:
        return None
    delta = control.astype(np.int8) - reference.astype(np.int8)
    reps = np.zeros(20_000, dtype=np.float64)
    for cell in np.unique(strata):
        selected = delta[strata == cell]
        counts = np.bincount(selected + 1, minlength=3)
        samples = rng.multinomial(len(selected), counts / len(selected), size=len(reps))
        reps += samples[:, 2] - samples[:, 0]
    return {
        "owners": len(reference), "ar_only": int((delta > 0).sum()),
        "gen_v3_only": int((delta < 0).sum()), "both": int((control & reference).sum()),
        "ar_minus_gen_v3": float(delta.mean()),
        "paired_95_ci": np.quantile(reps / len(reference), [.025, .975]).tolist(),
        "ar_exact": int(control.sum()), "gen_v3_exact": int(reference.sum()),
    }


def _summarize(arm, hit, valid, unique, latency, n):
    return {
        "arm": arm, "hits": int(hit.sum()), "recall": float(hit.mean()),
        "formula_valid_draws": int(valid.sum()), "formula_valid_rate": float(valid.sum()) / (K * n),
        "mean_unique_valid": float(unique.mean()), "owners_with_any_valid": int((valid > 0).sum()),
        "warm_native_ms_per_query": float(latency),
    }


def _compare(panel, archives, ar, timing, matched, ar_donors, v3_donors):
    a_draws, d_draws = archives
    if set(a_draws) != {a for a, _ in ARMS.values()} or set(d_draws) != {d for _, d in ARMS.values()}:
        raise ValueError("archived conditioning ladder has an unregistered arm")
    n = panel.height
    truth = np.asarray(panel["key"].to_list(), dtype="U14")
    strata = np.array(["/".join(row) for row in panel.select(STRATA).iter_rows()])
    masks = {
        "all": np.ones(n, dtype=bool),
        "donor_matched": matched,
        "donor_matched_with_donor": matched & (ar_donors > 0),
        "donor_matched_without_donor": matched & (ar_donors == 0),
        "donor_different": ~matched,
    }
    random = np.random.default_rng(2613)
    base = panel.with_columns(ar_donors=pl.Series(ar_donors), gen_v3_donors=pl.Series(v3_donors),
                              donors_match=pl.Series(matched))
    row_results, summaries = [], {}
    for lane, (a_name, d_name) in ARMS.items():
        a = _tally(a_draws[a_name]["key"], truth)
        projected = timing.filter(pl.col("arm") == d_name).sort("owner")
        if not projected["owner"].equals(panel["owner"]):
            raise ValueError("gen-v3 timing rows omit the complete locked panel")
        if (ar["metrics"][a_name]["exact_hits_at_16"] != int(a[0].sum())
                or not np.isclose(ar["metrics"][a_name]["keyed_valid_rate"], a[1].sum() / (n * K))):
            raise ValueError("AR metric summary disagrees with its raw draw tape")
        metrics = {"ar": _summarize(a_name, *a, ar["timing"][a_name]["warm_wall_mean_ms"], n)}
        comparisons = {}
        row = base.with_columns(arm=pl.lit(lane), ar_hit=pl.Series(a[0]), ar_valid=pl.Series(a[1]),
                                ar_unique=pl.Series(a[2]))
        for tag in ("raw", "projected"):
            d = _tally(d_draws[d_name][f"{tag}_key"], truth)
            for actual, name in zip(d, ("hit", "valid", "unique"), strict=True):
                if not np.array_equal(actual, projected[f"{tag}_{name}"].to_numpy()):
                    raise ValueError(f"gen-v3 {tag} {name} disagrees with its raw draw tape")
                row = row.with_columns(pl.Series(f"gen_v3_{tag}_{name}", actual))
            metrics[f"gen_v3_{tag}"] = _summarize(d_name, *d, projected[f"{tag}_full_ms"].mean(), n)
            comparisons[f"ar_vs_gen_v3_{tag}"] = {
                scope: _paired(d[0][mask], a[0][mask], strata[mask], random) for scope, mask in masks.items()
            }
        summaries[lane] = {"metrics": metrics, "comparisons": comparisons}
        row_results.append(row)
    return pl.concat(row_results), summaries


def _eligible_target_audit(root, panel, files):
    root = check_unsealed(root)
    pack = check_unsealed(root / "wpack2_p128_guarded")
    path, guard = _read(pack / "fit_guard.json")
    files["writer_pack_guard"] = path
    panel_ids = key_ids(panel["key"])
    prior = _array(pack / "prior_key.npy")
    measured = _array(pack / "m_key.npy")
    files.update(writer_prior_keys=pack / "prior_key.npy", writer_measured_keys=pack / "m_key.npy")
    audit = {}
    for version in ("v4", "v5"):
        directory = root / f"synth_{version}_clean"
        builder_path, build = _read(directory / "build.json")
        mask_path = directory / "eligible.npy"
        mask = _array(mask_path)
        if (build["pack_cohort_sha256"] != guard["cohort_sha256"] or mask.dtype != np.bool_
                or mask.shape != prior.shape or int(mask.sum()) != build["ok"]):
            raise ValueError(f"writer {version} eligible target inventory differs from its build record")
        files.update({f"{version}_synthetic_inventory": builder_path, f"{version}_eligible": mask_path})
        audit[version] = {
            "eligible_target_rows": int(mask.sum()), "locked_index_key_overlap": int(np.isin(panel_ids, prior[mask]).sum()),
        }
    core_dir = root / "core_edit_v2_clean"
    builder_path, core = _read(core_dir / "build.json")
    kind_path, row_path = (core_dir / f"train_src_{name}.npy" for name in ("kind", "row"))
    kinds, rows = _array(kind_path), _array(row_path)
    if (core["cohort_sha256"] != guard["cohort_sha256"] or len(kinds) != core["n_train_pairs"]
            or kinds.shape != rows.shape or not np.isin(kinds, [0, 1]).all()):
        raise ValueError("CoreDecorator edit targets differ from the archived build record")
    files.update(core_v2_build=builder_path, core_v2_target_kind=kind_path, core_v2_target_row=row_path)
    core_hits = []
    audit["core_decorator_v2"] = {}
    for k, values, lane in ((0, measured, "measured"), (1, prior, "synthetic")):
        source = np.unique(rows[kinds == k])
        if (source < 0).any() or (source >= len(values)).any():
            raise ValueError(f"CoreDecorator {lane} target row outside writer pack")
        hits = np.isin(panel_ids, values[source])
        core_hits.append(hits)
        audit["core_decorator_v2"][lane] = {
            "indexed_training_target_rows": len(source), "locked_index_key_overlap": int(hits.sum()),
        }
    audit["core_decorator_v2"]["locked_index_key_overlap"] = int(np.logical_or(*core_hits).sum())
    return audit


def run(args, scope):
    files = {}
    panel = _panel(args.gate, files)
    ar, decode, roles, timing, archives = _archive_inputs(args, panel, files)
    matched, ar_donors, v3_donors, role_match = _role_match(args, panel, roles, ar, decode, files)
    rows, comparisons = _compare(panel, archives, ar, timing, matched, ar_donors, v3_donors)
    v5_path, v5 = _read(args.v5_decode)
    files["v5_archive_manifest"] = v5_path
    v5_cohorts = sorted({name.rsplit("-", 1)[0] for name in v5["outputs"]})
    if (v5["config"]["format"] != "casmi-specworld-gen-ar-v5-decode-v1" or K not in v5["config"]["draws"]
            or v5["inputs"]["ar_locked_receipt"] != receipt.file_digest(files["ar_receipt"])):
        raise ValueError("V5 archive referenced a different locked AR admission receipt")
    v5_locked_tape = ("locked" in v5_cohorts and v5.get("panel_digest") == _panel_digest(panel))
    audit = _eligible_target_audit(args.writer_root, panel, files)
    output = check_unsealed(args.out)
    output.mkdir(parents=True)
    inputs = receipt.receipt(files, {"format": FORMAT, "budget": K, "panel_digest": _panel_digest(panel)})
    ledger = output / "queries.parquet"
    rows.write_parquet(ledger)
    report = inputs | {
        "outputs": {"paired_queries": receipt.file_digest(ledger)},
        "matched_control": {
            **role_match, "donor_matched": int(matched.sum()), "ar_covered": int((ar_donors > 0).sum()),
            "gen_v3_covered": int((v3_donors > 0).sum()),
            "ar_donor_slots": int(ar_donors.sum()), "gen_v3_donor_slots": int(v3_donors.sum()),
            "timing_scope": "native archived wall cost per owner; AR warm and gen-v3 full collation/neural/chemistry",
            "paired_interval": "20,000 owner bootstrap replicates within fixed heavy atom and ring strata",
            "comparison_scope": "same prompt formula, owner, physical scans and raw attempts with native engine evidence caps",
        },
        "comparison": comparisons,
        "archived_c3_qualification": {
            "v5_archived_cohorts": v5_cohorts,
            "v5_archive_contains_matching_locked_tape": v5_locked_tape,
            "legacy_c3_k16_contract": "verifier candidate caps of 6 V5 + 6 V4 + 4 CoreDecorator after routing",
            "eligible_training_index_overlap": audit,
            "exposure_scope": "exact serialized key overlaps in archived target inventories, with possible additional tautomer aliases and ancestor exposure. Eligible inventory does not prove a specific sampled gradient visit.",
        },
        "scope": scope.report(),
    }
    receipt.write(output / "comparison.json", report)
    print(json.dumps({"matched_control": report["matched_control"], "full": comparisons["full"],
                      "archived_c3_qualification": report["archived_c3_qualification"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gate", type=Path, default=BASE / "specworld_gen_v2_20261127/gate/gate.json")
    parser.add_argument("--ar", type=Path, default=BASE / "specworld_gen_ar_20261127/locked")
    parser.add_argument("--ar-roles", type=Path, default=BASE / "specworld_gen_ar_20261127/roles")
    parser.add_argument("--ar-bank", type=Path, default=BASE / "specworld_substructure_v2_20261127/resident")
    parser.add_argument("--gen-v3", type=Path, default=BASE / "specworld_gen_v3_20261127/locked-read")
    parser.add_argument("--gen-v3-decode", type=Path, default=BASE / "specworld_gen_v3_20261127/locked-sample")
    parser.add_argument("--v5-decode", type=Path, default=BASE / "specworld_gen_ar_20261127/v5-decode/v5-decode.json")
    parser.add_argument("--writer-root", type=Path, default=BASE / "writer_analog_20261124")
    with usage.Scope(whole=True) as scope:
        run(parser.parse_args(), scope)


if __name__ == "__main__":
    main()
