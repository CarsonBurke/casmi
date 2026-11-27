"""Independently attest the completed 24k v4 C3 writer and its guarded ancestry."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json
from casmi.aligned.pack import ROLE_TRAIN, key_ids
from casmi.aligned.writer_synth import admit
from scripts.editsearch.c3_mixed_pack import copy_guard

FORMAT = "c3-writer-v4-24k-release-v1"
STEPS = 24_000
HEAD = "55d00fc1b74ae97826a0949fb367d9f526470ce8"
JOBS = tuple(range(26645, 26653))
TRAIN_BASE = Path("data/tmp/writer_analog_20261124")
PACK = TRAIN_BASE / "wpack2_p128_guarded"
ANALOG = TRAIN_BASE / "analog_store_v4_clean"
SYNTH = TRAIN_BASE / "synth_v4_clean"
SYNTH_ANALOG = TRAIN_BASE / "synth_analog_v4_clean"
RUN = TRAIN_BASE / "runs/analog_v4_24k"
C3 = Path("data/tmp/c3_search_20261124/inputs/manifest.json")
STAGE_KEYS = ("iso_self_key_hits", "iso_prior_held_hits", "lib_non_clean_hits", "lib_self_key_hits",
              "lib_guard_keys_hits")
COMPETITION_LIBS = frozenset(("drug_plus", "enveda-180", "enveda-np-examples", "gnps", "masaryk", "massbank",
                             "mona", "msdial", "pluskal_ms2", "riken", "spectraverse"))


def verify(condition: bool, why: str) -> None:
    if not condition:
        raise ValueError(why)


def ledger(root: Path, recipe: dict, config: dict, cohort: str) -> tuple[list[dict], list[Path], int]:
    log_root = root / ".worktrees/writer-analog/.snap"
    journal = {row["job"]: row for line in (log_root / "jobs.jsonl").read_text().splitlines()
               if (row := json.loads(line))["job"] in JOBS}
    verify(set(journal) == set(JOBS), "missing 24k training submissions")
    stages = []
    logs = []
    at = None
    snapshot = None
    for i, jid in enumerate(JOBS):
        stage_name = f"v4-24k-p{i + 1}"
        log_path = log_root / f"logs/{stage_name}.log"
        job = json.loads(subprocess.check_output(("mlq", "show", str(jid), "--json")))
        attempt, = job["attempts"]
        dep, = job["dependencies"]
        event = journal[jid]
        cwd = Path(job["cwd"])
        source = cwd / "WORKTREE.json"
        launch = read_json(source)
        if snapshot is None:
            snapshot = source
        verify(
            job["state"] == attempt["state"] == "succeeded" and attempt["exitCode"] == 0
            and dep["parent"] == jid - 1 and dep["resolution"] == "satisfied"
            and event["head"] == launch["head"] == HEAD and event["dirty"] is launch["dirty"] is False
            and event["name"] == stage_name and event["hash"] == cwd.name and source == snapshot,
            f"inconsistent training slice source or status: {jid}",
        )
        args = job["args"]
        requested = json.loads(args[args.index("--recipe") + 1])
        verify(
            Path(args[args.index("--pack") + 1]) == PACK and Path(args[args.index("--out") + 1]) == RUN
            and int(args[args.index("--until") + 1]) == (i + 1) * 3_000
            and all(recipe.get(k) == v for k, v in requested.items()),
            f"training slice used different requested fit: {jid}",
        )
        records = [json.loads(line) for line in log_path.read_text().splitlines() if line.startswith("{")]
        beginning, end = records[0], records[-1]
        verify(
            beginning["resumed_at"] == 3_000 * i and beginning["recipe"] == recipe
            and beginning["config"] == config and beginning["holdout"]["sha256"] == cohort
            and end.get("finished" if i == len(JOBS) - 1 else "paused") == (i + 1) * 3_000
            and end["culled"] is False,
            f"training slice has different fit or step lineage: {jid}",
        )
        start = int(attempt["createdAt"])
        if at is None:
            at = start
        verify(not stages or start >= stages[-1]["end_unix_ms"], f"overlapping fit slices at {jid}")
        stages.append({"job": jid, "name": stage_name, "start_unix_ms": start, "end_unix_ms": attempt["finishedAt"],
                       "resumed_at": i * 3_000, "finished_step": (i + 1) * 3_000,
                       "log": receipt.file_digest(log_path)})
        logs.append(log_path)
    return stages, [snapshot, *logs], at


def inputs_before_fit(paths: list[Path], first_ms: int) -> dict:
    files = {}
    for path in sorted(paths):
        stamp = path.stat()
        verify(stamp.st_mtime_ns <= first_ms * 1_000_000, f"input changed after first 24k attempt: {path}")
        digest = receipt.file_digest(path)
        after = path.stat()
        verify((after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
               == (stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns),
               f"input changed while hashing: {path}")
        files[str(path)] = digest | {"mtime_unix_ns": stamp.st_mtime_ns}
    return files


def relation(links: np.ndarray, src: np.ndarray, dst: np.ndarray, ok_dst: np.ndarray) -> int:
    """Exhaustively check absent sentinels, index bounds, clean targets and self-key edges."""
    count = 0
    for start in range(0, len(links), 65_536):
        block = links[start:start + 65_536]
        i, j = np.nonzero(block >= 0)
        ids = block[i, j]
        verify(
            (block >= -1).all() and (ids < len(dst)).all() and ok_dst[ids].all()
            and not np.any(src[i + start] == dst[ids]),
            "neighbor index contains an invalid, forbidden or self-key edge",
        )
        count += len(ids)
    return count


def embargo(root: Path, guard: dict, store: dict, neighbor_meta: dict) -> dict:
    pack, analog, synth, synth_analog = (root / p for p in (PACK, ANALOG, SYNTH, SYNTH_ANALOG))

    def array(path: Path, name: str) -> np.ndarray:
        return np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)

    panel = root / C3
    components, blocked, proof = copy_guard(root / "data", panel.with_name("panels.json"))
    verify(proof == guard["inputs"]["v3_copy_closure"], "current processed closure differs from writer fit")
    forbidden = key_ids(pl.read_parquet(panel.with_name("guard_keys.parquet"))["mkey"])
    meta = pl.read_parquet(pack / "spectra.parquet", columns=["spec_id", "mol"])
    physical = meta["spec_id"].to_numpy()
    raw = pl.read_parquet(root / "data/corpus/spectra_store/meta.parquet", columns=["mol_id", "lib"])
    train = (array(pack, "s_role") & ROLE_TRAIN) != 0
    clean = array(analog, "clean_lib")
    mol = array(pack, "s_mol")
    molecules = pl.read_parquet(pack / "molecules.parquet")
    mkeys = array(pack, "m_key")
    expected_train = molecules["train"].to_numpy()
    train_mols = np.bincount(mol[train], minlength=len(molecules)) > 0
    verify(
        len(raw) <= len(components) and len(train) == len(physical) == len(mol)
        and (physical >= 0).all() and (physical < len(raw)).all()
        and np.array_equal(meta["mol"].to_numpy(), mol)
        and np.array_equal(key_ids(molecules["key"]), mkeys)
        and np.array_equal(raw["mol_id"].to_numpy()[physical], molecules["mol_id"].to_numpy()[mol])
        and not np.isin(components[physical[train]], blocked).any()
        and not np.isin(mkeys[train_mols], forbidden).any()
        and np.array_equal(expected_train, train_mols)
        and np.count_nonzero(train) == guard["counts"]["surviving_train_scans"]
        and np.count_nonzero(train_mols) == guard["counts"]["surviving_train_mols"],
        "writer training scans or owners overlap the held copy/key guard",
    )
    allowed = ~np.isin(mkeys, array(analog, "forbidden_keys"))
    verify(not np.any(clean & ~(train_mols & allowed)) and clean.sum() == store["clean_lib"],
           "measured analog inventory contains held or nontraining owners")
    rows = array(synth, "rows")
    prior_keys = array(pack, "prior_key")
    prior_held = array(pack, "prior_held")
    skeys = prior_keys[rows]
    verify(not np.any(prior_held[rows]) and not np.isin(skeys, forbidden).any(),
           "target synthetic structures violate prior/key guard")
    iso = array(synth_analog, "iso_nb")
    lib = array(synth_analog, "lib_nb")
    verify(iso.shape == lib.shape == (len(rows), neighbor_meta["k"]) and len(rows) == neighbor_meta["rows"],
           "synthetic analog row order differs from its guarded synth source")
    verify(array(synth_analog, "iso_sim").shape == iso.shape
           and array(synth_analog, "lib_sim").shape == (*lib.shape, 2),
           "synthetic analog neighbor score arrays differ")
    source_scans = raw[physical[train]].group_by("lib").len().sort("lib")
    source_counts = dict(source_scans.iter_rows())
    verify(set(source_counts).issubset(COMPETITION_LIBS), "unknown measured corpus library source")
    return {
        "physical_copy_closure": proof,
        "guarded_train_scans": int(train.sum()),
        "guarded_train_molecules": int(train_mols.sum()),
        "clean_library_molecules": int(clean.sum()),
        "competition_train_scan_counts": source_counts,
        "target_synth_rows": len(rows),
        "clean_train_edges": relation(array(analog, "train_nb"), mkeys, mkeys, clean),
        "synth_same_formula_edges": relation(iso, skeys, skeys, ~prior_held[rows]),
        "synth_measured_edges": relation(lib, skeys, mkeys, clean),
    }


def build(root: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    old_run = root / TRAIN_BASE / "runs"
    previous = old_run / "analog_v3_synth/writer_synth_release.json"
    measured = old_run / "analog_v2_clean/writer_release.json"
    v3 = read_json(previous)
    target = root / RUN
    best_path, last_path, status_path = (target / n for n in ("best.pt", "last.pt", "status.json"))
    pack, analog, synth, synth_analog = (root / p for p in (PACK, ANALOG, SYNTH, SYNTH_ANALOG))
    guard_path, analog_path, synth_path, synth_analog_path = (
        pack / "fit_guard.json", analog / "meta.json", synth / "build.json", synth_analog / "meta.json",
    )
    guard, analog_meta, neighbor_meta, status = map(read_json, (guard_path, analog_path, synth_analog_path, status_path))
    w1_audit = root / "data/tmp/c3_open_20261126/w1-lineage/lineage.json"
    w1 = read_json(w1_audit)
    cohort = guard["cohort_sha256"]
    with usage.Scope() as scope:
        best, last = (torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in (best_path, last_path))
        recipe = last["recipe"]
        config = best["config"]
        verify(
            last["config"] == config and best["vocab"] == last["vocab"]
            and last["holdout"] == best["holdout"] == cohort and last["step"] == best["step"] == STEPS
            and last["cursor"] == best["cursor"] and status == {
                "step": STEPS, "steps": STEPS, "best": last["best"], "culled": False, "done": True,
            } and last["culled"] is False and config["context_v2"] is True and config["lossless"] is True
            and config["context"] == 4 and config["sources"] == 2 and config["parent_context"] is False
            and recipe["context_v2"] is True and recipe["public_templates"] is True and recipe["ce_drop_p"] == .15
            and recipe["steps"] == STEPS and recipe["np_share"] == .85
            and not any(recipe[name] for name in ("init", "branch", "holdout", "parent_store", "parent_initializer"))
            and (recipe["analog_store"], recipe["synth"], recipe["synth_analog"])
            == (str(ANALOG), str(SYNTH), str(SYNTH_ANALOG)),
            "V4 completed checkpoint does not use the registered scratch recipe",
        )
        dev = [json.loads(line) for line in (target / "dev.jsonl").read_text().splitlines()]
        selection = "own"
        objective = lambda rec: rec["s1"]["slice"][selection]["rr"]["sel"]  # noqa: E731
        eligible = max(dev, key=objective)
        verify([r["step"] for r in dev] == list(range(3_000, STEPS + 1, 3_000))
               and best["dev"]["step"] == eligible["step"] == STEPS
               and -objective(eligible) == last["best"] == -objective(best["dev"]),
               "checkpoint selection escaped the signed S1 trajectory")
        stages, logs, first = ledger(root, recipe, config, cohort)
        source = {}
        for role, path in (("checkpoint", best_path), ("final_checkpoint", last_path), ("fit_guard", guard_path),
                           ("analog_guard", analog_path), ("synth_build", synth_path)):
            source[role] = receipt.file_digest(path)
        for role, legacy in (("checkpoint", "writer_best"), ("final_checkpoint", "writer_last"),
                             ("fit_guard", "writer_guard"), ("analog_guard", "analog_guard"), ("synth_build", "synth_build")):
            verify(source[role] == w1["inputs"][legacy], f"writer input differs from the separate W1 lineage: {role}")
        previous_digest = receipt.file_digest(previous)
        verify(previous.stat().st_mtime_ns < first * 1_000_000, "shared synthetic witness must predate the v4 fit")
        admit(previous, previous_digest["sha256"], measured, root, output / "shared_synth_admission.json")
        verify(v3["config"]["cohort_sha256"] == cohort
               and all(source[role] == v3["inputs"][role] for role in ("fit_guard", "analog_guard", "synth_build"))
               and neighbor_meta["format"] == "writer-synth-analog-v4-clean-v1"
               and neighbor_meta["pack_cohort_sha256"] == cohort
               and neighbor_meta["v3_copy_closure_sha256"] == guard["inputs"]["v3_copy_closure"]["v3_proof"]["sha256"]
               and neighbor_meta["synth_build_digest"] == source["synth_build"]
               and neighbor_meta["analog_guard_digest"] == source["analog_guard"]
               and all(neighbor_meta["audit"].get(key) == 0 for key in STAGE_KEYS),
               "synth analog index does not match the completed held-safe teacher and writer cohort")
        verified = embargo(root, guard, analog_meta, neighbor_meta)
        train_assets = [p for folder in (pack, pack / "selection", analog, synth_analog)
                        for p in folder.iterdir() if p.is_file()]
        # The verified v3 receipt supplies pre-v4 digests for all shared synthesis arrays.
        inventory = inputs_before_fit(train_assets, first)
        inventory_path = output / "current_fit_inputs.json"
        receipt.write(inventory_path, {"format": "c3-writer-v4-current-fit-inputs-v1",
                                        "first_v4_train_attempt_unix_ms": first, "files": inventory})
    release = {
        "format": FORMAT,
        "config": {"cohort_sha256": cohort, "writer": config, "fit_steps": STEPS, "selected_step": best["step"],
                   "source_commit": HEAD, "fit_from_scratch": True, "s1_selection_rr": objective(eligible),
                   "eligible_scope": "guarded-writer-checkpoint", "evidence": "retrospective-independent-audit",
                   "compute": scope.report()},
        "inputs": source | {
            "status": receipt.file_digest(status_path), "development": receipt.file_digest(target / "dev.jsonl"),
            "shared_synth_release": previous_digest,
            "shared_synth_admission": receipt.file_digest(output / "shared_synth_admission.json"),
            "shared_synth_manifest": v3["inputs"]["synth_manifest"],
            "synth_analog_build": receipt.file_digest(synth_analog_path),
            "current_fit_inputs": receipt.file_digest(inventory_path),
            "w1_independent_lineage": receipt.file_digest(w1_audit),
            "fit_source": receipt.file_digest(logs[0]), "verifier": receipt.file_digest(Path(__file__)),
        },
        "training_slices": stages,
        "verified": verified,
        "input_provenance": {
            "shared_synthetic_arrays": "predate_v4_and_match_an_independently_verified_v3_release",
            "teacher": "build_time_digest_and_fit_guard",
            "writer_fit_and_synth_analog_arrays": "post_fit_byte_hashes_of_inputs_with_pre_fit_mtimes",
            "training_logs": "archived_successful_dependency_chain_and_same_clean_source_snapshot",
            "training_content_attestation": False,
            "live_donor_projection_verified": False,
        },
    }
    release_path = output / "analog_v4_24k_release.json"
    receipt.write(release_path, release)
    print(json.dumps({"release": str(release_path), "checkpoint": source["checkpoint"], "scope": scope.report(),
                      "verified": verified, "inputs_hashed": len(inventory),
                      "release_digest": receipt.file_digest(release_path)}, indent=1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Repository with shared data and historical worktrees")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.root.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
