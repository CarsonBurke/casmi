"""Stage and inspect a sealed diagnostic package of V34 matched readers.

Stage in a repository checkout. The check command is standalone and needs only
the package, its separately retained manifest SHA-256 and runtime libraries.
A candidate is a separate directory. Its receipts are technical evidence only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

SCHEMA = "casmi.v34.reader-fixture.v1"
MANIFEST = "reader_manifest.json"
MODEL = "f4040f1ba813abeaa82ed96d7c60a2093d41ae226789d8a7d9d9fefb3626af2f"
FORWARD = "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee"
CONFIG = "545185cdbf6deda6c6d452c8158ea4e3bf5ff2cd8647760eafb338e459d33a3c"
CALIBRATION = "82065f5997e7d04b5d74f5dca0d0a2ab6b3efaaccbb64a328a7fe96e2bf727eb"
ISSUE = "b35f36adcdb1962c768e3950420b917f24d5271dadffca4391751ed4beaee8b7"
GRID = "3bce61c2d94917aff37328fdae785dc4a605e1ff0960d414388e3c59c5fbedd5"
BACKEND = "57e7028ec5c7c51c2fbd2f1bbbd47c02d1dbf8f06b144625122bf677895868b3"
MODEL_DIR = "data/tmp/v34_model_20261211"
ISSUE_DIR = "data/tmp/v34_issue_physical_20261211"
FOLD = "runs/forward_v10_oof2fold/full/foldA/stage1"
ARMS = ("full", "paths", "physics", "independent", "no_edit", "no_intensity")
REPLAY_GROUPS = ("timstof_np_250", "pub_heavy550", "e180_clean")


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(raw).hexdigest() == expected, f"digest mismatch: {path.name}")
    data = json.loads(raw)
    require(isinstance(data, dict), f"expected JSON object: {path.name}")
    return data


def assets(root):
    """Return only inference assets and lineage metadata, never prediction or label tapes."""
    fit = read(root / MODEL_DIR / "receipt.json", MODEL)
    issue = read(root / ISSUE_DIR / "receipt.json", ISSUE)
    physical = read(root / "data/tmp/v33_physical_correction_20261211/frozen.json", CALIBRATION)
    bindings = physical["bindings"]
    require(
        issue["model"] == CALIBRATION
        and issue["convention"] == "column0-minus-column1"
        and issue["allow_promotion"] is False
        and bindings["forward"] == FORWARD
        and bindings["physics"] == fit["physics_sha256"]
        and bindings["projection"] == fit["input_sha256"],
        "unmatched physical calibration",
    )
    files = {
        "forward.pt": (f"{FOLD}/ema_best.pt", FORWARD),
        "config.json": (f"{FOLD}/config.json", CONFIG),
        "fit.json": (f"{MODEL_DIR}/receipt.json", MODEL),
        "physical.json": (f"{ISSUE_DIR}/receipt.json", ISSUE),
        "conditional.json": (f"{ISSUE_DIR}/conditional.json", issue["package"]),
    }
    for arm in ARMS:
        file = f"{arm}.pt"
        files[file] = (f"{MODEL_DIR}/{file}", fit["files"][file])
    for name in ("response", "intensity", "physics", "edit"):
        key = "input" if name == "response" else name
        files[f"{name}.json"] = (f"data/tmp/v34_{name}_20261211/receipt.json", fit[f"{key}_sha256"])
    return files


def lineage(root):
    a = root / "assets"
    fit = read(a / "fit.json", MODEL)
    physical = read(a / "physical.json", ISSUE)
    code = {Path(k).name: v for k, v in fit["code"].items()}
    pins = {
        "assets/config.json": CONFIG,
        "assets/forward.pt": FORWARD,
        "assets/conditional.json": physical["package"],
        "issue_physical.py": physical["code"],
        "casmi/v34/physical_grid.py": GRID,
        "scripts/v33/physical_grid.py": BACKEND,
        "casmi/v34/response.py": code["response.py"],
    }
    for arm in ARMS:
        pins[f"assets/{arm}.pt"] = fit["files"][f"{arm}.pt"]
    obs = read(a / "response.json", fit["input_sha256"])
    edit = read(a / "edit.json", fit["edit_sha256"])
    physics = read(a / "physics.json", fit["physics_sha256"])
    intensity = read(a / "intensity.json", fit["intensity_sha256"])
    require(
        obs["pairs"] == edit["pairs"] == physics["pairs"] == intensity["pairs_sha256"]
        and edit["parent"] == physics["response"] == fit["input_sha256"]
        and physics["inputs"]["checkpoint"] == FORWARD
        and edit["order"]["rows"] == physics["inputs"]["rows"]
        and edit["order"]["scan_ids"] == physics["inputs"]["ids"]
        and edit["order"]["mz"] == physics["inputs"]["mz"]
        and intensity["train_folds"] == [1, 2, 3, 4],
        "incompatible graph, scan or training provenance",
    )
    return pins


def inventory(root):
    entries = {}
    for p in sorted(root.rglob("*")):
        key = p.relative_to(root).as_posix()
        require(not p.is_symlink(), f"symlink in package: {key}")
        if not p.is_dir() and key != MANIFEST:
            require(p.is_file(), f"unexpected file type: {key}")
            entries[key] = digest(p)
    return entries


def verify_inventory(root, expected):
    require(not (root / MANIFEST).is_symlink(), "linked manifest")
    manifest = read(root / MANIFEST, expected)
    require(manifest["schema"] == SCHEMA and manifest["diagnostic_only"] is True, "wrong package scope")
    actual = inventory(root)
    expected_files = manifest["files"]
    missing = sorted(expected_files.keys() - actual.keys())
    extra = sorted(actual.keys() - expected_files.keys())
    changed = sorted(k for k in actual.keys() & expected_files.keys() if actual[k] != expected_files[k])
    require(
        not (missing or extra or changed), f"bad inventory: missing={missing} extra={extra} changed={changed}"
    )
    for key, sha in lineage(root).items():
        require(actual.get(key) == sha, f"unregistered reader dependency: {key}")
    return manifest


def stage(root, directory):
    """Build the reader fixture only. Publication is atomic and never overwrites another tree."""
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    from scripts.kaggle.stage_v33_joint import _reflink_copy, collect_v33_import_closure

    require(not directory.exists(), f"destination exists: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    with tempfile.TemporaryDirectory(dir=directory.parent) as scratch:
        snap, package = Path(scratch) / "source", Path(scratch) / "package"
        snap.mkdir()
        package.mkdir()
        cmd = [
            "git",
            "archive",
            head,
            "src/casmi",
            "scripts/v34/fit_response.py",
            "scripts/v34/package_probe.py",
            "scripts/v34/preflight.py",
        ]
        with subprocess.Popen(cmd, cwd=repo, stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as bundle:
                bundle.extractall(snap, filter="data")
            require(proc.wait() == 0, f"git archive {head} failed")
        for name in ("package_probe.py", "preflight.py"):
            _reflink_copy(snap / "scripts/v34" / name, package / name)
        require(digest(package / "preflight.py") == digest(Path(__file__)), "commit preflight before staging")
        inputs = assets(root)
        for name, (path, _) in inputs.items():
            _reflink_copy(root / path, package / "assets" / name)
        _reflink_copy(root / "scripts/v33/issue_physical.py", package / "issue_physical.py")
        # The separately pinned backend and grid may come from a later revision.
        grid = "src/casmi/models/v34/physical_grid.py"
        backend = "scripts/v33/physical_grid.py"
        _reflink_copy(root / grid, snap / grid)
        _reflink_copy(root / backend, package / backend)
        require(
            digest(snap / grid) == GRID and digest(package / backend) == BACKEND, "unregistered physical grid"
        )
        closure = collect_v33_import_closure(
            snap,
            entry_script=package / backend,
            extra_modules=("casmi.forward.physics_v5", "casmi.v34.response"),
        )
        for path in closure:
            _reflink_copy(path, package / path.relative_to(snap / "src"))
        fit = read(package / "assets/fit.json", MODEL)
        training = {Path(k).name: v for k, v in fit["code"].items()}
        require(
            digest(snap / "scripts/v34/fit_response.py") == training["fit_response.py"],
            "wrong fitting recipe",
        )
        meta = {
            "schema": SCHEMA,
            "diagnostic_only": True,
            "source_revision": head,
            "files": inventory(package),
        }
        for name, (_, pin) in inputs.items():
            require(meta["files"][f"assets/{name}"] == pin, f"changed inference asset {name}")
        (package / MANIFEST).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        identity = digest(package / MANIFEST)
        result = inspect(package, identity)
        package.rename(directory)
    return result


def inspect(root, identity):
    """Use no repository imports, editable packages or shared stores in the scoring subprocess."""
    root = root.resolve()
    manifest = verify_inventory(root, identity)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            CASMI_SRC=str(root),
            PYTHONPATH="",
            CASMI_CACHE_ROOT=temp,
            NUMBA_CACHE_DIR=temp,
            PYTHONDONTWRITEBYTECODE="1",
        )
        run = subprocess.run(
            [sys.executable, "-I", "-B", str(root / "package_probe.py")],
            cwd=temp,
            env=env,
            text=True,
            capture_output=True,
        )
        require(run.returncode == 0, "isolated reader check failed: " + run.stderr[-1800:])
        probe = json.loads(run.stdout.strip().splitlines()[-1])
    require(
        set(probe["scores"]) == set(ARMS) | {"raw", "shared", "conditional"}, "missing matched reader output"
    )
    return {
        "diagnostic_only": True,
        "allow_promotion": False,
        "reader_manifest_sha256": identity,
        "source_revision": manifest["source_revision"],
        "n_files": len(manifest["files"]),
        "reader_check": probe,
    }


def check_parity(report):
    """Replay groups follow scripts.kaggle.run_v33_gate2_replay, including denominator."""
    require(
        report.get("all_passed") is True and report.get("trained_checkpoint") is True,
        "missing complete trained replay",
    )
    require(report["contracts"]["verified_release"] is True, "unverified runtime")
    parity = report["rule4_parity_30q"]
    require(
        parity["passed"] is True and parity["semantic_input_parity"]["passed"] is True,
        "failed input or ranking parity",
    )
    for key in ("raw_e2e_parity", "same_slate_scorer_parity"):
        require(parity[key]["passed"] is True, f"{key} failed")
        groups = parity[key]["by_group"]
        require(set(groups) == set(REPLAY_GROUPS), f"{key} must cover all three groups")
        for name, row in groups.items():
            require(
                row["n"] == 10
                and type(row["mean_top25_overlap"]) in (float, int)
                and 0.99 <= row["mean_top25_overlap"] <= 1,
                f"{key} failed for {name}",
            )
    raw = parity["raw_e2e_parity"]
    rows = raw["per_query"]
    require(len(rows) == len({row["uid"] for row in rows}) == 30, "expected 30 distinct raw queries")
    for name, group in raw["by_group"].items():
        values = [row["top25_overlap"] for row in rows if row["group"] == name]
        require(
            len(values) == 10
            and all(type(v) in (int, float) and v in {k / 25 for k in range(26)} for v in values)
            and round(sum(values) / 10, 4) == group["mean_top25_overlap"],
            f"raw aggregate differs from individual overlaps for {name}",
        )
    for key in ("heavy_stress_10q", "comp_test_e2e"):
        data = report[key]
        runner, valid, n = data["runner_report"], data["validation"], data["n_queries"]
        require(
            data["passed"] is valid["passed"] is valid["roster_matches"] is True
            and type(n) is int
            and n > 0
            and (n == 10 or key != "heavy_stress_10q")
            and n == runner["n_queries"] == valid["n_valid_25_unique"] == valid["n_rows"]
            and runner["n_fallbacks"] == runner["n_fp32_fallbacks"] == runner["n_deadline_skips"] == 0
            and not runner["errors"]
            and runner["assembly_only"] is False,
            f"incomplete or fallback-assisted {key}",
        )
    minutes = report["comp_test_e2e"]["proj_1000q_2xt4_conservative_min"]
    require(type(minutes) in (int, float) and 0 < minutes < 450.0, "raw runtime exceeds serving budget")


def check_runtime(candidate, runtime, reader_id, assets):
    """Verify the separate, deployable file tree. The fixture can never act as that tree."""
    require(
        runtime["schema"] == "casmi.v34.runtime.v1" and runtime["diagnostic_only"] is False,
        "expected a distinct runtime manifest",
    )
    require(runtime["reader_manifest_sha256"] == reader_id, "different reader provenance")
    tree = candidate / "runtime"
    require(tree.is_dir() and not tree.is_symlink(), "missing runtime tree")
    recorded = runtime["files"]
    require(inventory(tree) == recorded and not (tree / MANIFEST).exists(), "runtime inventory differs")
    for role in ("raw_runner", "candidate_builder", "feature_projection", "ranker", "kernel", "environment"):
        name = runtime["roles"][role]
        require(name in recorded and (tree / name).stat().st_size > 0, f"missing runtime dependency {role}")
    readers = set(runtime["readers"])
    require(readers and readers <= set(ARMS) | {"raw", "conditional", "shared"}, "invalid selected readers")
    required = {f"assets/{name}.pt" for name in readers.intersection(ARMS)}
    if readers - {"paths"}:
        required.update(
            (
                "assets/forward.pt",
                "assets/config.json",
                "casmi/v34/physical_grid.py",
                "scripts/v33/physical_grid.py",
            )
        )
    if readers.intersection({"conditional", "shared"}):
        required.update(("assets/conditional.json", "issue_physical.py"))
    if readers.intersection(ARMS):
        required.add("casmi/v34/response.py")
    for name in sorted(required):
        require(assets[name] in recorded.values(), f"missing or stale runtime asset {name}")


def check_ranks(candidate, data):
    """Read only the unlabelled issuance and the matched population's exclusion summary."""
    n = data["n_queries"]
    require(
        data["schema"] == "casmi.v34.raw-ranks.v1"
        and data["allow_promotion"] is True
        and data["diagnostic_only"] is False
        and data["oof_verified"] is True
        and type(n) is int
        and n == data["n_valid_25_unique"] == data["n_eligible"] > 0
        and data["n_fallbacks"] == 0,
        "ineligible, diagnostic or incomplete ranks",
    )
    issued, roster, exclusion = (candidate / name for name in ("issued.csv", "roster.json", "oof.json"))
    require(
        all(p.is_file() and not p.is_symlink() for p in (issued, roster, exclusion)), "missing rank assets"
    )
    require(digest(issued) == data["issued_sha256"], "different issuance")
    ids = read(roster, data["roster_sha256"])["molecule_ids"]
    require(isinstance(ids, list) and len(ids) == len(set(ids)) == n, "wrong or duplicate raw roster")
    audit = read(exclusion, data["oof_sha256"])
    require(
        audit["runtime_manifest_sha256"] == data["runtime_manifest_sha256"]
        and audit["roster_sha256"] == data["roster_sha256"]
        and audit["n_checked"] == n
        and audit["owner_overlap"] == audit["ik14_overlap"] == audit["skeleton_overlap"] == 0,
        "missing OOF coverage or detected overlap",
    )
    # The digest-bound chemical key validation comes from the issuer. Separately
    # verify the actual row count, ordering, nonempty slots and distinct strings.
    with issued.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        require(next(rows, None) == ["molecule_id", "smiles"], "wrong rank columns")
        for index, (uid, row) in enumerate(zip(ids, rows, strict=True)):
            require(len(row) == 2 and row[0] and row[0] == uid, f"wrong owner at row {index}")
            names = [s.strip() for s in row[1].split(";")]
            require(len(names) == len(set(names)) == 25 and all(names), f"incomplete top 25 at row {index}")


def deployment_gaps(candidate, result, files):
    """Evaluate technical evidence only. Never submit or grant promotion."""
    missing = {
        "runtime_manifest.json": "raw runner, retrieval, feature projection, ranker, kernel and offline dependencies",
        "eligible_ranks.json": "raw, eligible complete rankings and independent OOF evidence",
        "gate2_summary.json": "three-group parity, heavy stress and end-to-end runtime checks",
    }
    errors = []
    if candidate is None:
        return list(missing.values())
    runtime = candidate / "runtime_manifest.json"
    runtime_id = digest(runtime) if runtime.is_file() and not runtime.is_symlink() else None
    for name, description in missing.items():
        path = candidate / name
        if not path.is_file() or path.is_symlink():
            errors.append(f"missing {name}: {description}")
            continue
        try:
            data = read(path)
            require(
                data.get("schema") != "casmi.v34.direct-decision.v1",
                "Direct development rankings are ineligible",
            )
            if path == runtime:
                check_runtime(candidate, data, result["reader_manifest_sha256"], files)
                continue
            require(runtime_id and data["runtime_manifest_sha256"] == runtime_id, "different runtime")
            if name == "eligible_ranks.json":
                check_ranks(candidate, data)
            else:
                require(data["schema"] == "casmi.v34.raw-gate2.v1", "wrong raw replay scope")
                check_parity(data)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error) as exc:
            errors.append(f"{name}: {exc}")
    return errors


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    command = p.add_subparsers(dest="mode", required=True)
    build = command.add_parser("stage", help="Create a new diagnostic-only package")
    build.add_argument(
        "--root", type=Path, required=True, help="Repository root containing immutable artifacts"
    )
    check = command.add_parser("check", help="Recheck a package from its separately recorded identity")
    check.add_argument("--manifest-sha256", required=True)
    check.add_argument("--candidate", type=Path, help="Separate runtime and evidence directory")
    check.add_argument("--diagnostic-only", action="store_true", help="Return success on reader checks alone")
    for sub in (build, check):
        sub.add_argument("directory", type=Path)
    args = p.parse_args(argv)
    try:
        if args.mode == "stage":
            result = stage(args.root, args.directory)
        else:
            result = inspect(args.directory, args.manifest_sha256)
        files = read(args.directory / MANIFEST, result["reader_manifest_sha256"])["files"]
        gaps = deployment_gaps(getattr(args, "candidate", None), result, files)
        print(json.dumps(dict(result, deployment_gaps=gaps), indent=2, allow_nan=False))
        return int(bool(gaps) and args.mode == "check" and not args.diagnostic_only)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.CalledProcessError) as exc:
        print(
            json.dumps({"reader_check": "failed", "allow_promotion": False, "reason": str(exc)}),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
