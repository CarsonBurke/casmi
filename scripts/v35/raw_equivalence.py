"""Differential CLI test of the staged V34 reader. No scorer or evaluation imports.

Freeze the reference once. Supply the reference file digest independently during
comparison. All inputs are synthetic. The two packages never run in this process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

BASE_PACKAGE = Path("data/tmp/v34_raw_reader_20261211/package")
BASE_SHA = "817be55c76e376667b01df75fb602bbbf364e9bcbf7ad3c794018fc1de5d67f1"
COLUMNS = ("raw", "conditional", "shared")
KEYS = ("slot", "molecule_id", "smiles", "n_scans")
DRAWINGS = (
    "CCCCCC(=O)O",
    "CCCC(=O)OCC",
    "CCC(=O)OCCC",
    "CCCC(C)C(=O)O",
    "CCC(C)CC(=O)O",
    "CC(C)CCC(=O)O",
    "CCC(CC)C(=O)O",
    "CC(C)(C)CC(=O)O",
    "CCC(C)(C)C(=O)O",
    "CC(C)C(C)C(=O)O",
    "CCCCC(=O)OC",
    "CCC(C)C(=O)OC",
    "CC(C)CC(=O)OC",
    "CC(C)(C)C(=O)OC",
    "CC(C)C(=O)OCC",
    "CCC(=O)OC(C)C",
    "CC(=O)OCCCC",
    "CC(=O)OC(C)CC",
    "CC(=O)OCC(C)C",
    "CC(=O)OC(C)(C)C",
    "O=COCCCCC",
    "O=COC(C)CCC",
    "O=COC(CC)CC",
    "O=COCC(C)CC",
)
REQUIRED = {
    "assets/config.json",
    "assets/forward.pt",
    "assets/conditional.json",
    "scripts/v33/issue_physical.py",
    "scripts/v33/physical_grid.py",
    "scripts/v34/slate_model.py",
    "casmi/v34/physical_grid.py",
    "casmi/forward/physics_v5.py",
    "casmi/v33/joint_forward_pairformer.py",
    "casmi/v33/async_pack.py",
    "casmi/v33/instance_packing.py",
    "casmi/v32/input.py",
    "raw_reader.py",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(root, identity):
    path = root / "manifest.json"
    require(not path.is_symlink() and digest(path) == identity, "Wrong external package digest")
    meta = json.loads(path.read_bytes())
    require(set(meta) == {"schema", "projection_base", "files"}, "Unexpected manifest fields")
    return meta


def closure(installed, base):
    require(installed["schema"] == base["schema"], "Wrong package schema")
    require(installed["projection_base"] == base["projection_base"], "Wrong projection revision")
    files, prior = installed["files"], base["files"]
    require(files.keys() >= REQUIRED, "Missing pinned dependency")
    require(not (files.keys() - prior.keys() - {"casmi/v34/serving.py"}), "Unexpected packaged payload")
    for name in files.keys() & prior.keys() - {"raw_reader.py"}:
        require(files[name] == prior[name], f"Modified pinned file {name}")


def verify(root, identity):
    meta = manifest(root, identity)
    closure(meta, manifest(BASE_PACKAGE, BASE_SHA))
    actual = {}
    for p in root.rglob("*"):
        require(not p.is_symlink(), f"Linked payload {p}")
        if p.is_file() and p != root / "manifest.json":
            actual[p.relative_to(root).as_posix()] = digest(p)
    require(meta["files"] == actual, "Package inventory drift")


def acquisition(owner, seq, *, size=7):
    negative = seq % 2 == 1
    pmz = 115.07645 if negative else 117.091
    masses = [27.023, 43.018, 57.034, 71.05, 73.029, 89.06, 99.08]
    masses += [13.29 + k * 0.697 for k in range(size - len(masses))]
    peaks = masses[:size] if size != 1 else [pmz]
    return {
        "molecule_id": owner,
        "instrument_type": ("timsTOF", "Orbitrap", "QTOF")[seq % 3],
        "precursor_mz": pmz,
        "adduct": "[M-H]-" if negative else "[M+H]+",
        "collision_energy_ev": float(12 + 3 * seq),
        "ms2_mzs": peaks,
        "ms2_normalized_intensities": [((i + 5) * (seq + 3) % 31 + 1) / 32 for i in range(len(peaks))],
    }


def fixture(*, wide=False):
    counts = {f"q{i}": (5 if i == 0 else 3) for i in range(20 if wide else 8)}
    raw = [
        acquisition(key, i + j, size=(7, 48, 49, 140)[(i + j) % 4])
        for i, (key, n) in enumerate(counts.items())
        for j in range(n)
    ]
    # Exact duplicate, valid scan without fragment peaks, singleton, no measured peaks.
    raw += [
        raw[0],
        acquisition("precursor", 2, size=1),
        acquisition("one", 0),
        acquisition("empty", 0, size=0),
    ]
    owners = [owner for _ in DRAWINGS for owner in counts]
    structures = [s for s in DRAWINGS for _ in counts]
    owners += ["q0", "one", "empty", "precursor", "precursor"]
    structures += [DRAWINGS[i] for i in (3, 0, 8, 2, 5)]
    counts.update(one=1, empty=0, precursor=1)
    return pl.DataFrame(raw), pl.DataFrame({"molecule_id": owners, "smiles": structures}), counts


def altered(obs, roster):
    """Preserve row identity and measured values, perturb every forbidden field independently."""
    obs = obs.with_columns(smiles=pl.lit("ignored"), truth_key=pl.lit("absent"), source=pl.lit("synthetic"))
    n = np.arange(len(roster))
    return obs, roster.with_columns(
        is_true=n % 3 == 0,
        is_c3=n % 4 == 0,
        prior=n.astype(float) * 1e4,
        ll_fwd=-n * 123.25,
        generated=n % 2 == 0,
        rank=n,
        pc_lit=n[::-1] ** 2,
        source=pl.Series(["writer" if i % 2 else "db" for i in n]),
    ).reverse()


def check_scores(scores, roster, counts):
    expected = roster.select("molecule_id", "smiles").with_row_index("slot")
    require(set(scores.columns) == {*KEYS, *COLUMNS}, "Output schema mismatch")
    require(scores.select("slot", "molecule_id", "smiles").equals(expected), "Lost or reordered slot")
    require(
        scores["n_scans"].to_list() == [counts[k] for k in expected["molecule_id"]], "Scan count mismatch"
    )
    seen, sums = {}, {}
    for _, owner, smi, n, *values in scores.select(*KEYS, *COLUMNS).iter_rows():
        if n == 0:
            require(values == [None] * len(COLUMNS), "Unmeasured query received evidence")
            continue
        require(all(v is not None and np.isfinite(v) for v in values), "Missing or nonfinite score")
        key = (owner, smi)
        if key in seen:
            require(values == seen[key], "Repeated slot has divergent scores")
        else:
            seen[key] = values
            sums.setdefault(owner, np.zeros(len(COLUMNS)))[:] += values
    for owner, total in sums.items():
        require(np.max(np.abs(total)) < 1e-9, f"Lost centering on {owner}")


def compare(old, new):
    require(old.schema == new.schema and old.select(KEYS).equals(new.select(KEYS)), "Slot or schema drift")
    result = {}
    for col in COLUMNS:
        a, b = old[col].to_numpy(), new[col].to_numpy()
        require(old[col].is_null().equals(new[col].is_null()), "Changed null pattern")
        live = ~old[col].is_null().to_numpy()
        changes = 0
        for owner in old["molecule_id"].unique():
            pos = (old["molecule_id"] == owner).to_numpy() & live
            changes += int(
                np.count_nonzero(np.argsort(-a[pos], kind="stable") != np.argsort(-b[pos], kind="stable"))
            )
        result[col] = {
            "changed": int(np.count_nonzero(a[live] != b[live])),
            "max_abs": float(np.abs(a[live] - b[live]).max(initial=0)),
            "rank_changes": changes,
        }
    require(all(r["changed"] == 0 for r in result.values()), f"Numerical drift: {result}")
    return result


def issue(root, identity, work, obs, roster, reason=None):
    # The child sees only the two current tables, the package and external caches.
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        wd = Path(tmp)
        obs.write_parquet(wd / "obs.parquet")
        roster.write_parquet(wd / "roster.parquet")
        out = wd / "scores.parquet"
        child = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(root / "raw_reader.py"),
                "--manifest-sha256",
                identity,
                "--spectra",
                "obs.parquet",
                "--roster",
                "roster.parquet",
                "--cache",
                str(work / "cache"),
                "--output",
                str(out),
                "--device",
                "cpu",
            ],
            cwd=wd,
            capture_output=True,
            text=True,
            env=dict(
                os.environ,
                CASMI_SRC=str(root),
                PYTHONPATH="",
                CUDA_VISIBLE_DEVICES="",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                POLARS_MAX_THREADS="1",
            ),
        )
        if reason is not None:
            require(
                child.returncode and not out.exists() and reason in child.stderr,
                f"Expected no scores with {reason!r}, got {child.returncode}: {child.stderr[-1800:]}",
            )
            return
        require(child.returncode == 0, f"CLI failed: {child.stderr[-2400:]}")
        scores = pl.read_parquet(out)
        require(
            json.loads(child.stdout) == {"slots": len(roster), "unsupported": scores["raw"].null_count()},
            "Incorrect coverage report",
        )
        return scores


def exercise(root, identity, work, *, wide):
    verify(root, identity)
    obs, roster, counts = fixture(wide=wide)
    baseline = issue(root, identity, work, obs, roster)
    check_scores(baseline, roster, counts)
    require(all(baseline[col].max() > 0 for col in COLUMNS), "Degenerate synthetic output")
    if wide:
        return baseline
    obs2, roster2 = altered(obs, roster)
    reverse = issue(root, identity, work, obs2, roster2)
    check_scores(reverse, roster2, counts)
    restored = reverse.reverse().with_columns(slot=baseline["slot"])
    compare(baseline, restored)
    empty = obs.filter(pl.col("molecule_id") == "empty")
    only = roster.filter(pl.col("molecule_id") == "empty")
    check_scores(issue(root, identity, work, empty, only), only, counts)
    issue(root, identity, work, obs, only, "Missing candidate roster")
    invalid = only.with_columns(smiles=pl.lit("C("))
    issue(root, identity, work, empty, invalid, "Unsupported molecule")
    issue(root, "0" * 64, work, obs, roster, "Changed raw-reader manifest")
    return baseline


def main(args):
    from casmi.compile_cache import grant
    from casmi.usage import Scope

    require(not args.wide or grant() >= 2, "Wide probe requires two granted CPUs")
    root = args.package.resolve()
    ref = args.reference.resolve()
    ref.parent.mkdir(parents=True, exist_ok=True)
    if args.freeze:
        require(
            args.identity == BASE_SHA and not ref.exists(),
            "Freeze requires a new file and the original package",
        )
    else:
        require(args.reference_sha256 and digest(ref) == args.reference_sha256, "Wrong frozen CLI output")
    with Scope(whole=True) as scope, tempfile.TemporaryDirectory(dir=ref.parent) as work:
        result = exercise(root, args.identity, Path(work), wide=args.wide)
        report = {"slots": len(result), "unsupported": result["raw"].null_count(), "package": args.identity}
        if args.freeze:
            result.write_parquet(ref)
        else:
            report["differential"] = compare(pl.read_parquet(ref), result)
    report["reference"] = digest(ref)
    report["usage"] = scope.report()
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=BASE_PACKAGE)
    parser.add_argument("--identity", default=BASE_SHA)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--wide", action="store_true")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--reference-sha256")
    main(parser.parse_args())
