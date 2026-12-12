#!/usr/bin/env python3
"""Kaggle 2xT4 Serving Kernel for ``v33-joint`` (``JointForwardPairformerV33``).

End-to-end offline serving:
  1. Discovers ``joint_v33.pt``, ``v33_release_manifest.json``, ``casmi_src.zip``, ``run_v33_serve.py``,
     ``reflib_v2/``, ``reflib_v2_v10_sketches/`` (auto-discovered whether co-staged inside
     ``casmi-v33-joint-assets`` or mounted separately as ``casmi-v33-reflib-sketches``),
     ``spec2fp_v4_final.pt``, ``isorefine_v11/``, ``a1_priors_u8.npy``, ``casmi-isomers-index``,
     ``casmi-isomers-morgan2``, ``test.parquet``, and ``sample_submission.csv``.
  2. Installs offline wheels (``rdkit``, ``ms_entropy``) and extracts ``casmi_src.zip`` with
     fail-closed ``git_sha.txt == manifest["git_head"]`` verification.
  3. Commit-stub quota guard: on non-rerun commit ONLY (never on ``KAGGLE_IS_COMPETITION_RERUN=1``),
     exercises the 5 heaviest placeholder ``molecule_id``s PLUS the bundled 10-bag
     ``commit_stub_heavy_stress.parquet`` with ``--strict-no-failsafe``; on competition rerun,
     shards automatically across all available GPUs (``2xT4``) and publishes atomic
     ``/kaggle/working/submission.csv`` aligned to ``sample_submission.csv``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Collection
from pathlib import Path

JOINT_CKPT_NAME = "joint_v33.pt"
MANIFEST_NAME = "v33_release_manifest.json"

INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working"))
TREE = Path(os.environ.get("CASMI_TREE", "/tmp/casmi_v33_joint"))

RERUN_ENV = "KAGGLE_IS_COMPETITION_RERUN"
COMMIT_STUB_ENV = "CASMI_COMMIT_STUB_ONLY"
DEFAULT_COMMIT_STUB_ONLY = True
TOP_K = 25
CHUNK_SIZE = 32
START = time.monotonic()

_FALLBACK_SMILES: tuple[str, ...] = (
    "O=C(O)c1ccccc1O",
    "O=C(O)c1cc(O)c(O)c(O)c1",
    "O=C(O)/C=C/c1ccc(O)c(O)c1",
    "COc1cc(/C=C/C(=O)O)ccc1O",
    "O=C(O)/C=C/c1ccc(O)cc1",
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21",
    "Oc1ccc(C2Oc3cc(O)cc(O)c3CC2O)cc1O",
    "O=c1ccc2ccc(O)cc2o1",
    "COc1cc2ccc(=O)oc2cc1O",
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)c(O)cc12",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "Cn1cnc2c1c(=O)[nH]c(=O)n2C",
    "O=C(O)c1ccc(O)c(O)c1",
    "COc1cc(C(=O)O)ccc1O",
    "COc1cc(C(=O)O)cc(OC)c1O",
    "O=C(O)c1ccc(O)cc1",
    "O=C(O)CC(O)(CC(=O)O)C(=O)O",
    "O=C(O)C(O)CC(=O)O",
    "O=C(O)CCC(=O)O",
    "O=C(O)C1(O)CC(O)C(O)C(O)C1",
    "O=C(O)C1=CC(O)C(O)C(O)C1",
)


def stamp(msg: str) -> None:
    print(f"[{time.monotonic() - START:7.1f}s] {msg}", flush=True)


def _is_competition_rerun() -> bool:
    return os.environ.get(RERUN_ENV, "").strip().lower() in {"1", "true", "yes"}


def _is_commit_stub() -> bool:
    if _is_competition_rerun():
        return False
    raw = os.environ.get(COMMIT_STUB_ENV, "").strip().lower()
    return bool(DEFAULT_COMMIT_STUB_ONLY) if not raw else (raw in {"1", "true", "yes"})


def _scan_input_markers(root: Path, wanted: Collection[str], max_depth: int = 6) -> dict[str, list[Path]]:
    wanted_set = set(wanted)
    found: dict[str, list[Path]] = {w: [] for w in wanted_set}
    root_path = Path(root)
    if not root_path.is_dir():
        return found
    seen_dirs: set[str] = set()
    seen_files: set[str] = set()

    def _walk(cur: Path, depth: int) -> None:
        try:
            real_dir = os.path.realpath(cur)
        except OSError:
            return
        if real_dir in seen_dirs:
            return
        seen_dirs.add(real_dir)
        try:
            with os.scandir(cur) as it:
                entries = sorted(it, key=lambda e: (e.is_symlink(), e.name))
        except OSError:
            return
        for ent in entries:
            name = ent.name
            if name in wanted_set:
                try:
                    if ent.is_file(follow_symlinks=True):
                        rfile = os.path.realpath(ent.path)
                        if rfile not in seen_files:
                            seen_files.add(rfile)
                            found[name].append(Path(ent.path))
                except OSError:
                    pass
            elif depth < max_depth:
                try:
                    if ent.is_dir(follow_symlinks=True):
                        _walk(Path(ent.path), depth + 1)
                except OSError:
                    pass

    _walk(root_path, 0)
    return found


def _wheel_matches_python(name: str, major: int, minor: int) -> bool:
    if not name.endswith(".whl"):
        return False
    parts = name[:-4].split("-")
    if len(parts) < 5:
        return False
    py_tag, abi_tag = parts[-3], parts[-2]
    cp = f"cp{major}{minor}"
    if (cp in py_tag.split(".") or "py3" in py_tag.split(".")) and abi_tag in ("none", cp, "abi3"):
        return True
    if abi_tag == "abi3" and py_tag.startswith("cp"):
        try:
            req_minor = int(py_tag[3:])
            if major == int(py_tag[2]) and minor >= req_minor:
                return True
        except ValueError:
            pass
    return False


def _install_offline_wheels(wheels_dir: Path, tree: Path) -> Path | None:
    if not wheels_dir.is_dir():
        return None
    major, minor = sys.version_info.major, sys.version_info.minor
    need: list[Path] = []
    for whl in sorted(wheels_dir.glob("*.whl")):
        if not _wheel_matches_python(whl.name, major, minor):
            continue
        pkg = whl.name.split("-")[0].lower()
        if pkg == "rdkit":
            try:
                import rdkit  # noqa: F401
                continue
            except ImportError:
                pass
        if pkg == "ms_entropy":
            try:
                import ms_entropy  # noqa: F401
                continue
            except ImportError:
                pass
        need.append(whl)
    if not need:
        return None
    site_dir = tree / "wheels_site"
    site_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--no-deps",
        "--target",
        str(site_dir),
        *[str(w) for w in need],
    ]
    stamp(f"Installing {len(need)} offline wheel(s): {[w.name for w in need]}")
    subprocess.run(cmd, check=True)
    return site_dir


def _check_file(path: Path, expected: str) -> None:
    if expected.startswith("size:"):
        if expected != f"size:{path.stat().st_size}":
            raise ValueError(f"Asset size mismatch for {path}")
    else:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Asset digest mismatch for {path}")


def _check_directory(root: Path, hashes: dict[str, str]) -> None:
    # A stale optional calibration or lookup table can change retrieval even
    # when every named required file still matches.
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
              and "__pycache__" not in p.parts and not p.name.startswith(".")}
    if not hashes or actual != {n for n in hashes if not Path(n).name.startswith(".")}:
        raise ValueError(f"Asset inventory mismatch for {root}")
    for name, expected in hashes.items():
        _check_file(root / name, expected)


def verify_release(
    assets_dir: Path, templates_store: Path, src_dir: Path, *, competition: bool = False,
    scan_selection: str | None = None,
    disable_alt_hyps: bool = False,
    precursor_physics: str | None = None,
) -> bool:
    """Check the files actually used by this kernel. Also called by local Gate 2."""
    release = json.loads((assets_dir / MANIFEST_NAME).read_text())
    if (scan_selection not in (None, "coverage-v1") or release.get("scan_selection") != scan_selection
            or (scan_selection is not None and "casmi/v33/scan_fusion.py" not in release["casmi_src_files"])):
        raise ValueError("Pre-cap scan selection differs from the staged policy or source closure")
    schema = "v33_joint_release.v2" if scan_selection is None else "v33_joint_release.v3"
    if type(disable_alt_hyps) is not bool or release.get("disable_alt_hyps", False) is not disable_alt_hyps:
        raise ValueError("Alternative precursors differ from the staged policy")
    if disable_alt_hyps:
        if "casmi/v33/precursor_policy.py" not in release["casmi_src_files"]:
            raise ValueError("Staged manifest lacks the declared-only precursor contract")
        schema = "v33_joint_release.v4"
    if release.get("precursor_physics") != precursor_physics or ("precursor_physics" in release) != (precursor_physics is not None):
        raise ValueError("Precursor physics differs from the staged policy")
    if precursor_physics is not None:
        required_sources = {
            "casmi/v33/precursor_policy.py", "casmi/v33/pass1.py", "casmi/v33/serve_pipeline.py",
            "casmi/v32/c3.py", "casmi/v32/retrieval.py", "casmi/retrieval/precursor_hypotheses.py",
        }
        if disable_alt_hyps or precursor_physics != "observed-ion-v1" or not required_sources <= release["casmi_src_files"].keys():
            raise ValueError("Unsupported precursor physics policy or source closure")
        schema = "v33_joint_release.v5"
    diagnostic = release["schema_version"] == schema + ".diagnostic"
    if not diagnostic and release["schema_version"] != schema:
        raise ValueError("Restage v33 assets with the complete release manifest for the requested policies")
    ckpt = release["joint_ckpt_meta"]
    if ckpt.get("precursor_physics") and ckpt["precursor_physics"] != precursor_physics:
        raise ValueError("Checkpoint and staged precursor physics differ")
    if not diagnostic and (ckpt.get("gates_passed", True) is not True or ckpt.get("failed_gates", []) != []):
        raise ValueError("Joint validation gates failed for this release")
    if diagnostic and competition:
        raise ValueError("Diagnostic packages cannot run competition inference")
    _check_file(assets_dir / "run_v33_serve.py", release["run_v33_serve_sha256"])
    bundle = assets_dir / "casmi_src.zip"
    if bundle.is_file():
        _check_file(bundle, release["casmi_src_zip_sha256"])
    _check_directory(src_dir, release["casmi_src_files"])
    if not release["git_head"] or (src_dir / "git_sha.txt").read_text().strip() != release["git_head"]:
        raise ValueError("Release and source revisions differ")
    assets = release["asset_files"]
    wheels = {f"wheels/{p.name}" for p in (assets_dir / "wheels").glob("*.whl")}
    required = {
        JOINT_CKPT_NAME, "spec2fp_v4_final.pt", "curated_prior_v2.parquet",
        "curated_missing_structures_v2.parquet", "brics_synthon_index.pkl", "isorefine_v11/best.pt",
        "isorefine_v11/specuni_ema_stage2b.pt", "a1_priors_u8.npy", "commit_stub_heavy_stress.parquet",
    }
    if not wheels or assets.keys() != required | wheels or assets[JOINT_CKPT_NAME] != release["joint_ckpt_sha256"]:
        raise ValueError("Release asset list or checkpoint binding mismatch")
    for name, expected in assets.items():
        _check_file(assets_dir / name, expected)
    _check_directory(assets_dir / "reflib_v2", release["reflib_v2_files"])
    _check_directory(templates_store, release["templates_store_files"])
    expected = [release["run_v33_serve_sha256"], release["joint_ckpt_sha256"]]
    for key in ("asset_files", "reflib_v2_files", "templates_store_files", "casmi_src_files"):
        expected.extend(release[key].values())
    frozen = release["from_git_head"] is True and all(len(h) == 64 for h in expected)
    if competition and (not frozen or not ckpt["used_ema"] or int(ckpt["step"] or 0) <= 0):
        raise ValueError("Competition inference requires a frozen release and trained EMA weights")
    return frozen and not diagnostic


def _extract_casmi_src(assets_dir: Path, tree: Path) -> Path:
    bundle = assets_dir / "casmi_src.zip"
    if not bundle.is_file():
        # Kaggle can unpack uploaded archives into a sibling directory.
        return assets_dir / "casmi_src"
    src_dir = Path(tempfile.mkdtemp(prefix="casmi_src_", dir=tree))
    with zipfile.ZipFile(bundle, "r") as zf:
        zf.extractall(src_dir)
    return src_dir


def _resolve_templates_store(assets_dir: Path, sketch_markers: list[Path]) -> Path:
    local = assets_dir / "reflib_v2_v10_sketches"
    if local.is_dir() and (local / "frag_sketch_32.npy").is_file():
        return local
    if sketch_markers:
        return sketch_markers[0].parent
    raise FileNotFoundError(
        f"FAIL-CLOSED: reflib_v2_v10_sketches (frag_sketch_32.npy) missing under {assets_dir} and {INPUT}"
    )


def _read_predictions(path: Path, expected: list[str] | None = None) -> dict[str, str]:
    """Require the complete shard. A duplicate must never mask a dropped query."""
    preds = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = csv.DictReader(fh)
        if rows.fieldnames != ["molecule_id", "smiles"]:
            raise ValueError(f"Unexpected prediction schema in {path}")
        for row in rows:
            mid = str(row["molecule_id"] or "").strip()
            smis = [s.strip() for s in (row["smiles"] or "").split(";")]
            if not mid or mid in preds or None in row:
                raise ValueError(f"Missing, malformed or duplicate molecule ID {mid!r} in {path}")
            if len(smis) != TOP_K or not all(smis) or len(set(smis)) != TOP_K:
                raise ValueError(f"{mid}: invalid prediction width or duplicate drawing")
            preds[mid] = ";".join(smis)
    if not preds or (expected is not None and list(preds) != expected):
        raise ValueError(f"Prediction roster mismatch in {path}")
    return preds


def _publish(rows: list[tuple[str, str]], destination: Path) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerows(rows)
    os.replace(tmp, destination)
    return len(rows)


def _write_aligned_submission(
    raw_sub_csv: Path, sample_sub_csv: Path | None, final_sub_csv: Path, *, commit_stub: bool = False,
) -> int:
    preds = _read_predictions(raw_sub_csv)
    if sample_sub_csv is None:
        return _publish(list(preds.items()), final_sub_csv)
    with sample_sub_csv.open("r", encoding="utf-8", newline="") as fh:
        roster = [str(row["molecule_id"] or "").strip() for row in csv.DictReader(fh)]
    if not all(roster) or len(set(roster)) != len(roster) or not preds.keys() <= set(roster):
        raise ValueError("Invalid or incompatible sample submission roster")
    if not commit_stub and len(preds) != len(roster):
        raise ValueError("A full rerun cannot pad missing molecule IDs")
    # Commit mode intentionally predicts just the heaviest placeholder queries.
    fallback = ";".join(_FALLBACK_SMILES[:TOP_K])
    return _publish([(mid, preds.get(mid, fallback)) for mid in roster], final_sub_csv)


def _shard_rosters(mids: list[str], n_gpus: int) -> list[list[str]]:
    """IsoRefine draws and Pass-1 packing depend on the other molecules in a serving chunk."""
    if not mids or len(set(mids)) != len(mids) or not all(mids):
        raise ValueError("Empty or ambiguous raw roster")
    workers = max(1, min(n_gpus, (len(mids) + CHUNK_SIZE - 1) // CHUNK_SIZE))
    chunks = [[] for _ in range(workers)]
    for i, start in enumerate(range(0, len(mids), CHUNK_SIZE)):
        chunks[i % workers].extend(mids[start:start + CHUNK_SIZE])
    return chunks


def _build_heavy_commit_stub_parquet(test_pq: Path, stub_dir: Path, n_heavy: int = 5) -> Path:
    import polars as pl

    df = pl.read_parquet(test_pq)
    heavy_mids = (
        df.group_by("molecule_id")
        .agg(pl.col("precursor_mz").max().alias("max_pmz"))
        .sort("max_pmz", descending=True)
        .head(n_heavy)
    )
    mids_list = heavy_mids["molecule_id"].to_list()
    max_pmzs = [round(float(v), 2) for v in heavy_mids["max_pmz"].to_list()]
    stamp(f"Selected {len(mids_list)} heaviest placeholder commit-stub bags (max precursor_mz={max_pmzs})")
    stub_dir.mkdir(parents=True, exist_ok=True)
    stub_pq = stub_dir / "test.parquet"
    df.filter(pl.col("molecule_id").is_in(mids_list)).write_parquet(stub_pq)
    return stub_pq


def _run_sharded_inference(
    *,
    runner_script: Path,
    assets_dir: Path,
    joint_ckpt_path: Path,
    reflib_v2_path: Path,
    templates_store_path: Path | None,
    a1_priors_path: Path | None,
    isomers_dir: Path | None,
    morgan2_dir: Path | None,
    test_pq: Path,
    out_csv: Path,
    env: dict[str, str],
    single_gpu_only: bool = False,
    strict_no_failsafe: bool = False,
    scan_selection: str | None = None,
    disable_alt_hyps: bool = False,
    precursor_physics: str | None = None,
) -> None:
    import polars as pl
    import torch

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    stamp(f"Detected {n_gpus} CUDA device(s); single_gpu_only={single_gpu_only}; strict={strict_no_failsafe}")

    base_args = [
        "--joint-ckpt", str(joint_ckpt_path),
        "--spec2fp-ckpt", str(assets_dir / "spec2fp_v4_final.pt"),
        "--reflib-v2", str(reflib_v2_path),
        "--curated-prior", str(assets_dir / "curated_prior_v2.parquet"),
        "--curated-missing", str(assets_dir / "curated_missing_structures_v2.parquet"),
        "--brics-index", str(assets_dir / "brics_synthon_index.pkl"),
        "--isorefine-ckpt", str(assets_dir / "isorefine_v11" / "best.pt"),
        "--isorefine-trunk-ckpt", str(assets_dir / "isorefine_v11" / "specuni_ema_stage2b.pt"),
        "--isorefine-max-candidates", "32",
        "--ppm-sigma-floor", "2.0",
        "--pin-ppm-cal",
        "--max-db-candidates", "256",
        "--max-candidates", "608",
        "--amp-dtype", "auto",
        "--chunk-size", str(CHUNK_SIZE),
        "--joint-batch-size", "1",
        "--pass1-max-inst", "1024",
        "--workers", "2",
    ]
    if precursor_physics:
        base_args.extend(["--precursor-physics", precursor_physics])
    if disable_alt_hyps:
        base_args.append("--disable-alt-hyps")
    if scan_selection is not None:
        base_args.extend(["--scan-selection", scan_selection])
    if templates_store_path is not None:
        base_args.extend(["--templates-store", str(templates_store_path)])
    if strict_no_failsafe:
        base_args.append("--strict-no-failsafe")
    if a1_priors_path is not None:
        base_args.extend(["--a1-priors", str(a1_priors_path)])
    if isomers_dir is not None:
        base_args.extend(["--isomers-index-dir", str(isomers_dir)])
    if morgan2_dir is not None:
        base_args.extend(["--isomers-morgan2-dir", str(morgan2_dir)])

    from concurrent.futures import ThreadPoolExecutor

    ids = pl.read_parquet(test_pq, columns=["molecule_id"])["molecule_id"].unique(maintain_order=True)
    mids = [str(m or "").strip() for m in ids]
    rosters = _shard_rosters(mids, 1 if single_gpu_only else n_gpus)
    data = pl.read_parquet(test_pq) if len(rosters) > 1 else None
    visible = env.get("CUDA_VISIBLE_DEVICES", "").split(",")

    def run_shard(index: int) -> dict[str, str]:
        roster = rosters[index]
        shard = TREE / f"gpu{index}"
        shard.mkdir(parents=True, exist_ok=True)
        shard_env = dict(env)
        if n_gpus:
            shard_env["CUDA_VISIBLE_DEVICES"] = visible[index] if visible[0] else str(index)
        shard_env["CASMI_CACHE_ROOT"] = str(shard / "cache")
        spq = test_pq
        if data is not None:
            spq = shard / "test.parquet"
            data.filter(pl.col("molecule_id").cast(pl.String).str.strip_chars().is_in(roster)).write_parquet(spq)
        scsv = shard / "predictions.csv"
        scsv.unlink(missing_ok=True)
        cmd = [
            sys.executable, str(runner_script), *base_args, "--test-parquet", str(spq),
            "--output-csv", str(scsv), "--device", "cuda" if n_gpus else "cpu",
        ]
        stamp(f"Launching shard {index} ({len(roster)} molecules)")
        # Drain each child independently. A log-heavy second GPU cannot stall behind the first.
        with tempfile.TemporaryFile(dir=shard) as log:
            proc = subprocess.run(cmd, env=shard_env, stdout=log, stderr=subprocess.STDOUT)
            log.seek(max(0, log.tell() - 3000))
            tail = log.read().decode(errors="replace")
        if proc.returncode:
            raise RuntimeError(f"Shard {index} failed (rc={proc.returncode}): {tail}")
        stamp(f"Shard {index} report: {tail}")
        return _read_predictions(scsv, roster)

    if len(rosters) == 1:
        predictions = run_shard(0)
    else:
        with ThreadPoolExecutor(max_workers=len(rosters)) as pool:
            predictions = {mid: smis for rows in pool.map(run_shard, range(len(rosters))) for mid, smis in rows.items()}
    _publish([(mid, predictions[mid]) for mid in mids], out_csv)


def main() -> None:
    stamp("Starting CASMI v33-joint dedicated serving kernel")
    TREE.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)

    markers = _scan_input_markers(
        INPUT,
        {
            JOINT_CKPT_NAME,
            "frag_sketch_32.npy",
            "group_mass.npy",
            "fp.npy",
            "test.parquet",
            "sample_submission.csv",
        },
    )
    for name in (JOINT_CKPT_NAME, "group_mass.npy", "fp.npy", "test.parquet"):
        if len(markers[name]) != 1:
            raise ValueError(f"Expected exactly one {name} under {INPUT}, got {markers[name]}")
    if len(markers["sample_submission.csv"]) > 1:
        raise ValueError("Ambiguous sample submission")
    joint_ckpt_path = markers[JOINT_CKPT_NAME][0]
    assets_dir = joint_ckpt_path.parent
    reflib_v2_path = assets_dir / "reflib_v2"
    templates_store_path = _resolve_templates_store(assets_dir, markers["frag_sketch_32.npy"])
    a1_priors_path = assets_dir / "a1_priors_u8.npy"
    isomers_dir = markers["group_mass.npy"][0].parent
    morgan2_dir = markers["fp.npy"][0].parent
    test_pq = markers["test.parquet"][0]
    sample_csv = markers["sample_submission.csv"][0] if markers["sample_submission.csv"] else None
    stress_pq = assets_dir / "commit_stub_heavy_stress.parquet"
    runner_script = assets_dir / "run_v33_serve.py"

    stamp(
        f"Resolved assets={assets_dir} ckpt={joint_ckpt_path.name} reflib_v2={reflib_v2_path} "
        f"templates={templates_store_path} a1={a1_priors_path} isomers={isomers_dir} morgan2={morgan2_dir} test={test_pq}"
    )

    stub_mode = _is_commit_stub()
    src_dir = _extract_casmi_src(assets_dir, TREE)
    release = json.loads((assets_dir / MANIFEST_NAME).read_text())
    scan_selection = release.get("scan_selection")
    disable_alt_hyps = release.get("disable_alt_hyps", False)
    precursor_physics = release.get("precursor_physics")
    verify_release(
        assets_dir, templates_store_path, src_dir, competition=not stub_mode,
        scan_selection=scan_selection, disable_alt_hyps=disable_alt_hyps, precursor_physics=precursor_physics,
    )
    site_dir = _install_offline_wheels(assets_dir / "wheels", TREE)

    py_paths = [str(src_dir)]
    if site_dir is not None:
        py_paths.append(str(site_dir))
    if os.environ.get("PYTHONPATH"):
        py_paths.append(os.environ["PYTHONPATH"])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    env["CASMI_SRC"] = str(src_dir)
    env["NUMBA_CACHE_DIR"] = str(TREE / "numba_cache")
    env["CASMI_CACHE_ROOT"] = str(TREE / "cache")

    raw_sub = TREE / "raw_submission.csv"
    if stub_mode:
        stamp("COMMIT-STUB MODE: exercising 5 heaviest placeholder bags + 10-bag heavy/adduct stress parquet")
        stub_pq = _build_heavy_commit_stub_parquet(test_pq, TREE / "stub_input", n_heavy=5)
        stub_env = dict(env)
        stub_env["CASMI_RERUN_FAILSAFE"] = "0"
        _run_sharded_inference(
            scan_selection=scan_selection, disable_alt_hyps=disable_alt_hyps, precursor_physics=precursor_physics,
            runner_script=runner_script,
            assets_dir=assets_dir,
            joint_ckpt_path=joint_ckpt_path,
            reflib_v2_path=reflib_v2_path,
            templates_store_path=templates_store_path,
            a1_priors_path=a1_priors_path,
            isomers_dir=isomers_dir,
            morgan2_dir=morgan2_dir,
            test_pq=stub_pq,
            out_csv=raw_sub,
            env=stub_env,
            single_gpu_only=True,
            strict_no_failsafe=True,
        )
        if stress_pq.is_file():
            stress_dir = TREE / "stub_heavy_stress_input"
            stress_dir.mkdir(parents=True, exist_ok=True)
            stress_test_pq = stress_dir / "test.parquet"
            shutil.copy2(stress_pq, stress_test_pq)
            stamp(f"COMMIT-STUB STRESS: running 10-bag heavy/adduct stress parquet ({stress_pq.name})")
            _run_sharded_inference(
                scan_selection=scan_selection, disable_alt_hyps=disable_alt_hyps, precursor_physics=precursor_physics,
                runner_script=runner_script,
                assets_dir=assets_dir,
                joint_ckpt_path=joint_ckpt_path,
                reflib_v2_path=reflib_v2_path,
                templates_store_path=templates_store_path,
                a1_priors_path=a1_priors_path,
                isomers_dir=isomers_dir,
                morgan2_dir=morgan2_dir,
                test_pq=stress_test_pq,
                out_csv=TREE / "stub_heavy_stress_sub.csv",
                env=stub_env,
                single_gpu_only=True,
                strict_no_failsafe=True,
            )
        else:
            raise FileNotFoundError(f"FAIL-CLOSED: commit_stub_heavy_stress.parquet missing at {stress_pq}")
    else:
        stamp("FULL COMPETITION RERUN MODE: running full v33-joint serving")
        _run_sharded_inference(
            scan_selection=scan_selection, disable_alt_hyps=disable_alt_hyps, precursor_physics=precursor_physics,
            runner_script=runner_script,
            assets_dir=assets_dir,
            joint_ckpt_path=joint_ckpt_path,
            reflib_v2_path=reflib_v2_path,
            templates_store_path=templates_store_path,
            a1_priors_path=a1_priors_path,
            isomers_dir=isomers_dir,
            morgan2_dir=morgan2_dir,
            test_pq=test_pq,
            out_csv=raw_sub,
            env=env,
            single_gpu_only=False,
            strict_no_failsafe=False,
        )

    n_written = _write_aligned_submission(raw_sub, sample_csv, WORK / "submission.csv", commit_stub=stub_mode)
    stamp(f"Published {WORK / 'submission.csv'} ({n_written} rows)")


if __name__ == "__main__":
    main()
