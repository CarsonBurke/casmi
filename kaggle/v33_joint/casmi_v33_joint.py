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

from collections.abc import Collection
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

JOINT_CKPT_NAME = "joint_v33.pt"
MANIFEST_NAME = "v33_release_manifest.json"

INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working"))
TREE = Path(os.environ.get("CASMI_TREE", "/tmp/casmi_v33_joint"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(TREE / "numba_cache"))
os.environ.setdefault("CASMI_CACHE_ROOT", str(TREE / "cache"))

RERUN_ENV = "KAGGLE_IS_COMPETITION_RERUN"
COMMIT_STUB_ENV = "CASMI_COMMIT_STUB_ONLY"
DEFAULT_COMMIT_STUB_ONLY = True
TOP_K = 25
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
    if cp in py_tag.split(".") or "py3" in py_tag.split("."):
        if abi_tag in ("none", cp, "abi3"):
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


def _resolve_asset_prefer_dir(assets_dir: Path, filename: str, fallback_matches: list[Path]) -> Path | None:
    local = assets_dir / filename
    if local.exists():
        return local
    return fallback_matches[0] if fallback_matches else None


def _resolve_casmi_src_zip(assets_dir: Path, fallback_matches: list[Path]) -> Path:
    local_dir = assets_dir / "casmi_src"
    if local_dir.is_dir() and (local_dir / "casmi").is_dir():
        return local_dir
    local_zip = assets_dir / "casmi_src.zip"
    if local_zip.is_file():
        return local_zip
    return fallback_matches[0] if fallback_matches else local_zip


def _extract_casmi_src(zip_path: Path, manifest_path: Path | None, tree: Path) -> Path:
    if zip_path.is_dir() and (zip_path / "casmi").is_dir():
        src_dir = zip_path
    else:
        unpacked_dir = zip_path.parent / "casmi_src"
        if unpacked_dir.is_dir() and (unpacked_dir / "casmi").is_dir():
            src_dir = unpacked_dir
        else:
            src_dir = tree / "casmi_src"
            if src_dir.exists():
                shutil.rmtree(src_dir)
            src_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(src_dir)
    if manifest_path is not None and manifest_path.is_file():
        rel = json.loads(manifest_path.read_text(encoding="utf-8"))
        exp_sha = str(rel.get("git_head") or "").strip()
        sha_file = src_dir / "git_sha.txt"
        got_sha = sha_file.read_text(encoding="utf-8").strip() if sha_file.is_file() else ""
        if exp_sha:
            if not got_sha:
                raise RuntimeError(f"FAIL-CLOSED: casmi_src git_sha.txt missing in {src_dir} (expected {exp_sha})")
            if exp_sha != got_sha:
                raise RuntimeError(f"FAIL-CLOSED: casmi_src git_sha={got_sha} != manifest git_head={exp_sha}")
    return src_dir


def _resolve_reflib_v2(assets_dir: Path, fallback_matches: list[Path]) -> Path:
    if (assets_dir / "reflib_v2").is_dir():
        return assets_dir / "reflib_v2"
    if (assets_dir / "reflib_v2.npz").is_file():
        return assets_dir / "reflib_v2.npz"
    if fallback_matches:
        return fallback_matches[0].parent
    raise FileNotFoundError(f"FAIL-CLOSED: reflib_v2 missing under {assets_dir} and {INPUT}")


def _resolve_templates_store(assets_dir: Path, sketch_markers: list[Path]) -> Path:
    local = assets_dir / "reflib_v2_v10_sketches"
    if local.is_dir() and (local / "frag_sketch_32.npy").is_file():
        return local
    if sketch_markers:
        return sketch_markers[0].parent
    raise FileNotFoundError(
        f"FAIL-CLOSED: reflib_v2_v10_sketches (frag_sketch_32.npy) missing under {assets_dir} and {INPUT}"
    )


def _write_aligned_submission(raw_sub_csv: Path, sample_sub_csv: Path | None, final_sub_csv: Path) -> int:
    preds: dict[str, str] = {}
    if raw_sub_csv.is_file():
        with raw_sub_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                mid = str(row.get("molecule_id") or "").strip()
                smi = str(row.get("smiles") or "").strip()
                if mid and smi:
                    preds[mid] = smi

    fallback_str = ";".join(_FALLBACK_SMILES[:TOP_K])
    out_rows: list[tuple[str, str]] = []
    if sample_sub_csv is not None and sample_sub_csv.is_file():
        with sample_sub_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                mid = str(row.get("molecule_id") or "").strip()
                if mid:
                    out_rows.append((mid, preds.get(mid, fallback_str)))
    else:
        for mid, smi in preds.items():
            out_rows.append((mid, smi))

    final_sub_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = final_sub_csv.with_name(f".{final_sub_csv.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerows(out_rows)
    os.replace(tmp, final_sub_csv)
    return len(out_rows)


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
        "--chunk-size", "32",
        "--joint-batch-size", "1",
        "--pass1-max-inst", "1024",
        "--workers", "2",
    ]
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

    if single_gpu_only or n_gpus <= 1:
        cmd = [
            sys.executable,
            str(runner_script),
            *base_args,
            "--test-parquet", str(test_pq),
            "--output-csv", str(out_csv),
            "--device", "cuda" if n_gpus >= 1 else "cpu",
        ]
        res = subprocess.run(cmd, env=env, text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"Runner failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-2500:]}\nSTDERR:\n{res.stderr[-2500:]}"
            )
        stamp(f"Runner report (stdout): {res.stdout.strip()[-1500:]}")
        if res.stderr.strip():
            stamp(f"Runner log tail (stderr):\n{res.stderr.strip()[-1500:]}")
        return

    # 2xT4 automatic sharding by molecule_id
    df = pl.read_parquet(test_pq)
    mids = df["molecule_id"].unique(maintain_order=True).to_list()
    mid_sets = [set(mids[i::n_gpus]) for i in range(n_gpus)]
    procs: list[tuple[int, subprocess.Popen[str], Path]] = []
    shard_root = TREE / "shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    for gi in range(n_gpus):
        sdir = shard_root / f"gpu{gi}"
        sdir.mkdir(parents=True, exist_ok=True)
        spq = sdir / "test.parquet"
        df.filter(pl.col("molecule_id").is_in(list(mid_sets[gi]))).write_parquet(spq)
        scsv = sdir / "sub.csv"
        s_env = dict(env)
        s_env["CUDA_VISIBLE_DEVICES"] = str(gi)
        s_env["CASMI_CACHE_ROOT"] = str(sdir / "cache")
        cmd = [
            sys.executable,
            str(runner_script),
            *base_args,
            "--test-parquet", str(spq),
            "--output-csv", str(scsv),
            "--device", "cuda",
        ]
        stamp(f"Launching GPU {gi} shard ({len(mid_sets[gi])} molecules)")
        procs.append((gi, subprocess.Popen(cmd, env=s_env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE), scsv))

    merged_rows: list[tuple[str, str]] = []
    for gi, proc, scsv in procs:
        stdout, stderr = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"GPU {gi} shard failed (rc={proc.returncode}): {stderr[-2000:]}")
        stamp(f"GPU {gi} report (stdout): {stdout.strip()[-1200:]}")
        if stderr.strip():
            stamp(f"GPU {gi} log tail (stderr):\n{stderr.strip()[-1000:]}")
        with scsv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                merged_rows.append((row["molecule_id"], row["smiles"]))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerows(merged_rows)


def main() -> None:
    stamp("Starting CASMI v33-joint dedicated serving kernel")
    TREE.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)

    markers = _scan_input_markers(
        INPUT,
        {
            MANIFEST_NAME,
            JOINT_CKPT_NAME,
            "casmi_src.zip",
            "run_v33_serve.py",
            "spec2fp_v4_final.pt",
            "commit_stub_heavy_stress.parquet",
            "a1_priors_u8.npy",
            "frag_sketch_32.npy",
            "calibration.json",
            "group_mass.npy",
            "fp.npy",
            "test.parquet",
            "sample_submission.csv",
        },
    )
    if not markers[JOINT_CKPT_NAME]:
        raise FileNotFoundError(f"Could not find {JOINT_CKPT_NAME} under {INPUT}")
    joint_ckpt_path = markers[JOINT_CKPT_NAME][0]
    assets_dir = joint_ckpt_path.parent
    reflib_v2_path = _resolve_reflib_v2(assets_dir, markers["calibration.json"])
    templates_store_path = _resolve_templates_store(assets_dir, markers["frag_sketch_32.npy"])
    a1_priors_path = _resolve_asset_prefer_dir(assets_dir, "a1_priors_u8.npy", markers["a1_priors_u8.npy"])
    isomers_dir = markers["group_mass.npy"][0].parent if markers["group_mass.npy"] else None
    morgan2_dir = markers["fp.npy"][0].parent if markers["fp.npy"] else None
    test_pq = markers["test.parquet"][0] if markers["test.parquet"] else None
    sample_csv = markers["sample_submission.csv"][0] if markers["sample_submission.csv"] else None
    manifest_path = _resolve_asset_prefer_dir(assets_dir, MANIFEST_NAME, markers[MANIFEST_NAME])
    stress_pq = (
        _resolve_asset_prefer_dir(
            assets_dir, "commit_stub_heavy_stress.parquet", markers["commit_stub_heavy_stress.parquet"]
        )
        or (assets_dir / "commit_stub_heavy_stress.parquet")
    )
    zip_path = _resolve_casmi_src_zip(assets_dir, markers["casmi_src.zip"])
    runner_script = (
        _resolve_asset_prefer_dir(assets_dir, "run_v33_serve.py", markers["run_v33_serve.py"])
        or (assets_dir / "run_v33_serve.py")
    )

    stamp(
        f"Resolved assets={assets_dir} ckpt={joint_ckpt_path.name} reflib_v2={reflib_v2_path} "
        f"templates={templates_store_path} a1={a1_priors_path} isomers={isomers_dir} morgan2={morgan2_dir} test={test_pq}"
    )

    site_dir = _install_offline_wheels(assets_dir / "wheels", TREE)
    src_dir = _extract_casmi_src(zip_path, manifest_path, TREE)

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

    if test_pq is None:
        raise FileNotFoundError(f"Could not locate test.parquet under {INPUT}")

    stub_mode = _is_commit_stub()
    raw_sub = TREE / "raw_submission.csv"
    if stub_mode:
        stamp("COMMIT-STUB MODE: exercising 5 heaviest placeholder bags + 10-bag heavy/adduct stress parquet")
        stub_pq = _build_heavy_commit_stub_parquet(test_pq, TREE / "stub_input", n_heavy=5)
        stub_env = dict(env)
        stub_env["CASMI_RERUN_FAILSAFE"] = "0"
        _run_sharded_inference(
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

    n_written = _write_aligned_submission(raw_sub, sample_csv, WORK / "submission.csv")
    stamp(f"Published {WORK / 'submission.csv'} ({n_written} rows)")


if __name__ == "__main__":
    main()
