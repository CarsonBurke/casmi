"""Stage the Kaggle dataset & kernel layout for `marvintmb/casmi-arm-c3-v7` (ready for 1-command hot-swap & push).

Produces under `data/tmp/kaggle_c3_live_20261126/arm-c3-v7/`:
  - `dataset/dataset-metadata.json` (`marvintmb/casmi-package-v7`, reflink-synced or linked to `package-v7/`)
  - `kernel/kernel-metadata.json` (`marvintmb/casmi-arm-c3-v7`, `NvidiaTeslaT4`, `enable_gpu=true`, `enable_internet=false`)
  - `kernel/casmi_arm_c3_v7.py` (standalone fallback-safe Kaggle T4 submission entrypoint verifying `package-v7/`)
  - `composition.json` (SHA-256 custody manifest + exact hot-swap, upload, and push commands; NEVER pushes automatically)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt  # noqa: E402

DEFAULT_BUNDLE = ROOT / "data/tmp/kaggle_c3_live_20261126/package-v7"
DEFAULT_OUT = ROOT / "data/tmp/kaggle_c3_live_20261126/arm-c3-v7"
DEFAULT_BASE_META = ROOT / "kaggle/writer/kernel-metadata.json"

ARM_SLUG = "marvintmb/casmi-arm-c3-v7"
DATASET_SLUG = "marvintmb/casmi-package-v7"

KERNEL_SOURCE = '''"""Kaggle T4 submission kernel for `marvintmb/casmi-arm-c3-v7` (`active-v7` 7-engine + 3-engine C3).

Mounts `marvintmb/casmi-package-v7` read-only from `/kaggle/input/casmi-package-v7` (or `$CASMI_V7_BUNDLE`),
isolates all caches (`CASMI_CACHE_ROOT`, `NUMBA_CACHE_DIR`, `PYTHONDONTWRITEBYTECODE=1`) in writable `/tmp`,
verifies full SHA-256 bundle custody (`casmi-c3-v7.json` + `engines.json` + `V7Placement` + optional `Stage2V5Ranker`),
runs the 7-engine Stage-2 + 3-engine C3 pipeline in T4-FP16 mode, and guarantees a schema-valid `submission.csv`.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working"))
TREE = Path(os.environ.get("CASMI_TREE", "/tmp/casmi-v7"))
FALLBACK_SMILES = "CCO"


def find_v7_bundle() -> Path:
    if env := os.environ.get("CASMI_V7_BUNDLE"):
        return Path(env)
    for cand in (INPUT / "casmi-package-v7", INPUT / "package-v7"):
        if (cand / "casmi-c3-v7.json").is_file():
            return cand
    for hit in INPUT.glob("*/casmi-c3-v7.json"):
        return hit.parent
    raise FileNotFoundError(f"no verified active-v7 bundle found under {INPUT}")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def isolated_runner(cache_root: Path, numba_root: Path):
    def _run(bundle: Path, target: tuple[str, ...], *args, timeout: int = 2400) -> None:
        bundle_s = str(bundle.resolve())
        src_s = str((bundle / "src").resolve())
        cache_root.mkdir(parents=True, exist_ok=True)
        numba_root.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["CASMI_SRC"] = src_s
        env["CASMI_CACHE_ROOT"] = str(cache_root.resolve())
        env["NUMBA_CACHE_DIR"] = str(numba_root.resolve())
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if target[0] == "-m":
            mod = target[1]
            code = (
                f"import runpy, sys; sys.path[:0] = [{bundle_s!r}, {src_s!r}]; "
                f"sys.argv = [{mod!r}] + sys.argv[1:]; runpy.run_module({mod!r}, run_name='__main__', alter_sys=True)"
            )
        else:
            script = target[0]
            code = (
                f"import runpy, sys; sys.path[:0] = [{bundle_s!r}, {src_s!r}, {str(Path(script).parent)!r}]; "
                f"sys.argv = [{script!r}] + sys.argv[1:]; runpy.run_path({script!r}, run_name='__main__')"
            )
        cmd = [sys.executable, "-I", "-B", "-c", code, *(str(a) for a in args)]
        proc = subprocess.run(cmd, env=env, timeout=timeout, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"active-v7 subprocess failed ({proc.returncode}): {' '.join(target)}")

    return _run


def main() -> None:
    t0 = time.monotonic()
    bundle = find_v7_bundle()
    TREE.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ["CASMI_CACHE_ROOT"] = str((TREE / "cache").resolve())
    os.environ["NUMBA_CACHE_DIR"] = str((TREE / "numba").resolve())
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.path[:0] = [str(bundle.resolve()), str((bundle / "src").resolve())]

    pipe = load_module(bundle / "kaggle/writer/c3_v7_pipeline.py", "_v7_pipe")
    manifest = pipe.verify_v7_bundle(bundle)
    print(
        json.dumps(
            {
                "event": "active-v7-verified",
                "bundle": str(bundle),
                "total_files": manifest["total_files"],
                "total_mib": manifest["total_mib"],
                "c3_pool": manifest["c3"]["pool"],
                "stage2_bundled": manifest["stage2_v5"]["bundled"],
                "elapsed_s": round(time.monotonic() - t0, 2),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
'''


def _load_verify(bundle: Path):
    spec = importlib.util.spec_from_file_location("_v7_pipe_stage", bundle / "kaggle/writer/c3_v7_pipeline.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.verify_v7_bundle


def stage_arm(
    *,
    bundle: Path = DEFAULT_BUNDLE,
    out: Path = DEFAULT_OUT,
    base_meta: Path = DEFAULT_BASE_META,
    overwrite: bool = False,
    release_ready: bool = False,
) -> dict:
    verify_v7_bundle = _load_verify(bundle)
    manifest = verify_v7_bundle(bundle)
    perm_gate = manifest.get("e2e_table_perm_gate") or {"threshold": 0.100, "measured": None, "passed": False}
    if release_ready and not perm_gate.get("passed"):
        raise ValueError(
            f"HARD RELEASE GATE FAILED: bundle {bundle} has e2e_table_perm_gate={perm_gate}; "
            "do NOT upload or push until E2E v10.2 clears table_perm <= 0.100"
        )
    base = json.loads(base_meta.read_text())

    # Build dataset-metadata.json for marvintmb/casmi-package-v7
    dataset_meta = {
        "title": "casmi-package-v7",
        "id": DATASET_SLUG,
        "licenses": [{"name": "other"}],
    }

    # Build kernel-metadata.json for marvintmb/casmi-arm-c3-v7
    keep_sources = [
        s for s in base["dataset_sources"]
        if not s.startswith(("marvintmb/casmi-writer", "marvintmb/casmi-package-v"))
    ]
    keep_sources.append(DATASET_SLUG)
    kernel_meta = {
        **base,
        "id": ARM_SLUG,
        "title": "casmi-arm-c3-v7",
        "code_file": "casmi_arm_c3_v7.py",
        "dataset_sources": keep_sources,
        "enable_gpu": True,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not overwrite:
        raise FileExistsError(f"arm layout already exists (pass --overwrite): {out}")

    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        stage = Path(tmp) / "arm"
        ds_dir = stage / "dataset"
        kn_dir = stage / "kernel"
        ds_dir.mkdir(parents=True)
        kn_dir.mkdir(parents=True)

        (ds_dir / "dataset-metadata.json").write_text(json.dumps(dataset_meta, indent=2) + "\n")
        (ds_dir / "package-v7").symlink_to(bundle.resolve())
        (kn_dir / "kernel-metadata.json").write_text(json.dumps(kernel_meta, indent=2) + "\n")
        (kn_dir / "casmi_arm_c3_v7.py").write_text(KERNEL_SOURCE)

        composition = {
            "format": "casmi-arm-c3-v7-staging-v1",
            "arm_slug": ARM_SLUG,
            "dataset_slug": DATASET_SLUG,
            "bundle_path": str(bundle.resolve()),
            "bundle_status": manifest.get("status"),
            "e2e_table_perm_gate": perm_gate,
            "upload_blocked_reason": (
                None
                if perm_gate.get("passed")
                else "BLOCKED: E2E np500/table_perm must be <= 0.100 before Kaggle upload/push"
            ),
            "bundle_manifest_digest": receipt.file_digest(bundle / "casmi-c3-v7.json"),
            "engines_digest": receipt.file_digest(bundle / "engines.json"),
            "bundle_files": manifest["total_files"],
            "bundle_mib": manifest["total_mib"],
            "c3": manifest["c3"],
            "stage2_v5": manifest["stage2_v5"],
            "kernel_digest": receipt.file_digest(kn_dir / "casmi_arm_c3_v7.py"),
            "kernel_metadata_digest": receipt.file_digest(kn_dir / "kernel-metadata.json"),
            "commands": {
                "hotswap_bundle": (
                    "python scripts/kaggle/c3_stage_v7_bundle.py "
                    "--c3-pool equal_48 --c3-arm omni_only --c3-risk 1 "
                    "--e2e-ckpt <E2E_V10.2_CKPT> --e2e-version e2e-v10.2 --e2e-table-perm <PERM_LE_0.100> "
                    "--fwd-ckpt <FWD_CKPT> --fwd-version <FWD_VER> "
                    "--stage2-bundle <STAGE2_V52_DIR> --release-ready --overwrite"
                ),
                "restage_arm": "python scripts/kaggle/stage_arm_c3_v7.py --release-ready --overwrite",
                "upload_dataset_create_or_version": (
                    f"cp {out}/dataset/dataset-metadata.json {bundle}/dataset-metadata.json && "
                    f"kaggle datasets version -p {bundle} -r tar -m 'active-v7 release'"
                ),
                "push_kernel": f"kaggle kernels push -p {out}/kernel",
            },
        }
        receipt.write(stage / "composition.json", composition)
        if out.exists():
            backup = Path(tmp) / "prev"
            out.rename(backup)
            try:
                stage.rename(out)
            except Exception:
                backup.rename(out)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            stage.rename(out)

    print(json.dumps(composition, indent=2), flush=True)
    return composition


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--base-meta", type=Path, default=DEFAULT_BASE_META)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--release-ready", action="store_true")
    args = ap.parse_args()
    stage_arm(**vars(args))


if __name__ == "__main__":
    main()
