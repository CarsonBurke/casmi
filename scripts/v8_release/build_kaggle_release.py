"""Stage the minimal private Kaggle delta dataset (`marvintmb/casmi-v8-release-e0`, ~35 MB).

Reuses the 6 already-uploaded Kaggle datasets (`casmi-assets`, `casmi-isomers-morgan2`,
`casmi-torch-site`, `casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix`,
`casmi-writer-c2-slotfill-safe-nr`, `casmi-package-v7`) and uploads ONLY:
  - `src/casmi/` (latest merged `v8-release` code with T4 VRAM guards & Triton int64 fix),
  - `scripts/v8_release/{serve_v8_on_v7fix.py,run_v8_stage.py}`,
  - `model_bundle.json` (`e0_all3_fast_lean`),
  - `fwd45/ema_fixed.pt` (`Forward-v4.5` hybrid-DAG checkpoint, 30 MB),
  - `casmi-v8-release.json`, `casmi-release.json` (SHA-256 manifest), `dataset-metadata.json` (`isPrivate: true`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

DEFAULT_BUNDLE = Path(
    "/home/marvin/Documents/repositories/casmi/data/tmp/v8_release_20261129/ablations/e0_all3_fast_lean/model_bundle.json"
)
DEFAULT_FWD45 = Path(
    "/home/marvin/Documents/repositories/casmi/runs/forward/v45-hybrid-dag/ema_fixed.pt"
)
DEFAULT_OUT = Path("/home/marvin/Documents/repositories/casmi/data/kaggle/casmi-v8-release-e0")
DATASET_SLUG = "marvintmb/casmi-v8-release-e0"


def _sha256_file(path: Path) -> dict[str, object]:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "bytes": path.stat().st_size}


def _git_head(repo: Path) -> str:
    try:
        sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def _copy_src_tree(src_root: Path, dst_root: Path) -> int:
    count = 0
    for f in sorted(src_root.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(src_root)
        if "__pycache__" in rel.parts or f.suffix in {".pyc", ".pyo"}:
            continue
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        count += 1
    return count


def stage_dataset(
    *,
    repo_root: Path,
    bundle_json: Path,
    fwd45_ckpt: Path,
    out_dir: Path,
    dataset_slug: str = DATASET_SLUG,
    bundle_name: str = "e0_all3_fast_lean",
    fwd5_ckpt: Path | None = None,
    fwd6_ckpt: Path | None = None,
    e2e_v2_ckpt: Path | None = None,
    tc_v3_ckpt: Path | None = None,
) -> dict:
    if not bundle_json.is_file():
        raise FileNotFoundError(f"Missing bundle_json: {bundle_json}")
    if not fwd45_ckpt.is_file():
        raise FileNotFoundError(f"Missing fwd45_ckpt: {fwd45_ckpt}")

    # Verify bundle JSON has zero forbidden features (pc_sid / pc_sids)
    bundle_text = bundle_json.read_text()
    bundle_raw = json.loads(bundle_text)
    if "pc_sid" in bundle_text.lower():
        raise ValueError("Refusing to stage model_bundle.json referencing forbidden pc_sid token")

    staging = out_dir.with_name(f".{out_dir.name}.staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    # 1. Copy clean src/casmi/
    n_src = _copy_src_tree(repo_root / "src/casmi", staging / "src/casmi")
    if n_src < 50:
        raise RuntimeError(f"Unexpectedly few files copied from src/casmi: {n_src}")

    # 2. Copy serving scripts
    scripts_dst = staging / "scripts/v8_release"
    scripts_dst.mkdir(parents=True, exist_ok=True)
    for name in ("serve_v8_on_v7fix.py", "run_v8_stage.py"):
        src_p = repo_root / "scripts/v8_release" / name
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing serving script: {src_p}")
        shutil.copy2(src_p, scripts_dst / name)

    # 3. Copy model_bundle.json + Forward-v4.5 + optional v13 pure-physics checkpoints
    shutil.copy2(bundle_json, staging / "model_bundle.json")
    (staging / "fwd45").mkdir(parents=True, exist_ok=True)
    shutil.copy2(fwd45_ckpt, staging / "fwd45/ema_fixed.pt")
    extra_artifacts: dict[str, dict[str, object]] = {}
    for rel_dst, src_opt in (
        ("fwd5/ema_best.pt", fwd5_ckpt),
        ("fwd6b/ema_best.pt", fwd6_ckpt),
        ("e2e_v2/best.pt", e2e_v2_ckpt),
        ("tc_v3/ema_best.pt", tc_v3_ckpt),
    ):
        if src_opt is not None:
            if not src_opt.is_file():
                raise FileNotFoundError(f"Missing optional checkpoint for {rel_dst}: {src_opt}")
            dst_p = staging / rel_dst
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_opt, dst_p)
            extra_artifacts[rel_dst] = _sha256_file(dst_p)

    # 4. Write casmi-v8-release.json header
    header = {
        "format": "casmi-v8-release-delta-v1",
        "bundle_name": bundle_name,
        "bundle_version": bundle_raw.get("version", "v8-unify-v1"),
        "git_head": _git_head(repo_root),
        "e2e_tta_mode": "fast_v1",
        "e2e_v2_tta_mode": "fast_v2_step_e3_nan" if e2e_v2_ckpt is not None else None,
        "e2e_max_candidates": 96,
        "e2e_anchor": 16,
        "max_scans": 16,
        "top_k": 64,
        "artifacts": {
            "model_bundle.json": _sha256_file(staging / "model_bundle.json"),
            "fwd45/ema_fixed.pt": _sha256_file(staging / "fwd45/ema_fixed.pt"),
            **extra_artifacts,
            "scripts/v8_release/serve_v8_on_v7fix.py": _sha256_file(scripts_dst / "serve_v8_on_v7fix.py"),
            "scripts/v8_release/run_v8_stage.py": _sha256_file(scripts_dst / "run_v8_stage.py"),
        },
    }
    (staging / "casmi-v8-release.json").write_text(json.dumps(header, indent=2, sort_keys=True) + "\n")

    # 5. Write casmi-release.json (exact SHA-256 + byte count for EVERY file except metadata/manifest)
    files_map: dict[str, dict[str, object]] = {}
    total_bytes = 0
    for f in sorted(staging.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(staging).as_posix()
        if rel in {"casmi-release.json", "dataset-metadata.json"}:
            continue
        rec = _sha256_file(f)
        files_map[rel] = rec
        total_bytes += int(rec["bytes"])
    (staging / "casmi-release.json").write_text(json.dumps({"files": files_map}, indent=2, sort_keys=True) + "\n")

    # 6. Write private dataset-metadata.json
    meta = {
        "title": dataset_slug.split("/")[-1],
        "id": dataset_slug,
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": True,
    }
    (staging / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Atomic swap into out_dir
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    staging.rename(out_dir)

    summary = {
        "out_dir": str(out_dir),
        "dataset_slug": dataset_slug,
        "files": len(files_map),
        "src_files": n_src,
        "total_mb": round(total_bytes / 1e6, 2),
        "git_head": header["git_head"],
        "model_bundle_sha256": header["artifacts"]["model_bundle.json"]["sha256"],
        "fwd45_sha256": header["artifacts"]["fwd45/ema_fixed.pt"]["sha256"],
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--bundle-json", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--bundle-name", type=str, default="e0_all3_fast_lean")
    ap.add_argument("--fwd45-ckpt", type=Path, default=DEFAULT_FWD45)
    ap.add_argument("--fwd5-ckpt", type=Path, default=None)
    ap.add_argument("--fwd6-ckpt", type=Path, default=None)
    ap.add_argument("--e2e-v2-ckpt", type=Path, default=None)
    ap.add_argument("--tc-v3-ckpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--slug", type=str, default=DATASET_SLUG)
    args = ap.parse_args()
    stage_dataset(
        repo_root=args.repo.resolve(),
        bundle_json=args.bundle_json.resolve(),
        bundle_name=args.bundle_name,
        fwd45_ckpt=args.fwd45_ckpt.resolve(),
        fwd5_ckpt=args.fwd5_ckpt.resolve() if args.fwd5_ckpt is not None else None,
        fwd6_ckpt=args.fwd6_ckpt.resolve() if args.fwd6_ckpt is not None else None,
        e2e_v2_ckpt=args.e2e_v2_ckpt.resolve() if args.e2e_v2_ckpt is not None else None,
        tc_v3_ckpt=args.tc_v3_ckpt.resolve() if args.tc_v3_ckpt is not None else None,
        out_dir=args.out.resolve(),
        dataset_slug=args.slug,
    )


if __name__ == "__main__":
    main()
