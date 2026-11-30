"""Stage the private `v9-release` Kaggle delta dataset (`marvintmb/casmi-v9-release`).

Reuses the 6 already-uploaded Kaggle datasets (`casmi-assets`, `casmi-isomers-morgan2`,
`casmi-torch-site`, `casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix`,
`casmi-writer-c2-slotfill-safe-nr`, `casmi-package-v7`) and uploads ONLY:
  - `src/casmi/` (with `FormulaHead +-20ppm` rescue, `FormulaConstrainedGrammar`,
    and T4-safe live FP16 `SpecUni` adapter `serve_specuni.py` with `max_frags_per_unit=120_000`),
  - `scripts/v8_release/{serve_v8_on_v7fix.py,run_v8_stage.py}`,
  - `scripts/v9_release/run_v9_stage.py`,
  - `model_bundle.json` (winning `v9` decision bundle),
  - `specuni/v2/ema_stage2b.pt`, `specuni/v3/ema_stage2b.pt` (+ `specuni/v4/ema_stage2b.pt` in `clean_su234`),
  - `fwd45/ema_fixed.pt` + `fwd5/ema_fixed.pt` (in `hybrid_e0_fwd5_su23`),
  - `casmi-v9-release.json`, `casmi-release.json` (SHA-256 manifest), `dataset-metadata.json` (`isPrivate: true`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/home/marvin/Documents/repositories/casmi")
DEFAULT_HYBRID_BUNDLE = (
    ROOT / "data/tmp/v9_release_20261130/ablations/v9_lean_e0_fwd5_su23_sep_direct/model_bundle.json"
)
DEFAULT_CLEAN_BUNDLE = (
    ROOT / "data/tmp/v9_release_20261130/ablations/v9_clean_su234_s2anchor/model_bundle.json"
)
DEFAULT_FWD45 = ROOT / "runs/forward/v45-hybrid-dag/ema_fixed.pt"
DEFAULT_FWD5 = ROOT / "runs/forward/v5-physics-v3/ema_fixed.pt"
DEFAULT_SU2 = ROOT / "runs/specuni/v2_rag6ep/ema_stage2b.pt"
DEFAULT_SU3 = ROOT / "runs/specuni/v3_rag6ep/ema_stage2b.pt"
DEFAULT_SU4 = ROOT / "runs/specuni/v4_rag6ep/ema_stage2b.pt"
DEFAULT_OUT = ROOT / "data/kaggle/casmi-v9-release"
DATASET_SLUG = "marvintmb/casmi-v9-release"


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


def stage_v9_dataset(
    *,
    repo_root: Path,
    serve_mode: str,
    bundle_json: Path,
    specuni_ckpts: list[tuple[str, Path]],
    out_dir: Path,
    fwd45_ckpt: Path | None = None,
    fwd5_ckpt: Path | None = None,
    dataset_slug: str = DATASET_SLUG,
) -> dict:
    if serve_mode not in {"clean_su234", "hybrid_e0_fwd5_su23"}:
        raise ValueError(f"Unsupported serve_mode: {serve_mode}")
    if not bundle_json.is_file():
        raise FileNotFoundError(f"Missing bundle_json: {bundle_json}")
    bundle_text = bundle_json.read_text()
    bundle_raw = json.loads(bundle_text)
    if "pc_sid" in bundle_text.lower():
        raise ValueError("Refusing to stage model_bundle.json referencing forbidden pc_sid token")
    for tag, p in specuni_ckpts:
        if not p.is_file():
            raise FileNotFoundError(f"Missing SpecUni checkpoint ({tag}): {p}")
    if serve_mode == "hybrid_e0_fwd5_su23":
        if fwd45_ckpt is None or not fwd45_ckpt.is_file():
            raise FileNotFoundError(f"Missing fwd45_ckpt: {fwd45_ckpt}")
        if fwd5_ckpt is not None and not fwd5_ckpt.is_file():
            raise FileNotFoundError(f"Missing fwd5_ckpt: {fwd5_ckpt}")

    staging = out_dir.with_name(f".{out_dir.name}.staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    # 1. Copy clean src/casmi/
    n_src = _copy_src_tree(repo_root / "src/casmi", staging / "src/casmi")
    if n_src < 50:
        raise RuntimeError(f"Unexpectedly few files copied from src/casmi: {n_src}")

    # 2. Copy serving scripts
    for rel_p in (
        "scripts/v8_release/serve_v8_on_v7fix.py",
        "scripts/v8_release/run_v8_stage.py",
        "scripts/v9_release/run_v9_stage.py",
    ):
        src_p = repo_root / rel_p
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing serving script: {src_p}")
        dst_p = staging / rel_p
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)

    # 3. Copy model_bundle.json + checkpoints
    shutil.copy2(bundle_json, staging / "model_bundle.json")
    artifacts: dict[str, dict[str, object]] = {
        "model_bundle.json": _sha256_file(staging / "model_bundle.json"),
        "scripts/v8_release/serve_v8_on_v7fix.py": _sha256_file(staging / "scripts/v8_release/serve_v8_on_v7fix.py"),
        "scripts/v9_release/run_v9_stage.py": _sha256_file(staging / "scripts/v9_release/run_v9_stage.py"),
    }
    specuni_relpaths: list[str] = []
    for tag, ckpt_p in specuni_ckpts:
        rel = f"specuni/{tag}/ema_stage2b.pt"
        dst = staging / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_p, dst)
        specuni_relpaths.append(rel)
        artifacts[rel] = _sha256_file(dst)

    fwd45_rel = None
    fwd5_rel = None
    if serve_mode == "hybrid_e0_fwd5_su23":
        assert fwd45_ckpt is not None
        fwd45_rel = "fwd45/ema_fixed.pt"
        (staging / "fwd45").mkdir(parents=True, exist_ok=True)
        shutil.copy2(fwd45_ckpt, staging / fwd45_rel)
        artifacts[fwd45_rel] = _sha256_file(staging / fwd45_rel)
        if fwd5_ckpt is not None:
            fwd5_rel = "fwd5/ema_fixed.pt"
            (staging / "fwd5").mkdir(parents=True, exist_ok=True)
            shutil.copy2(fwd5_ckpt, staging / fwd5_rel)
            artifacts[fwd5_rel] = _sha256_file(staging / fwd5_rel)

    # 4. Write casmi-v9-release.json header
    header = {
        "format": "casmi-v9-release-delta-v1",
        "serve_mode": serve_mode,
        "bundle_name": bundle_json.parent.name,
        "bundle_version": bundle_raw.get("version", "v8-unify-v1"),
        "git_head": _git_head(repo_root),
        "specuni_relpaths": specuni_relpaths,
        "specuni_chunk_k": 32,
        "specuni_tta": False,
        "fwd45_relpath": fwd45_rel,
        "fwd5_relpath": fwd5_rel,
        "e2e_tta_mode": "fast_v1",
        "e2e_max_candidates": 64,
        "e2e_anchor": 16,
        "max_scans": 16,
        "top_k": 64,
        "formula_rescue": {"enabled": True, "tol_ppm": 20.0, "top_k": 3, "min_prob": 0.05},
        "constrained_grammar": {"strict_smiles": "constrained", "temperature": 1.15},
        "artifacts": artifacts,
    }
    (staging / "casmi-v9-release.json").write_text(json.dumps(header, indent=2, sort_keys=True) + "\n")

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

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    staging.rename(out_dir)

    summary = {
        "out_dir": str(out_dir),
        "dataset_slug": dataset_slug,
        "serve_mode": serve_mode,
        "files": len(files_map),
        "src_files": n_src,
        "total_mb": round(total_bytes / 1e6, 2),
        "git_head": header["git_head"],
        "model_bundle_sha256": header["artifacts"]["model_bundle.json"]["sha256"],
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--serve-mode", choices=("clean_su234", "hybrid_e0_fwd5_su23"), default="hybrid_e0_fwd5_su23")
    ap.add_argument("--bundle-json", type=Path, default=None)
    ap.add_argument("--fwd45-ckpt", type=Path, default=DEFAULT_FWD45)
    ap.add_argument("--fwd5-ckpt", type=Path, default=DEFAULT_FWD5)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--slug", type=str, default=DATASET_SLUG)
    args = ap.parse_args()

    if args.serve_mode == "clean_su234":
        bundle = args.bundle_json or DEFAULT_CLEAN_BUNDLE
        su_list = [("v2", DEFAULT_SU2), ("v3", DEFAULT_SU3), ("v4", DEFAULT_SU4)]
        f45 = f5 = None
    else:
        bundle = args.bundle_json or DEFAULT_HYBRID_BUNDLE
        su_list = [("v2", DEFAULT_SU2), ("v3", DEFAULT_SU3)]
        f45 = args.fwd45_ckpt.resolve() if args.fwd45_ckpt is not None else None
        f5 = args.fwd5_ckpt.resolve() if args.fwd5_ckpt is not None else None

    stage_v9_dataset(
        repo_root=args.repo.resolve(),
        serve_mode=args.serve_mode,
        bundle_json=bundle.resolve(),
        specuni_ckpts=[(t, p.resolve()) for t, p in su_list],
        out_dir=args.out.resolve(),
        fwd45_ckpt=f45,
        fwd5_ckpt=f5,
        dataset_slug=args.slug,
    )


if __name__ == "__main__":
    main()
