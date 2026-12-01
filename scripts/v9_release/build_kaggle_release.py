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
DEFAULT_CLEAN_SU3467_BUNDLE = (
    ROOT / "data/tmp/v91_release_20261201/ablations/v91_clean_su3467_s2anchor/model_bundle.json"
)
DEFAULT_HYBRID_SU3467_BUNDLE = (
    ROOT / "data/tmp/v91_release_20261201/ablations/v91_lean_e0_fwd5_su3467_b65_direct/model_bundle.json"
)
DEFAULT_FWD45 = ROOT / "runs/forward/v45-hybrid-dag/ema_fixed.pt"
DEFAULT_FWD5 = ROOT / "runs/forward/v5-physics-v3/ema_fixed.pt"
DEFAULT_SU2 = ROOT / "runs/specuni/v2_rag6ep/ema_stage2b.pt"
DEFAULT_SU3 = ROOT / "runs/specuni/v3_rag6ep/ema_stage2b.pt"
DEFAULT_SU4 = ROOT / "runs/specuni/v4_rag6ep/ema_stage2b.pt"
DEFAULT_SU6 = ROOT / "runs/specuni/v6_rag6ep/ema_stage2b.pt"
DEFAULT_SU7 = ROOT / "runs/specuni/v7_arch_rag6ep/ema_stage2b.pt"
DEFAULT_C1_CKPT = ROOT / "runs/c1_matcher/v2/best.pt"
DEFAULT_OUT = ROOT / "data/kaggle/casmi-v9-release"
DEFAULT_WRITER_PARTS = ROOT / "data/kaggle/casmi-writer-c2-slotfill-parts"
INVERSE_CATALOGUE_SHA256 = "d52f708b7f562da9de26d5d2a0f50ed1a4183703885c8ce2c4db1604706a50a4"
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
    c1_ckpt: Path | None = None,
    c1_prob_thresh: float = 0.80,
    c1_weight: float = 35.0,
    c1_min_peaks: int = 2,
    dataset_slug: str = DATASET_SLUG,
) -> dict:
    if serve_mode not in {"clean_su234", "clean_su3467", "hybrid_e0_fwd5_su23", "hybrid_e0_fwd5_su3467"}:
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
    is_hybrid = serve_mode.startswith("hybrid_")
    if is_hybrid:
        if fwd45_ckpt is None or not fwd45_ckpt.is_file():
            raise FileNotFoundError(f"Missing fwd45_ckpt: {fwd45_ckpt}")
        if fwd5_ckpt is not None and not fwd5_ckpt.is_file():
            raise FileNotFoundError(f"Missing fwd5_ckpt: {fwd5_ckpt}")
    if c1_ckpt is not None and not c1_ckpt.is_file():
        raise FileNotFoundError(f"Missing c1_ckpt: {c1_ckpt}")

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

    # 2b. Stage zero-loss Stage-A MakeFast overlay & writer patches (verified in casmi-release.json)
    fast_overlay_sources = {
        "casmi/cache.py": repo_root / "kaggle/frozen_w1_updates/src/casmi/cache.py",
        "casmi/generate/morgan_rows.py": repo_root / "kaggle/frozen_w1_updates/src/casmi/generate/morgan_rows.py",
        "casmi/inverse/catalogue.py": repo_root / "kaggle/frozen_w1_updates/src/casmi/inverse/catalogue.py",
        "casmi/molgraph.py": repo_root / "kaggle/frozen_w1_updates/src/casmi/molgraph.py",
        "casmi/chem.py": repo_root / "kaggle/overlay_s2o/src/casmi/chem.py",
        "casmi/spectral_tail.py": repo_root / "kaggle/overlay_s2o/src/casmi/spectral_tail.py",
        "casmi/submit.py": repo_root / "kaggle/overlay_s2o/src/casmi/submit.py",
        "casmi/forward/score.py": repo_root / "kaggle/overlay_s2o/src/casmi/forward/score.py",
    }
    staged_fast_overlay: list[str] = []
    for rel_mod, src_p in fast_overlay_sources.items():
        if src_p.is_file():
            dst_p = staging / "stage_a_fast/overlay/src" / rel_mod
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_p, dst_p)
            staged_fast_overlay.append(rel_mod)
    staged_fast_writer: list[str] = []
    if (w1_fast := repo_root / "kaggle/writer/w1.py").is_file():
        dst_w1 = staging / "stage_a_fast/writer/w1.py"
        dst_w1.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(w1_fast, dst_w1)
        staged_fast_writer.append("w1.py")
    if DEFAULT_WRITER_PARTS.is_dir():
        for rel_w in ("src/casmi/aligned/reach.py", "src/casmi/aligned/serve.py"):
            src_w = DEFAULT_WRITER_PARTS / rel_w
            if src_w.is_file():
                dst_w = staging / "stage_a_fast/writer" / rel_w
                dst_w.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_w, dst_w)
                staged_fast_writer.append(rel_w)
    if staged_fast_overlay or staged_fast_writer:
        fast_manifest = {
            "format": "casmi-stage-a-fast-v1",
            "inverse_catalogue_sha256": INVERSE_CATALOGUE_SHA256,
            "overlay_files": staged_fast_overlay,
            "writer_files": staged_fast_writer,
        }
        (staging / "stage_a_fast/manifest.json").write_text(json.dumps(fast_manifest, indent=2, sort_keys=True) + "\n")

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
    if is_hybrid:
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

    c1_header = None
    if c1_ckpt is not None:
        c1_rel = "c1_matcher/v2/best.pt"
        dst_c1 = staging / c1_rel
        dst_c1.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(c1_ckpt, dst_c1)
        artifacts[c1_rel] = _sha256_file(dst_c1)
        c1_header = {
            "relpath": c1_rel,
            "prob_thresh": float(c1_prob_thresh),
            "weight": float(c1_weight),
            "min_peaks": int(c1_min_peaks),
        }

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
        "c1_matcher": c1_header,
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
    ap.add_argument(
        "--serve-mode",
        choices=("clean_su234", "clean_su3467", "hybrid_e0_fwd5_su23", "hybrid_e0_fwd5_su3467"),
        default="clean_su3467",
    )
    ap.add_argument("--bundle-json", type=Path, default=None)
    ap.add_argument("--fwd45-ckpt", type=Path, default=DEFAULT_FWD45)
    ap.add_argument("--fwd5-ckpt", type=Path, default=DEFAULT_FWD5)
    ap.add_argument("--c1-ckpt", type=Path, default=DEFAULT_C1_CKPT)
    ap.add_argument("--no-c1", action="store_true")
    ap.add_argument("--c1-prob-thresh", type=float, default=0.90)
    ap.add_argument("--c1-weight", type=float, default=35.0)
    ap.add_argument("--c1-min-peaks", type=int, default=3)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--slug", type=str, default=DATASET_SLUG)
    args = ap.parse_args()

    if args.serve_mode == "clean_su234":
        bundle = args.bundle_json or DEFAULT_CLEAN_BUNDLE
        su_list = [("v2", DEFAULT_SU2), ("v3", DEFAULT_SU3), ("v4", DEFAULT_SU4)]
        f45 = f5 = None
    elif args.serve_mode == "clean_su3467":
        bundle = args.bundle_json or DEFAULT_CLEAN_SU3467_BUNDLE
        su_list = [("v3", DEFAULT_SU3), ("v4", DEFAULT_SU4), ("v6", DEFAULT_SU6), ("v7_arch", DEFAULT_SU7)]
        f45 = f5 = None
    elif args.serve_mode == "hybrid_e0_fwd5_su3467":
        bundle = args.bundle_json or DEFAULT_HYBRID_SU3467_BUNDLE
        su_list = [("v3", DEFAULT_SU3), ("v4", DEFAULT_SU4), ("v6", DEFAULT_SU6), ("v7_arch", DEFAULT_SU7)]
        f45 = args.fwd45_ckpt.resolve() if args.fwd45_ckpt is not None else None
        f5 = args.fwd5_ckpt.resolve() if args.fwd5_ckpt is not None else None
    else:
        bundle = args.bundle_json or DEFAULT_HYBRID_BUNDLE
        su_list = [("v2", DEFAULT_SU2), ("v3", DEFAULT_SU3)]
        f45 = args.fwd45_ckpt.resolve() if args.fwd45_ckpt is not None else None
        f5 = args.fwd5_ckpt.resolve() if args.fwd5_ckpt is not None else None

    c1_p = None if args.no_c1 else (args.c1_ckpt.resolve() if args.c1_ckpt is not None else None)
    stage_v9_dataset(
        repo_root=args.repo.resolve(),
        serve_mode=args.serve_mode,
        bundle_json=bundle.resolve(),
        specuni_ckpts=[(t, p.resolve()) for t, p in su_list],
        out_dir=args.out.resolve(),
        fwd45_ckpt=f45,
        fwd5_ckpt=f5,
        c1_ckpt=c1_p,
        c1_prob_thresh=args.c1_prob_thresh,
        c1_weight=args.c1_weight,
        c1_min_peaks=args.c1_min_peaks,
        dataset_slug=args.slug,
    )


if __name__ == "__main__":
    main()
