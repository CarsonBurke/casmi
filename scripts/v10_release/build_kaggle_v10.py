"""Stage the private `v10-release` Kaggle dataset (`marvintmb/casmi-v10-release`).

Drops `casmi-package-v7` and ALL legacy Stage-B engines (`e2e_tta`, `fwd40`, `fwd45`,
`fwd5`, `TreeCross`, LightGBM `s2`/`s`, `model_bundle.json`) completely!

Reuses ONLY the 5 proven Stage-A datasets (`casmi-assets`, `casmi-isomers-morgan2`,
`casmi-torch-site`, `casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix`,
`casmi-writer-c2-slotfill-safe-nr`) and stages:
  - `src/casmi/` (full clean package, verified by AST transitive import audit),
  - `scripts/v10_release/run_v10_stage.py`,
  - `stage_a_fast/` (zero-loss Stage-A MakeFast overlay & writer patches),
  - `specuni/<tag>/ema_stage2b.pt` (4 locked winning All-C1 SpecUni checkpoints),
  - `c1_matcher/peakformer_v2/best.pt` (`C1PeakFormer v2`, 5.2 MB),
  - `specembed/specembed_ann_v1/best.pt` (`SpecEmbed-ANN v1`, 17 MB),
  - `specembed/library_gnps_cache/{embeddings.npy,keys.parquet,meta.json}` (204 MiB),
  - `library_gnps/{spectra_store/*,structures.parquet}` (403,932 Zero-NIST keys, 3.4 GiB),
  - `casmi-v10-release.json`, `casmi-release.json` (SHA-256 manifest), `dataset-metadata.json`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/home/marvin/Documents/repositories/casmi")
DEFAULT_OUT = ROOT / "data/kaggle/casmi-v10-release"
DEFAULT_WRITER_PARTS = ROOT / "data/kaggle/casmi-writer-c2-slotfill-parts"
INVERSE_CATALOGUE_SHA256 = "d52f708b7f562da9de26d5d2a0f50ed1a4183703885c8ce2c4db1604706a50a4"
DATASET_SLUG = "marvintmb/casmi-v10-release"
LIBRARY_STORE_FILES = ("mz.npy", "intensity.npy", "peak_off.npy", "ce.npy", "meta.parquet", "adducts.txt")


def _sha256_file(path: Path) -> dict[str, object]:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "bytes": path.stat().st_size}


def _reflink_or_copy(src: Path, dst: Path) -> None:
    """Copy a file using btrfs reflink when supported (zero extra disk blocks), else shutil.copy2."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(["cp", "--reflink=auto", "--preserve=mode,timestamps", str(src), str(dst)], check=False)
    if res.returncode != 0:
        shutil.copy2(src, dst)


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


def audit_transitive_casmi_imports(entry_scripts: list[Path], src_root: Path) -> list[str]:
    """Verify every transitively imported `casmi.*` module from `entry_scripts` exists under `src_root`."""
    visited: set[Path] = set()
    queue: list[Path] = [p.resolve() for p in entry_scripts]
    missing: list[str] = []

    def _resolve_mod(mod: str) -> Path | None:
        parts = mod.split(".")
        if not parts or parts[0] != "casmi":
            return None
        cand_py = src_root.joinpath(*parts).with_suffix(".py")
        if cand_py.is_file():
            return cand_py.resolve()
        cand_pkg = src_root.joinpath(*parts, "__init__.py")
        if cand_pkg.is_file():
            return cand_pkg.resolve()
        # Handle `from casmi.foo import bar` where bar is a symbol inside casmi/foo.py
        if len(parts) > 2:
            parent_py = src_root.joinpath(*parts[:-1]).with_suffix(".py")
            if parent_py.is_file():
                return parent_py.resolve()
            parent_pkg = src_root.joinpath(*parts[:-1], "__init__.py")
            if parent_pkg.is_file():
                return parent_pkg.resolve()
        return None

    while queue:
        cur = queue.pop()
        if cur in visited or not cur.is_file():
            continue
        visited.add(cur)
        tree = ast.parse(cur.read_text(encoding="utf-8"), filename=str(cur))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names if a.name == "casmi" or a.name.startswith("casmi.")]
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module
                and (node.module == "casmi" or node.module.startswith("casmi."))
            ):
                mods.append(node.module)
                for a in node.names:
                    if a.name != "*":
                        mods.append(f"{node.module}.{a.name}")
            for m in mods:
                resolved = _resolve_mod(m)
                if resolved is None:
                    missing.append(f"{cur.name}: {m}")
                elif resolved not in visited:
                    queue.append(resolved)
    return sorted(set(missing))


def stage_v10_dataset(
    *,
    repo_root: Path,
    arm_name: str,
    specuni_ckpts: list[tuple[str, Path]],
    c1_ckpt: Path,
    specembed_ckpt: Path,
    specembed_index_dir: Path,
    library_gnps_dir: Path,
    out_dir: Path,
    dataset_slug: str = DATASET_SLUG,
) -> dict:
    for tag, p in specuni_ckpts:
        if not p.is_file():
            raise FileNotFoundError(f"Missing SpecUni checkpoint ({tag}): {p}")
    for label, p in (
        ("c1_ckpt", c1_ckpt),
        ("specembed_ckpt", specembed_ckpt),
        ("specembed_index/embeddings.npy", specembed_index_dir / "embeddings.npy"),
        ("specembed_index/keys.parquet", specembed_index_dir / "keys.parquet"),
        ("library_gnps/structures.parquet", library_gnps_dir / "structures.parquet"),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"Missing {label}: {p}")
    for fname in LIBRARY_STORE_FILES:
        if not (library_gnps_dir / "spectra_store" / fname).is_file():
            raise FileNotFoundError(f"Missing library_gnps/spectra_store/{fname}")

    staging = out_dir.with_name(f".{out_dir.name}.staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    # 1. Copy clean src/casmi/
    n_src = _copy_src_tree(repo_root / "src/casmi", staging / "src/casmi")
    if n_src < 50:
        raise RuntimeError(f"Unexpectedly few files copied from src/casmi: {n_src}")

    # 2. Copy Stage-B serving script
    run_stage_rel = "scripts/v10_release/run_v10_stage.py"
    dst_stage = staging / run_stage_rel
    dst_stage.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo_root / run_stage_rel, dst_stage)

    # 2b. AST transitive import completeness check on staged src/casmi
    missing_imports = audit_transitive_casmi_imports([dst_stage], staging / "src")
    if missing_imports:
        raise RuntimeError(f"Staged v10 bundle has unresolved casmi.* imports: {missing_imports[:10]}")

    # 3. Stage zero-loss Stage-A MakeFast overlay & writer patches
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

    # 4. Copy checkpoints, SpecEmbed cache, and library_gnps (reflink-cloned where possible)
    artifacts: dict[str, dict[str, object]] = {
        run_stage_rel: _sha256_file(dst_stage),
    }
    specuni_relpaths: list[str] = []
    for tag, ckpt_p in specuni_ckpts:
        rel = f"specuni/{tag}/ema_stage2b.pt"
        dst = staging / rel
        _reflink_or_copy(ckpt_p, dst)
        specuni_relpaths.append(rel)
        artifacts[rel] = _sha256_file(dst)

    c1_rel = "c1_matcher/peakformer_v2/best.pt"
    _reflink_or_copy(c1_ckpt, staging / c1_rel)
    artifacts[c1_rel] = _sha256_file(staging / c1_rel)

    se_rel = "specembed/specembed_ann_v1/best.pt"
    _reflink_or_copy(specembed_ckpt, staging / se_rel)
    artifacts[se_rel] = _sha256_file(staging / se_rel)

    se_idx_rel = "specembed/library_gnps_cache"
    for fname in ("embeddings.npy", "keys.parquet", "meta.json"):
        src_f = specembed_index_dir / fname
        if src_f.is_file():
            rel = f"{se_idx_rel}/{fname}"
            _reflink_or_copy(src_f, staging / rel)
            artifacts[rel] = _sha256_file(staging / rel)

    lib_rel = "library_gnps"
    _reflink_or_copy(library_gnps_dir / "structures.parquet", staging / lib_rel / "structures.parquet")
    artifacts[f"{lib_rel}/structures.parquet"] = _sha256_file(staging / lib_rel / "structures.parquet")
    for fname in LIBRARY_STORE_FILES:
        src_f = library_gnps_dir / "spectra_store" / fname
        rel = f"{lib_rel}/spectra_store/{fname}"
        _reflink_or_copy(src_f, staging / rel)
        artifacts[rel] = _sha256_file(staging / rel)

    # 5. Write casmi-v10-release.json header
    header = {
        "format": "casmi-v10-release-v1",
        "arm_name": arm_name,
        "zero_lgbm": True,
        "zero_legacy_engines": True,
        "zero_nist": True,
        "zero_pc_sids": True,
        "git_head": _git_head(repo_root),
        "specuni_relpaths": specuni_relpaths,
        "c1_relpath": c1_rel,
        "specembed_relpath": se_rel,
        "specembed_index_relpath": se_idx_rel,
        "library_gnps_relpath": lib_rel,
        "top_k": 96,
        "k_member": 80,
        "k_written": 8,
        "k_edit": 8,
        "chunk_k": 32,
        "max_scans": 16,
        "artifacts": artifacts,
    }
    (staging / "casmi-v10-release.json").write_text(json.dumps(header, indent=2, sort_keys=True) + "\n")

    # 6. Write casmi-release.json (SHA-256 + byte count for EVERY file except metadata/manifest)
    files_manifest: dict[str, dict[str, object]] = {}
    total_bytes = 0
    for f in sorted(staging.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(staging).as_posix()
        if rel in {"casmi-release.json", "dataset-metadata.json"}:
            continue
        info = _sha256_file(f)
        files_manifest[rel] = info
        total_bytes += int(info["bytes"])
    (staging / "casmi-release.json").write_text(
        json.dumps({"format": "casmi-release-v1", "files": files_manifest}, indent=2, sort_keys=True) + "\n"
    )

    # 7. Write dataset-metadata.json (private Kaggle dataset)
    meta = {
        "title": "CASMI v10 Release (Pure v10-Native + Library GNPS 404k + SpecEmbed-ANN v1 + C1PeakFormer v2)",
        "id": dataset_slug,
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": True,
    }
    (staging / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Atomic swap into out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(out_dir)

    summary = {
        "out_dir": str(out_dir),
        "dataset_slug": dataset_slug,
        "arm_name": arm_name,
        "n_files": len(files_manifest),
        "n_src_files": n_src,
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 3),
        "specuni_relpaths": specuni_relpaths,
        "missing_imports": missing_imports,
        "push_cmd": f"kaggle datasets version -p {out_dir} -r tar -m 'v10-release {arm_name}'",
        "create_cmd": f"kaggle datasets create -p {out_dir} -r tar",
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--arm-name", type=str, required=True)
    ap.add_argument(
        "--specuni-ckpt",
        action="append",
        required=True,
        help="tag=path pairs for the 4 winning SpecUni checkpoints (repeatable)",
    )
    ap.add_argument("--c1-ckpt", type=Path, default=ROOT / "runs/c1_matcher/peakformer_v2/best.pt")
    ap.add_argument("--specembed-ckpt", type=Path, default=ROOT / "runs/analogs/specembed_ann_v1/best.pt")
    ap.add_argument("--specembed-index", type=Path, default=ROOT / "data/cache/specembed_ann_v1_library_gnps")
    ap.add_argument("--library-gnps", type=Path, default=ROOT / "data/library_gnps")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--dataset-slug", type=str, default=DATASET_SLUG)
    args = ap.parse_args()

    ckpts: list[tuple[str, Path]] = []
    for item in args.specuni_ckpt:
        if "=" not in item:
            raise ValueError(f"--specuni-ckpt must be tag=path, got {item!r}")
        tag, path_s = item.split("=", 1)
        ckpts.append((tag.strip(), Path(path_s.strip())))

    stage_v10_dataset(
        repo_root=args.repo_root,
        arm_name=args.arm_name,
        specuni_ckpts=ckpts,
        c1_ckpt=args.c1_ckpt,
        specembed_ckpt=args.specembed_ckpt,
        specembed_index_dir=args.specembed_index,
        library_gnps_dir=args.library_gnps,
        out_dir=args.out,
        dataset_slug=args.dataset_slug,
    )


if __name__ == "__main__":
    main()
