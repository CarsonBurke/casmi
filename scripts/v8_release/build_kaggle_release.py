"""Stage the minimal private Kaggle delta dataset (`marvintmb/casmi-v13-v8contract`, ~296 MB).

Reuses the 6 already-uploaded Kaggle datasets (`casmi-assets`, `casmi-isomers-morgan2`,
`casmi-torch-site`, `casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix`,
`casmi-writer-c2-slotfill-safe-nr`, `casmi-package-v7`) and uploads ONLY:
  - `src/casmi/` (latest merged `v13-v8contract-cleanlib` code, verified 0 missing transitive imports),
  - `scripts/v8_release/{serve_v8_on_v7fix.py,run_v8_stage.py}`,
  - `model_bundle.json` (`configs/v13_v8contract_cleanlib_bundle.json`),
  - `slot_fill.json` (shared `slot_fill` weights),
  - 5 pure-physics checkpoints (`fwd45/ema_fixed.pt`, `fwd5/ema_best.pt`, `fwd6b/ema_best.pt`,
    `e2e_v2/best.pt`, `tc_v3/ema_best.pt`, ~296 MB total),
  - `casmi-v8-release.json` (with `--commit-stub` canonical visible pins), `casmi-release.json`
    (SHA-256 manifest for every staged file), and `dataset-metadata.json` (`isPrivate: true`).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

VISIBLE_TEST_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
VISIBLE_SAMPLE_SHA256 = "34c45718efeb03b9d130c7f1ed5a1a72f92c8818479a49d5feef08b5a9f18e04"

DEFAULT_BUNDLE = Path(
    "/home/marvin/Documents/repositories/casmi/data/tmp/v8_release_20261129/ablations/e0_all3_fast_lean/model_bundle.json"
)
DEFAULT_FWD45 = Path(
    "/home/marvin/Documents/repositories/casmi/runs/forward/v45-hybrid-dag/ema_fixed.pt"
)
DEFAULT_SLOT_FILL = Path(
    "/home/marvin/Documents/repositories/casmi/data/kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json"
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


def _module_exists_under(src_root: Path, mod: str, *, allow_symbol_leaf: bool = False) -> bool:
    parts = mod.split(".")
    if not parts or parts[0] != "casmi":
        return True
    base = src_root.joinpath(*parts)
    if base.with_suffix(".py").is_file() or (base / "__init__.py").is_file():
        return True
    if allow_symbol_leaf and len(parts) >= 2:
        parent = src_root.joinpath(*parts[:-1])
        if parent.with_suffix(".py").is_file() or (parent / "__init__.py").is_file():
            return True
    return False


def verify_zero_missing_transitive_imports(staging: Path) -> list[str]:
    """AST-verify that every `casmi.*` import reachable from staged scripts resolves under `staging/src`."""
    src_root = staging / "src"
    entry_files = [
        staging / "scripts/v8_release/run_v8_stage.py",
        staging / "scripts/v8_release/serve_v8_on_v7fix.py",
    ]
    visited: set[Path] = set()
    queue: list[tuple[Path, str | None]] = [(p, None) for p in entry_files if p.is_file()]
    missing: list[str] = []

    def _resolve_mod_file(mod: str) -> Path | None:
        parts = mod.split(".")
        if not parts or parts[0] != "casmi":
            return None
        cand_py = src_root.joinpath(*parts).with_suffix(".py")
        if cand_py.is_file():
            return cand_py
        cand_pkg = src_root.joinpath(*parts) / "__init__.py"
        if cand_pkg.is_file():
            return cand_pkg
        return None

    while queue:
        cur_file, cur_pkg = queue.pop()
        if cur_file in visited:
            continue
        visited.add(cur_file)
        tree = ast.parse(cur_file.read_text(encoding="utf-8"), filename=str(cur_file))
        for node in ast.walk(tree):
            targets: list[tuple[str, bool]] = []
            if isinstance(node, ast.Import):
                targets.extend((alias.name, False) for alias in node.names if alias.name.startswith("casmi"))
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0 and cur_pkg is not None:
                    pkg_parts = cur_pkg.split(".")
                    base_parts = pkg_parts[: max(0, len(pkg_parts) - (node.level - 1))]
                    if node.module:
                        full = ".".join([*base_parts, node.module])
                        targets.append((full, False))
                    else:
                        for alias in node.names:
                            if alias.name != "*":
                                targets.append((".".join([*base_parts, alias.name]), True))
                elif node.level == 0 and node.module and node.module.startswith("casmi"):
                    targets.append((node.module, False))
                    for alias in node.names:
                        if alias.name != "*":
                            cand = f"{node.module}.{alias.name}"
                            if _resolve_mod_file(cand) is not None:
                                targets.append((cand, False))
            for mod, allow_sym in targets:
                if not _module_exists_under(src_root, mod, allow_symbol_leaf=allow_sym):
                    missing.append(f"{cur_file.relative_to(staging).as_posix()} -> {mod}")
                    continue
                target_file = _resolve_mod_file(mod)
                if target_file is not None and target_file not in visited:
                    pkg_name = (
                        mod
                        if target_file.name == "__init__.py"
                        else ".".join(mod.split(".")[:-1])
                    )
                    queue.append((target_file, pkg_name))
    return sorted(set(missing))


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
    c1_ckpt: Path | None = None,
    c1_gate_exact_eligible: bool = False,
    gc_v2_ckpt: Path | None = None,
    specuni_v29_ckpt: Path | None = None,
    isorefine_v2_ckpt: Path | None = None,
    specgen_v4_ckpt: Path | None = None,
    modular_np_ckpt: Path | None = None,
    specembed_v2_ckpt: Path | None = None,
    specembed_v3_ckpt: Path | None = None,
    specuni_trunk_ckpt: Path | None = None,
    slot_fill_weights: Path | None = None,
    no_fwd40: bool = False,
    fwd5_latent_ce: bool = False,
    e2e_max_candidates: int = 64,
    commit_stub: bool = False,
) -> dict:
    if not bundle_json.is_file():
        raise FileNotFoundError(f"Missing bundle_json: {bundle_json}")
    if not fwd45_ckpt.is_file():
        raise FileNotFoundError(f"Missing fwd45_ckpt: {fwd45_ckpt}")
    if slot_fill_weights is not None and not slot_fill_weights.is_file():
        raise FileNotFoundError(f"Missing slot_fill_weights: {slot_fill_weights}")

    # Verify bundle JSON has zero forbidden features (pc_sid / pc_sids)
    bundle_text = bundle_json.read_text(encoding="utf-8")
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

    # 2b. Verify 0 missing transitive casmi.* imports
    missing_imports = verify_zero_missing_transitive_imports(staging)
    if missing_imports:
        shutil.rmtree(staging, ignore_errors=True)
        raise RuntimeError(f"Refusing to stage dataset with missing transitive imports: {missing_imports[:10]}")

    # 3. Copy model_bundle.json, optional slot_fill.json, Forward-v4.5, and optional v13 checkpoints
    shutil.copy2(bundle_json, staging / "model_bundle.json")
    (staging / "fwd45").mkdir(parents=True, exist_ok=True)
    shutil.copy2(fwd45_ckpt, staging / "fwd45/ema_fixed.pt")
    extra_artifacts: dict[str, dict[str, object]] = {}
    slot_fill_rel: str | None = None
    if slot_fill_weights is not None:
        json.loads(slot_fill_weights.read_text(encoding="utf-8"))
        shutil.copy2(slot_fill_weights, staging / "slot_fill.json")
        slot_fill_rel = "slot_fill.json"
        extra_artifacts[slot_fill_rel] = _sha256_file(staging / slot_fill_rel)

    ckpt_relpaths: dict[str, str | None] = {
        "fwd45_relpath": "fwd45/ema_fixed.pt",
        "fwd5_relpath": None,
        "fwd6_relpath": None,
        "e2e_v2_relpath": None,
        "tc_v3_relpath": None,
        "c1_relpath": None,
        "gc_v2_relpath": None,
        "isorefine_v2_relpath": None,
        "specgen_v4_relpath": None,
        "modular_np_relpath": None,
        "specembed_v2_relpath": None,
        "specembed_v3_relpath": None,
        "specuni_trunk_relpath": None,
    }
    for hdr_key, rel_dst, src_opt in (
        ("fwd5_relpath", "fwd5/ema_best.pt", fwd5_ckpt),
        ("fwd6_relpath", "fwd6b/ema_best.pt", fwd6_ckpt),
        ("e2e_v2_relpath", "e2e_v2/best.pt", e2e_v2_ckpt),
        ("tc_v3_relpath", "tc_v3/ema_best.pt", tc_v3_ckpt),
        ("c1_relpath", "c1_v4/best.pt", c1_ckpt),
        ("gc_v2_relpath", "gc_v2/best.pt", gc_v2_ckpt),
        ("specuni_v29_relpath", "specuni_v29/ema_stage2b.pt", specuni_v29_ckpt),
        ("isorefine_v2_relpath", "isorefine_v2/best.pt", isorefine_v2_ckpt),
        ("specgen_v4_relpath", "specgen_v4/best.pt", specgen_v4_ckpt),
        ("modular_np_relpath", "modular_np/best.pt", modular_np_ckpt),
        ("specembed_v2_relpath", "specembed_v2/best.pt", specembed_v2_ckpt),
        ("specembed_v3_relpath", "specembed_v3/best.pt", specembed_v3_ckpt),
        ("specuni_trunk_relpath", "specuni_trunk/ema_stage2b.pt", specuni_trunk_ckpt),
    ):
        if src_opt is not None:
            if not src_opt.is_file():
                raise FileNotFoundError(f"Missing optional checkpoint for {rel_dst}: {src_opt}")
            dst_p = staging / rel_dst
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_opt, dst_p)
            extra_artifacts[rel_dst] = _sha256_file(dst_p)
            ckpt_relpaths[hdr_key] = rel_dst

    commit_stub_spec = (
        {
            "enabled": True,
            "test_sha256": VISIBLE_TEST_SHA256,
            "sample_sha256": VISIBLE_SAMPLE_SHA256,
        }
        if commit_stub
        else None
    )

    # 4. Write casmi-v8-release.json header
    header = {
        "format": "casmi-v8-release-delta-v1",
        "bundle_name": bundle_name,
        "bundle_version": bundle_raw.get("version", "v8-unify-v1"),
        "bundle_relpath": "model_bundle.json",
        "slot_fill_weights_relpath": slot_fill_rel,
        "git_head": _git_head(repo_root),
        "zero_nist": True,
        "zero_pc_sids": True,
        "no_fwd40": bool(no_fwd40),
        "fwd5_latent_ce": bool(fwd5_latent_ce),
        "c1_gate_exact_eligible": bool(c1_gate_exact_eligible or c1_ckpt is not None),
        "e2e_tta_mode": "fast_v1",
        "e2e_v2_tta_mode": "fast_v2_step_e3_nan" if e2e_v2_ckpt is not None else None,
        "e2e_max_candidates": int(e2e_max_candidates),
        "e2e_anchor": 16,
        "max_scans": 16,
        "top_k": 64,
        "commit_stub": commit_stub_spec,
        **ckpt_relpaths,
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
        "missing_transitive_imports": len(missing_imports),
        "total_mb": round(total_bytes / 1e6, 2),
        "git_head": header["git_head"],
        "commit_stub_enabled": bool(commit_stub),
        "no_fwd40": bool(no_fwd40),
        "fwd5_latent_ce": bool(fwd5_latent_ce),
        "c1_gate_exact_eligible": bool(c1_gate_exact_eligible or c1_ckpt is not None),
        "e2e_max_candidates": int(e2e_max_candidates),
        "slot_fill_staged": slot_fill_rel is not None,
        "checkpoints": {k: v for k, v in ckpt_relpaths.items() if v is not None},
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
    ap.add_argument("--slot-fill-weights", type=Path, default=None)
    ap.add_argument("--fwd45-ckpt", type=Path, default=DEFAULT_FWD45)
    ap.add_argument("--fwd5-ckpt", type=Path, default=None)
    ap.add_argument("--fwd6-ckpt", type=Path, default=None)
    ap.add_argument("--e2e-v2-ckpt", type=Path, default=None)
    ap.add_argument("--tc-v3-ckpt", type=Path, default=None)
    ap.add_argument("--c1-ckpt", type=Path, default=None)
    ap.add_argument("--c1-gate-exact-eligible", action="store_true")
    ap.add_argument("--gc-v2-ckpt", type=Path, default=None)
    ap.add_argument("--specuni-v29-ckpt", type=Path, default=None)
    ap.add_argument("--isorefine-v2-ckpt", type=Path, default=None)
    ap.add_argument("--specgen-v4-ckpt", type=Path, default=None)
    ap.add_argument("--modular-np-ckpt", type=Path, default=None)
    ap.add_argument("--specembed-v2-ckpt", type=Path, default=None)
    ap.add_argument("--specembed-v3-ckpt", type=Path, default=None)
    ap.add_argument("--specuni-trunk-ckpt", type=Path, default=None)
    ap.add_argument("--no-fwd40", action="store_true")
    ap.add_argument("--fwd5-latent-ce", action="store_true")
    ap.add_argument("--e2e-max-candidates", type=int, default=64)
    ap.add_argument("--commit-stub", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--slug", type=str, default=DATASET_SLUG)
    args = ap.parse_args()
    stage_dataset(
        repo_root=args.repo.resolve(),
        bundle_json=args.bundle_json.resolve(),
        bundle_name=args.bundle_name,
        slot_fill_weights=args.slot_fill_weights.resolve() if args.slot_fill_weights is not None else None,
        fwd45_ckpt=args.fwd45_ckpt.resolve(),
        fwd5_ckpt=args.fwd5_ckpt.resolve() if args.fwd5_ckpt is not None else None,
        fwd6_ckpt=args.fwd6_ckpt.resolve() if args.fwd6_ckpt is not None else None,
        e2e_v2_ckpt=args.e2e_v2_ckpt.resolve() if args.e2e_v2_ckpt is not None else None,
        tc_v3_ckpt=args.tc_v3_ckpt.resolve() if args.tc_v3_ckpt is not None else None,
        c1_ckpt=args.c1_ckpt.resolve() if args.c1_ckpt is not None else None,
        c1_gate_exact_eligible=bool(args.c1_gate_exact_eligible),
        gc_v2_ckpt=args.gc_v2_ckpt.resolve() if args.gc_v2_ckpt is not None else None,
        specuni_v29_ckpt=args.specuni_v29_ckpt.resolve() if args.specuni_v29_ckpt is not None else None,
        isorefine_v2_ckpt=args.isorefine_v2_ckpt.resolve() if args.isorefine_v2_ckpt is not None else None,
        specgen_v4_ckpt=args.specgen_v4_ckpt.resolve() if args.specgen_v4_ckpt is not None else None,
        modular_np_ckpt=args.modular_np_ckpt.resolve() if args.modular_np_ckpt is not None else None,
        specembed_v2_ckpt=args.specembed_v2_ckpt.resolve() if args.specembed_v2_ckpt is not None else None,
        specembed_v3_ckpt=args.specembed_v3_ckpt.resolve() if args.specembed_v3_ckpt is not None else None,
        specuni_trunk_ckpt=args.specuni_trunk_ckpt.resolve() if args.specuni_trunk_ckpt is not None else None,
        no_fwd40=bool(args.no_fwd40),
        fwd5_latent_ce=bool(args.fwd5_latent_ce),
        e2e_max_candidates=int(args.e2e_max_candidates),
        commit_stub=bool(args.commit_stub),
        out_dir=args.out.resolve(),
        dataset_slug=args.slug,
    )


if __name__ == "__main__":
    main()
