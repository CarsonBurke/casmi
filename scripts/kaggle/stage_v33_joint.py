#!/usr/bin/env python3
"""Stage Kaggle datasets for ``v33-joint`` (``JointForwardPairformerV33``).

Builds a minimal ``casmi_src.zip`` from the full AST import closure (including function-local and
relative imports) of ``scripts/kaggle/run_v33_serve.py``, strictly excluding legacy packages
(``v8_unify``, ``v10_native``, ``run_v27_bayesian_serve``), with ``git_sha.txt`` at zip root.

Supports BOTH split-dataset staging (default — keeps checkpoint updates ~3.6 GB by placing the
static fold-invariant 4.88 GB ``reflib_v2_v10_sketches/`` in ``marvintmb/casmi-v33-reflib-sketches``)
and co-staged single-dataset mode (``--co-stage-sketches``, ~8.5 GB total).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from casmi._moved import canonical, module_file, package_name

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/db").is_dir() else _WT_ROOT.parents[1]

DEFAULT_STAGE_ROOT = _DATA_ROOT / "data/tmp/v33_joint_stage_20261211"
DEFAULT_V30_DS = _DATA_ROOT / "data/tmp/v30_set_attention_20261210/dataset"
DEFAULT_V29_WHEELS = _DATA_ROOT / "data/tmp/v29_bayesian_sdelta_20261210/dataset/wheels"
DEFAULT_REFLIB_V2 = _DATA_ROOT / "data/reflib_v2"
DEFAULT_TEMPLATES_STORE = _DATA_ROOT / "data/cache/reflib_v2_v10_sketches"

FORBIDDEN_LEGACY_PACKAGES: tuple[str, ...] = (
    "v8_unify",
    "v10_native",
    "run_v27_bayesian_serve",
)

EXTRA_CLOSURE_MODULES: tuple[str, ...] = (
    "casmi.retrieval.reflib_v2",
    "casmi.c3gen.isorefine_serve",
    "casmi.structure.featurise",
    "casmi.structure.graph",
    "casmi.structure.pickled",
    "casmi.graph_records",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _reflink_copy(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Missing required asset: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if src.samefile(dst):
            return
        dst.unlink()
    res = subprocess.run(["cp", "--reflink=auto", str(src), str(dst)], capture_output=True, text=True)
    if res.returncode != 0:
        shutil.copy2(src, dst)


def _reflink_copy_tree(src_dir: Path, dst_dir: Path, *, compute_sha: bool = True) -> tuple[dict[str, str], int]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing required directory asset: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    shas: dict[str, str] = {}
    tot_bytes = 0
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src_dir).as_posix()
        dst = dst_dir / rel
        _reflink_copy(p, dst)
        tot_bytes += dst.stat().st_size
        shas[rel] = _sha256_file(dst) if compute_sha else f"size:{dst.stat().st_size}"
    return shas, tot_bytes


def _git_head(wt: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=wt, text=True).strip()


def _ast_imported_modules_split(
    path: Path,
    *,
    pkg_parts: list[str] | None = None,
) -> tuple[set[str], set[str]]:
    """Parse ``path`` ONCE and return ``(top_level_imports, all_imports)``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    top_set = set(id(n) for n in tree.body)
    top_out: set[str] = set()
    all_out: set[str] = set()
    for node in ast.walk(tree):
        is_top = id(node) in top_set
        if isinstance(node, ast.Import):
            for alias in node.names:
                all_out.add(alias.name)
                if is_top:
                    top_out.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0 and pkg_parts is not None:
                drop = node.level - 1
                base = pkg_parts[: len(pkg_parts) - drop] if drop < len(pkg_parts) else []
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            if not mod:
                continue
            all_out.add(mod)
            if is_top:
                top_out.add(mod)
            for alias in node.names:
                if alias.name != "*":
                    full = f"{mod}.{alias.name}"
                    all_out.add(full)
                    if is_top:
                        top_out.add(full)
    return top_out, all_out


def _module_to_file(src_root: Path, mod: str) -> Path | None:
    return module_file(mod, src_root)


def _is_forbidden_mod(mod: str, forbidden_packages: tuple[str, ...]) -> str | None:
    mod = canonical(mod)  # a package is forbidden under its former name and its current one alike
    for bad in forbidden_packages:
        full = canonical(f"casmi.{bad}")
        if mod in (bad, full) or mod.startswith(f"{full}."):
            return bad
    return None


def bundle_name(fpath: Path, src_root: Path) -> str:
    """The name of the closure file `fpath` (under `src_root`) in ``casmi_src.zip``: its place before the layer
    layout (`casmi/v33/pass1.py`), which release manifests and the kernels that check them name; the code imports
    by former names, which in that layout are where the files are."""
    return "casmi/" + package_name(fpath.relative_to(src_root / "casmi").as_posix())


def collect_v33_import_closure(
    wt_root: Path,
    *,
    entry_script: Path | None = None,
    extra_modules: tuple[str, ...] = EXTRA_CLOSURE_MODULES,
    forbidden_packages: tuple[str, ...] = FORBIDDEN_LEGACY_PACKAGES,
) -> list[Path]:
    """Return sorted list of ``src/casmi/.../*.py`` files in the clean v33 full AST closure."""
    src_root = wt_root / "src"
    entry = entry_script if entry_script is not None else (wt_root / "scripts/kaggle/run_v33_serve.py")
    if not entry.is_file():
        raise FileNotFoundError(f"Missing v33 entry script: {entry}")

    _, entry_imps = _ast_imported_modules_split(entry)
    queue: list[str] = sorted(entry_imps)
    for em in extra_modules:
        if em not in queue:
            queue.append(em)

    visited_mods: set[str] = set()
    files: set[Path] = set()
    while queue:
        m = queue.pop(0)
        if m in visited_mods or not m.startswith("casmi"):
            continue
        if _is_forbidden_mod(m, forbidden_packages) is not None:
            continue
        parts = m.split(".")
        for k in range(1, len(parts)):
            pkg = ".".join(parts[:k])
            if pkg not in visited_mods:
                queue.append(pkg)
        fpath = _module_to_file(src_root, m)
        if fpath is None:
            continue
        visited_mods.add(m)
        files.add(fpath)
        pkg_parts = m.split(".") if fpath.name == "__init__.py" else m.split(".")[:-1]
        top_imps, all_imps = _ast_imported_modules_split(fpath, pkg_parts=pkg_parts)
        for imp in top_imps:
            bad = _is_forbidden_mod(imp, forbidden_packages)
            if bad is not None:
                raise RuntimeError(
                    f"FAIL-CLOSED: Legacy package {bad!r} leaked via top-level import {imp!r} in {fpath}"
                )
        for imp in all_imps:
            if not imp.startswith("casmi") or imp in visited_mods:
                continue
            if _is_forbidden_mod(imp, forbidden_packages) is not None:
                continue
            queue.append(imp)

    for m in sorted(visited_mods):
        bad = _is_forbidden_mod(m, forbidden_packages)
        if bad is not None:
            raise RuntimeError(f"FAIL-CLOSED: Legacy package {bad!r} leaked into v33 closure via {m!r}")
    return sorted(files)


def build_v33_casmi_src_zip(
    wt_root: Path,
    out_zip: Path,
    git_head: str,
    *,
    from_git_head: bool = True,
    extra_modules: tuple[str, ...] = EXTRA_CLOSURE_MODULES,
) -> tuple[str, list[str]]:
    """Build slim ``casmi_src.zip`` containing ONLY the clean v33 closure + ``git_sha.txt``."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if from_git_head:
        # Trace imports in precisely the revision whose bytes are packaged. A dirty
        # runner may otherwise omit HEAD dependencies or add untracked modules.
        with tempfile.TemporaryDirectory(dir=out_zip.parent) as tmp:
            snapshot = Path(tmp)
            cmd = ["git", "archive", git_head, "src/casmi", "scripts/kaggle/run_v33_serve.py"]
            with subprocess.Popen(cmd, cwd=wt_root, stdout=subprocess.PIPE) as proc:
                with tarfile.open(fileobj=proc.stdout, mode="r|") as src:
                    src.extractall(snapshot, filter="data")
                if proc.wait():
                    raise RuntimeError(f"Cannot read release sources from git {git_head}")
            return build_v33_casmi_src_zip(
                snapshot, out_zip, git_head, from_git_head=False, extra_modules=extra_modules
            )
    src_root = wt_root / "src"
    closure_files = collect_v33_import_closure(wt_root, extra_modules=extra_modules)
    if out_zip.exists():
        out_zip.unlink()

    rel_written: list[str] = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fpath in closure_files:
            rel_in_src = bundle_name(fpath, src_root)
            data = fpath.read_bytes()
            zi = zipfile.ZipInfo(rel_in_src, date_time=(2026, 12, 11, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, data)
            rel_written.append(rel_in_src)

        zi_sha = zipfile.ZipInfo("git_sha.txt", date_time=(2026, 12, 11, 0, 0, 0))
        zi_sha.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(zi_sha, (git_head + "\n").encode("utf-8"))

    return _sha256_file(out_zip), rel_written


def _export_v33_runner(wt_root: Path, out_py: Path, git_head: str, *, from_git_head: bool = True) -> str:
    rel = "scripts/kaggle/run_v33_serve.py"
    if from_git_head:
        raw = subprocess.check_output(["git", "show", f"{git_head}:{rel}"], cwd=wt_root)
    else:
        raw = (wt_root / rel).read_bytes()
    out_py.parent.mkdir(parents=True, exist_ok=True)
    out_py.write_bytes(raw)
    return _sha256_file(out_py)


def _export_joint_ckpt_from_forward(forward_ckpt: Path, dst_pt: Path) -> None:
    """Create a valid ``JointForwardPairformerV33`` checkpoint initialized from Forward-v10 (for verification)."""
    if str(_WT_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(_WT_ROOT / "src"))
    import torch

    from casmi.v33.serve_pipeline import build_joint_v33_from_forward_ckpt

    model, adducts, _ = build_joint_v33_from_forward_ckpt(forward_ckpt, device="cpu", min_k_total=640)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "forward_cfg": asdict(model.forward_model.cfg),
        "pairformer_cfg": asdict(model.pairformer.cfg),
        "joint_cfg": asdict(model.joint_cfg),
        "adducts": list(adducts),
        "ema_model_state_dict": sd,
        "model_state_dict": sd,
        "epoch": 0,
        "step": 0,
        "init_from_forward_ckpt": str(forward_ckpt),
    }
    dst_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dst_pt)


def _stage_joint_checkpoint(args: argparse.Namespace, dst: Path) -> dict[str, Any]:
    """Verify the exact bytes to be installed before changing an existing package."""
    if str(_WT_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(_WT_ROOT / "src"))
    from casmi.v33.serve_pipeline import load_joint_v33_checkpoint

    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        candidate = Path(tmp) / dst.name
        if args.joint_ckpt is not None:
            _reflink_copy(args.joint_ckpt, candidate)
        elif args.init_from_forward_ckpt is not None:
            _export_joint_ckpt_from_forward(args.init_from_forward_ckpt, candidate)
        else:
            raise ValueError("Provide --joint-ckpt or --init-from-forward-ckpt")
        _, _, meta = load_joint_v33_checkpoint(candidate, device="cpu", min_k_total=640)
        from casmi.v33.precursor_policy import check_physics

        physics = getattr(args, "precursor_physics", None)
        check_physics(physics, disabled=getattr(args, "disable_alt_hyps", False))
        if meta.get("precursor_physics") and meta["precursor_physics"] != physics:
            raise ValueError("Staged precursor physics differs from the trained checkpoint")
        if meta.get("gates_passed") is False and not args.diagnostic_only:
            raise ValueError(
                f"Joint validation gates failed at epoch {meta['epoch']} step {meta['step']}: "
                f"{meta['failed_gates']}. Use --diagnostic-only for development."
            )
        candidate.replace(dst)
        meta["ckpt_path"] = str(dst)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_ROOT / "dataset")
    ap.add_argument("--sketches-stage-dir", type=Path, default=DEFAULT_STAGE_ROOT / "sketches_dataset")
    ap.add_argument("--dataset-id", type=str, default="marvintmb/casmi-v33-joint-assets")
    ap.add_argument("--sketches-dataset-id", type=str, default="marvintmb/casmi-v33-reflib-sketches")
    ap.add_argument(
        "--co-stage-sketches",
        action="store_true",
        help="Stage reflib_v2_v10_sketches inside --stage-dir instead of a separate sketches dataset",
    )
    ap.add_argument("--precursor-physics", choices=("observed-ion-v1",))
    ap.add_argument("--disable-alt-hyps", action="store_true", help="Stage declared precursor clusters only")
    ap.add_argument("--joint-ckpt", type=Path, default=None, help="Trained JointForwardPairformerV33 checkpoint (.pt)")
    ap.add_argument(
        "--diagnostic-only", action="store_true",
        help="Allow failed model gates for a development package ineligible for Gate 2 or competition",
    )
    ap.add_argument(
        "--scan-selection", choices=("coverage-v1",), help="Bind the pre-cap scan policy for Gate 2 and Kaggle"
    )
    ap.add_argument(
        "--init-from-forward-ckpt",
        type=Path,
        default=None,
        help="Optional Forward-v10 ckpt to build a fresh joint_v33.pt (E2E staging/verification only)",
    )
    ap.add_argument("--spec2fp-ckpt", type=Path, default=DEFAULT_V30_DS / "spec2fp_v4_final.pt")
    ap.add_argument("--reflib-v2", type=Path, default=DEFAULT_REFLIB_V2)
    ap.add_argument("--templates-store", type=Path, default=DEFAULT_TEMPLATES_STORE)
    ap.add_argument("--curated-prior", type=Path, default=DEFAULT_V30_DS / "curated_prior_v2.parquet")
    ap.add_argument("--curated-missing", type=Path, default=DEFAULT_V30_DS / "curated_missing_structures_v2.parquet")
    ap.add_argument("--brics-index", type=Path, default=DEFAULT_V30_DS / "brics_synthon_index.pkl")
    ap.add_argument("--isorefine-ckpt", type=Path, default=_DATA_ROOT / "runs/isorefine/v11_distill_real_ls0/best.pt")
    ap.add_argument(
        "--isorefine-trunk-ckpt",
        type=Path,
        default=_DATA_ROOT / "runs/specuni/data10x_v1_c1rag/ema_stage2b.pt",
    )
    ap.add_argument("--a1-priors", type=Path, default=_DATA_ROOT / "data/cache/a1_priors_u8.npy")
    ap.add_argument("--heavy-stress-pq", type=Path, default=DEFAULT_V30_DS / "commit_stub_heavy_stress.parquet")
    ap.add_argument("--wheels-dir", type=Path, default=DEFAULT_V29_WHEELS)
    ap.add_argument("--skip-sketches-sha", action="store_true", help="Skip SHA-256 hashing of 4.88 GB sketch arrays")
    ap.add_argument("--allow-dirty", action="store_true", help="Read closure files from working tree instead of git HEAD")
    args = ap.parse_args()

    stage = args.stage_dir
    stage.mkdir(parents=True, exist_ok=True)
    git_head = _git_head(_WT_ROOT)
    from_head = not bool(args.allow_dirty)
    print(f"[stage_v33] Staging into {stage} from HEAD={git_head} (from_git_head={from_head})", flush=True)

    joint_dst = stage / "joint_v33.pt"
    ckpt_meta = _stage_joint_checkpoint(args, joint_dst)

    # 1. Slim v33 casmi_src.zip + run_v33_serve.py + git_sha.txt
    zip_path = stage / "casmi_src.zip"
    zip_sha, rel_files = build_v33_casmi_src_zip(_WT_ROOT, zip_path, git_head, from_git_head=from_head)
    runner_path = stage / "run_v33_serve.py"
    runner_sha = _export_v33_runner(_WT_ROOT, runner_path, git_head, from_git_head=from_head)
    (stage / "git_sha.txt").write_text(git_head + "\n", encoding="utf-8")
    print(
        f"  staged casmi_src.zip ({len(rel_files)} files, {zip_path.stat().st_size / 1e6:.2f} MB) sha256={zip_sha[:12]}",
        flush=True,
    )

    # 2. JointForwardPairformerV33 checkpoint
    joint_sha = _sha256_file(joint_dst)
    size_breakdown: dict[str, int] = {
        "casmi_src.zip": zip_path.stat().st_size,
        "run_v33_serve.py": runner_path.stat().st_size,
        "joint_v33.pt": joint_dst.stat().st_size,
    }
    print(
        f"  staged {'joint_v33.pt':42s} ({joint_dst.stat().st_size / 1e6:7.2f} MB) sha256={joint_sha[:12]}",
        flush=True,
    )

    # 3. Core auxiliary assets
    file_map: dict[str, Path] = {
        "spec2fp_v4_final.pt": args.spec2fp_ckpt,
        "curated_prior_v2.parquet": args.curated_prior,
        "curated_missing_structures_v2.parquet": args.curated_missing,
        "brics_synthon_index.pkl": args.brics_index,
        "isorefine_v11/best.pt": args.isorefine_ckpt,
        "isorefine_v11/specuni_ema_stage2b.pt": args.isorefine_trunk_ckpt,
        "a1_priors_u8.npy": args.a1_priors,
        "commit_stub_heavy_stress.parquet": args.heavy_stress_pq,
    }
    shas: dict[str, str] = {"joint_v33.pt": joint_sha}
    for rel_dst, src in file_map.items():
        dst = stage / rel_dst
        _reflink_copy(src, dst)
        shas[rel_dst] = _sha256_file(dst)
        size_breakdown[rel_dst] = dst.stat().st_size
        print(f"  staged {rel_dst:42s} ({dst.stat().st_size / 1e6:7.2f} MB) sha256={shas[rel_dst][:12]}", flush=True)

    # 4. reflib_v2
    ref_shas, ref_bytes = _reflink_copy_tree(args.reflib_v2, stage / "reflib_v2", compute_sha=True)
    size_breakdown["reflib_v2/"] = ref_bytes
    print(f"  staged {'reflib_v2/':42s} ({ref_bytes / 1e9:7.3f} GB, {len(ref_shas)} files)", flush=True)

    # 5. Offline wheels
    wheels_dst = stage / "wheels"
    wheels_dst.mkdir(parents=True, exist_ok=True)
    wheel_names: list[str] = []
    wheel_bytes = 0
    for whl in sorted(args.wheels_dir.glob("*.whl")):
        dst_w = wheels_dst / whl.name
        _reflink_copy(whl, dst_w)
        wheel_names.append(whl.name)
        shas[f"wheels/{whl.name}"] = _sha256_file(dst_w)
        wheel_bytes += dst_w.stat().st_size
    if not wheel_names:
        raise FileNotFoundError(f"No .whl files found in {args.wheels_dir}")
    size_breakdown["wheels/"] = wheel_bytes
    print(f"  staged {'wheels/':42s} ({wheel_bytes / 1e6:7.2f} MB, {wheel_names})", flush=True)

    # 6. reflib_v2_v10_sketches (separate static dataset by default, or co-staged)
    sketches_dst = (stage / "reflib_v2_v10_sketches") if args.co_stage_sketches else (args.sketches_stage_dir / "reflib_v2_v10_sketches")
    sk_shas, sk_bytes = _reflink_copy_tree(args.templates_store, sketches_dst, compute_sha=(not args.skip_sketches_sha))
    size_breakdown["reflib_v2_v10_sketches/"] = sk_bytes
    print(
        f"  staged {'reflib_v2_v10_sketches/':42s} ({sk_bytes / 1e9:7.3f} GB, {len(sk_shas)} files -> {sketches_dst})",
        flush=True,
    )
    if not args.co_stage_sketches:
        sk_meta = {
            "title": args.sketches_dataset_id.split("/")[-1],
            "id": args.sketches_dataset_id,
            "licenses": [{"name": "CC0-1.0"}],
        }
        (args.sketches_stage_dir / "dataset-metadata.json").write_text(json.dumps(sk_meta, indent=2) + "\n", encoding="utf-8")

    core_bytes = sum(v for k, v in size_breakdown.items() if k != "reflib_v2_v10_sketches/")
    total_bytes = core_bytes + sk_bytes

    # Kaggle can materialize the zip as an extracted directory. Bind the same bytes in either form.
    with zipfile.ZipFile(zip_path) as bundle:
        source_files = {name: hashlib.sha256(bundle.read(name)).hexdigest() for name in bundle.namelist()}
    manifest: dict[str, Any] = {
        # Older kernels must reject any new intervention they would silently ignore.
        "schema_version": (
            "v33_joint_release.v5" if args.precursor_physics else
            "v33_joint_release.v4" if args.disable_alt_hyps else
            "v33_joint_release.v3" if args.scan_selection is not None else "v33_joint_release.v2"
        ) + (".diagnostic" if args.diagnostic_only else ""),
        **({"disable_alt_hyps": True} if args.disable_alt_hyps else {}),
        **({"precursor_physics": args.precursor_physics} if args.precursor_physics else {}),
        **({"scan_selection": args.scan_selection} if args.scan_selection is not None else {}),
        "from_git_head": from_head,
        "casmi_src_files": source_files,
        "asset_files": shas,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": git_head,
        "casmi_src_zip_sha256": zip_sha,
        "casmi_src_zip_n_files": len(rel_files),
        "run_v33_serve_sha256": runner_sha,
        "joint_ckpt": "joint_v33.pt",
        "joint_ckpt_sha256": joint_sha,
        "joint_ckpt_meta": ckpt_meta,
        "spec2fp_v4_ckpt": "spec2fp_v4_final.pt",
        "curated_prior": "curated_prior_v2.parquet",
        "curated_missing": "curated_missing_structures_v2.parquet",
        "brics_index": "brics_synthon_index.pkl",
        "isorefine_ckpt": "isorefine_v11/best.pt",
        "isorefine_trunk_ckpt": "isorefine_v11/specuni_ema_stage2b.pt",
        "a1_priors": "a1_priors_u8.npy",
        "commit_stub_heavy_stress": "commit_stub_heavy_stress.parquet",
        "wheels": wheel_names,
        "reflib_v2": "reflib_v2",
        "reflib_v2_files": ref_shas,
        "templates_store_co_staged": bool(args.co_stage_sketches),
        "templates_store_dataset_id": args.dataset_id if args.co_stage_sketches else args.sketches_dataset_id,
        "templates_store_files": sk_shas,
        "size_bytes_breakdown": size_breakdown,
        "core_assets_gb": round(core_bytes / 1e9, 4),
        "sketches_gb": round(sk_bytes / 1e9, 4),
        "total_uncompressed_gb": round(total_bytes / 1e9, 4),
    }
    (stage / "v33_release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    ds_meta = {
        "title": args.dataset_id.split("/")[-1],
        "id": args.dataset_id,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (stage / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[stage_v33] DONE: core={core_bytes / 1e9:.3f} GB + sketches={sk_bytes / 1e9:.3f} GB = "
        f"{total_bytes / 1e9:.3f} GB total",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
