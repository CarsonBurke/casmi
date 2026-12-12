#!/usr/bin/env python3
"""Stage the minimal private Kaggle delta dataset (`marvintmb/casmi-v15-clean-5eng`).

Reuses the 6 already-uploaded Kaggle datasets (`casmi-assets`, `casmi-isomers-morgan2`,
`casmi-torch-site`, `casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix`,
`casmi-writer-c2-slotfill-safe-nr`, `casmi-package-v7`) and uploads ONLY:
  - `src/casmi/` (latest merged `main` `ef3655d2a` + `v15_clean`, verified 0 missing transitive imports),
  - `scripts/v15_clean/run_v15_stage.py`,
  - `issuer_v32/` (`v32_5eng_coalesce_sawri/model/`, ~7 MB),
  - 7 clean checkpoints (`fwd6b_v2/ema_best.pt`, `specuni_v33/ema_stage2a.pt`, `specdelta_v2/best.pt`,
    `e2e_v2/best.pt`, `c1_v5/best.pt`, `s1u_v5/ema_final.pt`, `se3/best.pt`) — reusing
    `E2E-v10.2`, `e2e_backbone`, `fh_writer`, and `fh_index` from `casmi-package-v7`,
  - `se3_cache/` (`specembed_ann_v3_library_open_v2`, strict allowlist),
  - `c1_corpus/` (`library_open_v2`, strict allowlist, ZERO NIST / ZERO H2 / ZERO pc_sids),
  - `casmi-v15-release.json`, `casmi-release.json`, and `dataset-metadata.json` (`isPrivate: true`).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_SRC = str(_REPO_ROOT / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from casmi.v8_unify.release_contract import (  # noqa: E402
    C1_CORPUS_ALLOWLIST,
    SOURCE_TREE_ALLOWED_EXTENSIONS,
    SOURCE_TREE_ALLOWED_FILENAMES,
    SPECEMBED_V3_CACHE_ALLOWLIST,
    assert_safe_staging_path,
    validate_c1_corpus_dir,
)
from casmi.v15_clean.serve import PINNED_V15_CHECKPOINT_SHA256  # noqa: E402

VISIBLE_TEST_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
VISIBLE_SAMPLE_SHA256 = "34c45718efeb03b9d130c7f1ed5a1a72f92c8818479a49d5feef08b5a9f18e04"
DATASET_SLUG = "marvintmb/casmi-v15-clean-5eng"
V15_HEADER_NAME = "casmi-v15-release.json"

_DATA_ROOT = _REPO_ROOT if (_REPO_ROOT / "data/db").is_dir() else _REPO_ROOT.parents[1]


def _sha256_file(path: Path) -> dict[str, object]:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "bytes": int(path.stat().st_size)}


def _git_head(repo: Path) -> str:
    try:
        sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def _place_file(src: Path, dst: Path, *, link_mode: str = "copy") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link_mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _copy_src_tree(src_root: Path, dst_root: Path) -> int:
    assert_safe_staging_path(src_root, context="v15_copy_src_tree")
    count = 0
    for f in sorted(src_root.rglob("*")):
        rel = f.relative_to(src_root)
        if f.is_symlink():
            resolved = assert_safe_staging_path(f, allow_root=src_root, context=f"v15_src:{rel.as_posix()}")
        else:
            if "__pycache__" in rel.parts or f.suffix in {".pyc", ".pyo"}:
                continue
            resolved = assert_safe_staging_path(f, allow_root=src_root, context=f"v15_src:{rel.as_posix()}")
        if "__pycache__" in rel.parts or f.suffix in {".pyc", ".pyo"} or not f.is_file():
            continue
        if (
            f.suffix not in SOURCE_TREE_ALLOWED_EXTENSIONS and f.name not in SOURCE_TREE_ALLOWED_FILENAMES
        ) or (
            resolved.suffix not in SOURCE_TREE_ALLOWED_EXTENSIONS and resolved.name not in SOURCE_TREE_ALLOWED_FILENAMES
        ):
            continue
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        count += 1
    return count


def verify_zero_missing_transitive_imports(staging: Path) -> list[str]:
    """AST-verify that every `casmi.*` import reachable from staged v15 scripts resolves under `staging/src`."""
    src_root = staging / "src"
    entry_files = [
        staging / "scripts/v15_clean/run_stage_a.py",
        staging / "scripts/v15_clean/run_v15_stage.py",
        staging / "src/casmi/pipeline/v15_clean/serve.py",
    ]
    visited: set[Path] = set()
    queue: list[tuple[Path, str | None]] = [(p, None) for p in entry_files if p.is_file()]
    missing: list[str] = []

    def _resolve_mod_file(mod: str) -> Path | None:
        parts = mod.split(".")
        if not parts or parts[0] != "casmi":
            return None
        base = src_root.joinpath(*parts)
        if base.with_suffix(".py").is_file():
            return base.with_suffix(".py")
        if (base / "__init__.py").is_file():
            return base / "__init__.py"
        if len(parts) >= 2:
            parent = src_root.joinpath(*parts[:-1])
            if parent.with_suffix(".py").is_file():
                return parent.with_suffix(".py")
            if (parent / "__init__.py").is_file():
                return parent / "__init__.py"
        return None

    while queue:
        fpath, cur_pkg = queue.pop(0)
        if fpath in visited:
            continue
        visited.add(fpath)
        tree = ast.parse(fpath.read_text(), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("casmi"):
                        target = _resolve_mod_file(alias.name)
                        if target is None:
                            missing.append(f"{fpath.relative_to(staging)} -> {alias.name}")
                        elif target not in visited:
                            queue.append((target, alias.name))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 0 and cur_pkg:
                    pkg_parts = cur_pkg.split(".")
                    if fpath.name != "__init__.py":
                        pkg_parts = pkg_parts[:-1]
                    up = max(0, node.level - 1)
                    base_parts = pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
                    full_mod = ".".join(base_parts + ([mod] if mod else []))
                else:
                    full_mod = mod
                if not full_mod.startswith("casmi"):
                    continue
                target = _resolve_mod_file(full_mod)
                if target is None:
                    missing.append(f"{fpath.relative_to(staging)} -> {full_mod}")
                elif target not in visited:
                    queue.append((target, full_mod))
    return sorted(set(missing))


def build_v15_release(
    *,
    out_dir: Path,
    fwd6b_v2_ckpt: Path,
    specuni_v33_ckpt: Path,
    specdelta_v2_ckpt: Path,
    e2e_v2_ckpt: Path,
    c1_v6_ckpt: Path,
    s1u_v5_ckpt: Path,
    se3_ckpt: Path,
    se3_cache_dir: Path,
    c1_corpus_dir: Path,
    issuer_model_dir: Path,
    specuni_v35p1_ckpt: Path | None = None,
    c1_v7_ckpt: Path | None = None,
    secondary_issuer_model_dir: Path | None = None,
    secondary_issuer_weight: float = 0.5,
    isodiff_v3_ckpt: Path | None = None,
    curated_flags_path: Path | None = None,
    s1u_adducts_path: Path | None = None,
    dataset_slug: str = DATASET_SLUG,
    link_mode: str = "copy",
    skip_corpus: bool = False,
) -> dict[str, object]:
    """Build and verify the `v15-clean-5eng` Kaggle delta release dataset."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy clean src/casmi and scripts/v15_clean/{run_stage_a.py,run_v15_stage.py}
    n_src = _copy_src_tree(_REPO_ROOT / "src/casmi", out_dir / "src/casmi")
    _place_file(_REPO_ROOT / "scripts/v15_clean/run_stage_a.py", out_dir / "scripts/v15_clean/run_stage_a.py", link_mode="copy")
    _place_file(_REPO_ROOT / "scripts/v15_clean/run_v15_stage.py", out_dir / "scripts/v15_clean/run_v15_stage.py", link_mode="copy")

    missing = verify_zero_missing_transitive_imports(out_dir)
    if missing:
        raise RuntimeError(f"[build_v15_release] FAIL-CLOSED: missing transitive imports: {missing[:10]}")

    # 2. Stage Issuer model dir (`exact_key_meta.json` + `base_model/*`)
    issuer_dst = out_dir / "issuer_v32"
    assert_safe_staging_path(issuer_model_dir, context="v15_issuer_model_dir")
    for f in sorted(issuer_model_dir.rglob("*")):
        if f.is_file():
            rel = f.relative_to(issuer_model_dir)
            _place_file(f, issuer_dst / rel, link_mode="copy")

    sec_issuer_rel = ""
    if secondary_issuer_model_dir is not None:
        sec_issuer_rel = "issuer_secondary"
        sec_dst = out_dir / sec_issuer_rel
        assert_safe_staging_path(secondary_issuer_model_dir, context="v17_secondary_issuer_model_dir")
        for f in sorted(secondary_issuer_model_dir.rglob("*")):
            if f.is_file():
                rel = f.relative_to(secondary_issuer_model_dir)
                _place_file(f, sec_dst / rel, link_mode="copy")

    # 3. Stage & verify pinned SHA-256 of the delta checkpoints (supports SpecUni v33/v34/v35p1/v36, C1 v7, IsoDiff-v3)
    low_su = str(specuni_v33_ckpt).lower()
    su_key = (
        "specuni_v36"
        if "v36" in low_su
        else ("specuni_v35p1" if "v35p1" in low_su else ("specuni_v34" if "v34" in low_su else "specuni_v33"))
    )
    su_rel = f"{su_key}/ema_stage2a.pt"
    ckpts: dict[str, tuple[Path, str]] = {
        "fwd6b_v2": (fwd6b_v2_ckpt, "fwd6b_v2/ema_best.pt"),
        su_key: (specuni_v33_ckpt, su_rel),
        "specdelta_v2": (specdelta_v2_ckpt, "specdelta_v2/best.pt"),
        "e2e_v2": (e2e_v2_ckpt, "e2e_v2/best.pt"),
        "c1_v6": (c1_v6_ckpt, "c1_v6/best.pt"),
        "s1u_v5": (s1u_v5_ckpt, "s1u_v5/ema_final.pt"),
        "se3": (se3_ckpt, "se3/best.pt"),
    }
    if specuni_v35p1_ckpt is not None:
        ckpts["specuni_v35p1"] = (specuni_v35p1_ckpt, "specuni_v35p1/ema_stage2a.pt")
    if c1_v7_ckpt is not None:
        ckpts["c1_v7"] = (c1_v7_ckpt, "c1_v7/best.pt")
    if isodiff_v3_ckpt is not None:
        ckpts["isodiff_v3"] = (isodiff_v3_ckpt, "isodiff_v3/best.pt")
    ckpt_sha: dict[str, str] = {}
    for name, (src, rel) in ckpts.items():
        assert_safe_staging_path(src, context=f"v15_ckpt:{name}")
        info = _sha256_file(src)
        exp = PINNED_V15_CHECKPOINT_SHA256.get(name)
        if exp and info["sha256"] != exp:
            raise ValueError(f"[build_v15_release] {name} SHA-256 mismatch: {info['sha256']} != {exp}")
        ckpt_sha[name] = str(info["sha256"])
        _place_file(src, out_dir / rel, link_mode=link_mode)

    # 3b. Stage S1U adduct vocabulary (`s1u_v5/adducts.txt`) & curated DB flags (`db/curated_flags.parquet`).
    adducts_src = s1u_adducts_path
    if adducts_src is None:
        cand_a = _DATA_ROOT / "data/corpus/spectra_store/adducts.txt"
        cand_b = c1_corpus_dir / "spectra_store/adducts.txt"
        adducts_src = cand_a if cand_a.is_file() else cand_b
    assert_safe_staging_path(adducts_src, context="v15_s1u_adducts")
    if not adducts_src.is_file():
        raise FileNotFoundError(f"[build_v15_release] Missing S1U adducts.txt: {adducts_src}")
    _place_file(adducts_src, out_dir / "s1u_v5/adducts.txt", link_mode="copy")

    curated_src = curated_flags_path if curated_flags_path is not None else (_DATA_ROOT / "data/db/curated_flags.parquet")
    assert_safe_staging_path(curated_src, context="v15_curated_flags")
    if not curated_src.is_file():
        raise FileNotFoundError(f"[build_v15_release] Missing curated_flags.parquet: {curated_src}")
    _place_file(curated_src, out_dir / "db/curated_flags.parquet", link_mode=link_mode)

    # 4. Stage SE3 cache (allowlisted)
    assert_safe_staging_path(se3_cache_dir, context="v15_se3_cache")
    for rel in sorted(SPECEMBED_V3_CACHE_ALLOWLIST):
        src = se3_cache_dir / rel
        if not src.is_file():
            raise FileNotFoundError(f"[build_v15_release] Missing SE3 cache file: {src}")
        _place_file(src, out_dir / "se3_cache" / rel, link_mode=link_mode)

    # 5. Stage C1 corpus (`library_open_v2`, strictly allowlisted & validated)
    c1_corpus_rel = "c1_corpus"
    if not skip_corpus:
        validate_c1_corpus_dir(c1_corpus_dir, context="v15_c1_corpus")
        for rel in sorted(C1_CORPUS_ALLOWLIST):
            src = c1_corpus_dir / rel
            if not src.is_file():
                raise FileNotFoundError(f"[build_v15_release] Missing C1 corpus file: {src}")
            _place_file(src, out_dir / c1_corpus_rel / rel, link_mode=link_mode)

    # 6. Write casmi-v15-release.json header
    header: dict[str, object] = {
        "schema_version": "casmi_v15_clean_5eng_v1",
        "release_name": "v15-clean-5eng",
        "git_head": _git_head(_REPO_ROOT),
        "dataset_slug": dataset_slug,
        "visible_test_sha256": VISIBLE_TEST_SHA256,
        "visible_sample_sha256": VISIBLE_SAMPLE_SHA256,
        "run_stage_a_relpath": "scripts/v15_clean/run_stage_a.py",
        "run_stage_relpath": "scripts/v15_clean/run_v15_stage.py",
        "issuer_model_relpath": "issuer_v32",
        "secondary_issuer_model_relpath": sec_issuer_rel,
        "secondary_issuer_weight": float(secondary_issuer_weight) if sec_issuer_rel else 0.0,
        "fwd6b_v2_relpath": "fwd6b_v2/ema_best.pt",
        "specuni_v33_relpath": su_rel,
        "specuni_relpath": su_rel,
        "specuni_key": su_key,
        "specuni_v35p1_relpath": "specuni_v35p1/ema_stage2a.pt" if specuni_v35p1_ckpt is not None else "",
        "specdelta_v2_relpath": "specdelta_v2/best.pt",
        "e2e_v2_relpath": "e2e_v2/best.pt",
        "c1_v6_relpath": "c1_v6/best.pt",
        "c1_v7_relpath": "c1_v7/best.pt" if c1_v7_ckpt is not None else "",
        "s1u_v5_relpath": "s1u_v5/ema_final.pt",
        "s1u_adducts_relpath": "s1u_v5/adducts.txt",
        "se3_relpath": "se3/best.pt",
        "isodiff_v3_relpath": "isodiff_v3/best.pt" if isodiff_v3_ckpt is not None else "",
        "se3_cache_relpath": "se3_cache",
        "c1_corpus_relpath": c1_corpus_rel if not skip_corpus else "",
        "curated_flags_relpath": "db/curated_flags.parquet",
        "pass2_enabled": False,
        "pass2_checkpoints": {},
        "pinned_checkpoint_sha256": ckpt_sha,
        "n_src_files": n_src,
    }
    (out_dir / V15_HEADER_NAME).write_text(json.dumps(header, indent=2) + "\n")

    # 7. Write dataset-metadata.json
    slug_tail = dataset_slug.split("/")[-1]
    meta = {
        "title": slug_tail,
        "id": dataset_slug,
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": True,
    }
    (out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    # 8. Write casmi-release.json manifest over all staged files (excluding itself)
    files_manifest: dict[str, dict[str, object]] = {}
    for f in sorted(out_dir.rglob("*")):
        if not f.is_file() or f.name == "casmi-release.json":
            continue
        rel = f.relative_to(out_dir).as_posix()
        files_manifest[rel] = _sha256_file(f)
    (out_dir / "casmi-release.json").write_text(json.dumps({"files": files_manifest}, indent=2) + "\n")
    return header


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=_DATA_ROOT / "data/kaggle/casmi-v15-clean-5eng")
    ap.add_argument("--fwd6b-v2", type=Path, default=_DATA_ROOT / "runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt")
    ap.add_argument(
        "--specuni-v33",
        "--specuni-v34",
        "--specuni-v36",
        dest="specuni_v33",
        type=Path,
        default=_DATA_ROOT / "runs/specuni/v33_alias_clean_stage1/ema_stage2a.pt",
    )
    ap.add_argument("--specuni-v35p1-ckpt", "--specuni-v35p1", dest="specuni_v35p1", type=Path, default=None)
    ap.add_argument("--c1-v7-ckpt", "--c1-v7", dest="c1_v7", type=Path, default=None)
    ap.add_argument("--secondary-issuer-model-dir", "--secondary-issuer-model", dest="secondary_issuer_model", type=Path, default=None)
    ap.add_argument("--secondary-issuer-weight", type=float, default=0.5)
    ap.add_argument("--isodiff-v3", dest="isodiff_v3", type=Path, default=None)
    ap.add_argument("--specdelta-v2", type=Path, default=_DATA_ROOT / "runs/specworld/specdelta_v2/current/best.pt")
    ap.add_argument("--e2e-v2", type=Path, default=_DATA_ROOT / "runs/isoformer/e2e_v2_10x_zeroce/best.pt")
    ap.add_argument("--c1-v6", "--c1-v5", dest="c1_v6", type=Path, default=_DATA_ROOT / "runs/c1_matcher/bag_graph_v6/best.pt")
    ap.add_argument("--s1u-v5", type=Path, default=_DATA_ROOT / "runs/stage1_unified/v5/ema_final.pt")
    ap.add_argument("--s1u-adducts", type=Path, default=None)
    ap.add_argument("--curated-flags", type=Path, default=_DATA_ROOT / "data/db/curated_flags.parquet")
    ap.add_argument("--se3", type=Path, default=_DATA_ROOT / "runs/analogs/specembed_ann_v3/best.pt")
    ap.add_argument("--se3-cache", type=Path, default=_DATA_ROOT / "data/cache/specembed_ann_v3_library_open_v2")
    ap.add_argument("--c1-corpus", type=Path, default=_DATA_ROOT / "data/library_open_v2")
    ap.add_argument(
        "--issuer-model",
        type=Path,
        default=_DATA_ROOT / "data/tmp/issuer_v32_5eng_e2e_20261206/v32_5eng_coalesce_sawri/model",
    )
    ap.add_argument("--dataset-slug", type=str, default=DATASET_SLUG)
    ap.add_argument("--link-mode", choices=("copy", "hardlink"), default="hardlink")
    ap.add_argument("--skip-corpus", action="store_true", help="Skip copying 3.5G c1_corpus (fast local rehearsal only)")
    args = ap.parse_args(argv)

    header = build_v15_release(
        out_dir=args.out,
        fwd6b_v2_ckpt=args.fwd6b_v2,
        specuni_v33_ckpt=args.specuni_v33,
        specdelta_v2_ckpt=args.specdelta_v2,
        e2e_v2_ckpt=args.e2e_v2,
        c1_v6_ckpt=args.c1_v6,
        s1u_v5_ckpt=args.s1u_v5,
        s1u_adducts_path=args.s1u_adducts,
        curated_flags_path=args.curated_flags,
        se3_ckpt=args.se3,
        se3_cache_dir=args.se3_cache,
        c1_corpus_dir=args.c1_corpus,
        issuer_model_dir=args.issuer_model,
        specuni_v35p1_ckpt=args.specuni_v35p1,
        c1_v7_ckpt=args.c1_v7,
        secondary_issuer_model_dir=args.secondary_issuer_model,
        secondary_issuer_weight=float(args.secondary_issuer_weight),
        isodiff_v3_ckpt=args.isodiff_v3,
        dataset_slug=args.dataset_slug,
        link_mode=args.link_mode,
        skip_corpus=args.skip_corpus,
    )
    print(json.dumps({"status": "ok", "out": str(args.out), "n_src_files": header["n_src_files"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
