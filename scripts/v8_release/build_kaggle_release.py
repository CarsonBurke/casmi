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
import sys
from pathlib import Path

_REPO_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from casmi.v8_unify.release_contract import (  # noqa: E402
    C1_CORPUS_ALLOWLIST,
    DATA_ROOT_OPTIONAL_RELPATHS,
    DATA_ROOT_REQUIRED_RELPATHS,
    DISTILL_SE3_CACHE_ALLOWLIST,
    FORMULA_INDEX_ALLOWLIST,
    MODULAR_NP_BANK_ALLOWLIST,
    SOURCE_TREE_ALLOWED_EXTENSIONS,
    SOURCE_TREE_ALLOWED_FILENAMES,
    SPECEMBED_V3_CACHE_ALLOWLIST,
    SPECGEN_DONOR_STORE_ALLOWLIST,
    assert_safe_staging_path,
    parse_exclude_keys_global_file,
    parse_per_qid_exclude_keys_file,
    resolve_pinned_c1_corpus_name,
    resolve_pinned_c1_corpus_spectra_meta_sha256,
    resolve_pinned_c1_corpus_spectra_store_sha256,
    resolve_pinned_c1_corpus_structures_sha256,
    validate_c1_corpus_dir,
    validate_formula_index_dir,
    validate_modular_np_bank_dir,
    validate_specgen_donor_store_dir,
    validate_staged_exclude_keys_json,
    validate_v14_bundle_identity,
)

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
    """Copy clean Python source files from `src_root` with fail-closed path, symlink, & extension guards."""
    assert_safe_staging_path(src_root, context="copy_src_tree")
    count = 0
    for f in sorted(src_root.rglob("*")):
        rel = f.relative_to(src_root)
        # Check symlinks BEFORE any skip or stat/copy so a symlink to forbidden H2/NIST always fails closed!
        if f.is_symlink():
            resolved = assert_safe_staging_path(f, allow_root=src_root, context=f"copy_src_tree:{rel.as_posix()}")
        else:
            if "__pycache__" in rel.parts or f.suffix in {".pyc", ".pyo"}:
                continue
            resolved = assert_safe_staging_path(f, allow_root=src_root, context=f"copy_src_tree:{rel.as_posix()}")
        if "__pycache__" in rel.parts or f.suffix in {".pyc", ".pyo"}:
            continue
        if not f.is_file():
            continue
        if (
            f.suffix not in SOURCE_TREE_ALLOWED_EXTENSIONS
            and f.name not in SOURCE_TREE_ALLOWED_FILENAMES
        ) or (
            resolved.suffix not in SOURCE_TREE_ALLOWED_EXTENSIONS
            and resolved.name not in SOURCE_TREE_ALLOWED_FILENAMES
        ):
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


def _copy_dir_tree(
    src_dir: Path,
    dst_dir: Path,
    *,
    allowed_relpaths: frozenset[str] | set[str],
) -> list[str]:
    """Copy ONLY explicitly allowlisted runtime files from a store/index directory.

    Enforces fail-closed forbidden-path (`h2_frozen*`, `splits/h2*`, `nist*`, `pc_sids`/`pcsid`)
    and symlink-escape checks on EVERY entry BEFORE skipping or opening, and never stages any
    unallowlisted extra file.
    """
    if not allowed_relpaths:
        raise ValueError(f"copy_dir_tree:{dst_dir.name}: explicit non-empty allowed_relpaths is required")
    allow_set = frozenset(allowed_relpaths)
    assert_safe_staging_path(src_dir, context=f"copy_dir_tree:{dst_dir.name}")
    rels: list[str] = []
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(src_dir.rglob("*")):
        rel = f.relative_to(src_dir)
        # Enforce forbidden-path & symlink-escape checks on EVERY entry BEFORE skipping, following, or opening!
        assert_safe_staging_path(f, allow_root=src_dir, context=f"copy_dir_tree:{dst_dir.name}")
        if "__pycache__" in rel.parts or f.suffix in {".pyc", ".pyo"}:
            continue
        if not f.is_file():
            continue
        rel_posix = rel.as_posix()
        if rel_posix not in allow_set:
            continue
        assert_safe_staging_path(
            f,
            allow_root=src_dir,
            allowlist=allow_set,
            context=f"copy_dir_tree:{dst_dir.name}:{rel_posix}",
        )
        dst = dst_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        rels.append(rel_posix)
    return rels


def _copy_allowlisted_data_root(
    src_dir: Path,
    dst_dir: Path,
    *,
    required_relpaths: tuple[str, ...] = DATA_ROOT_REQUIRED_RELPATHS,
    optional_relpaths: tuple[str, ...] = DATA_ROOT_OPTIONAL_RELPATHS,
) -> list[str]:
    """Copy ONLY the explicit runtime allowlist from `--data-root` (NEVER walks or opens unallowlisted paths)."""
    assert_safe_staging_path(src_dir, context="data_root")
    allowlist = frozenset((*required_relpaths, *optional_relpaths))
    dst_dir.mkdir(parents=True, exist_ok=True)
    rels: list[str] = []

    for rel in required_relpaths:
        rel_p = Path(rel)
        if rel_p.is_absolute() or ".." in rel_p.parts:
            raise ValueError(f"data_root allowlist contains unsafe relative path: {rel!r}")
        cand = src_dir / rel_p
        if not (cand.is_symlink() or cand.exists()):
            raise FileNotFoundError(f"data_root missing required runtime allowlist file: {rel}")
        assert_safe_staging_path(cand, allow_root=src_dir, allowlist=allowlist, context=f"data_root:{rel}")
        if not cand.is_file():
            raise FileNotFoundError(f"data_root required runtime allowlist entry is not a file: {rel}")
        dst = dst_dir / rel_p
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand, dst)
        rels.append(rel_p.as_posix())

    for rel in optional_relpaths:
        rel_p = Path(rel)
        if rel_p.is_absolute() or ".." in rel_p.parts:
            raise ValueError(f"data_root optional allowlist contains unsafe relative path: {rel!r}")
        cand = src_dir / rel_p
        if not (cand.is_symlink() or cand.exists()):
            continue
        assert_safe_staging_path(cand, allow_root=src_dir, allowlist=allowlist, context=f"data_root:{rel}")
        if not cand.is_file():
            continue
        dst = dst_dir / rel_p
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand, dst)
        rels.append(rel_p.as_posix())

    return sorted(rels)


def _verify_staged_v14_dependencies(
    *,
    bundle_raw: dict,
    staging: Path,
    relpaths: dict[str, str | None],
    bundle_sha256: str | None = None,
    c1_gate_exact_eligible: bool = False,
    require_v14: bool = False,
) -> None:
    """Fail-closed completeness, identity, FormulaHead, & manifest check for v14-specworld-clean-issuer releases."""
    disp = bundle_raw.get("displacement_policy") or {}
    is_v14 = bool(require_v14 or disp.get("enabled") or str(bundle_raw.get("version", "")).startswith("v14"))
    if not is_v14:
        return

    ident = validate_v14_bundle_identity(
        bundle_raw=bundle_raw,
        bundle_sha256=bundle_sha256,
        require_v14=True,
        context="build_kaggle_release",
    )

    missing: list[str] = []
    for req_k in ("fwd45_relpath", "fwd5_relpath", "fwd6_relpath", "e2e_v2_relpath", "tc_v3_relpath"):
        if not relpaths.get(req_k):
            missing.append(req_k)
    if ident.c1_enabled and not relpaths.get("c1_relpath"):
        missing.append("c1_relpath")
    pinned_c1 = resolve_pinned_c1_corpus_name(
        bundle_raw,
        c1_gate_exact_eligible=bool(c1_gate_exact_eligible or ident.c1_gate_exact_eligible),
    )
    pinned_c1_sha = (
        resolve_pinned_c1_corpus_structures_sha256(
            bundle_raw,
            c1_gate_exact_eligible=bool(c1_gate_exact_eligible or ident.c1_gate_exact_eligible),
            pinned_corpus_name=pinned_c1,
            context="build_kaggle_release:c1_corpus",
        )
        if pinned_c1 is not None
        else None
    )
    pinned_c1_meta_sha = (
        resolve_pinned_c1_corpus_spectra_meta_sha256(
            bundle_raw,
            c1_gate_exact_eligible=bool(c1_gate_exact_eligible or ident.c1_gate_exact_eligible),
            pinned_corpus_name=pinned_c1,
            context="build_kaggle_release:c1_corpus",
        )
        if pinned_c1 is not None
        else None
    )
    pinned_c1_store_sha = (
        resolve_pinned_c1_corpus_spectra_store_sha256(
            bundle_raw,
            c1_gate_exact_eligible=bool(c1_gate_exact_eligible or ident.c1_gate_exact_eligible),
            pinned_corpus_name=pinned_c1,
            context="build_kaggle_release:c1_corpus",
        )
        if pinned_c1 is not None
        else None
    )
    if ident.c1_enabled and pinned_c1 is not None and not relpaths.get("c1_corpus_relpath"):
        missing.append(f"c1_corpus_relpath (pinned corpus {pinned_c1!r})")
    if ident.pass2_enabled:
        if not relpaths.get("specuni_v29_relpath"):
            missing.append("specuni_v29_relpath")
        gen_keys = ("gc_v2_relpath", "isorefine_v2_relpath", "specgen_v4_relpath", "modular_np_relpath")
        if not any(relpaths.get(k) for k in gen_keys):
            missing.append(f"at least one Pass-2 generator ({'/'.join(gen_keys)})")
        if relpaths.get("gc_v2_relpath"):
            for dep_k in (
                "specembed_v3_relpath",
                "specembed_v3_cache_relpath",
                "distill_se3_cache_relpath",
                "lib_open_structures_relpath",
            ):
                if not relpaths.get(dep_k):
                    missing.append(f"gc_v2:{dep_k}")
        if relpaths.get("isorefine_v2_relpath") or relpaths.get("specgen_v4_relpath"):
            for dep_k in ("specembed_v2_relpath", "specuni_trunk_relpath", "specgen_donor_store_relpath"):
                if not relpaths.get(dep_k):
                    missing.append(f"isorefine_or_specgen:{dep_k}")
        if relpaths.get("modular_np_relpath"):
            for dep_k in ("modular_np_bank_relpath", "data_root_relpath"):
                if not relpaths.get(dep_k):
                    missing.append(f"modular_np:{dep_k}")

    if missing:
        raise ValueError(
            f"Refusing to stage incomplete v14 release bundle (version={bundle_raw.get('version')!r}); "
            f"missing required dependencies: {missing}"
        )

    if relpaths.get("c1_corpus_relpath"):
        c1_dir = staging / str(relpaths["c1_corpus_relpath"])
        validate_c1_corpus_dir(
            c1_dir,
            expected_structures_sha256=pinned_c1_sha,
            expected_spectra_meta_sha256=pinned_c1_meta_sha,
            expected_spectra_store_sha256=pinned_c1_store_sha,
            pinned_corpus_name=pinned_c1,
            verify_payload_hashes=True,
            context="build_kaggle_release:c1_corpus",
        )

    if relpaths.get("fh_index_relpath"):
        validate_formula_index_dir(
            staging / str(relpaths["fh_index_relpath"]),
            context="build_kaggle_release:fh_index_dir",
        )

    if relpaths.get("specgen_donor_store_relpath"):
        validate_specgen_donor_store_dir(
            staging / str(relpaths["specgen_donor_store_relpath"]),
            context="build_kaggle_release:specgen_donor_store",
        )

    if relpaths.get("modular_np_bank_relpath"):
        validate_modular_np_bank_dir(
            staging / str(relpaths["modular_np_bank_relpath"]),
            context="build_kaggle_release:modular_np_bank",
        )

    # Verify donor cache manifests exist and have required files inside staging
    if relpaths.get("specembed_v3_cache_relpath"):
        se3_dir = staging / str(relpaths["specembed_v3_cache_relpath"])
        for req_f in ("meta.json", "keys.parquet", "embeddings.npy"):
            if not (se3_dir / req_f).is_file():
                raise FileNotFoundError(f"Staged specembed_v3_cache missing required file: {req_f}")
        meta = json.loads((se3_dir / "meta.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid specembed_v3_cache meta.json in {se3_dir}")

    if relpaths.get("distill_se3_cache_relpath"):
        dist_dir = staging / str(relpaths["distill_se3_cache_relpath"])
        for req_f in (
            "meta.json",
            "polarity_manifest.json",
            "keys.parquet",
            "embeddings.npy",
            "embeddings_pos.npy",
            "embeddings_neg.npy",
        ):
            if not (dist_dir / req_f).is_file():
                raise FileNotFoundError(f"Staged distill_se3_cache missing required file: {req_f}")
        pol_man = json.loads((dist_dir / "polarity_manifest.json").read_text(encoding="utf-8"))
        if not isinstance(pol_man, dict) or not pol_man.get("polarity_manifest_sha256"):
            raise ValueError("Staged distill_se3_cache polarity_manifest.json missing polarity_manifest_sha256")

    if relpaths.get("exclude_keys_global_relpath"):
        validate_staged_exclude_keys_json(
            staging / str(relpaths["exclude_keys_global_relpath"]),
            kind="global",
            context="build_kaggle_release:exclude_keys_global",
        )
    if relpaths.get("per_qid_exclude_keys_relpath"):
        validate_staged_exclude_keys_json(
            staging / str(relpaths["per_qid_exclude_keys_relpath"]),
            kind="per_qid",
            context="build_kaggle_release:per_qid_exclude_keys",
        )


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
    c1_corpus_dir: Path | None = None,
    c1_gate_exact_eligible: bool = False,
    gc_v2_ckpt: Path | None = None,
    specuni_v29_ckpt: Path | None = None,
    distill_se3_cache: Path | None = None,
    fh_writer_ckpt: Path | None = None,
    fh_index_dir: Path | None = None,
    isorefine_v2_ckpt: Path | None = None,
    specgen_v4_ckpt: Path | None = None,
    specgen_donor_store: Path | None = None,
    modular_np_ckpt: Path | None = None,
    modular_np_bank: Path | None = None,
    specembed_v2_ckpt: Path | None = None,
    specembed_v3_ckpt: Path | None = None,
    specembed_v3_cache: Path | None = None,
    specuni_trunk_ckpt: Path | None = None,
    lib_open_structures: Path | None = None,
    db_structures: Path | None = None,
    data_root: Path | None = None,
    exclude_keys_global: Path | None = None,
    per_qid_exclude_keys: Path | None = None,
    slot_fill_weights: Path | None = None,
    no_fwd40: bool = False,
    fwd5_latent_ce: bool = False,
    e2e_max_candidates: int = 64,
    commit_stub: bool = False,
    require_v14: bool = False,
) -> dict:
    # Enforce fail-closed forbidden-path guard BEFORE opening or reading any top-level input!
    assert_safe_staging_path(repo_root, context="repo_root")
    assert_safe_staging_path(out_dir, context="out_dir")
    assert_safe_staging_path(bundle_json, context="bundle_json")
    assert_safe_staging_path(fwd45_ckpt, context="fwd45_ckpt")
    if slot_fill_weights is not None:
        assert_safe_staging_path(slot_fill_weights, context="slot_fill_weights")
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
    disp_raw = bundle_raw.get("displacement_policy") or {}
    is_v14_target = bool(
        require_v14
        or "v14" in str(dataset_slug).lower()
        or str(bundle_name).lower().startswith("v14")
        or bool(disp_raw.get("enabled"))
        or str(bundle_raw.get("version", "")).startswith("v14")
    )
    pinned_c1_name = resolve_pinned_c1_corpus_name(
        bundle_raw,
        c1_gate_exact_eligible=bool(c1_gate_exact_eligible),
    )
    pinned_c1_sha = (
        resolve_pinned_c1_corpus_structures_sha256(
            bundle_raw,
            c1_gate_exact_eligible=bool(c1_gate_exact_eligible),
            pinned_corpus_name=pinned_c1_name,
            context="build_kaggle_release:c1_corpus",
        )
        if pinned_c1_name is not None
        else None
    )
    pinned_c1_meta_sha = (
        resolve_pinned_c1_corpus_spectra_meta_sha256(
            bundle_raw,
            c1_gate_exact_eligible=bool(c1_gate_exact_eligible),
            pinned_corpus_name=pinned_c1_name,
            context="build_kaggle_release:c1_corpus",
        )
        if pinned_c1_name is not None
        else None
    )
    pinned_c1_store_sha = (
        resolve_pinned_c1_corpus_spectra_store_sha256(
            bundle_raw,
            c1_gate_exact_eligible=bool(c1_gate_exact_eligible),
            pinned_corpus_name=pinned_c1_name,
            context="build_kaggle_release:c1_corpus",
        )
        if pinned_c1_name is not None
        else None
    )
    if is_v14_target:
        validate_v14_bundle_identity(
            bundle_raw=bundle_raw,
            require_v14=True,
            context="build_kaggle_release",
        )
    if fh_index_dir is not None:
        assert_safe_staging_path(fh_index_dir, context="fh_index_dir")
        validate_formula_index_dir(fh_index_dir, context="build_kaggle_release:fh_index_dir")
    if c1_corpus_dir is not None:
        assert_safe_staging_path(c1_corpus_dir, context="c1_corpus_dir")
        validate_c1_corpus_dir(
            c1_corpus_dir,
            expected_structures_sha256=pinned_c1_sha,
            expected_spectra_meta_sha256=pinned_c1_meta_sha,
            expected_spectra_store_sha256=pinned_c1_store_sha,
            pinned_corpus_name=pinned_c1_name,
            verify_payload_hashes=True,
            context="build_kaggle_release:c1_corpus",
        )
    if specgen_donor_store is not None:
        assert_safe_staging_path(specgen_donor_store, context="specgen_donor_store")
        validate_specgen_donor_store_dir(
            specgen_donor_store,
            context="build_kaggle_release:specgen_donor_store",
        )
    if modular_np_bank is not None:
        assert_safe_staging_path(modular_np_bank, context="modular_np_bank")
        validate_modular_np_bank_dir(
            modular_np_bank,
            context="build_kaggle_release:modular_np_bank",
        )

    staging = out_dir.with_name(f".{out_dir.name}.staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    # 1. Copy clean src/casmi/ (fail-closed forbidden-path, symlink-escape, & extension guards)
    try:
        src_casmi_root = repo_root / "src/casmi"
        assert_safe_staging_path(src_casmi_root, allow_root=repo_root, context="src_tree")
        n_src = _copy_src_tree(src_casmi_root, staging / "src/casmi")
        if n_src < 50:
            raise RuntimeError(f"Unexpectedly few files copied from src/casmi: {n_src}")

        # 2. Copy serving scripts (fail-closed path & symlink guards BEFORE opening/copying!)
        scripts_src_root = repo_root / "scripts/v8_release"
        assert_safe_staging_path(scripts_src_root, allow_root=repo_root, context="serving_scripts_dir")
        scripts_dst = staging / "scripts/v8_release"
        scripts_dst.mkdir(parents=True, exist_ok=True)
        for name in ("serve_v8_on_v7fix.py", "run_v8_stage.py"):
            src_p = scripts_src_root / name
            resolved_src = assert_safe_staging_path(
                src_p, allow_root=scripts_src_root, context=f"serving_script:{name}"
            )
            if resolved_src.suffix != ".py":
                raise ValueError(f"serving_script:{name}: expected .py script, got {resolved_src}")
            if not src_p.is_file():
                raise FileNotFoundError(f"Missing serving script: {src_p}")
            shutil.copy2(src_p, scripts_dst / name)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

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
        "c1_corpus_relpath": None,
        "gc_v2_relpath": None,
        "specuni_v29_relpath": None,
        "distill_se3_cache_relpath": None,
        "fh_writer_relpath": None,
        "fh_index_relpath": None,
        "isorefine_v2_relpath": None,
        "specgen_v4_relpath": None,
        "specgen_donor_store_relpath": None,
        "modular_np_relpath": None,
        "modular_np_bank_relpath": None,
        "specembed_v2_relpath": None,
        "specembed_v3_relpath": None,
        "specembed_v3_cache_relpath": None,
        "specuni_trunk_relpath": None,
        "lib_open_structures_relpath": None,
        "db_structures_relpath": None,
        "data_root_relpath": None,
        "exclude_keys_global_relpath": None,
        "per_qid_exclude_keys_relpath": None,
    }
    for hdr_key, rel_dst, src_opt in (
        ("fwd5_relpath", "fwd5/ema_best.pt", fwd5_ckpt),
        ("fwd6_relpath", "fwd6b/ema_best.pt", fwd6_ckpt),
        ("e2e_v2_relpath", "e2e_v2/best.pt", e2e_v2_ckpt),
        ("tc_v3_relpath", "tc_v3/ema_best.pt", tc_v3_ckpt),
        ("c1_relpath", "c1_v4/best.pt", c1_ckpt),
        ("gc_v2_relpath", "gc_v2/best.pt", gc_v2_ckpt),
        ("specuni_v29_relpath", "specuni_v29/ema_stage2b.pt", specuni_v29_ckpt),
        ("fh_writer_relpath", "formula_head/best_bf16.pt", fh_writer_ckpt),
        ("isorefine_v2_relpath", "isorefine_v2/best.pt", isorefine_v2_ckpt),
        ("specgen_v4_relpath", "specgen_v4/best.pt", specgen_v4_ckpt),
        ("modular_np_relpath", "modular_np/best.pt", modular_np_ckpt),
        ("specembed_v2_relpath", "specembed_v2/best.pt", specembed_v2_ckpt),
        ("specembed_v3_relpath", "specembed_v3/best.pt", specembed_v3_ckpt),
        ("specuni_trunk_relpath", "specuni_trunk/ema_stage2b.pt", specuni_trunk_ckpt),
        ("lib_open_structures_relpath", "lib_open/structures.parquet", lib_open_structures),
        ("db_structures_relpath", "db/structures.parquet", db_structures),
    ):
        if src_opt is not None:
            try:
                assert_safe_staging_path(src_opt, context=f"artifact:{rel_dst}")
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            if not src_opt.is_file():
                shutil.rmtree(staging, ignore_errors=True)
                raise FileNotFoundError(f"Missing optional artifact for {rel_dst}: {src_opt}")
            dst_p = staging / rel_dst
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_opt, dst_p)
            extra_artifacts[rel_dst] = _sha256_file(dst_p)
            ckpt_relpaths[hdr_key] = rel_dst

    # Parse any supported embargo format (JSON list/dict OR newline-delimited text) and serialize canonical sorted JSON!
    if exclude_keys_global is not None:
        rel_dst = "exclusions/exclude_keys_global.json"
        try:
            assert_safe_staging_path(exclude_keys_global, context=f"artifact:{rel_dst}")
            parsed_global = parse_exclude_keys_global_file(
                exclude_keys_global,
                context="build_kaggle_release:exclude_keys_global",
            )
            dst_p = staging / rel_dst
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            dst_p.write_text(json.dumps(parsed_global, indent=2) + "\n", encoding="utf-8")
            validate_staged_exclude_keys_json(dst_p, kind="global", context="build_kaggle_release:exclude_keys_global")
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        extra_artifacts[rel_dst] = _sha256_file(dst_p)
        ckpt_relpaths["exclude_keys_global_relpath"] = rel_dst

    if per_qid_exclude_keys is not None:
        rel_dst = "exclusions/per_qid_exclude_keys.json"
        try:
            assert_safe_staging_path(per_qid_exclude_keys, context=f"artifact:{rel_dst}")
            parsed_pq = parse_per_qid_exclude_keys_file(
                per_qid_exclude_keys,
                context="build_kaggle_release:per_qid_exclude_keys",
            )
            dst_p = staging / rel_dst
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            dst_p.write_text(json.dumps(parsed_pq, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            validate_staged_exclude_keys_json(dst_p, kind="per_qid", context="build_kaggle_release:per_qid_exclude_keys")
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        extra_artifacts[rel_dst] = _sha256_file(dst_p)
        ckpt_relpaths["per_qid_exclude_keys_relpath"] = rel_dst

    for hdr_key, rel_dst, src_dir_opt, allowlist_opt in (
        ("c1_corpus_relpath", "c1_corpus", c1_corpus_dir, C1_CORPUS_ALLOWLIST),
        ("distill_se3_cache_relpath", "distill_se3_cache", distill_se3_cache, DISTILL_SE3_CACHE_ALLOWLIST),
        ("fh_index_relpath", "formula_head/index", fh_index_dir, FORMULA_INDEX_ALLOWLIST),
        ("specgen_donor_store_relpath", "specgen_donor_store", specgen_donor_store, SPECGEN_DONOR_STORE_ALLOWLIST),
        ("modular_np_bank_relpath", "modular_np_bank", modular_np_bank, MODULAR_NP_BANK_ALLOWLIST),
        ("specembed_v3_cache_relpath", "specembed_v3_cache", specembed_v3_cache, SPECEMBED_V3_CACHE_ALLOWLIST),
    ):
        if src_dir_opt is not None:
            try:
                assert_safe_staging_path(src_dir_opt, context=f"dir:{rel_dst}")
                if not src_dir_opt.is_dir():
                    raise FileNotFoundError(f"Missing optional store/index directory for {rel_dst}: {src_dir_opt}")
                copied_sub = _copy_dir_tree(src_dir_opt, staging / rel_dst, allowed_relpaths=allowlist_opt)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            if not copied_sub:
                shutil.rmtree(staging, ignore_errors=True)
                raise ValueError(f"Staged directory {rel_dst} from {src_dir_opt} is empty")
            for sub in copied_sub:
                sub_rel = f"{rel_dst}/{sub}"
                extra_artifacts[sub_rel] = _sha256_file(staging / sub_rel)
            ckpt_relpaths[hdr_key] = rel_dst

    # `--data-root` uses an EXPLICIT runtime file allowlist (NEVER recursive copy/hash!)
    if data_root is not None:
        rel_dst = "modular_data_root"
        try:
            assert_safe_staging_path(data_root, context="data_root")
            if not data_root.is_dir():
                raise FileNotFoundError(f"Missing data_root directory for {rel_dst}: {data_root}")
            copied_sub = _copy_allowlisted_data_root(data_root, staging / rel_dst)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        if not copied_sub:
            shutil.rmtree(staging, ignore_errors=True)
            raise ValueError(f"Staged allowlisted directory {rel_dst} from {data_root} is empty")
        for sub in copied_sub:
            sub_rel = f"{rel_dst}/{sub}"
            extra_artifacts[sub_rel] = _sha256_file(staging / sub_rel)
        ckpt_relpaths["data_root_relpath"] = rel_dst

    bundle_digest = _sha256_file(staging / "model_bundle.json")
    try:
        _verify_staged_v14_dependencies(
            bundle_raw=bundle_raw,
            staging=staging,
            relpaths=ckpt_relpaths,
            bundle_sha256=str(bundle_digest["sha256"]),
            c1_gate_exact_eligible=bool(c1_gate_exact_eligible),
            require_v14=is_v14_target,
        )
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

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
        "bundle_sha256": bundle_digest["sha256"],
        "bundle_relpath": "model_bundle.json",
        "slot_fill_weights_relpath": slot_fill_rel,
        "git_head": _git_head(repo_root),
        "zero_nist": True,
        "zero_pc_sids": True,
        "no_fwd40": bool(no_fwd40),
        "fwd5_latent_ce": bool(fwd5_latent_ce),
        "c1_gate_exact_eligible": bool(c1_gate_exact_eligible or c1_ckpt is not None),
        "c1_pinned_corpus": pinned_c1_name,
        "c1_pinned_corpus_structures_sha256": pinned_c1_sha,
        "c1_pinned_corpus_spectra_meta_sha256": pinned_c1_meta_sha,
        "c1_pinned_corpus_spectra_store_sha256": pinned_c1_store_sha,
        "e2e_tta_mode": "fast_v1",
        "e2e_v2_tta_mode": "fast_v2_step_e3_nan" if e2e_v2_ckpt is not None else None,
        "e2e_max_candidates": int(e2e_max_candidates),
        "e2e_anchor": 16,
        "max_scans": 16,
        "top_k": 64,
        "commit_stub": commit_stub_spec,
        **ckpt_relpaths,
        "artifacts": {
            "model_bundle.json": bundle_digest,
            "fwd45/ema_fixed.pt": _sha256_file(staging / "fwd45/ema_fixed.pt"),
            **extra_artifacts,
            "scripts/v8_release/serve_v8_on_v7fix.py": _sha256_file(scripts_dst / "serve_v8_on_v7fix.py"),
            "scripts/v8_release/run_v8_stage.py": _sha256_file(scripts_dst / "run_v8_stage.py"),
        },
    }
    if is_v14_target:
        validate_v14_bundle_identity(
            bundle_raw=bundle_raw,
            v8_header=header,
            bundle_sha256=str(bundle_digest["sha256"]),
            require_v14=True,
            context="build_kaggle_release:header",
        )
    (staging / "casmi-v8-release.json").write_text(json.dumps(header, indent=2, sort_keys=True) + "\n")

    # 5. Write casmi-release.json (exact SHA-256 + byte count for EVERY file except metadata/manifest)
    files_map: dict[str, dict[str, object]] = {}
    total_bytes = 0
    for f in sorted(staging.rglob("*")):
        assert_safe_staging_path(f, allow_root=staging, context="build_kaggle_release:manifest")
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
    ap.add_argument("--c1-corpus-dir", type=Path, default=None)
    ap.add_argument("--c1-gate-exact-eligible", action="store_true")
    ap.add_argument("--gc-v2-ckpt", type=Path, default=None)
    ap.add_argument("--specuni-v29-ckpt", type=Path, default=None)
    ap.add_argument("--distill-se3-cache", type=Path, default=None)
    ap.add_argument("--fh-writer-ckpt", type=Path, default=None)
    ap.add_argument("--fh-index-dir", type=Path, default=None)
    ap.add_argument("--isorefine-v2-ckpt", type=Path, default=None)
    ap.add_argument("--specgen-v4-ckpt", type=Path, default=None)
    ap.add_argument("--specgen-donor-store", type=Path, default=None)
    ap.add_argument("--modular-np-ckpt", type=Path, default=None)
    ap.add_argument("--modular-np-bank", type=Path, default=None)
    ap.add_argument("--specembed-v2-ckpt", type=Path, default=None)
    ap.add_argument("--specembed-v3-ckpt", type=Path, default=None)
    ap.add_argument("--specembed-v3-cache", type=Path, default=None)
    ap.add_argument("--specuni-trunk-ckpt", type=Path, default=None)
    ap.add_argument("--lib-open-structures", type=Path, default=None)
    ap.add_argument("--db-structures", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--exclude-keys-global", type=Path, default=None)
    ap.add_argument("--per-qid-exclude-keys", type=Path, default=None)
    ap.add_argument("--no-fwd40", action="store_true")
    ap.add_argument("--fwd5-latent-ce", action="store_true")
    ap.add_argument("--e2e-max-candidates", type=int, default=64)
    ap.add_argument("--commit-stub", action="store_true")
    ap.add_argument("--require-v14", action="store_true", help="Fail closed unless staging a complete v14 release bundle")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--slug", type=str, default=DATASET_SLUG)
    args = ap.parse_args()
    stage_dataset(
        repo_root=args.repo.resolve(),
        bundle_json=args.bundle_json,
        bundle_name=args.bundle_name,
        slot_fill_weights=args.slot_fill_weights,
        fwd45_ckpt=args.fwd45_ckpt,
        fwd5_ckpt=args.fwd5_ckpt,
        fwd6_ckpt=args.fwd6_ckpt,
        e2e_v2_ckpt=args.e2e_v2_ckpt,
        tc_v3_ckpt=args.tc_v3_ckpt,
        c1_ckpt=args.c1_ckpt,
        c1_corpus_dir=args.c1_corpus_dir,
        c1_gate_exact_eligible=bool(args.c1_gate_exact_eligible),
        gc_v2_ckpt=args.gc_v2_ckpt,
        specuni_v29_ckpt=args.specuni_v29_ckpt,
        distill_se3_cache=args.distill_se3_cache,
        fh_writer_ckpt=args.fh_writer_ckpt,
        fh_index_dir=args.fh_index_dir,
        isorefine_v2_ckpt=args.isorefine_v2_ckpt,
        specgen_v4_ckpt=args.specgen_v4_ckpt,
        specgen_donor_store=args.specgen_donor_store,
        modular_np_ckpt=args.modular_np_ckpt,
        modular_np_bank=args.modular_np_bank,
        specembed_v2_ckpt=args.specembed_v2_ckpt,
        specembed_v3_ckpt=args.specembed_v3_ckpt,
        specembed_v3_cache=args.specembed_v3_cache,
        specuni_trunk_ckpt=args.specuni_trunk_ckpt,
        lib_open_structures=args.lib_open_structures,
        db_structures=args.db_structures,
        data_root=args.data_root,
        exclude_keys_global=args.exclude_keys_global,
        per_qid_exclude_keys=args.per_qid_exclude_keys,
        no_fwd40=bool(args.no_fwd40),
        fwd5_latent_ce=bool(args.fwd5_latent_ce),
        e2e_max_candidates=int(args.e2e_max_candidates),
        commit_stub=bool(args.commit_stub),
        require_v14=bool(args.require_v14),
        out_dir=args.out.resolve(),
        dataset_slug=args.slug,
    )


if __name__ == "__main__":
    main()
