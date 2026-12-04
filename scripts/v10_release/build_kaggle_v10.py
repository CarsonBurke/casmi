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

from casmi.analogs_embed import validate_specembed_index_compatibility
from casmi.v10_native.specgen_serve import (
    MODULAR_NP_DONOR_BANK_FILES,
    inspect_specembed_checkpoint_meta,
    validate_specgen_specembed_compatibility,
)
from casmi.writer.specgen_v4 import SPECGEN_DONOR_STORE_INFER_FILES

ROOT = Path("/home/marvin/Documents/repositories/casmi")
DEFAULT_OUT = ROOT / "data/kaggle/casmi-v10-release"
DEFAULT_WRITER_PARTS = ROOT / "data/kaggle/casmi-writer-c2-slotfill-parts"
INVERSE_CATALOGUE_SHA256 = "d52f708b7f562da9de26d5d2a0f50ed1a4183703885c8ce2c4db1604706a50a4"
VISIBLE_TEST_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
VISIBLE_SAMPLE_SHA256 = "34c45718efeb03b9d130c7f1ed5a1a72f92c8818479a49d5feef08b5a9f18e04"
DATASET_SLUG = "marvintmb/casmi-v10-release"
LIBRARY_STORE_FILES = ("mz.npy", "intensity.npy", "peak_off.npy", "ce.npy", "meta.parquet", "adducts.txt")
SPECGEN_DONOR_STORE_FILES = SPECGEN_DONOR_STORE_INFER_FILES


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


def _module_file(mod: str, src_root: Path) -> Path | None:
    """Resolve an exact `casmi.*` module name to its `.py` or `__init__.py` file under `src_root`."""
    parts = mod.split(".")
    if not parts or parts[0] != "casmi":
        return None
    cand_py = src_root.joinpath(*parts).with_suffix(".py")
    if cand_py.is_file():
        return cand_py.resolve()
    cand_pkg = src_root.joinpath(*parts, "__init__.py")
    if cand_pkg.is_file():
        return cand_pkg.resolve()
    return None


def _resolve_relative_mod(cur_file: Path, src_root: Path, level: int, module: str | None) -> str | None:
    """Resolve a relative `from ... import` inside `src_root/casmi/...` to an absolute `casmi.*` module."""
    try:
        rel = cur_file.resolve().relative_to(src_root.resolve())
    except ValueError:
        return None
    pkg_parts = list(rel.parts[:-1])
    if not pkg_parts or pkg_parts[0] != "casmi":
        return None
    up = level - 1
    if up > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts
    if module:
        return ".".join([*base, *module.split(".")])
    return ".".join(base)


def _extract_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _extract_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _extract_target_names(target.value, out)


def _collect_block_exports(stmts: list[ast.stmt], names: set[str], star_mods: list[tuple[int, str | None]]) -> bool:
    """Collect module-level defined/imported names from `stmts`. Returns True if dynamic `__getattr__` is defined."""
    has_getattr = False
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(stmt.name)
            if stmt.name == "__getattr__":
                has_getattr = True
        elif isinstance(stmt, ast.ClassDef):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                _extract_target_names(t, names)
                if isinstance(t, ast.Name) and t.id == "__all__" and isinstance(stmt.value, (ast.List, ast.Tuple, ast.Set)):
                    for elt in stmt.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            names.add(elt.value)
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            _extract_target_names(stmt.target, names)
        elif isinstance(stmt, ast.Import):
            for a in stmt.names:
                names.add(a.asname or a.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom):
            for a in stmt.names:
                if a.name == "*":
                    star_mods.append((stmt.level, stmt.module))
                else:
                    names.add(a.asname or a.name)
        elif isinstance(stmt, ast.If):
            has_getattr |= _collect_block_exports(stmt.body, names, star_mods)
            has_getattr |= _collect_block_exports(stmt.orelse, names, star_mods)
        elif isinstance(stmt, ast.Try):
            has_getattr |= _collect_block_exports(stmt.body, names, star_mods)
            for h in stmt.handlers:
                if h.name:
                    names.add(h.name)
                has_getattr |= _collect_block_exports(h.body, names, star_mods)
            has_getattr |= _collect_block_exports(stmt.orelse, names, star_mods)
            has_getattr |= _collect_block_exports(stmt.finalbody, names, star_mods)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                if item.optional_vars is not None:
                    _extract_target_names(item.optional_vars, names)
            has_getattr |= _collect_block_exports(stmt.body, names, star_mods)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            _extract_target_names(stmt.target, names)
            has_getattr |= _collect_block_exports(stmt.body, names, star_mods)
            has_getattr |= _collect_block_exports(stmt.orelse, names, star_mods)
        elif hasattr(ast, "TypeAlias") and isinstance(stmt, ast.TypeAlias):
            names.add(stmt.name.id)
    return has_getattr


def audit_transitive_casmi_imports(entry_scripts: list[Path], src_root: Path) -> list[str]:
    """Verify every transitively imported `casmi.*` module AND symbol from `entry_scripts` exists under `src_root`."""
    visited: set[Path] = set()
    queue: list[Path] = [p.resolve() for p in entry_scripts]
    missing: list[str] = []
    # Cache only lightweight parsed summaries (never retain full ast.Module trees in RAM!)
    exports_cache: dict[Path, tuple[set[str], bool]] = {}
    imports_cache: dict[Path, list[tuple[str, list[str] | None]]] = {}

    def _scan_file(path: Path) -> tuple[set[str], list[tuple[int, str | None]], bool, list[tuple[str, list[str] | None]]]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        names: set[str] = set()
        star_mods: list[tuple[int, str | None]] = []
        has_dynamic = _collect_block_exports(tree.body, names, star_mods)
        out_imports: list[tuple[str, list[str] | None]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "casmi" or a.name.startswith("casmi."):
                        out_imports.append((a.name, None))
            elif isinstance(node, ast.ImportFrom):
                base_mod = (
                    _resolve_relative_mod(path, src_root, node.level, node.module)
                    if node.level > 0
                    else node.module
                )
                if base_mod and (base_mod == "casmi" or base_mod.startswith("casmi.")):
                    syms = [a.name for a in node.names if a.name != "*"]
                    out_imports.append((base_mod, syms))
        del tree
        return names, star_mods, has_dynamic, out_imports

    def _ensure_scanned(path: Path, seen: set[Path] | None = None) -> tuple[set[str], bool]:
        if path in exports_cache:
            return exports_cache[path]
        seen_set = seen if seen is not None else set()
        if path in seen_set:
            return set(), False
        seen_set.add(path)
        names, star_mods, has_dynamic, out_imports = _scan_file(path)
        imports_cache[path] = out_imports
        for lvl, smod in star_mods:
            abs_m = _resolve_relative_mod(path, src_root, lvl, smod) if lvl > 0 else smod
            if abs_m and (abs_m == "casmi" or abs_m.startswith("casmi.")):
                sub_f = _module_file(abs_m, src_root)
                if sub_f is not None:
                    sub_names, sub_dyn = _ensure_scanned(sub_f, seen_set)
                    names.update(sub_names)
                    has_dynamic |= sub_dyn
            else:
                has_dynamic = True
        exports_cache[path] = (names, has_dynamic)
        return names, has_dynamic

    while queue:
        cur = queue.pop()
        if cur in visited or not cur.is_file():
            continue
        visited.add(cur)
        _ensure_scanned(cur)
        for base_mod, syms in imports_cache.get(cur, ()):
            mod_file = _module_file(base_mod, src_root)
            if mod_file is None:
                missing.append(f"{cur.name}: {base_mod}")
                continue
            if mod_file not in visited:
                queue.append(mod_file)
            if syms:
                exports, has_dynamic = _ensure_scanned(mod_file)
                for sym in syms:
                    sub_mod = f"{base_mod}.{sym}"
                    sub_file = _module_file(sub_mod, src_root)
                    if sub_file is not None:
                        if sub_file not in visited:
                            queue.append(sub_file)
                    elif not has_dynamic and sym not in exports:
                        missing.append(f"{cur.name}: {sub_mod} (symbol {sym!r} not found in {mod_file.name})")
    return sorted(set(missing))


def stage_v10_dataset(
    *,
    repo_root: Path,
    arm_name: str,
    specuni_ckpts: list[tuple[str, Path]],
    c1_ckpt: Path,
    library_gnps_dir: Path,
    out_dir: Path,
    specembed_ckpt: Path | None = None,
    specembed_index_dir: Path | None = None,
    c1_min_prob: float = 0.80,
    c1_se_inject: bool = False,
    c1_se_max_inject: int = 5,
    c1_se_min_cos: float = 0.55,
    quarantine: bool = False,
    dataset_slug: str = DATASET_SLUG,
    orthogonal_physics: dict[str, object] | None = None,
    e2e_ckpt: Path | None = None,
    tcv3_ckpt: Path | None = None,
    tcv2_ckpt: Path | None = None,
    fwd5_ckpt: Path | None = None,
    fwd45_ckpt: Path | None = None,
    v11_pl_config: Path | None = None,
    v11_unify_bundle: Path | None = None,
    slot_fill_weights: Path | None = None,
    formula_head: dict[str, object] | None = None,
    specgen_v4_ckpt: Path | None = None,
    specgen_v4_donor_store: Path | None = None,
    specgen_v4_trunk_ckpt: Path | None = None,
    specgen_v4_specembed_ckpt: Path | None = None,
    specgen_v4_c3_gate_frac: float = 0.25,
    specgen_v4_k_written: int = 16,
    specgen_v4_k_written_empty_db: int = 48,
    specgen_v4_split_mode: str = "iso",
    specgen_v4_drop_legacy_ungated: bool = True,
    isorefine_v2_ckpt: Path | None = None,
    isorefine_v2_trunk_ckpt: Path | None = None,
    isorefine_v2_c3_gate_frac: float = 0.25,
    isorefine_v2_k_written: int = 32,
    isorefine_v2_split_mode: str = "iso",
    modular_np_retriever_ckpt: Path | None = None,
    modular_np_donor_bank: Path | None = None,
    modular_np_k_written: int = 16,
    isodiff_v2_ckpt: Path | None = None,
    isodiff_v2_top_k: int = 8,
    rag_delta_cap: float | None = None,
    w_s2: float = 0.0,
    top_k: int = 96,
    k_member: int = 80,
    k_written: int = 8,
    k_edit: int = 8,
    member_rank_col: str = "release",
    commit_queries: int = 0,
    commit_stub: bool = False,
) -> dict:
    if int(commit_queries) < 0:
        raise ValueError(f"commit_queries must be >= 0, got {commit_queries}")
    if bool(commit_stub) and int(commit_queries) > 0:
        raise ValueError(
            f"Cannot enable both commit_stub=True and commit_queries={commit_queries} simultaneously"
        )
    for tag, p in specuni_ckpts:
        if not p.is_file():
            raise FileNotFoundError(f"Missing SpecUni checkpoint ({tag}): {p}")
    use_specembed = specembed_ckpt is not None or specembed_index_dir is not None
    if use_specembed and (specembed_ckpt is None or specembed_index_dir is None):
        raise ValueError("Both specembed_ckpt and specembed_index_dir must be set together (or both None for Flash-only RAG)")
    req_checks: list[tuple[str, Path]] = [
        ("c1_ckpt", c1_ckpt),
        ("library_gnps/structures.parquet", library_gnps_dir / "structures.parquet"),
    ]
    if use_specembed:
        assert specembed_ckpt is not None and specembed_index_dir is not None
        req_checks.extend(
            [
                ("specembed_ckpt", specembed_ckpt),
                ("specembed_index/embeddings.npy", specembed_index_dir / "embeddings.npy"),
                ("specembed_index/keys.parquet", specembed_index_dir / "keys.parquet"),
                ("specembed_index/meta.json", specembed_index_dir / "meta.json"),
            ]
        )
    if e2e_ckpt is not None:
        req_checks.append(("e2e_ckpt", e2e_ckpt))
    if tcv3_ckpt is not None:
        req_checks.append(("tcv3_ckpt", tcv3_ckpt))
    if tcv2_ckpt is not None:
        req_checks.append(("tcv2_ckpt", tcv2_ckpt))
    if fwd5_ckpt is not None:
        req_checks.append(("fwd5_ckpt", fwd5_ckpt))
    if fwd45_ckpt is not None:
        req_checks.append(("fwd45_ckpt", fwd45_ckpt))
    if v11_pl_config is not None:
        req_checks.append(("v11_pl_config", v11_pl_config))
    if v11_unify_bundle is not None:
        req_checks.append(("v11_unify_bundle", v11_unify_bundle))
        ortho_chk = orthogonal_physics or {}
        fh_chk = formula_head or {}
        missing_v11: list[str] = []
        if not bool(ortho_chk.get("enabled", False)):
            missing_v11.append("orthogonal_physics.enabled=True")
        if not bool(fh_chk.get("enabled", False)):
            missing_v11.append("formula_head.enabled=True")
        if e2e_ckpt is None:
            missing_v11.append("--e2e-ckpt")
        if tcv3_ckpt is None:
            missing_v11.append("--tcv3-ckpt")
        if not bool(ortho_chk.get("tc_use_rag", False)):
            missing_v11.append("--ortho-tc-use-rag")
        if fwd5_ckpt is None:
            missing_v11.append("--fwd5-ckpt")
        if fwd45_ckpt is None:
            missing_v11.append("--fwd45-ckpt")
        if (int(k_member), int(k_edit), int(k_written)) != (64, 16, 16):
            missing_v11.append(
                f"(k_member,k_edit,k_written)==(64,16,16), got {(int(k_member), int(k_edit), int(k_written))}"
            )
        if missing_v11:
            raise ValueError(f"v11-Unify staging missing required components: {missing_v11}")
    if slot_fill_weights is not None:
        req_checks.append(("slot_fill_weights", slot_fill_weights))
    if isodiff_v2_ckpt is not None:
        req_checks.append(("isodiff_v2_ckpt", isodiff_v2_ckpt))
        if fwd5_ckpt is None:
            raise ValueError("--isodiff-v2-ckpt requires --fwd5-ckpt (Forward-v5 backbone)")
        if int(isodiff_v2_top_k) < 2:
            raise ValueError(f"isodiff_v2_top_k must be >= 2, got {isodiff_v2_top_k}")
    use_specgen_v4 = specgen_v4_ckpt is not None or specgen_v4_donor_store is not None
    if use_specgen_v4:
        if specgen_v4_ckpt is None or specgen_v4_donor_store is None:
            raise ValueError(
                "Both specgen_v4_ckpt and specgen_v4_donor_store must be set together (or both None to disable SpecGen v4)"
            )
        fh_chk_sg = formula_head or {}
        if not bool(fh_chk_sg.get("enabled", False)):
            raise ValueError(
                "SpecGen v4 requires FormulaHead enabled (--formula-head / formula_head.enabled=True) "
                "for blind formula prediction!"
            )
        req_checks.append(("specgen_v4_ckpt", specgen_v4_ckpt))
        if specgen_v4_trunk_ckpt is not None:
            req_checks.append(("specgen_v4_trunk_ckpt", specgen_v4_trunk_ckpt))
        if specgen_v4_specembed_ckpt is not None:
            req_checks.append(("specgen_v4_specembed_ckpt", specgen_v4_specembed_ckpt))
        elif specembed_ckpt is None:
            raise ValueError(
                "SpecGen v4 requires either --specgen-v4-specembed-ckpt or --use-specembed/--specembed-v2 for blind donor encoding"
            )
        for fname in SPECGEN_DONOR_STORE_FILES:
            req_checks.append((f"specgen_v4_donor_store/{fname}", specgen_v4_donor_store / fname))
    use_isorefine_v2 = isorefine_v2_ckpt is not None
    if use_isorefine_v2:
        assert isorefine_v2_ckpt is not None
        fh_chk_ir = formula_head or {}
        if not bool(fh_chk_ir.get("enabled", False)):
            raise ValueError(
                "IsoRefine v2 requires FormulaHead enabled (--formula-head / formula_head.enabled=True) "
                "for blind formula prediction!"
            )
        if int(isorefine_v2_k_written) < 1 or int(isorefine_v2_k_written) > 32:
            raise ValueError(f"isorefine_v2_k_written must be in [1, 32], got {isorefine_v2_k_written}")
        req_checks.append(("isorefine_v2_ckpt", isorefine_v2_ckpt))
        if isorefine_v2_trunk_ckpt is not None:
            req_checks.append(("isorefine_v2_trunk_ckpt", isorefine_v2_trunk_ckpt))
    use_modular_np_v2 = modular_np_retriever_ckpt is not None or modular_np_donor_bank is not None
    if use_modular_np_v2:
        if modular_np_retriever_ckpt is None or modular_np_donor_bank is None:
            raise ValueError(
                "Both modular_np_retriever_ckpt and modular_np_donor_bank must be set together "
                "(or both None to disable Modular NP v2)"
            )
        fh_chk_mn = formula_head or {}
        if not bool(fh_chk_mn.get("enabled", False)):
            raise ValueError(
                "Modular NP v2 requires FormulaHead enabled (--formula-head / formula_head.enabled=True) "
                "for blind formula prediction!"
            )
        if int(modular_np_k_written) < 1 or int(modular_np_k_written) > 16:
            raise ValueError(f"modular_np_k_written must be in [1, 16], got {modular_np_k_written}")
        req_checks.append(("modular_np_retriever_ckpt", modular_np_retriever_ckpt))
        for fname in MODULAR_NP_DONOR_BANK_FILES:
            req_checks.append((f"modular_np_donor_bank/{fname}", modular_np_donor_bank / fname))
    for label, p in req_checks:
        if not p.is_file():
            raise FileNotFoundError(f"Missing {label}: {p}")
    for fname in LIBRARY_STORE_FILES:
        if not (library_gnps_dir / "spectra_store" / fname).is_file():
            raise FileNotFoundError(f"Missing library_gnps/spectra_store/{fname}")

    se_verified: dict[str, object] | None = None
    if use_specembed:
        assert specembed_ckpt is not None and specembed_index_dir is not None
        se_verified = validate_specembed_index_compatibility(specembed_index_dir, se_ckpt_path=specembed_ckpt)

    sg_se_verified: dict[str, object] | None = None
    if use_specgen_v4:
        assert specgen_v4_donor_store is not None
        sg_se_src = specgen_v4_specembed_ckpt if specgen_v4_specembed_ckpt is not None else specembed_ckpt
        assert sg_se_src is not None
        donor_meta_src = json.loads((specgen_v4_donor_store / "meta.json").read_text())
        sg_se_verified = validate_specgen_specembed_compatibility(donor_meta_src, se_ckpt_path=sg_se_src)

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
        "casmi/generate/edits.py": repo_root / "kaggle/frozen_w1_updates/src/casmi/generate/edits.py",
        "casmi/generate/guided.py": repo_root / "kaggle/frozen_w1_updates/src/casmi/generate/guided.py",
        "casmi/generate/morgan_rows.py": repo_root / "kaggle/frozen_w1_updates/src/casmi/generate/morgan_rows.py",
        "casmi/generate/pipeline.py": repo_root / "kaggle/frozen_w1_updates/src/casmi/generate/pipeline.py",
        "casmi/inverse/catalogue.py": repo_root / "kaggle/frozen_w1_updates/src/casmi/inverse/catalogue.py",
        "casmi/molgraph.py": repo_root / "kaggle/frozen_w1_updates/src/casmi/molgraph.py",
        "casmi/molstore.py": repo_root / "kaggle/frozen_w1_updates/src/casmi/molstore.py",
        "casmi/stage1_fast.py": repo_root / "kaggle/frozen_w1_updates/src/casmi/stage1_fast.py",
        "casmi/analogs.py": repo_root / "kaggle/overlay_s2o/src/casmi/analogs.py",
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

    c1_rel = f"c1_matcher/{c1_ckpt.parent.name}/{c1_ckpt.name}"
    _reflink_or_copy(c1_ckpt, staging / c1_rel)
    artifacts[c1_rel] = _sha256_file(staging / c1_rel)

    e2e_rel: str | None = None
    if e2e_ckpt is not None:
        e2e_rel = f"e2e/{e2e_ckpt.parent.name}/{e2e_ckpt.name}"
        _reflink_or_copy(e2e_ckpt, staging / e2e_rel)
        artifacts[e2e_rel] = _sha256_file(staging / e2e_rel)

    tcv3_rel: str | None = None
    if tcv3_ckpt is not None:
        tcv3_rel = f"treecross/{tcv3_ckpt.parent.name}/{tcv3_ckpt.name}"
        _reflink_or_copy(tcv3_ckpt, staging / tcv3_rel)
        artifacts[tcv3_rel] = _sha256_file(staging / tcv3_rel)

    tcv2_rel: str | None = None
    if tcv2_ckpt is not None:
        tcv2_rel = f"treecross/{tcv2_ckpt.parent.name}/{tcv2_ckpt.name}"
        _reflink_or_copy(tcv2_ckpt, staging / tcv2_rel)
        artifacts[tcv2_rel] = _sha256_file(staging / tcv2_rel)

    fwd5_rel: str | None = None
    if fwd5_ckpt is not None:
        fwd5_rel = f"forward/{fwd5_ckpt.parent.name}/{fwd5_ckpt.name}"
        _reflink_or_copy(fwd5_ckpt, staging / fwd5_rel)
        artifacts[fwd5_rel] = _sha256_file(staging / fwd5_rel)

    fwd45_rel: str | None = None
    if fwd45_ckpt is not None:
        fwd45_rel = f"forward/{fwd45_ckpt.parent.name}/{fwd45_ckpt.name}"
        _reflink_or_copy(fwd45_ckpt, staging / fwd45_rel)
        artifacts[fwd45_rel] = _sha256_file(staging / fwd45_rel)

    v11_pl_rel: str | None = None
    if v11_pl_config is not None:
        v11_pl_rel = f"configs/{v11_pl_config.name}"
        _reflink_or_copy(v11_pl_config, staging / v11_pl_rel)
        artifacts[v11_pl_rel] = _sha256_file(staging / v11_pl_rel)

    v11_unify_rel: str | None = None
    bun_raw_staged: dict | None = None
    if v11_unify_bundle is not None:
        bun_raw_staged = json.loads(v11_unify_bundle.read_text())
        v11_unify_rel = f"configs/{v11_unify_bundle.name}"
        _reflink_or_copy(v11_unify_bundle, staging / v11_unify_rel)
        artifacts[v11_unify_rel] = _sha256_file(staging / v11_unify_rel)

    sf_rel: str | None = None
    if slot_fill_weights is not None:
        sf_rel = f"configs/{slot_fill_weights.name}"
        _reflink_or_copy(slot_fill_weights, staging / sf_rel)
        artifacts[sf_rel] = _sha256_file(staging / sf_rel)

    if isinstance(bun_raw_staged, dict):
        iso_bun = bun_raw_staged.get("isodiff_arbitration")
        iso_bun_on = isinstance(iso_bun, dict) and bool(iso_bun.get("enabled", False))
        if iso_bun_on and isodiff_v2_ckpt is None:
            raise ValueError(
                f"Staged bundle {v11_unify_bundle} enables isodiff_arbitration but --isodiff-v2-ckpt was not provided"
            )
        if not iso_bun_on and isodiff_v2_ckpt is not None:
            raise ValueError(
                f"--isodiff-v2-ckpt={isodiff_v2_ckpt} was provided but bundle {v11_unify_bundle} disables isodiff_arbitration"
            )
        if iso_bun_on and int(iso_bun.get("top_k", 8)) != int(isodiff_v2_top_k):
            raise ValueError(
                f"Bundle isodiff_arbitration.top_k={iso_bun.get('top_k', 8)} != --isodiff-v2-top-k={isodiff_v2_top_k}"
            )

    isodiff_v2_out: dict[str, object] = {"enabled": False}
    if isodiff_v2_ckpt is not None:
        iso_rel = f"isodiff_v2/{isodiff_v2_ckpt.name}"
        _reflink_or_copy(isodiff_v2_ckpt, staging / iso_rel)
        artifacts[iso_rel] = _sha256_file(staging / iso_rel)
        isodiff_v2_out = {
            "enabled": True,
            "ckpt_relpath": iso_rel,
            "top_k": int(isodiff_v2_top_k),
        }

    se_rel: str | None = None
    se_idx_rel: str | None = None
    if use_specembed:
        assert specembed_ckpt is not None and specembed_index_dir is not None
        se_rel = f"specembed/{specembed_ckpt.parent.name}/{specembed_ckpt.name}"
        _reflink_or_copy(specembed_ckpt, staging / se_rel)
        artifacts[se_rel] = _sha256_file(staging / se_rel)

        se_idx_rel = f"specembed/{specembed_index_dir.name}"
        for fname in ("embeddings.npy", "keys.parquet", "meta.json"):
            src_f = specembed_index_dir / fname
            if src_f.is_file():
                rel = f"{se_idx_rel}/{fname}"
                _reflink_or_copy(src_f, staging / rel)
                artifacts[rel] = _sha256_file(staging / rel)

    lib_rel = library_gnps_dir.name
    _reflink_or_copy(library_gnps_dir / "structures.parquet", staging / lib_rel / "structures.parquet")
    artifacts[f"{lib_rel}/structures.parquet"] = _sha256_file(staging / lib_rel / "structures.parquet")
    for fname in LIBRARY_STORE_FILES:
        src_f = library_gnps_dir / "spectra_store" / fname
        rel = f"{lib_rel}/spectra_store/{fname}"
        _reflink_or_copy(src_f, staging / rel)
        artifacts[rel] = _sha256_file(staging / rel)

    specgen_v4_out: dict[str, object] = {"enabled": False}
    if use_specgen_v4:
        assert specgen_v4_ckpt is not None and specgen_v4_donor_store is not None
        assert sg_se_verified is not None
        sg_ckpt_rel = f"specgen_v4/{specgen_v4_ckpt.parent.name}/{specgen_v4_ckpt.name}"
        _reflink_or_copy(specgen_v4_ckpt, staging / sg_ckpt_rel)
        artifacts[sg_ckpt_rel] = _sha256_file(staging / sg_ckpt_rel)

        sg_donor_rel = f"specgen_v4/{specgen_v4_donor_store.name}"
        for fname in SPECGEN_DONOR_STORE_FILES:
            src_f = specgen_v4_donor_store / fname
            rel = f"{sg_donor_rel}/{fname}"
            if fname == "meta.json":
                meta_obj = json.loads(src_f.read_text())
                if sg_se_verified.get("ckpt_sha256"):
                    meta_obj["se_ckpt_sha256"] = str(sg_se_verified["ckpt_sha256"])
                if sg_se_verified.get("arch"):
                    meta_obj["se_arch"] = str(sg_se_verified["arch"])
                if isinstance(meta_obj.get("se_model"), dict) and sg_se_verified.get("ckpt_sha256"):
                    meta_obj["se_model"] = {
                        **meta_obj["se_model"],
                        "ckpt_sha256": str(sg_se_verified["ckpt_sha256"]),
                    }
                dst_meta = staging / rel
                dst_meta.parent.mkdir(parents=True, exist_ok=True)
                dst_meta.write_text(json.dumps(meta_obj, indent=2) + "\n")
            else:
                _reflink_or_copy(src_f, staging / rel)
            artifacts[rel] = _sha256_file(staging / rel)

        sg_trunk_rel: str | None = None
        if specgen_v4_trunk_ckpt is not None:
            # Avoid duplicating weights when trunk matches one of the already-staged SpecUni checkpoints
            trunk_resolved = specgen_v4_trunk_ckpt.resolve()
            for (_, p_su), rel_su in zip(specuni_ckpts, specuni_relpaths, strict=True):
                if p_su.resolve() == trunk_resolved:
                    sg_trunk_rel = rel_su
                    break
            if sg_trunk_rel is None:
                sg_trunk_rel = f"specgen_v4/trunk/{specgen_v4_trunk_ckpt.parent.name}/{specgen_v4_trunk_ckpt.name}"
                _reflink_or_copy(specgen_v4_trunk_ckpt, staging / sg_trunk_rel)
                artifacts[sg_trunk_rel] = _sha256_file(staging / sg_trunk_rel)
        else:
            # Default: reuse matching data10x_v1 (0.0-diff trunk for SpecGen v4 / IsoRefine v2), then c1rag, then first
            for needle in ("data10x_v1", "c1rag"):
                for (tag_su, p_su), rel_su in zip(specuni_ckpts, specuni_relpaths, strict=True):
                    if needle in tag_su.lower() or needle in str(p_su).lower():
                        sg_trunk_rel = rel_su
                        break
                if sg_trunk_rel is not None:
                    break
            if sg_trunk_rel is None and specuni_relpaths:
                sg_trunk_rel = specuni_relpaths[0]

        sg_se_rel: str | None = se_rel
        if specgen_v4_specembed_ckpt is not None:
            if specembed_ckpt is not None and specgen_v4_specembed_ckpt.resolve() == specembed_ckpt.resolve():
                sg_se_rel = se_rel
            else:
                sg_se_rel = (
                    f"specgen_v4/specembed/{specgen_v4_specembed_ckpt.parent.name}/{specgen_v4_specembed_ckpt.name}"
                )
                _reflink_or_copy(specgen_v4_specembed_ckpt, staging / sg_se_rel)
                artifacts[sg_se_rel] = _sha256_file(staging / sg_se_rel)

        specgen_v4_out = {
            "enabled": True,
            "ckpt_relpath": sg_ckpt_rel,
            "donor_store_relpath": sg_donor_rel,
            "trunk_relpath": sg_trunk_rel,
            "specembed_relpath": sg_se_rel,
            "specembed_ckpt_sha256": sg_se_verified.get("ckpt_sha256"),
            "specembed_arch": sg_se_verified.get("arch"),
            "specembed_d_model": sg_se_verified.get("d_model"),
            "c3_gate_frac": float(specgen_v4_c3_gate_frac),
            "k_written_with_db": int(specgen_v4_k_written),
            "k_written_empty_db": int(specgen_v4_k_written_empty_db),
            "split_mode": str(specgen_v4_split_mode),
            "drop_legacy_written_ungated": bool(specgen_v4_drop_legacy_ungated),
        }

    isorefine_v2_out: dict[str, object] = {"enabled": False}
    if use_isorefine_v2:
        assert isorefine_v2_ckpt is not None
        ir_ckpt_rel = f"isorefine_v2/{isorefine_v2_ckpt.parent.name}/{isorefine_v2_ckpt.name}"
        _reflink_or_copy(isorefine_v2_ckpt, staging / ir_ckpt_rel)
        ir_ckpt_dig = _sha256_file(staging / ir_ckpt_rel)
        artifacts[ir_ckpt_rel] = ir_ckpt_dig

        ir_trunk_rel: str | None = None
        if isorefine_v2_trunk_ckpt is not None:
            ir_tr_resolved = isorefine_v2_trunk_ckpt.resolve()
            for (_, p_su), rel_su in zip(specuni_ckpts, specuni_relpaths, strict=True):
                if p_su.resolve() == ir_tr_resolved:
                    ir_trunk_rel = rel_su
                    break
            if ir_trunk_rel is None:
                ir_trunk_rel = f"isorefine_v2/trunk/{isorefine_v2_trunk_ckpt.parent.name}/{isorefine_v2_trunk_ckpt.name}"
                _reflink_or_copy(isorefine_v2_trunk_ckpt, staging / ir_trunk_rel)
                artifacts[ir_trunk_rel] = _sha256_file(staging / ir_trunk_rel)
        else:
            for needle in ("data10x_v1", "c1rag"):
                for (tag_su, p_su), rel_su in zip(specuni_ckpts, specuni_relpaths, strict=True):
                    if needle in tag_su.lower() or needle in str(p_su).lower():
                        ir_trunk_rel = rel_su
                        break
                if ir_trunk_rel is not None:
                    break
            if ir_trunk_rel is None and specuni_relpaths:
                ir_trunk_rel = specuni_relpaths[0]

        isorefine_v2_out = {
            "enabled": True,
            "ckpt_relpath": ir_ckpt_rel,
            "ckpt_sha256": str(ir_ckpt_dig["sha256"]),
            "trunk_relpath": ir_trunk_rel,
            "c3_gate_frac": float(isorefine_v2_c3_gate_frac),
            "k_written": int(isorefine_v2_k_written),
            "split_mode": str(isorefine_v2_split_mode),
        }

    modular_np_v2_out: dict[str, object] = {"enabled": False}
    if use_modular_np_v2:
        assert modular_np_retriever_ckpt is not None and modular_np_donor_bank is not None
        mn_ckpt_rel = f"modular_np_v2/{modular_np_retriever_ckpt.parent.name}/{modular_np_retriever_ckpt.name}"
        _reflink_or_copy(modular_np_retriever_ckpt, staging / mn_ckpt_rel)
        mn_ckpt_dig = _sha256_file(staging / mn_ckpt_rel)
        artifacts[mn_ckpt_rel] = mn_ckpt_dig

        mn_bank_rel = f"modular_np_v2/{modular_np_donor_bank.name}"
        for fname in MODULAR_NP_DONOR_BANK_FILES:
            src_f = modular_np_donor_bank / fname
            rel = f"{mn_bank_rel}/{fname}"
            _reflink_or_copy(src_f, staging / rel)
            artifacts[rel] = _sha256_file(staging / rel)

        modular_np_v2_out = {
            "enabled": True,
            "retriever_ckpt_relpath": mn_ckpt_rel,
            "retriever_ckpt_sha256": str(mn_ckpt_dig["sha256"]),
            "donor_bank_relpath": mn_bank_rel,
            "k_written": int(modular_np_k_written),
        }

    # 5. Write casmi-v10-release.json header
    ortho_out = dict(orthogonal_physics or {"enabled": False})
    if isinstance(bun_raw_staged, dict):
        pp_st = bun_raw_staged.get("pure_physics")
        req_lce_st = bool(bun_raw_staged.get("require_fwd5_latent_ce", False)) or (
            isinstance(pp_st, dict) and "fwd5_lce_shift" in (pp_st.get("regime_feature_names") or [])
        )
        if req_lce_st:
            if fwd5_rel is None:
                raise ValueError(
                    f"Staged bundle {v11_unify_bundle} requires Forward-v5 Latent-CE but --fwd5-ckpt was not provided"
                )
            ortho_out["fwd5_latent_ce"] = True
    if e2e_rel is not None:
        ortho_out["e2e_relpath"] = e2e_rel
    if tcv3_rel is not None:
        ortho_out["tcv3_relpath"] = tcv3_rel
    if tcv2_rel is not None:
        ortho_out["tcv2_relpath"] = tcv2_rel
    if fwd5_rel is not None:
        ortho_out["fwd5_relpath"] = fwd5_rel
    if fwd45_rel is not None:
        ortho_out["fwd45_relpath"] = fwd45_rel
    if v11_pl_rel is not None:
        ortho_out["v11_pl_relpath"] = v11_pl_rel
    ortho_enabled = bool(ortho_out.get("enabled", False))
    if ortho_enabled:
        needs_pkg_v7 = (
            (float(ortho_out.get("w_e2e", 0.0) or 0.0) > 0.0 and not ortho_out.get("e2e_backbone_relpath"))
            or (float(ortho_out.get("w_tc", 0.0) or 0.0) > 0.0 and tcv3_rel is None)
            or (float(ortho_out.get("w_tcv2", 0.0) or 0.0) > 0.0 and tcv2_rel is None)
            or (float(ortho_out.get("w_fwd40", 0.0) or 0.0) > 0.0 and fwd5_rel is None)
            or (float(ortho_out.get("w_fwd45", 0.0) or 0.0) > 0.0 and fwd45_rel is None)
        )
        ortho_out["uses_package_v7"] = bool(needs_pkg_v7)
        if not needs_pkg_v7:
            ortho_out.pop("source_dataset", None)
    fh_out = dict(formula_head or {"enabled": False})
    commit_queries_spec = (
        {
            "molecules": int(commit_queries),
            "stratified": True,
            "test_sha256": VISIBLE_TEST_SHA256,
        }
        if int(commit_queries) > 0
        else None
    )
    commit_stub_spec = (
        {
            "enabled": True,
            "test_sha256": VISIBLE_TEST_SHA256,
            "sample_sha256": VISIBLE_SAMPLE_SHA256,
        }
        if bool(commit_stub)
        else None
    )
    header = {
        "format": "casmi-v10-release-v1",
        "arm_name": arm_name,
        "stage_bg_ready_v2": bool((staging / "stage_a_fast/overlay/src/casmi/cache.py").is_file()),
        "rag_mode": "union_specembed" if use_specembed else "flash_only",
        "zero_lgbm": float(w_s2) == 0.0 and v11_unify_rel is None,
        "w_s2": float(w_s2),
        "zero_legacy_engines": not ortho_enabled,
        "zero_nist": True,
        "zero_pc_sids": True,
        "git_head": _git_head(repo_root),
        "specuni_relpaths": specuni_relpaths,
        "c1_relpath": c1_rel,
        "c1_min_prob": float(c1_min_prob),
        "c1_se_inject": bool(c1_se_inject),
        "c1_se_max_inject": int(c1_se_max_inject),
        "c1_se_min_cos": float(c1_se_min_cos),
        "quarantine": bool(quarantine),
        "v11_unify_bundle_relpath": v11_unify_rel,
        "slot_fill_weights_relpath": sf_rel,
        "specembed_relpath": se_rel,
        "specembed_index_relpath": se_idx_rel,
        "specembed_arch": (str(se_verified["arch"]) if (se_verified and se_verified.get("arch")) else None),
        "specembed_ckpt_sha256": (
            str(se_verified["ckpt_sha256"]) if (se_verified and se_verified.get("ckpt_sha256")) else None
        ),
        "library_gnps_relpath": lib_rel,
        "top_k": int(top_k),
        "k_member": int(k_member),
        "k_written": int(k_written),
        "k_edit": int(k_edit),
        "member_rank_col": str(member_rank_col),
        "chunk_k": 32,
        "batch_queries": 2,
        "max_scans": 16,
        "rag_delta_cap": float(rag_delta_cap) if rag_delta_cap is not None else None,
        "commit_queries": commit_queries_spec,
        "commit_stub": commit_stub_spec,
        "orthogonal_physics": ortho_out,
        "formula_head": fh_out,
        "specgen_v4": specgen_v4_out,
        "isorefine_v2": isorefine_v2_out,
        "modular_np_v2": modular_np_v2_out,
        "isodiff_v2": isodiff_v2_out,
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
    is_v11 = str(ortho_out.get("consensus_mode", "v10_linear")).startswith("v11_")
    is_ck = False
    if v11_unify_bundle is not None and v11_unify_bundle.is_file():
        from casmi.v8_unify.common_key import is_common_key_bundle_path

        is_ck = is_common_key_bundle_path(v11_unify_bundle)
    if v11_unify_rel is not None and is_ck:
        ds_title = "CASMI v10 Release (v12-Grand)"
    elif v11_unify_rel is not None:
        ds_title = "CASMI v10 Release (v11-Unify)"
    elif is_v11:
        ds_title = "CASMI v10 Release (v11.0 Clean-Fusion)"
    else:
        ds_title = "CASMI v10 Release (v10.6 Clean-Fusion)"
    meta = {
        "title": ds_title,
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


def resolve_specembed_pair(
    root: Path,
    *,
    use_specembed: bool,
    specembed_v2: bool,
    specembed_ckpt: Path | None,
    specembed_index: Path | None,
    specembed_v3: bool = False,
) -> tuple[Path | None, Path | None]:
    """Resolve `(specembed_ckpt, specembed_index)` using encoder metadata so an explicit v2/v3 checkpoint
    without `--specembed-v2` NEVER silently selects a mismatched index (P1-B2).
    """
    want = bool(use_specembed or specembed_v2 or specembed_v3 or specembed_ckpt is not None or specembed_index is not None)
    if not want:
        return None, None
    if specembed_ckpt is not None:
        ckpt = specembed_ckpt
    elif specembed_v3:
        ckpt = root / "runs/analogs/specembed_ann_v3/best.pt"
    elif specembed_v2:
        ckpt = root / "runs/analogs/specembed_ann_v2/best.pt"
    else:
        ckpt = root / "runs/analogs/specembed_ann_v1/best.pt"
    if specembed_index is not None:
        return ckpt, specembed_index
    arch_idx = "specembed_ann_v3" if specembed_v3 else ("specembed_ann_v2" if specembed_v2 else "specembed_ann_v1")
    if specembed_ckpt is not None and Path(specembed_ckpt).is_file():
        ck_meta = inspect_specembed_checkpoint_meta(Path(specembed_ckpt))
        arch = str(ck_meta.get("arch", "specembed_ann_v1"))
        if arch in ("specembed_ann_v1", "specembed_ann_v2", "specembed_ann_v3"):
            arch_idx = arch
        else:
            raise ValueError(
                f"Cannot infer default SpecEmbed index for unknown checkpoint arch={arch!r}; pass --specembed-index explicitly"
            )
    idx_map = {
        "specembed_ann_v3": "data/cache/specembed_ann_v3_library_open_v2",
        "specembed_ann_v2": "data/cache/specembed_ann_v2_library_open_v2",
        "specembed_ann_v1": "data/cache/specembed_ann_v1_library_open_v2",
    }
    return ckpt, root / idx_map[arch_idx]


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
    ap.add_argument("--c1-ckpt", type=Path, default=ROOT / "runs/c1_matcher/peakformer_v3/best.pt")
    ap.add_argument("--c1-min-prob", type=float, default=0.80)
    ap.add_argument("--c1-se-inject", action="store_true", help="Enable opt-in SpecEmbed-v2 ±20ppm C1 injection")
    ap.add_argument("--c1-se-max-inject", type=int, default=5)
    ap.add_argument("--c1-se-min-cos", type=float, default=0.55)
    ap.add_argument("--member-rank-col", choices=("release", "s2"), default="release")
    ap.add_argument("--quarantine", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--e2e-ckpt", type=Path, default=None, help="v11 E2E-v2-10xData-ZeroCE checkpoint to stage")
    ap.add_argument("--tcv3-ckpt", type=Path, default=None, help="v11 TreeCross-v3-SEv2-RAG checkpoint to stage")
    ap.add_argument("--fwd5-ckpt", type=Path, default=None, help="v11 Forward-v5-10xData-ZeroCE checkpoint to stage")
    ap.add_argument(
        "--ortho-fwd5-latent-ce",
        action="store_true",
        help="Enable Forward-v5 trunk-once Anchored Latent-CE (`orthogonal_physics.fwd5_latent_ce=True`)",
    )
    ap.add_argument("--fwd45-ckpt", type=Path, default=None, help="v11 Forward-v4.5 checkpoint to stage")
    ap.add_argument(
        "--isodiff-v2-ckpt",
        type=Path,
        default=None,
        help="Opt-in v12 IsoDiff-v2 Top-8 differential finalist arbitrator checkpoint to stage",
    )
    ap.add_argument("--isodiff-v2-top-k", type=int, default=8, help="Max same-formula finalists per query for IsoDiff-v2")
    ap.add_argument("--v11-unify-bundle", type=Path, default=None, help="v11-Unify UnifiedBundle JSON to stage")
    ap.add_argument(
        "--slot-fill-weights",
        type=Path,
        default=None,
        help="Stage-A slot_fill.json weights to stage (auto-defaults when --v11-unify-bundle is set)",
    )
    ap.add_argument(
        "--use-specembed",
        action="store_true",
        help="Stage legacy SpecEmbed-ANN Union RAG (+223 MiB). Default: Flash-only RAG (zero SpecEmbed bloat).",
    )
    ap.add_argument(
        "--specembed-v2",
        action="store_true",
        help="Use SpecEmbed-ANN v2 defaults (implies --use-specembed)",
    )
    ap.add_argument(
        "--specembed-v3",
        action="store_true",
        help="Use SpecEmbed-ANN v3 defaults (implies --use-specembed)",
    )
    ap.add_argument("--specembed-ckpt", type=Path, default=None)
    ap.add_argument("--specembed-index", type=Path, default=None)
    ap.add_argument("--library-gnps", "--library", dest="library_gnps", type=Path, default=ROOT / "data/library_open_v2")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--dataset-slug", type=str, default=DATASET_SLUG)
    ap.add_argument("--rag-delta-cap", type=float, default=None)
    ap.add_argument(
        "--orthogonal-physics",
        action="store_true",
        help="Enable v10.5 100%%-coverage orthogonal physics consensus (loads checkpoints from marvintmb/casmi-package-v7 without bloating casmi-v10-release)",
    )
    ap.add_argument("--ortho-w-e2e", type=float, default=0.20)
    ap.add_argument("--ortho-w-tc", type=float, default=0.15)
    ap.add_argument("--tcv2-ckpt", type=Path, default=None, help="v11 TreeCross-v2-10xData-ZeroCE checkpoint to stage")
    ap.add_argument("--ortho-w-tcv2", type=float, default=0.0)
    ap.add_argument("--ortho-w-fwd40", type=float, default=0.20)
    ap.add_argument("--ortho-w-fwd45", type=float, default=0.0)
    ap.add_argument("--ortho-tc-use-rag", action="store_true")
    ap.add_argument("--ortho-tc-no-tta", action="store_true")
    ap.add_argument("--ortho-alpha-bilat", type=float, default=1.0)
    ap.add_argument(
        "--ortho-e2e-tta-mode",
        choices=("fast_v1", "prod_v1", "fast_v2_step_e3", "fast_v2_step_e3_nan"),
        default="fast_v1",
    )
    ap.add_argument("--ortho-e2e-max-candidates", type=int, default=64)
    ap.add_argument("--consensus-mode", choices=("v10_linear", "v11_b4", "v11_hybrid50"), default="v10_linear")
    ap.add_argument("--v11-pl-config", type=Path, default=None, help="v11 Plackett-Luce JSON calibrator to stage")
    ap.add_argument("--v11-pl-weight", type=float, default=0.50)
    ap.add_argument(
        "--formula-head",
        action="store_true",
        help="Enable v11 batched FormulaHead ±20ppm + live Stage-A DB window rescue (loads writer_v5 + 2.93M index from package-v7)",
    )
    ap.add_argument("--fh-disable-db-rescue", action="store_true")
    ap.add_argument("--fh-rescue-top-k", type=int, default=3)
    ap.add_argument("--fh-rescue-min-prob", type=float, default=0.05)
    ap.add_argument("--fh-max-rescue-per-query", type=int, default=24)
    ap.add_argument("--fh-max-total-k", type=int, default=112)
    ap.add_argument("--w-fh", type=float, default=0.35)
    ap.add_argument("--w-fh-hm", type=float, default=0.20)
    ap.add_argument(
        "--specgen-v4-ckpt",
        type=Path,
        default=None,
        help="Opt-in v12 SpecGen v4 checkpoint for Pass-1-anchored C3-gated blind de novo writing (default: disabled)",
    )
    ap.add_argument(
        "--specgen-v4-donor-store",
        type=Path,
        default=None,
        help="Opt-in v12 SpecGen v4 strictly V4-clean SpecEmbedDonorStore directory (required with --specgen-v4-ckpt)",
    )
    ap.add_argument(
        "--specgen-v4-trunk-ckpt",
        type=Path,
        default=None,
        help="Optional explicit SpecUni trunk checkpoint for SpecGen v4 (default: reuse matching staged SpecUni ckpt)",
    )
    ap.add_argument(
        "--specgen-v4-specembed-ckpt",
        type=Path,
        default=None,
        help="Optional SpecEmbed-ANN v2 checkpoint for SpecGen v4 donor retrieval (default: reuse staged --specembed-ckpt)",
    )
    ap.add_argument("--specgen-v4-c3-gate-frac", type=float, default=0.25)
    ap.add_argument("--specgen-v4-k-written", type=int, default=16)
    ap.add_argument("--specgen-v4-k-written-empty-db", type=int, default=48)
    ap.add_argument("--specgen-v4-split-mode", choices=("iso", "expand", "top1_only"), default="iso")
    ap.add_argument("--specgen-v4-keep-legacy-ungated", action="store_true")
    ap.add_argument(
        "--isorefine-v2-ckpt",
        type=Path,
        default=None,
        help="Opt-in v13 IsoRefine v2 checkpoint for Pass-1-seeded C3-gated Pass-2 writing (default: disabled)",
    )
    ap.add_argument(
        "--isorefine-v2-trunk-ckpt",
        type=Path,
        default=None,
        help="Optional explicit SpecUni trunk checkpoint for IsoRefine v2 (default: reuse matching staged SpecUni ckpt)",
    )
    ap.add_argument("--isorefine-v2-c3-gate-frac", type=float, default=0.25)
    ap.add_argument("--isorefine-v2-k-written", type=int, default=32)
    ap.add_argument("--isorefine-v2-split-mode", choices=("iso", "expand", "top1_only"), default="iso")
    ap.add_argument(
        "--modular-np-retriever-ckpt",
        type=Path,
        default=None,
        help="Opt-in v13 Modular NP v2 donor_retriever_v1 checkpoint for Pass-2 C3 free-donor assembly (default: disabled)",
    )
    ap.add_argument(
        "--modular-np-donor-bank",
        type=Path,
        default=None,
        help="Opt-in v13 Modular NP v2 precomputed FP16 DonorEmbeddingBank dir (required with --modular-np-retriever-ckpt)",
    )
    ap.add_argument("--modular-np-k-written", type=int, default=16)
    ap.add_argument("--w-s2", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=96)
    ap.add_argument("--k-member", type=int, default=80)
    ap.add_argument("--k-written", type=int, default=8)
    ap.add_argument("--k-edit", type=int, default=8)
    ap.add_argument(
        "--commit-queries",
        type=int,
        default=0,
        help="Optional fast-commit molecule count (e.g. 32 or 40 stratified across adducts/CEs) for non-rerun Kaggle commits only; 100%% ignored on KAGGLE_IS_COMPETITION_RERUN=1.",
    )
    ap.add_argument(
        "--commit-stub",
        action="store_true",
        default=False,
        help="Enable ultra-lean ~30-60s Kaggle Commit Stub + Preflight mode for non-rerun commits only (pinned by visible test.parquet & sample_submission.csv SHA-256 + KAGGLE_IS_COMPETITION_RERUN unset; mutually exclusive with --commit-queries).",
    )
    args = ap.parse_args()
    if args.commit_stub and int(args.commit_queries) > 0:
        raise ValueError(
            f"Cannot pass both --commit-stub and --commit-queries {args.commit_queries} simultaneously"
        )

    want_specembed = bool(
        args.use_specembed
        or args.specembed_v2
        or args.specembed_v3
        or args.specembed_ckpt is not None
        or args.specembed_index is not None
    )
    want_specgen_v4 = args.specgen_v4_ckpt is not None or args.specgen_v4_donor_store is not None
    if (
        want_specgen_v4
        and args.specgen_v4_specembed_ckpt is None
        and want_specembed
        and not args.specembed_v2
        and args.specembed_ckpt is None
    ):
        raise ValueError(
            "SpecGen v4 donor store requires SpecEmbed-ANN v2 and cannot share default ANN v1 or --specembed-v3. "
            "Pass --specembed-v2 or an explicit --specgen-v4-specembed-ckpt runs/analogs/specembed_ann_v2/best.pt!"
        )
    specembed_ckpt, specembed_index = resolve_specembed_pair(
        ROOT,
        use_specembed=bool(args.use_specembed),
        specembed_v2=bool(args.specembed_v2),
        specembed_v3=bool(args.specembed_v3),
        specembed_ckpt=args.specembed_ckpt,
        specembed_index=args.specembed_index,
    )

    ckpts: list[tuple[str, Path]] = []
    for item in args.specuni_ckpt:
        if "=" not in item:
            raise ValueError(f"--specuni-ckpt must be tag=path, got {item!r}")
        tag, path_s = item.split("=", 1)
        ckpts.append((tag.strip(), Path(path_s.strip())))

    eff_ortho_w_fwd45 = float(args.ortho_w_fwd45)
    if args.orthogonal_physics and args.fwd45_ckpt is not None and eff_ortho_w_fwd45 <= 0.0 and args.v11_unify_bundle is not None:
        eff_ortho_w_fwd45 = 0.03

    ortho_spec: dict[str, object] = (
        {
            "enabled": True,
            "source_dataset": "marvintmb/casmi-package-v7",
            "w_e2e": float(args.ortho_w_e2e),
            "w_tc": float(args.ortho_w_tc),
            "w_tcv2": float(args.ortho_w_tcv2),
            "w_fwd40": float(args.ortho_w_fwd40),
            "w_fwd45": eff_ortho_w_fwd45,
            "fwd5_latent_ce": bool(args.ortho_fwd5_latent_ce),
            "tc_use_rag": bool(args.ortho_tc_use_rag),
            "tc_no_tta": bool(args.ortho_tc_no_tta),
            "alpha_bilat": float(args.ortho_alpha_bilat),
            "e2e_tta_mode": str(args.ortho_e2e_tta_mode),
            "e2e_max_candidates": int(args.ortho_e2e_max_candidates),
            "consensus_mode": str(args.consensus_mode),
            "v11_pl_weight": float(args.v11_pl_weight),
        }
        if args.orthogonal_physics
        else {"enabled": False}
    )
    fh_spec: dict[str, object] = (
        {
            "enabled": True,
            "source_dataset": "marvintmb/casmi-package-v7",
            "writer_relpath": "engines/writer_v5/best_bf16.pt",
            "index_relpath": "formula/index",
            "enable_db_rescue": not bool(args.fh_disable_db_rescue),
            "rescue_top_k": int(args.fh_rescue_top_k),
            "rescue_min_prob": float(args.fh_rescue_min_prob),
            "max_rescue_per_query": int(args.fh_max_rescue_per_query),
            "max_total_k": int(args.fh_max_total_k),
            "w_fh": float(args.w_fh),
            "w_fh_hm": float(args.w_fh_hm),
        }
        if args.formula_head
        else {"enabled": False}
    )

    sf_weights_path: Path | None = args.slot_fill_weights
    if sf_weights_path is None and args.v11_unify_bundle is not None:
        default_sf = ROOT / "data/kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json"
        if default_sf.is_file():
            sf_weights_path = default_sf

    stage_v10_dataset(
        repo_root=args.repo_root,
        arm_name=args.arm_name,
        specuni_ckpts=ckpts,
        c1_ckpt=args.c1_ckpt,
        c1_min_prob=args.c1_min_prob,
        c1_se_inject=bool(args.c1_se_inject),
        c1_se_max_inject=int(args.c1_se_max_inject),
        c1_se_min_cos=float(args.c1_se_min_cos),
        quarantine=bool(args.quarantine),
        specembed_ckpt=specembed_ckpt,
        specembed_index_dir=specembed_index,
        library_gnps_dir=args.library_gnps,
        out_dir=args.out,
        dataset_slug=args.dataset_slug,
        orthogonal_physics=ortho_spec,
        e2e_ckpt=args.e2e_ckpt,
        tcv3_ckpt=args.tcv3_ckpt,
        tcv2_ckpt=args.tcv2_ckpt,
        fwd5_ckpt=args.fwd5_ckpt,
        fwd45_ckpt=args.fwd45_ckpt,
        v11_pl_config=args.v11_pl_config,
        v11_unify_bundle=args.v11_unify_bundle,
        slot_fill_weights=sf_weights_path,
        formula_head=fh_spec,
        specgen_v4_ckpt=args.specgen_v4_ckpt,
        specgen_v4_donor_store=args.specgen_v4_donor_store,
        specgen_v4_trunk_ckpt=args.specgen_v4_trunk_ckpt,
        specgen_v4_specembed_ckpt=args.specgen_v4_specembed_ckpt,
        specgen_v4_c3_gate_frac=float(args.specgen_v4_c3_gate_frac),
        specgen_v4_k_written=int(args.specgen_v4_k_written),
        specgen_v4_k_written_empty_db=int(args.specgen_v4_k_written_empty_db),
        specgen_v4_split_mode=str(args.specgen_v4_split_mode),
        specgen_v4_drop_legacy_ungated=not bool(args.specgen_v4_keep_legacy_ungated),
        isorefine_v2_ckpt=args.isorefine_v2_ckpt,
        isorefine_v2_trunk_ckpt=args.isorefine_v2_trunk_ckpt,
        isorefine_v2_c3_gate_frac=float(args.isorefine_v2_c3_gate_frac),
        isorefine_v2_k_written=int(args.isorefine_v2_k_written),
        isorefine_v2_split_mode=str(args.isorefine_v2_split_mode),
        modular_np_retriever_ckpt=args.modular_np_retriever_ckpt,
        modular_np_donor_bank=args.modular_np_donor_bank,
        modular_np_k_written=int(args.modular_np_k_written),
        isodiff_v2_ckpt=args.isodiff_v2_ckpt,
        isodiff_v2_top_k=int(args.isodiff_v2_top_k),
        rag_delta_cap=args.rag_delta_cap,
        w_s2=float(args.w_s2),
        top_k=int(args.top_k),
        k_member=int(args.k_member),
        k_written=int(args.k_written),
        k_edit=int(args.k_edit),
        member_rank_col=str(args.member_rank_col),
        commit_queries=int(args.commit_queries),
        commit_stub=bool(args.commit_stub),
    )


if __name__ == "__main__":
    main()
