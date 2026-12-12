"""Stage the next-gen `active-v7` Kaggle serving bundle with zero-copy reflinks & configurable engine pointers.

Bundles:
  - Stripped BF16 3-engine C3 writers (`357.4 MiB` total):
      * `analog_v5_24k/best_bf16.pt` (`116.8 MiB`, `FormulaHead` + bit-exact `float64` `adduct_line`)
      * `analog_v4_24k/best_bf16.pt` (`113.3 MiB`)
      * `core_decorator_v2/best_bf16.pt` (`127.2 MiB`)
  - Width-invariant 3-engine `V7Placement` calibrator (`k16_3eng` / `equal_48` / `top_64`, `omni_only` or `verifier`)
  - Inherited audited `AnalogBank`, `router`, `teacher`, and `FormulaIndex` from `package-v4-r5`
  - Configurable `engines.json` pointing to E2E (`E2E v10-Cascade` -> hot-swap `E2E v10.1`),
    Forward (`Forward-v4-cascade` / `v4.4-exact-dag` -> hot-swap `Forward-v4.5-hybrid-dag`),
    TreeCross (`TreeCross-v7b`), and optional Kaggle-safe `Stage2-v5.2` LightGBM bundle (zero `pc_sids`)
  - Complete SHA-256 manifest (`casmi-c3-v7.json`) verified on exit.
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "kaggle/writer")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from c3_v7_pipeline import V7_MANIFEST_FORMAT, verify_v7_bundle  # noqa: E402

from casmi import receipt  # noqa: E402
from casmi.aligned.c3_v7_placement import V7Placement  # noqa: E402
from casmi.stage2_v5.serve import Stage2V5Ranker, build_engine_registry, verify_engine_registry  # noqa: E402

DATA = ROOT / "data/tmp/writer_analog_20261124"
DEFAULT_V6_PKG = ROOT / "data/tmp/kaggle_c3_live_20261126/package-v4-r5"
DEFAULT_BF16_DIR = DATA / "kaggle_bf16_export"
DEFAULT_PLACEMENT_DIR = DATA / "w1_active_v6_3eng/placement_v7_export"
DEFAULT_OUT = ROOT / "data/tmp/kaggle_c3_live_20261126/package-v7"

# Default flagship checkpoints on main (every pointer is CLI hot-swappable!)
DEFAULT_OMNI_VERIFIER = ROOT / "runs/omni/omni-np/v4-joint/ema_15528.pt"
DEFAULT_E2E_CKPT = ROOT / "runs/isoformer/e2e-v10-cascade-omni-v5/ema_fixed.pt"
DEFAULT_E2E_BACKBONE = ROOT / "runs/omni/omni-np/v5-cascade/ema_5176.pt"
DEFAULT_FWD_CKPT = ROOT / "runs/forward/v4-cascade-normuon/ema_fixed.pt"
DEFAULT_TC_CKPT = ROOT / "runs/treecross/v7b-rag/ema_fixed.pt"
E2E_TABLE_PERM_MAX = 0.100

V7_KAGGLE_SCRIPTS = (
    "kaggle/writer/c3_analog.py",
    "kaggle/writer/c3_infer.py",
    "kaggle/writer/c3_pipeline.py",
    "kaggle/writer/c3_wide_infer.py",
    "kaggle/writer/c3_wide_pipeline.py",
    "kaggle/writer/c3_v7_infer.py",
    "kaggle/writer/c3_v7_pipeline.py",
    "kaggle/writer/v7_handoff.py",
    "kaggle/writer/v7_pipeline.py",
    "kaggle/writer/v7_stage2_infer.py",
)
V7_SCRIPT_DEPS = (
    "scripts/aligned/build_analog_store_v4_clean.py",
    "scripts/aligned/build_synth_v4_clean.py",
    "scripts/aligned/c3_portfolio_decode.py",
    "scripts/aligned/eval_core_decorator.py",
    "scripts/aligned/stage1_guided_decode.py",
    "scripts/aligned/w1_c3_rescue.py",
    "scripts/stage2_v5/__init__.py",
    "scripts/stage2_v5/features.py",
)


def _transitive_local_scripts(seed_relpaths: tuple[str, ...]) -> list[str]:
    """Compute the exact transitive closure of `scripts.*` / `kaggle.*` modules needed for isolated Kaggle execution."""
    seen: set[str] = set()
    queue = list(seed_relpaths)
    while queue:
        rel = queue.pop(0)
        if rel in seen:
            continue
        p = ROOT / rel
        if not p.is_file():
            continue
        seen.add(rel)
        # Include package __init__.py along the directory path if present.
        cur = Path(rel).parent
        while cur != Path("."):
            init_rel = (cur / "__init__.py").as_posix()
            if (ROOT / init_rel).is_file() and init_rel not in seen:
                queue.append(init_rel)
            cur = cur.parent
        tree = ast.parse(p.read_text())
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                if m.startswith(("scripts.", "kaggle.")):
                    for cand in (m.replace(".", "/") + ".py", m.replace(".", "/") + "/__init__.py"):
                        if (ROOT / cand).is_file() and cand not in seen:
                            queue.append(cand)
                            break
    return sorted(r for r in seen if r.startswith(("scripts/", "kaggle/")))


def place(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.stat().st_size < (1 << 20):
        shutil.copyfile(src, dest)
    else:
        subprocess.run(["cp", "--reflink=always", "--", str(src.resolve()), str(dest)], check=True)


def stage_v7(
    *,
    out: Path = DEFAULT_OUT,
    v6_pkg: Path = DEFAULT_V6_PKG,
    bf16_dir: Path = DEFAULT_BF16_DIR,
    placement_dir: Path = DEFAULT_PLACEMENT_DIR,
    c3_pool: str = "equal_48",
    c3_arm: str = "omni_only",
    c3_risk: int = 1,
    verifier_ckpt: Path = DEFAULT_OMNI_VERIFIER,
    e2e_ckpt: Path = DEFAULT_E2E_CKPT,
    e2e_version: str = "e2e-v10-cascade-omni-v5",
    e2e_table_perm: float | None = None,
    e2e_backbone_ckpt: Path = DEFAULT_E2E_BACKBONE,
    e2e_backbone_version: str = "omni-v5-cascade-5176",
    fwd_ckpt: Path = DEFAULT_FWD_CKPT,
    fwd_version: str = "forward-v4-cascade",
    tc_ckpt: Path = DEFAULT_TC_CKPT,
    tc_version: str = "treecross-v7b-rag",
    stage2_bundle: Path | None = None,
    overwrite: bool = False,
    release_ready: bool = False,
    allow_unwired_e2e_verifier: bool = False,
) -> dict:
    if c3_arm != "omni_only" and not allow_unwired_e2e_verifier:
        raise ValueError(
            "run_v7_c3 currently wires only --c3-arm omni_only; pass --allow-unwired-e2e-verifier only for offline staging"
        )
    perm_passed = e2e_table_perm is not None and float(e2e_table_perm) <= E2E_TABLE_PERM_MAX
    if release_ready and not perm_passed:
        raise ValueError(
            f"HARD RELEASE GATE FAILED: E2E np500/table_perm={e2e_table_perm} must be <= {E2E_TABLE_PERM_MAX:.3f} "
            f"before serving (do NOT ship E2E v10/v10.1; wait for E2E v10.2 <= {E2E_TABLE_PERM_MAX:.3f})"
        )
    # 1) Verify BF16 writer exports, float64 adduct_line preservation, and E2E tuned-backbone SHA-256 binding
    v5_ckpt = bf16_dir / "analog_v5_24k/best_bf16.pt"
    v4_ckpt = bf16_dir / "analog_v4_24k/best_bf16.pt"
    cd2_ckpt = bf16_dir / "core_decorator_v2/best_bf16.pt"
    for p in (v5_ckpt, v4_ckpt, cd2_ckpt, verifier_ckpt, e2e_ckpt, e2e_backbone_ckpt, fwd_ckpt, tc_ckpt):
        if not p.is_file():
            raise FileNotFoundError(f"required active-v7 weight not found: {p}")
    v5_state = torch.load(v5_ckpt, map_location="cpu", weights_only=False)
    adduct_line = v5_state["model"].get("adduct_line")
    if adduct_line is None or adduct_line.dtype != torch.float64:
        raise ValueError(
            f"writer_v5 BF16 checkpoint must preserve exact-mass adduct_line in float64, got: "
            f"{None if adduct_line is None else adduct_line.dtype}"
        )
    del v5_state
    e2e_state = torch.load(e2e_ckpt, map_location="cpu", weights_only=False)
    expected_bb_sha = e2e_state.get("backbone_sha256")
    del e2e_state
    actual_bb_sha = receipt.file_digest(e2e_backbone_ckpt)["sha256"]
    if expected_bb_sha and expected_bb_sha != actual_bb_sha:
        raise ValueError(
            f"e2e checkpoint expects backbone_sha256={expected_bb_sha}, but --e2e-backbone-ckpt has {actual_bb_sha}"
        )

    # 2) Verify V7Placement qualification & loadability
    qual = json.loads((placement_dir / "qualification.json").read_text())
    pool_info = qual["pools"][c3_pool]
    pol = pool_info["arms"][c3_arm]["policies"][f"risk{c3_risk}"]
    if not pol["eligible"] or not pol["runtime_action_parity"]:
        raise ValueError(f"selected V7Placement {c3_pool}/{c3_arm}/risk{c3_risk} failed release gates")
    placement_src = placement_dir / pol["model_relpath"]
    if receipt.file_digest(placement_src) != pol["model_digest"]:
        raise ValueError("V7Placement model digest differs from qualification receipt")
    placement_mdl = V7Placement.load(placement_src)

    # 3) Optional Stage2-v5.2 Kaggle-safe bundle check (bans pc_sids)
    if stage2_bundle is not None:
        Stage2V5Ranker(stage2_bundle)

    # 4) Build configurable multi-engine registry (engines.json)
    engine_spec = {
        "writer_v5": {
            "path": v5_ckpt,
            "version": "analog_v5_24k_bf16",
            "precision": "bf16+fp64_adduct_line",
            "bundle_relpath": "engines/writer_v5/best_bf16.pt",
            "notes": "Unified DB scorer + FormulaHead blind router + C3 writer (116.8 MiB)",
        },
        "writer_v4": {
            "path": v4_ckpt,
            "version": "analog_v4_24k_bf16",
            "precision": "bf16",
            "bundle_relpath": "engines/writer_v4/best_bf16.pt",
            "notes": "Orthogonal C3 writer & DB scorer partner (113.3 MiB)",
        },
        "core_decorator": {
            "path": cd2_ckpt,
            "version": "core_decorator_v2_bf16",
            "precision": "bf16",
            "bundle_relpath": "engines/core_decorator/best_bf16.pt",
            "notes": "2-tier graph-pointer core editor (127.2 MiB)",
        },
        "verifier_omni": {
            "path": verifier_ckpt,
            "version": "omni-v4-joint",
            "precision": "fp16",
            "bundle_relpath": "engines/verifier_omni/omni.pt",
            "notes": "Zero-exposure W1/H1 C3 Stage-3 spectral verifier",
        },
        "e2e": {
            "path": e2e_ckpt,
            "version": e2e_version,
            "precision": "fp16",
            "bundle_relpath": "engines/e2e/ema_fixed.pt",
            "notes": "Configurable IsoFormer-E2E pointer (allow_tuned_backbone=True, p_max_eval=256; hot-swappable via --e2e-ckpt)",
        },
        "e2e_backbone": {
            "path": e2e_backbone_ckpt,
            "version": e2e_backbone_version,
            "precision": "fp16",
            "bundle_relpath": "engines/e2e_backbone/ema_5176.pt",
            "notes": "Trusted base Omni v5 cascade backbone bound by e2e backbone_sha256",
        },
        "forward": {
            "path": fwd_ckpt,
            "version": fwd_version,
            "precision": "fp16",
            "bundle_relpath": "engines/forward/ema_fixed.pt",
            "notes": "Configurable Forward cascade pointer (hot-swappable to Forward-v4.5-hybrid-dag via --fwd-ckpt)",
        },
        "treecross": {
            "path": tc_ckpt,
            "version": tc_version,
            "precision": "fp16",
            "bundle_relpath": "engines/treecross/ema_fixed.pt",
            "notes": "Configurable TreeCross pointer (hot-swappable via --tc-ckpt)",
        },
    }
    registry = build_engine_registry(
        engine_spec,
        stage2_bundle=stage2_bundle,
        c3_placement=placement_src,
        c3_pool=c3_pool,
        c3_width=pool_info["width"],
    )

    # 5) Inherit audited non-code assets from package-v4-r5 (bank, teacher, formula/index — legacy router/ deleted!)
    v6_manifest = json.loads((v6_pkg / "casmi-c3-local.json").read_text())
    inherited: dict[str, Path] = {}
    for rel in v6_manifest["files"]:
        if rel.startswith(("writer/bank/", "writer/teacher/", "formula/index/")):
            p = v6_pkg / rel
            if not p.is_file():
                raise FileNotFoundError(f"missing inherited v6 asset: {p}")
            inherited[rel] = p

    # 6) Collect source files & new artifacts
    sources: dict[str, Path] = dict(inherited)
    for role, info in registry["engines"].items():
        sources[info["bundle_relpath"]] = Path(engine_spec[role]["path"])
    sources["placement-v7/model.json"] = placement_src
    sources["placement-v7/qualification.json"] = placement_dir / "qualification.json"
    if stage2_bundle is not None:
        for f in sorted(stage2_bundle.iterdir()):
            if f.is_file():
                sources[f"stage2_v5/{f.name}"] = f
    closure = _transitive_local_scripts((*V7_KAGGLE_SCRIPTS, *V7_SCRIPT_DEPS, "src/casmi/pipeline/stage2_v5/serve.py"))
    for rel in closure:
        sources[rel] = ROOT / rel
    for py_path in sorted((ROOT / "src/casmi").rglob("*.py")):
        sources[py_path.relative_to(ROOT).as_posix()] = py_path

    # 7) Atomic staging with reflinks + full SHA-256 verification (never delete existing `out` until replacement is verified!)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not overwrite:
        raise FileExistsError(f"destination already exists (pass --overwrite to replace): {out}")

    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp_root:
        dest = Path(tmp_root) / "bundle"
        dest.mkdir()
        for rel, src in sources.items():
            place(src, dest / rel)
        receipt.write(dest / "engines.json", registry)
        verify_engine_registry(dest)

        hashes = {
            p.relative_to(dest).as_posix(): receipt.file_digest(p)
            for p in sorted(dest.rglob("*"))
            if p.is_file()
        }
        v7_manifest = {
            "format": V7_MANIFEST_FORMAT,
            "variant": "active-v7",
            "status": (
                "release-ready"
                if (release_ready and perm_passed)
                else ("local-qualification-ready" if perm_passed else "staging-blocked-on-e2e-table-perm")
            ),
            "e2e_table_perm_gate": {
                "threshold": E2E_TABLE_PERM_MAX,
                "measured": None if e2e_table_perm is None else float(e2e_table_perm),
                "passed": bool(perm_passed),
                "e2e_version": e2e_version,
            },
            "c3": {
                "pool": c3_pool,
                "arm": c3_arm,
                "risk": c3_risk,
                "width": pool_info["width"],
                "router": placement_mdl.router,
                "placement": "placement-v7/model.json",
                "teacher": "writer/teacher/ema_16477.pt",
                "w1_disjoint_mrr": pol["disjoint_mrr"],
                "w1_strict_mrr": pol["strict_mrr"],
                "c12_evictions": pol["c12_evictions"],
            },
            "stage2_v5": {
                "bundled": stage2_bundle is not None,
                "manifest": "stage2_v5/stage2_v5.json" if stage2_bundle is not None else None,
            },
            "engines_manifest": "engines.json",
            "total_files": len(hashes),
            "total_bytes": sum(d["bytes"] for d in hashes.values()),
            "total_mib": round(sum(d["bytes"] for d in hashes.values()) / 2**20, 2),
            "files": hashes,
        }
        receipt.write(dest / "casmi-c3-v7.json", v7_manifest)
        verify_v7_bundle(dest)
        if out.exists():
            backup = Path(tmp_root) / "previous"
            out.rename(backup)
            try:
                dest.rename(out)
            except Exception:
                backup.rename(out)
                raise
        else:
            dest.rename(out)

    summary = {
        "staged": str(out),
        "status": v7_manifest["status"],
        "e2e_table_perm_gate": v7_manifest["e2e_table_perm_gate"],
        "total_files": v7_manifest["total_files"],
        "total_mib": v7_manifest["total_mib"],
        "engine_mib": registry["total_engine_mib"],
        "c3": v7_manifest["c3"],
        "engines": {k: {"version": v["version"], "mib": round(v["bytes"] / 2**20, 2)} for k, v in registry["engines"].items()},
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--v6-pkg", type=Path, default=DEFAULT_V6_PKG)
    ap.add_argument("--bf16-dir", type=Path, default=DEFAULT_BF16_DIR)
    ap.add_argument("--placement-dir", type=Path, default=DEFAULT_PLACEMENT_DIR)
    ap.add_argument("--c3-pool", choices=("k16_3eng", "equal_48", "top_64"), default="equal_48")
    ap.add_argument("--c3-arm", choices=("omni_only", "verifier"), default="omni_only")
    ap.add_argument("--c3-risk", type=int, choices=(1, 2), default=1)
    ap.add_argument("--verifier-ckpt", type=Path, default=DEFAULT_OMNI_VERIFIER)
    ap.add_argument("--e2e-ckpt", type=Path, default=DEFAULT_E2E_CKPT)
    ap.add_argument("--e2e-version", type=str, default="e2e-v10-cascade-omni-v5")
    ap.add_argument("--e2e-table-perm", type=float, default=None)
    ap.add_argument("--e2e-backbone-ckpt", type=Path, default=DEFAULT_E2E_BACKBONE)
    ap.add_argument("--e2e-backbone-version", type=str, default="omni-v5-cascade-5176")
    ap.add_argument("--fwd-ckpt", type=Path, default=DEFAULT_FWD_CKPT)
    ap.add_argument("--fwd-version", type=str, default="forward-v4-cascade")
    ap.add_argument("--tc-ckpt", type=Path, default=DEFAULT_TC_CKPT)
    ap.add_argument("--tc-version", type=str, default="treecross-v7b-rag")
    ap.add_argument("--stage2-bundle", type=Path, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--release-ready", action="store_true")
    ap.add_argument("--allow-unwired-e2e-verifier", action="store_true")
    args = ap.parse_args()
    stage_v7(**vars(args))


if __name__ == "__main__":
    main()
