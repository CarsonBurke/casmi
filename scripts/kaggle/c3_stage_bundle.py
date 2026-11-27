"""Stage local C3 runtime assets by allowlist, without evaluation tapes or fit datasets."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import receipt
from casmi.aligned.c3_wide_placement import WidePlacement
from casmi.isoformer.c3_router import FORMAT, READERS, model_paths
from kaggle.writer.c3_wide_infer import SYNTH_RELEASE, validate_teacher

ROOT = Path("data/tmp/kaggle_c3_live_20261126")
WRITER = Path("data/tmp/writer_analog_20261124/runs/analog_v4_24k/best.pt")
FORMULA = Path("data/tmp/c3_formula_fit_20261125")
INDEX = Path("data/e2s/isomers")
HEAD = Path("runs/isoformer/stage3-v2clean-rag/ema_fixed.pt")
BASE = Path("runs/omni/omni-np/v2-clean/ema_9627.pt")
SOURCE = ("c3_analog.py", "c3_infer.py", "c3_pipeline.py")
WIDE_SOURCE = (*SOURCE, "c3_wide_infer.py", "c3_wide_pipeline.py")
BASE_SCRIPTS = ("build_analog_store_v4_clean.py", "stage1_guided_decode.py")
WIDE_DEPENDENCIES = (
    "scripts/aligned/build_synth_v4_clean.py",
    "scripts/aligned/c3_portfolio_decode.py",
    "scripts/aligned/w1_c3_rescue.py",
    "scripts/editsearch/c3_mixed_pack.py",
    "scripts/editsearch/c3_parent_pmi_inputs.py",
    "scripts/editsearch/c3_preference.py",
    "scripts/editsearch/c3_preference_pack.py",
    "scripts/omni_np/v4_likelihood.py",
)
V5_FORMAT = "casmi-c3-local-rehearsal-v1"
V6_FORMAT = "casmi-c3-widened-v1"
LOCAL_MANIFEST = "casmi-c3-local.json"
OMNI_V4 = Path("runs/omni/omni-np/v4-joint/ema_15528.pt")
OMNI_V4_SHA = "7660bfeccb70370476c9bdc0d5981cc9cd834995916d6bdedb14e337aa93f691"
TEACHER = Path("runs/omni/omni-np/v4-mle/ema_16477.pt")
TEACHER_SHA = "461597de5b22b8bad65d6ad31d43a98cff6296ece70404b43d99da1acfa6f1a0"
ANCESTRY = "likelihood-ancestry.json"
TEACHER_RELEASE = Path("data/tmp/writer_analog_20261124/runs/analog_v3_synth") / SYNTH_RELEASE
ADDUCTS = Path("data/corpus/spectra_store/adducts.txt")
WIDE_PLACEMENT = "placement-v6/model.json"
WIDE_READER = "verifier/omni.pt"
LEGACY_POLICY = {"top": 500, "weight": 2, "policy": "fused"}


def read(p: Path) -> dict:
    return json.loads(p.read_text())


def place(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.stat().st_size < 1 << 20:
        shutil.copyfile(src, dest)
    else:
        subprocess.run(["cp", "--reflink=always", "--", str(src.resolve()), str(dest)], check=True)


def stage(out: Path, bank: Path) -> None:
    lineage = ROOT / "lineage/analog_v4_24k_release.json"
    model = ROOT / "placement/placement.json"
    binding = read(lineage)
    if (binding["format"] != "c3-writer-v4-24k-release-v1" or
            receipt.file_digest(WRITER) != binding["inputs"]["checkpoint"]):
        raise ValueError("checkpoint is outside the independently audited v4 release")
    contract = read(bank / "analog-bank.json")
    if contract["config"]["cohort"] != binding["config"]["cohort_sha256"]:
        raise ValueError("donor bank is outside the audited v4 cohort")
    fit = read(FORMULA / "fit/manifest.json")
    model_name = f"{fit['config']['winner']}.txt"
    files = {
        "writer/run/best.pt": WRITER, "writer/lineage.json": lineage, "placement.json": model,
        "router/head.pt": HEAD, "router/backbone.pt": BASE,
        "formula/fit/manifest.json": FORMULA / "fit/manifest.json",
        f"formula/fit/{model_name}": FORMULA / "fit" / model_name,
        "formula/features/manifest.json": FORMULA / "features/manifest.json",
    }
    for name in ("meta.json", "group_mass.npy", "group_formula.npy"):
        files[f"formula/index/{name}"] = INDEX / name
    for name in (*contract["outputs"], "analog-bank.json"):
        if Path(name).name != name:
            raise ValueError("invalid guarded donor asset name")
        files[f"writer/bank/{name}"] = bank / name
    files.update({f"kaggle/writer/{name}": Path("kaggle/writer") / name for name in SOURCE})
    for name in BASE_SCRIPTS:
        files[f"scripts/aligned/{name}"] = Path("scripts/aligned") / name
    out.mkdir(parents=True)
    for rel, path in files.items():
        place(path, out / rel)
    for path in sorted(Path("src/casmi").rglob("*.py")):
        place(path, out / path)
    receipt.write(out / "router/router.json", {
        "format": FORMAT, "ablation": "no-rag", "readers": list(READERS),
        "checkpoint": "head.pt", "backbone": "backbone.pt",
    })
    model_paths(out / "router")
    hashes = {p.relative_to(out).as_posix(): receipt.file_digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    receipt.write(out / "casmi-c3-local.json", {
        "format": "casmi-c3-local-v1", "status": "local-qualification",
        "checkpoint_sha256": binding["inputs"]["checkpoint"]["sha256"],
        "legacy_policy": LEGACY_POLICY,
        "files": hashes,
    })
    print({"files": len(hashes), "bytes": sum(d["bytes"] for d in hashes.values()), "staged": str(out)}, flush=True)


def v5_assets(composition: Path) -> tuple[dict, Path, dict]:
    """Open the exact already qualified v5 package named by a composition."""
    meta = read(composition / "composition.json")
    if meta["format"] != V5_FORMAT or "base_composition" in meta:
        raise ValueError("widening requires the original v5 composition")
    base = Path(meta["package"])
    marker = base / LOCAL_MANIFEST
    if receipt.file_digest(marker) != meta["package_manifest"]:
        raise ValueError("the signed v5 package is no longer available")
    manifest = read(marker)
    if (manifest["format"] != "casmi-c3-local-v1" or manifest["status"] != "local-qualification"
            or manifest["legacy_policy"] != LEGACY_POLICY or "widened" in manifest):
        raise ValueError("unexpected v5 package identity or parent policy")
    return meta, base, manifest


def v6_placement(path: Path, budget_pct: int) -> dict:
    """Verify the exact aggregate artifact against its held W1 qualification."""
    raw = read(path)
    fields = {"format", "width", "readers", "risk", "candidate_features", "query_features"}
    fields.update(f"{scope}_{field}" for scope in ("candidate", "query") for field in ("mean", "scale", "w"))
    if set(raw) != fields or raw["readers"] != ["omni"]:
        raise ValueError("expected the aggregate writer-plus-Omni K16 placement")
    model = WidePlacement(raw)
    risk = int(model.risk)
    path = path.resolve()
    root = path.parents[2]
    name = path.relative_to(root).as_posix()
    expected = "models/omni_only/final.json" if risk == 1 else "models/omni_only/final-risk2.json"
    if name != expected:
        raise ValueError("widened placement must use the exact final aggregate release")
    report = read(root / "report.json")
    config, arm = report["config"], report["results"]["omni_only"]
    policy = arm["policies"][f"ridge_risk{risk}"]
    held = policy["full_fallback"]
    h1 = config["h1_no_action"]
    digest = receipt.file_digest(path)
    if (config["format"] != "casmi-c3-active-v6-calibration-v1"
            or config["routes"] != budget_pct or config["width"] != raw["width"]
            or arm["readers"] != raw["readers"] or report["outputs"].get(name) != digest
            or policy["eligible"] is not True or policy["runtime_action_parity"] is not True
            or not all(held[tag]["vs_prefix"]["delta"] > 0 for tag in ("strict", "disjoint"))
            or any(held[tag]["total_evictions"] != 0 for tag in ("C1", "C2"))
            or set(h1) != {"h1-full", "h1-k128"}
            or any(x["admitted"] != 0 for x in h1.values())):
        raise ValueError("widened placement did not pass held W1 and H1 release qualification")
    return digest


def v6_runtime() -> dict[str, Path]:
    files = {f"kaggle/writer/{name}": Path("kaggle/writer") / name for name in WIDE_SOURCE}
    for name in BASE_SCRIPTS:
        files[f"scripts/aligned/{name}"] = Path("scripts/aligned") / name
    files.update({name: Path(name) for name in WIDE_DEPENDENCIES})
    for path in sorted(Path("src/casmi").rglob("*.py")):
        files[path.as_posix()] = path
    return files


def stage_widened(out: Path, from_v5: Path, placement: Path, budget_pct: int) -> None:
    """Stage active-v6 independently while deriving its parent assets from exact v5 bytes."""
    if budget_pct not in (35, 50):
        raise ValueError("expected one of the registered 35% or 50% widened budgets")
    _, base, previous = v5_assets(from_v5)
    calibration = v6_placement(placement, budget_pct)
    ancestry = TEACHER.with_name(ANCESTRY)
    lineage = read(ancestry)
    teacher, verifier = receipt.file_digest(TEACHER), receipt.file_digest(OMNI_V4)
    if (lineage["format"] != "omni-v4-mle-v1" or lineage["initializer"] is not None
            or lineage["step"] != 16477 or lineage["stage_complete"] is not True or lineage["checkpoint"] != teacher
            or teacher["sha256"] != TEACHER_SHA or any(lineage["audit"]["overlap"].values())):
        raise ValueError("v6 teacher differs from the qualified clean V4 MLE seed simulator")
    if verifier["sha256"] != OMNI_V4_SHA:
        raise ValueError("v6 verifier differs from the qualified fixed Omni V4 joint checkpoint")

    teacher_root = "writer/teacher"
    teacher_files = {f"{teacher_root}/{path.name}": path for path in (TEACHER, ancestry, ADDUCTS, TEACHER_RELEASE)}
    expected = {WIDE_READER: verifier, WIDE_PLACEMENT: calibration, f"{teacher_root}/{TEACHER.name}": teacher}
    expected.update({f"{teacher_root}/{path.name}": receipt.file_digest(path) for path in (ancestry, ADDUCTS, TEACHER_RELEASE)})
    extras = {WIDE_PLACEMENT: placement, WIDE_READER: OMNI_V4, **teacher_files}
    runtime = v6_runtime()
    retained = {name: dig for name, dig in previous["files"].items() if not name.endswith(".py")}
    if not all(
        name in ("placement.json", "writer/lineage.json", "writer/run/best.pt")
        or name.startswith(("formula/", "router/", "writer/bank/"))
        for name in retained
    ):
        raise ValueError("v5 asset outside the serving allowlist")
    for name in retained:
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("v5 asset escapes the serving mount")
    sources = {name: base / name for name in retained} | runtime | extras
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as stage_root:
        destination = Path(stage_root) / "bundle"
        destination.mkdir()
        for name, path in sources.items():
            place(path, destination / name)
        model_paths(destination / "router")
        hashes = {name: receipt.file_digest(destination / name) for name in sources}
        if any(hashes[name] != dig for name, dig in retained.items()):
            raise ValueError("an inherited asset differs from its exact signed v5 parent")
        if any(hashes[name] != dig for name, dig in expected.items()):
            raise ValueError("a v6 calibrated model or teacher input changed while staging")
        validate_teacher(destination / teacher_root, destination / "writer/run")
        receipt.write(destination / LOCAL_MANIFEST, {
            "format": previous["format"], "status": previous["status"],
            "checkpoint_sha256": previous["checkpoint_sha256"], "legacy_policy": LEGACY_POLICY,
            "widened": {
                "format": V6_FORMAT, "budget_pct": budget_pct, "width": 16,
                "reader": {"name": "omni", "checkpoint": WIDE_READER, "sha256": OMNI_V4_SHA},
                "placement": {"manifest": WIDE_PLACEMENT},
                "teacher": {
                    "checkpoint": f"{teacher_root}/{TEACHER.name}",
                    "ancestry": f"{teacher_root}/{ANCESTRY}",
                    "adducts": f"{teacher_root}/{ADDUCTS.name}",
                    "shared_release": f"{teacher_root}/{SYNTH_RELEASE}",
                },
            },
            "files": hashes,
        })
        destination.rename(out)
    print({"files": len(hashes), "bytes": sum(d["bytes"] for d in hashes.values()), "staged": str(out)}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bank", type=Path, default=ROOT / "writer/bank_fit_only")
    ap.add_argument("--from-v5", type=Path, help="qualified rehearsal composition supplying active-v6 parent assets")
    ap.add_argument("--placement", type=Path, help="qualified final aggregate Omni K16 placement")
    ap.add_argument("--budget-pct", type=int, choices=(35, 50))
    args = ap.parse_args()
    widening = (args.from_v5, args.placement, args.budget_pct)
    if any(x is not None for x in widening):
        if any(x is None for x in widening):
            ap.error("--from-v5, --placement, and --budget-pct must be supplied together")
        stage_widened(args.out, *widening)
    else:
        stage(args.out, args.bank)
