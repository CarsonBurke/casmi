"""Kaggle submission kernel: install pinned wheels, lay out the casmi tree with the private assets,
convert the (hidden, at scoring time) test set and write /kaggle/working/submission.csv.

An attached overlay dataset (`kaggle/build_assets.py --overlay`, marked by `casmi-overlay.json`)
replaces the assets' source tree, and their inverse model and ranker if it carries them.

Inputs are found by file name anywhere under the input root, since mount paths differ between
competition and dataset versions. CASMI_INPUT / CASMI_WORK / CASMI_TREE override the roots for
local testing. Releases are admitted (integrity, required data, backends) before anything else, the
placeholder commit run included, and a refused release writes no submission. Declared releases fail closed
and preserve prior output. Legacy bundles retain the historical valid wrong-answer submission on pipeline
failure (`write_fallback`).
"""

import csv
import glob
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path, PurePosixPath

INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working"))  # notebook output: submission.csv only
TREE = Path(os.environ.get("CASMI_TREE", "/tmp/casmi"))  # code and intermediate data
MODE = os.environ.get("CASMI_MODE", "ranker")  # an overlay's "mode" takes precedence


def find(name: str) -> Path:
    hit = find_optional(name)
    if hit is None:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return hit


def find_optional(name: str) -> Path | None:
    hits = sorted(INPUT.rglob(name))
    if len(hits) > 1:
        raise ValueError(f"ambiguous {name} under {INPUT}: {', '.join(map(str, hits))}")
    if not hits:
        return None
    return hits[0]


def module_source(release: Path, module: str) -> Path:
    """The file of `module`, named as before the layer layout (`casmi.poe`), in a release's source tree: where a
    source from before the layout holds it, else where the source's own table of former names
    (`casmi/_moved.py`) puts it. A file in neither is returned at its former place, for the caller's check to fail on."""
    src = release / "src"
    former = src.joinpath(*module.split("."))
    for path in (former.with_suffix(".py"), former / "__init__.py"):
        if path.is_file():
            return path
    table = src / "casmi/_moved.py"
    if table.is_file():
        spec = importlib.util.spec_from_file_location("casmi_release_moved", table)
        moved = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(moved)
        if (found := moved.module_file(module, src)) is not None:
            return found
    return former.with_suffix(".py")


def verify_release(root: Path) -> None:
    """Check the complete attached payload before installing or executing its code."""
    manifest_path = root / "casmi-release.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing release manifest {manifest_path}; rebuild this legacy bundle")
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or manifest.get("format") != "casmi.release.v1":
        raise ValueError(f"unsupported release manifest: {manifest_path}")
    expected = manifest.get("files")
    if not isinstance(expected, dict) or not expected:
        raise ValueError(f"release manifest has no payload files: {manifest_path}")
    excluded = {"casmi-release.json", "dataset-metadata.json"}
    for name, receipt in expected.items():
        relative = PurePosixPath(name)
        if (not name or "\\" in name or relative.is_absolute() or ".." in relative.parts
                or relative.as_posix() != name or name in excluded):
            raise ValueError(f"unsafe release payload path: {name!r}")
        if (not isinstance(receipt, dict) or type(receipt.get("bytes")) is not int
                or receipt["bytes"] < 0 or not isinstance(receipt.get("sha256"), str)
                or len(receipt["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in receipt["sha256"])):
            raise ValueError(f"invalid release receipt for {name!r}")
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"unverified symlink in release payload: {path}")
        if path.is_file() and path.relative_to(root).as_posix() not in excluded:
            actual.add(path.relative_to(root).as_posix())
    missing, unexpected = set(expected) - actual, actual - set(expected)
    if missing or unexpected:
        raise ValueError(f"release payload mismatch in {root}: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    for name, receipt in expected.items():
        path = root / name
        if path.stat().st_size != receipt["bytes"]:
            raise ValueError(f"release payload size mismatch: {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != receipt["sha256"]:
            raise ValueError(f"release payload SHA256 mismatch: {path}")
    print(f"verified release: {root} ({len(expected)} files)", flush=True)


def stage2_arguments(assets: Path, overlay: Path | None) -> list[str]:
    """Admit the declared backend before executing any attached source.

    Old, content-verified bundles without this header keep their original CLI.
    New PoE declarations never fall back to a booster directory or stage 1.
    """
    own_models = overlay is not None and (overlay / "data/models").exists()
    owner = overlay if own_models else assets
    marker = "casmi-overlay.json" if own_models else "casmi-assets.json"
    header = json.loads((owner / marker).read_text())
    if "stage2" not in header:
        if (owner / "data/models/ranker_s2/poe_artifact.json").exists():
            raise ValueError("PoE artifact requires an explicit stage-2 backend declaration")
        print("stage 2: explicit legacy LightGBM bundle branch", flush=True)
        return []
    configuration = header["stage2"]
    if configuration is None:
        if any((owner / path).exists() for path in ("data/models/forward.pt", "data/models/ranker_s2")):
            raise ValueError("stage 2 is disabled in the release header but stage-2 models are present")
        return []
    if not isinstance(configuration, dict) or configuration.get("backend") not in {"poe", "lightgbm"}:
        raise ValueError("invalid declared stage-2 backend")
    backend = configuration["backend"]
    artifact = "data/models/ranker_s2"
    if configuration.get("artifact") != artifact or not (owner / artifact).is_dir():
        raise ValueError("declared stage-2 artifact directory is missing or incompatible")
    if not (owner / "data/models/forward.pt").is_file():
        raise ValueError("declared stage 2 requires its forward checkpoint")
    expected_manifest = f"{artifact}/{'poe_artifact.json' if backend == 'poe' else 'manifest.json'}"
    declared = configuration.get("manifest")
    if ((backend == "poe" or declared is not None)
            and (declared != expected_manifest or not (owner / expected_manifest).is_file())):
        raise ValueError("declared stage-2 artifact manifest is missing or incompatible")
    assets_declared = configuration.get("assets", {})
    canonical = {"readout": "data/models/readout.pt", "envprior": "data/models/envprior.npz",
                 "curated": "data/db/curated_flags.parquet", "prior_shift": "data/models/prior_shift.json"}
    if not isinstance(assets_declared, dict) or set(assets_declared) - set(canonical):
        raise ValueError("invalid stage-2 feature-producer assets")
    for name, relative in assets_declared.items():
        if relative != canonical[name] or not (owner / relative).is_file():
            raise ValueError(f"missing or incompatible declared {name} asset")
    if backend == "poe":
        manifest = json.loads((owner / expected_manifest).read_text())
        if (not isinstance(manifest, dict) or manifest.get("format") != "casmi-poe"
                or type(manifest.get("version")) is not int or manifest["version"] != 1
                or type(manifest.get("model_count")) is not int or manifest["model_count"] != 5
                or manifest.get("aggregation") != "arithmetic_mean_scores"
                or not isinstance(manifest.get("validation"), dict)
                or manifest["validation"].get("exact_fold_scores") is not True
                or manifest["validation"].get("exact_oof_rr") is not True
                or not isinstance(manifest.get("raw_schema"), dict)):
            raise ValueError("incompatible PoE artifact format, ensemble or validation")
        schema = manifest["raw_schema"]
        required = {"readout": "fwd_readout" in schema,
                    "envprior": bool({"env_ratio", "env_np", "env_np_min", "env_seen"} & set(schema)),
                    "curated": bool({"in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas"} & set(schema))}
        for name, needed in required.items():
            if needed and name not in assets_declared:
                raise ValueError(f"PoE raw_schema requires the declared {name} feature-producer asset")
        source = module_source(overlay or assets, "casmi.poe")
        if not source.is_file():
            raise ValueError("PoE artifact requires its compatible runtime source")
        with source.open("rb") as stream:
            source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if manifest.get("runtime_source_sha256") != source_sha:
            raise ValueError("PoE artifact does not match the selected runtime source")
    print(f"stage 2: declared {backend} artifact {owner / artifact}", flush=True)
    producers = {name: relative for name, relative in assets_declared.items() if name != "curated"}
    return ["--stage2-backend", backend, "--ranker-s2", artifact,
            *(argument for name, relative in producers.items() for argument in (f"--{name.replace('_', '-')}", relative))]


def guided_arguments(assets: Path, overlay: Path | None) -> list[str]:
    owner = overlay if overlay is not None and (overlay / "data/models").exists() else assets
    marker = "casmi-overlay.json" if owner == overlay else "casmi-assets.json"
    header = json.loads((owner / marker).read_text())
    path = header.get("stage1_guided")
    if path is None:
        if "stage1_guided" in header and (owner / "data/models/ranker_guided").exists():
            raise ValueError("guided ranker present but disabled in release header")
        return []
    if path != "data/models/ranker_guided" or not (owner / path).is_dir():
        raise ValueError("declared guided Stage-1 ranker is missing or incompatible")
    if any(type(header.get(name)) is not int or header[name] < 1 for name in ("guided_k", "guided_refs")):
        raise ValueError("guided seed/reference budgets must be positive declared integers")
    return ["--ranker-guided", path, "--guided-k", str(header["guided_k"]), "--guided-refs", str(header["guided_refs"])]


# Source that serves the reference library (`casmi.data.library`) reads data older base assets lack: its structures
# and spectrum store, which must come from one build (one bundle).
LIBRARY_SOURCE = "casmi.data.library"
LIBRARY_DATA = ("data/library/structures.parquet",
                *(f"data/library/spectra_store/{name}" for name in
                  ("mz.npy", "intensity.npy", "peak_off.npy", "ce.npy", "meta.parquet", "adducts.txt")))


def required_data(assets: Path, overlay: Path | None) -> None:
    """Refuse a release whose source would read data that neither bundle holds: the files its header declares
    (`requires`, written by `kaggle/build_assets.py`). Source that serves the reference library must declare them;
    older source reads only what its own assets carry."""
    source = overlay or assets
    header = json.loads((source / ("casmi-overlay.json" if overlay else "casmi-assets.json")).read_text())
    required = header.get("requires")
    serves_library = module_source(source, LIBRARY_SOURCE).is_file()
    if required is None:
        if serves_library:
            raise ValueError("the release source serves the reference library but declares no required data; restage it")
        return
    if not isinstance(required, list) or not all(
            isinstance(name, str) and PurePosixPath(name).as_posix() == name and "\\" not in name
            and name.startswith("data/") and not name.startswith("data/models/")
            and ".." not in PurePosixPath(name).parts for name in required):
        raise ValueError("invalid required data declaration")
    if serves_library and not set(LIBRARY_DATA) <= set(required):
        raise ValueError("the release source serves the reference library but does not require all of it")
    roots = [assets] + ([overlay] if overlay else [])
    missing = [name for name in required if not any((root / name).is_file() for root in roots)]
    if missing:
        raise ValueError(f"the release source needs data that neither bundle holds: {missing}")
    for root in roots:
        held = [name for name in LIBRARY_DATA if (root / name).is_file()]
        if held and len(held) < len(LIBRARY_DATA):
            raise ValueError(f"{root} holds part of the reference library ({held}); a library comes from one build")


def admit_releases() -> tuple[Path, Path | None, list[str]]:
    """Integrity, data and backend admission happen before selecting any fallback behavior."""
    assets = find("casmi-assets.json").parent
    overlay_marker = find_optional("casmi-overlay.json")
    overlay = overlay_marker.parent if overlay_marker else None
    verify_release(assets)
    if overlay is not None:
        verify_release(overlay)
    required_data(assets, overlay)
    return assets, overlay, [*stage2_arguments(assets, overlay), *guided_arguments(assets, overlay)]


def legacy_fallback_allowed(assets: Path, overlay: Path | None) -> bool:
    """Only already-verified old headers retain the historical fallback policy."""
    overlay_marker = overlay / "casmi-overlay.json" if overlay is not None else None
    own_models = overlay_marker is not None and (overlay_marker.parent / "data/models").exists()
    marker = overlay_marker if own_models else assets / "casmi-assets.json"
    header = json.loads(marker.read_text())
    return "stage2" not in header and "stage1_guided" not in header


# The visible placeholder test (400 molecules, 1,213 spectra copied from the training data), by its
# spectra. A commit run sees only this file; the pipeline's two hours there score nothing and delay the
# rerun on the hidden test, which the local rehearsal already covers (data/tmp/kaggle_dry/run.sh). The
# scoring rerun, which Kaggle marks in the environment, always runs the pipeline, whatever its test holds. A commit
# run still admits the attached releases (`admit_releases`), so one the rerun would refuse fails where it is seen.
RERUN = "KAGGLE_IS_COMPETITION_RERUN"
PLACEHOLDER = "b75411f9612f0288b78658d86ca7a519561ddb03ab481f38697a485cfd602924"


def is_placeholder(test: Path) -> bool:
    import pyarrow.parquet as pq

    rows = pq.read_table(test, columns=["molecule_id", "spectrum_id", "ms2_mzs"]).to_pylist()
    # Null-safe: a test with a null peak list or m/z (the placeholder has none) must not stop the notebook here.
    mzs = [[x for x in r["ms2_mzs"] or [] if x is not None] for r in rows]
    lines = sorted(f"{r['molecule_id']}|{r['spectrum_id']}|{len(m)}|{sum(m):.4f}" for r, m in zip(rows, mzs, strict=True))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest() == PLACEHOLDER


# Kaggle shows nothing of the scoring rerun but its outcome, and a notebook that leaves no valid file there
# fails as "incorrect format" whatever went wrong. So a failed pipeline still writes a valid submission whose
# every answer is wrong: a score of zero then says the pipeline failed on the hidden test, not the file.
FALLBACK = "CCO"


def write_fallback(sample: Path, out: Path) -> None:
    with sample.open(newline="") as f:
        ids = [row["molecule_id"] for row in csv.DictReader(f)]
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        w.writerows([i, FALLBACK] for i in ids)
    print(f"pipeline failed: wrote the fallback submission ({len(ids)} rows, every answer {FALLBACK})", flush=True)


def main() -> None:
    test = find("test.parquet")
    # Admission comes first even on the placeholder: a release the hidden-test rerun would refuse fails the commit run.
    releases = admit_releases()
    if not os.environ.get(RERUN) and not os.environ.get("CASMI_FULL") and is_placeholder(test):
        shutil.copy(test.parent / "sample_submission.csv", WORK / "submission.csv")
        print("placeholder test: the sample submission is written; the pipeline runs on the hidden test", flush=True)
        return
    legacy_fallback = legacy_fallback_allowed(*releases[:2])
    try:
        pipeline(test, releases=releases)
    except Exception:  # noqa: BLE001  (the rerun's log is never shown: what failed can only surface as the score)
        if not legacy_fallback:
            raise  # Declared releases fail closed, preserving any previous submission.
        traceback.print_exc()
        write_fallback(test.parent / "sample_submission.csv", WORK / "submission.csv")


def pipeline(test: Path, *, releases: tuple[Path, Path | None, list[str]] | None = None) -> None:
    assets, overlay, stage2 = releases if releases is not None else admit_releases()
    wheels = sorted(glob.glob(f"{assets}/wheels/*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)

    tree = TREE
    shutil.copytree((overlay or assets) / "src", tree / "src")
    own_models = overlay is not None and (overlay / "data/models").exists()
    for root in [assets] + ([overlay] if overlay else []):
        for f in (root / "data").rglob("*"):
            if not f.is_file() or (root == assets and own_models and "models" in f.relative_to(root / "data").parts[:1]):
                continue
            dst = tree / f.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            dst.symlink_to(f)
    mode = json.loads((overlay / "casmi-overlay.json").read_text()).get("mode", MODE) if overlay else MODE
    print("source:", overlay or assets, "mode:", mode, "rerun:", bool(os.environ.get(RERUN)), flush=True)
    print("models:", *sorted(str(p.relative_to(tree)) + " -> " + str(p.resolve()) for p in (tree / "data/models").rglob("*")
                             if p.is_symlink()), sep="\n  ", flush=True)

    env = {**os.environ, "PYTHONPATH": str(tree / "src")}

    def run(*args: object) -> None:
        print("+", *args, flush=True)
        subprocess.run([sys.executable, "-m", *map(str, args)], check=True, env=env, cwd=tree)

    run("casmi.data.test_set", "--src", test)
    run("casmi.submit", "--mode", mode, "--sample", test.parent / "sample_submission.csv",
        "--out", WORK / "submission.csv", *stage2)


if __name__ == "__main__":
    main()
