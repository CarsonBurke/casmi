"""Stage or verify the CPU V35 bridge on top of a frozen V34 RawReader.

From the source tree run
    python -m scripts.v35.live_stage stage V34_PACKAGE V35_FIT NEW_DIRECTORY

Keep manifest_sha256 separately. In an isolated interpreter use
    python -I -B NEW_DIRECTORY/live_stage.py load NEW_DIRECTORY SHA256 --cache EXTERNAL_CACHE

For inference, load(directory, identity) returns a LiveReader. Supply the
roster and any incumbent through its score or score_packed interface. Model
dependencies are installed separately. No scores or development data ship.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Published V34 package 37258 and V35 uniform fit 37218. All three physical
# assets and the historical Python closure are committed by the V34 manifest.
V34 = "4d873f23d5e98b49cca9be7ab0991411aed86190451bd50c582efa19e6d45489"
FORWARD = "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee"
FIT = "a30278f8992c03fef54916429c0b1e9ef65429a1f2a12831f57ef0829bda6631"
GRID = "016779078d797e14abd91d26dd9d70cf68aa8566daa7fcdb818a59ec3cf74e4a"
WEIGHTS = "cd980dbf83ffdf885806ae99a6a5695d241bce0f6db56a52c0578aab8614a6d0"
SCHEMA = "casmi.v35.live.cpu.v1"
ARMS = ["unary", "pooled", "full", "context"]

# The fit authenticates choice, preprocessing and batch planning. Pin the
# additional runtime adapters separately. Empty package markers keep imports
# local even on machines with other installed casmi or scripts packages.
BRIDGE = {
    "casmi/v35/grid.py": "5608f4b22e6e3c8b9272f9c611544d07b497fcd25f7f78e214aa30b4c025974b",
    "casmi/v35/ranking.py": "44eca0531558230e17580c454667dc52fce1c9256b1a13d04350fcfb4a7ca838",
    "scripts/v35/live_model.py": "fa0ab412e0c170b09cb39b123031737c8ec8a8801de5c0a5354144162b71ea82",
    "scripts/v35/live_reader.py": "a82fabc39d99655ab047037243563b5ca2d364b1f54f0f4abd2e6abc691ce5c4",
    "scripts/v35/submit_contract.py": "022e748b521c130a246ce2b69ca62442f36ae85b18866cbad52a7f132366dec4",
}
SIGNED = ("casmi/v35/choice.py", "scripts/v35/features.py", "scripts/v35/choice_plan.py")
INIT = ("casmi/v35/__init__.py", "scripts/v35/__init__.py")
TRAIN = "scripts/v35/train.py"
MANIFEST = "manifest.json"
PARENT = "v34_manifest.json"
RECEIPT = "assets/v35_fit.json"
CHECKPOINT = "assets/v35_weights.pt"


def _require(condition, why):
    if not condition:
        raise ValueError(why)


def _regular(path):
    _require(path.is_file() and not path.is_symlink(), f"missing or linked file {path}")
    return path


def _digest(path):
    with _regular(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _read(path, identity):
    data = _regular(path).read_bytes()
    _require(hashlib.sha256(data).hexdigest() == identity, f"changed {path.name}")
    return json.loads(data)


def _paths(root):
    _require(root.is_dir() and not root.is_symlink(), f"missing or linked directory {root}")
    files = set()
    for path in root.rglob("*"):
        _require(not path.is_symlink(), f"linked path {path}")
        if not path.is_dir():
            files.add(_regular(path).relative_to(root).as_posix())
    return files


def _manifest(base, fit):
    """Keep V34's on-disk ABI while giving the combined runtime its own identity."""
    _require(
        base["schema"] == "casmi.v34.raw-reader.v1"
        and base["files"].get("assets/forward.pt") == FORWARD
        and {"raw_reader.py", "scripts/__init__.py", "casmi/__init__.py"} <= base["files"].keys(),
        "wrong V34 package",
    )
    _require(
        fit["schema"] == "casmi.v35.fit.v1"
        and fit["role"] == "fit"
        and fit["allow_promotion"] is False
        and fit["uniform"] is True
        and fit["grid_sha"] == GRID
        and fit["weights"] == WEIGHTS
        and fit["arms"] == ARMS
        and fit["epochs"] == 10
        and (fit["scans"], fit["slots"], fit["ions"]) == (27292, 139808, 6403104)
        and fit["sources"].keys() == {Path(name).name for name in SIGNED},
        "wrong V35 fit",
    )
    additions = {
        PARENT: V34,
        RECEIPT: FIT,
        CHECKPOINT: WEIGHTS,
        "live_stage.py": _digest(Path(__file__)),
        TRAIN: fit["trainer"],
        **{name: fit["sources"][Path(name).name] for name in SIGNED},
        **{name: hashlib.sha256(b"").hexdigest() for name in INIT},
        **BRIDGE,
    }
    _require(base["files"].keys().isdisjoint(additions), "V35 would replace frozen V34 files")
    return {
        "schema": base["schema"],
        "projection_base": base["projection_base"],
        "bridge": {
            "schema": SCHEMA,
            "device": "cpu",
            "v34_manifest": V34,
            "fit": FIT,
            "weights": WEIGHTS,
            "arms": ARMS,
            "allow_promotion": False,
        },
        "files": base["files"] | additions,
    }


def _encoded(manifest):
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()


def verify(directory, identity):
    """Authenticate all files before importing any model code."""
    root = Path(directory)
    actual = _read(root / MANIFEST, identity)
    expected = _manifest(_read(root / PARENT, V34), _read(root / RECEIPT, FIT))
    _require(actual == expected, "changed bridge lineage or inventory")
    _require(hashlib.sha256(_encoded(expected)).hexdigest() == identity, "noncanonical bridge manifest")
    _require(_paths(root) == set(expected["files"]) | {MANIFEST}, "missing or extra package files")
    for name, pin in expected["files"].items():
        _require(_digest(root / name) == pin, f"changed package file {name}")
    return expected


def stage(v34_package, fit_dir, directory, *, source=None):
    """Build a new directory by sharing the original reader's disk extents."""
    from casmi.disk import clone

    raw, fit_root, output = map(Path, (v34_package, fit_dir, directory))
    source = Path(source) if source is not None else Path(__file__).resolve().parents[2]
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    for parent in (raw, fit_root):
        _require(not output.resolve().is_relative_to(parent.resolve()), "destination inside frozen input")
    base = _read(raw / MANIFEST, V34)
    fit = _read(fit_root / "receipt.json", FIT)
    manifest = _manifest(base, fit)
    _require(_paths(raw) == set(base["files"]) | {MANIFEST}, "missing or extra V34 files")
    # choices.py is the training data adapter. train.prepare(training=False)
    # needs the signed trainer but never imports that adapter.
    _require(_digest(source / "scripts/v35/choices.py") == fit["inputs"], "changed V35 fit adapter")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        package = Path(tmp) / "package"
        clone(raw, package)
        (package / MANIFEST).rename(package / PARENT)
        for name in INIT:
            (package / name).parent.mkdir()
            (package / name).touch()
        for name in (*SIGNED, TRAIN, *BRIDGE):
            src = source / "src" if name.startswith("casmi/") else source
            shutil.copyfile(_regular(src / name), package / name)
        shutil.copyfile(_regular(Path(__file__)), package / "live_stage.py")
        shutil.copyfile(_regular(fit_root / "receipt.json"), package / RECEIPT)
        shutil.copyfile(_regular(fit_root / "weights.pt"), package / CHECKPOINT)
        (package / MANIFEST).write_bytes(_encoded(manifest))
        identity = _digest(package / MANIFEST)
        verify(package, identity)
        count = len(manifest["files"]) + 1
        size = sum((package / name).stat().st_size for name in (*manifest["files"], MANIFEST))
        package.rename(output)
    return {"schema": SCHEMA, "manifest_sha256": identity, "files": count, "bytes": size}


def _local_modules(root):
    for name, module in tuple(sys.modules.items()):
        if name.partition(".")[0] in ("raw_reader", "scripts", "casmi"):
            path = getattr(module, "__file__", None)
            _require(path and Path(path).resolve().is_relative_to(root), f"mixed source tree {name}")


def load(directory, identity, *, cache=None):
    """Once per isolated interpreter, initialize the frozen CPU readers."""
    verify(directory, identity)
    root = Path(directory).resolve()
    if cache is not None:
        cache = Path(cache).resolve()
        _require(not cache.is_relative_to(root), "use an external cache")
    _local_modules(root)
    sys.dont_write_bytecode = True
    os.environ["CASMI_SRC"] = str(root)
    if cache is not None:
        os.environ["CASMI_CACHE_ROOT"] = str(cache)
        os.environ["NUMBA_CACHE_DIR"] = str(cache / "numba")
        os.environ["CASMI_NUMBA_CACHE"] = str(cache / "casmi_numba")
    sys.path.insert(0, str(root))
    from raw_reader import RawReader

    from scripts.v35 import submit_contract
    from scripts.v35.live_reader import LiveReader

    _local_modules(root)
    _require(callable(submit_contract.write_submission), "missing final-format adapter")
    raw = RawReader(identity, device="cpu")
    reader = LiveReader(raw, (root / CHECKPOINT).read_bytes(), WEIGHTS)
    _local_modules(root)
    return reader


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    builder = actions.add_parser("stage")
    builder.add_argument("v34_package", type=Path)
    builder.add_argument("fit_dir", type=Path)
    builder.add_argument("directory", type=Path)
    for action in ("verify", "load"):
        command = actions.add_parser(action)
        command.add_argument("directory", type=Path)
        command.add_argument("manifest_sha256")
        if action == "load":
            command.add_argument("--cache", type=Path)
    args = cli.parse_args()
    if args.action == "stage":
        result = stage(args.v34_package, args.fit_dir, args.directory)
    elif args.action == "verify":
        result = verify(args.directory, args.manifest_sha256)["bridge"]
    else:
        reader = load(args.directory, args.manifest_sha256, cache=args.cache)
        result = dict(
            schema=SCHEMA, device=reader.raw.device, arms=list(reader.models), allow_promotion=False
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
