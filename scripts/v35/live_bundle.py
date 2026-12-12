"""Package the frozen CPU scoring bridge with a complete local CSV handoff.

From the source tree, run
    python -m scripts.v35.live_bundle stage RAW_PACKAGE V35_FIT NEW_DIRECTORY

Retain manifest_sha256 outside the package. In a fresh python -I -B process
use a trusted copy of this launcher, for example via runpy.run_path. Call
load(directory, manifest_sha256, cache=external_cache) before importing any
casmi or scripts modules. See Runtime.submit for the supplied dependencies.
The package contains only the writer's data types. Model providers, their
authentication, search, observations and the required roster are external.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

SCHEMA = "casmi.v35.live.bundle.v1"
MANIFEST = "manifest.json"
PARENT = "v35_manifest.json"
# 37599 binds the complete V34 package, 37218 fit, frozen runtime and weights.
PARENT_SHA = "a1a635c6500ca0fab78974f318c8f34a95efb78a977e084655e611f9d0a2cae0"
WRITER = "casmi/v33/live_writer.py"
WRITER_SHA = "9a996c79d7225d49487bc1258fdfc42dd7ff363be215503163a638fa9ab35ffe"
SUPPLEMENT = {
    "scripts/discovery/direct_issue.py": "bfa6092fa9d65de0b8fc7492c8e3417f9c3e270fd59175706ba3334a55c6c98c",
    "scripts/discovery/live_inverse.py": "4dd4818590452c8da58eef147fd3d6058b4334e89ffc6e00c638003801dcc5b6",
    "scripts/v35/live_roster.py": "0a2e11fc87cc932470812b81be242b03cf01079f9d38c3e0e4f65b4b76cfd57c",
    "scripts/v35/live_store.py": "39d86f14c524e987d8d7ac7b9ea0acac73e73f43a5cbb569b781f12c296c9051",
    "scripts/v35/live_wide.py": "adf9475b3450f1b365479ca74ab2a869c43b481d66940d7fbeabe9d8bcc39d6c",
    "scripts/v35/live_wide_roster.py": "66706bfab43df074c50cb44c29458ddc9977704c39273b57ff522e57b4df8f20",
    "scripts/v35/wide_plan.py": "2a6c685e4ffb2a4b96a731a894d45dcd3915243e3e7bbf2bb947a2ac03ce7da5",
}


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _digest(path):
    _check(path.is_file() and not path.is_symlink(), f"missing or linked file {path}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _writer_types(path):
    """Copy only the two field sets and Proposal from the pinned producer."""
    _check(_digest(path) == WRITER_SHA, "changed writer interface source")
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    parts = ["from __future__ import annotations\n\nfrom dataclasses import dataclass\n\n"]
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef) and node.name == "Proposal":
            first = node.decorator_list[0]
        elif isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in ("_RAW", "_OPTIONAL"):
            first = node
        else:
            continue
        parts.extend((*lines[first.lineno - 1 : node.end_lineno], "\n"))
    return "".join(parts).encode()


def _manifest(package):
    parent = package / PARENT
    _check(_digest(parent) == PARENT_SHA, "expected the frozen V35 bridge manifest")
    base = json.loads(parent.read_bytes())
    additions = {
        **SUPPLEMENT,
        PARENT: PARENT_SHA,
        "live_bundle.py": _digest(Path(__file__)),
        "scripts/discovery/__init__.py": hashlib.sha256(b"").hexdigest(),
        WRITER: "293dd24dc89ec6fde007f30d86a8a4845fad7eb0f124a017a314a1a3cfbf52e8",
    }
    _check(base["files"].keys().isdisjoint(additions), "extension would replace frozen content")
    base["files"].update(additions)
    base["bundle"] = {
        "schema": SCHEMA,
        "parent": PARENT_SHA,
        "writer_interface_source": WRITER_SHA,
        "writer_implementation": "external",
        "allow_promotion": False,
    }
    return base


def _encoded(manifest):
    return (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()


def verify(directory, identity):
    """Verify both signed inventories and every file before importing model code."""
    root = Path(directory)
    _check(root.is_dir() and not root.is_symlink(), "missing or linked bundle")
    _check(_digest(root / MANIFEST) == identity, "changed bundle manifest")
    manifest = _manifest(root)
    _check(hashlib.sha256(_encoded(manifest)).hexdigest() == identity, "changed lineage or inventory")
    expected = manifest["files"]
    for path in root.rglob("*"):
        _check(not path.is_symlink(), f"linked bundle path {path}")
        name = path.relative_to(root).as_posix()
        _check(path.is_dir() or name == MANIFEST or name in expected, f"unexpected bundle file {name}")
    for name, pin in expected.items():
        _check(_digest(root / name) == pin, f"changed bundle file {name}")
    return manifest


def _destination(directory, *parents):
    output = Path(directory)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    for parent in parents:
        _check(not output.resolve().is_relative_to(Path(parent).resolve()), "destination inside input")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def extend(bridge_directory, directory, *, source=None):
    """Extend a retained 37599 bridge without modifying its files."""
    from casmi.disk import clone
    from casmi.lab.layout import source_path

    bridge = Path(bridge_directory)
    output = _destination(directory, bridge)
    source = Path(source) if source is not None else Path(__file__).resolve().parents[2]
    _check(not bridge.is_symlink() and _digest(bridge / MANIFEST) == PARENT_SHA, "wrong parent bridge")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "package"
        clone(bridge, root)
        # Check before *any* writes inside the cloned tree, including new
        # names. A stray file or linked directory must never be replaced.
        from scripts.v35 import live_stage

        expected = set(json.loads((root / MANIFEST).read_bytes())["files"])
        _check(live_stage._paths(root) == expected | {MANIFEST}, "unexpected parent files")
        (root / MANIFEST).rename(root / PARENT)
        manifest = _manifest(root)
        (root / "scripts/discovery").mkdir(exist_ok=True)
        (root / "scripts/discovery/__init__.py").touch()
        (root / WRITER).write_bytes(_writer_types(source_path(WRITER, source)))
        for name in SUPPLEMENT:
            src = source_path(name, source)  # the bundle keeps each script's former name
            _check(src.is_file() and not src.is_symlink(), f"missing or linked source {name}")
            shutil.copyfile(src, root / name)
        shutil.copyfile(Path(__file__), root / "live_bundle.py")
        (root / MANIFEST).write_bytes(_encoded(manifest))
        identity = _digest(root / MANIFEST)
        verify(root, identity)
        files = (*manifest["files"], MANIFEST)
        size = sum((root / name).stat().st_size for name in files)
        root.rename(output)
    return dict(schema=SCHEMA, manifest_sha256=identity, files=len(files), bytes=size)


def stage(v34_package, fit_dir, directory, *, source=None):
    """Rebuild the parent from its signed inputs, then publish the extension."""
    from scripts.v35 import live_stage

    output = _destination(directory, v34_package, fit_dir)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        bridge = Path(tmp) / "bridge"
        live_stage.stage(v34_package, fit_dir, bridge, source=source)
        return extend(bridge, output, source=source)


def _local(root):
    for name, module in tuple(sys.modules.items()):
        if name.partition(".")[0] in ("scripts", "casmi", "raw_reader"):
            path = getattr(module, "__file__", None)
            _check(path and Path(path).resolve().is_relative_to(root), f"mixed source tree {name}")


class Runtime:
    """A loaded physical and neural reader with a private literal store per CSV."""

    def __init__(self, root, cache, reader, store):
        self.root, self.cache = root, cache
        self.reader, self._store = reader, store

    def submit(
        self,
        observations,
        path,
        required_ids,
        *,
        inverse,
        writer,
        search,
        issuer,
        fallback_ids=(),
        challenger="full",
    ):
        """Score the complete candidate lists and return a local Submission.

        Supply authenticated LiveInverse, writer.stream, full primary search
        callback and DirectIssuer dependencies. Construct them after load.
        Supply the exact set of missing, short and unsupported owners as
        fallback_ids. No ranking or truncation occurs before the reader.
        """
        output = Path(path)
        _check(not output.resolve().is_relative_to(self.root), "CSV must be outside the bundle")
        _local(self.root)
        with self._store(self.cache) as store:
            scored = store.score(
                observations,
                inverse=inverse,
                writer=writer,
                search=search,
                issuer=issuer,
                reader=self.reader,
                challenger=challenger,
            )
            _local(self.root)
            return scored.write_submission(output, required_ids, fallback_ids=fallback_ids)


def load(directory, identity, *, cache, wide=False):
    """Initialize one isolated CPU runtime with an external scratch directory."""
    manifest = verify(directory, identity)
    root, cache = Path(directory).resolve(), Path(cache).resolve()
    _check(type(wide) is bool, "expected boolean wide option")
    _check(not cache.is_relative_to(root), "use an external cache")
    _local(root)
    cache.mkdir(exist_ok=True, parents=True)
    sys.dont_write_bytecode = True
    os.environ.update(
        CASMI_SRC=str(root),
        CASMI_CACHE_ROOT=str(cache),
        NUMBA_CACHE_DIR=str(cache / "numba"),
        CASMI_NUMBA_CACHE=str(cache / "casmi_numba"),
    )
    sys.path.insert(0, str(root))
    from raw_reader import RawReader

    if wide:
        from scripts.v35.live_wide import WideLiveReader as Reader
        from scripts.v35.live_wide_roster import WideLiveStore as Store
    else:
        from scripts.v35.live_reader import LiveReader as Reader
        from scripts.v35.live_store import LiveStore as Store

    _local(root)
    raw = RawReader(identity, device="cpu")
    weights = "assets/v35_weights.pt"
    reader = Reader(raw, (root / weights).read_bytes(), manifest["files"][weights])
    _local(root)
    return Runtime(root, cache, reader, Store)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    builder = commands.add_parser("stage")
    builder.add_argument("v34_package")
    builder.add_argument("fit_dir")
    builder.add_argument("directory")
    for action in ("verify", "load"):
        command = commands.add_parser(action)
        command.add_argument("directory")
        command.add_argument("identity")
        if action == "load":
            command.add_argument("--cache", required=True)
            command.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    if args.action == "stage":
        result = stage(args.v34_package, args.fit_dir, args.directory)
    elif args.action == "verify":
        result = verify(args.directory, args.identity)["bundle"]
    else:
        runtime = load(args.directory, args.identity, cache=args.cache, wide=args.wide)
        result = dict(schema=SCHEMA, wide=args.wide, arms=list(runtime.reader.models), allow_promotion=False)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
