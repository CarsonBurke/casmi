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
PARENT_SHA = "a1a635c6500ca0fab78974f318c8f34a95efb78a977e084655e611f9d0a2cae0"
WRITER = "casmi/v33/live_writer.py"
WRITER_SHA = "8b34b98512e424211fbacc8290b36f857adc71cf022379ff763d63f4da3ba910"
SUPPLEMENT = {
    "scripts/discovery/direct_issue.py": "f438cfd2e585a9710996e6949d0d0c3ebc3065f8e8a3326c5dffb63791930a81",
    "scripts/discovery/live_inverse.py": "10bf183454a61e9d02351dea07754c1a5fc8fe189d7aabfc61d0af29bfd03cab",
    "scripts/v35/live_roster.py": "254c8e686e77776e2eda12922a872bfb17557ca03a4d8974baa8ae590f2328f0",
    "scripts/v35/live_store.py": "280636049d41d0dff3d4b66d152c4fc60a83f0542c03bcec9e7af5c0023b9d95",
    "scripts/v35/live_wide.py": "3b7cf1f9df9d4a5a21dd812901b5a062adb6d531a5982098bea7fe0a1d6495d7",
    "scripts/v35/live_wide_roster.py": "584f24b679ff6ae621677df9453d537d725d62932c429c79bc2e50dc3af0b9df",
    "scripts/v35/wide_plan.py": "4bfcf0ce8bad6df4088946feadb1493a16dc4cad9108d3cedf98296fe8b866e7",
}


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _digest(path):
    _check(path.is_file() and not path.is_symlink(), f"missing or linked file {path}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _writer_types(path):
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
    from casmi.disk import clone
    from casmi.lab.layout import source_path

    bridge = Path(bridge_directory)
    output = _destination(directory, bridge)
    source = Path(source) if source is not None else Path(__file__).resolve().parents[2]
    _check(not bridge.is_symlink() and _digest(bridge / MANIFEST) == PARENT_SHA, "wrong parent bridge")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "package"
        clone(bridge, root)
        from scripts.v35 import live_stage

        expected = set(json.loads((root / MANIFEST).read_bytes())["files"])
        _check(live_stage._paths(root) == expected | {MANIFEST}, "unexpected parent files")
        (root / MANIFEST).rename(root / PARENT)
        manifest = _manifest(root)
        (root / "scripts/discovery").mkdir(exist_ok=True)
        (root / "scripts/discovery/__init__.py").touch()
        (root / WRITER).write_bytes(_writer_types(source_path(WRITER, source)))
        for name in SUPPLEMENT:
            src = source_path(name, source)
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
    parser = argparse.ArgumentParser()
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
