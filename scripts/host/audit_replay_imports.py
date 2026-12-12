"""Check tracked internal Python imports for all discovery and v33 scripts.

Run python scripts/host/audit_replay_imports.py [REVISION]. Reads Git objects
only. Neither untracked modules nor the active Python environment can rescue
a broken checkout. This checks static imports, including inside functions,
without launching training or reading any dataset. Runtime imports constructed
from strings, symbol signatures and third-party packages are outside its scope.
The optional motif paths are reported separately and never silently suppressed.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Pinned by issue_blind.runtime and the Arm A audit protocols. These scripts
# run by path from the new tree, with the dependency tree on PYTHONPATH.
WRITER = "bc677c7d63967e90be72ba0a63204e255e5095d5"
ARM_A = "15e36b13bcce0710fa1ec987f850db040262100b"
PINS = {
    "scripts.discovery.issue_blind": WRITER,
    "scripts.discovery.resolve_blind": WRITER,
    "scripts.discovery.lineage_donors": WRITER,
    "scripts.v33.swap_decomposition": ARM_A,
    "scripts.v33.reciprocal_swap": ARM_A,
}
# peak_comparative provides compute_spec2fp_bit_agreement to v33. Only the
# separate motif experiment has deferred imports of the untracked encoder.
MOTIFS = {
    "load_frozen_mol_encoder": "casmi.molencoder",
    "extract_mol_motif_tokens": "casmi.molencoder",
    "_featurize_smiles_csr": "casmi.molencoder.model",
    "extract_motif_bank_for_smiles": "casmi.molencoder.data",
}


@dataclass(frozen=True)
class Source:
    oid: str
    package: bool


def modules(revision: str) -> dict[str, Source]:
    raw = subprocess.check_output(
        ["git", "ls-tree", "-rz", revision, "--", "scripts", "src/casmi", "kaggle"], cwd=ROOT
    )
    result = {}
    for record in raw.split(b"\0"):
        if record.endswith(b".py"):
            meta, path = record.decode().split("\t", 1)
            name = path.removeprefix("src/").removesuffix(".py").replace("/", ".")
            result[name.removesuffix(".__init__")] = Source(meta.split()[-1], name.endswith(".__init__"))
    return result


def imports(raw: bytes, package: str):
    """Return module references, source lines and enclosing functions."""
    tree = ast.parse(raw)
    references = []

    def visit(node, function=""):
        if isinstance(node, ast.Import):
            references.extend((a.name, (), node.lineno, function) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = resolve_name("." * node.level + (node.module or ""), package)
            references.append((name, tuple(a.name for a in node.names), node.lineno, function))
        else:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                function = node.name
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.stmt | ast.ExceptHandler | ast.match_case):
                    visit(child, function)

    visit(tree)
    return references


def audit(current: dict[str, Source], pinned: dict[str, dict[str, Source]], read: Callable[[str], bytes]):
    """Follow each revision separately, even when the same module occurs in multiple trees."""
    roots = sorted(k for k in current if k.startswith(("scripts.discovery.", "scripts.v33.")))
    if not roots:
        raise ValueError("No discovery or v33 scripts")
    trees = {None: current, **{rev: dict(tree) for rev, tree in pinned.items()}}
    for name, rev in PINS.items():
        if name in current:
            trees[rev][name] = current[name]
    if WRITER in trees and "scripts.discovery.lineage_core" in current:
        trees[WRITER]["scripts.discovery.lineage_core"] = current["scripts.discovery.lineage_core"]
    todo = deque((PINS.get(name), name) for name in roots)
    seen, missing, optional, motif_users = set(), set(), {}, set()
    parse = cache(lambda oid, pkg: imports(read(oid), pkg))

    @cache
    def exports(oid):
        # Only a package can provide a symbol instead of a named submodule.
        names = set()
        for node in ast.walk(ast.parse(read(oid))):
            if isinstance(node, ast.FunctionDef | ast.ClassDef | ast.AsyncFunctionDef):
                names.add(node.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            elif isinstance(node, ast.alias):
                names.add(node.asname or node.name)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names.add(node.value)  # lazy package exports
        return names

    while todo:
        rev, name = todo.popleft()
        if (rev, name) in seen:
            continue
        seen.add((rev, name))
        tree = trees[rev]
        local = rev is not None and PINS.get(name) == rev
        source = tree[name]
        parent = name if source.package else name.rpartition(".")[0]
        for mod, names, line, function in parse(source.oid, parent):
            if mod.partition(".")[0] not in {"scripts", "casmi", "kaggle"}:
                # By-path launchers import siblings as top-level names.
                if not local or mod not in {"issue_blind", "lineage_core"}:
                    continue
                mod = f"{parent}.{mod}"
            if (
                not rev
                and function
                and name in {"scripts.discovery.issue_blind", "scripts.discovery.resolve_blind"}
            ):
                # writer_uniform reads resolve_blind constants on main. Runtime
                # helpers are checked as entry points in their actual tree.
                continue
            if mod == "casmi.forward.peak_comparative" and MOTIFS.keys() & set(names):
                motif_users.add(rev)
            target = tree.get(mod)
            packages = mod.split(".")
            for i in range(1, len(packages)):
                prefix = ".".join(packages[:i])
                if prefix in tree:
                    todo.append((rev, prefix))
            if target:
                todo.append((rev, mod))
            namespace = not target and any(k.startswith(mod + ".") for k in tree)
            absent = [] if target or namespace else [mod]
            for symbol in names:
                sub = f"{mod}.{symbol}"
                if sub in tree:
                    todo.append((rev, sub))
                elif symbol != "*" and (
                    namespace or (target and target.package and symbol not in exports(target.oid))
                ):
                    absent.append(sub)
            for dep in absent:
                label = f"{rev[:9] if rev else 'current'} {name}:{line} -> {dep}"
                if name == "casmi.forward.peak_comparative" and MOTIFS.get(function) == dep:
                    optional[label] = rev
                else:
                    missing.add(label)
    # An explicit import of a motif function makes that path required.
    for label, rev in list(optional.items()):
        if rev in motif_users:
            missing.add(label)
            del optional[label]
    return dict(
        scripts=len(roots),
        checked=len(seen),
        distinct_files=parse.cache_info().currsize,
        pinned={k: v for k, v in PINS.items() if k in roots},
        optional_motifs=sorted(optional),
        missing=sorted(missing),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", nargs="?", default="HEAD")
    args = parser.parse_args()
    tree = modules(args.revision)
    pinned = {rev: modules(rev) for rev in set(PINS.values())}
    with subprocess.Popen(
        ["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as batch:

        def read(oid):
            batch.stdin.write(oid.encode() + b"\n")
            batch.stdin.flush()
            _, kind, size = batch.stdout.readline().split()
            blob = batch.stdout.read(int(size))
            if kind != b"blob" or batch.stdout.read(1) != b"\n":
                raise ValueError(f"Invalid Git source {oid}")
            return blob

        report = audit(tree, pinned, read)
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(report["missing"]))


if __name__ == "__main__":
    main()
