"""Where each file of the repository belongs, the import contract between `casmi`'s layers, and the tool that puts
files where they belong.

`casmi` is five layers. A module imports only from its own layer and those below it; `models` and `pipeline` are
peers and may import each other:

    lab        the research harness: studies, experiment records and ideas, this layout
    pipeline   models composed into a ranking and a submission: retrieval stages, rankers, fusion, serving engines
    models     the learned and physical models: forward, inverse, omni, e2s, writers and the rest
    nn         training machinery: transformer blocks, optimisers, CUDA graphs, batch buffers, checkpoints
    core       the domain and its data: chemistry, spectra, structures, stores, caches, the metric, evaluation panels

Outside `src`:

    scripts/discovery/<prefix>/   a discovery script `<prefix>_<rest>.py` (its arm's first word); a script named
                                  exactly `<prefix>.py` is the group's `__init__.py`
    tests/<area>/                 a test file under the layer it tests (`TEST_AREAS`, `test_area`)
    docs/history/                 a dated snapshot (`<name>-YYYY-MM-DD.md`); docs/ keeps the maintained documents

The move kept every moved file's bytes, so the digests that pin experiment artefacts to their code still hold, and
git sees each move as a rename; a former module name still imports (`casmi._moved`). Only what a move breaks was
edited: a path climbed to from `__file__` past the moved unit, and a repository path written in a string.

    python -m casmi.lab.layout check     # what tests/lab/test_layout.py checks: placement and the layer contract
    python -m casmi.lab.layout move      # put every misplaced file where it belongs (repeatable)
    python -m casmi.lab.layout rewrite   # rename former module names to current ones in code and docs
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path, PurePosixPath

from casmi import _moved

ROOT = Path(__file__).resolve().parents[3]

LAYERS: dict[str, tuple[str, ...]] = {
    "core": ("cache", "chem", "compile_cache", "config", "data", "device", "disk", "eval", "exclusions",
             "fingerprint_bits", "fragments", "fragpart", "graph_records", "heavy_overlay", "holdout", "metric",
             "molgraph", "molstore", "numba_cache", "oof_folds", "queries", "receipt", "spectra", "spectral",
             "structure", "usage"),
    "nn": ("autocull", "batchbuf", "batchring", "checkpoint", "cuda_graph", "input_digest", "optim", "tb",
           "training", "transformer"),
    "models": ("absent", "aligned", "analog_ctx", "analogs_embed", "bayesian", "c3", "c3gen", "denovo", "distill",
               "e2s", "envprior", "f0_runtime", "forward", "generate", "inverse", "ionize", "isodiff_v2",
               "isodiff_v3", "isoformer", "kernels", "libmatch", "neuralms", "omni", "one", "physics", "plddt",
               "retrieval", "rival", "rival_v2", "rival_v3", "spec2fp", "specduel", "specuni", "specworld",
               "treecross", "v32", "v33", "v34", "v35", "writer"),
    "pipeline": ("analog_evidence", "analogs", "analogs_c2", "bench", "crossfit", "forest", "fusion", "gate", "poe",
                 "prior_shift", "rank", "ranker_artifact", "roster", "setrank_features", "setrank_nomination",
                 "stage1_unified", "stage2_v5", "submit", "v10_native", "v15_clean", "v8_unify", "xgbrank"),
    "lab": ("ideas", "layout", "records", "studies"),
}
RANK = {"core": 0, "nn": 1, "models": 2, "pipeline": 2, "lab": 3}  # equal ranks are peers
LAYER_DOCS = {
    "core": "The domain and its data: chemistry, spectra, structures, stores, caches, the metric, evaluation panels.",
    "nn": "Training machinery shared by the models: blocks, optimisers, CUDA graphs, batch buffers, checkpoints.",
    "models": "The learned and physical models of spectra and structures.",
    "pipeline": "Models composed into a ranking and a submission: retrieval stages, rankers, fusion, serving engines.",
    "lab": "The research harness: studies, experiment records and ideas, the repository's layout.",
}
SRC_KEEP = frozenset({"__init__.py", "_moved.py", *LAYERS})  # what src/casmi/ itself holds
OWNER = {name: layer for layer, names in LAYERS.items() for name in names}

DISCOVERY = "scripts/discovery"
TESTS_KEEP = frozenset({"conftest.py"})  # tests/ itself: the shared conftest, and helpers tests import by bare name
TEST_AREAS = (*LAYERS, "discovery", "scripts", "kaggle")
DATED = re.compile(r"-20\d\d-\d\d-\d\d\.md$")
DOCS_KEEP = frozenset({"README.md", "STATE.md"})

# Text never rewritten: records and ideas are append-only, history and the Kaggle trees are frozen snapshots (a
# kernel runs against the layout of the source it was staged with), and the rest is generated or external.
FROZEN = ("docs/experiments/", "docs/ideas/", "docs/history/", "docs/papers/", "docs/reports/", "kaggle/",
          "research_notes/", "reports/", "explainer/", "uv.lock")
# Files whose digests pin artifacts of their day (a frozen snapshot, a receipt's recorded code), not the tree's files:
# `repin` leaves them, as a pin moved to today's bytes would refuse the artifact it names.
PINNED = frozenset({"scripts/discovery/v13/v13_portable.py", "scripts/kaggle/v13_no_fwd5.py",
                    "scripts/v33/response_source_judge.py"})
TEXT = frozenset({".py", ".md", ".sh", ".json", ".yaml", ".yml", ".toml", ".txt", ".service", ".slice", ".cfg",
                  ".ini", ".html"})


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def tracked(root: Path = ROOT) -> list[str]:
    return [p for p in git("ls-files", "-z", cwd=root).split("\0") if p and (root / p).exists()]


# --- placement ----------------------------------------------------------------------------------------------------

def layer_of(module: str) -> str | None:
    """The layer of a `casmi` module named either way (`casmi.chem`, `casmi.core.chem`), else None."""
    parts = _moved.canonical(module).split(".")
    if len(parts) >= 2 and parts[0] == "casmi" and parts[1] in LAYERS:
        return parts[1]
    return None


def discovery_group(stem: str) -> str | None:
    """The group directory of the discovery script `stem` (its first word), or None when it has none."""
    prefix = stem.split("_", 1)[0]
    return prefix if prefix and prefix.isidentifier() else None


def place_src(path: str) -> str | None:
    """Where the file at src/casmi/<top>... belongs, if elsewhere."""
    parts = path.split("/")
    if parts[:2] != ["src", "casmi"] or len(parts) < 3 or parts[2] in SRC_KEEP:
        return None
    top = parts[2].removesuffix(".py")
    if (layer := OWNER.get(top)) is None:
        return None
    return "/".join(["src", "casmi", layer, *parts[2:]])


def place_discovery(path: str) -> str | None:
    """Where a file directly in scripts/discovery/ belongs, if elsewhere."""
    parts = path.split("/")
    if "/".join(parts[:2]) != DISCOVERY or len(parts) != 3 or parts[2] == "__init__.py":
        return None
    name = parts[2]
    stem, dot, ext = name.partition(".")
    if (group := discovery_group(stem)) is None:
        return None
    if stem == group and dot + ext == ".py":
        return f"{DISCOVERY}/{group}/__init__.py"
    return f"{DISCOVERY}/{group}/{name}"


_REF = re.compile(r"\bcasmi(?:\.[A-Za-z_][A-Za-z0-9_]*)+|from casmi import ([A-Za-z0-9_, ()\n]+)")


def test_area(path: str, text: str) -> str:
    """The area of tests/ a test file belongs to: what it tests, read from its name and what it imports."""
    name = PurePosixPath(path).name
    if name.startswith("test_discovery") or "scripts.discovery" in text or "scripts/discovery" in text:
        return "discovery"
    if name.startswith("test_kaggle") or "kaggle/" in text:
        return "kaggle"
    if re.search(r"\bscripts[./]", text):
        return "scripts"
    votes: Counter[str] = Counter()
    for m in _REF.finditer(text):
        names = [m.group(0)] if m.group(1) is None else [f"casmi.{n.strip(' ()')}" for n in m.group(1).split(",")]
        for n in names:
            if (layer := layer_of(n)) is not None:
                votes[layer] += 1
    if not votes:
        return "core"
    best = max(votes.values())
    return max((layer for layer, v in votes.items() if v == best), key=lambda layer: RANK[layer])


def place_test(path: str, root: Path = ROOT) -> str | None:
    """Where a test file directly in tests/ belongs, if elsewhere; helpers and the conftest stay."""
    parts = path.split("/")
    if parts[0] != "tests" or len(parts) != 2 or not parts[1].startswith("test_") or not parts[1].endswith(".py"):
        return None
    return f"tests/{test_area(path, (root / path).read_text(errors='replace'))}/{parts[1]}"


ENTRY = ("AGENTS.md", "ABLATIONS.md", "docs/README.md", "docs/STATE.md")  # the maintained documents' entry points


def current_docs(root: Path = ROOT) -> frozenset[str]:
    """The docs/ files an entry point links to or names: maintained, whatever their name says."""
    out = set()
    for entry in ENTRY:
        if (f := root / entry).exists():
            text = f.read_text(errors="replace")
            for m in re.finditer(r"([A-Za-z0-9_.-]+\.md)", text):
                out.add(m.group(1))
    return frozenset(out)


def place_doc(path: str, current: frozenset[str] = frozenset()) -> str | None:
    """A dated snapshot directly in docs/ that no entry point names belongs in docs/history/."""
    parts = path.split("/")
    if (parts[0] != "docs" or len(parts) != 2 or parts[1] in DOCS_KEEP or not DATED.search(parts[1])
            or parts[1] in current):
        return None
    return f"docs/history/{parts[1]}"


def plan(root: Path = ROOT) -> dict[str, str]:
    """Every tracked file not where it belongs -> where it belongs."""
    out, current = {}, current_docs(root)
    for p in tracked(root):
        new = place_src(p) or place_discovery(p) or place_test(p, root) or place_doc(p, current)
        if new is not None and new != p:
            out[p] = new
    return out


# --- what a move edits ----------------------------------------------------------------------------------------------

def _unit(old: str) -> str:
    """The unit a file moved with: its src package (moved whole), else the file itself."""
    parts = old.split("/")
    if parts[:2] == ["src", "casmi"] and len(parts) > 3:
        return "/".join(parts[:3])
    return old


def _byte_col(line: str, col: int) -> int:
    """The character index in `line` of ast's UTF-8 byte offset `col`."""
    return len(line.encode()[:col].decode(errors="replace"))


class Chain:
    """A path climbed to from `__file__`: `levels` climbed, the `node` of the last climb (which spans the whole
    expression) and its `kind` (`parent`, `parents` with index `k`, `dirname`, `with_name`), the expression `base`
    it climbed from, and the node `outer` that uses it. `Path(__file__).parent` climbs 1, `.parents[k]` k + 1,
    `os.path.dirname(...)` 1 and `.with_name(...)` 1; `.resolve()`, `.absolute()` and `os.path.abspath/realpath`
    climb none."""

    def __init__(self, levels, node, kind, k, base, outer):
        self.levels, self.node, self.kind, self.k, self.base, self.outer = levels, node, kind, k, base, outer


def file_chains(source: str) -> Iterator[Chain]:
    """Each climb from a file's own path: `__file__`, or a name bound to it alone (`here = Path(__file__).resolve()`,
    then `here.parents[2]`), through `parent`, `parents[k]`, `dirname` or `with_name`."""
    tree = ast.parse(source)
    parent = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    wraps = {"Path", "PurePath", "PosixPath", "PurePosixPath", "abspath", "realpath", "normpath", "fspath", "str"}
    wraps |= {a.asname for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "pathlib"
              for a in n.names if a.asname}  # `from pathlib import Path as _P`

    def climb(leaf: ast.AST) -> tuple[ast.AST, tuple | None, int]:
        node, levels, last = leaf, 0, None
        while (up := parent.get(node)) is not None:
            if isinstance(up, ast.Call) and node in up.args:
                f = up.func
                fname = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
                if fname in wraps:
                    node = up
                    continue
                if fname == "dirname":
                    levels += 1
                    node, last = up, (up, "dirname", 0, node)
                    continue
                break
            if isinstance(up, ast.Attribute) and up.value is node:
                call = parent.get(up)
                if up.attr in ("resolve", "absolute") and isinstance(call, ast.Call) and call.func is up:
                    node = call
                    continue
                if up.attr == "parent":
                    levels += 1
                    node, last = up, (up, "parent", 0, node)
                    continue
                sub = parent.get(up)
                if (up.attr == "parents" and isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant)
                        and isinstance(sub.slice.value, int)):
                    levels += sub.slice.value + 1
                    node, last = sub, (sub, "parents", sub.slice.value, node)
                    continue
                if up.attr == "with_name" and isinstance(call, ast.Call) and call.func is up:
                    levels += 1
                    node, last = call, (call, "with_name", 0, node)
                break
            break
        return node, last, levels

    bound = set()
    for leaf in ast.walk(tree):
        if not (isinstance(leaf, ast.Name) and leaf.id == "__file__"):
            continue
        node, last, levels = climb(leaf)
        if last is not None:
            yield Chain(levels, last[0], last[1], last[2], last[3], parent.get(node))
        elif (isinstance(up := parent.get(node), ast.Assign) and up.value is node and len(up.targets) == 1
              and isinstance(up.targets[0], ast.Name)):
            bound.add(up.targets[0].id)
    for leaf in ast.walk(tree):
        if isinstance(leaf, ast.Name) and leaf.id in bound and isinstance(leaf.ctx, ast.Load):
            node, last, levels = climb(leaf)
            if last is not None:
                yield Chain(levels, last[0], last[1], last[2], last[3], parent.get(node))


def _apply(lines: list[str], edits: list[tuple[int, int, int, int, str]]) -> str:
    """`lines` with each (line, col, end line, end col, text) span replaced, ast offsets in UTF-8 bytes."""
    for l0, c0, l1, c1, text in sorted(edits, reverse=True):
        first, last = lines[l0 - 1], lines[l1 - 1]
        lines[l0 - 1:l1] = [first[:_byte_col(first, c0)] + text + last[_byte_col(last, c1):]]
    return "".join(lines)


def _span(node: ast.AST, text: str) -> tuple[int, int, int, int, str]:
    return node.lineno, node.col_offset, node.end_lineno, node.end_col_offset, text


def fix_file_chains(source: str, old: str, new: str, moves: dict[str, str] | None = None) -> tuple[str, list[str]]:
    """`source` (the file moved from `old` to `new`) with each path climbed to from `__file__` past the unit it
    moved with reaching the same directory as before, and what it could not fix.

    A discovery script that found another beside it (`.with_name(x)`, `.parent / "x.py"`) is left byte-identical
    when `x` moved into its group too, and otherwise reaches `x` by its path from the discovery directory
    (`.parents[1].joinpath("group/x.py")`), importing nothing new: a script copied into a kernel or run on the
    standard library alone stays so. A name that is no moved file (a payload a script writes beside itself) stays
    beside it, and a computed name or a discovery directory kept in a variable is reported. Another sibling that
    moved elsewhere (`moves`, the whole move's map: a test now in another area) is reached by its path from the
    directory both shared."""
    delta = len(PurePosixPath(new).parts) - len(PurePosixPath(old).parts)
    unit = PurePosixPath(_unit(old))
    discovery = new.startswith(DISCOVERY + "/")
    lines = source.splitlines(keepends=True)
    edits, todo = [], []
    for c in file_chains(source):
        reached = PurePosixPath(old).parents[c.levels - 1] if c.levels <= len(PurePosixPath(old).parents) else None
        if reached is None or reached == unit or unit in reached.parents or delta == 0:
            continue  # inside the unit (a moved package keeps its inside), or nothing moved
        node = c.node
        if discovery and str(reached) == DISCOVERY:
            o = c.outer
            joined = (isinstance(o, ast.BinOp) and isinstance(o.op, ast.Div) and o.left is node
                      and isinstance(o.right, ast.Constant) and isinstance(o.right.value, str)
                      and "/" not in o.right.value)
            arg = node.args[0] if c.kind == "with_name" and node.args else o.right if joined else None
            if arg is not None:
                if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
                    todo.append(f"{new}:{node.lineno}: a computed name beside a discovery script: check its group")
                    continue
                beside = str(PurePosixPath(old).with_name(arg.value))
                # with the whole move's map, only a file it moved (not a payload whose name looks like one)
                moved = moves.get(beside) if moves is not None else place_discovery(beside)
                if arg.value == "__init__.py":
                    moved = beside
                if moved is None or PurePosixPath(moved) == PurePosixPath(new).with_name(arg.value):
                    continue  # moved into its group too, or a payload it keeps beside itself
                name = json.dumps(PurePosixPath(moved).relative_to(DISCOVERY).as_posix())
                if c.kind == "with_name":
                    f = node.func
                    edits.append((f.end_lineno, f.end_col_offset - len("with_name"), f.end_lineno, f.end_col_offset,
                                  f"parents[{delta}].joinpath"))
                else:
                    edits.append((node.end_lineno, node.end_col_offset, node.end_lineno, node.end_col_offset,
                                  ".parent" * delta))
                edits.append(_span(arg, name))
                continue
            todo.append(f"{new}:{node.lineno}: holds the discovery directory; a script joined to it is in a group")
        if c.kind == "parents":
            const = node.slice
            edits.append(_span(const, str(c.k + delta)))
        elif c.kind == "parent":
            edits.append((node.end_lineno, node.end_col_offset, node.end_lineno, node.end_col_offset,
                          ".parent" * delta))
        elif c.kind == "dirname":
            edits.append((node.lineno, node.col_offset, node.lineno, node.col_offset, "os.path.dirname(" * delta))
            edits.append((node.end_lineno, node.end_col_offset, node.end_lineno, node.end_col_offset, ")" * delta))
        elif c.kind == "with_name":
            arg = node.args[0] if node.args else None
            name = None
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                beside = str(PurePosixPath(old).with_name(arg.value))
                moved = (moves or {}).get(beside) or place_discovery(beside) or place_src(beside) or place_doc(beside)
                if moved is not None:
                    if PurePosixPath(moved).parent == PurePosixPath(new).parent:
                        continue  # the sibling moved alongside it
                    name = PurePosixPath(moved).relative_to(PurePosixPath(old).parent).as_posix()
            else:
                todo.append(f"{new}:{node.lineno}: .with_name(<computed>) of a moved file: check its sibling")
            f = node.func  # `.with_name(x)` -> `.parents[delta].joinpath(x)`: the same directory and precedence
            edits.append((f.end_lineno, f.end_col_offset - len("with_name"), f.end_lineno, f.end_col_offset,
                          f"parents[{delta}].joinpath"))
            if name is not None and name != arg.value:  # and to where that sibling is now
                edits.append(_span(arg, json.dumps(name)))
    return _apply(lines, edits), todo


def drop_unused(source: str, name: str, module: str) -> str:
    """`source` without `name` in its `from module import ...` once nothing else names it (an edit took its last
    use)."""
    tree = ast.parse(source)
    if any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(tree)):
        return source
    for node in tree.body:
        if not (isinstance(node, ast.ImportFrom) and node.module == module and not node.level):
            continue
        kept = [a for a in node.names if not (a.name == name and a.asname is None)]
        if len(kept) == len(node.names):
            continue
        names = ", ".join(a.name if a.asname is None else f"{a.name} as {a.asname}" for a in kept)
        lines = source.splitlines(keepends=True)
        line = f"from {module} import {names}\n" if kept else ""
        lines[node.lineno - 1:node.end_lineno] = [line]
        return "".join(lines)
    return source


_TOKEN = re.compile(r"(?<![\w./-])(?:src/casmi|scripts/discovery|tests|docs)/[A-Za-z0-9_./*-]*")


def relocate(token: str, moves: dict[str, str]) -> str | None:
    """Where the repository path (or glob) `token` points now, if it moved."""
    body = token.rstrip(".")
    tail = token[len(body):]
    if body in moves:
        return moves[body] + tail
    parts = body.split("/")
    if parts[:2] == ["src", "casmi"] and len(parts) >= 3:
        top = re.split(r"[.*]", parts[2], maxsplit=1)[0]
        if parts[2] in (top, f"{top}.py") and top in OWNER:
            return "/".join(["src", "casmi", OWNER[top], *parts[2:]]) + tail
        return None
    if "/".join(parts[:2]) == DISCOVERY and len(parts) == 3 and parts[2]:
        stem = re.split(r"[.*]", parts[2], maxsplit=1)[0]
        if (group := discovery_group(stem)) is None or "_" not in parts[2].split(".")[0].rstrip("*"):
            return None
        return f"{DISCOVERY}/{group}/{parts[2]}{tail}"
    return None


def relocate_text(text: str, moves: dict[str, str], bundle: bool = False) -> str:
    """`text` with each repository path in it pointing where its file is now. In a file that names files by their
    place in a staged bundle (`bundled`), only `src/casmi/...` is a repository path; a `scripts/discovery/...`
    there is a bundle's name for a script, kept as it is (the file reads its source through `source_path`)."""
    def sub(m: re.Match) -> str:
        token = m.group(0)
        if bundle and not token.startswith("src/casmi/"):
            return token
        return relocate(token, moves) or token

    def dotted(m: re.Match) -> str:  # a test module imported by package (`tests.test_x`), in its area now
        new = moves.get(f"tests/{m.group(1)}.py")
        return new.removesuffix(".py").replace("/", ".") if new else m.group(0)
    return _TEST_DOTTED.sub(dotted, _TOKEN.sub(sub, text))


_TEST_DOTTED = re.compile(r"(?<![\w.])tests\.(test_\w+)")


_LINK = re.compile(r"(\]\()([^)\s#]+)(#[^)\s]*)?(\))")


def relink(text: str, old: str, new: str, moves: dict[str, str]) -> str:
    """Markdown `text` moved from `old` to `new`, its relative links pointing where their targets are now."""
    def fix(m: re.Match) -> str:
        target = m.group(2)
        if re.match(r"[a-z]+:", target) or target.startswith("/"):
            return m.group(0)
        resolved = os.path.normpath(os.path.join(os.path.dirname(old), target))
        resolved = moves.get(resolved, resolved)
        rel = os.path.relpath(resolved, os.path.dirname(new) or ".")
        return m.group(1) + rel + (m.group(3) or "") + m.group(4) if rel != target else m.group(0)
    return _LINK.sub(fix, text)


def frozen(path: str) -> bool:
    return path.startswith(FROZEN) or PurePosixPath(path).suffix not in TEXT


def bundled(text: str) -> bool:
    """Whether a file names source files by their place inside a staged bundle (`"casmi/<module>"`): such a name
    is the bundle's layout, which must not change; the file reads its sources through `source_path`."""
    return re.search(r"[\"']casmi/[a-z0-9_]+", text) is not None


def source_path(name: str, root: Path = ROOT) -> Path:
    """The file, in the tree at `root`, of a source named as a bundle or pin names it: `casmi/<module>` (under
    src/), `scripts/discovery/<stem>` or another repository path, with or without `.py`, or a dotted module name.
    The name is read as given first, so a tree from before the move resolves too; else by where it moved. A name
    found nowhere returns its path as given, for the caller's read to fail on."""
    root = Path(root)
    dotted = "/" not in name and not name.endswith(".py")
    rel = name.replace(".", "/") if dotted else name
    rel = rel if rel.endswith(".py") else f"{rel}.py"
    base = root / "src" if rel.startswith("casmi/") else root
    if (base / rel).is_file():
        return base / rel
    module = rel.removesuffix(".py").replace("/", ".")
    if module.startswith("casmi.") and (found := _moved.module_file(module, root / "src")) is not None:
        return found
    for moved in (place_discovery(rel), place_test(rel, root) if (root / rel).exists() else None):
        if moved is not None and (root / moved).is_file():
            return root / moved
    return base / rel


GROUP_MAIN = '''"""Runs this group's `__init__.py`, formerly `{former}`, as the main module:
`python -m {package}` runs it as it ran before it became a package (`casmi.lab.layout`).

Its code runs in this module's namespace, so `__main__` holds its definitions (for pickles and `multiprocessing`)
and its relative imports resolve within its package."""

import importlib.util

_spec = importlib.util.find_spec(__package__)
__file__ = _spec.origin
exec(_spec.loader.get_code(__package__), globals())
'''


def group_mains(root: Path = ROOT) -> list[Path]:
    """Write a `__main__.py` for each discovery group whose `__init__.py` is a script (a former `<prefix>.py` with a
    main block) that has none: `python -m` cannot run a package's `__init__.py` itself. Returns those written."""
    written = []
    for init in sorted((root / DISCOVERY).glob("*/__init__.py")):
        main = init.with_name("__main__.py")
        if main.exists() or "__main__" not in {
            c.value for node in ast.parse(init.read_bytes()).body if isinstance(node, ast.If)
            for c in ast.walk(node.test) if isinstance(c, ast.Constant)
        }:
            continue
        group = init.parent.name
        package = f"{DISCOVERY}/{group}".replace("/", ".")
        main.write_text(GROUP_MAIN.format(package=package, former=f"{DISCOVERY}/{group}.py"))
        written.append(main)
    return written


def retarget(root: Path, moves: dict[str, str]) -> list[str]:
    """Point each tracked symlink to a moved file at its new place. The link itself stays (a kernel overlay's
    `casmi/forest.py` keeps the name its kernel imports). Returns the links changed."""
    changed = []
    for entry in git("ls-files", "-s", "-z", cwd=root).split("\0"):
        if not entry.startswith("120000 "):
            continue
        path = entry.split("\t", 1)[1]
        here = os.path.dirname(path)
        new = moves.get(os.path.normpath(os.path.join(here, os.readlink(root / path))))
        if new is not None:
            (root / path).unlink()
            (root / path).symlink_to(os.path.relpath(new, here))
            git("add", path, cwd=root)
            changed.append(path)
    return changed


def move(root: Path = ROOT, dry_run: bool = False) -> dict[str, str]:
    """Put every misplaced file where it belongs (`plan`), then edit what the move broke (see the module
    docstring). Repeatable: on a tree already in place it changes nothing."""
    moves = plan(root)
    if dry_run:
        return moves
    for layer, doc in LAYER_DOCS.items():
        init = root / "src/casmi" / layer / "__init__.py"
        if not init.exists():
            init.parent.mkdir(parents=True, exist_ok=True)
            init.write_text(f'"""{doc} See `casmi.lab.layout`."""\n')
            git("add", str(init.relative_to(root)), cwd=root)
    for old, new in moves.items():
        (root / new).parent.mkdir(parents=True, exist_ok=True)
        git("mv", old, new, cwd=root)
    for main in group_mains(root):
        git("add", str(main.relative_to(root)), cwd=root)
    retarget(root, moves)
    todo = []
    for old, new in moves.items():
        if new.endswith(".py"):
            src = (root / new).read_text()
            fixed, notes = fix_file_chains(src, old, new, moves)
            todo += notes
            if fixed != src:
                (root / new).write_text(fixed)
    reverse = {new: old for old, new in moves.items()}
    for path in tracked(root):
        if (frozen(path) and path not in reverse) or (root / path).is_symlink():
            continue
        f = root / path
        text = f.read_text(errors="surrogateescape")
        out = text
        if path.endswith(".md") and (path.startswith("docs/") or path in reverse):
            out = relink(out, reverse.get(path, path), path, moves)
        if not frozen(path):
            out = relocate_text(out, moves, bundle=bundled(text))
        if out != text:
            f.write_text(out, errors="surrogateescape")
    for note in todo:
        print("fix by hand:", note, file=sys.stderr)
    return moves


# --- the layer contract -----------------------------------------------------------------------------------------------

def imports(root: Path = ROOT, screen: Callable[[str, bytes], bool] | None = None) -> Iterator[tuple[str, str, int]]:
    """(importer, imported, line) for every import of a `casmi` module by a `casmi` module, at any depth,
    both named by their current names. `screen(importer, source)`, if given, skips the files it is false for
    unparsed: a cheap test that must hold for every file with an import of interest."""
    src = root / "src"
    for path in sorted((src / "casmi").rglob("*.py")):
        rel = path.relative_to(src).with_suffix("")
        name = ".".join(rel.parts[:-1] if rel.name == "__init__" else rel.parts)
        package = name if rel.name == "__init__" else name.rpartition(".")[0]
        source = path.read_bytes()
        if screen is not None and not screen(name, source):
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    up = package.split(".")[: len(package.split(".")) - node.level + 1]
                    base = ".".join([*up, *([base] if base else [])])
                targets = [f"{base}.{a.name}" for a in node.names] + [base]
            for t in targets:
                if t.startswith("casmi"):
                    yield name, _moved.canonical(t), node.lineno


def _above(layer: str) -> re.Pattern[bytes]:
    """Text in any import of a module above `layer`: its name (current or former, `casmi.models.x`, `casmi.x`),
    `from casmi import`, or a relative import climbing out of its layer."""
    names = [n for n, rank in RANK.items() if rank > RANK[layer]]
    names += [n for n, owner in OWNER.items() if RANK[owner] > RANK[layer]]
    alt = b"|".join(re.escape(n.encode()) for n in names)
    return re.compile(rb"\bcasmi\.(?:%s)\b|\bfrom\s+casmi\s+import\s+\(?[\s\w,]*?\b(?:%s)\b|\bfrom\s+\.\.\." % (alt, alt))


def violations(root: Path = ROOT) -> list[str]:
    """`importer -> imported` for each import that reaches above the importer's layer, one per pair of
    top-level packages (`casmi.core.data -> casmi.models.inverse`)."""
    above = {layer: _above(layer) for layer in RANK}

    def screen(name: str, source: bytes) -> bool:
        layer = layer_of(name)
        return layer is not None and above[layer].search(source) is not None

    out = set()
    for a, b, _ in imports(root, screen):
        la, lb = layer_of(a), layer_of(b)
        if la and lb and RANK[lb] > RANK[la]:
            out.add(f"{'.'.join(a.split('.')[:3])} -> {'.'.join(b.split('.')[:3])}")
    return sorted(out)


ALLOWED = ROOT / "src/casmi/lab/layout_allowed.json"  # the violations that predate the contract; it only shrinks


_IMPORT = re.compile(rb"(?:^|[;:])[ \t]*(?:from[ \t]+(\.?)[ \t]*(\w*)|import[ \t]+([\w., \t]+))", re.M)
_BESIDE = re.compile(rb"parents\[1\] / \"(\w+)\"")  # `Path(__file__).resolve().parents[1] / "<group>"`: a group beside


def strays(root: Path = ROOT) -> Iterator[str]:
    """Each discovery import of a script in another group by a path only the importer's group gives: `from .x
    import` (its package is its group) or a bare `import x` (run as a file, sys.path[0] is its group). Import such a
    script by package (`from ..<group> import x`, or `from scripts.discovery import x`, which its former name
    resolves from anywhere), or put its group on sys.path first (`Path(__file__).resolve().parents[1] / "<group>"`):
    a script run as a file then imports nothing it did not before."""
    base = root / DISCOVERY
    group_of: dict[str, str] = {}
    for path in base.glob("*/*.py"):
        group_of.setdefault(path.parent.name if path.name == "__init__.py" else path.stem, path.parent.name)

    def suspect(source: bytes, group: str) -> bool:  # an import statement that might be one: then parse
        for dot, module, names in _IMPORT.findall(source):
            heads = [module] if not names else [n.strip().split(b".")[0] for n in names.split(b",")]
            if dot and not module:
                return True  # `from . import ...`: its names may be on later lines
            if any(group_of.get(h.decode(), group) != group for h in heads if h):
                return True
        return False

    for path in sorted(base.glob("*/*.py")):
        group = path.parent.name
        source = path.read_bytes()
        if not suspect(source, group):
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        beside = {m.decode() for m in _BESIDE.findall(source)}  # groups this script puts on sys.path
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level in (0, 1) and (node.module or node.level):
                names = [node.module] if node.module else [a.name for a in node.names]
            else:
                continue
            for name in names:
                if group_of.get(name.split(".")[0], group) not in (group, *(beside if not getattr(node, "level", 0) else ())):
                    yield f"{path.relative_to(root)}:{node.lineno}: imports {name} of another group from its own"


def unlayered(root: Path = ROOT) -> list[str]:
    """What sits directly in src/casmi/ but in no layer: a module or package added there since `LAYERS` was written."""
    tops = set()
    for p in tracked(root):
        parts = p.split("/")
        if (parts[:2] == ["src", "casmi"] and len(parts) >= 3 and parts[2] not in SRC_KEEP
                and parts[2].removesuffix(".py") not in OWNER and (len(parts) > 3 or parts[2].endswith(".py"))):
            tops.add(parts[2])
    return sorted(tops)


def check(root: Path = ROOT) -> list[str]:
    """What is out of place, and each import against the layer contract not in `ALLOWED`."""
    errors = [f"misplaced: {old} -> {new}" for old, new in plan(root).items()]
    errors += [f"in no layer: src/casmi/{top} (move it into a layer's package, or name its layer in "
               f"casmi.lab.layout.LAYERS)" for top in unlayered(root)]
    allowed = set(json.loads(ALLOWED.read_text())) if ALLOWED.exists() else set()
    found = set(violations(root))
    errors += [f"layer contract: {v} (an import above its layer; see casmi.lab.layout)" for v in sorted(found - allowed)]
    errors += [f"layer contract: {v} is fixed: remove it from {ALLOWED.name}" for v in sorted(allowed - found)]
    errors += [f"discovery import: {e}" for e in strays(root)]
    for old, new in _moved.MOVED.items():
        if not (root / "src" / new.replace(".", "/")).exists() and not (root / "src" / f"{new.replace('.', '/')}.py").exists():
            errors.append(f"casmi._moved.MOVED: {old} -> {new}, which does not exist")
    return errors


# --- phase two: current names in code -------------------------------------------------------------------------------

_DOTTED = re.compile(r"(?<![\w.])(?:casmi|scripts\.discovery)(?:\.[A-Za-z_][A-Za-z0-9_]*)+")


def _canonical_dotted(m: re.Match) -> str:
    name = m.group(0)
    parts = name.split(".")
    for i in range(len(parts), 1, -1):  # the longest prefix that is a former module name (the rest is attributes)
        if (new := _moved.target(".".join(parts[:i]))) is not None:
            return ".".join((new, *parts[i:]))
    return name


def rewrite_imports(source: str) -> str:
    """`source` naming every moved module by its current name: dotted names anywhere (imports, `-m`, patch
    targets, docs), and each `from casmi import a, b` / `from scripts.discovery import a, b` split by where its
    names now live."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _DOTTED.sub(_canonical_dotted, source)
    lines = source.splitlines(keepends=True)
    edits = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in ("casmi", "scripts.discovery")):
            continue
        groups: dict[str, list[str]] = {}
        for a in node.names:
            current = _moved.target(f"{node.module}.{a.name}")
            parent, _, leaf = (current or f"{node.module}.{a.name}").rpartition(".")
            alias = a.asname if a.asname else (None if leaf == a.name else a.name)
            groups.setdefault(parent, []).append(f"{leaf} as {alias}" if alias else leaf)
        if list(groups) == [node.module]:
            continue
        indent = re.match(r"\s*", lines[node.lineno - 1]).group(0)
        stmt = "\n".join(f"{indent}from {parent} import {', '.join(names)}" for parent, names in groups.items())
        edits.append(_span(node, stmt.lstrip()))
    return _DOTTED.sub(_canonical_dotted, _apply(lines, edits))


def rewrite(root: Path = ROOT, paths: Iterable[str] | None = None) -> list[str]:
    """Rename former module names to current ones in every tracked text file outside `FROZEN`; the changed files."""
    changed = []
    for path in paths or tracked(root):
        if frozen(path) or path == "src/casmi/_moved.py":
            continue
        f = root / path
        text = f.read_text(errors="surrogateescape")
        out = rewrite_imports(text) if path.endswith(".py") else _DOTTED.sub(_canonical_dotted, text)
        if out != text:
            f.write_text(out, errors="surrogateescape")
            changed.append(path)
    return changed


REPIN = ROOT / "docs/history/layout-repin.json"
_SHA = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")


def _sha(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _pin(text: str, swap: dict[str, tuple[str, int, int]]) -> str:
    """`text` with each digest in `swap` (old digest -> new digest, old size, new size) replaced, and an old size
    pinned beside it (`bytes`/`size`, within a line either side of the digest) replaced by the new."""
    out = _SHA.sub(lambda m: swap[m.group(0)][0] if m.group(0) in swap else m.group(0), text)
    for new, size, now in {v for k, v in swap.items() if k in text}:
        if size == now:
            continue
        digest, key = re.escape(new), r"\b(?:bytes|size)\W{1,4}"
        out = re.sub(rf"({digest}[^\n]{{0,80}}?{key}){size}\b", rf"\g<1>{now}", out)
        out = re.sub(rf"({key}){size}\b(?=[^\n]{{0,80}}?{digest})", rf"\g<1>{now}", out)
    return out


def repin(base: str, root: Path = ROOT) -> list[dict]:
    """Point every sha256 pin of a file the layout edited at its current bytes, and write the ledger.

    A file moved with a path anchor (`Path(__file__).parents[2]`) or an import fixed has new bytes; a pin of its
    former bytes (a script checking the code it runs, a release closure) would refuse it. Each pin of a former
    digest, in a file not frozen, becomes the current one, and a byte size beside it the current size. Re-pinning
    edits the pinning file, whose own pins then follow, to a fixed point. Records and frozen kernels keep the
    digests of their day: the ledger (`docs/history/layout-repin.json`, path, former path, digests and sizes)
    translates them, and each entry's diff from `base` is the layout's edits alone."""
    ledger = {e["path"]: e for e in json.loads(REPIN.read_text())} if REPIN.exists() else {}
    status = git("diff", "-M", "--name-status", "-z", base, cwd=root).split("\0")
    former, i = {}, 0
    while i < len(status) - 1:
        code = status[i]
        if code.startswith(("R", "C")):
            former[status[i + 2]] = status[i + 1]
            i += 3
        else:
            if code == "M":
                former[status[i + 1]] = status[i + 1]
            i += 2
    old_of: dict[str, tuple[set[str], int]] = {}  # path -> (digests it had: at base, and earlier repins), base size
    for new, old in former.items():
        if not (root / new).is_file() or (root / new).is_symlink():
            continue
        was = subprocess.run(["git", "show", f"{base}:{old}"], cwd=root, capture_output=True).stdout
        if was == (root / new).read_bytes():
            continue
        seen = {_sha(was)} | ({ledger[new]["sha256"]} if new in ledger else set())
        old_of[new] = (seen, len(was))
    texts = [p for p in tracked(root) if not frozen(p) and p not in PINNED and not (root / p).is_symlink()]
    for _ in range(50):
        current = {p: _sha((root / p).read_bytes()) for p in old_of}
        swap = {d: p for p, (olds, _) in old_of.items() for d in olds if d != current[p]}
        if not swap:
            break
        changed = False
        for path in texts:
            f = root / path
            text = f.read_text(errors="surrogateescape")
            if not any(m in swap for m in _SHA.findall(text)):
                continue
            out = _pin(text, {d: (current[t], old_of[t][1], (root / t).stat().st_size) for d, t in swap.items()})
            if out != text:
                f.write_text(out, errors="surrogateescape")
                changed = True
                if path not in old_of:  # its own pins follow
                    was = subprocess.run(["git", "show", f"{base}:{former.get(path, path)}"], cwd=root,
                                         capture_output=True).stdout
                    old_of[path] = ({_sha(was), _sha(text.encode(errors="surrogateescape"))}, len(was))
                else:
                    old_of[path][0].add(_sha(text.encode(errors="surrogateescape")))
        if not changed:
            break
    for path in sorted(old_of):  # an entry keeps its first base, and the digests it had since in `earlier`
        data = (root / path).read_bytes()
        if (entry := ledger.get(path)) is not None:
            if entry["sha256"] != _sha(data):
                entry["earlier"] = [*entry.get("earlier", []), entry["sha256"]]
                entry.update(sha256=_sha(data), bytes=len(data))
            continue
        was = subprocess.run(["git", "show", f"{base}:{former.get(path, path)}"], cwd=root, capture_output=True).stdout
        ledger[path] = {"path": path, "former": former.get(path, path), "base_sha256": _sha(was),
                        "base_bytes": len(was), "sha256": _sha(data), "bytes": len(data)}
    entries = [ledger[p] for p in sorted(ledger)]
    REPIN.write_text(json.dumps(entries, indent=1) + "\n")
    return entries


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("move", help="put every misplaced file where it belongs")
    m.add_argument("--dry-run", action="store_true", help="list the moves only")
    sub.add_parser("check", help="placement and the layer contract")
    sub.add_parser("rewrite", help="rename former module names to current ones")
    sub.add_parser("violations", help="every import above its layer (the input to layout_allowed.json)")
    r = sub.add_parser("repin", help="point sha256 pins of edited files at their current bytes; write the ledger")
    r.add_argument("base", help="the revision the layout was applied to")
    args = ap.parse_args()
    if args.cmd == "move":
        moves = move(dry_run=args.dry_run)
        for old, new in moves.items():
            print(f"{old} -> {new}")
        print(f"{len(moves)} files", file=sys.stderr)
    elif args.cmd == "check":
        errors = check()
        print("\n".join(errors) or "ok")
        return 1 if errors else 0
    elif args.cmd == "rewrite":
        print("\n".join(rewrite()))
    elif args.cmd == "violations":
        print(json.dumps(violations(), indent=1))
    elif args.cmd == "repin":
        print(f"{len(repin(args.base))} files in {REPIN.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
