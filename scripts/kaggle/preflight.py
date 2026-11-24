"""The CPU pre-flight a staged bundle passes before any upload or local end-to-end run. It runs under the Kaggle image's
packages: a venv from kaggle/image-requirements.txt (scripts/kaggle/kaggle_env.sh), with the assets' wheels on the
path, unpacked --no-deps as the kernel installs them. It checks five things:

- every staged dataset's receipts verify, by the kernel's own `verify`;
- every module the kernel can reach in each source tree imports. A tree's reach is the import closure of what the
  kernel launches from it: function-level imports count, since the serving code defers most of them. `fserve.load`'s
  `from casmi.one.ftrain import ...` reaches `casmi.optim` only from inside a function, so entry modules alone pass;
- the qualification's own `--preflight` resolves its manifest.
- each tree's interface smokes run: calls across modules that imports alone don't exercise (`SMOKES`). The e-m1
  overlay imported cleanly and failed every inverse batch on Kaggle after 69 min (casmi-w1-writer v6, 2026-11-22):
  its molgraph.py, staged from the live tree, no longer wrote the graph fields its frozen inverse/data.py collates.
- the bundle is what the kernel's push attaches (kernel-metadata.json's `dataset_sources`), and serves the torch dev
  measured: its runtime dataset (`casmi-torch.json`, `kaggle/build_assets.py --runtime`, required) pins uv.lock's torch
  closure. Its wheels are unpacked beside the
  assets', so the imports above run under the torch the kernel serves. The image's torch 2.10 against dev's 2.14
  passed every import and failed omni's compiled edge count in Inductor, on the GPU only (e2e 22746, 2026-11-22).

A failure here costs minutes of CPU. The same failure on Kaggle cost a 4 h T4 run: the S2o-nbL bundle's omni import,
torch 2.10's `torch.compile` has no `recompile_limit`, 2026-11-22. The GPU check after it is scripts/kaggle/local_e2e.sh.

The closure over-approximates: it includes imports in functions the run may never call. Read a failure there before
deciding it can't fire. Each tree's count of failing modules over all its casmi modules (`import_sweep.py`) is
printed too, as latent breakage off the reachable set.

usage: /home/marvin/Documents/repositories/casmi/scripts/host/cpujob --mem 6G --threads 4 --name kaggle-preflight -- uv run python scripts/kaggle/preflight.py \
           DATASET_DIR [DATASET_DIR ...]
    The staged directories the kernel mounts (assets, overlay, writer release, qualification). Exits non-zero on any
    failure.
"""

from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from packaging.utils import canonicalize_name

HERE = Path(__file__).resolve().parents[2]
REPO = Path("/home/marvin/Documents/repositories/casmi")
VENV = REPO / "data/kaggle_env/venv"
LOCK_FD = "KAGGLE_ENV_LOCK_FD"  # names, to kaggle_env.sh, the inherited descriptor on which its caller holds the venv
BUSY = 75  # exit status when the venv is held by another run (EX_TEMPFAIL): preflight.sh waits outside cpujob, retries
RUNTIMES = REPO / "data/kaggle_env/runtime"  # each runtime dataset's wheels unpacked once, by its receipts' digest
PACKAGES = ("casmi", "scripts")  # the trees' own top-level packages; everything else is the image's or a wheel's
# What the kernel launches from each tree (kaggle/writer/casmi_w1_writer.py `main`, the writer's w1.py, the overlay's
# submit.py for omni, t4_qualification.py's workers), as modules, plus files run with the tree on PYTHONPATH.
W1 = ("casmi.data.test_set",)  # plus every attached writer's w1.py, which runs on the W1 tree
OMNI = ("casmi.omni.serve",)
WRITER = ("casmi.aligned.serve",)  # plus its compile_cache.py
ARM = ("casmi.receipt", "casmi.usage", "casmi.cuda_graph", "casmi.device", "casmi.spectra",
       "casmi.forward.spectrum_subset")
ARMS = {"inverse": ("casmi.inverse.score", "scripts.bench.refit_inverse_scores"),
        "omni128": ("casmi.omni.evaluate",), "omni512": ("casmi.omni.evaluate",),
        "f0": ("casmi.molstore", "casmi.one.fread", "casmi.one.fserve")}
# Deferred imports read and found off every path the kernel runs, as (importer, enclosing function, imported): the
# closure doesn't follow them. Each is a function-level import, so the entry stops applying if the import moves; read
# the function's callers again when they change. A cut that no tree meets is reported, as a stale entry.
OFF_PATH = {
    ("casmi.structure.graph", "build", "casmi.e2s.isomers"): "builds the graph store; serving only reads it",
    ("casmi.aligned.score", "cands", "casmi.omni.evaluate"): "cands() spells the dev lists' tables; serving uses "
                                                             "Candidates, ListReader, plan and write_candidates",
    ("casmi.aligned.score", "cands", "casmi.e2s.evaluate"): "cands() spells the dev lists' tables; serving uses "
                                                            "Candidates, ListReader, plan and write_candidates",
    ("casmi.aligned.score", "run", "casmi.omni.evaluate"): "the aligned scoring CLI",
    ("casmi.aligned.score", "run", "casmi.e2s.evaluate"): "the aligned scoring CLI",
    ("casmi.aligned.reach", "run", "casmi.aligned.reads"): "reach's CLI; serving's _keyed calls reach.structures",
    ("scripts.bench.refit_inverse_scores", "prepare", "scripts.bench.incumbent_replay"):
        "the refit CLI's preparation; the qualification's inverse worker reads PackedBlocks only",
    ("scripts.bench.refit_reference", "features", "scripts.bench.incumbent_replay"):
        "the refit CLI's features; the inverse worker reads PackedBlocks and checked only",
    ("scripts.bench.refit_reference", "prepare_serving", "scripts.bench.incumbent_reference"):
        "the refit CLI's serving preparation; the inverse worker reads PackedBlocks and checked only",
    ("scripts.bench.incumbent_reference", "cpu_evidence", "casmi.submit"): "called by incumbent_replay's CLI only",
}
# Per tree kind, code run in the tree (CPU only) that crosses module boundaries the import probe can't test. A batch
# collate goes through inverse/data.py's layout and molgraph.py's reset_graphs, which must agree on the graph fields.
SMOKES = {
    "W1": {"inverse tower batch collates": "from casmi.inverse.score import tower_shape\n"
                                            "buf, dropped = tower_shape().collate(None, [], None)\n"
                                            "assert dropped == 0 and buf.numel() > 0"},
}
SITE: list[Path] = []  # the unpacked wheels on every probe's path, after the tree: the assets', then the runtime's
RUNTIME = "casmi-torch.json"  # the kernel's (kaggle/writer/casmi_w1_writer.py RUNTIME)
PROBE = r"""
import importlib, json, sys, traceback
failed = {}
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except BaseException as error:
        failed[name] = traceback.format_exception_only(error)[-1].strip()[:300]
import casmi
print(json.dumps({"casmi": casmi.__file__, "failed": failed}))
"""


class Tree:
    """A source tree the kernel runs: its import roots (the tree, then any others on its PYTHONPATH) and its seeds."""

    def __init__(self, label: str, roots: tuple[Path, ...], modules: tuple[str, ...], files: tuple[Path, ...] = (),
                 smokes: dict[str, str] | None = None):
        self.label, self.roots, self.modules, self.files = label, roots, modules, files
        self.smokes = smokes or {}

    def locate(self, name: str) -> Path | None:
        for root in self.roots:
            base = root.joinpath(*name.split("."))
            for path in (base / "__init__.py", base.with_suffix(".py")):
                if path.is_file():
                    return path
        return None

    def closure(self) -> list[str]:
        """Every module of the tree's own packages that the seeds import, at any depth, transitively, except through
        an `OFF_PATH` edge. `from casmi.x import y` adds `casmi.x.y` only if that file exists (else y is x's
        attribute); a module the tree lacks otherwise stays in, so the probe fails on it as the run would."""
        self.parent: dict[str, str] = {}  # first importer of each module (`module:function` if deferred), for `chain`
        self.cut: set[tuple[str, str, str]] = set()  # the OFF_PATH edges met
        seen: set[str] = set()
        pending = [(name, self.locate(name), "") for name in self.modules]
        pending += [(None, f, "") for f in self.files]
        while pending:
            name, path, parent = pending.pop(0)  # breadth first: each module's chain is a shortest one
            if name is not None:
                if name in seen:
                    continue
                seen.add(name)
                self.parent[name] = parent
            if path is None:
                continue
            package = name if path.name == "__init__.py" else (name or "").rpartition(".")[0]
            here = name or path.name
            for imported, attribute, scope in imports(ast.parse(path.read_text(), str(path)), package):
                if imported.split(".")[0] not in PACKAGES or imported in seen:
                    continue
                if (edge := (here, scope, imported)) in OFF_PATH:
                    self.cut.add(edge)
                    continue
                located = self.locate(imported)
                if located is not None or not attribute:
                    pending.append((imported, located, f"{here}:{scope}" if scope else here))
        return sorted(seen)

    def chain(self, name: str) -> str:
        """How the seeds reach `name`: a shortest import chain, seed first."""
        out = [name]
        while parent := self.parent.get(out[-1].partition(":")[0]):
            out.append(parent)
        return " <- ".join(out)


def imports(tree: ast.Module, package: str) -> set[tuple[str, bool, str]]:
    """(absolute module name, whether it may name an attribute rather than a module, the enclosing function's dotted
    name or "" at module level) of every import in `tree`: `import a.b` names a.b; `from a import b` names a, and a.b
    if b is a submodule rather than a's attribute."""
    out: set[tuple[str, bool, str]] = set()

    def visit(node: ast.AST, scope: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit(child, f"{scope}.{child.name}" if scope else child.name)
                continue
            if isinstance(child, ast.Import):
                out.update((alias.name, False, scope) for alias in child.names)
            elif isinstance(child, ast.ImportFrom):
                if child.level:
                    parts = package.split(".") if package else []
                    parts = parts[: len(parts) - (child.level - 1)]
                    base = ".".join([*parts, *([child.module] if child.module else [])])
                else:
                    base = child.module or ""
                out.add((base, False, scope))
                out.update((f"{base}.{alias.name}", True, scope) for alias in child.names if alias.name != "*")
            visit(child, scope)

    visit(tree, "")
    return {entry for entry in out if entry[0]}


def trees(datasets: list[Path]) -> list[Tree]:
    writers = [d for d in datasets if (d / "casmi-writer.json").is_file()]
    out = []
    for d in datasets:
        if (d / "casmi-overlay.json").is_file():
            out.append(Tree(f"{d.name}: W1", (d / "src",), W1, tuple(w / "w1.py" for w in writers), SMOKES["W1"]))
            if (d / "data/models/omni/src").is_dir():
                out.append(Tree(f"{d.name}: omni", (d / "data/models/omni/src",), OMNI))
        elif d in writers:
            compiler = d / "compile_cache.py"
            out.append(Tree(f"{d.name}: writer", (d / "src",), WRITER, (compiler,) if compiler.is_file() else ()))
        elif (manifest := d / "casmi-t4-qualification.json").is_file():
            for arm, fields in json.loads(manifest.read_text()).items():
                bench = (d / "bench",) if arm == "inverse" else ()
                out.append(Tree(f"{d.name}: {arm}", (d / fields["src"], *bench), ARM + ARMS[arm]))
    return out


def env(*paths: Path) -> dict:
    return {"PYTHONPATH": os.pathsep.join(map(str, (*paths, *SITE))), "PATH": "/usr/bin:/bin",
            "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "NUMBA_CACHE_DIR": str(SCRATCH / "numba"),
            "HOME": os.environ.get("HOME", "/tmp")}


def runtime_skew(python: str, runtime: Path | None) -> list[str]:
    """How the torch the bundle serves differs from uv.lock's, the one dev measured: the runtime dataset's pins
    against the lock's closure, and what the image's interpreter then imports (its own torch, or the runtime's
    unpacked beside the assets' wheels) against the runtime's pins. Empty when they all agree."""
    spec = importlib.util.spec_from_file_location("build_assets", HERE / "kaggle/build_assets.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    locked = {name: package["version"] for name, package in build.runtime_closure().items()}
    if runtime is None:  # the image's own torch: the rest of its closure is the image's business
        pinned, skew = {n: locked[n] for n in ("torch", "triton")}, []
    else:
        pinned = json.loads((runtime / RUNTIME).read_text())["packages"]
        skew = [f"{runtime.name} pins {n} {v}, uv.lock {locked.get(n)}" for n, v in sorted(pinned.items())
                if locked.get(n) != v]
        skew += [f"{runtime.name} lacks uv.lock's {n} {v}" for n, v in sorted(locked.items()) if n not in pinned]
    probe = "import importlib.metadata as m, json, sys; print(json.dumps({n: m.version(n) for n in sys.argv[1:]}))"
    served = json.loads(subprocess.run([python, "-c", probe, *sorted(pinned)], env=env(), check=True,
                                       capture_output=True, text=True).stdout)
    where = "the image" if runtime is None else f"the image with {runtime.name}"
    hint = "; attach the runtime (kaggle/build_assets.py --runtime)" if runtime is None else ""
    skew += [f"{where} serves {n} {served[n]}, uv.lock {v}{hint}" for n, v in sorted(pinned.items()) if served[n] != v]
    return skew


def mirror_python(lock: int, timeout: float | None = None) -> str:
    """The mirror venv's python, synced back to the image (`kaggle_env.sh`), under `hold_venv`'s `lock`: the script
    inherits the descriptor and is told its number (`LOCK_FD`), so its own flock is granted at once. Opening the lock
    afresh would block on this process's hold forever (a self-deadlock, 68f63c8c until 2a0ae5d9)."""
    return subprocess.run([HERE / "scripts/kaggle/kaggle_env.sh", VENV], check=True, stdout=subprocess.PIPE, text=True,
                          pass_fds=(lock,), env={**os.environ, LOCK_FD: str(lock)},
                          timeout=timeout).stdout.strip().splitlines()[-1]


@contextmanager
def hold_venv() -> Iterator[int]:
    """Hold the mirror venv for the whole check, as `local_e2e.sh` holds it for a run (the same `VENV.lock`): its
    `kaggle_env.sh` sync would otherwise undo, mid-run, the wheels and runtime a running e2e kernel installed into
    it, and a run's install would change the interpreter this checks under. Yields the lock's descriptor, which
    `mirror_python` passes down to `kaggle_env.sh`, as `local_e2e.sh` passes its fd 9.

    It never waits for the lock: under `cpujob` a wait would hold admitted memory while the pool queues behind it. A
    held venv exits `BUSY` at once, and `preflight.sh` waits for the lock outside the pool and tries again."""
    VENV.parent.mkdir(parents=True, exist_ok=True)
    with Path(f"{VENV}.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"preflight: {VENV} is in use by another run; exiting {BUSY} without waiting", file=sys.stderr,
                  flush=True)
            sys.exit(BUSY)
        yield lock.fileno()


def unpacked(python: str, runtime: Path, verify) -> Path:
    """`runtime`'s site directory (or its wheels, unpacked --no-deps), once per release: 2.9 GB of wheels take minutes to unpack, and every
    preflight of a bundle reads the same ones. Keyed by the digest of its receipts, which are checked first, so a
    restaged runtime unpacks anew and a damaged one is never cached. One unpack at a time across worktrees."""
    key = hashlib.sha256((runtime / "casmi-release.json").read_bytes()).hexdigest()[:16]
    target = RUNTIMES / key
    RUNTIMES.mkdir(parents=True, exist_ok=True)
    with (RUNTIMES / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.is_dir():
            verify(runtime, runtime.name)
            for stale in RUNTIMES.glob(".*-*"):  # an unpack killed midway
                shutil.rmtree(stale)
            manifest = json.loads((runtime / RUNTIME).read_text())
            with tempfile.TemporaryDirectory(prefix=f".{key}-", dir=RUNTIMES) as scratch:
                site = Path(scratch) / "site"
                if "site" in manifest:  # a site directory, tarred (build_assets.py --runtime), as the kernel unpacks it
                    site.mkdir()
                    subprocess.run(["tar", "-x", "-C", site, "-f", runtime / manifest["site"]], check=True)
                else:
                    wheels = [runtime / "wheels" / name for name in manifest["wheels"]]
                    subprocess.run([python, "-m", "pip", "install", "--no-index", "--no-deps", "-q", "--target",
                                    site, *wheels], check=True)
                site.rename(target)
    return target


def attached(datasets: list[Path]) -> list[str]:
    """How the staged datasets differ from what the writer kernel's push attaches (kernel-metadata.json's
    `dataset_sources`): the preflight checks the bundle the kernel will mount, or it checks nothing."""
    sources = set(json.loads((HERE / "kaggle/writer/kernel-metadata.json").read_text())["dataset_sources"])
    staged = {json.loads((d / "dataset-metadata.json").read_text())["id"]: d for d in datasets
              if (d / "dataset-metadata.json").is_file()}
    out = [f"{d.name} has no dataset-metadata.json" for d in datasets if not (d / "dataset-metadata.json").is_file()]
    out += [f"{staged[i].name} ({i}) is not in the kernel's dataset_sources" for i in sorted(set(staged) - sources)]
    out += [f"the kernel attaches {i}, which was not staged here" for i in sorted(sources - set(staged))]
    return out


def caches(datasets: list[Path]) -> set[Path]:
    return {p for d in datasets for p in d.rglob("__pycache__")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", type=Path)
    datasets = [d.resolve() for d in ap.parse_args().datasets]
    with hold_venv() as lock:
        check(datasets, lock)


def check(datasets: list[Path], lock: int) -> None:
    assets = next((d for d in datasets if (d / "casmi-assets.json").is_file()), None)
    if assets is None:
        sys.exit("pass the staged assets too: their wheels are what the kernel installs")
    runtime = next((d for d in datasets if (d / RUNTIME).is_file()), None)
    spec = importlib.util.spec_from_file_location("kernel", HERE / "kaggle/writer/casmi_w1_writer.py")
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    failed: list[str] = []

    def fail(what: str) -> None:
        failed.append(what)
        print(f"FAIL {what}", flush=True)

    for what in attached(datasets):
        fail(f"kernel-metadata.json: {what}")
    python = mirror_python(lock)
    # Beside the venv, not into it: the venv stays the bare image (kaggle_env.sh), as the e2e's kernel expects. The
    # runtime's after the assets', ahead of the venv's own on the path, as over the image. The kernel installs the
    # runtime second, so it would win a package both ship; here the assets' would, so none may be shared.
    wheels = sorted((assets / "wheels").glob("*.whl"))
    subprocess.run([python, "-m", "pip", "install", "--no-index", "--no-deps", "-q", "--target", SCRATCH / "wheels",
                    *wheels], check=True)
    SITE[:] = [SCRATCH / "wheels"]
    if runtime is None:
        fail("no torch runtime staged: the kernel requires casmi-torch (kaggle/build_assets.py --runtime)")
    else:
        pinned = json.loads((runtime / RUNTIME).read_text())["packages"]
        if shared := {canonicalize_name(w.name.split("-")[0]) for w in wheels} & set(pinned):
            fail(f"the assets' wheels and {runtime.name} both ship {sorted(shared)}")
        SITE.append(unpacked(python, runtime, kernel.verify))
    before = caches(datasets)
    for skew in (skews := runtime_skew(python, runtime)):
        fail(f"torch runtime: {skew}")
    if not skews:
        print(f"ok   torch runtime: serves uv.lock's torch ({'from ' + runtime.name if runtime else 'the image'})",
              flush=True)
    for d in datasets:
        try:
            kernel.verify(d, d.name)
            print(f"ok   {d.name}: receipts", flush=True)
        except (OSError, ValueError) as error:
            fail(f"{d.name}: receipts: {str(error)[:500]}")
    swept: set[Path] = set()
    met: set[tuple[str, str, str]] = set()
    for tree in trees(datasets):
        modules = tree.closure()
        run = subprocess.run([python, "-c", PROBE, *modules], cwd=tree.roots[0], env=env(*tree.roots),
                             capture_output=True, text=True)
        if run.returncode:
            fail(f"{tree.label}: probe did not run: {run.stderr.strip()[-500:]}")
            continue
        report = json.loads(run.stdout.strip().splitlines()[-1])
        for edge in sorted(tree.cut):
            print(f"     {tree.label}: not followed: {edge[0]}:{edge[1]} -> {edge[2]} ({OFF_PATH[edge]})", flush=True)
        met.update(tree.cut)
        if not Path(report["casmi"]).resolve().is_relative_to(tree.roots[0].resolve()):
            fail(f"{tree.label}: casmi imported from {report['casmi']}, not the tree")
        for module, error in report["failed"].items():
            fail(f"{tree.label}: import {module}: {error} (reached: {tree.chain(module)})")
        print(f"{'ok  ' if not report['failed'] else '    '} {tree.label}: {len(modules) - len(report['failed'])} of "
              f"{len(modules)} reachable modules import", flush=True)
        for what, code in tree.smokes.items():
            run = subprocess.run([python, "-c", code], cwd=tree.roots[0], env=env(*tree.roots), capture_output=True,
                                 text=True)
            if run.returncode:
                fail(f"{tree.label}: {what}: {run.stderr.strip()[-500:]}")
            else:
                print(f"ok   {tree.label}: {what}", flush=True)
        if (src := tree.roots[0]) not in swept:
            swept.add(src)
            sweep = subprocess.run([python, HERE / "scripts/kaggle/import_sweep.py", src], capture_output=True,
                                   text=True, env=env())
            try:
                total = json.loads(sweep.stdout)
                print(f"     {tree.label}: sweep: {len(total['failed'])} of all {total['modules']} modules fail",
                      flush=True)
            except (json.JSONDecodeError, KeyError):
                print(f"     {tree.label}: sweep did not run: {(sweep.stdout + sweep.stderr)[-300:]}", flush=True)
    for d in datasets:
        if (manifest := d / "casmi-t4-qualification.json").is_file():
            run = subprocess.run([python, d / "t4_qualification.py", "--spec", manifest, "--bench-src", d / "bench",
                                  "--preflight"], cwd=d, env=env(d), capture_output=True, text=True)
            if run.returncode:
                fail(f"{d.name}: qualification preflight: {run.stderr.strip()[-500:]}")
            else:
                print(f"ok   {d.name}: qualification preflight", flush=True)
    for edge in sorted(set(OFF_PATH) - met):
        print(f"     stale OFF_PATH entry, met by no tree: {edge}", flush=True)
    for cache in sorted(caches(datasets) - before):  # a byte of it fails the kernel's verify
        fail(f"wrote into a dataset: {cache}")
    print(json.dumps({"python": python, "failed": failed}, indent=1))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    (REPO / "data/tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="preflight-", dir=REPO / "data/tmp") as scratch:
        SCRATCH = Path(scratch)
        main()
