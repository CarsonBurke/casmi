"""Run the writer kernel in two processes, its setup before the GPU lease and its stages under it (`local_e2e.sh`).

    e2e_phase.py check KERNEL         prints "phased" if KERNEL can be split here, else "whole"
    e2e_phase.py setup KERNEL STATE   the kernel's `_setup` on the mount lane, its state pickled to STATE
    e2e_phase.py serve KERNEL STATE   the kernel's `_serve` from STATE, on the kernel's clock
    e2e_phase.py whole KERNEL         the kernel as one process, as Kaggle runs it

Why: a local e2e held its GPU lease for the whole kernel. For 24311 (B+C+X4 run 1) that was 437 s at 9% SM busy,
with the setup's 16 s of copies, wheel installs and runtime unpacking before any stage ran (its one touch of the card is
the runtime report's, a child interpreter's, about a second). The kernel's
`main` is `_setup` on the lane, then `_serve(*setup)`. The only in-process state `_serve` reads from `_setup` is
the returned tuple, the lane's spans and strays, and `START`, the kernel's clock. Everything else `_setup` does lands
on disk under the venv and the tree, which both phases share. So `setup` runs as a CPU job and `serve` as the GPU
job, and the output is the same. The parity gate is `e2e_rank_parity.py` on a DUMP=1 run.

What the kernel sees as a single run, it still sees:
- `serve` sets `START` to its own start less the setup's seconds, so stamps, and the qualification's budget
  (`LIMIT_S` from `START`), run on the kernel's clock with the queue wait between the phases left out;
- the lane's spans and strays carry over, so the mount-lane line still reports the setup;
- the audit hook that records stray mount reads is installed in both processes;
- `sys.path` is the setup's, which a direct run keeps throughout: the setup writes the runtime's `.pth` into the venv,
  so the serve interpreter would otherwise start with the runtime's site directory on its own path (its stages'
  interpreters have it either way). Modules a `.pth` imports at the serve interpreter's start stay imported; none
  that the kernel's process uses (the runtime's `setuptools` `_distutils_hack` only).
The phase timings sum to what Kaggle's single process takes, apart from one interpreter start and the kernel's
module import, under 0.1 s.

The kernel is imported from its own file, with its directory first on `sys.path` as a direct run has it. A kernel
whose `main` is not that two-step body (`MAIN`) is never split: `check` says "whole" and `local_e2e.sh` runs it as one
process under the lease. The kernel runs on the last 4 CPUs it may use (or CPUS, taskset's list syntax), as Kaggle's
4 vCPUs. Stdlib only, under the kernel's interpreter.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import os
import pickle
import sys
import time
from pathlib import Path
from types import ModuleType

# The kernel's `main`, the only body this splits. Its docstring and comments aside, any other body runs whole.
MAIN = '''
def main() -> None:
    sys.addaudithook(LANE.audit)
    with LANE.held("setup"):
        setup = _setup()
    _serve(*setup)
'''
WORKERS = 4  # Kaggle's vCPUs


def body(source: str) -> str:
    """A function's AST without its docstring, which is what is compared."""
    fn = ast.parse(source).body[0]
    stmts = fn.body[1:] if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(
        getattr(fn.body[0], "value", None), ast.Constant) and isinstance(fn.body[0].value.value, str) else fn.body
    return ast.dump(ast.Module(body=stmts, type_ignores=[]))


def load(kernel: Path) -> ModuleType:
    """The kernel as a module, from its own file, as `python KERNEL` would see its imports."""
    sys.path[0] = str(kernel.resolve().parent)
    spec = importlib.util.spec_from_file_location("casmi_kernel", kernel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def splittable(module: ModuleType) -> bool:
    try:
        source = inspect.getsource(module.main)
    except (AttributeError, OSError, TypeError):
        return False
    return (body(source) == body(MAIN) and all(hasattr(module, n) for n in ("_setup", "_serve", "LANE", "START"))
            and all(hasattr(module.LANE, a) for a in ("spans", "strays", "audit", "held")))


def cpus(spec: str | None, allowed: set[int]) -> set[int]:
    """taskset's list syntax (`2-3,14-15`), else the last `WORKERS` CPUs of `allowed`."""
    if not spec:
        return set(sorted(allowed)[-WORKERS:])
    out: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out |= set(range(int(lo), int(hi or lo) + 1))
    return out


def pin() -> None:
    """The kernel's CPUs; CPUS is this script's, so the kernel and its stages never see it."""
    os.sched_setaffinity(0, cpus(os.environ.pop("CPUS", None), os.sched_getaffinity(0)))


def setup(module: ModuleType, state: Path) -> None:
    sys.addaudithook(module.LANE.audit)
    with module.LANE.held("setup"):
        result = module._setup()
    tmp = state.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps({"setup": result, "spans": module.LANE.spans, "strays": module.LANE.strays,
                                  "elapsed": time.monotonic() - module.START, "sys_path": sys.path,
                                  "ended": time.time()}))
    tmp.replace(state)


def serve(module: ModuleType, state: Path) -> None:
    saved = pickle.loads(state.read_bytes())
    sys.path[:] = saved["sys_path"]
    module.START = time.monotonic() - saved["elapsed"]  # the kernel's clock, less the wait between the phases
    module.LANE.spans[:0] = saved["spans"]  # only their durations are reported
    module.LANE.strays[:0] = saved["strays"]
    sys.addaudithook(module.LANE.audit)
    # The queue wait is off the kernel's clock but not off the host: what the setup wrote (9 GB of bundles, the torch
    # runtime) may have left the page cache by now, which Kaggle's single process never sees.
    module.stamp(f"e2e: setup ran {saved['elapsed']:.0f} s in its own process, then waited "
                 f"{time.time() - saved['ended']:.0f} s for the GPU lease (off this clock)")
    module._serve(*saved["setup"])


def main(argv: list[str]) -> None:
    if len(argv) != {"check": 2, "whole": 2, "setup": 3, "serve": 3}.get(argv[0] if argv else "", -1):
        raise SystemExit(__doc__)
    mode, kernel = argv[0], Path(argv[1])
    if mode == "whole":  # exactly `python KERNEL`, pinned
        pin()
        os.execv(sys.executable, [sys.executable, str(kernel)])
    sys.argv = [str(kernel)]
    module = load(kernel)
    if mode == "check":
        print("phased" if splittable(module) else "whole")
        return
    if not splittable(module):
        raise SystemExit(f"e2e_phase: {kernel}'s main is not the two-step body this splits; run it whole")
    pin()
    (setup if mode == "setup" else serve)(module, Path(argv[2]))


if __name__ == "__main__":
    main(sys.argv[1:])
