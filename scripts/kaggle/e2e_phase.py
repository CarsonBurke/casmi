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

MAIN = '''
def main() -> None:
    sys.addaudithook(LANE.audit)
    with LANE.held("setup"):
        setup = _setup()
    _serve(*setup)
'''
WORKERS = 4


def body(source: str) -> str:
    fn = ast.parse(source).body[0]
    stmts = fn.body[1:] if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(
        getattr(fn.body[0], "value", None), ast.Constant) and isinstance(fn.body[0].value.value, str) else fn.body
    return ast.dump(ast.Module(body=stmts, type_ignores=[]))


def load(kernel: Path) -> ModuleType:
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
    if not spec:
        return set(sorted(allowed)[-WORKERS:])
    out: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out |= set(range(int(lo), int(hi or lo) + 1))
    return out


def pin() -> None:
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
    module.START = time.monotonic() - saved["elapsed"]
    module.LANE.spans[:0] = saved["spans"]
    module.LANE.strays[:0] = saved["strays"]
    sys.addaudithook(module.LANE.audit)
    module.stamp(f"e2e: setup ran {saved['elapsed']:.0f} s in its own process, then waited "
                 f"{time.time() - saved['ended']:.0f} s for the GPU lease (off this clock)")
    module._serve(*saved["setup"])


def main(argv: list[str]) -> None:
    if len(argv) != {"check": 2, "whole": 2, "setup": 3, "serve": 3}.get(argv[0] if argv else "", -1):
        raise SystemExit("usage: e2e_phase.py check KERNEL | whole KERNEL | setup KERNEL STATE | serve KERNEL STATE")
    mode, kernel = argv[0], Path(argv[1])
    if mode == "whole":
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
