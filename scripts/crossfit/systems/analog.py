from __future__ import annotations

import importlib
import sys

from casmi.pipeline.crossfit import ROOT, panel

RUNNER = ROOT / "data/tmp/public_cal_20261212"
OUT = panel.RUNS / "analog"


def main() -> None:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(RUNNER))
    runner = importlib.import_module("run_starkhushi")
    runner.STAGED, runner.OUT_ROOT = panel.QUERIES, OUT
    sys.argv = [sys.argv[0], "--panel", str(panel.PANEL), *sys.argv[1:]]
    runner.main()


if __name__ == "__main__":
    main()
