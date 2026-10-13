"""Run correctness and both production profiles under one mlq lease.

This avoids queue admission gaps between short correctness jobs and their
dependent profiles. Each profile runs in a fresh process and CUDA allocator.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    snapshot = root / "data/tmp/fcp/feasibility_snapshot"
    for relative in ("src/casmi/forward/model.py", "src/casmi/forward/pooling.py"):
        if hashlib.sha256((root / relative).read_bytes()).digest() != hashlib.sha256((snapshot / relative).read_bytes()).digest():
            raise RuntimeError(f"profile snapshot differs from tested source: {relative}")
    env = os.environ | {"PYTHONPATH": str(snapshot / "src")}
    subprocess.run([sys.executable, "-m", "pytest", "tests/test_forward_pooling.py", "-q", "-s", "--tb=short"],
                   cwd=root, env=env, check=True)
    for arm in ("control", "query"):
        subprocess.run([sys.executable, "benchmark_forward_model.py", "--arm", arm, "--mode", "train",
                        "--ranking-manifest", str(root / "data/tmp/fcp/protocol.json"),
                        "--out", str(root / f"data/tmp/fcp/profile_model_{arm}.json")],
                       cwd=snapshot, env=env, check=True)


if __name__ == "__main__":
    main()
