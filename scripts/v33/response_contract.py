"""Issue or verify a Direct response arm. No grade, training, or deployment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.usage import Scope, process
from casmi.v34 import receipt

ROOT = Path("data/tmp")


def run(output: Path, arm: str, digest: str | None):
    with Scope() as scope:
        if digest is None:
            digest = receipt.issue(ROOT, output, arm)
        values = receipt.verify(ROOT, output, digest, arm)
    return dict(
        receipt=digest,
        arm=arm,
        comparisons=len(values),
        ties=int(np.count_nonzero(values == 0)),
        allow_promotion=False,
        usage=process(),
        scope=scope.report(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("issue", "verify"):
        command = commands.add_parser(action)
        command.add_argument("--arm", required=True, choices=receipt.ARMS)
        command.add_argument("output", type=Path)
        if action == "verify":
            command.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.arm, getattr(args, "sha256", None)), allow_nan=False))
