"""Account for every incumbent GPU lease before admitting another slice."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from casmi.cache import locked
from casmi.receipt import write

APPROVED_SECONDS = 180 * 60
SLICE_SECONDS = 15 * 60
TERMINAL = {"succeeded", "failed", "cancelled", "lost"}


def leases(ledger: dict, stage: str) -> tuple[int, int]:
    used_ms = reserved_ms = 0
    for row in ledger["jobs"]:
        status = json.loads(subprocess.check_output(["mlq", "show", str(row["job"]), "--json"]))
        for attempt in status["attempts"]:
            end = attempt.get("finishedAt")
            if end is not None:
                used_ms += end - attempt["createdAt"]
        if status["state"] not in TERMINAL:
            if row["stage"] == stage:
                raise RuntimeError(f"incumbent lease {row['job']} for {stage} is still {status['state']}")
            reserved_ms += max(status["timeLimitMs"], row["limit"] * 1000)
    return used_ms, reserved_ms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("submit", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 0 < args.limit <= SLICE_SECONDS or args.submit[:1] != ["--"]:
        parser.error("a capped GPU stage must use 1–900 seconds and a submit command after --")
    if not any(a == "--memory" or a.startswith("--memory=") for a in args.submit):
        parser.error("the submit options must declare --memory (the measured peak plus 25%): mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission")
    with locked(args.ledger.with_suffix(".lock")):
        ledger = json.loads(args.ledger.read_text()) if args.ledger.exists() else {"jobs": []}
        used, outstanding = leases(ledger, args.name)
        if used + outstanding + (args.limit + 5) * 1000 > APPROVED_SECONDS * 1000:
            raise ValueError("the approved incumbent replay budget cannot cover this slice")
        out = subprocess.check_output(
            ["mlq", "submit", "--idempotency-key", f"bench-incumbent-{args.name}-{len(ledger['jobs'])}",
             "--name", args.name, "--time-limit", f"{args.limit}s", *args.submit[1:]],
            text=True,
        )
        match = re.search(r"submitted job (\d+)", out)
        if match is None:
            raise RuntimeError(f"cannot bind mlq submit receipt: {out!r}")
        ledger["jobs"].append({"job": int(match[1]), "stage": args.name, "limit": args.limit})
        write(args.ledger, ledger)
    print(out, end="")


if __name__ == "__main__":
    main()
