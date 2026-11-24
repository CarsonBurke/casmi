"""Merge parity of the inverse trainer: the first N steps' loss statistics of one config under two trees.

    # once, on the CPU: a worktree of the reference code (gitignored .worktrees/), its data linked like any worktree's
    python scripts/inverse_architecture/step_losses.py reference-tree --commit 6fdc0779
    # on the GPU (see parity_job.sh): the reference twice (its own run-to-run spread), then this tree
    CASMI_SRC=.worktrees/invfast-parity-6fdc0779/src python scripts/inverse_architecture/step_losses.py record \
        --config data/tmp/invfast/s1-a/config.json --out <dir>/ref.json
    python scripts/inverse_architecture/step_losses.py record --config ... --out <dir>/merged.json
    python scripts/inverse_architecture/step_losses.py compare <dir>/ref.json <dir>/merged.json --repeat <dir>/ref2.json

`record` runs `casmi.inverse.train.main` of whichever tree the interpreter imports casmi from (`CASMI_SRC` names the
reference's; scripts/host/casmi_tree.py) on the config, into a fresh run dir, and stops it after `--steps` steps (at
most 99: the step's statistics `totals` are zeroed every 100). After each step it keeps a device copy of
`ContrastiveStep.totals` (the loss function's statistics summed since the start, then the step count); the per-step
statistics are their differences, read back once at the end. Nothing in the step changes: the copies are queued after
it on the same stream.

`compare` passes when every step's statistics are bitwise equal. Otherwise, with `--repeat` (a second reference run),
it reports the reference's own spread and passes when the candidate is within `--spread-factor` times it (atomics
in a backward can make two runs of one code differ in the last bits; no code change should move them more).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]
INVFAST_PARITY = "6fdc0779"


class _Stop(Exception):
    pass


def tree_digest(src: Path) -> str:
    """sha256 over the inverse trainer's sources (the parts the first steps run), to name the code a record ran."""
    h = hashlib.sha256()
    for path in sorted([*(src / "casmi/inverse").glob("*.py"), src / "casmi/cuda_graph.py", src / "casmi/optim.py",
                        src / "casmi/training.py"]):
        if path.is_file():
            h.update(path.relative_to(src).as_posix().encode() + b"\0" + path.read_bytes())
    return h.hexdigest()


def record(config: Path, out: Path, steps: int, overrides: list[str]) -> None:
    import torch

    import casmi
    from casmi.inverse import train

    if not 0 < steps < 100:
        raise SystemExit("--steps must be in [1, 99]: the step's totals are zeroed every 100 steps")
    src = Path(casmi.__file__).resolve().parents[1]
    seen: list[torch.Tensor] = []
    call = train.ContrastiveStep.__call__

    def observed(self, buf):
        call(self, buf)
        seen.append(self.totals.clone())
        if len(seen) == steps:
            raise _Stop

    train.ContrastiveStep.__call__ = observed
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.stem}-run-", dir=out.parent) as run:
        try:
            train.main(["--config", str(config), "--set", f"run_dir={run}", "session_minutes=0", *overrides])
        except _Stop:
            pass
        else:
            raise SystemExit(f"the run ended before {steps} steps")
    totals = torch.stack(seen).cpu().double()
    per_step = torch.diff(totals, dim=0, prepend=torch.zeros_like(totals[:1]))
    out.write_text(json.dumps({
        "casmi": str(src), "code_sha256": tree_digest(src), "config": str(config), "overrides": overrides,
        "torch": torch.__version__, "device": torch.cuda.get_device_name(), "steps": steps,
        "stats": per_step.tolist(), "bits": [[v.hex() for v in row] for row in per_step.tolist()],
    }, indent=1) + "\n")
    print(f"recorded {steps} steps of {src} into {out}", flush=True)


def _stats(path: Path) -> tuple[dict, list[list[float]]]:
    value = json.loads(path.read_text())
    return value, [[float.fromhex(b) for b in row] for row in value["bits"]]


def _spread(a: list[list[float]], b: list[list[float]]) -> float:
    return max((abs(x - y) / max(abs(x), 1e-30) for ra, rb in zip(a, b, strict=True)
                for x, y in zip(ra, rb, strict=True)), default=0.0)


def compare(reference: Path, candidate: Path, repeat: Path | None, spread_factor: float) -> None:
    ref, a = _stats(reference)
    new, b = _stats(candidate)
    if (ref["steps"], ref["config"], ref["overrides"]) != (new["steps"], new["config"], new["overrides"]):
        raise SystemExit("the two records ran other configs or step counts")
    if ref["code_sha256"] == new["code_sha256"]:
        print("warning: both records ran the same trainer sources", flush=True)
    equal = sum(ra == rb for ra, rb in zip(a, b, strict=True))
    first = next((i for i, (ra, rb) in enumerate(zip(a, b, strict=True)) if ra != rb), None)
    print(f"{equal}/{len(a)} steps bitwise equal; first differing step {first}; "
          f"max relative difference {_spread(a, b):.3g}; step-1 loss {a[0][0]:.6f} vs {b[0][0]:.6f}", flush=True)
    if equal == len(a):
        print("PASS: bitwise equal", flush=True)
        return
    if repeat is None:
        raise SystemExit("FAIL: not bitwise equal, and no repeat of the reference to measure its own spread")
    _, c = _stats(repeat)
    noise = _spread(a, c)
    print(f"the reference's own run-to-run spread: {noise:.3g}", flush=True)
    if _spread(a, b) <= spread_factor * noise:
        print(f"PASS: within {spread_factor} times the reference's own spread", flush=True)
        return
    raise SystemExit(f"FAIL: the candidate differs by more than {spread_factor} times the reference's own spread")


def reference_tree(commit: str) -> None:
    """A detached worktree of `commit` under .worktrees/ (gitignored), with this checkout's data linked in."""
    common = Path(subprocess.check_output(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                          cwd=TREE, text=True).strip())
    repo = common.parent
    path = repo / ".worktrees" / f"invfast-parity-{commit[:8]}"
    if not path.exists():
        subprocess.run(["git", "worktree", "add", "--detach", str(path), commit], cwd=repo, check=True)
    if not (path / "data").exists():
        (path / "data").symlink_to(repo / "data", target_is_directory=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    if not head.startswith(subprocess.check_output(["git", "rev-parse", commit], cwd=repo, text=True).strip()):
        raise SystemExit(f"{path} is at {head}, not {commit}")
    print(path)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--steps", type=int, default=50)
    r.add_argument("--set", nargs="*", default=[], help="config overrides, as casmi.inverse.train's --set")
    c = sub.add_parser("compare")
    c.add_argument("reference", type=Path)
    c.add_argument("candidate", type=Path)
    c.add_argument("--repeat", type=Path, help="a second record of the reference: its own run-to-run spread")
    c.add_argument("--spread-factor", type=float, default=4.0)
    t = sub.add_parser("reference-tree")
    t.add_argument("--commit", default=INVFAST_PARITY)
    a = p.parse_args(argv)
    if a.cmd == "record":
        record(a.config.resolve(), a.out.resolve(), a.steps, a.set)
    elif a.cmd == "compare":
        compare(a.reference, a.candidate, a.repeat, a.spread_factor)
    else:
        reference_tree(a.commit)


if __name__ == "__main__":
    sys.exit(main())
