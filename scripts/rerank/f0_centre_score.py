"""Use Astra's ledger reader with a parity-qualified frozen-f0 executor."""

import argparse
import functools
import os
import sys
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2].joinpath("data").resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["prepare-f", "gpu"])
    ap.add_argument("ledger", type=Path)
    ap.add_argument("--backend", choices=["compile", "dynamo-package", "fixed-lookup"], default="compile")
    args = ap.parse_args()
    os.environ["CASMI_PLACEBO_LEDGER_DIR"] = str(args.ledger.resolve())
    sys.path[:0] = [str(MAIN / ".worktrees" / worktree / "scripts/toys") for worktree in ("f0fast", "astra-toys")]

    import challenge_f0_score
    import challenge_placebo_score
    import polars as pl

    from casmi import usage

    mapping = pl.read_parquet(args.ledger / "fragments.parquet")
    if mapping["sid"].n_unique() != mapping.height:
        raise ValueError("a physical graph must have exactly one fragment row")
    challenge_placebo_score.fragment_rows = lambda _: dict(mapping.iter_rows())
    challenge_f0_score.gpu = functools.partial(
        challenge_f0_score.gpu, aot=False, dynamo=args.backend == "dynamo-package", optimized_loader=True,
        fixed_lookup=args.backend == "fixed-lookup")
    phase = challenge_placebo_score.prepare_f if args.phase == "prepare-f" else challenge_placebo_score.read_f
    with usage.Scope() as scope:
        spent = phase()
    report = {"phase": args.phase, "result": spent, "scope": scope.report()}
    challenge_f0_score.write_json(args.ledger / "scoring" / f"{args.phase}.json", report)


if __name__ == "__main__":
    main()
