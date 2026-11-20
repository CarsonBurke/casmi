"""Use Astra's physical ledger with the checked-out step-4737 f0 model."""

import argparse
import functools
import json
import os
import sys
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[2]
MAIN = (CHECKOUT / "data").resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["prepare-f", "gpu"])
    ap.add_argument("ledger", type=Path)
    ap.add_argument("--backend", choices=["compile", "dynamo-package", "fixed-lookup"], default="compile",
                    help="package backends require parity-qualified archives for this checkout")
    args = ap.parse_args()
    os.environ["CASMI_PLACEBO_LEDGER_DIR"] = str(args.ledger.resolve())
    source = CHECKOUT / "src"
    sys.path[:0] = [str(source), str(CHECKOUT / "scripts/toys")]

    import challenge_f0_score as native
    import challenge_placebo_score
    import polars as pl

    from casmi import usage
    from casmi.one import fdata, forward, fread
    from casmi.receipt import write

    modules = {m.__name__: str(Path(m.__file__).resolve()) for m in (fdata, forward, fread)}
    if any(not Path(p).is_relative_to(source) for p in modules.values()):
        raise ValueError(f"expected the checked-out casmi.one modules: {modules}")
    checkpoint = json.loads((MAIN / "data/eval_lists/v1/f0_step4737/binding.json").read_text())["checkpoint_sha256"]
    if checkpoint != native.CHECKPOINT:
        raise ValueError("centred f0 requires the registered step-4737 checkpoint")
    mapping = pl.read_parquet(args.ledger / "fragments.parquet")
    if mapping["sid"].n_unique() != mapping.height:
        raise ValueError("a physical graph must have exactly one fragment row")
    challenge_placebo_score.fragment_rows = lambda _: dict(mapping.iter_rows())
    if args.phase == "prepare-f":
        phase = challenge_placebo_score.prepare_f
    else:
        native.gpu = functools.partial(
            native.gpu, aot=False, dynamo=args.backend == "dynamo-package", optimized_loader=True,
            fixed_lookup=args.backend == "fixed-lookup")
        phase = challenge_placebo_score.read_f
    with usage.Scope() as scope:
        spent = phase()
    report = {"phase": args.phase, "result": spent, "scope": scope.report(), "model_sources": modules}
    write(args.ledger / "scoring" / f"{args.phase}.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
