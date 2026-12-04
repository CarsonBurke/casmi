"""CLI to build the strictly V4-clean per-atom MCS correctness dataset under `cpujob`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from casmi import usage
from casmi.plddt.mcs_data import build_v4_mcs_dataset


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build V4-clean per-atom MCS dataset for Atom-pLDDT")
    p.add_argument("--out-dir", type=Path, default=Path("data/tmp/atom_plddt_20261203/mcs_dataset"))
    p.add_argument("--target-pairs", type=int, default=36000)
    p.add_argument("--max-rivals-per-owner", type=int, default=2)
    p.add_argument("--tan-min", type=float, default=0.28)
    p.add_argument("--tan-max", type=float, default=0.90)
    p.add_argument("--min-frac-wrong", type=float, default=0.15)
    p.add_argument("--max-frac-wrong", type=float, default=0.85)
    p.add_argument("--timeout", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261203)
    args = p.parse_args(argv)

    with usage.Scope(whole=True) as scope:
        meta = build_v4_mcs_dataset(
            args.out_dir,
            target_pairs=args.target_pairs,
            max_rivals_per_owner=args.max_rivals_per_owner,
            tan_min=args.tan_min,
            tan_max=args.tan_max,
            min_frac_wrong=args.min_frac_wrong,
            max_frac_wrong=args.max_frac_wrong,
            timeout=args.timeout,
            workers=args.workers,
            seed=args.seed,
        )
    meta["scope"] = scope.report()
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
