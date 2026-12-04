"""Stage 2a CPU Prep: Build Same-Formula Near-Miss Isomer Pairs & Exact FindMCS Caches (Distilled + Real).

Runs strictly under `scripts/host/cpujob --mem 12G --threads 4 --name distill-s2-pairs`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/db/structures.parquet").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.distill.isomer_pairs import build_distill_isomer_pairs, build_real_isomer_pairs  # noqa: E402
from casmi.distill.store import DEFAULT_DISTILL_DIR  # noqa: E402
from casmi.writer.specgen import DEFAULT_WPACK  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build same-formula isomer pair & FindMCS caches for IsoRefine v1")
    p.add_argument("--which", choices=("both", "distill", "real"), default="both")
    p.add_argument("--distill-dir", type=Path, default=DATA_ROOT / DEFAULT_DISTILL_DIR)
    p.add_argument("--out-dir", type=Path, default=DATA_ROOT / "data/tmp/distill_20261203/isomer_pairs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-distill-mcs", type=int, default=120_000)
    p.add_argument("--max-real-mcs-owners", type=int, default=45_000)
    args = p.parse_args(argv)

    pack = WriterPack(DATA_ROOT / DEFAULT_WPACK)
    report: dict = {}
    with usage.Scope(whole=True) as scope:
        if args.which in ("both", "distill"):
            report["distill"] = build_distill_isomer_pairs(
                args.distill_dir,
                args.out_dir / "distill_pairs",
                DATA_ROOT,
                pack.vocab,
                workers=args.workers,
                max_mcs_pairs=args.max_distill_mcs,
            )
        if args.which in ("both", "real"):
            report["real"] = build_real_isomer_pairs(
                args.out_dir / "real_pairs",
                DATA_ROOT,
                workers=args.workers,
                max_mcs_owners=args.max_real_mcs_owners,
            )
    report["scope"] = scope.report()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "build_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[build_isomer_pairs] DONE", flush=True)


if __name__ == "__main__":
    main()
