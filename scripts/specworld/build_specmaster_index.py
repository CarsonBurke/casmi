"""Build the V4+H2-clean full-corpus isomer index for SpecMaster-Physics v1 (CPU-only via cpujob)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from casmi import usage
from casmi.specworld.specmaster_physics_data import build_full_corpus_isomer_index


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data/tmp/specmaster_physics_v1_20261205/index"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--hard-k", type=int, default=24)
    ap.add_argument("--max-scan-per-group", type=int, default=1024)
    args = ap.parse_args(argv)

    with usage.Scope() as sc:
        manifest = build_full_corpus_isomer_index(
            args.out_dir,
            data_root=args.data_root,
            hard_k=args.hard_k,
            max_scan_per_group=args.max_scan_per_group,
        )
    manifest["usage"] = sc.report() if hasattr(sc, "report") else sc.data if hasattr(sc, "data") else {}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("SPECMASTER INDEX BUILT:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
