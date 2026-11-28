"""Precompute derived molecular geometry for the signed joint candidate cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from casmi import compile_cache, usage
from casmi.specworld import SpecWorldConfig, SpecWorldV4Dataset, check_unsealed
from casmi.specworld.resident_molecules import build_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rivals", type=int, default=15)
    parser.add_argument("--wl-radii", type=int, default=SpecWorldConfig().wl_radii)
    args = parser.parse_args()
    with usage.Scope() as scope:
        dataset = SpecWorldV4Dataset()
        store = dataset.mol_collator.stores[0]
        rows = dataset.selected_molecules(args.rivals)
        build_geometry(check_unsealed(args.out), store, rows, args.wl_radii, min(8, compile_cache.grant()))
        print(json.dumps({"molecule_rows": len(rows), "rivals": args.rivals, "scope": scope.report()}), flush=True)


if __name__ == "__main__":
    main()
