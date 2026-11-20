"""Attach acquisition conditions to a completed bank without rerunning analog search."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.analog_conditions import CONDITION_FIELDS, measure
from casmi.analogs import _published
from casmi.receipt import file_digest

ROOT = Path(__file__).resolve().parents[2] / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    bank = args.bank
    with usage.Scope() as scope:
        meta = ROOT / "library/spectra_store/meta.parquet"
        index, _ = _published(ROOT / "eval/analog_index")
        build = json.loads((bank / "build.json").read_text())
        if index["generation"] != build["index_generation"] or index["definition"]["inputs"]["meta.parquet"] != file_digest(meta):
            raise ValueError("the bank names a different library row set")
        donors = bank / "donors.parquet"
        alignments = pl.read_parquet(donors, columns=["query_row", "lib_row"])
        context = measure(alignments, meta, [ROOT / "corpus/spectra.parquet", ROOT / "library/spectra.parquet"])
        np.save(bank / "conditions.next.npy", context)
        (bank / "conditions.next.npy").replace(bank / "conditions.npy")
        report = {"donors": file_digest(donors), "fields": CONDITION_FIELDS, "rows": len(context),
                  "known_library": int(context[:, 0].sum()), "same_library": int(context[:, 1].sum()),
                  "same_instrument": int(context[:, 5].sum()), "comparable_ce": int(context[:, 8].sum())}
    report["scope"] = scope.report()
    (bank / "conditions.next.json").write_text(json.dumps(report, indent=2) + "\n")
    (bank / "conditions.next.json").replace(bank / "conditions.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
