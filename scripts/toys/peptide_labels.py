"""Index structurally recognized peptide truths from cached corpus graphs."""

import argparse
import json
from pathlib import Path

import polars as pl
from peptide_grammar import composition_index, recognize

from casmi.molstore import MolStore
from casmi.usage import Scope, process


def run(data, out):
    corpus = pl.read_parquet(
        data / "corpus/structures.parquet", columns=["mol_id", "key", "formula", "charge"]
    )
    possible = corpus.filter((pl.col("charge") == 0) & pl.col("formula").is_in(list(composition_index())))
    graphs = MolStore(data / "molstore/corpus")
    labels = []
    for mid, key, formula, _ in possible.iter_rows():
        ends, bonds = graphs.bond_arrays(mid)
        seq = recognize(graphs.atoms(mid), ends, bonds[:, 0])
        if seq:
            labels.append((mid, key, formula, seq))
    frame = pl.DataFrame(
        labels,
        schema={"mol_id": pl.UInt32, "key": pl.String, "formula": pl.String, "sequence": pl.String},
        orient="row",
    )
    frame.write_parquet(out / "labels.parquet")
    return dict(
        formula_matches=len(possible),
        labels=len(frame),
        counts=frame["sequence"].str.len_chars().value_counts().to_dicts(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with Scope(whole=True) as scope:
        result = run(args.data, args.out)
    result.update(scope=scope.report(), process=process())
    print(result)
    (args.out / "census.json").write_text(json.dumps(result, indent=2))
