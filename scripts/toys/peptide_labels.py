"""Index structurally recognized peptide truths from cached corpus graphs."""

import argparse
import json
from pathlib import Path

import polars as pl
from peptide_grammar import composition_index, recognize, write_sequence

from casmi.eval.candidates import metric_keys
from casmi.molstore import MolStore
from casmi.usage import Scope, process


def run(data, out, extend_from=None):
    corpus = pl.read_parquet(
        data / "corpus/structures.parquet", columns=["mol_id", "key", "formula", "charge"]
    )
    possible = corpus.filter((pl.col("charge") == 0) & pl.col("formula").is_in(list(composition_index())))
    old = pl.read_parquet(extend_from / "labels.parquet") if extend_from else None
    if old is not None:
        possible = possible.join(old.select("mol_id"), on="mol_id", how="anti")
    graphs = MolStore(data / "molstore/corpus")
    labels = []
    for mid, key, formula, _ in possible.iter_rows():
        ends, bonds = graphs.bond_arrays(mid)
        seq = recognize(graphs.atoms(mid), ends, bonds[:, 0], skeleton=old is not None)
        if seq:
            labels.append((mid, key, formula, seq))
    frame = pl.DataFrame(
        labels,
        schema={"mol_id": pl.UInt32, "key": pl.String, "formula": pl.String, "sequence": pl.String},
        orient="row",
    )
    proposed = len(frame)
    if old is not None:
        spellings = {seq: write_sequence(seq) for seq in set(frame["sequence"])}
        verified = dict(metric_keys(list(spellings.values()), workers=1).iter_rows()) if spellings else {}
        frame = frame.filter(
            pl.Series(
                [verified[spellings[s]] == k for s, k in frame.select("sequence", "key").iter_rows()],
                dtype=pl.Boolean,
            )
        )
        frame = pl.concat([old, frame]).sort("mol_id")
    frame.write_parquet(out / "labels.parquet")
    return dict(
        formula_matches=len(possible),
        labels=len(frame),
        proposed=proposed,
        counts=frame["sequence"].str.len_chars().value_counts().to_dicts(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extend-from", type=Path)
    args = parser.parse_args()
    with Scope(whole=True) as scope:
        result = run(args.data, args.out, args.extend_from)
    result.update(scope=scope.report(), process=process())
    print(result)
    (args.out / "census.json").write_text(json.dumps(result, indent=2))
