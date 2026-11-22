"""Does a probe kernel's commit output equal the probe applied to the scored .510 lists?

A probe run writes only its cut lists, so before its public score is read, its commit output (the first molecules of
the visible test, `commit_queries`) is checked against `w1.probed` applied to the T4 run that scored .510
(`v4_out/submission.csv`). That run kept no table, so each answer's identity is its InChIKey's first block (as the
writer stage keys what it writes) and its catalogue flags are the database's and the corpus's for that key. The kernel
takes the flags from the ranking's rows instead, which hold every database structure in the mass window, so a
difference here is a T4 parity failure or an identity the two derive differently, and either stops the read.

    python scripts/kaggle/probe_parity.py --probe rows_not_pubchem --output DIR/submission.csv [--molecules 40]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import polars as pl

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
V4 = DATA / "tmp/insert_20261119/v4_out/submission.csv"
W1 = Path(__file__).resolve().parents[2] / "kaggle/writer/w1.py"


def ik14(smiles: str) -> str | None:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToInchiKey(mol)[:14] or None


def lists(path: Path, order: dict[str, int]) -> pl.DataFrame:
    sub = pl.read_csv(path).filter(pl.col("molecule_id").is_in(list(order)))
    return sub.select(qid=pl.col("molecule_id").replace_strict(order, return_dtype=pl.Int64),
                      smiles=pl.col("smiles").fill_null("").str.split(";")).sort("qid")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--probe", required=True)
    ap.add_argument("--output", type=Path, required=True, help="the probe kernel's commit submission.csv")
    ap.add_argument("--molecules", type=int, default=40)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("w1", W1)
    w1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w1)

    every = sorted(pl.read_csv(V4)["molecule_id"].unique().to_list())
    qid_of = {m: i for i, m in enumerate(every)}  # the converted test's numbering: molecules in sorted order
    order = {m: qid_of[m] for m in every[:args.molecules]}
    v4, probe = lists(V4, order), lists(args.output, order)
    table = v4.explode("smiles").unique().with_columns(
        ik14=pl.col("smiles").map_elements(ik14, return_dtype=pl.String))
    if table["ik14"].null_count():
        raise ValueError("an answer of the scored run does not parse")
    ik = table["ik14"].unique()
    db = (pl.scan_parquet(DATA / "db/structures.parquet").select("ik14", "in_pubchem", "in_coconut", "in_lotus")
          .filter(pl.col("ik14").is_in(ik.implode())).group_by("ik14").agg(pl.all().any()).collect())
    library = (pl.scan_parquet(DATA / "corpus/structures.parquet").select("train_ik14s")
               .explode("train_ik14s", empty_as_null=False)
               .filter(pl.col("train_ik14s").is_in(ik.implode())).select(ik14="train_ik14s").unique()
               .with_columns(in_library=pl.lit(True)).collect())
    cands = (table.select("qid", "ik14").unique().join(db, on="ik14", how="left").join(library, on="ik14", how="left")
             .with_columns(pl.col("in_pubchem", "in_coconut", "in_lotus", "in_library").fill_null(False)))
    expected = w1.probed(v4, table, cands, args.probe).sort("qid")

    def differing(a: pl.DataFrame, b: pl.DataFrame) -> list[int]:
        j = a.join(b, on="qid", how="full", suffix="_b", coalesce=True)
        return j.filter(pl.col("smiles").ne_missing(pl.col("smiles_b")))["qid"].to_list()

    report = {"probe": args.probe, "molecules": len(order), "probe_rows": probe.height,
              "probe_vs_expected_differing": differing(probe, expected),
              "answers": int(expected["smiles"].list.len().sum()),
              "placeholders": int(expected.explode("smiles")["smiles"].is_in(list(w1.PLACEHOLDERS)).sum())}
    print(json.dumps(report, indent=1))
    sys.exit(0 if probe.height == len(order) and not report["probe_vs_expected_differing"] else 1)


if __name__ == "__main__":
    main()
