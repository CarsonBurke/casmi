"""Check the writer entry point's probes (`kaggle/writer/w1.py` PROBES) on real issued lists before any submission.

1. Eval: the exact .510 lists of the 2,749 archived eval queries (Astra's roster, old_rank <= 25), with each answer's
   catalogue flags from the eval's own candidate rows (its catalogue has the C3 truths deleted, which is what makes
   them absent there). For each row mask, per query: probe RR against rr510 x [the truth has the property]; a
   complement pair against rr510; top1 against [rr510 == 1]. Every mismatch is counted and kept.
2. Visible: the insert release's issued lists on the 400 visible molecules (a local dry run that kept its stage
   table beside its submission; v4's T4 run kept no table), flags from the
   database itself (`data/db/structures.parquet` in_pubchem; library by the corpus' training ik14s), scored against
   the rehearsal truths (`rehearsal_score.py`). The same identities, plus each placeholder through the submission
   checker and the scorer.

    python scripts/kaggle/probe_checks.py [--out DIR]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import metric_key, scorer_key

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
ROSTER = DATA / "tmp/toys_20261119/astra/challenge_native_sim/binding"
# A local dry run of the insert release on the visible test that kept its stage table beside its submission (the T4
# run, v4, kept neither table nor ranking).
DRY = DATA / "tmp/aligned_20261116/submit/dry_casmi-writer-c2-insert"
REHEARSAL = DATA / "tmp/kaggle_20261120/rehearsal/truths.parquet"
OVERLAY = DATA / "kaggle/casmi-overlay-v10-guided"
W1 = Path(__file__).resolve().parents[2] / "kaggle/writer/w1.py"
ROW_MASKS = ("rows_pubchem", "rows_not_pubchem", "rows_library", "rows_not_library")


def entry_point():
    spec = importlib.util.spec_from_file_location("writer_entry", W1)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reciprocal_ranks(lists: pl.DataFrame, keys: dict[str, str | None], truth: pl.DataFrame) -> pl.DataFrame:
    """qid -> RR of each list (qid, smiles list) against truth (qid, truth_key), keys by smiles."""
    out = []
    truths = dict(truth.select("qid", "truth_key").iter_rows())
    for qid, smiles in lists.select("qid", "smiles").iter_rows():
        t = truths.get(qid)
        rank = next((i for i, s in enumerate(smiles or [], 1) if t is not None and keys.get(s) == t), None)
        out.append((qid, 1 / rank if rank else 0.0))
    return pl.DataFrame(out, schema={"qid": lists.schema["qid"], "rr": pl.Float64}, orient="row")


def identities(w1, chosen, table, cands, truth, keys, flag_of_truth) -> dict:
    """Run every probe on `chosen` and compare each with what it should read; `flag_of_truth` maps a property column
    to a per-qid frame (qid, has) of the truth's own flag."""
    base = reciprocal_ranks(chosen, keys, truth).rename({"rr": "rr_base"})
    report, frames = {}, {}
    for probe in (*ROW_MASKS, "top1"):
        rr = reciprocal_ranks(w1.probed(chosen, table, cands, probe), keys, truth).rename({"rr": probe})
        frames[probe] = rr
    df = base
    for probe, rr in frames.items():
        df = df.join(rr, on="qid", validate="1:1")
    for column, (having, lacking) in {"in_pubchem": ("rows_pubchem", "rows_not_pubchem"),
                                      "in_library": ("rows_library", "rows_not_library")}.items():
        f = flag_of_truth(column)
        d = df.join(f, on="qid", how="left").with_columns(pl.col("has").fill_null(False))
        expect_having = pl.when(pl.col("has")).then("rr_base").otherwise(0.0)
        expect_lacking = pl.when(pl.col("has")).then(0.0).otherwise("rr_base")
        report[column] = {
            "queries": d.height,
            "credit_base": d["rr_base"].mean(),
            f"credit_{having}": d[having].mean(),
            f"credit_{lacking}": d[lacking].mean(),
            "pair_sum_mismatches": int(((d[having] + d[lacking] - d["rr_base"]).abs() > 1e-12).sum()),
            f"{having}_vs_truth_flag_mismatches": int(d.select((pl.col(having) - expect_having).abs() > 1e-12).sum().item()),
            f"{lacking}_vs_truth_flag_mismatches": int(d.select((pl.col(lacking) - expect_lacking).abs() > 1e-12).sum().item()),
            "mismatch_qids": d.filter((pl.col(having) - expect_having).abs() > 1e-12)["qid"].to_list()[:50],
            "truth_share_with_flag": d["has"].mean(),
        }
    report["top1"] = {"credit": df["top1"].mean(),
                      "mismatches_vs_hit1": int(((df["top1"] - (df["rr_base"] == 1).cast(pl.Float64)).abs() > 1e-12).sum())}
    return report, df


def check_eval(w1) -> tuple[dict, pl.DataFrame]:
    roster = pl.read_parquet(ROSTER / "roster_base.parquet",
                             columns=["qid", "metric_key", "ik14", "source", "old_rank", "is_true"])
    rows = pl.read_parquet(DATA / "eval_lists/v1/rows.parquet",
                           columns=["qid", "source", "ik14", "metric_key", "issued_smiles", "in_pubchem", "in_library",
                                    "in_coconut", "in_lotus"])
    issued = (roster.filter(pl.col("old_rank") <= 25)
              .join(rows.select("qid", "source", "ik14", "metric_key", "issued_smiles"),
                    on=["qid", "source", "ik14", "metric_key"], how="left", validate="1:1"))
    assert issued["issued_smiles"].null_count() == 0
    chosen = (issued.sort("qid", "old_rank").group_by("qid", maintain_order=True)
              .agg(smiles=pl.col("issued_smiles")))
    table = issued.select("qid", "ik14", smiles="issued_smiles")
    assert table.select(pl.struct("qid", "smiles").is_duplicated().sum()).item() == 0
    flags = ("in_pubchem", "in_library", "in_coconut", "in_lotus")
    cands = (rows.filter(pl.col("source") == "listed").select("qid", "ik14", *flags)
             .with_columns(pl.col(*flags).fill_null(False)).unique(["qid", "ik14"]))
    queries = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet", columns=["qid", "key"])
    truth = queries.select("qid", truth_key="key")
    keys = dict(issued.select("issued_smiles", "metric_key").unique("issued_smiles").iter_rows())
    keys |= {s: metric_key(s) for s in w1.PLACEHOLDERS}
    # The truth's own flag: its candidate row's, through any of the query's rows whose identity is the truth's key.
    true_rows = rows.filter(pl.col("metric_key") == pl.col("qid").replace_strict(
        dict(queries.select("qid", "key").iter_rows()), default=None)).select("qid", "ik14").unique()
    def flag_of_truth(column):
        return (true_rows.join(cands.select("qid", "ik14", column), on=["qid", "ik14"], how="left")
                .group_by("qid").agg(has=pl.col(column).fill_null(False).any()))
    report, df = identities(w1, chosen, table, cands, truth, keys, flag_of_truth)
    rr510 = pl.read_parquet(ROSTER / "joint_incumbents_2750/queried.parquet", columns=["qid", "rr510"])
    j = df.join(rr510, on="qid", validate="1:1")
    report["base_vs_rr510_mismatches"] = int(((j["rr_base"] - j["rr510"]).abs() > 1e-12).sum())
    return report, df


def check_visible(w1, workers: int) -> tuple[dict, pl.DataFrame]:
    from concurrent.futures import ProcessPoolExecutor

    table = pl.read_parquet(DRY / "keep/answers.parquet", columns=["qid", "ik14", "smiles"])
    sub = pl.read_csv(DRY / "submission.csv")
    truths = pl.read_parquet(REHEARSAL)
    order = sorted(sub["molecule_id"].unique().to_list())
    # The kept tables number queries as the converted test does: molecules in sorted order.
    qid_of = {m: i for i, m in enumerate(order)}
    chosen = sub.select(qid=pl.col("molecule_id").replace_strict(qid_of, return_dtype=table.schema["qid"]),
                        smiles=pl.col("smiles").str.split(";"))
    ik = table["ik14"].unique()
    db = (pl.scan_parquet(DATA / "db/structures.parquet").select("ik14", "in_pubchem", "in_coconut", "in_lotus")
          .filter(pl.col("ik14").is_in(ik.implode())).group_by("ik14").agg(pl.all().any()).collect())
    library = (pl.scan_parquet(DATA / "corpus/structures.parquet").select("train_ik14s").explode("train_ik14s")
               .filter(pl.col("train_ik14s").is_in(ik.implode())).select(ik14="train_ik14s").unique()
               .with_columns(in_library=pl.lit(True)).collect())
    cands = (table.select("qid", "ik14").unique().join(db, on="ik14", how="left").join(library, on="ik14", how="left")
             .with_columns(pl.col("in_pubchem", "in_coconut", "in_lotus", "in_library").fill_null(False)))
    truth = truths.select(qid=pl.col("molecule_id").replace_strict(qid_of, return_dtype=table.schema["qid"]), truth_key="truth_key")
    smiles = sorted({s for v in chosen["smiles"].to_list() for s in v} | set(w1.PLACEHOLDERS))
    chunks = [smiles[i:i + 512] for i in range(0, len(smiles), 512)]
    with ProcessPoolExecutor(workers) as ex:
        keys = dict(zip(smiles, (k for ks in ex.map(_keys, chunks) for k in ks)))
    # The truth's own flag, from the database: its structure's ik14 among the table's rows of its key.
    truth_ik = (table.with_columns(key=pl.col("smiles").replace_strict(keys, default=None))
                .join(truth, on="qid").filter(pl.col("key") == pl.col("truth_key")).select("qid", "ik14").unique())
    def flag_of_truth(column):
        return (truth_ik.join(cands.select("qid", "ik14", column), on=["qid", "ik14"], how="left")
                .group_by("qid").agg(has=pl.col(column).fill_null(False).any()))
    report, df = identities(w1, chosen, table, cands, truth, keys, flag_of_truth)
    report["issued_rows"] = int(chosen["smiles"].list.len().sum())
    report["issued_rows_not_in_db"] = int(chosen.explode("smiles").join(table.unique(["qid", "smiles"]), on=["qid", "smiles"], how="left")
                                          .join(db, on="ik14", how="anti").height)
    return report, df


def _keys(chunk: list[str]) -> list[str | None]:
    return [scorer_key(s) for s in chunk]


def placeholders_through_checker(w1, tmp: Path) -> dict:
    """The placeholders through the frozen release's submission checker: all 25 in one row, and each alone as a
    one-answer row (a field the scorer's reader could take for missing would fail it)."""
    import subprocess
    import sys

    sample = tmp / "sample.csv"
    rows = {"m0": ";".join(w1.PLACEHOLDERS[:25]), **{f"m{i + 1}": s for i, s in enumerate(w1.PLACEHOLDERS)}}
    pl.DataFrame({"molecule_id": list(rows), "smiles": ["C"] * len(rows)}).write_csv(sample)
    out = tmp / "placeholders.csv"
    pl.DataFrame({"molecule_id": list(rows), "smiles": list(rows.values())}).write_csv(out)
    # The frozen release's own checker (the current source no longer carries it), in its own interpreter.
    subprocess.run([sys.executable, "-c", f"from casmi.submit import check_submission; check_submission({str(out)!r}, {str(sample)!r})"],
                   check=True, env={"PYTHONPATH": str(OVERLAY / "src")}, cwd=tmp)
    return {"checked": len(w1.PLACEHOLDERS[:25]), "metric_keys": len({metric_key(s) for s in w1.PLACEHOLDERS}),
            "scorer_keys": len({scorer_key(s) for s in w1.PLACEHOLDERS})}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA / "tmp/kaggle_20261120/probe_checks")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    w1 = entry_point()
    result = {"placeholders": placeholders_through_checker(w1, args.out)}
    result["eval"], eval_df = check_eval(w1)
    eval_df.write_parquet(args.out / "eval_per_query.parquet")
    result["visible"], vis_df = check_visible(w1, args.workers)
    vis_df.write_parquet(args.out / "visible_per_query.parquet")
    (args.out / "result.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
