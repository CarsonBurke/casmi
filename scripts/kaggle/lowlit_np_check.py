"""Check the D1 board probe `rows_lowlit_np` (`kaggle/writer/w1.py` PROBES) on the .510 lists before it is pushed.

The probe keeps each answer whose frozen ranking row is an obscure PubChem natural product (`w1.LOWLIT_NP`) and puts a
placeholder in place of every other, so the probe and `rows_not_lowlit_np` add up to .510 exactly and the probe reads
the credit .510's hidden truths carry under the mask.

1. Eval (`probe_checks.check_eval`'s lists: the exact .510 lists of the 2,749 archived eval queries): the base against
   rr510; probe and complement summing to the base; the probe against rr510 x [the truth's row has the property]; the
   credit under the mask by pool (np, pub, e180) and the share of each pool's truths with the property.
2. The flags the mask reads, from the frozen ranking (the eval's candidate rows) against the database
   (`data/db/structures.parquet`, joined by ik14): every listed row's mask value, and its `pc_literature`.
3. Visible: the insert release's issued lists on the 400 visible molecules, flags from the database, scored against the
   rehearsal truths, with the same identities; and the commit run's count of kept answers on its first 40 molecules.

    python scripts/kaggle/lowlit_np_check.py --w1 PATH [--out DIR]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import polars as pl

from casmi.chem import metric_key

HERE = Path(__file__).resolve().parent
DATA = Path("/home/marvin/Documents/repositories/casmi/data")
PROBE, COMPLEMENT = "rows_lowlit_np", "rows_not_lowlit_np"
FLAGS = ("in_pubchem", "in_coconut", "in_lotus", "pc_literature")


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # so a process pool pickles its functions by this name
    spec.loader.exec_module(module)
    return module


def identities(w1, pc, chosen, table, cands, truth, keys, truth_rows, pools: pl.DataFrame | None) -> dict:
    """The probe pair on `chosen` against the base and the truth's own flag; `truth_rows` (qid, ik14) are the rows
    whose identity is the query's truth."""
    rr = {name: pc.reciprocal_ranks(lists, keys, truth).rename({"rr": name}) for name, lists in
          (("base", chosen), (PROBE, w1.probed(chosen, table, cands, PROBE)),
           (COMPLEMENT, w1.probed(chosen, table, cands, COMPLEMENT)))}
    df = rr["base"].join(rr[PROBE], on="qid", validate="1:1").join(rr[COMPLEMENT], on="qid", validate="1:1")
    has = (truth_rows.join(cands.with_columns(has=w1.LOWLIT_NP).select("qid", "ik14", "has"), on=["qid", "ik14"],
                           how="left")
           .group_by("qid").agg(pl.col("has").fill_null(False).any()))
    df = df.join(has, on="qid", how="left").with_columns(pl.col("has").fill_null(False))
    expect = pl.when("has").then("base").otherwise(0.0)
    off = (pl.col(PROBE) - expect).abs() > 1e-12
    report = {
        "queries": df.height,
        "credit_base": df["base"].mean(),
        f"credit_{PROBE}": df[PROBE].mean(),
        f"credit_{COMPLEMENT}": df[COMPLEMENT].mean(),
        "pair_sum_mismatches": int(((df[PROBE] + df[COMPLEMENT] - df["base"]).abs() > 1e-12).sum()),
        "vs_truth_flag_mismatches": int(df.select(off.sum()).item()),
        "mismatch_credit": float(df.filter(off).select((pl.col(PROBE) - expect).sum()).item() or 0.0),
        "mismatch_qids": df.filter(off)["qid"].to_list()[:50],
        "truth_share_with_flag": df["has"].mean(),
    }
    if pools is not None:
        by = (df.join(pools, on="qid", validate="1:1").group_by("pool")
              .agg(queries=pl.len(), credit_base=pl.col("base").mean(), credit=pl.col(PROBE).mean(),
                   truth_share=pl.col("has").mean(), rr_flagged=pl.col("base").filter("has").mean())
              .sort("pool"))
        report["by_pool"] = {r["pool"]: {k: v for k, v in r.items() if k != "pool"} for r in by.iter_rows(named=True)}
    return report, df


def check_eval(w1, pc) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    roster = pl.read_parquet(pc.ROSTER / "roster_base.parquet",
                             columns=["qid", "metric_key", "ik14", "source", "old_rank", "is_true"])
    rows = pl.read_parquet(DATA / "eval_lists/v1/rows.parquet",
                           columns=["qid", "source", "ik14", "metric_key", "issued_smiles", "generated", *FLAGS])
    issued = (roster.filter(pl.col("old_rank") <= 25)
              .join(rows.select("qid", "source", "ik14", "metric_key", "issued_smiles"),
                    on=["qid", "source", "ik14", "metric_key"], how="left", validate="1:1"))
    assert issued["issued_smiles"].null_count() == 0
    chosen = issued.sort("qid", "old_rank").group_by("qid", maintain_order=True).agg(smiles=pl.col("issued_smiles"))
    table = issued.select("qid", "ik14", smiles="issued_smiles")
    # The frozen ranking's rows, as `casmi.eval.candidates.build_candidates` gives them: flags False and counts 0
    # where the database has none.
    listed = rows.filter(pl.col("source") == "listed")
    cands = (listed.select("qid", "ik14", *FLAGS)
             .with_columns(pl.col("in_pubchem", "in_coconut", "in_lotus").fill_null(False))
             .unique(["qid", "ik14"]))
    queries = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet", columns=["qid", "key", "pool"])
    truth = queries.select("qid", truth_key="key")
    keys = dict(issued.select("issued_smiles", "metric_key").unique("issued_smiles").iter_rows())
    keys |= {s: metric_key(s) for s in w1.PLACEHOLDERS}
    truth_rows = rows.filter(pl.col("metric_key") == pl.col("qid").replace_strict(
        dict(queries.select("qid", "key").iter_rows()), default=None)).select("qid", "ik14").unique()
    report, df = identities(w1, pc, chosen, table, cands, truth, keys, truth_rows, queries.select("qid", "pool"))
    rr510 = pl.read_parquet(pc.ROSTER / "joint_incumbents_2750/queried.parquet", columns=["qid", "rr510"])
    j = df.join(rr510, on="qid", validate="1:1")
    report["base_vs_rr510_mismatches"] = int(((j["base"] - j["rr510"]).abs() > 1e-12).sum())
    issued_flags = issued.select("qid", "ik14").join(cands, on=["qid", "ik14"], how="left")
    report["issued_answers"] = issued.height
    report["issued_answers_kept"] = int(issued_flags.select(w1.LOWLIT_NP.fill_null(False).sum()).item())
    report["issued_generated"] = int(issued.join(rows.filter(pl.col("generated").fill_null(False))
                                                 .select("qid", "ik14").unique(), on=["qid", "ik14"]).height)
    return report, df, listed


def against_database(w1, listed: pl.DataFrame) -> dict:
    """The mask on every listed row by the eval's flags, against the same mask on the database's by ik14."""
    ik = listed["ik14"].unique()
    db = (pl.scan_parquet(DATA / "db/structures.parquet").select("ik14", *FLAGS)
          .filter(pl.col("ik14").is_in(ik.implode())).collect())
    dup = db.select(pl.col("ik14").is_duplicated().sum()).item()
    db = db.group_by("ik14").agg(pl.col("in_pubchem", "in_coconut", "in_lotus").any(), pl.col("pc_literature").max())
    mask = w1.LOWLIT_NP.fill_null(False)
    j = (listed.select("qid", "ik14", *FLAGS).with_columns(listed=mask)
         .join(db.with_columns(database=mask).rename({c: f"db_{c}" for c in FLAGS}), on="ik14", how="left")
         .with_columns(pl.col("database").fill_null(False)))
    lit = j.filter(pl.col("in_pubchem").fill_null(False) & pl.col("db_in_pubchem").fill_null(False))
    return {
        "listed_rows": j.height,
        "rows_not_in_database": int(j["db_in_pubchem"].is_null().sum()),
        "database_ik14_duplicates": int(dup),
        "mask_true_listed": int(j["listed"].sum()),
        "mask_true_database": int(j["database"].sum()),
        "mask_mismatches": int((j["listed"] != j["database"]).sum()),
        "pc_literature_mismatches": int((lit["pc_literature"].fill_null(0) != lit["db_pc_literature"].fill_null(0)).sum()),
        "examples": j.filter(pl.col("listed") != pl.col("database")).head(10).to_dicts(),
    }


def check_visible(w1, pc, workers: int) -> dict:
    from concurrent.futures import ProcessPoolExecutor

    table = pl.read_parquet(pc.DRY / "keep/answers.parquet", columns=["qid", "ik14", "smiles"])
    sub = pl.read_csv(pc.DRY / "submission.csv")
    truths = pl.read_parquet(pc.REHEARSAL)
    order = sorted(sub["molecule_id"].unique().to_list())
    qid_of = {m: i for i, m in enumerate(order)}
    chosen = sub.select(qid=pl.col("molecule_id").replace_strict(qid_of, return_dtype=table.schema["qid"]),
                        smiles=pl.col("smiles").str.split(";"))
    ik = table["ik14"].unique()
    db = (pl.scan_parquet(DATA / "db/structures.parquet").select("ik14", *FLAGS)
          .filter(pl.col("ik14").is_in(ik.implode())).group_by("ik14")
          .agg(pl.col("in_pubchem", "in_coconut", "in_lotus").any(), pl.col("pc_literature").max()).collect())
    cands = (table.select("qid", "ik14").unique().join(db, on="ik14", how="left")
             .with_columns(pl.col("in_pubchem", "in_coconut", "in_lotus").fill_null(False)))
    truth = truths.select(qid=pl.col("molecule_id").replace_strict(qid_of, return_dtype=table.schema["qid"]),
                          truth_key="truth_key")
    smiles = sorted({s for v in chosen["smiles"].to_list() for s in v} | set(w1.PLACEHOLDERS))
    chunks = [smiles[i:i + 512] for i in range(0, len(smiles), 512)]
    with ProcessPoolExecutor(workers) as ex:
        keys = dict(zip(smiles, (k for ks in ex.map(pc._keys, chunks) for k in ks)))
    truth_rows = (table.with_columns(key=pl.col("smiles").replace_strict(keys, default=None))
                  .join(truth, on="qid").filter(pl.col("key") == pl.col("truth_key")).select("qid", "ik14").unique())
    report, _ = identities(w1, pc, chosen, table, cands, truth, keys, truth_rows, None)
    issued = w1.identified(chosen, table).join(cands, on=["qid", "ik14"], how="left")
    kept = issued.filter(w1.LOWLIT_NP.fill_null(False))
    report["issued_answers"], report["issued_answers_kept"] = issued.height, kept.height
    first = issued.filter(pl.col("qid") < 40)
    report["commit_40"] = {"answers": first.height,
                           "kept": int(first.select(w1.LOWLIT_NP.fill_null(False).sum()).item()),
                           "queries_with_kept": int(kept.filter(pl.col("qid") < 40)["qid"].n_unique())}
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w1", type=Path, required=True, help="the w1.py the probe release ships")
    ap.add_argument("--out", type=Path, default=DATA / "tmp/kaggle_d1/check")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    w1, pc = load(args.w1, "writer_entry"), load(HERE / "probe_checks.py", "probe_checks")
    result = {"w1": str(args.w1)}
    result["eval"], df, listed = check_eval(w1, pc)
    df.write_parquet(args.out / "eval_per_query.parquet")
    result["database"] = against_database(w1, listed)
    (args.out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    result["visible"] = check_visible(w1, pc, args.workers)
    (args.out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps(result, indent=1, default=str))


if __name__ == "__main__":
    main()
