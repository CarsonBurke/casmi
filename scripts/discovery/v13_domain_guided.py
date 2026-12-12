"""Restore masked guided support from independently selected 20-seed sets."""

import argparse
import json
import time

import polars as pl

from casmi import usage
from casmi.eval.candidates import label_truth
from casmi.generate import guided

from .v13_domain_data import PINS, QUERY, ROOT, check, publish, sha
from .v13_domain_windows import roster

WINDOWS = {
    "profile": "860b715088866cc989dd0ff760144671902c2322819a343a478841bcffb4e02f",
    "full": "89347366cbd5f6ef6c39bd856cb2ce292ea85365b623fcbf3fbdd1c5a9fed011",
}
KEYS = ["qid", "ik14"]
ARMS = ["archive", "own", "qtof"]


def refs(ids, arm):
    pool = pl.scan_parquet(ROOT / "pool.parquet").filter(pl.col("qid").is_in(ids.implode()))
    if arm == "archive":
        scores = pl.scan_parquet(ROOT / "fold.parquet")
        score = "rank_score"
    else:
        scores = pl.scan_parquet(str(ROOT / "rank-[0-9]*.parquet"))
        score = "held_" + arm
    scores = scores.filter(pl.col("qid").is_in(ids.implode()))
    return guided.reference_smiles(pool, scores, 5, score)


def select(table, edit_map, reference, catalogue):
    out = []
    for qids in reference["qid"].unique().sort().to_frame().iter_slices(8):
        ids = qids["qid"]
        cut = pl.col("qid").is_in(ids.implode())
        seeds = table.filter(cut).collect()
        rows = reference.filter(cut)
        sim = guided.seed_similarities(seeds, rows, catalogue, 4)
        best = (
            seeds.drop("db_row")
            .with_columns(seed_sim=pl.Series(sim))
            .sort(["seed_sim", "seed_literature", "seed_ik14"], descending=[True, True, False])
            .group_by("qid", "edit", maintain_order=True)
            .head(20 + guided.SPARE)
            .rename({"edit": "window"})
            .join(edit_map, on="window")
            .drop("window")
        )
        out.append(best)
    return pl.concat(out)


def simulate(ids, reference, table, edits, catalogue):
    truth = (
        pl.read_parquet(check(QUERY, PINS[QUERY]), columns=["key", "smiles", "formula"])
        .with_row_index("qid")
        .filter(pl.col("qid").is_in(ids.implode()))
    )
    seeds = select(table, edits, reference, catalogue)
    exc = guided.c3_seed_exclusions(seeds, truth.select("qid", "key", "smiles"), 4)
    seeds = (
        seeds.join(exc, on=["qid", "seed_ik14"], how="anti")
        .sort(
            ["qid", "edit", "seed_sim", "seed_literature", "seed_ik14"],
            descending=[False, False, True, True, False],
        )
        .group_by("qid", "edit", maintain_order=True)
        .head(20)
    )
    products = guided.guided_products(seeds, 4)
    answers = truth.select(
        "qid",
        pl.col("formula").alias("true_formula"),
        pl.col("smiles").alias("true_smiles"),
        pl.col("key").alias("true_key"),
    )
    positives = products.filter(label_truth(products, answers, 4))
    result = (
        truth.select("qid")
        .join(products.group_by("qid").len(name="n_products"), on="qid", how="left")
        .join(positives.group_by("qid").agg(pl.col("ik14").alias("recovered")), on="qid", how="left")
    )
    return result, seeds.select("qid", "edit", "seed_ik14", "seed_sim")


def same_references(rows, other):
    def groups(table):
        return table.group_by("qid").agg(pl.col("smiles").sort())

    match = groups(rows).join(groups(other), on="qid", validate="1:1")
    return match.filter(pl.col("smiles") == pl.col("smiles_right"))["qid"]


def run(stage):
    missing = roster()
    catalogue = guided.catalogue_fingerprints(guided.ISOMERS)
    assert catalogue is not None
    results = []
    active = ARMS + ["mid"] if stage == "mid" else ARMS if stage == "full" else ARMS[:1]
    references = {
        arm: refs(missing["qid"][:10] if stage == "profile" else missing["qid"], arm) for arm in active
    }
    for mode, pin in WINDOWS.items():
        if stage == "profile" and mode == "full":
            break
        doc = json.loads(check(ROOT / f"windows-{mode}.json", pin).read_text())
        edits = pl.DataFrame(doc["edits"])
        for info in doc["files"]:
            a, b = info["start"], info["end"]
            path = ROOT / f"windows-{a:03d}.parquet"
            table = pl.scan_parquet(check(path, info["sha"]))
            own = missing.slice(a, b - a)
            ids = own["qid"]
            for arm in ["mid"] if stage == "mid" else ARMS[1:] if stage == "full" else ["archive"]:
                if stage == "archive" and not a:
                    continue
                tic = time.monotonic()
                remaining = ids
                rec_parts = []
                seed_parts = []
                for prev in active[: active.index(arm)]:
                    match = same_references(references[arm], references[prev])
                    equal = remaining.filter(remaining.is_in(match.implode()))
                    if equal.is_empty():
                        continue
                    cut = pl.col("qid").is_in(equal.implode())
                    rec_parts.append(
                        pl.read_parquet(
                            ROOT / f"guided-{prev}-{a:03d}.parquet",
                            columns=["qid", "n_products", "recovered"],
                        ).filter(cut)
                    )
                    seed_parts.append(pl.read_parquet(ROOT / f"seeds-{prev}-{a:03d}.parquet").filter(cut))
                    remaining = remaining.filter(~remaining.is_in(equal.implode()))
                if len(remaining):
                    reference = references[arm].filter(pl.col("qid").is_in(remaining.implode()))
                    rec, seeds = simulate(remaining, reference, table, edits, catalogue)
                    rec_parts.append(rec)
                    seed_parts.append(seeds)
                rec, seeds = pl.concat(rec_parts), pl.concat(seed_parts)
                assert rec["qid"].unique().equals(ids)
                result = (
                    own.select(
                        "qid", "pool", "merged_family", pl.col("grown").is_not_null().alias("expected")
                    )
                    .join(rec, on="qid", validate="1:1")
                    .with_columns(pl.col("recovered").is_not_null().alias("hit"))
                )
                if arm == "archive":
                    assert (result["hit"] == result["expected"]).all(), result.filter(
                        pl.col("hit") != pl.col("expected")
                    )
                dst = ROOT / f"guided-{arm}-{a:03d}.parquet"
                result.write_parquet(dst)
                keys = ROOT / f"seeds-{arm}-{a:03d}.parquet"
                seeds.write_parquet(keys)
                item = dict(
                    arm=arm,
                    start=a,
                    n=len(result),
                    computed=len(remaining),
                    hits=result["hit"].sum(),
                    seeds=len(seeds),
                    products=result["n_products"].sum(),
                    receipt=sha(dst),
                    keys=sha(keys),
                    seconds=time.monotonic() - tic,
                )
                print(item, flush=True)
                results.append(item)
    return dict(
        results=results,
        code=sha(__file__),
        windows=WINDOWS,
        guided=sha(guided.__file__),
        ranks={p.name: sha(p) for p in ROOT.glob("rank-*.json")} if stage in {"mid", "full"} else {},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["profile", "archive", "full", "mid"])
    mode = p.parse_args().mode
    with usage.Scope() as scope:
        report = run(mode)
    publish(ROOT / f"guided-{mode}.json", scope, **report)
