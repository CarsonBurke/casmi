"""Judge Stage-2 combiners on the served rows of the held-out rehearsal (`build.py`, `casmi.rehearsal --exclusions`).

`evidence` (GPU; run with the rehearsal runtime's package on PYTHONPATH, as its phases): replays the rehearsal's finalize inputs (guided pool + evidence, the guided Stage-1 score of each
query's held-out booster, the top-500 shortlist) and attaches every Stage-2 producer once, as `submit.rerank` does
under the exclusions: environment prior, curated membership (false for a query's absent structure), forward
likelihoods and peaks, and the held-out readout head. Writes `<out>/stage2_rows.parquet` and `<out>/pool.parquet`.

`score` (CPU; the working tree's package, for the study runtimes): ranks those rows with each combiner (`name=lightgbm:DIR` or `name=poe:ARTIFACT[@RUNTIME_POE_PY]`),
each query by the fold member that held it out, places them above the unshortlisted tail as `submit.rerank`, and
reads the served answer list (`submit.top_answers`: tautomers merged, 25 answers) against the truth's metric key.
The readout is the offline judge's: the Hansen-Hurwitz LB-mix estimate over the manifest's PPS draws (per class,
the mean RR of its draws; classes at `LB_MIX`), with query-bootstrap 90 % intervals paired across combiners
(draws resampled within class). Also: unweighted MRR by pool and class over the unique queries (e180 included),
the headline mix with NP-cleared truths (`casmi.rank.as_non_np` at `NON_NP_SHARE` for C1/C2, as the offline `_h`),
the offline out-of-fold A3 and P6 on the same draws, and the truth's generation routes in the top-500 served
vs offline.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import submit
from casmi.data import curated
from casmi.eval.candidates import label_truth
from casmi.eval.report import NON_NP_SHARE
from casmi.exclusions import Exclusions
from casmi.metric import reciprocal_rank
from casmi.queries import read_queries
from casmi.rank import above_shortlist, aligned, as_non_np, predict, shortlist
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
OFFLINE = ROOT / "data/tmp/lb_diag_20261108/oof_query_rr.parquet"
TOP = 500
BOOT = 4000


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(args) -> tuple[pl.DataFrame, Exclusions]:
    queries = read_queries(args.test / "queries.parquet")
    return queries, Exclusions.read(args.exclusions, queries)


def evidence(args) -> None:
    from casmi.envprior import EnvCounts, env_scores
    from casmi.forward.predict import forward_scores_with_peaks
    from casmi.forward.readout import readout_scores

    models = args.release / "data/models"
    queries, exclusions = inputs(args)
    pool = aligned(pl.read_parquet(args.phases / "guided/pool.parquet"),
                   pl.read_parquet(args.phases / "guided-evidence/evidence.parquet"))
    pool = pool.with_columns(pl.Series("score", predict(models / "ranker_guided", pool,
                                                        exclusions.held_out(pool["qid"]))))
    sub = pool.filter(pool.select(shortlist(TOP, "score"))["score"])
    qstore = SpectrumStore(args.test / "spectra_store")
    sub = submit.join_stage2_evidence(sub, env_scores(sub.select("qid", "ik14", "smiles"),
                                                      EnvCounts.load(models / "envprior.npz"), args.workers))
    flags = sorted(curated.COLUMNS)
    sub = exclusions.without_absent(submit.join_stage2_evidence(sub, curated.flags(sub, args.curated)), flags,
                                    args.workers)
    peaks = args.out / "forward_peaks"
    fwd = forward_scores_with_peaks(models / "forward.pt", sub.select("qid", "ik14", "smiles"),
                                    dict(queries.select("qid", "spectra").iter_rows()), qstore, args.workers,
                                    peaks=peaks)
    sub = submit.join_stage2_evidence(sub, fwd)
    sub = submit.join_stage2_evidence(sub, readout_scores(models / "readout.pt", peaks, fwd,
                                                          held_out=exclusions.held_out(fwd["qid"])))
    sub.write_parquet(args.out / "stage2_rows.parquet")
    pool.write_parquet(args.out / "pool.parquet")
    (args.out / "evidence.json").write_text(json.dumps({"curated_table_sha256": file_hash(args.curated)}))
    print(f"stage-2 rows {sub.height}, queries {sub['qid'].n_unique()}, pool {pool.height}", flush=True)


def runtime(source: Path):
    """Import the PoE runtime an artifact is bound to (artifacts verify their runtime source hash)."""
    # Stable across processes: numba's on-disk cache records the defining module's name.
    name = f"poe_runtime_{hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:16]}"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_folds(args, exclusions: Exclusions, queries: pl.DataFrame) -> None:
    """The exclusions' held-out folds must be `--fold-map`'s for every served query."""
    population = pl.read_parquet(args.population / "queries.parquet").select("molecule_id", "qid")
    expected = (queries.select("qid", "molecule_id").join(population.rename({"qid": "eval_qid"}), on="molecule_id")
                .join(pl.read_parquet(args.fold_map).select(pl.col("qid").cast(pl.UInt32).alias("eval_qid"), "fold"),
                      on="eval_qid", how="left"))
    held = exclusions.held_out(expected["qid"])
    if held is None or expected["fold"].null_count() or not np.array_equal(held, expected["fold"].to_numpy()):
        raise ValueError("the exclusions' held-out folds differ from the fold map")


def provenance(backend: str, path: Path, fold_map: Path) -> str:
    """How a combiner's fold split is known to be `fold_map`'s: a PoE artifact binds the fold map's digest; the
    release's legacy LightGBM boosters record none, and their split was verified against their out-of-fold scores."""
    if backend == "poe":
        bindings = json.loads((path / "poe_artifact.json").read_text())["provenance"]["bindings"]
        digest = file_hash(fold_map)
        if digest not in {v for k, v in bindings.items() if Path(k).name == fold_map.name}:
            raise ValueError(f"{path} was not fit on the fold map {fold_map}")
        return f"bound fold map sha256 {digest}"
    if any(path.glob("*.json")):
        raise ValueError(f"{path}: a managed ensemble must be checked against its receipt's fold map")
    return "legacy boosters without a receipt: split verified by exact out-of-fold parity (see report)"


def combiner(spec: str, exclusions: Exclusions, fold_map: Path, curated_sha256: str):
    """(name, rows -> scores, fold provenance), each query scored by its held-out fold member. A PoE artifact that
    reads curated membership must have been fit on the table the rows' flags came from, as `submit.stage2_model`."""
    name, rest = spec.split("=", 1)
    backend, path = rest.split(":", 1)
    if backend == "lightgbm":
        return (name, lambda rows: predict(Path(path), rows, exclusions.held_out(rows["qid"])),
                provenance(backend, Path(path), fold_map))
    if backend != "poe":
        raise ValueError(f"unknown backend in {spec}")
    path, _, source = path.partition("@")
    if source:
        model = runtime(Path(source)).load_ranker(Path(path))
    else:
        from casmi.poe import load_ranker

        model = load_ranker(Path(path))
    if set(model.required_columns) & curated.COLUMNS and model.recipe.get("curated_table_sha256") != curated_sha256:
        raise ValueError(f"{path}: curated membership table differs from the one the artifact was fit on")

    def score(rows: pl.DataFrame) -> np.ndarray:
        scored = submit.poe_scores(model, rows.select(model.required_columns), exclusions.held_out(rows["qid"]))
        return rows.select("qid", "ik14").join(scored, on=["qid", "ik14"], how="left", validate="1:1",
                                               maintain_order="left")["poe_score"].to_numpy()

    return name, score, provenance(backend, Path(path), fold_map)


def truths(args, queries: pl.DataFrame) -> pl.DataFrame:
    """(qid, eval_qid, pool, cls, true_key, true_formula, true_smiles) of each served query."""
    q = pl.read_parquet(args.population / "queries.parquet")
    return (queries.select("qid", "molecule_id")
            .join(q.select("molecule_id", pl.col("qid").alias("eval_qid"), "pool", "cls", pl.col("key").alias("true_key"),
                           pl.col("formula").alias("true_formula"), pl.col("smiles").alias("true_smiles")),
                  on="molecule_id", validate="1:1").drop("molecule_id"))


def served_rr(ranked: pl.DataFrame, truth: pl.DataFrame, workers: int) -> pl.DataFrame:
    """(qid, rr) of the served answer list."""
    answers = submit.top_answers(ranked, "score", workers).join(truth.select("qid", "true_key"), on="qid", how="right")
    rr = [0.0 if s is None else reciprocal_rank(s, k) for s, k in zip(answers["smiles"], answers["true_key"], strict=True)]
    return answers.select("qid", pl.Series("rr", rr))


def lb_estimate(draws: pl.DataFrame, columns: list[str]) -> dict[str, np.ndarray]:
    """Per column: the Hansen-Hurwitz LB-mix estimate over the PPS draws (index 0) and `BOOT` within-class
    bootstrap replicates of it, paired across columns."""
    from casmi.studies.poe import LB_MIX  # the working tree's; the runtime package carries no studies

    rng = np.random.default_rng(0)
    out = {c: np.zeros(BOOT + 1) for c in columns}
    for cls, share in LB_MIX.items():
        cell = draws.filter(pl.col("stratum") == "pps", pl.col("cls") == cls)
        pick = np.vstack([np.arange(cell.height), rng.integers(0, cell.height, (BOOT, cell.height))])
        for c in columns:
            out[c] += share * cell[c].to_numpy()[pick].mean(1)
    return out


def summary(est: dict[str, np.ndarray], reference: str) -> dict:
    out = {}
    for c, v in est.items():
        out[c] = {"lb_mix": v[0], "ci90": [float(np.quantile(v[1:], .05)), float(np.quantile(v[1:], .95))]}
        if c != reference:
            d = v - est[reference]
            out[c][f"minus_{reference}"] = d[0]
            out[c][f"minus_{reference}_ci90"] = [float(np.quantile(d[1:], .05)), float(np.quantile(d[1:], .95))]
            out[c][f"p_below_{reference}"] = float((d[1:] < 0).mean())
    return out


def score(args) -> None:
    queries, exclusions = inputs(args)
    sub = pl.read_parquet(args.out / "stage2_rows.parquet")
    pool = pl.read_parquet(args.out / "pool.parquet")
    short = pool.select(shortlist(TOP, "score"))["score"].to_numpy()
    if int(short.sum()) != sub.height:
        raise ValueError("saved Stage-2 rows do not match the pool's shortlist")
    check_folds(args, exclusions, queries)
    curated_sha256 = json.loads((args.out / "evidence.json").read_text())["curated_table_sha256"]
    truth = truths(args, queries)
    keys = truth.select("qid", "true_key", "true_formula", "true_smiles")
    is_true = label_truth(sub.select("qid", "smiles", "formula"), keys, args.workers)
    cleared = as_non_np(sub.with_columns(is_true=is_true)).drop("is_true")
    member = truth.filter(pl.col("cls") != "C3")["qid"]

    per_query = truth.select("qid", "eval_qid", "pool", "cls")
    stage1 = served_rr(pool, truth, args.workers).rename({"rr": "stage1_guided"})
    per_query = per_query.join(stage1, on="qid")
    names, folds = [], {}
    for name, fn, folds[name] in (combiner(spec, exclusions, args.fold_map, curated_sha256) for spec in args.combiner):
        names.append(name)
        for label, rows in ((name, sub), (f"{name}_clr", cleared)):
            values = fn(rows)
            if len(values) != rows.height or not np.isfinite(values).all():
                raise ValueError(f"{label}: missing or nonfinite scores")
            ranked = pool.with_columns(pl.Series("score", above_shortlist(pool["score"].to_numpy(), short, values)))
            per_query = per_query.join(served_rr(ranked, truth, args.workers).rename({"rr": label}), on="qid")
        per_query = per_query.with_columns(pl.when(pl.col("qid").is_in(member.implode()))
                                           .then((1 - NON_NP_SHARE) * pl.col(name) + NON_NP_SHARE * pl.col(f"{name}_clr"))
                                           .otherwise(pl.col(name)).alias(f"{name}_h"))
        print(f"scored {name}", flush=True)

    # The truth's generation routes in the Stage-2 shortlist, defined as the offline judge's (lb_diag
    # oof_composition over the gate's top-500): the max plain `n_routes` over its truth rows, 0 for a truth that is
    # retrieved but never generated, -1 when no shortlisted row is the truth. `served_in_pool`: any guided-pool row.
    routes = (sub.filter(is_true).group_by("qid").agg(pl.col("n_routes").max().fill_null(0).cast(pl.Int32)
                                                      .alias("served_routes")))
    in_pool = pool.filter(label_truth(pool.select("qid", "smiles", "formula"), keys, args.workers))["qid"].unique()
    offline = pl.read_parquet(OFFLINE).select(
        pl.col("qid").alias("eval_qid"), pl.col("A3").alias("offline_A3"), pl.col("P6full").alias("offline_P6"),
        pl.col("A3_h").alias("offline_A3_h"), pl.col("P6full_h").alias("offline_P6_h"),
        pl.when(pl.col("truth_kind") == "absent").then(-1).otherwise(pl.col("truth_routes").fill_null(0))
        .cast(pl.Int32).alias("offline_routes"))
    per_query = (per_query.join(routes, on="qid", how="left")
                 .with_columns(pl.col("served_routes").fill_null(-1), served_in_pool=pl.col("qid").is_in(in_pool.implode()))
                 .join(offline, on="eval_qid", how="left", validate="1:1"))
    per_query.write_parquet(args.out / "per_query.parquet")

    draws = pl.read_parquet(args.population / "manifest.parquet").join(
        per_query.drop("pool", "cls"), left_on="qid", right_on="eval_qid", how="left", validate="m:1")
    reference = names[0]
    report = {"fold_provenance": folds, "served": summary(lb_estimate(draws, ["stage1_guided", *names]), reference),
              "served_headline_mix": summary(lb_estimate(draws, [f"{n}_h" for n in names]), f"{reference}_h"),
              "offline_same_draws": summary(lb_estimate(draws, ["offline_A3", "offline_P6"]), "offline_A3"),
              "offline_same_draws_headline_mix": summary(lb_estimate(draws, ["offline_A3_h", "offline_P6_h"]),
                                                         "offline_A3_h")}
    cells = per_query.group_by("pool", "cls").agg(pl.len().alias("n"), *(pl.col(c).mean() for c in
                                                  ["stage1_guided", *names, "offline_A3", "offline_P6"])).sort("pool", "cls")
    report["cells_unweighted"] = cells.to_dicts()
    report["all_queries_unweighted_incl_e180"] = per_query.select(pl.len().alias("n"), *(pl.col(c).mean() for c in
                                                                  ["stage1_guided", *names, "offline_A3", "offline_P6"])).to_dicts()[0]
    r = per_query.with_columns(served=pl.col("served_routes").clip(-1, 3), offline=pl.col("offline_routes").clip(-1, 3))
    report["truth_routes"] = {
        "joint_counts": r.group_by("cls", "served", "offline").len().sort("cls", "served", "offline").to_dicts(),
        "by_class": r.group_by("cls").agg(
            served_in_pool=pl.col("served_in_pool").mean(),
            served_found=(pl.col("served_routes") >= 0).mean(), offline_found=(pl.col("offline_routes") >= 0).mean(),
            served_regenerated=(pl.col("served_routes") >= 2).mean(),
            offline_regenerated=(pl.col("offline_routes") >= 2).mean(),
            served_median=pl.col("served_routes").median(), offline_median=pl.col("offline_routes").median(),
            n=pl.len()).sort("cls").to_dicts()}
    (args.out / "panel.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({k: report[k] for k in ("served", "served_headline_mix", "offline_same_draws")}, indent=1,
                     default=float))
    print(cells)
    print(json.dumps(report["truth_routes"]["by_class"], indent=1, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["evidence", "score"])
    ap.add_argument("--population", type=Path, required=True, help="build.py output")
    ap.add_argument("--phases", type=Path, required=True)
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--curated", type=Path, default=curated.TABLE)
    ap.add_argument("--combiner", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--fold-map", type=Path, default=ROOT / "data/tmp/repair_top_20261025/gate/fold_map.parquet",
                    help="the (qid, fold) split every combiner was fit on")
    args = ap.parse_args()
    args.test, args.exclusions = args.population / "test", args.population / "exclusions.parquet"
    args.out.mkdir(parents=True, exist_ok=True)
    {"evidence": evidence, "score": score}[args.action](args)


if __name__ == "__main__":
    main()
