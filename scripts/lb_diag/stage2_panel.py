"""Score several Stage-2 combiners on identical serving rows of a rehearsal, against visible-test truths.

`evidence` (GPU): replays the rehearsal's finalize inputs (guided pool + evidence, guided Stage-1 score,
top-500 shortlist) and attaches every Stage-2 producer once: forward ll/explained/peaks, readout,
environment prior and curated membership. Writes `<out>/stage2_rows.parquet` and `<out>/pool.parquet`.
`mask` (CPU): rewrites those rows as C2-like queries, with each truth's own spectra withheld: its library
similarities and membership are cleared and the analog search excludes its structure (the eval's leave-one-out).
Visible truths are training molecules whose exact spectra are in the library; the hidden test's are not.
`score` (CPU): ranks those rows with each named artifact (`name=poe:PATH` or `name=lightgbm:DIR`), places
them above the unshortlisted tail exactly as `submit.rerank`, and reports visible MRR@25 by stratum.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import submit
from casmi.chem import metric_key
from casmi.data import curated
from casmi.metric import MAX_RANK, reciprocal_rank
from casmi.queries import read_queries
from casmi.rank import above_shortlist, aligned, predict, shortlist
from casmi.spectra import SpectrumStore

TOP = 500


def evidence(args) -> None:
    from casmi.envprior import EnvCounts, env_scores
    from casmi.forward.predict import forward_scores_with_peaks
    from casmi.forward.readout import readout_scores

    models = args.release / "data/models"
    pool = aligned(pl.read_parquet(args.phases / "guided/pool.parquet"),
                   pl.read_parquet(args.phases / "guided-evidence/evidence.parquet"))
    pool = pool.with_columns(pl.Series("score", predict(models / "ranker_guided", pool)))
    sub = pool.filter(pool.select(shortlist(TOP, "score"))["score"])
    queries = read_queries(args.phases / "prepare/queries.parquet")
    qstore = SpectrumStore(args.test / "spectra_store")  # query spectra, as `casmi.rehearsal` reads them
    sub = submit.join_stage2_evidence(sub, env_scores(sub.select("qid", "ik14", "smiles"),
                                                      EnvCounts.load(models / "envprior.npz"), args.workers))
    sub = submit.join_stage2_evidence(sub, curated.flags(sub, args.curated))
    peaks = args.out / "forward_peaks"
    fwd = forward_scores_with_peaks(models / "forward.pt", sub.select("qid", "ik14", "smiles"),
                                    dict(queries.select("qid", "spectra").iter_rows()), qstore, args.workers,
                                    peaks=peaks)
    sub = submit.join_stage2_evidence(sub, fwd)
    sub = submit.join_stage2_evidence(sub, readout_scores(models / "readout.pt", peaks, fwd))
    sub.write_parquet(args.out / "stage2_rows.parquet")
    pool.write_parquet(args.out / "pool.parquet")
    print(f"stage-2 rows {sub.height}, queries {sub['qid'].n_unique()}, pool {pool.height}", flush=True)


def runtime(source: Path):
    """Import the PoE runtime an artifact is bound to (artifacts verify their runtime source hash)."""
    import hashlib
    import importlib.util
    import sys

    # Stable across processes: numba's on-disk cache records the defining module's name.
    name = f"poe_runtime_{hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:16]}"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def truth_keys(phases: Path, truth: Path) -> pl.DataFrame:
    from rdkit import Chem

    t = pl.read_parquet(truth).filter(pl.col("n_ik") == 1)
    t = t.with_columns(pl.Series("truth_ik14", [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]
                                                for s in t["normalized_smiles"]]))
    q = read_queries(phases / "prepare/queries.parquet").select("qid", "molecule_id")
    return q.join(t.select("molecule_id", "truth_ik14"), on="molecule_id")


def mask(args) -> None:
    from casmi.analogs import FEATURES, analog_features, build_index, search_analogs

    src = args.source
    sub = pl.read_parquet(src / "stage2_rows.parquet")
    pool = pl.read_parquet(src / "pool.parquet")
    keys = truth_keys(args.phases, args.truth)
    truth = sub.join(keys, on="qid").filter(pl.col("ik14") == pl.col("truth_ik14")).select("qid", "ik14", "lib_mol_id")
    print(f"truth rows {truth.height}, with library spectra {truth['lib_mol_id'].is_not_null().sum()}", flush=True)
    queries = read_queries(args.phases / "prepare/queries.parquet").select("qid", "spectra").join(
        truth.select("qid", pl.col("lib_mol_id").cast(pl.Int64).alias("exclude_mol")), on="qid", how="left")
    corpus = SpectrumStore()
    index = build_index(corpus, np.ones(len(corpus), bool), args.phases / "work/analog_index", args.workers)
    analogs = search_analogs(queries, SpectrumStore(args.test / "spectra_store"), index, args.workers)
    mol_smiles = pl.read_parquet(submit.ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
    ana = analog_features(sub.select("qid", "ik14", "smiles"), analogs, mol_smiles.cast({"mol_id": pl.Int64}),
                          args.workers)
    is_truth = pl.struct("qid", "ik14").is_in(truth.select(pl.struct("qid", "ik14")).to_series().implode())
    cleared = [pl.when(is_truth).then(None).otherwise(pl.col(c)).alias(c)
               for c in ("lib_sim_max", "lib_sim_mean", "lib_frag_max", "lib_mol_id")]
    cleared += [pl.when(is_truth).then(0).otherwise(pl.col("lib_n")).cast(sub.schema["lib_n"]).alias("lib_n"),
                (pl.col("in_library") & ~is_truth).alias("in_library")]
    sub = submit.join_stage2_evidence(sub.drop(FEATURES).with_columns(cleared), ana)
    pool = pool.with_columns((pl.col("in_library") & ~is_truth).alias("in_library"))
    sub.write_parquet(args.out / "stage2_rows.parquet")
    pool.write_parquet(args.out / "pool.parquet")


def combiner(spec: str):
    """`name=poe:ARTIFACT[@RUNTIME_POE_PY]` or `name=lightgbm:DIR`."""
    name, rest = spec.split("=", 1)
    backend, path = rest.split(":", 1)
    if backend == "poe":
        path, _, source = path.partition("@")
        if source:
            model = runtime(Path(source)).load_ranker(Path(path))
        else:
            from casmi.poe import load_ranker

            model = load_ranker(Path(path))
        return name, lambda rows: rows.select("qid", "ik14").join(
            model.score_candidates(rows).select("qid", "ik14", "poe_score"),
            on=["qid", "ik14"], how="left", validate="1:1", maintain_order="left")["poe_score"].to_numpy()
    if backend == "lightgbm":
        return name, lambda rows: predict(Path(path), rows)
    raise ValueError(f"unknown backend in {spec}")


def visible_rr(ranked: pl.DataFrame, queries: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    top = (ranked.sort("qid", "score", "ik14", descending=[False, True, False])
           .group_by("qid", maintain_order=True).head(MAX_RANK)
           .group_by("qid", maintain_order=True).agg("smiles", "guided", "in_pubchem", "in_coconut", "in_lotus"))
    rows = top.join(queries.select("qid", "molecule_id"), on="qid").join(truth, on="molecule_id")
    rr = [reciprocal_rank(s, metric_key(t)) for s, t in zip(rows["smiles"], rows["normalized_smiles"], strict=True)]
    first_new = [bool(g[0]) and not (p[0] or c[0] or lo[0])
                 for g, p, c, lo in zip(rows["guided"], rows["in_pubchem"], rows["in_coconut"], rows["in_lotus"],
                                         strict=True)]
    return rows.select("molecule_id", "ingest_lib").with_columns(rr=pl.Series(rr), top1_new=pl.Series(first_new))


def score(args) -> None:
    sub = pl.read_parquet(args.out / "stage2_rows.parquet")
    pool = pl.read_parquet(args.out / "pool.parquet")
    queries = read_queries(args.phases / "prepare/queries.parquet")
    truth = pl.read_parquet(args.truth).filter(pl.col("n_ik") == 1)
    short = pool.select(shortlist(TOP, "score"))["score"].to_numpy()
    if int(short.sum()) != sub.height:
        raise ValueError("saved Stage-2 rows do not match the pool's shortlist")
    pool = pool.with_columns(pl.col(c).fill_null(False) for c in ("guided", "in_pubchem", "in_coconut", "in_lotus"))
    report, per_query = {}, []
    for name, fn in map(combiner, args.combiner):
        values = fn(sub)
        if len(values) != sub.height or not np.isfinite(values).all():
            raise ValueError(f"{name}: missing or nonfinite scores")
        ranked = pool.with_columns(pl.Series("score", above_shortlist(pool["score"].to_numpy(), short, values)))
        rr = visible_rr(ranked, queries, truth)
        per_query.append(rr.with_columns(combiner=pl.lit(name)))
        report[name] = {"mrr": rr["rr"].mean(), "top1": (rr["rr"] == 1).mean(), "top1_new": rr["top1_new"].mean(),
                        "n": rr.height}
        print(f"{name:28s} MRR {report[name]['mrr']:.4f} top1 {report[name]['top1']:.4f} "
              f"top1 guided-only-new {report[name]['top1_new']:.3f} n {rr.height}", flush=True)
    stage1 = visible_rr(pool, queries, truth)
    report["stage1_guided"] = {"mrr": stage1["rr"].mean(), "top1": (stage1["rr"] == 1).mean(),
                               "top1_new": stage1["top1_new"].mean(), "n": stage1.height}
    print(f"{'stage1_guided':28s} MRR {stage1['rr'].mean():.4f}", flush=True)
    names = [n for n in report if n != "stage1_guided"]
    wide = pl.concat(per_query).pivot(on="combiner", index="molecule_id", values="rr")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = (wide[a] - wide[b]).to_numpy()
            report[f"{a}-{b}"] = {"delta": d.mean(), "se": d.std(ddof=1) / np.sqrt(len(d))}
            print(f"  {a} - {b}: {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f}", flush=True)
    (args.out / "panel.json").write_text(json.dumps(report, indent=1))
    pl.concat(per_query).write_parquet(args.out / "per_query.parquet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["evidence", "mask", "score"])
    ap.add_argument("--phases", type=Path, required=True)
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test", type=Path, default=Path("data/test"))
    ap.add_argument("--truth", type=Path)
    ap.add_argument("--curated", type=Path, default=curated.TABLE)
    ap.add_argument("--source", type=Path, help="mask: the unmasked panel directory")
    ap.add_argument("--combiner", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"evidence": evidence, "mask": mask, "score": score}[args.action](args)


if __name__ == "__main__":
    main()
