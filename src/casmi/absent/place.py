"""Verify absent-truth hypotheses on evidence independent of the writer, and place them among catalogue rows.

One normalised distribution per query (`casmi.gate.model`) over three outcomes: a catalogue row, an absent
hypothesis, or neither. It differs from the write gate (`casmi.gate`) in two ways.

1. **What counts as an absent hypothesis.** The gate put every shortlist row in the catalogue channel, whose order
   is fixed to the release's. But a third of the shortlist is edit products (NP-seed and guided edits) that no
   database lists, and they hold most public C3 truths (.60 of pub C3 queries; c2's writes hold .12). Here the
   catalogue channel is database members only (PubChem, COCONUT or LOTUS); edit products join c2's admitted writes
   as hypotheses, scored on one scale.
2. **Independent verification.** The gate's hypotheses were scored by the writer's own evidence (its q, sampled
   score and sample rank), and c2 prefers its own writes. Here each hypothesis also carries evidence no proposer
   produced: the forward model F0's full-bag log-likelihood (`data/eval_lists/v1/f0_step4737`), the alternate
   series-held-out writer A′'s teacher-forced log-likelihood (`q_aprime_step15000`), and c2's spectrum-specific part,
   PMI = q - q(formula alone) (`data/aligned/c2tables/v1/eval` tok column 1). Every feature is a within-query gap to
   the best of the query's rows, so absolute levels that move with the lab do not enter. Kind-specific terms let
   the fit price c2's self-preference on its own writes instead of trusting q at face value.

Query evidence (what moves mass between channels) adds independent margins: the best hypothesis's F0, A′ and PMI
against the best of the top 25 catalogue members'. No membership or popularity input (the gate showed they do not
transfer across labs). Read on bench v3 dev against the archived .510 order, cross-fitted over truth-formula folds
and leave-one-panel-out, by the gate's machinery.

    python -m casmi.absent.place /abs/data/bench/v3 --out /abs/data/tmp/writer_20261120/place [--hybrid-only]

`slot_fill` reads a fitted model inside the release's slots: hypotheses reordered by the model, members and the
member/hypothesis split as released (`hybrid.json`).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from casmi.bench import Bench
from casmi.gate import model
from casmi.gate.data import GROUPS, MANIFEST, Items, load
from casmi.gate.run import (Reader, _threads, auc, calibration, choose_l2, lists_for, paired, row_scores,
                            SPLITS, WORKER_THREADS, WORKERS)

F0 = Path("eval_lists/v1/f0_step4737/scores.parquet")
APRIME = Path("eval_lists/v1/q_aprime_step15000/scores.parquet")
C2TABLES = Path("aligned/c2tables/v1/eval")

# Hypothesis features (columns of `Evidence.hyp`), all within-query.
HYP = {
    "kind": ("is_write", "generated"),
    "writer": ("q_gap", "sampled_gap", "log_w_rank"),
    "pmi": ("pmi_gap", "pmi_missing"),
    "w1": ("s_gap", "log_rank_w1"),
    "indep": ("f0_gap", "f0_rank", "f0_missing", "a_gap", "a_rank", "a_missing"),
    "f0": ("f0_gap", "f0_rank", "f0_missing"),
}
INDEP_QUERY = ("i_f0_margin", "i_a_margin", "i_pmi_margin", "i_f0_head", "i_a_head")
NOMEM = tuple(c for name, g in GROUPS.items() if name != "membership" for c in g)
NOWRITER = tuple(c for name, g in GROUPS.items() if name not in ("membership", "writer") for c in g)

# variant -> (hypothesis feature families, query evidence columns)
VARIANTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "writer_only": (("kind", "writer", "w1"), NOMEM),
    "indep": (("kind", "writer", "pmi", "w1", "indep"), NOMEM + INDEP_QUERY),
    "indep_noc2": (("kind", "w1", "indep"), NOWRITER + ("i_f0_margin", "i_a_margin", "i_f0_head", "i_a_head")),
    # what serving needs: F0 is in the pipeline, A′ is not
    "indep_noa": (("kind", "writer", "pmi", "w1", "f0"), NOMEM + ("i_f0_margin", "i_pmi_margin", "i_f0_head")),
}
TASKS = [(v, s) for v in VARIANTS for s in ("formula", "panel")]
CONTRASTS = (*((f"{v}{s}", "release") for v in VARIANTS for s in ("", "_lopo")),
             ("indep", "writer_only"), ("indep_lopo", "writer_only_lopo"), ("indep", "indep_noc2"),
             ("indep_lopo", "indep_noc2_lopo"), ("indep", "indep_noa"), ("indep_lopo", "indep_noa_lopo"), ("no_insert", "release"))


def evidence(bench: Bench, data: Path) -> pl.DataFrame:
    """One row per packed bench row the release ordered: membership, provenance and independent scores."""
    rows = bench.rows
    nq = len(bench.queries)
    qi = np.repeat(np.arange(nq), np.diff(bench.query_off)).astype(np.int64)
    keep = np.isfinite(rows["release"]) & (rows["key"] != b"")
    frame = pl.DataFrame({
        "bench_row": np.arange(len(qi)), "qid": qi, "written": rows["written"], "prow": rows["pool_row"],
        "drawing_id": rows["drawing_id"], "release": rows["release"], "s": rows["stage2_q"], "q": rows["q"],
    }).filter(pl.Series(keep))
    manifest = pl.scan_parquet(data / MANIFEST)
    listed = (manifest.filter(pl.col("source") == "listed")
              .select("qid", "prow", "generated", member=pl.col("in_pubchem") | pl.col("in_coconut") | pl.col("in_lotus"))
              .with_columns(pl.col("qid").cast(pl.Int64), pl.col("member").fill_null(False)).collect())
    written = (manifest.filter((pl.col("source") == "written") & pl.col("admitted50"))
               .select("qid", "drawing_id", "w_rank", "sampled").with_columns(pl.col("qid").cast(pl.Int64)).collect())
    f0 = (pl.read_parquet(data / F0).filter(pl.col("n_scored") == pl.col("n_views"))
          .select(pl.col("qid").cast(pl.Int64), "drawing_id", f0="f0_sum"))
    ap = pl.read_parquet(data / APRIME).select(pl.col("qid").cast(pl.Int64), "drawing_id", a="q_aprime")
    pairs = pl.read_parquet(data / C2TABLES / "pairs.parquet", columns=["qid", "drawing_id"])
    tok = np.load(data / C2TABLES / "tok.npy", mmap_mode="r")
    off = np.load(data / C2TABLES / "tok_off.npy")
    prior = -np.add.reduceat(np.asarray(tok[:, 1], dtype=np.float64), off[:-1])
    pairs = pairs.with_columns(pl.col("qid").cast(pl.Int64), prior=pl.Series(prior)).unique(["qid", "drawing_id"])

    e = (frame.join(listed, on=["qid", "prow"], how="left").join(written, on=["qid", "drawing_id"], how="left")
         .join(f0, on=["qid", "drawing_id"], how="left").join(ap, on=["qid", "drawing_id"], how="left")
         .join(pairs, on=["qid", "drawing_id"], how="left"))
    if e.height != frame.height:
        raise ValueError("an evidence join duplicated bench rows")
    if e.filter(~pl.col("written"))["member"].null_count():
        raise ValueError("listed bench rows missing from the manifest")
    if e.filter(pl.col("written"))["w_rank"].null_count():
        raise ValueError("written bench rows missing from the manifest's admitted writes")
    e = e.with_columns(
        q=pl.when(pl.col("q").is_nan()).then(None).otherwise(pl.col("q")),
        member=pl.col("member").fill_null(False), generated=pl.col("generated").fill_null(False).cast(pl.Float64),
    ).with_columns(pmi=pl.col("q") - pl.col("prior"))
    e = e.sort("qid", "release", descending=[False, True]).with_columns(
        rank=pl.int_range(1, pl.len() + 1).over("qid"), s1=pl.col("s").first().over("qid"))

    def gap(c: str) -> pl.Expr:
        return pl.col(c) - pl.col(c).max().over("qid")

    def rank(c: str) -> pl.Expr:  # log of the 1-based rank among the query's scored rows
        return pl.col(c).rank("min", descending=True).over("qid").cast(pl.Float64).log()

    e = e.with_columns(
        is_write=pl.col("written").cast(pl.Float64),
        q_gap=gap("q"), pmi_gap=gap("pmi"), f0_gap=gap("f0"), a_gap=gap("a"), f0_rank=rank("f0"), a_rank=rank("a"),
        sampled_gap=pl.when(pl.col("written")).then(pl.col("sampled") - pl.col("sampled").max().over("qid")),
        log_w_rank=pl.when(pl.col("written")).then(pl.col("w_rank").cast(pl.Float64).log()),
        s_gap=pl.when(~pl.col("written")).then(pl.col("s") - pl.col("s1")),
        log_rank_w1=pl.when(~pl.col("written")).then(pl.col("rank").cast(pl.Float64).log()),
        f0_missing=pl.col("f0").is_null().cast(pl.Float64), a_missing=pl.col("a").is_null().cast(pl.Float64),
        pmi_missing=pl.col("pmi").is_null().cast(pl.Float64),
    )
    return e


def query_margins(e: pl.DataFrame, nq: int) -> pl.DataFrame:
    """Independent query evidence: best hypothesis vs best of the top 25 catalogue members, per score; the member
    head's gap to the query's best row."""
    hyp = ~pl.col("member") | pl.col("written")
    top = pl.col("member") & ~pl.col("written") & (pl.col("rank") <= 25)
    head = pl.col("member") & ~pl.col("written")
    agg = e.group_by("qid").agg(
        *[(pl.col(c).filter(hyp).max() - pl.col(c).filter(top).max()).alias(f"i_{c}_margin") for c in ("f0", "a", "pmi")],
        i_f0_head=pl.col("f0").filter(head).first() - pl.col("f0").max(),
        i_a_head=pl.col("a").filter(head).first() - pl.col("a").max(),
    )
    h = pl.DataFrame({"qid": np.arange(nq, dtype=np.int64)}).join(agg, on="qid", how="left").sort("qid").drop("qid")
    h = h.with_columns([pl.col(c).cast(pl.Float64).fill_nan(None) for c in h.columns])
    return h.with_columns([pl.col(c).fill_null(pl.col(c).median()) for c in h.columns])


def build(bench: Bench, data: Path) -> tuple[Items, pl.DataFrame, pl.DataFrame]:
    """The gate's items re-partitioned: catalogue = database members, hypotheses = edit products + admitted writes.
    Returns the base items (hypothesis features unset), the hypothesis evidence frame and the query evidence."""
    base = load(bench, data)
    e = evidence(bench, data)
    nq = len(bench.queries)
    truth = np.asarray(bench.queries["truth_key"].fill_null("").to_numpy(), dtype="S14")
    e = e.with_columns(y=pl.Series(bench.rows["key"][e["bench_row"].to_numpy()] == truth[e["qid"].to_numpy()]))
    cat = e.filter(pl.col("member") & ~pl.col("written")).sort("qid", "rank")
    hyp = e.filter(~pl.col("member") | pl.col("written")).sort("qid", "rank")
    # The catalogue channel keeps the release's order among members: score gap to the members' head, log member rank.
    cat = cat.with_columns(m_rank=pl.int_range(1, pl.len() + 1).over("qid"),
                           m_s1=pl.col("s").first().over("qid")).with_columns(
        s_gap_m=pl.col("s") - pl.col("m_s1"), log_rank_m=pl.col("m_rank").cast(pl.Float64).log())
    h = pl.concat([base.h, query_margins(e, nq)], how="horizontal", strict=True)
    items = replace(base, cat_row=cat["bench_row"].to_numpy(), cat_q=cat["qid"].to_numpy(),
                    cat_x=cat.select("s_gap_m", "log_rank_m").to_numpy(), cat_y=cat["y"].to_numpy(),
                    w_row=hyp["bench_row"].to_numpy(), w_q=hyp["qid"].to_numpy(), w_y=hyp["y"].to_numpy(),
                    w_x=np.zeros((hyp.height, 0)), h=h)
    return items, hyp, e


def with_features(items: Items, hyp: pl.DataFrame, families: tuple[str, ...]) -> tuple[Items, tuple[str, ...]]:
    names = tuple(c for f in families for c in HYP[f])
    x = hyp.select([pl.col(c).cast(pl.Float64).fill_nan(None).fill_null(0.0) for c in names]).to_numpy()
    return replace(items, w_x=x), names


def heldout(items: Items, hyp_names: tuple[str, ...], columns: tuple[str, ...], splits: str) -> dict:
    folds = items.queries["fold"].to_numpy()
    n = len(folds)
    lp_cat, lp_w, lp_null = np.full(len(items.cat_q), np.nan), np.full(len(items.w_q), np.nan), np.full(n, np.nan)
    nll = np.full(n, np.nan)
    record = []
    for name, test, train in SPLITS[splits](items):
        lists = lists_for(items, columns, train)
        l2, inner = choose_l2(lists, folds, train)
        p, info = model.fit(lists.subset(train), l2)
        if not p.theta_c[1] < 0:
            raise RuntimeError(f"{name}: the member-rank coefficient reached its bound")
        held = lists.subset(test)
        lp = model.log_probs(p, held)
        lp_cat[test[items.cat_q]], lp_w[test[items.w_q]], lp_null[test] = lp.cat, lp.w, lp.null
        nll[test] = model.query_nll(p, held)
        record.append({"split": name, "l2": l2, "inner_nll": inner, "fit": info, "theta_c": p.theta_c.tolist(),
                       "theta_w": dict(zip(hyp_names, p.theta_w.tolist(), strict=True)),
                       "beta_w": dict(zip(columns, p.beta_w.tolist(), strict=True)),
                       "beta_0": dict(zip(columns, p.beta_0.tolist(), strict=True)), "a_w": p.a_w, "a_0": p.a_0})
    p_hyp = np.bincount(items.w_q, np.exp(lp_w), n)
    return {"lp_cat": lp_cat, "lp_w": lp_w, "nll": nll, "fits": record, "p_hyp": p_hyp,
            "absent": p_hyp + np.exp(lp_null), "usage": usage.process()}


def run_task(items: Items, hyp: pl.DataFrame, variant: str, splits: str) -> dict:
    families, columns = VARIANTS[variant]
    items, names = with_features(items, hyp, families)
    return heldout(items, names, columns, splits)


def slot_fill(release: np.ndarray, hyp: pl.DataFrame, scores: np.ndarray) -> np.ndarray:
    """The release's slots with the hypothesis slots refilled in model order.

    Which positions of a query's list hold a catalogue member and which a hypothesis stays the release's; the
    hypotheses (`hyp`: bench_row, qid) take those positions in the order of `scores`. Only the within-hypothesis
    order changes, so the channel split, which a placement model fitted on other labs does not transfer, is kept."""
    h = hyp.select("bench_row", "qid").with_columns(
        release=pl.Series(release[hyp["bench_row"].to_numpy()]),
        m=pl.Series(scores[hyp["bench_row"].to_numpy()]).fill_nan(-np.inf))
    slots = h.sort("qid", "release", descending=[False, True]).with_columns(i=pl.int_range(pl.len()).over("qid"))
    order = h.sort("qid", "m", descending=[False, True]).with_columns(i=pl.int_range(pl.len()).over("qid"))
    filled = order.select("qid", "i", "bench_row").join(slots.select("qid", "i", value="release"), on=["qid", "i"])
    out = release.copy()
    out[filled["bench_row"].to_numpy()] = filled["value"].to_numpy()
    return out


def hybrid_read(out: Path, bench: Bench, hyp: pl.DataFrame, cells: pl.DataFrame, reader: Reader) -> dict:
    """`slot_fill` of every saved variant's scores against the release: RR and paired contrasts (hybrid.json)."""
    release = bench.rows["release"]
    rr = {"release": reader.rr(release)}
    for path in sorted(out.glob("scores_*.npy")):
        name = path.stem.removeprefix("scores_")
        if name.startswith("hybrid_"):
            continue
        filled = slot_fill(release, hyp, np.load(path))
        np.save(out / f"scores_hybrid_{name}.npy", filled)
        rr[f"hybrid_{name}"] = reader.rr(filled)
    report = {"rr": {k: float(v.mean()) for k, v in rr.items()},
              "contrasts": {f"{k} - release": paired(v, rr["release"], cells) for k, v in rr.items() if k != "release"}}
    receipt.write(out / "hybrid.json", report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", help="variant:formula|panel subset of TASKS (default: all)")
    ap.add_argument("--hybrid-only", action="store_true", help="only re-read the saved scores through slot_fill")
    args = ap.parse_args()
    if args.hybrid_only:
        data = Path(json.loads((args.pack / "binding.json").read_text())["request"]["data"])
        bench = Bench(args.pack / "dev", data)
        items, hyp, _ = build(bench, data)
        report = hybrid_read(args.out, bench, hyp, items.queries, Reader(bench))
        print(json.dumps(report["rr"], indent=1))
        return
    tasks = TASKS if not args.tasks else [tuple(t.split(":")) for t in args.tasks]
    threadpool_limits(8)
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope(whole=True) as scope:
        data = Path(json.loads((args.pack / "binding.json").read_text())["request"]["data"])
        bench = Bench(args.pack / "dev", data)
        items, hyp, _ = build(bench, data)
        reader = Reader(bench)
        total = len(bench.rows["key"])
        cells = items.queries
        release = bench.rows["release"]
        rr = {"release": reader.rr(release), "no_insert": reader.rr(np.where(bench.rows["written"], np.nan, release))}
        if not np.allclose(rr["release"], reader.baseline["release"].to_numpy()):
            raise ValueError("the release read differs from the bench's")
        absent = np.bincount(items.cat_q, items.cat_y, len(cells)) == 0
        hyp_truth = np.bincount(items.w_q, items.w_y, len(cells)) > 0
        report = {"queries": len(cells), "truth_not_member": int(absent.sum()), "truth_in_hypotheses": int(hyp_truth.sum()),
                  "hypotheses": int(len(items.w_q)), "members": int(len(items.cat_q)), "variants": {}}
        per_query = cells.with_columns(absent=pl.Series(absent), truth_in_hyp=pl.Series(hyp_truth))
        with ProcessPoolExecutor(WORKERS, mp.get_context("forkserver"), initializer=_threads,
                                 initargs=(WORKER_THREADS,)) as pool:
            jobs = {(f"{v}" if s == "formula" else f"{v}_lopo"): pool.submit(run_task, items, hyp, v, s) for v, s in tasks}
            work = {name: job.result() for name, job in jobs.items()}
        for name, fit in work.items():
            report.setdefault("worker_usage", {})[name] = fit.pop("usage")
            scores = row_scores(items, total, fit["lp_cat"], fit["lp_w"])
            np.save(args.out / f"scores_{name}.npy", scores)
            rr[name] = reader.rr(scores)
            per_query = per_query.with_columns(pl.Series(f"absent_{name}", fit["absent"]),
                                               pl.Series(f"nll_{name}", fit["nll"]))
            report["variants"][name] = {"heldout_nll": float(np.mean(fit["nll"])), "auc_absent": auc(fit["absent"], absent),
                                        "fits": fit["fits"], "calibration": calibration(fit["absent"], absent, cells)}
        for name, values in rr.items():
            per_query = per_query.with_columns(pl.Series(f"rr_{name}", values))
        per_query.write_parquet(args.out / "per_query.parquet")
        report["contrasts"] = {f"{a} - {b}": paired(rr[a], rr[b], cells) for a, b in CONTRASTS if a in rr and b in rr}
        report["rr"] = {k: float(v.mean()) for k, v in rr.items()}
        report["hybrid"] = hybrid_read(args.out, bench, hyp, cells, reader)["rr"]
        report["usage"] = scope.report()
    receipt.write(args.out / "result.json", report)
    print(json.dumps({"rr": report["rr"], "nll": {k: v["heldout_nll"] for k, v in report["variants"].items()},
                      "auc": {k: v["auc_absent"] for k, v in report["variants"].items()}}, indent=1))


if __name__ == "__main__":
    main()
