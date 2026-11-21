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
   PMI = q - q(formula alone) (`data/aligned/c2tables/v1/eval` tok column 1). The prior and A′ are kept on the rows
   serving reads them on: W1's formula and the writes. Every feature is a within-query gap to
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
from casmi.absent import slotfill
from casmi.bench import Bench
from casmi.gate import model
from casmi.gate.data import GROUPS, MANIFEST, Items, load
from casmi.gate.run import (
    SPLITS,
    WORKER_THREADS,
    WORKERS,
    Reader,
    _threads,
    auc,
    calibration,
    choose_l2,
    lists_for,
    paired,
    row_scores,
)

F0 = Path("eval_lists/v1/f0_step4737/scores.parquet")
APRIME = Path("eval_lists/v1/q_aprime_step15000/scores.parquet")
C2TABLES = Path("aligned/c2tables/v1/eval")
# The writer release whose answers the dev lists hold (eval_lists/v1/build.json binds its header): the slot fill's
# features are of its stage, so the weights may serve only a release of the same stage (`slotfill.check_stage`)
RELEASE_HEADER = Path("kaggle/casmi-writer-c2-insert/casmi-writer.json")
LISTS_BUILD = Path("eval_lists/v1/build.json")

# Hypothesis features (columns of `Evidence.hyp`), all within-query.
HYP = {
    "kind": ("is_write", "generated"),
    "writer": ("q_gap", "sampled_gap", "log_w_rank"),
    "pmi": ("pmi_gap", "pmi_missing"),
    "w1": ("s_gap", "log_rank_w1"),
    "indep": ("f0_gap", "f0_rank", "f0_missing", "a_gap", "a_rank", "a_missing"),
    "f0": ("f0_gap", "f0_rank", "f0_missing"),
    "aprime": ("a_gap", "a_rank", "a_missing"),
}
INDEP_QUERY = ("i_f0_margin", "i_a_margin", "i_pmi_margin", "i_f0_head", "i_a_head")
NOMEM = tuple(c for name, g in GROUPS.items() if name != "membership" for c in g)
NOWRITER = tuple(c for name, g in GROUPS.items() if name not in ("membership", "writer") for c in g)

# variant -> (hypothesis feature families, query evidence columns)
VARIANTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "writer_only": (("kind", "writer", "w1"), NOMEM),
    "indep": (("kind", "writer", "pmi", "w1", "indep"), NOMEM + INDEP_QUERY),
    "indep_noc2": (("kind", "w1", "indep"), NOWRITER + ("i_f0_margin", "i_a_margin", "i_f0_head", "i_a_head")),
    # which independent scorer serving needs: each alone beside c2's own evidence
    "indep_noa": (("kind", "writer", "pmi", "w1", "f0"), NOMEM + ("i_f0_margin", "i_pmi_margin", "i_f0_head")),
    "indep_nof0": (("kind", "writer", "pmi", "w1", "aprime"), NOMEM + ("i_a_margin", "i_pmi_margin", "i_a_head")),
}
TASKS = [(v, s) for v in VARIANTS for s in ("formula", "panel")]
CONTRASTS = (*((f"{v}{s}", "release") for v in VARIANTS for s in ("", "_lopo")),
             ("indep", "writer_only"), ("indep_lopo", "writer_only_lopo"), ("indep", "indep_noc2"),
             ("indep_lopo", "indep_noc2_lopo"), ("indep", "indep_noa"), ("indep_lopo", "indep_noa_lopo"), ("indep", "indep_nof0"),
             ("indep_lopo", "indep_nof0_lopo"), ("no_insert", "release"))


def evidence(bench: Bench, data: Path, gaps: Path | None = None) -> pl.DataFrame:
    """One row per packed bench row the release ordered: membership, provenance and independent scores. `gaps`
    (qid, drawing_id, a, prior): the serve path's A' and prior of served-formula rows the archived tables lack (c2tables
    holds key-rep drawings alone), so that the fit sees the coverage serving has."""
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
              .select("qid", "prow", "generated", "in_chosen_formula",
                      member=pl.col("in_pubchem") | pl.col("in_coconut") | pl.col("in_lotus"))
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
    pairs = pairs.with_columns(pl.col("qid").cast(pl.Int64), prior=pl.Series(prior)).unique(
        ["qid", "drawing_id"], keep="first", maintain_order=True)

    e = (frame.join(listed, on=["qid", "prow"], how="left").join(written, on=["qid", "drawing_id"], how="left")
         .join(f0, on=["qid", "drawing_id"], how="left").join(ap, on=["qid", "drawing_id"], how="left")
         .join(pairs, on=["qid", "drawing_id"], how="left"))
    if e.height != frame.height:
        raise ValueError("an evidence join duplicated bench rows")
    if e.filter(~pl.col("written"))["member"].null_count():
        raise ValueError("listed bench rows missing from the manifest")
    if e.filter(pl.col("written"))["w_rank"].null_count():
        raise ValueError("written bench rows missing from the manifest's admitted writes")
    # Coverage as serving has it: c2's prior and A′ on rows of W1's formula and on writes (all written under it).
    # c2tables also holds the truth formula's rows where it is not W1's (50 dev queries), which would make
    # `pmi_missing` mark the truth's formula.
    served_formula = pl.col("written") | pl.col("in_chosen_formula").fill_null(False)
    if gaps is not None:
        g = pl.read_parquet(gaps).select(pl.col("qid").cast(pl.Int64), pl.col("drawing_id").cast(e.schema["drawing_id"]),
                                         gap_a="a", gap_prior="prior")
        e = e.join(g, on=["qid", "drawing_id"], how="left", validate="m:1").with_columns(
            a=pl.coalesce("a", "gap_a"), prior=pl.coalesce("prior", "gap_prior")).drop("gap_a", "gap_prior")
    e = e.with_columns(pl.col("member", "generated").fill_null(False),
                       prior=pl.when(served_formula).then("prior"), a=pl.when(served_formula).then("a"))
    # the bench stores W1's fused score as NaN on writes; `features` reads NaN as missing
    return slotfill.features(e)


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


def build(bench: Bench, data: Path, gaps: Path | None = None) -> tuple[Items, pl.DataFrame, pl.DataFrame]:
    """The gate's items re-partitioned: catalogue = database members, hypotheses = edit products + admitted writes.
    Returns the base items (hypothesis features unset), the hypothesis evidence frame and the query evidence."""
    base = load(bench, data)
    e = evidence(bench, data, gaps)
    nq = len(bench.queries)
    truth = np.asarray(bench.queries["truth_key"].fill_null("").to_numpy(), dtype="S14")
    e = e.with_columns(y=pl.Series(bench.rows["key"][e["bench_row"].to_numpy()] == truth[e["qid"].to_numpy()]))
    cat = e.filter(pl.col("member") & ~pl.col("written")).sort("qid", "rank")
    hyp = e.filter("hyp").sort("qid", "rank")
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
    return replace(items, w_x=slotfill.design(hyp, names)), names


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
    """The release's slots with the hypothesis slots refilled in model order (`slotfill.refill`).

    Which positions of a query's list hold a catalogue member and which a hypothesis stays the release's; the
    hypotheses (`hyp`: bench_row, qid) take those positions in the order of `scores`. Only the within-hypothesis
    order changes, so the channel split, which a placement model fitted on other labs does not transfer, is kept."""
    rows = hyp["bench_row"].to_numpy()
    out = release.copy()
    out[rows] = slotfill.refill(hyp["qid"].to_numpy(), release[rows], np.ones(len(rows), bool), scores[rows])
    return out


def release_stage(data: Path) -> dict:
    """The stage arguments (`slotfill.STAGE`) of the writer release the dev lists were made from."""
    header = data / RELEASE_HEADER
    inputs = json.loads((data / LISTS_BUILD).read_text())["inputs"]
    bound = next((v for k, v in inputs.items() if Path(k).resolve() == header.resolve()), {})  # any spelling of the path
    if bound.get("sha256") != receipt.file_digest(header)["sha256"]:
        raise ValueError(f"{LISTS_BUILD} does not bind {header} as it is")
    arguments = json.loads(header.read_text())["arguments"]
    return {k: arguments[k] for k in slotfill.STAGE}


def fit_weights(items: Items, hyp: pl.DataFrame, e: pl.DataFrame, bench: Bench, variant: str,
                reader: Reader, inputs: dict) -> tuple[slotfill.Weights, dict]:
    """The ship fit: `variant` on every dev query, L2 by the formula folds, exported as `slotfill.Weights`. Parity:
    the model's own hypothesis log-probabilities and `slotfill.serve` on the raw evidence must give the same slot
    fill, row for row. `inputs` (the release `stage`, the evidence's `gaps` receipt) go into the weights' provenance."""
    families, columns = VARIANTS[variant]
    items, names = with_features(items, hyp, families)
    folds = items.queries["fold"].to_numpy()
    every = np.ones(len(folds), bool)
    lists = lists_for(items, columns, every)
    l2, inner = choose_l2(lists, folds, every)
    p, info = model.fit(lists, l2)
    w_x = items.w_x
    wmu, wsd = w_x.mean(0), w_x.std(0)
    raw = e.select(*slotfill.RAW, "bench_row").with_columns(pl.col("generated").cast(pl.Boolean))
    w = slotfill.Weights.of(variant, names, p.theta_w, wmu, wsd, l2,
                            {"bench": str(bench.path), "queries": int(len(folds)), "hypotheses": int(len(items.w_q)),
                             "inner_nll": inner, "fit": info, "columns": list(columns), **inputs})
    release = bench.rows["release"]
    lp = model.log_probs(p, lists)
    model_scores = row_scores(items, len(release), np.full(len(items.cat_q), np.nan), lp.w)
    via_model = slot_fill(release, hyp, model_scores)
    served = slotfill.serve(raw, w)
    via_serve = release.copy()
    via_serve[served["bench_row"].to_numpy()] = served["slot_fill"].to_numpy()
    rows = e["bench_row"].to_numpy()
    m_serve = np.full(len(release), np.nan)
    m_serve[served["bench_row"].to_numpy()] = served["m"].fill_null(np.nan).to_numpy()
    h = hyp["bench_row"].to_numpy()
    # per query, the model's logit and the served score differ by a constant: check it
    d = pl.DataFrame({"qid": hyp["qid"], "d": lp.w - m_serve[h]}).group_by("qid").agg(spread=pl.col("d").max() - pl.col("d").min())
    differs = via_model[rows] != via_serve[rows]
    if differs.any() or not d["spread"].max() < 1e-6:
        raise AssertionError(f"slot fill: the served weights disagree with the fitted model ({int(differs.sum())} rows; "
                             f"logit less score varies by up to {d['spread'].max():.3g} within a query)")
    rr_model, rr_serve = reader.rr(via_model), reader.rr(via_serve)
    report = {"variant": variant, "l2": l2, "names": list(names), "coef": dict(zip(names, w.coef, strict=True)),
              "theta_w": dict(zip(names, w.theta_w, strict=True)),
              "parity": {"rows": int(len(rows)), "slot_fill_differs": int((via_model[rows] != via_serve[rows]).sum()),
                         "queries_differing": int(len(np.unique(e["qid"].to_numpy()[via_model[rows] != via_serve[rows]]))),
                         "logit_minus_score_spread_max": float(d["spread"].max()),
                         "rr_model": float(rr_model.mean()), "rr_serve": float(rr_serve.mean())},
              "in_sample": {"rr_release": float(reader.rr(release).mean()), "rr_slot_fill": float(rr_serve.mean())}}
    return w, report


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
    ap.add_argument("--gaps", type=Path, help="the serve path's A' and prior of the rows the archived tables lack "
                    "(qid, drawing_id, a, prior), filled into the evidence")
    ap.add_argument("--fit", nargs="+", metavar="VARIANT", help="fit VARIANT on every dev query and export its serving "
                    "weights (weights_VARIANT.json) with a parity read (fit_VARIANT.json)")
    args = ap.parse_args()
    if args.fit:
        threadpool_limits(8)
        args.out.mkdir(parents=True, exist_ok=True)
        data = Path(json.loads((args.pack / "binding.json").read_text())["request"]["data"])
        bench = Bench(args.pack / "dev", data)
        items, hyp, e = build(bench, data, args.gaps)
        reader = Reader(bench)
        inputs = {"stage": release_stage(data),
                  "gaps": None if args.gaps is None else {"path": str(args.gaps.resolve()), **receipt.file_digest(args.gaps)}}
        for variant in args.fit:
            with usage.Scope() as scope:
                w, report = fit_weights(items, hyp, e, bench, variant, reader, inputs)
            w.save(args.out / f"weights_{variant}.json")
            receipt.write(args.out / f"fit_{variant}.json", report | {"usage": scope.report()})
            print(json.dumps(report["parity"] | report["in_sample"]), flush=True)
        return
    if args.hybrid_only:
        data = Path(json.loads((args.pack / "binding.json").read_text())["request"]["data"])
        bench = Bench(args.pack / "dev", data)
        items, hyp, _ = build(bench, data, args.gaps)
        report = hybrid_read(args.out, bench, hyp, items.queries, Reader(bench))
        print(json.dumps(report["rr"], indent=1))
        return
    tasks = TASKS if not args.tasks else [tuple(t.split(":")) for t in args.tasks]
    threadpool_limits(8)
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope(whole=True) as scope:
        data = Path(json.loads((args.pack / "binding.json").read_text())["request"]["data"])
        bench = Bench(args.pack / "dev", data)
        items, hyp, _ = build(bench, data, args.gaps)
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
