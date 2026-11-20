"""Background centring of the existing scorers (c2's writer, fwd-v2) on W1's served truth-formula groups.

    PYTHONPATH=src python scripts/c2rank/background.py bank OUT            # CPU: bags and the groups' rows
    PYTHONPATH=src python scripts/c2rank/background.py score OUT CHUNK     # GPU (mlq): writer + forward of a chunk
    PYTHONPATH=src python scripts/c2rank/background.py read OUT            # CPU: RR under each centring

Question (lead, Astra): how much of a scorer's C2 failure is a per-structure offset, and which normaliser removes it.
For each eval query with a listed truth, every row of the truth-formula group of W1's list is scored against the
query's own spectra (bag 0, a re-read of the served values) and against up to K background bags: the spectra of
another corpus molecule of the same formula, one per query spectrum, matched on adduct (then instrument domain,
then nearest CE). A bag that cannot match some query spectrum on adduct fills that slot with the molecule's
same-polarity spectrum nearest in CE (tier 2; tier 1 matches every slot). Background molecules exclude the query's
truth; a candidate's own bag (same InChIKey-14) is left out of its normaliser.

Centrings read (`read`): b = 0, b = mean_bg X, b = logmeanexp_bg X (a calibrated log density ratio integrates to 1
over spectra, so logmeanexp is its normaliser; mean_bg X = -KL is not, and favours selective graphs), and the
structure-only placebo (c2's prior, b = writer_prior: pmi). Two-sided reads: the truth's RR in its group (the list
side), and the query bag's rank among the truth's bags (the spectrum side).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
HEAD = ROOT / "data/tmp/c2rank_20261119/headroom"
C2 = ROOT / "runs/aligned/c2"
FWD = ROOT / "runs/forward/v2/best.pt"
CANDS = ROOT / "data/aligned/cands_w1_all"
K = 8
CHUNK_ROWS = 600_000


def bank(out: Path) -> None:
    from casmi import usage
    from casmi.spectra import SpectrumStore

    rng = np.random.default_rng(0)
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        q = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid")
        s = pl.read_parquet(HEAD / "serving.parquet", columns=["qid", "ik14", "is_true", "rank_score", "group", "smiles", "tf",
                                                               "c2_canon", "c2_prior", "fwd_readout", "joint_mean"])
        rows = s.filter("group").drop("group")
        st = SpectrumStore()
        meta = st.meta.select("mol_id", "adduct_id", "domain", "high_res", "mode").with_row_index("sid").with_columns(
            ce=pl.Series(np.nanmean(np.where(np.isnan(st.ce), np.nan, st.ce), axis=1)).fill_nan(None))
        struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "formula", "key"])
        donors = (meta.filter(pl.col("adduct_id") >= 0, "high_res").join(struct, on="mol_id")
                  .with_columns(bag_ik14=pl.col("key").str.slice(0, 14)))
        by_formula = {f: g for (f,), g in donors.group_by("formula")}
        evals = set(q["mol_id"].to_list())
        listed = rows.select("qid").unique()
        qq = q.join(listed, on="qid").sort("qid")
        bags, stats = [], {"queries": qq.height}
        for qid, mol, formula, spectra in qq.select("qid", "mol_id", "formula", "spectra").iter_rows():
            sp = [int(x) for x in spectra if st.adduct_id[x] >= 0]
            bags.append((qid, 0, int(mol), None, 1, sp, False))
            g = by_formula.get(formula)
            if g is None or not sp:
                continue
            g = g.filter(pl.col("mol_id") != mol)
            cand = []
            for (m,), d in g.group_by("mol_id"):
                ad, dom, ce, mode = (d[c].to_numpy() for c in ("adduct_id", "domain", "ce", "mode"))
                ce = np.where(np.isnan(ce.astype(np.float64)), 1e3, ce)
                used, slots, tier = set(), [], 1
                for x in sp:
                    xce = float(meta["ce"][x]) if meta["ce"][x] is not None else 1e3
                    same = ad == st.adduct_id[x]
                    if not same.any():
                        tier = 2
                        same = mode == meta["mode"][x]
                        if not same.any():
                            tier = 3
                            break
                    cost = np.where(same, 0, 1e9) + np.where(dom == meta["domain"][x], 0, 1e4) + np.abs(ce - xce) \
                        + np.array([1e6 if i in used else 0 for i in range(len(ad))])
                    i = int(np.argmin(cost))
                    used.add(i)
                    slots.append(int(d["sid"][i]))
                if tier < 3:
                    cand.append((tier, rng.random(), int(m), d["bag_ik14"][0], slots))
            cand.sort()
            for b, (tier, _, m, ik, slots) in enumerate(cand[:K], start=1):
                bags.append((qid, b, m, ik, tier, slots, m in evals))
        bags = pl.DataFrame(bags, schema=["qid", "bag", "mol_id", "bag_ik14", "tier", "spectra", "eval_mol"], orient="row")
        bags = bags.with_row_index("bid")
        bags.write_parquet(out / "bags.parquet")
        rows.write_parquet(out / "rows.parquet")
        nb = bags.group_by("qid").agg(nb=pl.len() - 1)
        r = rows.group_by("qid").agg(n=pl.len()).join(nb, on="qid")
        stats |= {"bags": bags.height, "background_bags": int((bags["bag"] > 0).sum()),
                  "tier1": int((bags["tier"] == 1).sum() - qq.height), "tier2": int((bags["tier"] == 2).sum()),
                  "eval_mol_bags": int(bags["eval_mol"].sum()), "group_rows": rows.height,
                  "reads": int((r["n"] * (r["nb"] + 1)).sum())}
    stats["scope"] = scope.report()
    (out / "bank.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def reads(out: Path) -> pl.DataFrame:
    """Every (bid, group row) read, in chunk order: contiguous bids."""
    bags = pl.read_parquet(out / "bags.parquet", columns=["bid", "qid"])
    rows = pl.read_parquet(out / "rows.parquet", columns=["qid", "ik14", "smiles", "tf"])
    return bags.join(rows, on="qid").sort("bid", maintain_order=True)


def chunks(out: Path) -> list[tuple[int, int]]:
    n = pl.read_parquet(out / "bags.parquet", columns=["bid", "qid"]).join(
        pl.read_parquet(out / "rows.parquet", columns=["qid"]).group_by("qid").agg(n=pl.len()), on="qid").sort("bid")
    cum = np.cumsum(n["n"].to_numpy())
    part = (cum - 1) // CHUNK_ROWS
    bid = n["bid"].to_numpy()
    return [(int(bid[part == k].min()), int(bid[part == k].max())) for k in range(int(part.max()) + 1)]


def score(out: Path, k: int) -> None:
    import torch

    from casmi import usage
    from casmi.aligned.pack import Acquired
    from casmi.aligned.score import Candidates, ListReader, _cuda, plan
    from casmi.denovo.tokens import Vocab
    from casmi.forward.score import candidate_store, load_model, score_items
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore

    start = time.monotonic()
    # k < 0: the cost profile, every 20th bag (a sample across pools and bag kinds)
    pick = (pl.col("bid") % 20 == 0) if k < 0 else pl.col("bid").is_between(*chunks(out)[k])
    check = len(sys.argv) > 4 and sys.argv[4] == "check"  # a second read of a chunk beside the first (path check)
    t = reads(out).filter(pick)
    bags = pl.read_parquet(out / "bags.parquet").filter(pick)
    name = "profile" if k < 0 else (f"check_{k:02d}" if check else f"scores_{k:02d}")
    st = SpectrumStore()
    report: dict = {"chunk": k, "bags": bags.height, "reads": t.height}
    with usage.Scope() as scope:
        # the writer: c2's run, each bag's spectra as a query (canonical spellings of cands_w1_all)
        model, state, device = _cuda(C2)
        vocab = Vocab(tuple(state["vocab"]))
        sp = bags["spectra"].to_list()
        flat = np.concatenate([np.asarray(x, np.int64) for x in sp])
        edges = np.cumsum([0, *(len(x) for x in sp)])
        acq = Acquired.of(st, flat, vocab)
        own = {int(b): np.arange(a, c) for b, a, c in zip(bags["bid"], edges[:-1], edges[1:], strict=True)}
        store = Candidates(CANDS)
        c = store.rows(t["ik14"])
        ok = store.canonical[c]
        formula = formula_counts(t["tf"].to_list())
        bid = t["bid"].to_numpy()
        tw = t.filter(pl.Series(ok))
        bw = bid[ok]
        bounds = np.flatnonzero(np.r_[True, bw[1:] != bw[:-1], True])
        reader = ListReader(model, device, prior=False)
        tic = time.monotonic()
        with torch.inference_mode():
            sc = reader.read(plan(acq, model.config, store, c[ok], bounds, [own[int(b)] for b in bw[bounds[:-1]]],
                                  formula[ok], random=False))
        writer = np.full(t.height, np.nan)
        writer[ok] = sc["writer_canon"]
        report |= {"writer_gpu_s": reader.gpu_s, "writer_s": time.monotonic() - tic, "writer_batches": reader.batches}
        del reader, model
        torch.cuda.empty_cache()
        # fwd-v2: summed log-likelihood over each bag's spectra. One item per (query, candidate) holding every bag's
        # spectra, read per spectrum: the candidate's graph is collated once per 4 spectra, not once per bag.
        tic = time.monotonic()
        fmodel, fcfg = load_model(FWD, torch.device("cuda"))
        u = t.select("qid", "ik14", "smiles").unique(["qid", "ik14"], maintain_order=True).with_row_index("item")
        mstore, mol = candidate_store(u["smiles"].to_list(), 8)
        ok_m = mstore.status[mol] != 2
        by_q = {int(q_): (np.repeat(np.asarray(b_, np.int64), [len(x) for x in s_]), [int(y) for x in s_ for y in x])
                for q_, b_, s_ in bags.group_by("qid").agg(pl.col("bid"), pl.col("spectra")).iter_rows()}
        keep = np.flatnonzero(ok_m)
        q_of = u["qid"].to_numpy()
        items = [(int(mol[i]), by_q[int(q_of[i])][1]) for i in keep]
        ll, ex = score_items(fmodel, mstore, st, items, fcfg, workers=8, per_spectrum=True)
        slot_bid = np.concatenate([by_q[int(q_of[i])][0] for i in keep]) if len(keep) else np.zeros(0, np.int64)
        slot_item = np.repeat(keep, [len(s_) for _, s_ in items])
        f = (pl.DataFrame({"item": slot_item.astype(np.uint32), "bid": slot_bid, "ll": ll, "ex": ex})
             .group_by("item", "bid").agg(fwd_ll=pl.col("ll").sum(), fwd_explained=pl.col("ex").mean())
             .join(u.select("item", "ik14"), on="item").drop("item"))
        report |= {"forward_s": time.monotonic() - tic, "forward_items": len(items), "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        t.select("bid", "ik14").with_columns(pl.Series("writer", writer).fill_nan(None)).join(
            f.with_columns(pl.col("bid").cast(t["bid"].dtype)), on=["bid", "ik14"], how="left").write_parquet(out / f"{name}.parquet")
    report |= {"seconds": time.monotonic() - start, "scope": scope.report(), "main": usage.process()}
    (out / f"{name}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def lme(x: np.ndarray, axis: int) -> np.ndarray:
    m = np.nanmax(x, axis=axis, keepdims=True)
    return (m + np.log(np.nanmean(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)


def read(out: Path) -> None:
    import warnings

    sys.path.insert(0, str(Path(__file__).parent))
    from headroom import rr_reorder

    from casmi import usage

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    with usage.Scope() as scope:
        bags = pl.read_parquet(out / "bags.parquet", columns=["bid", "qid", "bag", "bag_ik14", "tier"])
        sc = pl.concat([pl.read_parquet(p) for p in sorted(out.glob("scores_*.parquet"))]).join(bags, on="bid")
        rows = pl.read_parquet(out / "rows.parquet", columns=["qid", "ik14", "is_true", "c2_canon", "c2_prior", "fwd_readout"])
        q = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid").select("qid", "pool", "cls")
        arms = {}
        rng = np.random.default_rng(0)
        for x in ("writer", "fwd_ll"):
            own = sc.filter(pl.col("bag") == 0).select("qid", "ik14", pl.col(x).alias("own"))
            bg = (sc.filter(pl.col("bag") > 0, pl.col("bag_ik14") != pl.col("ik14")).group_by("qid", "ik14")
                  .agg(pl.col(x).drop_nulls().alias("v")))
            t = rows.select("qid", "ik14").join(own, on=["qid", "ik14"], how="left").join(bg, on=["qid", "ik14"], how="left")
            v = t["v"].to_list()
            mean = np.array([np.mean(a) if a else np.nan for a in v])
            lmx = np.array([lme(np.asarray(a, np.float64), 0) if a else np.nan for a in v])
            o = t["own"].to_numpy().astype(np.float64)
            # noise placebo: the normaliser of a random other row of the same query (structure-unrelated offset)
            perm = t.with_row_index("i").with_columns(j=pl.col("i").shuffle(seed=0).over("qid"))["j"].to_numpy()
            arms[f"{x}"] = o
            arms[f"{x}-mean"] = np.where(np.isfinite(mean), o - mean, o)
            arms[f"{x}-lme"] = np.where(np.isfinite(lmx), o - lmx, o)
            arms[f"{x}-shuf"] = np.where(np.isfinite(mean[perm]), o - mean[perm], o)
            arms[f"{x}_nb"] = np.array([len(a) if a else 0 for a in v])
            # spectrum side: share of the row's background bags its own bag beats
            arms[f"{x}_side"] = np.array([np.mean(oo > np.asarray(a)) if a and np.isfinite(oo) else np.nan for oo, a in zip(o, v, strict=True)])
        r = rows.with_columns(**{k: pl.Series(v).fill_nan(None) if v.dtype.kind == "f" else pl.Series(v) for k, v in arms.items()},
                              c2_pmi=pl.col("c2_canon") - pl.col("c2_prior"))
        r.write_parquet(out / "centred.parquet")
        # the check that bag 0 re-reads the served values
        chk = r.select(pl.corr("writer", "c2_canon").alias("writer~c2_canon"), (pl.col("writer") - pl.col("c2_canon")).abs().max().alias("max_abs_diff"))
        print(chk)
        serv = pl.read_parquet(HEAD / "serving.parquet", columns=["qid", "ik14", "is_true", "mkey", "rank_score", "group", "tf"])
        serv = serv.join(r.drop("is_true", "c2_canon", "c2_prior", "fwd_readout"), on=["qid", "ik14"], how="left").join(
            rows.select("qid", "ik14", "c2_canon", "c2_prior", "fwd_readout"), on=["qid", "ik14"], how="left").with_columns(
            c2_pmi=pl.col("c2_canon") - pl.col("c2_prior"))
        nbq = r.group_by("qid").agg(nb=pl.col("writer_nb").max())
        res = q.join(nbq, on="qid")
        cols = ["c2_canon", "c2_pmi", "writer", "writer-mean", "writer-lme", "writer-shuf",
                "fwd_readout", "fwd_ll", "fwd_ll-mean", "fwd_ll-lme", "fwd_ll-shuf"]
        res = res.join(rr_reorder(serv, None).select("qid", rr_W1="rr"), on="qid", how="left")
        for c in cols:
            res = res.join(rr_reorder(serv, c).select("qid", pl.col("rr").alias(f"rr_{c}")), on="qid", how="left")
        side = r.drop("is_true").join(serv.select("qid", "ik14", "is_true"), on=["qid", "ik14"]).filter("is_true").group_by("qid").agg(w_side=pl.col("writer_side").mean(), f_side=pl.col("fwd_ll_side").mean())
        res = res.join(side, on="qid", how="left")
        arb = pl.read_parquet(HEAD / "arbiter.parquet", columns=["qid", "w1_right", "c2_right", "w"])
        res = res.join(arb, on="qid", how="left").with_columns(
            cell=pl.when(pl.col("w1_right") & pl.col("c2_right")).then(pl.lit("both_right")).when("w1_right").then(pl.lit("w1_only"))
            .when("c2_right").then(pl.lit("c2_only")).otherwise(pl.lit("both_wrong")))
        res.write_parquet(out / "rr.parquet")
        pl.Config.set_tbl_rows(60)
        pl.Config.set_tbl_cols(30)
        pl.Config.set_tbl_width_chars(300)
        rc = [c for c in res.columns if c.startswith("rr_")]
        for name, f in (("all listed queries (no bag: b = 0)", pl.lit(True)), ("queries with >= 4 background bags", pl.col("nb") >= 4)):
            print(name)
            print(res.filter(f).group_by("pool", "cls").agg(pl.len(), nb=pl.col("nb").mean(), *[pl.col(c).mean().round(3) for c in rc],
                                                             w_side=pl.col("w_side").mean().round(3), f_side=pl.col("f_side").mean().round(3)).sort("pool", "cls"))
        print("C2 by W1 x c2 cell (queries with >= 4 bags)")
        print(res.filter(pl.col("cls") == "C2", pl.col("nb") >= 4).group_by("pool", "cell").agg(pl.len(), *[pl.col(c).mean().round(3) for c in rc])
              .sort("pool", "cell"))
        jw = res.filter(pl.col("cls") == "C2", pl.col("w").is_not_null(), pl.col("nb") >= 4)
        print("C2 np+pub judge-weighted (>= 4 bags):", {c: round(float((jw["w"] * jw[c]).sum() / jw["w"].sum()), 4) for c in rc})
    print(scope.report())


def main() -> None:
    stage, out = sys.argv[1], Path(sys.argv[2])
    if stage == "bank":
        bank(out)
    elif stage == "chunks":
        print(json.dumps(chunks(out)))
    elif stage == "score":
        score(out, int(sys.argv[3]))
    elif stage == "read":
        read(out)
    else:
        raise SystemExit(f"unknown stage {stage}")


if __name__ == "__main__":
    main()
