"""Activation-level reading of the per-peak forward readouts on their own stage-2 training tables (GPU job).

Runs on the frozen W1 tree (`data/tmp/fcp_transfer_v3/w1_source/src`, the submitted readout code) put first on
sys.path. Lists: C = W1 guided stage 1 (v3_frag inverse) top 500; A2 = mined8x guided stage 1 top 500. Peak
densities: the union dump (W1 rows bit for bit plus A2's extra rows), forward v2.

1. Reproduce the logged out-of-fold weighted within-shortlist MRR (g on C: .3556, mined8x_g on A2: .3577).
2. Cross-application (g on A2, mined8x_g on C) and g-vs-mined8x_g agreement on one list.
3. Input attribution: score decomposition (a*fwd_ll vs per-peak term), per-feature mean replacement, partial
   dependence of the per-peak term on the relative-density input, saturation of the bounded inputs.
4. Candidate-list dependence with fixed per-peak densities: (a) features from each candidate's own-formula
   group only; (b) the same candidates scored in the C context vs the A2 context (intersection); (c) list
   truncated to the stage-1 top 100; (d) best-supported non-truth candidate per peak removed (top fwd_ll
   decoy dropped). Measures: truth-vs-other pairwise reversals among retained candidates, retained-list RR.

Outputs data/tmp/weight_space_20261108/forward/readout_probe/{results.json, pdp.npz}.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data/tmp/fcp_transfer_v3/w1_source/src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

import casmi  # noqa: E402
from casmi.eval.report import query_weights, truth_popularity  # noqa: E402
from casmi.forward.readout import PeakTable, load_readouts, peak_rows  # noqa: E402
from casmi.queries import read_queries  # noqa: E402
from casmi.rank import KEYS, query_folds, stage2_shortlist  # noqa: E402

assert "w1_source" in casmi.__file__, casmi.__file__
OUT = ROOT / "data/tmp/weight_space_20261108/forward/readout_probe"
E = ROOT / "data/eval_v2g"
W2 = ROOT / "data/tmp/w2_p1_20261022"
PEAKS = W2 / "peaks/fwd_v2_union"
FWD = W2 / "scores/fwd_v2_pk_union.parquet"
LISTS = {"C": E / "ranked_v3_frag_hn_nosid.parquet", "A2": W2 / "ranked_mined8x_hn_nosid_g.parquet"}
READOUTS = {"g": ROOT / "data/models/readout_fwd_v2_g.pt", "mined8x_g": W2 / "models/readout_fwd_v2_mined8x_g.pt"}
DEV = torch.device("cuda")


def load_list(name: str, queries: pl.DataFrame, formula: pl.DataFrame):
    full, short = stage2_shortlist(E / "pool.parquet", LISTS[name], 500)
    weights = dict(query_weights(queries, truth_popularity(full), pools={"np": 1.0, "pub": 1.0}).iter_rows())
    stage1 = pl.read_parquet(LISTS[name], columns=[*KEYS, "rank_score"])
    cands = full.filter(pl.Series(short)).select(*KEYS, "is_true")
    uq = cands["qid"].unique().sort()
    fold = query_folds(len(uq), 5)
    cands = cands.join(pl.DataFrame({"qid": uq, "q": np.arange(len(uq))}), on="qid")
    cands, scored = peak_rows(cands, pl.read_parquet(FWD, columns=[*KEYS, "fwd_ll"]), PEAKS)
    scored = scored.join(formula, on=KEYS, how="left").join(stage1, on=KEYS, how="left")
    assert scored.height == scored.unique(KEYS).height
    table = PeakTable(PEAKS, scored, len(uq), DEV)
    weight = np.array([weights.get(q, 0.0) for q in uq.to_list()])
    has_truth = np.zeros(len(uq), bool)
    has_truth[scored.filter(pl.col("is_true"))["q"].to_numpy()] = True
    trained = (weight > 0) & has_truth
    return {"table": table, "scored": scored, "uq": uq, "fold": fold, "weight": weight, "trained": trained,
            "pool_of": dict(queries.select("qid", "pool").iter_rows())}


class Features:
    """Readout features for arbitrary row subsets of a PeakTable, with best/reach recomputed over a context
    (`group`: rows sharing a context id share best and reach; default one context per query)."""

    def __init__(self, table: PeakTable):
        self.t = table

    def compute(self, rows: torch.Tensor, group: torch.Tensor | None = None):
        t = self.t
        cand, dpos, qpos = t.expand(rows)
        d = t.dens[dpos].float()
        if group is None:
            key = qpos
        else:
            g = group[cand]
            # combine (query peak, context) into a dense key
            pair = qpos * (int(group.max()) + 1) + g
            _, key = torch.unique(pair, return_inverse=True)
        n = int(key.max()) + 1
        best = torch.full((n,), -torch.inf, device=d.device).scatter_reduce(0, key, d, reduce="amax")
        reach = torch.zeros(n, device=d.device).index_add_(0, key, torch.isfinite(d).float())
        tot = torch.zeros(n, device=d.device).index_add_(0, key, torch.ones_like(d))
        rel = torch.where(torch.isfinite(d), d - best[key], -torch.inf)
        x = torch.cat([torch.stack([torch.tanh(d / 8), torch.sigmoid(d), torch.tanh(rel / 8), (reach / tot.clamp(min=1))[key]], 1),
                       t.desc[qpos]], 1)
        return x, t.w[qpos], cand, d, rel


def score(model, x, w, cand, ll, mask_feature: int | None = None, fill: float | None = None, x_override=None):
    if mask_feature is not None:
        x = x.clone()
        x[:, mask_feature] = fill
    if x_override is not None:
        x = x_override
    h = model.h(x).squeeze(-1)
    disc = torch.zeros_like(ll).index_add_(0, cand, w * h)
    return model.a * ll + disc, disc


def rr_of(score: np.ndarray, label: np.ndarray, q: np.ndarray, nq: int) -> np.ndarray:
    """Per query reciprocal rank of the best truth (ties counted against), NaN if no truth among rows."""
    out = np.full(nq, np.nan)
    df = pl.DataFrame({"q": q, "s": score, "t": label})
    top = df.filter(pl.col("t")).group_by("q").agg(pl.col("s").max().alias("ts"))
    rank = df.join(top, on="q").group_by("q").agg((pl.col("s") >= pl.col("ts")).sum().alias("r"))
    out[rank["q"].to_numpy()] = 1.0 / rank["r"].to_numpy()
    return out


def wmean(rr, w, sel):
    s = sel & np.isfinite(rr)
    return float((rr[s] * w[s]).sum() / w[s].sum())


def boot_diff(a, b, w, sel, n=2000, seed=0):
    s = np.flatnonzero(sel & np.isfinite(a) & np.isfinite(b))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.choice(s, len(s))
        d.append((a[i] * w[i]).sum() / w[i].sum() - (b[i] * w[i]).sum() / w[i].sum())
    return {"diff": float((a[s] * w[s]).sum() / w[s].sum() - (b[s] * w[s]).sum() / w[s].sum()),
            "ci90": [float(np.quantile(d, .05)), float(np.quantile(d, .95))], "n": int(len(s))}


@torch.no_grad()
def oof_scores(L, models, keep: torch.Tensor | None = None, group: torch.Tensor | None = None, chunk=48, **kw):
    """Out-of-fold scores of the scored rows (each query by the fold model that did not train on it), with
    readout context (best density / reach) computed over the `keep` rows of the query (all if None), split by
    `group` (per scored row; None: one context per query). Rows outside `keep` are NaN."""
    t, fold = L["table"], L["fold"]
    out = torch.full((len(L["scored"]),), torch.nan, device=DEV)
    disc_out = torch.full_like(out, torch.nan)
    F_ = Features(t)
    for f in range(5):
        qs = np.flatnonzero(fold == f)
        for a in range(0, len(qs), chunk):
            sub = qs[a:a + chunk]
            if not len(sub):
                continue
            rows = t.query_rows(sub)
            if keep is not None:
                rows = rows[keep[rows]]
            if not len(rows):
                continue
            x, w, cand, _, _ = F_.compute(rows, None if group is None else group[rows])
            s, dsc = score(models[f], x, w, cand, t.ll[rows], **kw)
            out[rows] = s
            disc_out[rows] = dsc
    return out.cpu().numpy(), disc_out.cpu().numpy()


def pair_reversals(s_a, s_b, label, q, keep, nq):
    """Fraction of (truth, other) pairs among `keep` rows whose order differs between score vectors a and b."""
    df = pl.DataFrame({"q": q, "a": s_a, "b": s_b, "t": label, "k": keep}).filter(pl.col("k"))
    tr = df.filter(pl.col("t")).group_by("q").agg(pl.col("a").max().alias("ta"), pl.col("b").max().alias("tb"))
    j = df.filter(~pl.col("t")).join(tr, on="q")
    rev = ((j["a"] > j["ta"]) != (j["b"] > j["tb"])).to_numpy()
    per_q = j.with_columns(rev=pl.Series(rev)).group_by("q").agg(pl.col("rev").mean())
    return {"pairs": int(len(rev)), "reversal_rate": float(rev.mean()) if len(rev) else None,
            "queries": int(per_q.height), "queries_with_any_reversal": int((per_q["rev"] > 0).sum())}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    queries = read_queries(ROOT / "data/splits/queries.parquet")
    formula = pl.read_parquet(E / "pool.parquet", columns=[*KEYS, "formula"])
    Ls = {n: load_list(n, queries, formula) for n in LISTS}
    print("loaded", {n: L["scored"].height for n, L in Ls.items()}, f"{time.time() - t0:.0f}s", flush=True)
    models = {n: load_readouts(p, DEV) for n, p in READOUTS.items()}
    R: dict = {"lists": {}, "cross": {}, "attribution": {}, "list_dependence": {}}
    base_scores = {}
    for ln, L in Ls.items():
        sc = L["scored"]
        lab, q, nq, w, tr = sc["is_true"].to_numpy(), sc["q"].to_numpy(), len(L["uq"]), L["weight"], L["trained"]
        pool = np.array([L["pool_of"].get(x) for x in L["uq"].to_list()])
        rr_ll = rr_of(sc["fwd_ll"].to_numpy(), lab, q, nq)
        info = {"rows": sc.height, "queries": nq, "trained": int(tr.sum()), "fwd_ll_wmrr": wmean(rr_ll, w, tr),
                "formulas_per_query_median": float(sc.group_by("q").agg(pl.col("formula").n_unique())["formula"].median()),
                "truth_formula_share_median": float(sc.join(sc.filter(pl.col("is_true")).select("q", pl.col("formula").alias("tf")).unique("q"), on="q")
                                                    .group_by("q").agg((pl.col("formula") == pl.col("tf")).mean().alias("s"))["s"].median())}
        for rn, ms in models.items():
            s, disc = oof_scores(L, ms)
            base_scores[(ln, rn)] = (s, disc)
            rr = rr_of(s, lab, q, nq)
            info[f"{rn}_oof_wmrr"] = wmean(rr, w, tr)
            info[f"{rn}_oof_wmrr_np"] = wmean(rr, w, tr & (pool == "np"))
            info[f"{rn}_oof_wmrr_pub"] = wmean(rr, w, tr & (pool == "pub"))
            info[f"{rn}_minus_fwd_ll"] = boot_diff(rr, rr_ll, w, tr)
            # within-query variance decomposition of the score into a*ll and the per-peak term
            a_ll = s - disc
            dfv = pl.DataFrame({"q": q, "all": a_ll, "disc": disc, "s": s}).group_by("q").agg(
                pl.col("all").var().alias("v_ll"), pl.col("disc").var().alias("v_disc"), pl.col("s").var().alias("v_s"),
                pl.corr("all", "disc").alias("r"))
            info[f"{rn}_within_query_var"] = {"median_var_a_ll": float(dfv["v_ll"].median()), "median_var_disc": float(dfv["v_disc"].median()),
                                              "median_var_score": float(dfv["v_s"].median()), "median_corr_ll_disc": float(dfv["r"].median())}
        sg, sm = base_scores[(ln, "g")][0], base_scores[(ln, "mined8x_g")][0]
        info["g_vs_mined8x_g"] = {"pearson_within_query_median": float(pl.DataFrame({"q": q, "a": sg, "b": sm}).group_by("q").agg(pl.corr("a", "b"))["a"].median()),
                                  "top1_agree": float(pl.DataFrame({"q": q, "a": sg, "b": sm}).group_by("q").agg(
                                      (pl.col("a").arg_max() == pl.col("b").arg_max()).alias("x"))["x"].mean()),
                                  "wmrr_diff_g_minus_m": boot_diff(rr_of(sg, lab, q, nq), rr_of(sm, lab, q, nq), w, tr),
                                  "pair_reversals": pair_reversals(sg, sm, lab, q, np.ones(len(q), bool), nq)}
        R["lists"][ln] = info
        print(ln, json.dumps(info), f"{time.time() - t0:.0f}s", flush=True)

    # 3. Attribution on C with g (and A2 with mined8x_g): mean replacement per feature; saturation stats.
    for ln, rn in (("C", "g"), ("A2", "mined8x_g")):
        L = Ls[ln]
        t = L["table"]
        sc = L["scored"]
        lab, q, nq, w, tr = sc["is_true"].to_numpy(), sc["q"].to_numpy(), len(L["uq"]), L["weight"], L["trained"]
        F_ = Features(t)
        # feature means over a sample of trained queries
        rows = t.query_rows(np.flatnonzero(tr)[:200])
        x, ww, cand, d, rel = F_.compute(rows)
        mu = (x * ww[:, None]).sum(0) / ww.sum()
        fin = torch.isfinite(d)
        att = {"feature_weighted_mean": mu.tolist(),
               "frac_unsupported_peaks(w)": float((ww * (~fin)).sum() / ww.sum()),
               "frac_rel_below_-16_among_supported(w)": float((ww * (fin & (rel < -16))).sum() / (ww * fin).sum()),
               "frac_rel_exact_0(w)": float((ww * (rel == 0)).sum() / ww.sum()),
               "frac_d_above_16(w)": float((ww * (fin & (d > 16))).sum() / (ww * fin).sum()),
               "d_quantiles_supported": torch.quantile(d[fin][:2_000_000], torch.tensor([.05, .25, .5, .75, .95], device=DEV)).tolist(),
               "rel_quantiles_supported": torch.quantile(rel[fin][:2_000_000], torch.tensor([.05, .25, .5, .75, .95], device=DEV)).tolist()}
        rr0 = rr_of(base_scores[(ln, rn)][0], lab, q, nq)
        for i, name in enumerate(["tanh_d", "sig_d", "tanh_rel", "reach", "mz_rel", "nl", "int", "iso"]):
            s, _ = oof_scores(L, models[rn], mask_feature=i, fill=float(mu[i]))
            att[f"mean_replace_{name}"] = boot_diff(rr_of(s, lab, q, nq), rr0, w, tr)
        # drop the per-peak term (a*ll only) and drop the ll term (per-peak only)
        a_ll = base_scores[(ln, rn)][0] - base_scores[(ln, rn)][1]
        att["only_a_ll"] = boot_diff(rr_of(a_ll, lab, q, nq), rr0, w, tr)
        att["only_disc"] = boot_diff(rr_of(base_scores[(ln, rn)][1], lab, q, nq), rr0, w, tr)
        # partial dependence of h on input 2 (tanh(rel/8)) on a supported-peak sample, per fold model
        xs = x[fin][:200_000]
        grid = torch.linspace(-1, 0, 41, device=DEV)
        pdp = []
        for m in models[rn]:
            row = []
            for v in grid:
                xx = xs.clone()
                xx[:, 2] = v
                row.append(float(m.h(xx).mean()))
            pdp.append(row)
        att["pdp_tanh_rel_grid"] = grid.tolist()
        att["pdp_tanh_rel"] = pdp
        # PDP over d (inputs 0 and 1 jointly) at rel fixed to its value
        gd = torch.linspace(-8, 16, 49, device=DEV)
        pdd = []
        for m in models[rn]:
            row = []
            for v in gd:
                xx = xs.clone()
                xx[:, 0] = torch.tanh(v / 8)
                xx[:, 1] = torch.sigmoid(v)
                row.append(float(m.h(xx).mean()))
            pdd.append(row)
        att["pdp_d_grid"] = gd.tolist()
        att["pdp_d"] = pdd
        # h for unsupported peaks vs supported-best
        xu = x[~fin][:200_000]
        att["h_unsupported_mean_per_fold"] = [float(m.h(xu).mean()) for m in models[rn]]
        xb = x[fin & (rel == 0)][:200_000]
        att["h_best_supported_mean_per_fold"] = [float(m.h(xb).mean()) for m in models[rn]]
        R["attribution"][f"{ln}:{rn}"] = att
        print("attr", ln, rn, f"{time.time() - t0:.0f}s", flush=True)

    # 4. List dependence (fixed densities; only the readout's context changes).
    for ln, rn in (("C", "g"), ("A2", "mined8x_g")):
        L = Ls[ln]
        t, sc = L["table"], L["scored"]
        lab, q, nq, w, tr = sc["is_true"].to_numpy(), sc["q"].to_numpy(), len(L["uq"]), L["weight"], L["trained"]
        s0 = base_scores[(ln, rn)][0]
        dep = {}
        fcode = torch.as_tensor(sc["formula"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64), device=DEV)
        stage1_rank = sc.with_row_index("i").with_columns(r=pl.col("rank_score").rank("ordinal", descending=True).over("q"))
        r1 = stage1_rank.sort("i")["r"].to_numpy()
        ll = sc["fwd_ll"].to_numpy()
        top_decoy = sc.with_row_index("i").filter(~pl.col("is_true")).sort("fwd_ll", descending=True).unique("q", keep="first")["i"].to_numpy()
        arms = {"own_formula_context": (None, fcode),
                "stage1_top100": (torch.as_tensor(r1 <= 100, device=DEV), None),
                "stage1_top50": (torch.as_tensor(r1 <= 50, device=DEV), None),
                "drop_top_fwd_ll_decoy": (torch.as_tensor(~np.isin(np.arange(len(sc)), top_decoy), device=DEV), None)}
        for an, (keep, group) in arms.items():
            s1, _ = oof_scores(L, models[rn], keep=keep, group=group)
            kp = np.isfinite(s1)
            s0k = np.where(kp, s0, np.nan)
            rr_a, rr_b = rr_of(s0k[kp], lab[kp], q[kp], nq), rr_of(s1[kp], lab[kp], q[kp], nq)
            rr_ll = rr_of(ll[kp], lab[kp], q[kp], nq)
            dep[an] = {"kept_rows": int(kp.sum()), "pairs": pair_reversals(s0, s1, lab, q, kp, nq),
                       "rr_modified_minus_full_context": boot_diff(rr_b, rr_a, w, tr),
                       "rr_full_context": wmean(rr_a, w, tr), "rr_modified": wmean(rr_b, w, tr), "rr_fwd_ll_kept": wmean(rr_ll, w, tr)}
            if an == "own_formula_context":  # restrict the comparison to same-formula-as-truth candidates
                tf = sc.join(sc.filter(pl.col("is_true")).select("q", pl.col("formula").alias("tf")).unique("q"), on="q", how="left")
                same = (tf["formula"] == tf["tf"]).fill_null(False).to_numpy()
                dep[an]["pairs_same_formula_as_truth"] = pair_reversals(s0, s1, lab, q, same, nq)
                rr_a2, rr_b2 = rr_of(s0[same], lab[same], q[same], nq), rr_of(s1[same], lab[same], q[same], nq)
                dep[an]["rr_within_truth_formula"] = boot_diff(rr_b2, rr_a2, w, tr)
                rr_ll2 = rr_of(ll[same], lab[same], q[same], nq)
                dep[an]["rr_within_truth_formula_fwd_ll"] = wmean(rr_ll2, w, tr)
                dep[an]["rr_within_truth_formula_full_context"] = wmean(rr_a2, w, tr)
                dep[an]["within_truth_formula_full_minus_fwd_ll"] = boot_diff(rr_a2, rr_ll2, w, tr)
                dep[an]["within_truth_formula_own_minus_fwd_ll"] = boot_diff(rr_b2, rr_ll2, w, tr)
                # Formula-level hit: is the top-1 candidate's formula the truth formula (fwd_ll vs readout)?
                fq = pl.DataFrame({"q": q, "same": same, "ll": ll, "s0": s0, "s1": s1})
                hit = {}
                for col in ("ll", "s0", "s1"):
                    top = fq.filter(pl.col(col).is_finite()).sort(col, descending=True).unique("q", keep="first", maintain_order=True)
                    h = np.zeros(nq)
                    h[top["q"].to_numpy()] = top["same"].to_numpy().astype(float)
                    hit[col] = h
                dep[an]["top1_formula_hit"] = {"fwd_ll": wmean(hit["ll"], w, tr), "full_context": wmean(hit["s0"], w, tr),
                                               "own_formula_context": wmean(hit["s1"], w, tr),
                                               "full_minus_fwd_ll": boot_diff(hit["s0"], hit["ll"], w, tr)}
            print("dep", ln, rn, an, json.dumps(dep[an]), f"{time.time() - t0:.0f}s", flush=True)
        R["list_dependence"][f"{ln}:{rn}"] = dep
    # (b) Cross-context: the same candidates scored inside the C list vs inside the A2 list.
    for rn in models:
        a = Ls["C"]["scored"].select(*KEYS, "is_true", "q", sc_c=pl.Series(base_scores[("C", rn)][0]))
        b = Ls["A2"]["scored"].select(*KEYS, sc_a=pl.Series(base_scores[("A2", rn)][0]), ll=pl.col("fwd_ll"))
        j = a.join(b, on=KEYS, how="inner")
        lab, q = j["is_true"].to_numpy(), j["q"].to_numpy()
        nq = len(Ls["C"]["uq"])
        rr_c, rr_a = rr_of(j["sc_c"].to_numpy(), lab, q, nq), rr_of(j["sc_a"].to_numpy(), lab, q, nq)
        R["list_dependence"][f"cross_context:{rn}"] = {
            "intersection_rows": j.height, "pairs": pair_reversals(j["sc_c"].to_numpy(), j["sc_a"].to_numpy(), lab, q, np.ones(j.height, bool), nq),
            "rr_A2_context_minus_C_context": boot_diff(rr_a, rr_c, Ls["C"]["weight"], Ls["C"]["trained"]),
            "rr_fwd_ll_intersection": wmean(rr_of(j["ll"].to_numpy(), lab, q, nq), Ls["C"]["weight"], Ls["C"]["trained"])}
        print("cross", rn, json.dumps(R["list_dependence"][f"cross_context:{rn}"]), flush=True)
    (OUT / "results.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
