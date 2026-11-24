"""Reads of the fragment-kinetics trainer (`casmi.e2s.ktrain`; `docs/history/fragment-kinetics-trainer-2026-11-12.md`,
sections 3, 5 and 7): from a raw read (per-cell summed log-likelihoods, prior scores, noise-gate means, the NLL
guard's spectra) and its static index, everything a checkpoint reports and the gates that make it eligible.

    python -m casmi.e2s.kread runs/e2s/ktrain/full     # the run's reads, summarised
    python -m casmi.e2s.kread RUN --held-free [--reference READ.npz]  # sel with and without the guard's S1 truths

Reference. A read is judged against a reference read at the same step: the full arm against the mle arm (the
matched control: same model, data, steps and schedule), the mle arm against fwd-v2's base read. Base is reported
for context in both; it gates nothing for the full arm (a fresh trunk weaker than fwd-v2 must not disqualify the
CE). Every comparison is paired (the same queries, rows and spectra in both reads) and carries its SE; a delta
under 2 paired SE is "unresolved" (decided by the design analysis, not by the run).

S1 (ksel's selection set). Per query, rivals by set: "all" (slice and generated rows), "generated", "slice", "multi"
(all plus 64 uniform other-formula rows within 10 ppm) and "multi_full" (the window's beat rate scaled to its full
size: an estimate). Scores: u (summed log-likelihood over the read's spectra) plus lambda x the prior head's score.
lambda is cross-fitted: two fixed halves of the queries, each read at the lambda that maximises sel on the other
half; lambda = 0 (u alone) is reported beside it. Reads: own (the query's spectra) and swap (each donor's spectra,
the donor's own structure left out of the rivals; per query the mean over its donors, u alone): the truth's rank
under a donor's spectra is what the structure alone earns.
  RR       reciprocal rank at 25 with expected ties (`casmi.metric.expected_rr`); top1 = P(rank 1) with ties.
  sel      0.5 (RR e180 + RR other), own, all rivals.
  dep      the spectrum-dependent part: own RR - swap RR.
  gates    NLL guard: the paired per-spectrum NLL excess over the reference on S1's truths' own spectra, plus 2 SE
           (clustered by query), within `tol` nats. Swap gate: the swap RR gain over the reference + its SE <= .01. e180 rule: e180 own RR
           minus the reference's, minus its SE, >= -.03. Pass: the dep gain over the reference on generated rivals
           >= 2 SE. Eligible: NLL guard, swap gate and e180 rule.
S2 (held-out kgroups lists; no arm trains on their members or sees their truths). Own and swap (the donor another
member of the list, both truths left out of the rivals) RR and top1, split by whether the truth is listed drawn.
  probes   P1 (source): among S2's reached database compounds (kind reach_db), drawn form vs database form: the
           same population in two representations, so any separation is a source cue (chance .5). P2 (the doc's
           probe): drawn truths vs drawn negatives (real molecules vs generated: naturalness and source together).
           Each by the prior head's score; by the noise gate (per row, its mean logit over the list's reading
           members' spectra); by u (per row, the mean over the list's reading members, other than the
           member it is the truth of, of u minus that member's list mean: spectra unrelated to the row, so a
           structure-only score); and by a cross-fitted logistic regression on the trunk's molecule state (5 folds by
           list group). AUC with its Hanley-McNeil SE (rows of a list are not independent: the SE is a floor).
  gate     the noise gate's mean logit by row kind (S1 own reads; S2 by kind and drawn): a gate that separates drawn
           from database rows (P1 by the gate) would let the CE use the gate as a source cue.
Memorisation: the truth-minus-best-rival margin per spectrum of R training members (memo) against S2 members'.
fp32: top1 agreement and Spearman per query of bf16 against fp32 on S1's own lists; max |d log-likelihood|.
S2, memorisation, probes, S2's gates and fp32 are diagnostics: only the full reads (`KConfig.full_reads`) carry them,
and fp32 only those read with `KConfig.fp32_reads`.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from casmi.data.held_panels import Exclusion
from casmi.metric import expected_rr, place

RIVALS = {"all": (1, 2), "generated": (2,), "slice": (1,), "multi": (1, 2, 3)}
SWAP_RIVALS = ("all", "generated", "slice")
WINDOW = 3
S1_KINDS = ("truth", "slice", "generated", "window")
S2_KINDS = ("truth", "nearest", "np", "uniform", "reach", "reach_db")
REACH_DB = 5


def nll_noise(nll: np.ndarray, halves: int = 1000, seed: int = 0) -> float:
    """The spread of the mean NLL between random halves of the spectra, halved: the noise of a mean over them."""
    rng = np.random.default_rng(seed)
    n = len(nll)
    d = []
    for _ in range(halves):
        h = rng.permutation(n) < n // 2
        d.append((nll[h].mean() - nll[~h].mean()) / 2)
    return float(np.std(d))


def ranks(score: np.ndarray, q: np.ndarray, is_true: np.ndarray, rival: np.ndarray, nq: int):
    """Per query: rivals above the truth, rivals tied with it (`casmi.metric.place`), and whether the read exists."""
    t = np.full(nq, np.nan)
    t[q[is_true]] = score[is_true]
    tq = t[q]
    above, level = place(score, tq)
    better = np.bincount(q, weights=rival & above, minlength=nq).astype(np.int64)
    tied = np.bincount(q, weights=rival & level, minlength=nq).astype(np.int64)
    return better, tied, np.isfinite(t)


def rr_top1(better: np.ndarray, tied: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return expected_rr(better, tied), (better == 0) / (tied + 1)


def mean_se(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return {"mean": float(x.mean()) if len(x) else float("nan"), "se": float("nan"), "n": len(x)}
    return {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))), "n": len(x)}


def verdict(d: dict) -> dict:
    """A paired delta's verdict: "unresolved" under 2 SE, else "gain" or "loss"."""
    z = d["mean"] / d["se"] if d["se"] and np.isfinite(d["se"]) else float("nan")
    return d | {"z": z, "verdict": "unresolved" if not abs(z) >= 2 else ("gain" if z > 0 else "loss")}


def split(x: np.ndarray, e180: np.ndarray, mask: np.ndarray | None = None) -> dict:
    ok = np.isfinite(x) if mask is None else np.isfinite(x) & mask
    m = lambda s: float(x[s & ok].mean()) if (s & ok).any() else float("nan")  # noqa: E731
    return {"all": m(ok), "e180": m(e180), "other": m(~e180), "sel": 0.5 * (m(e180) + m(~e180))}


def paired(a: np.ndarray, b: np.ndarray, sel: np.ndarray | None = None) -> dict:
    d = a - b
    if sel is not None:
        d = np.where(sel, d, np.nan)
    return verdict(mean_se(d))


def paired_sel(a: np.ndarray, b: np.ndarray, e180: np.ndarray) -> dict:
    """The paired delta of sel = 0.5 (mean over e180 + mean over the rest), with its SE."""
    e, o = mean_se(np.where(e180, a - b, np.nan)), mean_se(np.where(~e180, a - b, np.nan))
    return verdict({"mean": 0.5 * (e["mean"] + o["mean"]), "se": 0.5 * float(np.hypot(e["se"], o["se"])),
                    "n": e["n"] + o["n"]})


class S1:
    """Per-query RR and top1 of S1 reads, by rival set, for one raw read."""

    HALVES_SEED = 0

    def __init__(self, index: dict, raw: dict):
        self.q, self.kind, self.true = index["s1_q"], index["s1_kind"], index["s1_true"]
        self.e180, self.window_n = index["s1_e180"].astype(bool), index["s1_window_n"]
        self.donor_row = index["s1_donor_row"]
        self.nq = len(self.e180)
        self.u, self.prior = raw["s1_u"].astype(np.float64), raw["s1_prior"].astype(np.float64)
        self.n_win = np.bincount(self.q, weights=self.kind == WINDOW, minlength=self.nq)
        self.half = np.random.default_rng(self.HALVES_SEED).permutation(self.nq) < self.nq // 2

    def per_query(self, score: np.ndarray, rivals: str, drop: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """RR and top1 per query (NaN where the read is missing); `drop`: cells left out of the rivals."""
        keep = np.ones(len(score), bool) if drop is None else ~drop
        if rivals == "multi_full":
            b_all, t_all, ok = ranks(score, self.q, self.true, np.isin(self.kind, RIVALS["all"]) & keep, self.nq)
            b_w, t_w, _ = ranks(score, self.q, self.true, (self.kind == WINDOW) & keep, self.nq)
            scale = np.where(self.n_win > 0, self.window_n / np.maximum(self.n_win, 1), 0)
            better, tied = b_all + np.rint(b_w * scale).astype(np.int64), t_all + np.rint(t_w * scale).astype(np.int64)
        else:
            better, tied, ok = ranks(score, self.q, self.true, np.isin(self.kind, RIVALS[rivals]) & keep, self.nq)
        rr, top1 = rr_top1(better, tied)
        return {"rr": np.where(ok, rr, np.nan), "top1": np.where(ok, top1, np.nan)}

    def own(self, rivals: str, lam: float = 0.0) -> dict[str, np.ndarray]:
        return self.per_query(self.u[:, 0] + lam * self.prior, rivals)

    def lambdas(self, lambdas) -> tuple[float, float]:
        """Cross-fitted lambda: for each half of the queries, the lambda maximising sel (own, all rivals) on the
        other half (ties: the smallest)."""
        best = []
        for h in (True, False):
            fit = self.half != h  # the other half
            by = [split(self.own("all", lam)["rr"], self.e180, fit)["sel"] for lam in lambdas]
            best.append(float(lambdas[int(np.nanargmax(by))]) if np.isfinite(by).any() else 0.0)
        return best[0], best[1]

    def own_x(self, rivals: str, lams: tuple[float, float]) -> dict[str, np.ndarray]:
        """Own reads, each half at its cross-fitted lambda."""
        a, b = self.own(rivals, lams[0]), self.own(rivals, lams[1])
        return {k: np.where(self.half, a[k], b[k]) for k in a}

    def swap(self, rivals: str) -> dict[str, np.ndarray]:
        """Mean over each query's donors (u alone: the prior is never part of the swap-controlled read)."""
        per = [self.per_query(self.u[:, r], rivals, self.donor_row[:, r]) for r in range(1, self.u.shape[1])]
        with warnings.catch_warnings():  # a query without donors: NaN, not a warning
            warnings.simplefilter("ignore", RuntimeWarning)
            return {k: np.nanmean(np.stack([p[k] for p in per]), 0) if per else np.full(self.nq, np.nan)
                    for k in ("rr", "top1")}


def s1_subset(index: dict, raw: dict, keep_q: np.ndarray) -> tuple[dict, dict]:
    """The index and an S1 read (`Reader.__call__(full=False)`'s fields) restricted to the queries `keep_q`
    (renumbered in order): what `kread.summarise` reads of a fast read, and of its reference's read."""
    q = index["s1_q"]
    cells = keep_q[q]
    new_q = np.cumsum(keep_q) - 1
    guard = keep_q[index["nll_q"]]
    idx = {"s1_q": new_q[q[cells]], "s1_kind": index["s1_kind"][cells], "s1_true": index["s1_true"][cells],
           "s1_donor_row": index["s1_donor_row"][cells], "s1_e180": index["s1_e180"][keep_q],
           "s1_window_n": index["s1_window_n"][keep_q], "nll_q": new_q[index["nll_q"][guard]],
           "probe_rows": index["probe_rows"]}
    sub = {"s1_u": raw["s1_u"][cells], "s1_gate": raw["s1_gate"][cells], "s1_prior": raw["s1_prior"][cells],
           "nll": raw["nll"][guard]}
    return idx, sub | {k: raw[k] for k in ("overflow", "seconds") if k in raw}


def s1_held(exclude: Exclusion, sel: Path) -> np.ndarray:
    """Per S1 query (the reads' order: by qid) whether `exclude` holds its truth: its corpus structure, or the key
    its list gives the truth (49 of ksel's 882 list keys differ from the corpus's; 7 of the series guard's 102 held
    truths are held by the corpus's alone). A guarded run never trained on these truths and an unguarded one may
    have, so runs are also paired without them (`subset_sel`)."""
    q = pl.read_parquet(sel / "queries.parquet", columns=["qid", "mol_id"]).sort("qid")
    truth = pl.read_parquet(sel / "lists.parquet", columns=["qid", "ik14", "is_true"]).filter("is_true")
    t = q.join(truth, on="qid", how="left", maintain_order="left")
    if t.height != q.height or t["ik14"].null_count():
        raise ValueError(f"{sel}: every S1 query must list exactly one truth")
    mols = pl.Series(exclude.mols.astype(np.int64)).implode()
    return (t["mol_id"].cast(pl.Int64).is_in(mols) | t["ik14"].is_in(exclude.keys.implode())).to_numpy()


def subset_sel(index: dict, raw: dict, base: dict, keep_q: np.ndarray, lambdas) -> dict:
    """sel on the S1 queries `keep_q` alone (lambda cross-fitted within them) and its paired delta over `base` there."""
    ci, cr = s1_subset(index, raw, keep_q)
    s = summarise(ci, cr, s1_subset(index, base, keep_q)[1], lambdas)
    return {"queries": int(keep_q.sum()), "sel": s["sel"]["sel"], "vs_base": s["vs_ref"]["sel"]}


def auc_se(score: np.ndarray, label: np.ndarray) -> dict:
    """Mann-Whitney AUC of `score` for `label` (ties half) and its Hanley-McNeil SE."""
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0:
        return {"auc": float("nan"), "se": float("nan"), "n1": n1, "n0": n0}
    r = rankdata(score)
    auc = (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc * auc) + (n0 - 1) * (q2 - auc * auc)) / (n1 * n0))
    return {"auc": float(auc), "se": float(se), "n1": n1, "n0": n0}


def linear_probe(x: np.ndarray, label: np.ndarray, groups: np.ndarray, folds: int = 5) -> dict:
    """Cross-fitted logistic regression (standardised features), out-of-fold AUC; folds by list group."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if label.sum() < folds or (~label).sum() < folds or len(np.unique(groups)) < folds:
        return {"auc": float("nan"), "se": float("nan"), "n1": int(label.sum()), "n0": int((~label).sum())}
    score = np.zeros(len(label))
    for tr, te in GroupKFold(folds).split(x, label, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        clf.fit(x[tr], label[tr])
        score[te] = clf.decision_function(x[te])
    return auc_se(score, label)


def group_reads(index: dict, raw: dict, name: str) -> pl.DataFrame:
    """Per cell of a group read set (s2, memo): member, list position, its u under the member's spectra, and the
    row's static fields."""
    return pl.DataFrame({"m": index[f"{name}_m"], "pos": index[f"{name}_pos"], "u": raw[f"{name}_u"].astype(np.float64),
                         "truth": index[f"{name}_truth"], "group": index[f"{name}_group"], "kind": index[f"{name}_kind"],
                         "drawn": index[f"{name}_drawn"], "row": index[f"{name}_row"], "nspec": index[f"{name}_nspec"],
                         "gate": raw[f"{name}_gate"].astype(np.float64)}).sort("m", "pos")


def u_scores(index: dict, raw: dict) -> pl.DataFrame:
    """Per S2 list row (group, pos): its structure-only u score (module docstring, probes)."""
    df = group_reads(index, raw, "s2").with_columns(c=pl.col("u") - pl.col("u").mean().over("m"))
    return df.filter(pl.col("pos") != pl.col("truth")).group_by("group", "pos").agg(u=pl.col("c").mean())


def probes(index: dict, raw: dict, glob: np.ndarray | None) -> dict:
    cells = pl.DataFrame({"group": index["s2_group"], "pos": index["s2_pos"], "kind": index["s2_kind"],
                          "drawn": index["s2_drawn"], "row": index["s2_row"], "prior": raw["s2_prior"]})
    gates = group_reads(index, raw, "s2").group_by("group", "pos").agg(pl.col("gate").mean())
    rows = (cells.unique(["group", "pos"], keep="first").join(u_scores(index, raw), on=["group", "pos"], how="left")
            .join(gates, on=["group", "pos"], how="left").sort("group", "pos"))
    kind, drawn = rows["kind"].to_numpy(), rows["drawn"].to_numpy().astype(bool)
    prior, u, grp = rows["prior"].to_numpy(), rows["u"].fill_null(np.nan).to_numpy(), rows["group"].to_numpy()
    gate = rows["gate"].to_numpy()
    x = None if glob is None else glob[np.searchsorted(index["probe_rows"], rows["row"].to_numpy())]
    out = {}
    for name, sel, label in (("p1", kind == REACH_DB, drawn), ("p2", drawn, kind == 0)):
        lab = label[sel]
        out[f"{name}_prior"] = auc_se(prior[sel], lab) if np.ptp(prior) > 0 else {"auc": float("nan"), "note": "no prior head"}
        out[f"{name}_u"] = auc_se(u[sel], lab)
        out[f"{name}_gate"] = auc_se(gate[sel], lab)
        if x is not None:
            out[f"{name}_lin"] = linear_probe(x[sel], lab, grp[sel])
        out[f"{name}_chance_2se"] = 2 * auc_se(np.zeros(sel.sum()), lab)["se"]  # the SE at AUC .5
    return out


def gate_means(index: dict, raw: dict) -> dict:
    """The noise gate's mean logit by row kind: S1 (own reads), S2 by kind and drawn."""
    s1 = pl.DataFrame({"kind": index["s1_kind"], "gate": raw["s1_gate"].astype(np.float64)})
    out = {"s1": {S1_KINDS[k]: float(v) for k, v in s1.group_by("kind").agg(pl.col("gate").mean()).sort("kind").iter_rows()}}
    if "s2_gate" not in raw:
        return out
    s2 = group_reads(index, raw, "s2").group_by("kind", "drawn").agg(pl.col("gate").mean(), n=pl.len()).sort("kind", "drawn")
    out["s2"] = {f"{S2_KINDS[k]}_{'drawn' if d else 'db'}": {"mean": float(m), "n": int(n)} for k, d, m, n in s2.iter_rows()}
    return out


def margins(df: pl.DataFrame) -> np.ndarray:
    """Per member: its truth's u minus its best rival's (own spectra), per spectrum."""
    t = df.filter(pl.col("pos") == pl.col("truth")).select("m", "nspec", tu="u")
    r = df.filter(pl.col("pos") != pl.col("truth")).group_by("m").agg(best=pl.col("u").max())
    return t.join(r, on="m").sort("m").select((pl.col("tu") - pl.col("best")) / pl.col("nspec")).to_series().to_numpy()


def s2_reads(index: dict, raw: dict) -> dict[str, np.ndarray]:
    """S2 per member (in member order): own RR and top1; swap (mean over the list's other members as donors, both
    truths left out of the rivals); whether its truth is listed drawn. A member's rows are its list in position
    order (`group_reads`), every member of a group over the same list, so a list offset is a position in each."""
    df = group_reads(index, raw, "s2")
    m, u = df["m"].to_numpy(), df["u"].to_numpy()
    _, start, count = np.unique(m, return_index=True, return_counts=True)  # sorted by m: each member's rows contiguous
    mi = np.repeat(np.arange(len(start)), count)
    off = np.arange(len(m)) - start[mi]
    truth = df["truth"].to_numpy()[start].astype(np.int64)
    group = df["group"].to_numpy()[start]

    def rank(rows: np.ndarray, of: np.ndarray, t: np.ndarray, rival: np.ndarray, n: int):
        """RR and top1 per unit `of` (n of them) of score row `t`'s u among rows `rows` that are rivals."""
        v, vt = u[rows], u[t]
        above, level = place(v, vt)
        better = np.bincount(of, weights=rival & above, minlength=n).astype(np.int64)
        tied = np.bincount(of, weights=rival & level, minlength=n).astype(np.int64)
        return rr_top1(better, tied)

    rows = np.arange(len(m))
    own_rr, own_top1 = rank(rows, mi, (start + truth)[mi], off != truth[mi], len(start))
    # Every ordered pair (a, b) of members of one group, a != b: a's truth under b's spectra.
    order = np.argsort(group, kind="stable")
    _, g_start, g_count = np.unique(group[order], return_index=True, return_counts=True)
    per = np.repeat(g_count, g_count)  # each member's group size, in `order`
    a = np.repeat(order, per)
    first = np.repeat(np.repeat(g_start, g_count), per)
    b = order[first + np.arange(len(a)) - np.repeat(np.cumsum(per) - per, per)]
    a, b = a[a != b], b[a != b]
    pi = np.repeat(np.arange(len(a)), count[b])  # pair of each expanded row
    p_rows = start[b][pi] + np.arange(len(pi)) - np.repeat(np.cumsum(count[b]) - count[b], count[b])
    p_off = p_rows - start[b][pi]
    rival = (p_off != truth[a][pi]) & (p_off != truth[b][pi])
    s_rr, s_top1 = rank(p_rows, pi, start[b][pi] + truth[a][pi], rival, len(a))
    n_pairs = np.bincount(a, minlength=len(start))
    with np.errstate(invalid="ignore", divide="ignore"):
        swap_rr = np.where(n_pairs > 0, np.bincount(a, weights=s_rr, minlength=len(start)) / n_pairs, np.nan)
        swap_top1 = np.where(n_pairs > 0, np.bincount(a, weights=s_top1, minlength=len(start)) / n_pairs, np.nan)
    return {"own_rr": own_rr, "own_top1": own_top1, "swap_rr": swap_rr, "swap_top1": swap_top1,
            "drawn": df["drawn"].to_numpy()[start + truth].astype(bool)}


def fp32_agreement(index: dict, raw: dict) -> dict:
    df = pl.DataFrame({"q": index["s1_q"], "a": raw["s1_u"][:, 0].astype(np.float64), "b": raw["s1_u32"].astype(np.float64)})
    per = df.group_by("q").agg(top=pl.col("a").arg_max() == pl.col("b").arg_max(),
                               rho=pl.corr("a", "b", method="spearman"))
    return {"top1_agree": float(per["top"].mean()), "spearman_mean": float(per["rho"].mean()),
            "spearman_min": float(per["rho"].min()), "ll_absdiff_max": float(raw["ll_absdiff_max"]),
            "nll_absdiff_max": float(np.abs(raw["nll"] - raw["nll32"]).max())}


def nll_guard(nll: np.ndarray, ref: np.ndarray, tol: float, cluster: np.ndarray | None = None) -> dict:
    """Paired per-spectrum NLL excess over the reference (same spectra, same order), its SE, and whether
    excess + 2 SE <= tol. With `cluster` (per spectrum, its query) the SE is cluster-robust: a query's spectra share
    its structure and are not independent. A non-finite NLL on either side fails the guard (it is counted, not
    dropped)."""
    d = nll.astype(np.float64) - ref.astype(np.float64)
    bad = ~np.isfinite(d)
    d = d[~bad]
    cl = np.unique((np.arange(len(bad)) if cluster is None else cluster)[~bad], return_inverse=True)[1]
    n, k = len(d), int(cl.max()) + 1 if len(d) else 0
    mean = float(d.mean()) if n else float("nan")
    r = np.bincount(cl, weights=d - mean, minlength=k)
    se = float(np.sqrt(k / (k - 1) * (r**2).sum()) / n) if k > 1 else float("nan")
    return {"excess": mean, "se": se, "n": n, "clusters": k, "nonfinite": int(bad.sum()), "tol": tol,
            "ok": bool(not bad.any() and mean + 2 * se <= tol)}


def summarise(index: dict, raw: dict, base: dict, lambdas, mle: dict | None = None, glob: np.ndarray | None = None,
              tol: float = 0.03) -> dict:
    """Everything a checkpoint reports (module docstring), against the reference (`mle` if given, else `base`) and
    base for context."""
    cur, b = S1(index, raw), S1(index, base)
    ref = S1(index, mle) if mle is not None else b
    e180 = cur.e180
    lams = cur.lambdas(lambdas)
    own_x, own0 = cur.own_x("all", lams), cur.own("all")
    ref_own, base_own = ref.own("all"), b.own("all")  # neither has a prior: lambda is moot
    out: dict = {"reference": "mle" if mle is not None else "base",
                 "sel": {"lambda_halves": lams, "sel": split(own_x["rr"], e180)["sel"], "sel_lambda0": split(own0["rr"], e180)["sel"],
                         "ref": split(ref_own["rr"], e180)["sel"], "base": split(base_own["rr"], e180)["sel"],
                         "by_lambda_in_sample": {lam: split(cur.own("all", lam)["rr"], e180)["sel"] for lam in lambdas}}}
    s1 = {}
    for rivals in (*RIVALS, "multi_full"):
        ox, o0, ro, bo = cur.own_x(rivals, lams), cur.own(rivals), ref.own(rivals), b.own(rivals)
        r = {"own": {m: split(ox[m], e180) for m in ("rr", "top1")}, "own_lambda0": {m: split(o0[m], e180) for m in ("rr", "top1")},
             "own_vs_ref": {m: paired(ox[m], ro[m]) for m in ("rr", "top1")},
             "own_lambda0_vs_ref": {m: paired(o0[m], ro[m]) for m in ("rr", "top1")},
             "own_vs_base": {m: paired(ox[m], bo[m]) for m in ("rr", "top1")}}
        if rivals in SWAP_RIVALS:
            sw, rs, bs = cur.swap(rivals), ref.swap(rivals), b.swap(rivals)
            r["swap"] = {m: split(sw[m], e180) for m in ("rr", "top1")}
            r["swap_vs_ref"] = {m: paired(sw[m], rs[m]) for m in ("rr", "top1")}
            r["swap_vs_base"] = {m: paired(sw[m], bs[m]) for m in ("rr", "top1")}
            r["dep_vs_ref"] = paired(o0["rr"] - sw["rr"], ro["rr"] - rs["rr"])
            r["dep_vs_base"] = paired(o0["rr"] - sw["rr"], bo["rr"] - bs["rr"])
        s1[rivals] = r
    out["s1"] = s1
    # The pre-registered comparisons against the reference (full vs mle): paired sel and paired dep gain.
    out["vs_ref"] = {"sel": paired_sel(own_x["rr"], ref_own["rr"], e180), "sel_lambda0": paired_sel(own0["rr"], ref_own["rr"], e180),
                     "dep_all": s1["all"]["dep_vs_ref"], "dep_generated": s1["generated"]["dep_vs_ref"]}
    out["vs_base"] = {"sel": paired_sel(own_x["rr"], base_own["rr"], e180), "dep_generated": s1["generated"]["dep_vs_base"]}
    # Gates, against the reference.
    sw = s1["all"]["swap_vs_ref"]["rr"]
    out["swap_gate"] = {"gain": sw["mean"], "se": sw["se"], "ok": bool(sw["mean"] + sw["se"] <= 0.01),
                        "vs_base": s1["all"]["swap_vs_base"]["rr"]["mean"]}
    e = paired(own_x["rr"], ref_own["rr"], e180)
    out["e180_rule"] = {"delta": e["mean"], "se": e["se"], "ok": bool(e["mean"] - e["se"] >= -0.03)}
    dep = s1["generated"]["dep_vs_ref"]
    out["pass"] = {"gain": dep["mean"], "se": dep["se"], "z": dep["z"], "ok": bool(dep["z"] >= 2)}
    ref_nll = (mle if mle is not None else base)["nll"]
    out["nll"] = {"mean": float(raw["nll"].mean()), "ref": float(ref_nll.mean()), "spectra": len(raw["nll"]),
                  "guard": nll_guard(raw["nll"], ref_nll, tol, index.get("nll_q")),
                  "base": nll_guard(raw["nll"], base["nll"], tol, index.get("nll_q")),
                  "noise_unpaired": nll_noise(base["nll"])}
    out["eligible"] = bool(out["nll"]["guard"]["ok"] and out["swap_gate"]["ok"] and out["e180_rule"]["ok"])
    out["gate"] = gate_means(index, raw)
    out["overflow"] = int(raw["overflow"])
    out["read_seconds_gpu"] = raw["seconds"].tolist()
    if "s1_u32" in raw:  # read with `fp32_reads`
        out["fp32"] = fp32_agreement(index, raw)
    if "s2_u" not in raw:  # an S1-only read (`ktrain.Reader`; omni's without `kg_reads`): the diagnostics below are not in it
        return out
    out["probe"] = probes(index, raw, glob)
    # S2 and memorisation.
    s2, s2r, s2b = s2_reads(index, raw), s2_reads(index, mle if mle is not None else base), s2_reads(index, base)
    dr = s2["drawn"]
    out["s2"] = {k: {"all": float(np.nanmean(s2[k])), "drawn_truth": float(np.nanmean(s2[k][dr])),
                     "db_truth": float(np.nanmean(s2[k][~dr]))} for k in ("own_rr", "own_top1", "swap_rr", "swap_top1")}
    out["s2"] |= {"own_rr_vs_ref": paired(s2["own_rr"], s2r["own_rr"]), "swap_rr_vs_ref": paired(s2["swap_rr"], s2r["swap_rr"]),
                  "dep_vs_ref": paired(s2["own_rr"] - s2["swap_rr"], s2r["own_rr"] - s2r["swap_rr"]),
                  "own_rr_vs_base": paired(s2["own_rr"], s2b["own_rr"]), "members": len(dr)}
    mm, ms = margins(group_reads(index, raw, "memo")), margins(group_reads(index, raw, "s2"))
    out["memo"] = {"margin_memo": float(mm.mean()), "margin_s2": float(ms.mean()), "gap": float(mm.mean() - ms.mean()),
                   "se": float(np.sqrt(mm.var(ddof=1) / len(mm) + ms.var(ddof=1) / len(ms))), "unit": "nats per spectrum"}
    return out


def run_index(read: Path) -> dict:
    """The static index a read file pairs with: its run's (reads/<step>.npz) or its base directory's (read.npz)."""
    for d in (read.parent, read.parent.parent):
        if (d / "index.npz").exists():
            return dict(np.load(d / "index.npz"))
    raise FileNotFoundError(f"no index.npz beside {read} or its run")


def held_free(run: Path, held: np.ndarray, reference: Path | None, lambdas) -> list[dict]:
    """Every read of `run` (reads/<step>.npz) on the S1 queries it read (all of them, or a fast read's subset: its
    truths' own scores finite) and on those of them `held` does not mark, each paired with `reference` (a read on
    the same index) where one is given."""
    index = dict(np.load(run / "index.npz"))
    ref = None
    if reference is not None:
        ref, ref_index = dict(np.load(reference)), run_index(reference)
        if any(not np.array_equal(index[k], ref_index[k]) for k in ("s1_q", "s1_kind", "s1_true", "s1_e180")):
            raise ValueError(f"{reference} reads another S1 index than {run}")
    if len(held) != len(index["s1_e180"]):
        raise ValueError(f"{len(held)} held flags for {len(index['s1_e180'])} S1 queries")
    out = []
    for path in sorted((p for p in (run / "reads").glob("*.npz") if p.stem.isdigit()), key=lambda p: int(p.stem)):
        raw = dict(np.load(path))
        read = np.zeros(len(held), bool)
        read[index["s1_q"][index["s1_true"].astype(bool) & np.isfinite(raw["s1_u"][:, 0])]] = True
        row: dict = {"step": int(path.stem), "read": "full" if read.all() else "fast"}
        for name, keep in (("all", read), ("held_free", read & ~held)):
            s = subset_sel(index, raw, raw if ref is None else ref, keep, lambdas)
            row[name] = s if ref is not None else {k: s[k] for k in ("queries", "sel")}
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--held-free", action="store_true",
                    help="each read's sel on all S1 queries and on those the series guard does not hold the truth of")
    ap.add_argument("--reference", type=Path, help="--held-free: a read (npz) on the same index every read pairs with")
    ap.add_argument("--sel", type=Path, help="--held-free: ksel's directory (default: the repository's)")
    args = ap.parse_args()
    if args.held_free:
        from casmi.data.held_panels import SERIES, exclusion
        from casmi.spectra import ROOT

        lambdas = json.loads((args.run / "config.json").read_text())["lambdas"]
        held = s1_held(exclusion((SERIES,)), args.sel or ROOT / "data/e2s/ksel")
        for r in held_free(args.run, held, args.reference, lambdas):
            print(json.dumps(r, default=float))
        return
    reads = [json.loads(r) for r in (args.run / "reads.jsonl").read_text().splitlines()]
    keep = ("step", "alpha", "reference", "sel", "vs_ref", "nll", "swap_gate", "e180_rule", "pass", "eligible", "fp32",
            "probe", "gate", "memo", "no_neardup", "held_free")
    for r in reads:
        print(json.dumps({k: r.get(k) for k in keep}, default=float))


if __name__ == "__main__":
    main()
