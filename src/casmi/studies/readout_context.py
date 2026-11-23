"""Forward readout with shortlist-robust relative features: standalone effect and composition sensitivity.

The W1 readout (`casmi.forward.readout`) adds to a * fwd_ll a sum over the query's peaks of w_p h(features_p).
Two of its eight features read the other listed candidates:
- relative = density - best, where best is the maximum density at that peak over every supported candidate in
  the query list (all formulas);
- reach, the share of those candidates that explain the peak.
A candidate's score therefore depends on what else is listed. One strong decoy of another formula moves every
candidate's features, and list composition differs between evaluation and the hidden test. On the LB the
readout gave -0.007 after +0.011 offline.

Context variants, each refit on the same protocol:
  query    production: best and reach over the whole query list
  formula  best and reach over the candidate's same-formula group (the competition's ranking unit)
  rival5   relative to the mean of the 5 strongest *other* same-formula candidates at that peak (densities
           floored at FLOOR), with reach over the others; leave-one-out, so the candidate is not compared with itself
  none     no cross-candidate feature (relative = reach = 0): the candidate's own densities and the spectrum's
           descriptors only, so scores cannot depend on the list

Protocol. The rows are the frozen A3 shortlist's truth-present formula groups (`fgate_standalone.rows`), with
fwd-v2's peak cache. Each variant fits the W1 head (8 -> 32 -> 32 -> 1 plus a scale on fwd_ll, zero-initialised
correction). The loss is a listwise softmax over the truth's formula group, with one weight per group. Fits run
on A3's five query folds out of fold, over every pool (e180 included), for 20 epochs, BF16 and compiled on
CUDA. The standalone metric is `fgate_standalone.standalone` (np/pub/e180 x C1-C3); the score is null where
fwd_ll is unsupported.

The production fwd_readout is shown for reference only. It was fitted differently: listwise over the whole
query list, np/pub popularity weights, and nested folds.

Sensitivity. Contexts are recomputed under list perturbations and the same out-of-fold heads rescore. Each
perturbation is applied to the base list:
  drop_generated   remove generated (structural-edit) non-truth candidates (40% of non-truth rows)
  drop_formulas    remove every candidate outside truth-present formula groups (moves only `query`)
  duplicate_rival  list the strongest same-formula non-truth candidate (by fwd_ll) a second time
  extreme_decoy    add one same-formula decoy whose density at every peak is the query-wide best + 3
Metrics are on the original rows kept by the perturbation, scored before and after:
- RR change (all, np/pub headline macro, e180 macro);
- mean absolute within-group score change, against the within-group score spread.
A list-independent score has zero change by construction.

    mlq submit --memory SIZE -- .venv/bin/python -m casmi.studies.readout_context
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit, prange
from torch import nn

from casmi.cuda_graph import compiled
from casmi.studies.fgate_standalone import paired_cells, rows, selected_queries, standalone
from casmi.studies.p5 import PEAKS
from casmi.studies.poe import FOLDS, QUERIES, ROOT, SHORT

OUT = ROOT / "data/tmp/fgate_20261109/readout"
VARIANTS = ("query", "formula", "rival5", "none")
PERTURBATIONS = ("drop_generated", "drop_formulas", "duplicate_rival", "extreme_decoy")
FLOOR = -30.0
TOPK = 5
EXTREME = 3.0
EPOCHS = 20
HEADLINE = ("all", "headline np/pub C2/C3 macro", "e180 C2/C3 macro", "all unselected",
            "headline np/pub C2/C3 macro unselected", "e180 C2/C3 macro unselected")


@njit(cache=True)
def _insert(top, v):
    """Insert v into the descending array `top`, dropping its smallest entry."""
    k = len(top) - 1
    if v <= top[k]:
        return
    while k > 0 and top[k - 1] < v:
        top[k] = top[k - 1]
        k -= 1
    top[k] = v


@njit(parallel=True, cache=True)
def contexts(dens, off, npk, ctx_start, ctx_rows, tgt_start, tgt_rows, tgt_cell, tgt_member, mode, src, src_off,
             n_cells):
    """Relative density and reach for every target cell, one parallel task per context.

    Context g has members ctx_rows[ctx_start[g]:ctx_start[g+1]] and targets tgt_rows[tgt_start[g]:tgt_start[g+1]],
    all rows of one query and so one peak layout. src_off[g] >= 0 adds a synthetic member with density
    src[src_off[g] + j] at peak j. mode 0: best and reach over the members, self included (production).
    mode 1: leave-one-out, relative to the mean of the TOPK strongest other members (floored at FLOOR), with
    reach over the others.
    """
    rel = np.zeros(n_cells, np.float32)
    reach = np.zeros(n_cells, np.float32)
    for g in prange(len(ctx_start) - 1):
        t0, t1 = tgt_start[g], tgt_start[g + 1]
        if t0 == t1:
            continue
        top = np.empty(TOPK + 1)
        for j in range(npk[tgt_rows[t0]]):
            best, count, size = -np.inf, 0, 0
            top[:] = -np.inf
            for i in range(ctx_start[g], ctx_start[g + 1]):
                v = dens[off[ctx_rows[i]] + j]
                size += 1
                count += np.isfinite(v)
                best = max(best, v)
                _insert(top, max(v, FLOOR))
            if src_off[g] >= 0:
                v = src[src_off[g] + j]
                size += 1
                count += np.isfinite(v)
                best = max(best, v)
                _insert(top, max(v, FLOOR))
            for t in range(t0, t1):
                d = dens[off[tgt_rows[t]] + j]
                c = tgt_cell[t] + j
                if mode == 0:
                    reach[c] = count / max(size, 1)
                    if not np.isfinite(d):
                        rel[c] = -np.inf
                    else:
                        rel[c] = d - best if np.isfinite(best) else d
                    continue
                own = max(d, FLOOR)
                skip = tgt_member[t]
                others = size - (1 if skip else 0)
                reach[c] = (count - (1 if skip and np.isfinite(d) else 0)) / max(others, 1)
                wanted = min(others, TOPK)
                used, ref = 0, 0.0
                for k in range(TOPK + 1):
                    if used == wanted:
                        break
                    if skip and top[k] == own:
                        skip = False
                        continue
                    ref += top[k]
                    used += 1
                if not np.isfinite(d):
                    rel[c] = -np.inf
                else:
                    rel[c] = own - ref / used if used else 0.0
    return rel, reach


@njit(parallel=True, cache=True)
def query_best(dens, off, npk, qoff, ctx_start, ctx_rows, n_query_peaks):
    """Per query peak, the maximum density over the query's member rows (contexts are queries)."""
    out = np.full(n_query_peaks, -np.inf, np.float32)
    for g in prange(len(ctx_start) - 1):
        if ctx_start[g] == ctx_start[g + 1]:
            continue
        first = ctx_rows[ctx_start[g]]
        for i in range(ctx_start[g], ctx_start[g + 1]):
            r = ctx_rows[i]
            for j in range(npk[first]):
                out[qoff[first] + j] = max(out[qoff[first] + j], dens[off[r] + j])
    return out


def grouped(ids: np.ndarray, members: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """CSR layout of `members` (row indices) by `ids[members]`, for ids in 0..n-1."""
    ordered = members[np.argsort(ids[members], kind="stable")]
    return np.searchsorted(ids[ordered], np.arange(n + 1)), ordered


class Head(nn.Module):
    """The W1 readout head (`scripts/fcp/transfer_readout.StaticReadout`) on flat per-cell features."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.h = nn.Sequential(nn.Linear(8, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                               nn.Linear(hidden, 1))
        nn.init.zeros_(self.h[-1].weight)
        nn.init.zeros_(self.h[-1].bias)
        self.a = nn.Parameter(torch.ones(()))

    def forward(self, d, rel, reach, desc, w, local, ll):
        x = torch.cat([torch.stack([torch.tanh(d / 8), torch.sigmoid(d), torch.tanh(rel / 8), reach], -1), desc], -1)
        correction = self.h(x).squeeze(-1).float() * w
        return self.a.float() * ll + torch.zeros_like(ll).index_add_(0, local, correction)


def listwise(score, truth, group, n_groups: int):
    """Mean over groups of -log(softmax mass on the group's truths); every group holds a truth."""
    def lse(x):
        m = torch.full((n_groups,), -torch.inf, device=x.device).scatter_reduce(0, group, x, "amax")
        m = torch.where(torch.isfinite(m), m, 0).detach()
        return torch.log(torch.zeros(n_groups, device=x.device).index_add_(0, group, torch.exp(x - m[group]))) + m
    return (lse(score) - lse(score.masked_fill(~truth, -torch.inf))).mean()


class Study:
    """A3 rows, the population's peak cells on the GPU in (fold, group) order, and chunked batches."""

    def __init__(self, cap: int):
        short = pl.read_parquet(SHORT, columns=["qid", "ik14", "formula", "is_true", "fwd_ll", "generated",
                                                "fwd_readout"])
        layout = pl.read_parquet(PEAKS / "cands.parquet")
        qlayout = pl.read_parquet(PEAKS / "queries.parquet").select(
            pl.col("qid").cast(pl.UInt32), pl.col("peak_off").alias("qoff"))
        a = short.with_row_index("row").join(layout, on=["qid", "ik14"], how="left", maintain_order="left").join(
            qlayout, on="qid", how="left", maintain_order="left")
        if a.height != short.height:
            raise ValueError("peak layout keys are not unique")
        a = a.with_columns(
            supported=(pl.col("peak_off").is_not_null() & pl.col("fwd_ll").is_not_null()
                       & (pl.col("n_peaks") > 0)).fill_null(False),
            query=pl.col("qid").rank("dense").cast(pl.Int64) - 1,
            group=pl.struct("qid", "formula").rank("dense").cast(pl.Int64) - 1)
        a = a.with_columns(present=(pl.col("is_true") & pl.col("supported")).any().over("group"))
        if a.filter("supported").group_by("qid").agg(pl.col("n_peaks").n_unique() > 1)["n_peaks"].any():
            raise ValueError("a query's candidates disagree on its peak layout")
        self.all = a
        # Standalone table: every truth-present group row (supported or not), with its A3 row index.
        self.table = rows().drop("smiles").join(a.select("qid", "ik14", "row", "fwd_ll", "fwd_readout"),
                                                on=["qid", "ik14"], how="left", maintain_order="left")
        if self.table["row"].null_count():
            raise ValueError("standalone rows are missing from the shortlist")
        folds = pl.read_parquet(FOLDS).select(pl.col("qid").cast(pl.UInt32), "fold")
        pop = a.filter(pl.col("present") & pl.col("supported")).join(folds, on="qid", how="left")
        if pop["fold"].null_count():
            raise ValueError("a population query has no fold")
        self.pop = pop.sort("fold", "group", "row")
        prow = self.pop["row"].to_numpy()
        npk = self.pop["n_peaks"].to_numpy().astype(np.int64)
        self.cell = np.r_[0, np.cumsum(npk)]
        self.dens = np.load(PEAKS / "dens.npy").astype(np.float32)
        self.off = a["peak_off"].fill_null(0).to_numpy().astype(np.int64)
        self.npk = a["n_peaks"].fill_null(0).to_numpy().astype(np.int64)
        self.qoff = a["qoff"].fill_null(0).to_numpy().astype(np.int64)
        weights = np.load(PEAKS / "w.npy").astype(np.float32)
        self.n_query_peaks = len(weights)
        within = np.arange(self.cell[-1]) - np.repeat(self.cell[:-1], npk)
        local_group = np.r_[0, np.cumsum(np.diff(self.pop["group"].to_numpy()) != 0)].astype(np.int64)
        cuda = torch.device("cuda")
        self.t = {
            "dens": torch.as_tensor(self.dens[np.repeat(self.off[prow], npk) + within], device=cuda),
            "qpeak": torch.as_tensor(np.repeat(self.qoff[prow], npk) + within, device=cuda),
            "row": torch.as_tensor(np.repeat(np.arange(self.pop.height), npk), device=cuda),
            "desc": torch.as_tensor(np.load(PEAKS / "desc.npy"), device=cuda),
            "w": torch.as_tensor(weights, device=cuda),
            "ll": torch.as_tensor(self.pop["fwd_ll"].to_numpy().astype(np.float32), device=cuda),
            "truth": torch.as_tensor(self.pop["is_true"].to_numpy(), device=cuda),
            "group": torch.as_tensor(local_group, device=cuda),
        }
        # Chunks: runs of whole groups of one fold, at most `cap` cells (a larger group is its own chunk).
        fold = self.pop["fold"].to_numpy()
        bounds = np.r_[0, np.flatnonzero(np.diff(local_group)) + 1, self.pop.height]
        self.chunks, r0 = [], 0
        for g0, g1 in zip(bounds[:-1], bounds[1:], strict=True):
            if g0 > r0 and (fold[g0] != fold[r0] or self.cell[g1] - self.cell[r0] > cap):
                self.chunks.append((int(fold[r0]), r0, int(g0)))
                r0 = int(g0)
        self.chunks.append((int(fold[r0]), r0, self.pop.height))
        self.chunks = [(f, r0, r1, int(local_group[r0]), int(local_group[r1 - 1]) + 1) for f, r0, r1 in self.chunks]

    def context(self, variant: str, keep: np.ndarray | None = None, extra: str | None = None):
        """(relative, reach) per population cell on the GPU; `keep` masks A3 rows, `extra` adds a member."""
        if variant == "none":
            z = torch.zeros_like(self.t["dens"])
            return z, z
        key = "query" if variant == "query" else "group"
        member = self.all["supported"].to_numpy().copy()
        if keep is not None:
            member &= keep
        ids = self.all[key].to_numpy()
        n_ctx = int(ids.max()) + 1
        ctx_start, ctx_rows = grouped(ids, np.flatnonzero(member), n_ctx)
        prow = self.pop["row"].to_numpy()
        position = np.arange(len(prow))
        order = position[np.argsort(ids[prow], kind="stable")]
        tgt_start = np.searchsorted(ids[prow][order], np.arange(n_ctx + 1))
        src, src_off = np.zeros(1, np.float32), np.full(n_ctx, -1, np.int64)
        if extra == "extreme_decoy":
            q = self.all["query"].to_numpy()
            q_start, q_rows = grouped(q, np.flatnonzero(member), int(q.max()) + 1)
            src = query_best(self.dens, self.off, self.npk, self.qoff, q_start, q_rows, self.n_query_peaks) + EXTREME
            first = self.pop.group_by(key).agg(pl.col("row").first())
            src_off[first[key].to_numpy()] = self.qoff[first["row"].to_numpy()]
        elif extra == "duplicate_rival":
            rival = self.pop.filter(~pl.col("is_true") & pl.Series(member[prow])).sort("fwd_ll", descending=True)
            rival = rival.group_by(key).agg(pl.col("row").first())
            src = self.dens
            src_off[rival[key].to_numpy()] = self.off[rival["row"].to_numpy()]
        elif extra is not None:
            raise ValueError(f"unknown synthetic member {extra!r}")
        rel, reach = contexts(self.dens, self.off, self.npk, ctx_start, ctx_rows, tgt_start, prow[order],
                              self.cell[:-1][order], member[prow][order], 1 if variant == "rival5" else 0, src,
                              src_off, int(self.cell[-1]))
        return torch.as_tensor(rel, device="cuda"), torch.as_tensor(reach, device="cuda")

    def inputs(self, chunk, rel, reach):
        _, r0, r1, g0, g1 = chunk
        c0, c1 = int(self.cell[r0]), int(self.cell[r1])
        t = self.t
        qp = t["qpeak"][c0:c1]
        return ((t["dens"][c0:c1], rel[c0:c1], reach[c0:c1], t["desc"][qp], t["w"][qp], t["row"][c0:c1] - r0,
                 t["ll"][r0:r1]), t["truth"][r0:r1], t["group"][r0:r1] - g0, g1 - g0)


class Fitter:
    """One compiled head reset per fold (the production readout's shared-storage pattern)."""

    def __init__(self, study: Study):
        torch.manual_seed(0)
        self.study = study
        self.model = Head().cuda()
        self.initial = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

        def objective(features, truth, group, n_groups, active=self.model):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score = active(*features)
            return listwise(score, truth, group, n_groups)

        def predict(features, active=self.model):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return active(*features)

        # One dynamic graph each; a chunk of one group specialises n_groups to 1 (Dynamo's 0/1 rule), and grad mode
        # and divisibility guards may split it again: 8 each.
        self.objective = compiled(objective, variants=8, dynamic=True)
        self.predict = compiled(predict, variants=8, dynamic=True)

    def oof(self, rel, reach) -> tuple[list[dict], float]:
        """Five out-of-fold head states (fold f's head never saw fold f) and the fit seconds."""
        start = time.monotonic()
        states = []
        for fold in range(5):
            self.model.load_state_dict(self.initial)
            self.model.train()
            train = [c for c in self.study.chunks if c[0] != fold]
            opt = torch.optim.AdamW(self.model.parameters(), lr=0.002, weight_decay=1e-4)
            total = EPOCHS * len(train)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s, n=total: 0.5 * (1 + np.cos(np.pi * s / n)))
            rng = np.random.default_rng(fold)
            for _ in range(EPOCHS):
                for i in rng.permutation(len(train)):
                    loss = self.objective(*self.study.inputs(train[i], rel, reach))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
            states.append({k: v.detach().clone() for k, v in self.model.state_dict().items()})
        torch.cuda.synchronize()
        return states, time.monotonic() - start

    @torch.no_grad()
    def scores(self, states: list[dict], rel, reach) -> np.ndarray:
        """Population-ordered out-of-fold scores."""
        out = torch.empty(self.study.pop.height, device="cuda")
        self.model.eval()
        for fold, state in enumerate(states):
            self.model.load_state_dict(state)
            for chunk in self.study.chunks:
                if chunk[0] == fold:
                    out[chunk[1]:chunk[2]] = self.predict(self.study.inputs(chunk, rel, reach)[0]).float()
        return out.cpu().numpy()


def table_with(study: Study, columns: dict[str, np.ndarray], keep: np.ndarray | None = None) -> pl.DataFrame:
    """The standalone table with population-ordered scores attached (null off the population), `keep`-filtered."""
    t = study.table
    row = t["row"].to_numpy()
    for name, values in columns.items():
        full = np.full(study.all.height, np.nan, np.float32)
        full[study.pop["row"].to_numpy()] = values
        t = t.with_columns(pl.Series(name, full[row], nan_to_null=True))
    return t if keep is None else t.filter(pl.Series(keep[row]))


def summary(result: dict) -> dict:
    cells = [f"{p}/{k}{u}" for u in ("", " unselected") for p in ("np", "pub", "e180") for k in ("C1", "C2", "C3")]
    keys = (*HEADLINE, *cells)
    return {k: None if result[k]["rr25"] is None else round(result[k]["rr25"], 4) for k in keys if k in result}


def within_group_shift(study: Study, a: np.ndarray, b: np.ndarray, kept: np.ndarray) -> dict:
    """Mean |score change - its group mean| over kept population rows, and the mean within-group score std."""
    t = study.pop.select("group").with_columns(pl.Series("a", a.astype(np.float64)),
                                               pl.Series("d", (b - a).astype(np.float64))).filter(pl.Series(kept))
    return t.select(shift=(pl.col("d") - pl.col("d").mean().over("group")).abs().mean(),
                    spread=pl.col("a").std().over("group").mean()).row(0, named=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--cap", type=int, default=1 << 21, help="peak cells per batch")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("readout fits require CUDA; no CPU fallback")
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    study = Study(args.cap)
    fitter = Fitter(study)
    meta = pl.read_parquet(QUERIES).select("qid", "pool", "cls")
    selected = selected_queries()
    rng = np.random.default_rng(0)
    a = study.all
    keeps = {"drop_generated": ~(a["generated"] & ~a["is_true"]).to_numpy(),
             "drop_formulas": a["present"].to_numpy(), "duplicate_rival": None, "extreme_decoy": None}
    prow = study.pop["row"].to_numpy()
    report = {"population_rows": study.pop.height, "groups": int(study.pop["group"].n_unique()),
              "peak_cells": int(study.cell[-1]), "chunks": len(study.chunks), "epochs": EPOCHS,
              "setup_seconds": round(time.monotonic() - start, 1), "variants": {}}
    reference = standalone(study.table, ["fwd_ll", "fwd_readout"], meta, selected)
    report["reference"] = {k: summary(v) for k, v in reference.items()}
    print(json.dumps({k: report[k] for k in ("population_rows", "peak_cells", "chunks", "setup_seconds", "reference")}),
          flush=True)
    for variant in args.variants:
        t0 = time.monotonic()
        rel, reach = study.context(variant)
        context_seconds = time.monotonic() - t0
        states, fit_seconds = fitter.oof(rel, reach)
        base = fitter.scores(states, rel, reach)
        np.save(args.out / f"{variant}_oof.npy", base)
        t = table_with(study, {variant: base})
        entry = {"standalone": summary(standalone(t, [variant], meta, selected)[variant]),
                 "vs_fwd_ll": paired_cells(t, variant, "fwd_ll", meta, selected, rng),
                 "vs_production_readout": paired_cells(t, variant, "fwd_readout", meta, selected, rng),
                 "scale_a": [round(float(s["a"]), 4) for s in states], "context_seconds": round(context_seconds, 1),
                 "fit_seconds": round(fit_seconds, 1), "sensitivity": {}}
        for name in PERTURBATIONS:
            keep = keeps[name]
            prel, preach = study.context(variant, keep, None if keep is not None else name)
            moved = fitter.scores(states, prel, preach)
            kept = np.ones(study.pop.height, bool) if keep is None else keep[prow]
            res = standalone(table_with(study, {"before": base, "after": moved}, keep), ["before", "after"], meta,
                             selected)
            before, after = summary(res["before"]), summary(res["after"])
            entry["sensitivity"][name] = {
                "kept_population_rows": int(kept.sum()),
                "rr_change": {k: round(after[k] - before[k], 4) for k in HEADLINE if after[k] is not None},
                "rr_after": after,
                **{k: round(v, 4) for k, v in within_group_shift(study, base, moved, kept).items()}}
        report["variants"][variant] = entry
        print(json.dumps({variant: entry}), flush=True)
        (args.out / f"report_{variant}.json").write_text(json.dumps(entry, indent=2) + "\n")
    report["seconds"] = round(time.monotonic() - start, 1)
    (args.out / f"study_{'_'.join(args.variants)}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
