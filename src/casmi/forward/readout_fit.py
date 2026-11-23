"""Fit W1 peak readout heads against explicit held-out donor folds."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import polars as pl
import torch

from casmi.forward.likelihood import scatter_lse
from casmi.forward.readout import KEYS, PeakCache, Readout, peak_features


@dataclass(frozen=True)
class ReadoutFit:
    hidden: int = 32
    lr: float = .002
    weight_decay: float = .0001
    epochs: int = 20
    batch_queries: int = 32


W1_READOUT_FIT = ReadoutFit()


class ListwiseReadout(Readout):
    """The archived W1 head trained on a ragged batch of whole queries."""

    def __init__(self, hidden: int):
        super().__init__(hidden)
        torch.nn.init.zeros_(self.h[-1].weight)
        torch.nn.init.zeros_(self.h[-1].bias)

    def forward(self, x, w, cand, ll):
        return self.a * ll + torch.zeros_like(ll).index_add_(0, cand, w * self.h(x).squeeze(-1))


class TrainingPeaks:
    def __init__(self, cache: PeakCache, labels: pl.DataFrame, qids: np.ndarray, device: torch.device):
        scored = [valid for valid, _, _ in cache.query_rows()]
        if not scored:
            raise ValueError("no supported donor shortlist rows have measured peaks")
        rows = pl.concat(scored).join(labels.select(*KEYS, "is_true"), on=KEYS, how="left", validate="1:1")
        counts = pl.DataFrame(list(cache.queries.values())).select("qid", pl.col("peak_off").alias("query_off"))
        rows = rows.join(counts.cast({"qid": rows.schema["qid"]}), on="qid", how="left", validate="m:1").sort(KEYS)
        q = np.searchsorted(qids, rows["qid"].to_numpy())
        if (q >= len(qids)).any() or not np.array_equal(qids[q], rows["qid"].to_numpy()) or rows["is_true"].null_count():
            raise ValueError("a supported forward row is missing its donor query or truth label")
        self.source_rows = rows["_row"].to_numpy()
        self.starts = np.searchsorted(q, np.arange(len(qids) + 1))
        self.q = torch.as_tensor(q, device=device)
        self.device = device
        self.truth_queries = q[rows["is_true"].to_numpy()]
        self.off, self.n, self.query_off = (
            torch.tensor(rows[name].to_numpy(), dtype=torch.int64, device=device)
            for name in ("peak_off", "n_peaks", "query_off")
        )
        self.ll = torch.tensor(rows["fwd_ll"].to_numpy(), dtype=torch.float32, device=device)
        self.truth = torch.tensor(rows["is_true"].to_numpy(), device=device)
        self.density, self.desc, self.w = (torch.tensor(x, device=device) for x in
                                           (cache.density, cache.descriptors, cache.weight))
        self.best = torch.full((len(self.w),), -torch.inf, device=device)
        self.reach = torch.zeros(len(self.w), device=device)
        denom = torch.zeros_like(self.reach)
        for start in range(0, len(qids), 32):
            at = self.rows(np.arange(start, min(start + 32, len(qids))))
            _, density, obs = self.expand(at)
            d = self.density[density].float()
            self.best.scatter_reduce_(0, obs, d, reduce="amax")
            self.reach.index_add_(0, obs, torch.isfinite(d).float())
            denom.index_add_(0, obs, torch.ones_like(d))
        self.reach /= denom.clamp(min=1)

    def rows(self, queries: np.ndarray) -> torch.Tensor:
        at = np.concatenate([np.arange(self.starts[q], self.starts[q + 1]) for q in queries])
        return torch.as_tensor(at, device=self.device)

    def expand(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        count = self.n[rows]
        cand = torch.repeat_interleave(torch.arange(len(rows), device=self.device), count)
        local = torch.arange(len(cand), device=self.device) - torch.repeat_interleave(count.cumsum(0) - count, count)
        return cand, self.off[rows][cand] + local, self.query_off[rows][cand] + local

    def batch(self, queries: np.ndarray):
        at = self.rows(queries)
        cand, density, obs = self.expand(at)
        features = peak_features(self.density[density], self.best[obs], self.reach[obs], self.desc[obs])
        q = self.q[at]
        unique = torch.unique(q)
        return at, features, self.w[obs].float(), cand, self.ll[at], self.truth[at], torch.searchsorted(unique, q), unique


def fit_fold(table: TrainingPeaks, train: np.ndarray, weight: torch.Tensor, cfg: ReadoutFit) -> ListwiseReadout:
    model = ListwiseReadout(cfg.hidden).to(table.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * -(-len(train) // cfg.batch_queries)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: .5 * (1 + np.cos(np.pi * i / steps)))
    rng = np.random.default_rng(0)
    for _ in range(cfg.epochs):
        order = rng.permutation(train)
        for start in range(0, len(order), cfg.batch_queries):
            _, x, w, cand, ll, truth, local, q = table.batch(order[start:start + cfg.batch_queries])
            opt.zero_grad(set_to_none=True)
            score = model(x, w, cand, ll)
            nll = scatter_lse(score, local, len(q)) - scatter_lse(score.masked_fill(~truth, -torch.inf), local, len(q))
            mass = weight[q]
            ((mass * nll).sum() / mass.sum()).backward()
            opt.step()
            schedule.step()
    return model.eval()


def fit_oof(
    cache: PeakCache, labels: pl.DataFrame, folds: pl.DataFrame, weights: pl.DataFrame, device: torch.device,
    cfg: ReadoutFit = W1_READOUT_FIT,
) -> tuple[np.ndarray, dict, pl.DataFrame]:
    mapping = folds.join(weights, on="qid", how="left", validate="1:1", maintain_order="left")
    qids, fold = mapping["qid"].to_numpy(), mapping["fold"].to_numpy()
    weight = mapping["w"].fill_null(0).to_numpy()
    if not mapping["qid"].is_sorted() or set(fold) != set(range(5)) or not np.isfinite(weight).all():
        raise ValueError("the readout requires finite weights and a signed five-fold donor map")
    table = TrainingPeaks(cache, labels, qids, device)
    trainable = np.zeros(len(qids), bool)
    trainable[table.truth_queries] = True
    trainable &= weight > 0
    w = torch.tensor(weight, dtype=torch.float32, device=device)
    out = np.full(len(cache.input), np.nan, np.float32)
    states, members = [], []
    torch.manual_seed(0)
    for f in range(5):
        train = np.flatnonzero(trainable & (fold != f))
        if not len(train):
            raise ValueError(f"donor readout head {f} has no supported training truths")
        model = fit_fold(table, train, w, cfg)
        states.append({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()})
        members.append(pl.DataFrame({"qid": qids[train], "head": np.full(len(train), f, np.int8)}))
        held = np.flatnonzero(fold == f)
        with torch.no_grad():
            for start in range(0, len(held), cfg.batch_queries):
                at, x, wp, cand, ll, _, local, q = table.batch(held[start:start + cfg.batch_queries])
                score = model(x, wp, cand, ll)
                best = torch.full((len(q),), -torch.inf, device=device).scatter_reduce_(0, local, score, "amax")
                values = (score - best[local]).cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError(f"donor readout head {f} produced nonfinite scores")
                out[table.source_rows[at.cpu().numpy()]] = values
    if np.isnan(out[table.source_rows]).any():
        raise ValueError("a supported donor was not read by its held-out head")
    return out, {"config": asdict(cfg), "folds": states}, pl.concat(members)
