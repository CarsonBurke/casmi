"""The prior and the decision rule (`docs/history/omni-model-2026-11-15.md`, "Decision rule"; target design,
section 7). Owner: the trainer (`casmi.omni.train` fits the scalar prior after its run).

Two forms, `OmniConfig.prior`:
  "none", "head"  rung 1's: no prior (the mle arm) or its structure-only prior head on the trunk's molecule state,
                  read detached, with its own CE whose denominator leaves the unit's other members' truths out
                  (`casmi.e2s.ktrain.Prior`, reused as is).
  "scalar"        log prior = beta_class + gamma min(log1p(literature), cap): six scalars, no learned plausibility
                  (an NP-likeness reward cost -.017 on e180 C2; popularity alone .81 on the np pool, .12 on the LB).
                  Fitted with everything else frozen (`fit`, beta initialised at log(pi_class / n_class)). It is
                  f(c) alone, so the donor-centred objective gives it no gradient: the joint run never trains it.
                  No class prior is served: `train.fit_prior` fits it on S1 and on S2 after the run's last read and
                  reports both as diagnostics only, calibrated to no LB composition (a class or popularity prior
                  tuned toward the LB fits that population, not the problem).

Decision rule: score(c) = lambda log prior(c) + tau sum_x rho_x log p(x | c, z) + R(c) + own-reference term, a
softmax over metric keys (log-sum-exp over a key's rows).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from casmi.e2s.ktrain import Prior
from casmi.omni.contracts import PRIOR_CLASSES

__all__ = ["DecisionRule", "Prior", "ScalarPrior", "molecule_classes"]

STRUCTURES = Path(__file__).resolve().parents[3] / "data/db/structures.parquet"
def molecule_classes(ik14: pl.Series, path: Path = STRUCTURES) -> tuple[np.ndarray, np.ndarray]:
    """Per molecule (its InChIKey14) its `PRIOR_CLASSES` index and literature count, from the structure database:
    COCONUT or LOTUS members "natural"; other PubChem rows "pubchem_lit" (literature > 0) or "pubchem"; rows not
    in the database "generated_one" (no depth is recorded with them: "generated_deep" has no rows)."""
    want = pl.DataFrame({"ik14": ik14.unique()})
    db = (pl.scan_parquet(path).select("ik14", "in_pubchem", "in_coconut", "in_lotus", "pc_literature")
          .join(want.lazy(), on="ik14", how="semi").collect().unique("ik14"))
    c = PRIOR_CLASSES.index
    t = pl.DataFrame({"ik14": ik14}).join(db, on="ik14", how="left", maintain_order="left").with_columns(
        lit=pl.col("pc_literature").fill_null(0).cast(pl.Float32),
        cls=pl.when(pl.col("in_pubchem").is_null()).then(c("generated_one"))
        .when(pl.col("in_coconut") | pl.col("in_lotus")).then(c("natural"))
        .when(pl.col("pc_literature").fill_null(0) > 0).then(c("pubchem_lit")).otherwise(c("pubchem")).cast(pl.UInt8))
    return t["cls"].to_numpy(writable=True), t["lit"].to_numpy(writable=True)  # callers relabel rows in place


class ScalarPrior(nn.Module):
    """beta_class + gamma min(log1p(lit), cap) per molecule (`m_class`, `m_lit`)."""

    def __init__(self, cap: float = 8.0):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(len(PRIOR_CLASSES)))
        self.gamma = nn.Parameter(torch.zeros(()))
        self.cap = cap

    def forward(self, m_class: torch.Tensor, m_lit: torch.Tensor) -> torch.Tensor:
        """(mols,) float32."""
        return self.beta[m_class.long()] + self.gamma * torch.clamp(torch.log1p(m_lit.float()), max=self.cap)

    @staticmethod
    def fit(m_class: np.ndarray, m_lit: np.ndarray, u: np.ndarray, query: np.ndarray, is_true: np.ndarray,
            weight: np.ndarray, cap: float = 8.0, ridge: float = 1e-3, held: dict[str, float] | None = None) -> dict:
        """The decision rule's prior with the likelihood frozen: per cell (a candidate of a query's list) its class,
        literature count and frozen score `u` (the read's own sum, R included); per query its `weight`. Fits tau,
        gamma and the classes' beta by the queries' weighted listwise CE of the truth under
        tau u + beta_class + gamma min(log1p(lit), cap) (L-BFGS, a `ridge` on beta about its start). beta starts
        analytic, log(pi_class / n_class): pi the weighted truth share of the class, n its weighted mean rows per
        list. "natural" holds its start (the softmax's shift); a class in `held` holds natural's start plus the
        given offset (a class no truth of the population belongs to, S1's generated ones, whose free beta the CE
        would drive to -inf); every other class is fitted. Queries without a truth score are left out. Returns the
        fit: tau, gamma, beta and the start, the held classes, the CE before and after, and the queries used."""
        held = held or {}
        if stray := set(held) - (set(PRIOR_CLASSES) - {"natural"}):
            raise ValueError(f"held classes must be prior classes other than natural: {sorted(stray)}")
        q = np.asarray(query, np.int64)
        ok_q = np.zeros(int(q.max()) + 1 if len(q) else 0, bool)
        ok_q[q[is_true & np.isfinite(u)]] = True
        keep = ok_q[q] & np.isfinite(u)
        q, cls_, lit, u_, tr = q[keep], m_class[keep].astype(np.int64), m_lit[keep], u[keep], is_true[keep]
        used = np.flatnonzero(ok_q)
        _, q = np.unique(q, return_inverse=True)
        nq, k = len(used), len(PRIOR_CLASSES)
        w = np.asarray(weight, np.float64)[used]
        w = w / w.sum()
        pi = np.bincount(cls_[tr], weights=w[q[tr]], minlength=k)
        n = np.bincount(cls_, weights=w[q], minlength=k)
        start = np.log(np.maximum(pi, 1e-6) / np.maximum(n, 1e-6))
        natural = PRIOR_CLASSES.index("natural")
        for c, off in held.items():
            start[PRIOR_CLASSES.index(c)] = start[natural] + off
        free = np.array([c != "natural" and c not in held for c in PRIOR_CLASSES])
        t = lambda x: torch.as_tensor(x)  # noqa: E731
        Q, C, U, L = t(q), t(cls_), t(u_.astype(np.float64)), torch.clamp(torch.log1p(t(lit.astype(np.float64))), max=cap)
        W, T, b0, F = t(w), t(tr), t(start), t(free)
        theta = torch.zeros(2 + int(free.sum()), dtype=torch.float64, requires_grad=True)  # log tau, gamma, d beta

        def parts(th):
            beta = b0.clone()
            beta[F] = b0[F] + th[2:]
            s = torch.exp(th[0]) * U + beta[C] + th[1] * L
            m = torch.full((nq,), -torch.inf, dtype=s.dtype).scatter_reduce(0, Q, s, "amax")
            lse = m + torch.log(torch.zeros(nq, dtype=s.dtype).index_add(0, Q, torch.exp(s - m[Q])))
            return (W * (lse - torch.zeros(nq, dtype=s.dtype).index_add(0, Q[T], s[T]))).sum(), beta

        opt = torch.optim.LBFGS([theta], lr=1, max_iter=500, tolerance_grad=1e-9, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = parts(theta)[0] + ridge * (theta[2:] ** 2).sum()
            loss.backward()
            return loss

        with torch.no_grad():
            ce0 = float(parts(theta)[0])
        opt.step(closure)
        with torch.no_grad():
            ce, beta = parts(theta)
        th = theta.detach()
        beta = beta.numpy().copy()
        if n[PRIOR_CLASSES.index("generated_deep")] == 0 and "generated_deep" not in held:  # no rows: generated_one's
            beta[PRIOR_CLASSES.index("generated_deep")] = beta[PRIOR_CLASSES.index("generated_one")]
        return {"tau": float(torch.exp(th[0])), "gamma": float(th[1]), "cap": cap,
                "beta": dict(zip(PRIOR_CLASSES, beta.tolist(), strict=True)),
                "beta_start": dict(zip(PRIOR_CLASSES, start.tolist(), strict=True)),
                "held": dict(held), "ce_start": ce0, "ce": float(ce), "queries": nq}

    @staticmethod
    def implied_share(fit: dict, m_class: np.ndarray, m_lit: np.ndarray, u: np.ndarray, query: np.ndarray,
                      weight: np.ndarray, rows: np.ndarray) -> float:
        """A fit's implied truth share of `rows` (per cell, bool) on a population: per query the decision rule's
        posterior (softmax of tau u + log prior over the query's cells) summed over those rows, then the
        `weight`-weighted mean over the queries (cells with u NaN left out)."""
        ok = np.isfinite(u)
        q = np.asarray(query, np.int64)[ok]
        s = fit["tau"] * (u[ok] + ScalarPrior.score(fit, m_class[ok], m_lit[ok]))
        _, q = np.unique(q, return_inverse=True)
        nq = int(q.max()) + 1 if len(q) else 0
        m = np.full(nq, -np.inf)
        np.maximum.at(m, q, s)
        z = np.bincount(q, weights=np.exp(s - m[q]), minlength=nq)
        mass = np.bincount(q, weights=np.where(rows[ok], np.exp(s - m[q]), 0), minlength=nq) / z
        w = np.asarray(weight, np.float64)[np.unique(np.asarray(query, np.int64)[ok])]
        return float((w * mass).sum() / w.sum())

    def load_fit(self, fit: dict) -> None:
        """A `fit`'s beta and gamma as this module's parameters (tau is the decision rule's)."""
        with torch.no_grad():
            self.beta.copy_(torch.tensor([fit["beta"][c] for c in PRIOR_CLASSES]))
            self.gamma.fill_(fit["gamma"])
        self.cap = fit["cap"]

    @staticmethod
    def score(fit: dict, m_class: np.ndarray, m_lit: np.ndarray) -> np.ndarray:
        """A fit's log prior per molecule, in units of the frozen score (divided by tau: the rule u + prior)."""
        beta = np.array([fit["beta"][c] for c in PRIOR_CLASSES])
        p = beta[m_class.astype(np.int64)] + fit["gamma"] * np.minimum(np.log1p(m_lit.astype(np.float64)), fit["cap"])
        return p / fit["tau"]


class DecisionRule(nn.Module):
    """score = lambda log prior + tau u + R + own reference, per (query, row); lambda and tau fitted with the prior."""

    def __init__(self):
        super().__init__()
        self.lam = nn.Parameter(torch.ones(()))
        self.tau = nn.Parameter(torch.ones(()))

    def forward(self, log_prior: torch.Tensor, u: torch.Tensor, readout: torch.Tensor | None = None,
                own_ref: torch.Tensor | None = None) -> torch.Tensor:
        """`u` the rho-weighted summed log-likelihood; every input the same shape (rows of a list, or cells)."""
        score = self.lam * log_prior + self.tau * u
        if readout is not None:
            score = score + readout
        if own_ref is not None:
            score = score + own_ref
        return score
