"""Trace every deployed v13 source coefficient on identical archived W1 offers.

The seven log-odds terms are the only players in the exact allocation. Conditional
key probabilities and the Arm1 winners are kept fixed. No outcome is used to fit.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import comb
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logsumexp

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.discovery import incumbent_transfer as archive
from scripts.discovery.v13_weights_replay import load_panel, replay

DEST = Path("data/tmp/v13_weights_20261211")
K = 25
TERMS = (
    "bias",
    "inc_slot1_hyp",
    "inc_rank_adv",
    "f0_hm_gap",
    "e2e_p_absent_c",
    "s2_m1_margin_z",
    "h1_m_level",
)


def shapley(outcomes, n):
    """All subset sizes get equal weight and every term has the same opportunity to enter first."""
    require(outcomes.ndim == 2 and outcomes.shape[1] == 2**n, "missing coalition")
    kernel = np.zeros((2**n, n))
    for index in range(2**n):
        size = index.bit_count()
        for j in range(n):
            present = bool(index & (1 << j))
            kernel[index, j] = (1 if present else -1) / (n * comb(n - 1, size - int(present)))
    result = outcomes @ kernel
    require(
        np.allclose(result.sum(1), outcomes[:, -1] - outcomes[:, 0], atol=1e-12, rtol=0),
        "allocation disagrees",
    )
    return result


def release_features(member, hypothesis):
    """The two release-dependent columns only. Both sources must exist."""
    require(np.isfinite(member).all() and np.isfinite(hypothesis).all(), "missing rank")
    rank_gap = np.log(np.clip(-member, 1, 500)) - np.log(np.clip(-hypothesis, 1, 500))
    return np.column_stack([hypothesis > member, np.clip(rank_gap, -3, 3)])


@dataclass
class Heads:
    gap: np.ndarray
    present: np.ndarray
    key_order: np.ndarray
    target: np.ndarray

    def conditional(self, tau, gamma):
        """Top-k categorical log probabilities in source order, zero contribution for absent sources."""
        raw = (
            self.gap * np.asarray(tau)[None, :, None]
            - np.log(np.arange(1, K + 1)) * np.asarray(gamma)[None, :, None]
        )
        raw = np.where(self.present, raw, -np.inf)
        z = logsumexp(raw, axis=2)
        return raw - np.where(np.isfinite(z), z, 0)[:, :, None]

    def grade(self, logp, odds):
        """Compare only against opposite-source rivals. Preserve archived ik14 tie order."""
        require(odds.ndim == 2 and len(odds) == len(logp) and np.isfinite(odds).all(), "invalid log odds")
        # Arm2 clamps source probabilities before computing its final log score.
        odds = np.clip(odds, -np.log(999999), np.log(999999))
        valid = self.target.any(axis=(1, 2))
        i, h, r = np.nonzero(self.target)
        require(len(i) == int(valid.sum()), "duplicate targets")
        direction = (2 * h - 1)[:, None, None]
        rival = logp[i, 1 - h, None, :]
        own = logp[i, h, r][:, None, None] + direction * odds[i, :, None]
        tied_first = (self.key_order[i, 1 - h] < self.key_order[i, h, r, None])[:, None, :]
        rank = r[:, None] + 1 + ((rival > own) | ((rival == own) & tied_first)).sum(2)
        rr = np.zeros_like(odds, dtype=float)
        rr[i] = np.where(rank <= K, 1 / rank, 0)
        left, right = logp[:, 0, 0, None], logp[:, 1, 0, None] + odds
        hyp_first = self.present[:, 1, 0, None] & (
            (right > left)
            | ((right == left) & (self.key_order[:, 1, 0, None] < self.key_order[:, 0, 0, None]))
        )
        return rr, hyp_first


def make_heads(n, row, h, rank, gap, ik, target):
    idx = np.flatnonzero(rank <= K)
    position = (row[idx], h[idx].astype(int), rank[idx].astype(int) - 1)
    shape = (n, 2, K)
    present = np.zeros(shape, bool)
    present[position] = True
    require(
        present.sum() == len(idx) and not (present[:, :, 1:] & ~present[:, :, :-1]).any(),
        "invalid channel ranks",
    )
    hit = np.zeros(shape, bool)
    hit[position] = target[idx]
    gaps = np.zeros(shape)
    gaps[position] = gap[idx]
    key_order = np.zeros(shape, dtype="S14")
    key_order[position] = ik[idx]
    return Heads(gaps, present, key_order, hit)


def verify_replay(panel, saved, row, arr, logits, logp, tau, gamma):
    h = arr["hyp"].astype(int)
    r = arr["rank_ch"].astype(int) - 1
    raw = arr["gap_ch"] * tau[h] - np.log(r + 1) * gamma[h]
    # Each present source's leader has a zero gap in the literal archive.
    require(np.all(raw[r == 0] == 0), "missing leader scores")
    prior = np.clip(expit(logits[row]), 1e-6, 1 - 1e-6)
    reconstructed = raw + logp[row, h, 0] + np.where(h, np.log(prior), np.log1p(-prior))
    error = np.abs(saved["score"].to_numpy() - reconstructed)
    require(
        np.isfinite(error).all() and error.max() < 1e-8,
        f"different v13 scores on {(error >= 1e-8).sum()} rows, max abs error {error.max()}",
    )
    issued = pl.read_parquet(checked(archive.ROOT / "v13_issued.parquet", archive.ISSUED))
    issued = issued.filter(pl.col("variant") == "ship_raw").select("qid", "issued")
    got = (
        saved.select("qid", "ik14", "mk")
        .with_columns(score=reconstructed)
        .sort(["qid", "score", "ik14"], descending=[False, True, False])
        .group_by("qid")
        .agg(pl.col("mk").head(K))
    )
    pairs = (
        panel.select("qid")
        .join(issued, on="qid", how="left", validate="1:1")
        .join(got, on="qid", how="left", validate="1:1")
    )
    require(
        all((x or []) == (y or []) for x, y in pairs.select("issued", "mk").iter_rows()),
        "different issued order",
    )
    return float(error.max())


def summarize(groups, masks, arrays):
    """Shared pointwise intervals, including effects that can be negative."""
    unique, ix = np.unique(groups, return_inverse=True)
    n = len(unique)
    samples = np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=8192)
    bootstrap = np.vstack([np.ones(n), samples])
    values = np.column_stack(list(arrays.values()))
    out = {}
    for name, select in masks.items():
        totals = np.zeros((n, values.shape[1] + 1))
        np.add.at(totals, ix[select], np.column_stack([np.ones(select.sum()), values[select]]))
        draw = bootstrap @ totals
        require((draw[:, 0] > 0).all(), "empty bootstrap cell")
        out[name] = draw[:, 1:] / draw[:, :1]
    out["mixed"] = 0.85 * out["members"] + 0.15 * out["masked"]
    return {
        k: {
            key: [float(a[0, i]), *np.quantile(a[1:, i], [0.025, 0.975]).tolist()]
            for i, key in enumerate(arrays)
        }
        for k, a in out.items()
    }


def run():
    p = load_panel()
    arm, mod, saved, arr, row, coefficients, level, leader_error = replay(p)
    n = p.height
    require(tuple(arm.pi_feature_names) == TERMS[1:] and arm.channel_norm_k == K, "different Arm2")
    features = np.zeros((n, len(TERMS)))
    features[row, 0] = 1
    features[row, 1:] = arr["X_pi"]
    weights = np.r_[arm.pi_bias, arm.pi_weights]
    contributions = features * weights[None, :]
    tau = np.array([arm.tau_m, arm.tau_h])
    gamma = np.array([arm.gamma_m, arm.gamma_h])
    h = arr["hyp"]
    ik = saved["ik14"].to_numpy().astype("S14")
    y = saved["mk"].to_numpy() == p["truth_key"].to_numpy()[row]
    heads = make_heads(n, row, h, arr["rank_ch"], arr["gap_ch"], ik, y)
    mixed = heads.present[:, :, 0].all(1)
    logp = heads.conditional(tau, gamma)
    logits = contributions.sum(1)
    error = verify_replay(p, saved, row, arr, logits, logp, tau, gamma)
    players = ((np.arange(2 ** len(TERMS))[:, None] >> np.arange(len(TERMS))) & 1).astype(float)
    rr, first = heads.grade(logp, contributions @ players.T)
    require(np.array_equal(rr[:, -1], p["v13_raw_window"].to_numpy()), "changed archived grades")
    share = shapley(rr, len(TERMS))
    top_share = shapley(first.astype(float), len(TERMS))
    both = 6  # bits for the two release terms
    no_rel = (len(players) - 1) ^ both
    no_level = (len(players) - 1) ^ (1 << (len(TERMS) - 1))
    selected = {"deployed": -1, "equal": 0, "no_release": no_rel, "no_release_or_level": no_level ^ both}
    selected.update({"no_" + name: (len(players) - 1) ^ (1 << i) for i, name in enumerate(TERMS)})
    outcomes = {k: rr[:, v] for k, v in selected.items()}
    winners = {k: first[:, v] for k, v in selected.items()}

    # Read the physical incumbent slot layout without changing leader identities,
    # F0, the absent score, or any conditional ranking.
    original = np.full((n, 2), -np.inf)
    np.maximum.at(original, (row, h.astype(int)), mod["release"].to_numpy())
    layout = features.copy()
    layout[mixed, 1:3] = release_features(*original[mixed].T)
    alt = layout @ weights
    odds = {
        "true_slots": alt,
        "held": p["initial_odds"].to_numpy() + p["shift_held"].to_numpy(),
        "pooled": p["initial_odds"].to_numpy() + p["shift_pooled"].to_numpy(),
    }
    # Trace only the direct path through the fixed hypothesis leader level.
    initial = level.sum(1)
    require(
        np.allclose(np.clip(initial[mixed] / 3, -3, 3), features[mixed, -1], atol=1e-9), "wrong leader score"
    )
    for i, name in enumerate(coefficients):
        odds["level_no_" + name] = (
            logits - contributions[:, -1] + weights[-1] * np.clip((initial - level[:, i]) / 3, -3, 3)
        )
    alt_rr, alt_first = heads.grade(logp, np.column_stack(list(odds.values())))
    for i, name in enumerate(odds):
        outcomes[name] = alt_rr[:, i]
        winners[name] = alt_first[:, i]
    for name, t, g in (("rank_only", np.zeros(2), gamma), ("shared_unit", np.ones(2), np.ones(2))):
        r, f = heads.grade(heads.conditional(t, g), logits[:, None])
        outcomes[name] = r[:, 0]
        winners[name] = f[:, 0]
    effects = {"deployed": outcomes["deployed"], "equal": outcomes["equal"]}
    effects.update({"minus_" + k: rr[:, -1] - v for k, v in outcomes.items() if k != "deployed"})
    effects["release_x_level"] = rr[:, -1] - rr[:, no_rel] - rr[:, no_level] + rr[:, no_level ^ both]
    effects["pooled_minus_held"] = outcomes["pooled"] - outcomes["held"]
    effects.update({"shapley_" + k: share[:, j] for j, k in enumerate(TERMS)})
    masked = p["masked_c3"].to_numpy()
    masks = {
        "members": ~masked,
        "masked": masked,
        "NP97": masked & (p["pool"].to_numpy() == "np"),
        "Enveda141": masked & (p["pool"].to_numpy() == "e180"),
    }
    require([int(x.sum()) for x in masks.values()] == [607, 238, 97, 141], "different roster")
    statistics = summarize(p["merged_family"].to_numpy(), masks, effects)
    summaries = {}
    direction = np.zeros(n)
    direction[mixed] = logp[mixed, 1, 0] - logp[mixed, 0, 0]
    for cell, mask in masks.items():
        take = mixed & mask
        summaries[cell] = {
            "n_two": int(take.sum()),
            "first_changed": int((features[take, 1] != layout[take, 1]).sum()),
            "advantage_changed": int((np.abs(features[take, 2] - layout[take, 2]) > 1e-10).sum()),
            "mean_logits": dict(zip(TERMS, contributions[take].mean(0).tolist(), strict=True)),
            "mean_leader_margin_offset": float(direction[take].mean()),
            "mean_leader_components": dict(zip(coefficients, level[take].mean(0).tolist(), strict=True)),
            "shapley_hyp_first": dict(zip(TERMS, top_share[take].mean(0).tolist(), strict=True)),
            "hyp_first": {k: int(v[take].sum()) for k, v in winners.items()},
            "switches": {k: int((v[take] != winners["deployed"][take]).sum()) for k, v in winners.items()},
            "rr": {k: float(v[mask].mean()) for k, v in outcomes.items()},
        }
    audit = p.select("uid", "qid", "merged_family", "masked_c3", "pool").with_columns(
        two_sided=mixed,
        logit=logits,
        true_slot_logit=alt,
        leader_adjustment=direction,
        **{"effect_" + k: contributions[:, j] for j, k in enumerate(TERMS)},
        **{"level_" + k: level[:, j] for j, k in enumerate(coefficients)},
        **{"attribution_" + k: share[:, j] for j, k in enumerate(TERMS)},
        **{"rr_" + k: v for k, v in outcomes.items()},
        **{"hyp_" + k: v for k, v in winners.items()},
    )
    DEST.mkdir(exist_ok=True, parents=True)
    path = DEST / "audit.parquet"
    audit.write_parquet(path)
    report = {
        "selection_eligible": False,
        "roster": n,
        "offers": len(row),
        "two_sided": int(mixed.sum()),
        "arm2": arm.to_dict(),
        "leader_coefficients": coefficients,
        "max_abs_error": error,
        "max_abs_leader_error": leader_error,
        "effects": statistics,
        "by_cell": summaries,
        "usage": process(),
        "audit_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (DEST / "report.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    print({k: v for k, v in report.items() if k not in ("effects", "by_cell", "arm2")})
    for name, values in statistics.items():
        print(name, {k: round(v[0], 6) for k, v in values.items() if not k.startswith("minus_level_no_")})


if __name__ == "__main__":
    run()
