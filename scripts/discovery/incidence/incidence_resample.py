"""Propagate the batch-estimated incidence uncertainty with fixed upstream coefficients."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import betaincc, expit, logit

from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from casmi.metric import expected_rr, grouped_rr, place
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor, incidence
from scripts.discovery import incidence_model as model

RECEIPT = "f43e2be05a97edaa2e3a6d3e1bfaf15edf95379607299d0af71f56cc7f51041d"


def rates(counts, wins):
    """Evaluate the same posterior at family-bootstrap multiplicities."""
    top, tail = wins.T
    a = counts[:, top & ~tail].sum(axis=1) + 0.5
    b = counts[:, tail & ~top].sum(axis=1) + 0.5
    mass = 2 * a * betaincc(a + 1, b, 0.5) - (a + b) * betaincc(a, b, 0.5)
    return np.clip(mass / (counts.sum(axis=1) + 1.5), model.EPS, 1 - model.EPS)


def shifts(counts, logits, rate):
    """Solve weighted logistic roots with bounded Newton steps."""
    n = counts.sum(axis=1)
    require((n > 0).all() and len(rate) == len(counts), "empty or mismatched batch")
    target = logit(rate)
    lo, hi = target - logits.max() - 1, target - logits.min() + 1
    x = target - counts @ logits / n
    pending = np.arange(len(n))
    for _ in range(60):
        y = x[pending]
        p = expit(y[:, None] + logits)
        w = counts[pending] * p
        diff = w.sum(axis=1) - n[pending] * rate[pending]
        todo = np.abs(diff) > n[pending] * np.minimum(rate[pending], 1 - rate[pending]) * 1e-10
        if not todo.any():
            return x
        deriv = (w * (1 - p)).sum(axis=1)[todo]
        pending = pending[todo]
        y, diff = y[todo], diff[todo]
        lo[pending] = np.where(diff < 0, y, lo[pending])
        hi[pending] = np.where(diff > 0, y, hi[pending])
        step = y - diff / np.maximum(deriv, 1e-100)
        ok = (step > lo[pending]) & (step < hi[pending])
        x[pending] = np.where(ok, step, 0.5 * (lo[pending] + hi[pending]))
    raise ValueError("unconverged intercept")


def rerank(scores, new, truth, offset):
    """Apply canonical tie tolerance, including when the truth itself moves."""
    require(truth.sum() <= 1, "noncanonical keys")
    if not truth.any():
        return np.zeros(len(offset))
    t = scores[truth].item()
    if new[truth].item():
        others = scores[~truth, None] + new[~truth, None] * offset
        a, b = place(others, t + offset)
        return expected_rr(a.sum(axis=0), b.sum(axis=0))
    a, b = place(scores[~truth & ~new], t)
    fixed = a.sum(), b.sum()
    a, b = place(scores[new] + offset.max(), t)
    if not (a | b).any():
        return np.full(len(offset), expected_rr(*fixed))
    a, b = place(scores[new, None] + offset, t)
    return expected_rr(fixed[0] + a.sum(axis=0), fixed[1] + b.sum(axis=0))


def measure(counts, precision, held, train, p, z, score, truth, baseline, witness):
    eligible = np.isfinite(z)
    target = held & eligible
    source = train & eligible
    wt, ws = counts[:, target], counts[:, source]
    rate = np.stack([rates(wt, witness[target]), rates(ws, witness[source])])
    off = np.empty_like(rate)
    for start in range(0, len(counts), 512):
        sl = slice(start, start + 512)
        # Empty held batches contribute no loss in this draw.
        w = wt[sl].copy()
        w[w.sum(axis=1) == 0] = 1
        for i in range(2):
            off[i, sl] = shifts(w, z[target], rate[i, sl])
    total = np.zeros((2, 2, len(counts)))
    ends = np.r_[p.start[1:], len(score)]
    for i in np.flatnonzero(held):
        idx = slice(p.start[i], ends[i])
        if not truth[idx].any():
            continue
        values = rerank(score[idx], p.new[idx], truth[idx], off.ravel()).reshape(off.shape)
        total[0] += precision[:, i] * (values - baseline[i])
        total[1] += precision[:, i] * (values[:, 0, None] - baseline[i])
    return total


def run():
    root = incidence.ROOT
    latest = json.loads(checked(root.ROOT / "incidence.json", RECEIPT).read_bytes())
    checked(Path(incidence.__file__), latest["judge"]["sha256"])
    checked(Path(model.__file__), latest["model"]["sha256"])
    report = json.loads(checked(root.ROOT / "anchor.json", latest["anchor"]).read_bytes())
    checked(Path(anchor.__file__), report["judge"]["sha256"])
    checked(Path(anchor.model.__file__), report["model"]["sha256"])
    control = latest["refit"]
    saved = report["refit"]["detail"]["libraries"]["weights"]
    prior, _ = anchor.controls()
    ids, d, keys, menu, p = anchor.build()
    panel, masks = roster(root.DATA)
    frame, qids = anchor.domains._design(root.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    rows = panel.filter(pl.Series(exact))
    require(rows["uid"].equals(ids), "different roster")
    member = masks["v13_C1C2"][exact]
    masked = masks["c3"][exact]
    truth = keys[d.retain] == rows["truth_key"].to_numpy()[p.owner]
    group = frame[qids]["family"].to_numpy()
    library = frame[qids]["library"].to_numpy()
    active = ~anchor.choice.audit.exclusion(ids, group)
    labels, gr = np.unique(group[active], return_inverse=True)
    n = len(labels)
    require(n == control["families"] and active.sum() == control["n"], "changed exposure purge")
    counts = np.zeros((8193, len(ids)), dtype=np.int16)
    counts[0, active] = 1
    rng = np.random.default_rng(20261211)
    for i in range(1, len(counts), 512):
        counts[i : i + 512, active] = rng.multinomial(n, np.full(n, 1 / n), size=512)[:, gr]
    precision = counts * (
        0.85 * member / counts[:, member].sum(axis=1, keepdims=True)
        + 0.15 * masked / counts[:, masked].sum(axis=1, keepdims=True)
    )
    require(np.allclose(precision.sum(axis=1), 1), "wrong denominators")
    witness = model.witness(p, menu.x["global"][:, 3])
    total = np.zeros((2, 2, len(counts)))
    for key, weights in saved.items():
        held = active & (library == key)
        train = active & ~np.isin(group, group[held])
        ref = prior["refit"]["fits"]["libraries"][key]
        w = np.asarray(ref["weights"]["global"])
        g = menu.x["global"] @ w[:6]
        outside = menu.outside["global"] @ w[6:]
        odds = np.asarray(weights["discovery"])
        scores, _ = anchor.model.issue(p, g, outside, np.asarray(weights["within"]), odds)
        old, best, _ = anchor.model.source_terms(p, g, outside)
        z = best + p.source @ odds - old
        baseline = np.nan_to_num(
            grouped_rr(p.start, truth, np.where(np.isfinite(menu.fallback), menu.fallback, g))
        )
        score = np.where(np.isfinite(menu.fallback), menu.fallback, scores["anchor"])
        total += measure(counts, precision, held, train, p, z, score, truth, baseline, witness)
    comparisons = {}
    for i, name in enumerate(("excess", "source", "excess - source")):
        scores = total[:, i] if i < 2 else total[:, 0] - total[:, 1]
        a = "transfer_" + name if i < 2 else "transfer_excess"
        b = "transfer_global" if i < 2 else "transfer_source"
        prev = control["comparisons"][f"{a} - {b}"]["exact"]
        observed = float(scores[0, 0])
        require(
            abs(observed - prev["delta"]) < 1e-11
            and abs(scores[1, 1:].std(ddof=1) - prev["paired_se"]) < 1e-11
            and np.allclose(np.quantile(scores[1, 1:], [0.025, 0.975]), prev["ci95"], rtol=0, atol=1e-11),
            "conditional comparison drift",
        )
        dx = scores[0, 1:]
        se = dx.std(ddof=1)
        half = control["critical"] * se
        comparisons[name] = dict(
            delta=observed,
            ci95=np.quantile(dx, [0.025, 0.975]).tolist(),
            nonpositive=float((dx <= 0).mean()),
            se=float(se),
            conditional_se=prev["paired_se"],
            old_critical_width=[float(observed - half), float(observed + half)],
        )
    return dict(
        comparisons=comparisons,
        previous=RECEIPT,
        allow_promotion=False,
        judge=file_digest(Path(__file__)),
        usage=process(),
    )


if __name__ == "__main__":
    target = incidence.ROOT.ROOT / "incidence_resample.json"
    require(not target.exists(), "already measured")
    report = run()
    with target.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["comparisons"], report["usage"])
