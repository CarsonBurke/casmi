"""Standalone calibration of previously signed Structure energies. No fit usable by inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from casmi import metric, usage
from scripts.discovery import fit_structure_issue as alternate
from scripts.discovery import fit_structure_issue_grade as alternate_grade
from scripts.discovery import rel_issue, rel_issue_audit, rel_issue_grade
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_prospective_native_20261212")
BOUNDS = dict(allow_training=False, allow_promotion=False, allow_protected_comparison=False)
EXPECT = {
    "fit": ("5c0280ab06749caea07d14a98b52cc71d09e6eea6e88cbe2f4b8b278f84c9873", 64325, 0.92465),
    "receiver": ("49c2ceba07c742a1b123072f81f87662371c3e5a638d493b156891b972ba9ee4", 16850, 0.97544),
    "donor": ("629cfcf1a51db0ea80356c3059bb1e6609c170d42dd4def83a200b09a08f74b5", 64361, None),
}
GAPS = rel_issue_audit.GAP
WIDTH = rel_issue_audit.WIDTH


def summarize(x, families):
    """Cluster-robust standard error around the unweighted query mean."""
    if not len(x):
        return dict(n=0)
    m = x.mean()
    units, ids = np.unique(families, return_inverse=True)
    sums = np.bincount(ids, weights=x - m)
    k = len(units)
    se = float(np.sqrt(k / (k - 1) * (sums @ sums)) / len(x)) if k > 1 else None
    return dict(n=len(x), families=k, mean=float(m), se=se)


def moments(z, x, ok, target, amount=0.0):
    """Log likelihood, directional derivative and positive curvature at a fixed scale."""
    r = np.arange(len(z))
    q = z + x * amount if amount != 0 else z
    high = np.max(q, axis=1, where=ok, initial=-np.inf)
    # Invalid padded prices can be extremely far above the best legal price.
    w = np.exp(np.where(ok, q - high[:, None], -np.inf))
    norm = w.sum(1)
    p = w / norm[:, None]
    mean = np.einsum("ij,ij->i", p, x)
    score = q[r, target] - high - np.log(norm)
    return score, x[r, target] - mean, np.einsum("ij,ij->i", p, (x - mean[:, None]) ** 2), norm


def standalone(prices, target, width, family):
    n, k = prices.shape
    valid = np.arange(k)[None, :] < width[:, None]
    require(
        n == len(family)
        and np.all((target >= 0) & (target <= k))
        and np.all(np.isfinite(prices[valid]))
        and np.all((np.diff(prices, axis=1) <= 0)[valid[:, 1:]]),
        "expected energy-descending top-k",
    )
    kept = target < k
    t = target[kept]
    live = valid[kept]
    r = np.arange(len(t))
    require(live[r, t].all(), "retained target unavailable")
    z = np.where(live, prices[kept].astype(np.float64) - prices[kept, :1], 0.0)
    f = family[kept]
    score, grad, var, norm = moments(z, z, live, t)

    # Only descriptive inverse temperatures. No return path to scoring.
    def slope(beta):
        x = np.exp(np.where(live, z * beta, -np.inf))
        return float((z[r, t] - np.einsum("ij,ij->i", x, z) / x.sum(1)).mean())

    beta = brentq(slope, 1e-6, 128, xtol=1e-8)
    opt, shift, curvature, calibrated = moments(z, z, live, t, beta - 1)
    require(abs(shift.mean()) < 1e-6 and curvature.mean() > 0, "invalid optimum")
    raw = prices[kept]
    above, tied = metric.place(raw, raw[r, t, None])
    high = (above & live).sum(1)
    count = (tied & live).sum(1)
    first = (high == 0) / count
    rr = metric.expected_rr(high, count - 1)
    confidence = 1 / norm
    gap = -z[:, 1]
    two = (t < 2) & live[:, 1]
    tied_lead = metric.place(raw[:, 0], raw[:, 1])[1]
    lead = np.where(tied_lead, 0.5, (t == 0).astype(float))
    p2 = 1 / (1 + np.exp(-gap))
    gap_group = np.digitize(gap, GAPS)
    group = gap_group + (len(GAPS) + 1) * np.digitize(width[kept], WIDTH)
    cells = {}
    for j in np.unique(group):
        here = (group == j) & live[:, 1]
        if not here.any():
            continue
        cells[str(j)] = dict(
            n=int(here.sum()),
            first=float(first[here].mean()),
            confidence=float(confidence[here].mean()),
            nll=float(-score[here].mean()),
            gradient=float(grad[here].mean()),
            pairs=int((two & here).sum()),
            pair_predicted=float(p2[here & two].sum()),
            pair_first=float(lead[here & two].sum()),
        )
    return dict(
        n=n,
        kept=len(t),
        beta=beta,
        beta_se=summarize(shift / curvature.mean(), f)["se"],
        first=float(first.mean()),
        confidence=float(confidence.mean()),
        nll=float(-score.mean()),
        calibrated_conf=float((1 / calibrated).mean()),
        calibrated_nll=float(-opt.mean()),
        derivative=summarize(grad, f),
        curvature=float(var.mean()),
        rr_all=float(rr.sum() / n),
        first_all=float(first.sum() / n),
        top_confidence_gap=summarize(confidence - first, f),
        pair_confidence_gap=summarize((p2 - lead)[two], f[two]),
        cells=cells,
        gap_edges=GAPS,
        width_edges=WIDTH,
    )


def standardize(control, target):
    """Match P(width,gap) on cells with observed correct-drawing retention in both populations."""
    a, b = control["cells"], target["cells"]
    shared = sorted(a.keys() & b.keys())
    require(
        shared
        and control["gap_edges"] == target["gap_edges"]
        and control["width_edges"] == target["width_edges"],
        "wrong calibration cells",
    )
    out = {}
    for name, capacity in (("all", "n"), ("pairs", "pairs")):
        use = [k for k in shared if a[k][capacity] and b[k][capacity]]
        count = sum(b[k][capacity] for k in use)
        if not count:
            continue

        def mean(source, field, capacity=capacity, use=use, count=count):
            return (
                sum(
                    b[k][capacity] * source[k][field] / (1 if capacity == "n" else source[k][capacity])
                    for k in use
                )
                / count
            )

        fields = (
            ("first", "confidence", "nll", "gradient") if name == "all" else ("pair_first", "pair_predicted")
        )
        out[name] = dict(
            target=count,
            control=sum(a[k][capacity] for k in use),
            cells=len(use),
            comparable_target=sum(x[capacity] for x in b.values()),
            moments={key: [mean(a, key), mean(b, key)] for key in fields},
        )
    return out


def supplied(role):
    require(role in EXPECT, "supplied roles only")
    menu = {"fit": rel_issue.load_fit, "receiver": rel_issue.load_receiver, "donor": alternate.load_fit}[
        role
    ]()
    y = (alternate_grade if role == "donor" else rel_issue_grade).attach(menu)
    require(y.sha256 == EXPECT[role][0], "different exposed witnesses")
    b = menu.bits.bank
    width = np.diff(b.off)[b.group]
    require(np.array_equal(menu.valid.sum(1), np.minimum(width, menu.sid.shape[1])), "different group width")
    report = standalone(menu.scores, y.target, width, y.family)
    prev = EXPECT[role][2]
    require(
        report["kept"] == EXPECT[role][1] and (prev is None or abs(report["beta"] - prev) < 1e-5),
        "lost published baseline",
    )
    return dict(menu=menu.sha256, judge=y.sha256, **report)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "supplied.json"
    require(not path.exists(), "already reported")
    with usage.Scope() as scope:
        reports = {role: supplied(role) for role in EXPECT}
        compared = {role: standardize(reports[role], reports["receiver"]) for role in ("fit", "donor")}
    result = dict(
        reports=reports,
        matched=compared,
        script=sha(__file__),
        **BOUNDS,
        process=usage.process(),
        scope=scope.report(),
    )
    with path.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        sha(path),
        {k: (v["n"], v["kept"], v["beta"]) for k, v in reports.items()},
        result["scope"],
        result["process"],
    )
