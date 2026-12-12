"""Scale-only and direction-only diagnostics, restricted to the exposed answer side."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from scripts.discovery import prospective_cap as cap
from scripts.discovery import prospective_native_calibration as control
from scripts.discovery import rel_issue
from scripts.discovery.prospective_frame import require


def known_group(readers, labels, supplied):
    """After grading only, recover each offered native top-128 at its original composition."""
    bank, layout, z, _ = readers
    idx = np.flatnonzero(labels.cells["offered"])
    depth = rel_issue.DEPTH
    values = np.zeros((len(idx), depth), np.float32)
    truth = np.full(len(idx), depth, np.int64)
    width = np.zeros(len(idx), np.int64)
    groups = np.zeros(len(idx), np.int64)
    for j, i in enumerate(idx):
        addresses = labels.positions[i]
        require(len(addresses) == 1 and len(labels.groups[i]) == 1, "ambiguous answer group")
        position = addresses[0]
        route = np.searchsorted(layout.slot, position, side="right") - 1
        start, end = layout.slot[route : route + 2]
        ids = bank.sid[layout.starts[route] : layout.ends[route]]
        groups[j] = bank.search.routes.group[layout.routes[route]]
        require(
            layout.owner[route] == i
            and ids[position - start] == labels.offered[i][0]
            and labels.groups[i][0] == groups[j]
            and np.all(ids[1:] > ids[:-1]),
            "moved answer group",
        )
        axis = rel_issue.top(z[0, start:end], depth)
        width[j] = end - start
        values[j, : len(axis)] = z[0, start + axis]
        found = np.flatnonzero(start + axis == position)
        if found.size:
            truth[j] = found[0]
    report = control.standalone(values, truth, width, labels.family[idx])
    report["outside"] = int(len(labels.family) - len(idx))
    report["group_mismatch"] = int((groups != labels.known[idx]).sum())
    report["gap_edges"] = list(report["gap_edges"])
    report["width_edges"] = list(report["width_edges"])
    report["matched"] = {name: control.standardize(src, report) for name, src in supplied.items()}
    return report


def calibration(p, term, valid, truth, family):
    """Score derivative and a descriptive fixed-margin optimum. This never sets a price."""

    def g(beta):
        return control.moments(p, term, valid, truth, beta - 1.0)

    def slope(beta):
        return g(beta)[1].mean()

    if slope(0) <= 0:
        beta, edge = 0.0, "lower"
    elif slope(8) >= 0:
        beta, edge = 8.0, "upper"
    else:
        beta, edge = brentq(slope, 0, 8, xtol=1e-8), None
    center, gradient, var, _ = g(1)
    best, score, curvature, _ = g(beta)
    require(best.mean() + 1e-10 >= center.mean(), "calibration increased risk")
    return dict(
        nll=float(-center.mean()),
        slope=control.summarize(gradient, family),
        variance=float(var.mean()),
        beta=beta,
        bound=edge,
        se=None if edge else control.summarize(score / curvature.mean(), family)["se"],
        oracle_gain=control.summarize(best - center, family),
    )


def movements(n, m, s):
    """Disposition of one named energy n with respect to comparator m."""
    return dict(
        favorable=int((s & (n > 1e-5)).sum()),
        adverse=int((s & (n < -1e-5)).sum()),
        agree_right=int((s & (n > 1e-5) & (m > 1e-5)).sum()),
        agree_wrong=int((s & (n < -1e-5) & (m < -1e-5)).sum()),
        wins_conflict=int((s & (n > 1e-5) & (m < -1e-5)).sum()),
        loses_conflict=int((s & (n < -1e-5) & (m > 1e-5)).sum()),
        median=float(np.median(n[s])) if s.any() else None,
    )


def response(z, terms, valid, mask, target, labels):
    """Test each competitive claim against every rival and also the fixed strongest one."""
    r = np.arange(len(z))
    eligible = mask.sum(1) > 1
    others = mask.copy()
    others[r, target] = False
    rival = np.where(others, z, -np.inf).argmax(1)
    rival_score = z[r, rival]
    deficit = rival_score - z[r, target]
    wrong = eligible & (deficit > 0)
    top = np.argsort(np.where(mask, -z, np.inf), axis=1, kind="stable")[:, :2]
    top_two = eligible & (top == target[:, None]).any(1)
    tied = labels[r, target] == labels[r, rival]
    current = np.where(valid, z, -np.inf).argmax(1)
    groups = dict(
        behind=wrong,
        ahead=eligible & (deficit < 0),
        same_lead=wrong & mask[r, current],
        tied_lead=wrong & mask[r, current] & tied,
        distinct_lead=wrong & mask[r, current] & ~tied,
        top_two=top_two,
        top_two_tied=top_two & tied,
        top_two_distinct=top_two & ~tied,
    )
    margins = {k: v[r, target] - v[r, rival] for k, v in terms.items()}
    out = {}
    for name, active in groups.items():
        report = {k: movements(v, margins["physical"], active) for k, v in margins.items()}
        report["explicit_vs_learned"] = movements(margins["fingerprint"], margins["learned"], active)
        report["native_vs_rest"] = movements(margins["native"], -deficit - margins["native"], active)
        out[name] = dict(n=int(active.sum()), **report)
    scales = {}
    for name, v in terms.items():
        anchor = z - v
        admissible = cap.feasible(anchor, v, mask, target, radius=np.inf)
        attainable = cap.feasible(anchor, v, valid, target, radius=np.inf)
        signed = cap.feasible(anchor, v, mask, target, radius=np.inf, signed=True)
        strict = z[r, current] > z[r, target]
        require(np.all(~attainable | admissible) and np.all(~admissible | signed), "lost feasible scale")
        scales[name] = dict(
            within_wrong=int(wrong.sum()),
            within_positive=int((wrong & admissible).sum()),
            within_signed=int((wrong & signed).sum()),
            full_wrong=int(strict.sum()),
            full_positive=int((strict & attainable).sum()),
            same_lead=int((wrong & mask[r, current]).sum()),
            same_lead_possible=int((wrong & mask[r, current] & admissible).sum()),
        )
    return dict(contrasts=out, scales=scales)


def assay(x, y, target, labels, anchor):
    m = x.menu
    i = np.flatnonzero(target < m.sid.shape[1])
    truth = target[i]
    z = anchor[i]
    valid = m.sid[i] >= 0
    same = valid & (m.groups[i] == m.groups[i, truth, None])
    terms = {k: v[i] for k, v in x.terms.items() if k != "formula"}
    terms["physical"] = z - m.scores[i]
    full = calibration(z, z, same, truth, y.family[i])
    summary = {k: calibration(z, v, same, truth, y.family[i]) for k, v in terms.items()}
    result = response(z, terms, valid, same, truth, labels[i])
    result.update(
        all=full,
        components=summary,
        retained=int(len(i)),
        rivals=int((same.sum(1) >= 2).sum()),
        charged=int((x.charge[i, truth] != 0).sum()),
        different_charge_peers=int((same & (x.charge[i] != x.charge[i, truth, None])).any(1).sum()),
        different_nominal=int((y.known[i] != m.groups[i, truth]).sum()),
    )
    return result
