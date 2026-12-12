"""Apply frozen held calibration to the wider signed prefix, then open exact contacts."""

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import inverse_edit_wide_issue as projection
from scripts.discovery.refit_model_data import digest, require

e = projection.e
wide = e.wide
g = wide.g


def prices(pin, h):
    doc = wide.issue.read(e.ROOT / "prices.json", pin)
    require(doc["binding"] == projection.recipe(), "changed issue")
    extra = np.load(g.checked(e.ROOT / "prices.npy", doc["file"]), mmap_mode="r")
    prior = g.read_receipt(g.ROOT / "grade.json", wide.phase.GRADE)
    lock = g.read_receipt(g.ROOT / "lock.json", prior["lock"])
    treatment = prior["binding"]["treatment"]
    require(lock["binding"] == prior["binding"] == g.contract(treatment, wide.issue), "changed grade")
    raw, _ = wide.issue.load(treatment)
    existing = h["link"] >= 0
    shifted = np.empty(len(existing), np.float32)
    shifted[existing] = raw["transport"][h["link"][existing]]
    shifted[~existing] = extra
    weights = np.full((len(h["who"]), 2), np.nan)
    for report in lock["folds"]:
        take = np.flatnonzero((h["fold"] == report["fold"]) & (h["side"] == report["side"]))
        require(g.io.sha(take) == report["held"] and np.isnan(weights[take]).all(), "changed assignment")
        weights[take] = report["coefficients"][1]
    baseline = h["native"] + h["evidence"]
    owner = h["ordinal"]
    changed = weights[owner, 0] * baseline + weights[owner, 1] * (shifted.astype(float) - h["native"])
    require(np.isfinite(changed).all(), "missing price")
    return baseline, changed


def order(owner, sid, score, n):
    start = np.flatnonzero(np.r_[True, (np.diff(owner) != 0) | (np.diff(sid) != 0)])
    q = owner[start]
    high = np.maximum.reduceat(score, start)
    ptr = np.r_[0, np.bincount(q, minlength=n).cumsum()]
    rank = np.empty(len(q), np.int32)
    cut = np.full((n, len(g.LEVELS)), -np.inf)
    for i, (a, b) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
        require(a < b and (np.diff(sid[start[a:b]]) > 0).all(), "missing or unsorted parents")
        ix = np.argsort(-high[a:b], kind="stable")
        rank[a + ix] = np.arange(b - a) + 1
        active = b - a >= g.LEVELS
        cut[i, active] = high[a + ix[g.LEVELS[active] - 1]]
    return np.repeat(rank, np.diff(np.r_[start, len(owner)])), cut


def first(h, ranks, cuts, scores, labels):
    positive = np.flatnonzero(labels)
    best = np.full(cuts.shape, 9999, np.int32)
    who = h["ordinal"][positive]
    hit = ranks[positive]
    permitted = scores[positive, None] >= cuts[who]
    np.minimum.at(best, who, np.where(permitted, hit[:, None], 9999))
    return best


def summarize(ranks, permitted, truth, family, mask):
    cols = ranks[mask]
    kept = permitted[mask]
    hit = kept <= g.LEVELS
    fixed = kept[:, :, -1, None] <= g.LEVELS
    all_shifts = cols[:, :, None] <= g.LEVELS
    credit = np.where(kept[:, :, -1] <= g.K, 1.0 / kept[:, :, -1], 0.0)
    delta = hit[:, 1].astype(float) - hit[:, 0]
    _, band = g.round_grade.intervals(family[mask], delta[:, :, None], draws=4096)
    _, rr = g.round_grade.intervals(family[mask], (credit[:, 1] - credit[:, 0])[:, None, None], draws=4096)
    return dict(
        n=int(mask.sum()),
        reachable=int(truth[mask].sum()),
        depths=hit.sum(0).tolist(),
        fixed=fixed.sum(0).tolist(),
        all_shifts=all_shifts.sum(0).tolist(),
        rr=credit.mean(0).tolist(),
        interval=band[:, 0].tolist(),
        rr_interval=rr[0, 0].tolist(),
        gains=(delta == 1).sum(0).tolist(),
        losses=(delta == -1).sum(0).tolist(),
    )


def run(pin):
    h = e.read()
    baseline, changed = prices(pin, h)
    owner = h["ordinal"]
    n = len(h["who"])
    native, base_cut = order(owner, h["sid"], baseline, n)
    require(np.array_equal(native, h["rank"] + 1), "failed native parity")
    moved, new_cut = order(owner, h["sid"], changed, n)
    binding = dict(
        issuer=pin,
        grade=wide.phase.GRADE,
        source=digest(__file__),
        response=g.io.sha(changed),
        baseline=g.io.sha(native),
        order=g.io.sha(moved),
        cut=g.io.sha(new_cut),
    )
    print("Locked", binding, flush=True)
    _, s = g.donors.source.load(g.donors.EDGES)
    h["owner"] = h["who"][owner]
    labels, _ = g.donors.attach(h, s)
    _, y = g.mix.fit.labels.load(g.judge.TARGETS)
    panels = g.populations(h, y)
    positive = np.flatnonzero(labels)
    truth = np.bincount(owner[positive], minlength=n) > 0
    require(np.all(~truth | (y["possible"] > 0)), "unreachable witness")
    ranks = np.full((n, 2), 9999, np.int32)
    permitted = np.empty((n, 2, len(g.LEVELS)), np.int32)
    for j, (rank, cut, score) in enumerate(((native, base_cut, baseline), (moved, new_cut, changed))):
        np.minimum.at(ranks[:, j], owner[positive], rank[positive])
        permitted[:, j] = first(h, rank, cut, score, labels)
    stats = {name: summarize(ranks, permitted, truth, y["family"], mask) for name, mask in panels.items()}
    ref = g.read_receipt(g.ROOT / "grade.json", wide.phase.GRADE)
    for name, report in stats.items():
        require(report["fixed"][0] == ref["parent"][name]["depths"][0], "changed control")
    return dict(binding=binding, levels=g.LEVELS.tolist(), panels=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--issue", required=True)
    with usage.Scope() as scope:
        report = run(parser.parse_args().issue)
    report.update(process=usage.process(), scope=scope.report())
    g.io.stamp(e.ROOT / "grade.json", report)
    print(report["panels"]["unindexed"], report["process"], report["scope"])
