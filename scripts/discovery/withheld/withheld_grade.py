"""Reissue, assignment and conditional objective checks after withheld-ion grading."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.inverse import posterior_award
from scripts.discovery import context_spectra as previous
from scripts.discovery import event_grade as grade
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import withheld_ion_issue as issue
from scripts.discovery import yield_reader_issue, yield_reissue
from scripts.discovery.refit_model_data import require


def logits(tape, name):
    return tape.logits[tape.arms.index(name)]


def gradients(z, target, tau):
    """Measure derivatives in the fitted conditional score space on reached offers."""
    retained = np.flatnonzero(target < z.shape[1])
    started = perf_counter()
    chunks = []
    for i in range(0, len(retained), 512):
        q = retained[i : i + 512]
        v = torch.from_numpy(z[q]).requires_grad_()
        t = torch.from_numpy(target[q].astype(np.int64))
        p = v.softmax(1)
        award = posterior_award.award_loss(p, t, tau=tau, available=v.isfinite())
        grad = torch.autograd.grad(award.sum(), v)[0]
        truth = p.detach()[torch.arange(len(t)), t]
        ce = p.detach().clone()
        ce[torch.arange(len(t)), t] -= 1
        first = v.argmax(1) == t
        extra = grad.norm(dim=1)
        base = ce.norm(dim=1)
        cosine = (ce * grad).sum(1) / (extra * base).clamp_min(1e-20)
        chunks.append(torch.stack((first, truth, extra, base, cosine), dim=1))
        if i == 0:
            initial = perf_counter() - started
        require(not grad[~v.isfinite()].any(), "award gradient on a padded item")
    first, truth, extra, base, cosine = torch.cat(chunks).numpy().T
    require(np.isfinite(extra).all() and np.isfinite(base).all(), "nonfinite conditional gradients")
    result = dict(profile=initial, elapsed=perf_counter() - started)
    for tag, select in (("all", first >= 0), ("first", first > 0), ("wrong", first == 0)):
        valid = select & (base > 1e-8)
        comparable = valid & (extra >= 0.01 * base)
        ratio = extra[valid] / base[valid]
        result[tag] = dict(
            samples=int(select.sum()),
            nonzero_ce=int(valid.sum()),
            median_truth=float(np.median(truth[select])),
            median_ratio=float(np.median(ratio)),
            above_one=int((ratio > 1).sum()),
            ratio_99=float(np.quantile(ratio, 0.99)),
            comparable=int(comparable.sum()),
            total_ratio=float(extra[valid].sum() / base[valid].sum()),
            against=int((cosine[comparable] < 0).sum()),
            cosine=float(np.median(cosine[comparable])) if comparable.any() else None,
        )
    return result


def assignments(pool, tape, base):
    obs = previous.observations(pool)
    census = previous.census(pool, obs)
    require(
        census["pair_sha"] == previous.PAIR_SHA and census["matched_sha"] == previous.MATCH_SHA,
        "changed matched acquisitions",
    )
    rows = pool.rows

    def margin(v):
        out = v[rows, pool.target[rows]].astype(float) - v[rows, pool.cols]
        require(np.isfinite(out).all(), "unpriced matched alternatives")
        return out

    scores = {k: margin(logits(tape, k)) for k in (*issue.MODELS, "erased")}
    transfer = margin(base.transfer)
    deltas = {k + "_physical": v - transfer for k, v in scores.items()}
    deltas["update"] = scores["topology"] - scores["erased"]
    deltas["topology_minus_global"] = scores["topology"] - scores["global_pool"]
    deltas["topology_minus_repeat"] = scores["topology"] - scores["repeat"]
    groups = previous.populations(pool, obs)
    summary = {}
    for k in ("all", "complete", "complete_exact", "complete_distinct", "shared_exact"):
        active = groups[k]
        ids = np.flatnonzero(active)
        subset = ids[previous.exchange.independent(pool.family[active])]
        record = {}
        for name, v in {**scores, **deltas}.items():
            band = 1e-4 if name in deltas else 0
            perf = previous.assignment(v[active], band)
            perf["independent"] = previous.assignment(v[subset], band)["assigned"]
            record[name] = perf
        # Count a matched pair once, preserving ties.
        a, b = (scores[n][active].sum(1) for n in ("topology", "repeat"))
        summary[k] = dict(
            n=len(ids),
            independent=len(subset),
            wins=int(((a > 0) & (b < 0)).sum()),
            losses=int(((a < 0) & (b > 0)).sum()),
            ties=int(((a == 0) | (b == 0)).sum()),
            scores=record,
        )
    require(summary["complete_exact"]["n"] == 160, "changed full witnesses")
    return summary


def run(role, pin):
    ref = grade.context.reference(role)
    old, past = audit.reopen(yield_reader_issue, role, yield_reissue.PINS[role], ref)
    new, tape = audit.reopen(issue, role, pin, ref)
    require(old["fit"] == issue.PARENT and new["primary"] == "topology - repeat", "wrong comparator")
    pool, lexical = None, None
    if role == "receiver":
        pool = previous.roster()
        target = pool.target
    else:
        h = grade.live.inputs.load(ref["menu"])
        lexical = h.keys[h.selected()]
        target = grade.old.previous.historical_labels(h, h.selected())[1]
    replay = {
        k: yield_reissue.positions(logits(past, k), logits(tape, k), target, lexical)
        for k in ("repeat", "repeat_joint")
    }
    del past
    # At a fixed topology score, compare both smoothing widths. Also test
    # the scale actually used for each supervised decision.
    grads = {
        name + "_" + arm: gradients(logits(tape, name), target, tau)
        for arm, tau in issue.TRAIN.SMOOTHING.items()
        for name in ("topology", arm)
    }
    result = dict(replay=replay, gradients=grads)
    if pool is not None:
        base = grade.old.cleavage_base.load(role)
        require(base.menu == tape.menu and base.sha256 == ref["offsets"], "changed transfer baseline")
        result["assignment"] = assignments(pool, tape, base)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    parser.add_argument("grade", help="SHA256 of a signed primary event grade")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role, args.grade)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
