"""Read all sealed FIT halves together. No calibration or experiment selection."""

import argparse

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import norm, rankdata

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_fit_contact_issue as issue
from scripts.discovery.refit_model_data import require

PROFILE = "66ede35bf63674a2bc74c742fa5ab29a80bfbbf178cd98bd1eb55857f0662d1a"
ALPHA = 0.05
CONTRASTS = 36
Z = norm.ppf(1 - ALPHA / (2 * CONTRASTS))


def parent_credit(z, hit):
    """Credit the first legal precursor. Integrate ties without input-order preference."""
    require(z.shape == hit.shape and (hit.any(1)).all() and np.isfinite(z[hit]).all(), "missing parent")
    z = z.astype(np.float64)
    first = np.where(hit, z, -np.inf).max(1, keepdims=True)
    above = (z > first).sum(1)
    tied = (z == first).sum(1)
    positive = ((z == first) & hit).sum(1)
    survival = np.ones(len(z))
    rr, top, four, sixteen = np.zeros((4, len(z)))
    for k in range(min(25, int(tied.max()))):
        rank = above + k + 1
        event = survival * positive / np.maximum(tied - k, 1)
        event = np.minimum(survival, event)
        survival -= event
        top += event * (rank == 1)
        four += event * (rank <= 4)
        sixteen += event * (rank <= 16)
        rr += event / rank * (rank <= 25)
    base = logsumexp(z, axis=1)
    cross = base - np.where(hit, z, 0).sum(1) / hit.sum(1)
    nll = base - logsumexp(np.where(hit, z, -np.inf), axis=1)
    return dict(first=top, four=four, sixteen=sixteen, rr=rr, cross=cross, event_nll=nll)


def opened(pin):
    profile = issue.open_receipt("profile", PROFILE)
    rest = issue.open_receipt("remaining", pin)
    require(rest["previous"] == PROFILE, "unknown fit ancestry")
    released = {
        (x["role"][0], x["role"][1]): (tag, x)
        for tag, doc in (("profile", profile), ("remaining", rest))
        for x in doc["halves"]
    }
    require(len(released) == 8 and len(rest["halves"]) == 7, "incomplete held issues")
    results = []
    for fold in range(1, 5):
        d = issue.inputs.load(issue.INPUT, fold)
        for held in range(2):
            tag, receipt = released[fold, held]
            _, keep = issue.split(d, held)
            path = issue.ROOT / tag / f"{fold}-{held}.npz"
            with np.load(checked(path, receipt["sha"]), allow_pickle=False) as f:
                state, z, rate = (f[k] for k in ("state", "parent", "rate"))
            n = len(keep)
            require(
                n == receipt["held"]
                and state.shape == (2, 3, 2 * n)
                and z.shape == (5, n, 128)
                and rate.shape == (3,),
                "incompatible decisions",
            )
            contact = d["contact"][keep]
            found = contact.any(1)
            indexed = d["indexed"][keep]
            block = dict(
                indexed=indexed,
                family=d["family"][keep],
                reached=found,
                credits=np.stack(
                    [np.stack(list(parent_credit(v[found], contact[found]).values()), axis=-1) for v in z],
                    axis=1,
                ),
                visible=state[:, :, :n].transpose(2, 0, 1).astype(np.float64),
                withdrawn=state[:, :, n:].transpose(2, 0, 1).astype(np.float64),
                rate=np.broadcast_to(rate.astype(np.float64), (n, 3)),
            )
            require(
                np.array_equal(block["visible"][~indexed], block["withdrawn"][~indexed]),
                "natural controls changed under null deletion",
            )
            results.append(block)
    out = {k: np.concatenate([r[k] for r in results]) for k in results[0]}
    require(
        len(out["indexed"]) == 70902
        and out["reached"].sum() == len(out["credits"]) == 25664
        and (~out["indexed"] & out["reached"]).sum() == 363,
        "lost denominators",
    )
    return out


def auc(positive, negative):
    n, m = len(positive), len(negative)
    rank = rankdata(np.r_[positive, negative])
    return (rank[:n].sum() - n * (n + 1) / 2) / (n * m)


def paired(x, family, part=None, p=None):
    """Paired influences of weighted conditional means grouped on indivisible families."""
    if part is None:
        influence = (x - x.mean()) / len(x)
        d = x.mean()
    else:
        influence = np.zeros_like(x)
        d = 0.0
        for active, weight in ((part, p), (~part, 1 - p)):
            mu = x[active].mean()
            d += weight * mu
            influence[active] = (x[active] - mu) * weight / active.sum()
    unique, group = np.unique(family, return_inverse=True)
    summed = np.bincount(group, weights=influence)
    se = np.sqrt(np.square(summed).sum() * len(unique) / (len(unique) - 1))
    return dict(delta=d, se=se, simultaneous=[d - Z * se, d + Z * se])


def source_metrics(d, contrasts):
    indexed, reach = d["indexed"], d["reached"]
    miss = ~indexed
    positive = reach & miss
    out = {}
    for j, name in enumerate(issue.law.LAWS):
        hidden = d["withdrawn"][:, :, j]
        mixed = np.where(miss, hidden[:, 0], d["visible"][:, 0, j])
        covered = np.where(miss, hidden[:, 1], d["visible"][:, 1, j])
        out[name] = dict(
            auc_missing=auc(mixed[miss], mixed[indexed]),
            auc_conditional=auc(covered[positive], covered[miss & ~reach]),
            reach_mean_real=expit(covered[miss]).mean(),
            reach_mean_synthetic=expit(hidden[indexed, 1]).mean(),
            reach_mean_control=d["rate"][miss, j].mean(),
            prior={},
        )
        for key, p in (("fit", miss.mean()), ("stress", 0.15)):
            weight = np.where(miss, p / miss.sum(), (1 - p) / indexed.sum())
            offset = np.log(p) - np.log1p(-p)
            # Stable log posterior of a reachable novelty at these source odds.
            lp = -np.logaddexp(0, -mixed - offset) - np.logaddexp(0, -covered)
            base = np.log(d["rate"][:, j] * p)

            def costs(a):
                return dict(
                    brier=np.square(np.exp(a) - positive), nll=-np.where(positive, a, np.log(-np.expm1(a)))
                )

            loss, reference = costs(lp), costs(base)
            for task in loss:
                contrasts[f"source/{name}/{key}/{task}"] = paired(
                    loss[task] - reference[task], d["family"], miss, p
                )
            out[name]["prior"][key] = dict(
                rate=weight @ np.exp(lp),
                truth=weight @ positive,
                auc=auc(lp[positive], lp[indexed]),
                **{k: weight @ v for k, v in loss.items()},
                reference={k: weight @ v for k, v in reference.items()},
            )
    return out


def describe(d):
    names = ("joint", "transfer", *issue.law.LAWS)
    metrics = ("first", "four", "sixteen", "rr", "cross", "event_nll")
    reached = d["reached"]
    contrasts = {}
    report = {}
    for subset, known in (("natural", False), ("omission", True)):
        all_rows = d["indexed"] == known
        selected = all_rows[reached]
        x = d["credits"][selected]
        family = d["family"][reached][selected]
        report[subset] = dict(
            owners=int(all_rows.sum()),
            covered=len(x),
            families=len(np.unique(family)),
            means={
                k: dict(zip(metrics, row.tolist(), strict=True))
                for k, row in zip(names, x.mean(0), strict=True)
            },
            total_denominator_first=dict(
                zip(names, (x[:, :, 0].sum(0) / all_rows.sum()).tolist(), strict=True)
            ),
        )
        for k, law in enumerate(names[2:], start=2):
            for c, control in enumerate(names[:2]):
                for task in ("rr", "cross"):
                    a = metrics.index(task)
                    contrasts[f"donor/{subset}/{law}/{control}/{task}"] = paired(
                        x[:, k, a] - x[:, c, a], family
                    )
    report["source"] = source_metrics(d, contrasts)
    require(len(contrasts) == CONTRASTS, "missing comparison")
    report.update(contrasts=contrasts, critical=Z)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pin")
    pin = p.parse_args().pin
    with usage.Scope() as scope:
        d = opened(pin)
        report = describe(d)
    doc = dict(
        profile=PROFILE,
        remaining=pin,
        binding=issue.binding(),
        grade=grammar.digest(__file__),
        report=report,
        usage=usage.process(),
        scope=scope.report(),
    )
    print(report["natural"]["means"], report["source"]["balanced"], flush=True)
    grammar.stamp(issue.ROOT / "grade.json", doc)
    print(doc["usage"], doc["scope"], flush=True)
