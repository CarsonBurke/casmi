"""Post-release falsification of public-count evidence on fixed discovery menus."""

import argparse
import json

import numpy as np

from casmi import metric, usage
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    rel_issue,
    rel_issue_grade,
    rel_live_inputs,
    round_grade,
    transfer_exchange,
    transfer_prior,
)
from scripts.discovery.refit_model_data import require

CHUNK = 1024
FIELDS = (*transfer_prior.NAMES, "curated_total", "has_any")
OUTCOMES = ("auc", "deranged", "rr25", "answer_nonzero", "other_nonzero", "other_tied", "deranged_rr25")


def stats(x, valid, target, donor):
    """One owner contributes once to each mean. Ties are exchangeable.

    Each column is a separate diagnostic. Comparing counts exactly is equivalent
    to metric.place since the smallest nonzero step is 1/17 and all scores ≤15.
    """
    n, k = valid.shape
    require(
        valid.dtype == bool
        and x.shape == (n, k, len(transfer_prior.NAMES))
        and x.dtype == np.float32
        and target.dtype.kind == donor.dtype.kind == "i"
        and target.shape == (n,)
        and donor.shape == valid.shape
        and (target >= 0).all()
        and (target <= k).all(),
        "invalid public diagnostic shape",
    )
    result = np.zeros((n, len(FIELDS), len(OUTCOMES)))
    for i in range(0, n, CHUNK):
        sl = slice(i, i + CHUNK)
        ok = valid[sl]
        a = donor[sl]
        hit = target[sl] != k
        local = np.where(hit, target[sl], ok.argmax(1))
        ix = np.arange(len(ok))
        require(
            ok[ix, local].all()
            and np.array_equal(np.sort(a), np.sort(np.where(ok, np.arange(k), -1)))
            and np.array_equal(a >= 0, ok)
            and np.isfinite(x[sl]).all()
            and (x[sl] >= 0).all(),
            "invalid public diagnostic positions",
        )
        values = np.concatenate(
            (x[sl], x[sl, :, 6:].sum(-1, keepdims=True), x[sl].any(-1, keepdims=True)), axis=-1
        )
        width = ok.sum(1)[:, None] - 1
        # A complete within-stratum permutation leaves the marginal count
        # distribution unchanged. Only the target column address changes.
        for source, auc_col, rr_col in ((local, 0, 2), (a[ix, local], 1, 6)):
            point = values[ix, source]
            greater = ((values > point[:, None]) & ok[..., None]).sum(1)
            tie = ((values == point[:, None]) & ok[..., None]).sum(1) - 1
            result[sl, :, auc_col] = 1 - (greater + 0.5 * tie) / width.clip(min=1)
            result[sl, :, rr_col] = metric.expected_rr(greater, tie) * hit[:, None]
            if auc_col == 0:
                result[sl, :, 3] = point > 0
                result[sl, :, 4] = (((values > 0) & ok[..., None]).sum(1) - (point > 0)) / width.clip(min=1)
                result[sl, :, 5] = tie / width.clip(min=1)
    return result


def summarize(rows, hit, compare, *, family=None):
    """RR charges misses. Pair outcomes condition on having a measurable competitor."""
    require(
        len(hit) and hit.any() and compare.any() and not (compare & ~hit).any(),
        "empty or invalid comparison",
    )
    n, p, _ = rows.shape
    summary = dict(n=n, reached=int(hit.sum()), compared=int(compare.sum()), fields={})
    means = rows[compare].mean(0)
    means[:, 3] = rows[hit, :, 3].mean(0)
    means[:, [2, 6]] = rows[:, :, [2, 6]].mean(0)
    bounded = {}
    if family is not None:
        summary.update(families=len(np.unique(family)), draws=round_grade.judge.DRAWS)
        for label, mask, index in (("auc", compare, 0), ("rr25", np.ones(n, bool), 2)):
            _, bound = round_grade.intervals(family[mask], rows[mask, :, index : index + 1])
            bounded[label + "_simultaneous95"] = bound[:, 0]
    for j in range(p):
        summary["fields"][FIELDS[j]] = dict(
            zip(OUTCOMES, means[j].tolist(), strict=True), **{k: b[j].tolist() for k, b in bounded.items()}
        )
    return summary


def reciprocal(sid, target, values, scores, *, formula=None):
    """Find every mutual witness with both distinct measured answers on both menus."""
    n, k = sid.shape
    keep = np.flatnonzero(target < k)
    truth = sid[keep, target[keep]]
    require(len(keep) and len(np.unique(truth)) == len(keep), "missing or repeated truth")
    order = np.argsort(truth)
    keys = truth[order]
    found = []
    for i in range(0, n, CHUNK):
        sl = slice(i, i + CHUNK)
        pos = np.minimum(np.searchsorted(keys, sid[sl]), len(keys) - 1)
        cross = (keys[pos] == sid[sl]) & (target[sl, None] < k) & (np.arange(k) != target[sl, None])
        if formula is not None:
            own = formula[sl][np.arange(len(pos)), np.minimum(k - 1, target[sl])]
            cross &= (formula[sl] == own[:, None]) & (own != "")[:, None]
        ii, jj = np.nonzero(cross)
        found.append(np.array([ii + i, jj, keep[order[pos[ii, jj]]]]))
    i, slot, j = np.hstack(found)
    edge = i * n + j
    use = np.isin(j * n + i, edge, kind="sort")
    require(len(np.unique(edge)) == len(edge) and not np.any(i == j), "repeated measured rival")
    report = dict(directed=len(edge), reciprocal=int(use.sum() // 2), owners=len(np.unique(i[use])))
    if not use.any():
        return report
    require(
        np.array_equal(values[i, slot], values[j, target[j]]),
        "changing owner or spectrum changed candidate evidence",
    )
    above, tie = metric.place(scores[i, target[i]], scores[i, slot])
    base = above + 0.5 * tie
    dif = values[i, target[i]] - values[i, slot]
    credit = (dif > 0) + 0.5 * (dif == 0)
    report["control"] = dict(assigned=float(base[use].mean()), directed=float(base.mean()))
    report["fields"] = {
        field: dict(
            assigned=float(credit[use, f].mean()),
            directed=float(credit[:, f].mean()),
            tied=float((dif[use, f] == 0).mean()),
        )
        for f, field in enumerate(transfer_prior.NAMES)
    }
    require((credit[use].mean(0) == 0.5).all(), "static evidence distinguishes a measured assignment")
    return report


def native(role):
    pub = transfer_prior.load(role)
    menu = rel_issue.load_fit() if role == "fit" else rel_issue.load_receiver()
    require(menu.sha256 == pub.menu and not pub.values[~menu.valid].any(), "changed ordinal")
    donor = transfer_exchange.provenance(menu.valid)
    labels = rel_issue_grade.attach(menu)
    hit = labels.target < menu.sid.shape[1]
    compare = hit & (menu.valid.sum(1) > 1)
    reported = stats(pub.values, menu.valid, labels.target, donor)
    all_rows = summarize(reported, hit, compare, family=labels.family)
    report = dict(
        receipt=pub.sha256,
        labels=labels.sha256,
        donor=data.sha(donor),
        all=all_rows,
        pairs=reciprocal(menu.sid, labels.target, pub.values, menu.scores),
    )
    if role == "receiver":
        from scripts.discovery import rel_reader_grade

        masks = rel_reader_grade.strata(menu, labels, rel_issue.load_fit())
        for name in ("unseen", "reader", "reader_never", "native_first", "native_2_to25", "native_26_to128"):
            mask = masks[name]
            report[name] = summarize(reported[mask], hit[mask], compare[mask])
    return report


def historical():
    from scripts.v33.masked_policy import population

    pub = transfer_prior.load("historical")
    menu = rel_live_inputs.load(pub.menu)
    selected = menu.selected()
    ids, owner, table = rel_live_inputs.source.offers()
    require(
        np.array_equal(owner, menu.owner) and np.array_equal(table["mk"].to_numpy(), menu.keys),
        "changed historical positions",
    )
    ok = selected >= 0
    keys = np.where(ok, menu.keys[selected], "")
    formula = np.where(ok, table["formula"].fill_null("").to_numpy()[selected], "")
    donor = transfer_exchange.provenance(ok, formula)
    original = population(rel_live_inputs.source.base.DATA).sort("uid")
    hits = keys == original["truth_key"].to_numpy()[:, None]
    hit = hits.any(1)
    masked = original["masked_c3"].to_numpy()
    require(ids.equals(original["uid"]) and hit.sum() == 792 and (hits.sum(1) <= 1).all(), "wrong target")
    target = np.where(hit, hits.argmax(1), ok.shape[1])
    known = pub.values.any(-1)
    own = formula[np.arange(len(hit)), hits.argmax(1)]
    same = ok & (formula == own[:, None]) & (own != "")[:, None] & hit[:, None]
    compare = hit & (ok.sum(1) > 1)
    report = dict(
        receipt=pub.sha256,
        donor=data.sha(donor),
        pairs=reciprocal(keys, target, pub.values, menu.prices[selected], formula=formula),
    )
    copied = np.where(same, donor, -1)
    full = stats(pub.values, ok, target, donor)
    for cohort, mask in (("member", ~masked), ("masked", masked)):
        report[cohort] = summarize(full[mask], hit[mask], compare[mask])
        eligible = mask & (same.sum(1) > 1)
        beam = stats(pub.values[eligible], same[eligible], target[eligible], copied[eligible])
        report[cohort + "_same_formula"] = summarize(beam, hit[eligible], hit[eligible])
    # A disjoint diagnostic strips both missing-evidence and chemical-composition differences.
    live = known & same
    eligible = (live & hits).any(1) & (live.sum(1) > 1)
    beam = stats(
        pub.values[eligible], live[eligible], target[eligible], transfer_exchange.provenance(live[eligible])
    )
    report["both_known_member_same_formula"] = summarize(beam, hit[eligible], hit[eligible])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=list(transfer_prior.SHAPES))
    name = parser.parse_args().role
    with usage.Scope() as scope:
        result = historical() if name == "historical" else native(name)
    result.update(
        program=data.digest(__file__),
        exchange=data.digest(transfer_exchange.__file__),
        usage=usage.process(),
        scope=scope.report(),
    )
    path = transfer_prior.ROOT / f"{name}_audit.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(name, data.digest(path), result["usage"], result["scope"])
    for key, rows in result.items():
        if isinstance(rows, dict) and "fields" in rows:
            print(key, rows.get("n"), rows["fields"]["pc_synonyms"])
