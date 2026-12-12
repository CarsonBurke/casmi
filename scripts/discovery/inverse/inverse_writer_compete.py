"""Raw and exact-deduplicated catalogue competition for one fixed inverse."""

import numpy as np
from numba import njit

from casmi import cache, metric, usage
from casmi.structure import certify
from casmi.structure.digests import DigestStore
from scripts.discovery import catalogue_replay, panel_targets, refit_structure
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as wide
from scripts.discovery import inverse_writer_absent_grade as grade
from scripts.discovery.frontier_real import require

ROOT = wide.ROOT
TAPE = "509a509e3d9fc0d97db248a2d4faee249cb2399baaee77e1e33d345151aaf8e7"


def database(owners):
    bank, layout = catalogue_replay.open_bank(catalogue_replay.RECEIPT_SHA)
    ix = np.searchsorted(bank.owners, owners)
    require(np.array_equal(bank.owners[ix], owners), "foreign catalogue owners")
    require(np.array_equal(ix, np.flatnonzero(catalogue_replay.answers(bank) < 0)), "changed absent axis")
    return bank, layout, ix


@njit(cache=True)
def digests(keys):
    out = np.empty(len(keys), np.uint64)
    for j in range(len(keys)):
        out[j] = certify.digest(keys[j, : keys[j, -1]])
    return out


def duplicates(keys, physical, identity, columns):
    """Check every digest contact against an actual catalogue certificate."""
    existing = identity[physical]
    order = np.argsort(existing)
    existing = existing[order]
    query = digests(keys)
    start = np.searchsorted(existing, query)
    end = np.searchsorted(existing, query, side="right")
    same = np.zeros(len(keys), bool)
    for i in np.flatnonzero(end > start):
        for row in physical[order[start[i] : end[i]]]:
            target = grade.key(grammar.graph_arrays(columns, row))
            if grade.grade.locate(keys[i : i + 1], target)[0]:
                same[i] = True
                break
    return same


def placement(mask, prices, rivals):
    """Use canonical tie credit and separate stable physical rank, with DB first."""
    found = np.flatnonzero(mask)
    if not len(found):
        return np.zeros(8)
    require(len(found) == 1, "duplicate exact answer")
    i = found[0]
    target = prices[i]
    rank = 1 + int((prices > target).sum() + (prices[:i] == target).sum() + (rivals >= target).sum())
    all_scores = np.concatenate((rivals, prices))
    higher, tie = metric.place(all_scores, target)
    above = int(higher.sum())
    n = int(tie.sum())
    return np.array(
        [
            rank == 1,
            rank <= 25,
            rank <= 512,
            1 / rank if rank <= 25 else 0.0,
            float(above == 0) / n,
            min(max(25 - above, 0) / n, 1.0),
            float(metric.expected_rr(np.array(above), np.array(n - 1))),
            int(above < 25 and n > 1),
        ]
    )


def closest(rows, ix):
    data = refit_structure.load()
    bank = data.morgan[rows].copy().view(np.uint64)
    lengths = np.bitwise_count(bank).sum(1)
    near = np.zeros(len(ix))
    for i, row in enumerate(data.morgan[ix].copy().view(np.uint64)):
        inter = np.bitwise_count(bank & row).sum(1)
        near[i] = np.max(inter / (lengths + np.bitwise_count(row).sum() - inter))
    return near


def counts(x):
    sums = x.sum(0)
    return dict(
        first=int(sums[0]),
        paid=int(sums[1]),
        top512=int(sums[2]),
        rr=float(x[:, 3].mean()) if len(x) else None,
        expected_first=float(sums[4]),
        expected_paid=float(sums[5]),
        expected_rr=float(x[:, 6].mean()) if len(x) else None,
        relevant_ties=int(sums[7]),
    )


def interval(values, family):
    _, codes = np.unique(family, return_inverse=True)
    n = codes.max() + 1
    p = np.random.default_rng(38271).multinomial(n, np.full(n, 1.0 / n), size=10000)[:, codes]
    means = p @ values / p.sum(1, keepdims=True)
    return np.quantile(means, [0.025, 0.975], axis=0).T.tolist()


def run():
    menu, prices = grade.load()
    prices = prices[0]
    role = wide.load()
    owners = menu["owners"]
    bank, layout, ix = database(owners)
    tape, binding = grade.issue.ensemble.tape(TAPE, grade.issue.FIT)
    require(
        binding["arms"][0] == "catalogue"
        and binding["control"] == grade.issue.base.FIT
        and np.array_equal(role["formula"], bank.formula[bank.group[ix]]),
        "single-model alignment",
    )
    labels = panel_targets.load()
    target = labels.indices(owners)
    teacher = np.flatnonzero(labels.fold != 0)
    require(
        np.array_equal(labels.rows[teacher], role["rows"])
        and (labels.fold[target] == 0).all()
        and not np.intersect1d(labels.keys[target], labels.keys[teacher]).size
        and not np.intersect1d(labels.family[target], labels.family[teacher]).size,
        "fitting contact",
    )
    archive = DigestStore()
    archive.check()
    identity, skeleton = archive.identity, archive.skeleton
    columns = grammar.model.store_columns()
    # Never admit another menu or another owner's slots to the ranking.
    assigned = (menu["sources"] & 1) > 0
    eligible = np.unique(menu["slots"][assigned])
    repeated = np.zeros(len(menu["exact"]), bool)
    for i, (a, b) in enumerate(zip(menu["off"][:-1], menu["off"][1:], strict=True)):
        j = ix[np.flatnonzero(menu["group"] == i)[0]]
        g = bank.group[j]
        start = bank.rep_start[g]
        physical = np.arange(start, start + bank.off[g + 1] - bank.off[g])
        lo, hi = np.searchsorted(eligible, [a, b])
        ids = eligible[lo:hi]
        repeated[ids] = duplicates(menu["exact"][ids], physical, identity, columns)
        if i % 32 == 31:
            cache.release_random()
    cache.release_random()
    outcome = []
    audit = []
    for i, j in enumerate(ix):
        a, b = menu["ptr"][i : i + 2]
        sl = np.flatnonzero(assigned[a:b]) + a
        ids = menu["slots"][sl]
        require((np.diff(ids) > 0).all(), "wrong slot order")
        same = repeated[ids]
        z = prices[sl]
        db = tape[0, layout.scores[j] : layout.scores[j + 1]]
        require(np.isfinite(db).all(), "non-finite physical catalogue")
        row = labels.rows[target[i]]
        key = grade.key(grammar.graph_arrays(columns, row))
        truth = grade.grade.locate(menu["exact"][ids], key)
        require(not np.any(truth & same), "exact target in DB")
        physical = bank.rep_start[bank.group[j]]
        interval_db = slice(physical, physical + len(db))
        nskel = int(np.count_nonzero(skeleton[interval_db] == skeleton[row]))
        exact = int(np.count_nonzero(identity[interval_db] == identity[row]))
        require(not exact, "exact drawing digest contact")
        empty = db[:0]
        outcome.append(
            [placement(truth, z, empty), placement(truth, z, db), placement(truth[~same], z[~same], db)]
        )
        audit.append(
            [
                len(z),
                len(db),
                same.sum(),
                nskel,
                exact,
                truth.sum(),
                same[np.argsort(-z, kind="stable")[:25]].sum(),
            ]
        )
    cache.release_random()
    outcome = np.array(outcome)
    audit = np.array(audit)
    near = closest(teacher, target)
    family = labels.family[target]
    trials = outcome[:, :, 6]
    require(audit[:, 5].sum() == 238 and len(owners) == 446, "measured-only reach drift")
    path = ROOT / "competition.npz"
    with path.open("xb") as f:
        np.savez(f, owners=owners, family=family, audit=audit, outcome=outcome, near=near, repeated=repeated)
    return dict(
        tape=TAPE,
        support=grade.SCORE,
        code=grammar.digest(__file__),
        outputs=grammar.digest(path),
        writer=counts(outcome[:, 0]),
        raw=counts(outcome[:, 1]),
        dedup=counts(outcome[:, 2]),
        families=len(np.unique(family)),
        audit=audit.sum(0).tolist(),
        skeleton_owners=int((audit[:, 3] > 0).sum()),
        near=np.quantile(near, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist(),
        strata={
            str(t): dict(n=int((near < t).sum()), **counts(outcome[near < t, 2]))
            for t in (0.5, 0.7, 0.8, 0.9, 1.0)
        },
        intervals=interval(np.column_stack((trials, trials[:, 2] - trials[:, 0])), family),
        oracle_inventory=True,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(process=usage.process(), scope=scope.report())
    grammar.stamp(ROOT / "competition.json", doc)
    print(doc)
