"""Given the frozen donor law, measure exact true path mass and overlap of verified donor lists."""

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_fit_contact_grade as donor
from scripts.discovery import rel_completion_placement_grade as grade
from scripts.discovery.refit_model_data import require

raw = grade.issue.raw
PRIOR = "c4275abf3042da5cee0bf14eb17cb31b3cc74276d330c173032652792cacd45a"
ARMS = ("joint", "transfer", "balanced")
K = (1, 4, 8, 16, 128)


def parents():
    """Replay score files only. The donor network is never executed here."""
    issue = donor.issue
    p = issue.open_receipt("profile", donor.PROFILE)
    r = issue.open_receipt("remaining", PRIOR)
    require(r["previous"] == donor.PROFILE, "wrong donor provenance")
    doc = {tuple(a["role"]): (tag, a) for tag, z in (("profile", p), ("remaining", r)) for a in z["halves"]}
    labels = issue.inputs.fit_routes_target.load(issue.inputs.ranks.TARGET)
    side = issue.inputs.split(labels.family)
    rows, pos, sid = issue.inputs.read_edges()
    by = np.empty((len(rows), len(ARMS), 3))
    visited = np.zeros(len(rows), bool)
    for f, h in raw.BLOCKS:
        tag, a = doc[f, h]
        axis = np.flatnonzero((labels.folds == f) & (side == h))
        require(len(axis) == a["held"], "wrong held roster")
        ix = np.flatnonzero((labels.folds[rows] == f) & (side[rows] == h))
        local = np.searchsorted(axis, rows[ix])
        with np.load(checked(issue.ROOT / tag / f"{f}-{h}.npz", a["sha"]), allow_pickle=False) as file:
            logits = file["parent"]
        for k, j in enumerate((0, 1, 4)):
            x = logits[j].astype(float)
            selected = x[local, pos[ix]]
            z = selected - logsumexp(x, axis=1)[local]
            by[ix, k, 0] = z
            by[ix, k, 1] = (x[local] > selected[:, None]).sum(1)
            by[ix, k, 2] = (x[local] == selected[:, None]).sum(1)
        visited[ix] = True
    require(visited.all() and np.isfinite(by).all() and (by[:, :, 2] >= 1).all(), "incomplete donor pricing")
    return rows, sid, by


def align(keys, queries):
    a, b = (np.lexsort(x[:, ::-1].T) for x in (keys, queries))
    require(
        np.array_equal(keys[a], queries[b]) and (np.diff(keys[a], axis=0) != 0).any(1).all(),
        "different contact assignments",
    )
    out = np.empty(len(b), np.int32)
    out[b] = a
    return out


def ordered():
    tape = grade.receipts()
    blocks = []
    for i in range(8):
        d, score = grade.roster(tape, i)
        del d["single"]
        selected = score[:, [0, grade.PAIR]].astype(float)
        ptr = np.r_[0, d["counts"].cumsum()]
        hit = selected[ptr[:-1] + d["target"]]
        j = np.repeat(np.arange(len(hit)), d["counts"])
        higher = np.add.reduceat(selected > hit[j], ptr[:-1], axis=0, dtype=np.int32)
        tie = np.add.reduceat(selected == hit[j], ptr[:-1], axis=0, dtype=np.int32)
        mass = selected - hit[j]
        log_z = np.logaddexp.reduceat(mass, ptr[:-1], axis=0)
        blocks.append(dict(**d, log_site=-log_z, site_last=higher + tie))
    d = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    plan = raw.prep.read(raw.issue.PROFILE)
    pieces = raw.prep.collect(())
    jobs = np.concatenate([np.repeat(x["jobs"], np.diff(x["ptr"]), axis=0) for x in pieces])
    axis = np.column_stack((plan["owners"], jobs))
    key = np.column_stack((d["owner"], d["parent"], d["rule"]))
    ix = align(axis, key)
    require(np.array_equal(np.diff(plan["ptr"])[ix], d["counts"]), "wrong list alignment")
    d["start"] = plan["ptr"][ix]
    d["answer"] = plan["rows"][d["start"] + d["target"]]
    owner, sid, cost = parents()
    active = d["rule"] < 0
    take = align(np.column_stack((owner, sid)), key[active, :2])
    d["donor"] = np.full((len(active), len(ARMS), 3), np.nan)
    d["donor"][active] = cost[take]
    return d, plan["rows"]


def probability(d, select, denominator):
    """All verified paths to one graph add even if other siblings overlap."""
    owner = d["owner"][select]
    unique, groups = np.unique(owner, return_inverse=True)
    result = {}
    for j, name in enumerate(ARMS):
        prob, ahead, ties = d["donor"][select, j].T
        z = d["log_site"][select]
        last = d["site_last"][select]
        parent = np.bincount(groups, np.exp(prob))
        require((parent <= 1.0 + 1e-7).all() and (parent > 0).all(), "invalid donor probabilities")
        emitted = np.full((len(unique), 2), -np.inf)
        np.logaddexp.at(emitted, groups, prob[:, None] + z)
        result[name] = table = dict(
            n=len(unique),
            mean_parent=parent.mean(),
            nll_parent=-np.log(parent).mean(),
            nll_graph=(-emitted.mean(0)).tolist(),
            graph_mass=np.exp(emitted).mean(0).tolist(),
            population_mass=(np.exp(emitted).sum(0) / denominator).tolist(),
        )
        for k in K:
            included = ahead + ties <= k
            rows = np.bincount(groups, included)
            entry = table[str(k)] = dict(
                legal=int((rows > 0).sum()),
                multiple=int((rows > 1).sum()),
                tied_boundary=int(((ahead < k) & ~included).sum()),
            )
            for depth in (1, 4, 8, 16):
                count = np.stack(
                    [np.bincount(groups, included & (rank <= depth)) > 0 for rank in last.T], axis=1
                )
                entry[str(depth)] = count.sum(0).tolist()
    return result


def agreement(x, y):
    """Exclude the known product before asking whether the distractors are independent."""
    common = len(x.intersection(y))
    return np.array(
        (
            common,
            common / max(len(x) + len(y) - common, 1),
            common / max(min(len(x), len(y)), 1),
            common == 0,
        ),
        float,
    )


def overlap(d, address, select, k=None):
    """Average across different-parent pairs within each owner before pooling owners."""
    if k is not None:
        select = select & (d["donor"][:, 2, 1:].sum(1) <= k)
    index = np.flatnonzero(select)
    index = index[np.argsort(d["owner"][index], kind="stable")]
    ptr = np.r_[0, np.flatnonzero(np.diff(d["owner"][index])) + 1, len(index)]
    means = []
    full = []
    widths = []
    pairs = 0
    for i in np.flatnonzero(np.diff(ptr) >= 2):
        ix = index[ptr[i] : ptr[i + 1]]
        require((d["answer"][ix] == d["answer"][ix[0]]).all(), "inconsistent product identity")
        # Some element changes have several valid operators on one parent.
        # Merge such rosters before computing a distinct-parent incidence.
        sets = {}
        for row in ix:
            start = d["start"][row]
            current = sets.setdefault(d["parent"][row], set())
            current.update(address[start : start + d["counts"][row]].tolist())
        if len(sets) < 2:
            continue
        values = list(sets.values())
        for x in values:
            x.remove(d["answer"][ix[0]])
        measures = [agreement(x, y) for a, x in enumerate(values) for y in values[:a]]
        pairs += len(measures)
        means.append(np.mean(measures, axis=0))
        full.append(len(set.intersection(*values)) + 1)
        widths.append(len(set.union(*values)) + 1)
    if not means:
        return dict(owners=0, pairs=0)
    m = np.mean(means, 0)
    return dict(
        owners=len(means),
        pairs=pairs,
        common=m[0],
        jaccard=m[1],
        containment=m[2],
        disjoint=m[3],
        full=float(np.mean(full)),
        unique=int(np.count_nonzero(np.asarray(full) == 1)),
        union=float(np.mean(widths)),
    )


def assess():
    d, addresses = ordered()
    result = {}
    for name, keep, n in (("natural", ~d["indexed"], 1790), ("omitted", d["indexed"], 69112)):
        h = keep & (d["rule"] < 0)
        w = keep & (d["rule"] >= 0) & d["broad"]
        stats = probability(d, h, n)
        overlaps = {k: overlap(d, addresses, h, k) for k in K[1:]}
        changing = overlap(d, addresses, w)
        result[name] = dict(h=stats, overlap=overlaps, changing=changing)
        print(name, stats["balanced"], overlaps[8], changing, flush=True)
    return result


if __name__ == "__main__":
    path = grade.issue.ROOT / "paths.json"
    require(not path.exists(), "prior post-grade")
    with usage.Scope() as scope:
        summary = assess()
    grammar.stamp(
        path,
        dict(
            producer=grammar.digest(__file__),
            prior=PRIOR,
            donor=grammar.digest(donor.__file__),
            profile=grade.PROFILE,
            held=grade.REST,
            grade=grammar.digest(grade.__file__),
            summary=summary,
            usage=usage.process(),
            scope=scope.report(),
        ),
    )
    print(usage.process(), scope.report())
