"""Separate legal movement and parent availability from operator and graph placement losses."""

import numpy as np
from numba import njit

from casmi import metric, usage
from casmi.eval.transfer import checked
from casmi.inverse import local_parent as parent
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_full_supervision as support
from scripts.discovery import novel_operator as physical
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt
from scripts.discovery.unified_grade import credit

PIN = "7889b4f4d4f4af43ca60f90f7f34086c37a0a4a7fc6f689c55c3fa51dd1049a0"
LABEL = "d43b553a17ee4c6d32dcc921f5ab9efaf9a5e2a61471c600c25eaca9a6a1ebe5"
ROOT = physical.ROOT
catalogue = physical.supply.catalogue
basis = support.source.kernel
CHANGES = parent.INDEX.ravel()


def binding():
    return dict(
        roster=PIN,
        physical=physical.binding(),
        witness=LABEL,
        supervision=support.binding(),
        operator=io.digest(__file__),
        graph=io.digest(basis.__file__),
        role="fit",
        allow_evaluation=False,
        allow_promotion=False,
    )


@njit(cache=True, nogil=True)
def moves(rows, cols):
    n = np.zeros((len(rows), len(parent.DELTA)), np.int32)
    for i, r in enumerate(rows):
        a, e, b = basis.products.native(r, *cols)
        for j, _, _, _ in parent.law._sites(a, e, b, parent.law.ALL):
            n[i, CHANGES[j ^ 1]] += 1
    return n


def reverse(rows, formula):
    cols = io.model.store_columns()
    order = tuple(cols[k] for k in support.source.source.PARENT_COLUMNS[1:])
    n = moves(rows, order)
    u, d = np.nonzero(n)
    keys, groups, known = map(catalogue._read, ("formula_key", "formula_group", "group_formula"))
    precursor = formula[u].astype(np.int32) - parent.DELTA[d]
    code = catalogue.formula_keys(precursor)
    idx = np.minimum(np.searchsorted(keys, code), len(keys) - 1)
    g = groups[idx]
    match = (keys[idx] == code) & (known[g] == precursor).all(1)
    grid = physical.supply.grid
    _, h = grid.origin.load(grid.INPUTS["profile"], "fit", "profile")
    active = match & (h["width"][g] > 0)
    usable = np.bincount(u[active], minlength=len(rows))
    amount = np.bincount(u[active], weights=h["width"][g[active]], minlength=len(rows))
    return n.sum(1), usable, amount


def evaluate(q, assigned, hit, score):
    """Expected RR under exact placement ties, conditional reach scores and oracle site."""
    values = physical.law.uniform(q["ptr"], q["offsets"], q["code"], q["boundary"], score.astype(np.float64))
    n = len(assigned)
    eligible = np.flatnonzero(assigned >= 0)
    summary = np.zeros((n, 8), float)
    grades = np.full((n, 2, 2), metric.MAX_RANK, np.int32)
    grades[:, :, 1] = 0
    for i in eligible:
        a, b = q["ptr"][i : i + 2]
        truth = hit[a:b] >= 0
        s = score[a:b].astype(np.float64)
        m = s.max()
        p = np.exp(s - m)
        p /= p.sum()
        prob = float(p[truth].sum())
        go = q["boundary"][i]
        graph = values[go : q["boundary"][i + 1]]
        pos = assigned[i] - go
        require(
            abs(graph.sum() - 1.0) < 1e-10 and graph[pos] > 0 and prob >= graph[pos] - 1e-10,
            "incorrect support mass",
        )
        summary[i, :2] = -np.log(prob), -np.log(graph[pos])
        above, tie = metric.place(np.log(graph), np.log(graph[pos]))
        grades[i, 0] = above.sum(), tie.sum() - 1
        improved = graph.copy()
        for v in np.flatnonzero(truth):
            j = a + v
            children = q["code"][slice(*q["offsets"][j : j + 2])] - go
            improved[children] -= p[v] / len(children)
        improved[pos] = prob
        above, tie = metric.place(np.log(improved.clip(1e-300)), np.log(prob))
        grades[i, 1] = above.sum(), tie.sum() - 1
    summary[:, 2:5] = credit(grades[:, 0])
    summary[:, 5:8] = credit(grades[:, 1])
    return summary


def issue():
    _, q = physical.load(PIN)
    _, h = physical.supply.load(physical.PARENTS)
    _, prior = support.source.load(support.EDGES)
    _, labels = support.load(LABEL)
    bank, rows, sids = support.source.fit.source.evidence()
    who = h["who"]
    store = DigestStore()
    store.check()
    truth = store.identity[rows[who]]
    require((truth != 0).all() and np.array_equal(h["identities"], bank.owners[who]), "unidentified rows")
    proof = read_receipt(physical.closure.ROOT / "receipt.json", physical.PHYSICAL)
    require(proof["binding"] == physical.closure.binding(physical.ACTIONS), "changed index")
    with np.load(checked(physical.closure.ROOT / "mapping.npz", proof["sha"]), allow_pickle=False) as f:
        hit, assigned = physical.law.resolve(
            q["ptr"], q["offsets"], q["code"], q["global_id"], f["digest"], truth
        )
    witness = labels["witness"]
    use = (witness >= 0) & h["eligible"][witness, physical.ARM]
    wanted = witness[use].astype(np.int64) * 256 + prior["contacts"][use, 2]
    observed = q["row"][hit >= 0].astype(np.int64) * 256 + q["rule"][hit >= 0]
    require(np.array_equal(np.sort(wanted), np.sort(observed)), "changed forward operator addresses")
    selected = np.searchsorted(prior["source"], who)
    full = prior["full"][selected, 0]
    available, valid, count = reverse(rows[who], bank.formula[bank.group[who]])
    require(available.sum() == 1244708 and np.all((full == 0) | (valid > 0)), "wrong inverse opportunity")
    base = evaluate(q, assigned, hit, q["reference"])
    reports = {}
    for name, m in dict(
        unlisted=sids[who] < 0, omitted=sids[who] >= 0, matched=np.isin(who, prior["matched"][:, 0])
    ).items():
        reached = m & (assigned >= 0)
        reports[name] = dict(
            n=int(m.sum()),
            moves=int((m & (available > 0)).sum()),
            formulas=int((m & (valid > 0)).sum()),
            physical=int((m & (full > 0)).sum()),
            reached=int(reached.sum()),
            unseen_donor=np.percentile(count[m & (full == 0)], [10, 50, 90]).tolist(),
            operators=int((m[q["owner"]] & (hit >= 0)).sum()),
            singleton=int((m[q["owner"]] & (hit >= 0) & (q["width"] == 1)).sum()),
            baseline=base[reached].mean(0).tolist(),
            first=base[reached, 3].sum().item(),
            oracle_site_first=base[reached, 6].sum().item(),
        )
    path = ROOT / "targets.npz"
    y = support.source.fit.fit_routes_target.load(support.source.fit.ranks.TARGET)
    with path.open("xb") as f:
        np.savez(
            f,
            hit=hit,
            assigned=assigned,
            base=base,
            family=y.family[who],
            indexed=y.indexed[who],
            legal=available,
            source_groups=valid,
            volume=count,
            possible=full,
        )
    return dict(binding=binding(), sha=io.digest(path), contacts=int((hit >= 0).sum()), reports=reports)


def load(pin):
    doc = read_receipt(ROOT / "targets.json", pin)
    require(doc["binding"] == binding(), "altered training cells")
    with np.load(checked(ROOT / "targets.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "targets.json", result)
