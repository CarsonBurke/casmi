"""Attribute gains to measured donor availability without altering held predictions."""

import numpy as np

from casmi import usage
from scripts.discovery import inverse_edit_pairs as pairing
from scripts.discovery import inverse_edit_wide_grade as prior
from scripts.discovery.refit_model_data import digest, require

g = prior.g
GRADE = "22930f23e15dafbe3e07d42f0f60b8405c3a09dd2832f645c78ec6139aef7ddf"
PAIRS = "854e62294de5091e391251738ae6a68551d2b11465c9db159b3e6c8d49932ca9"


def run():
    doc = g.read_receipt(prior.e.ROOT / "grade.json", GRADE)
    count = g.read_receipt(prior.e.ROOT / "pairs.json", PAIRS)
    require(
        doc["binding"]["source"] == digest(prior.__file__)
        and count["binding"]["source"] == digest(pairing.__file__),
        "changed assay",
    )
    x = prior.e.read()
    baseline, shifted = prior.prices(doc["binding"]["issuer"], x)
    owner = x["ordinal"]
    n = len(x["who"])
    out = [prior.order(owner, x["sid"], z, n) for z in (baseline, shifted)]
    require(
        g.io.sha(out[0][0]) == doc["binding"]["baseline"]
        and g.io.sha(out[1][0]) == doc["binding"]["order"]
        and g.io.sha(out[1][1]) == doc["binding"]["cut"],
        "price drift",
    )
    _, opportunities = g.donors.source.load(g.donors.EDGES)
    x["owner"] = x["who"][owner]
    labels, _ = g.donors.attach(x, opportunities)
    ranks = np.stack(
        [prior.first(x, r, cut, z, labels) for (r, cut), z in zip(out, (baseline, shifted), strict=True)],
        axis=1,
    )
    del out
    bank, _, truth, y, _ = pairing.base.source.labels()
    contacts, _ = pairing.pairs(opportunities, bank, truth)
    route = prior.wide.s.fit_structure._routes(bank.owners, y.family, y.folds)
    use = np.unique(contacts)
    obs = pairing.acquisitions(bank, use)
    child, parent = contacts.T
    common = np.array(
        [bool(obs.protocols[left] & obs.protocols[right]) for left, right in np.searchsorted(use, contacts)],
        bool,
    )
    seen = route[child] != route[parent]
    same = y.family[child] == y.family[parent]
    who = x["who"]
    active = ~y.indexed[who]
    pair = np.isin(who, child)
    train = np.isin(who, child[seen])
    common_yes = np.isin(who, child[common])
    related = np.isin(who, child[same])
    require(int((pair & active).sum()) == 140 and int((common_yes & active).sum()) == 124, "contact drift")
    old = g.read_receipt(g.ROOT / "grade.json", prior.wide.phase.GRADE)
    with np.load(g.checked(g.ROOT / "values.npz", old["values"])) as z:
        graph = z["graph"][:, [1, 3], 1]
        covered = z["ranks"][:, 0, 0] > 0
    require(np.array_equal((ranks[:, :, -1] <= 512)[:, 0], covered), "different grade owners")
    panels = {}
    for name, mask in dict(
        all=active,
        absent=~pair,
        paired=pair,
        common=common_yes,
        same_family=related,
        trained=train,
        trained_common=np.isin(who, child[seen & common]),
        excluded=pair & ~train,
    ).items():
        keep = active & mask
        if not keep.any():
            panels[name] = dict(n=0)
            continue
        hit = ranks[keep] <= g.LEVELS
        credit = np.where(hit[:, :, -1], 1 / ranks[keep, :, -1], 0.0)
        panels[name] = dict(
            n=int(keep.sum()),
            depths=hit.sum(0).tolist(),
            rr=credit.mean(0).tolist(),
            graph_n=int((covered & keep).sum()),
            graph=graph[covered & keep].mean(0).tolist() if np.any(covered & keep) else [],
            gained=int((~hit[:, 0, -1] & hit[:, 1, -1]).sum()),
            lost=int((hit[:, 0, -1] & ~hit[:, 1, -1]).sum()),
        )
    require(panels["all"]["depths"] == doc["panels"]["unindexed"]["depths"], "different support")
    return dict(grade=GRADE, count=PAIRS, code=digest(__file__), panels=panels)


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(scope=scope.report(), process=usage.process())
    g.io.stamp(prior.e.ROOT / "attribution.json", report)
    print(report["panels"], report["process"], report["scope"])
