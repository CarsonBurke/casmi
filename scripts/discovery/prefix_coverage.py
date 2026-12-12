"""Optimize expected first-hit reciprocal rank on two ordered, overlapping answer sets."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import metric, usage
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import unified_grade as grade
from scripts.discovery.frontier_real import require
from scripts.discovery.unified_conditional import PRIORS
from scripts.discovery.unified_opportunity import splits

PARENT = "bd7e499dce20b7f53c50d88c287b79340b01b137dcd0d5a54c291546a046280b"
ROOT = Path("data/tmp/discovery_prefix_coverage_20261212")
K = metric.MAX_RANK
ROWS, WRITER = np.tril_indices(K + 1)
DATABASE = ROWS - WRITER
START = np.arange(K + 2) * np.arange(1, K + 3) // 2
WEIGHT = -np.diff(np.r_[1 / np.arange(1, K + 1), 0.0])


def coverage(counts, sizes):
    """Each cell (i,j) spends i DB requests, j fresh requests, reallocating spills.

    Counts hold earlier and tied negatives in each route. Independent ordering
    inside the two tie groups makes the joint miss probability their product.
    """
    require(
        counts.shape == (len(sizes), 2, 2)
        and sizes.shape == (len(counts), 2)
        and (counts >= 0).all()
        and (sizes >= 0).all(),
        "bad rank axes",
    )
    db, generated = sizes.T
    taken = np.minimum(db[:, None], ROWS - np.minimum(WRITER, generated[:, None]))
    other = np.minimum(generated[:, None], ROWS - taken)

    def hit(depth, placement):
        above, ties = placement.T
        return np.clip((depth - above[:, None]) / (ties[:, None] + 1), 0, 1)

    a = hit(taken, counts[:, 0])
    b = hit(other, counts[:, 1])
    return a + (1 - a) * b


def path(prob):
    """Optimal sequence for each row. Represent a prefix by its writer count."""
    require(
        prob.ndim == 2 and prob.shape[1] == len(ROWS) and np.isfinite(prob).all(), "invalid prefix outcomes"
    )
    score = np.zeros((len(prob), 1))
    back = []
    for k in range(1, K + 1):
        # Tied paths prefer DB-first by adding the fresh request later.
        fresh = np.pad(score, ((0, 0), (1, 0)), constant_values=-np.inf)
        db = np.pad(score, ((0, 0), (0, 1)), constant_values=-np.inf)
        back.append(fresh >= db)
        score = np.maximum(db, fresh) + WEIGHT[k - 1] * prob[:, START[k] : START[k + 1]]
    count = score.argmax(1)
    row = np.arange(len(prob))
    value = score[row, count]
    routes = np.empty((len(prob), K), np.int16)
    for k in reversed(range(K)):
        routes[:, k] = count
        count -= back[k][row, count]
    return routes, value


def credit(c, routes):
    require(
        routes.shape == (len(c), K) and np.isin(np.diff(routes, axis=1, prepend=0), [0, 1]).all(),
        "invalid route path",
    )
    success = np.take_along_axis(c, routes + START[1:-1], axis=1)
    return np.column_stack((success @ WEIGHT, success[:, 0], success[:, -1]))


def cells(x, active, fit):
    """Use only the fitting rows' observable head contrasts to find tertiles."""
    if not (active & fit).any():
        return np.zeros(len(fit), int)
    bounds = np.quantile(x[active & fit], [1 / 3, 2 / 3], axis=0)
    axes = (x[:, None, :] > bounds).sum(1)
    return axes[:, 0] * 3 + axes[:, 1]


def learn(c, x, size, missing, family, libs):
    """Estimate union coverage per prefix using the target status mix in each split."""
    active = size[:, 1] > 0
    shape = (len(c), len(PRIORS), 2, K)
    methods = {s: np.full(shape, -1, np.int16) for s in ("family", "library")}
    history = []
    for scheme, key, fit, test in splits(family, libs):
        require(
            not np.intersect1d(family[fit], family[test]).size and (methods[scheme][test] < 0).all(),
            "role contamination",
        )
        group = cells(x, active, fit)
        mass = np.bincount(missing[fit].astype(int), minlength=2)
        require(mass.min() > 0, "unidentified prevalence")
        strata = np.eye(9)[group[fit]]
        # All-owner and conditional predictions use exactly the same costs.
        design = np.column_stack((np.ones(fit.sum()), strata))
        freq = []
        for j, p in enumerate(PRIORS.values()):
            w = (np.array([1 - p, p]) / mass)[missing[fit].astype(int)]
            joint = design.T * w
            norm = joint.sum(1)
            prob = joint @ c[fit]
            prob[norm == 0] = prob[0]
            prob /= np.where(norm > 0, norm, 1)[:, None]
            learned, _ = path(prob)
            methods[scheme][test, j, 0] = learned[0]
            methods[scheme][test, j, 1] = learned[1 + group[test]]
            freq.append(float(norm[1:][np.bincount(group[test], minlength=9) > 0].min()))
        history.append(
            dict(scheme=scheme, key=key, receivers=int(test.sum()), training=mass.tolist(), min_mass=freq)
        )
    for routes in methods.values():
        require((routes >= 0).all(), "receiver omitted")
        routes[~active] = 0
    return methods, history


def load():
    from casmi.structure.digests import DigestStore
    from scripts.discovery import join_decisions, join_proposals, unified_parity
    from scripts.discovery.unified_opportunity_grade import signatures

    root = join_decisions.ROOT
    doc = json.loads(grade.verified(root / "grade.json", PARENT).read_bytes())
    require(
        doc["code"] == grammar.digest(join_decisions.__file__)
        and tuple(doc["policies"]) == (*grade.ARMS, *PRIORS)
        and tuple(doc["evidence"]) == join_decisions.SCORES
        and tuple(doc["audit"]) == join_decisions.AUDIT
        and doc["allow_promotion"] is False,
        "changed parent",
    )
    with np.load(grade.verified(root / "decisions.npz", doc["decisions_sha"]), allow_pickle=False) as f:
        data = dict(f)
    slot = doc["treatments"].index("live_structure")
    audit = data["audit"][:, slot]
    observed = data["scores"][:, slot]
    reference = data["counts"][:, slot]
    menu, prices = join_proposals.issued("structure", doc["pins"]["structure"])
    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    answers, _, family = grade.catalogue.receiver(bank)
    ids = grade.sample(bank.owners, answers < 0)
    owners, missing = data["owners"], data["missing"]
    require(
        len(ids) == 1470
        and np.array_equal(owners, bank.owners[ids])
        and np.array_equal(family[ids], data["family"])
        and np.array_equal(missing, answers[ids] < 0)
        and np.array_equal(np.diff(menu["ptr"]), audit[:, 0]),
        "changed owner, label or offer counts",
    )
    grade.check_menu(menu, owners, bank.formula[bank.group[ids]], prices)
    sizes = np.column_stack((np.diff(layout.scores)[ids], audit[:, 0] - audit[:, 1]))
    counts = reference[:, :2].copy()
    counts[:, 1] = K, 0
    codes = grade.database.digests(menu["exact"])
    archive = DigestStore()
    archive.check()
    identity = archive.identity
    # The label-free feature path may see heads and partition contrast only.
    active = sizes[:, 1] > 0
    x = np.zeros((len(owners), 2))
    mass = observed[active, 5]
    require(((mass > 0) & (mass < 1)).all(), "saturated partition contrast")
    x[active, 0] = observed[active, 1] - observed[active, 0]
    x[active, 1] = x[active, 0] - (np.log(mass) - np.log1p(-mass))
    require(np.isfinite(x).all(), "bad forecast inputs")
    for i in np.flatnonzero(active):
        sl = slice(*menu["ptr"][i : i + 2])
        begin = bank.rep_start[bank.group[ids[i]]]
        dup, _ = unified_parity.contacts(
            codes[menu["slots"][sl]], identity[begin : begin + sizes[i, 0]], audit[i, 1]
        )
        fresh = prices[sl][~dup]
        require(len(fresh) == sizes[i, 1] and fresh.max() == observed[i, 1], "changed generation exposure")
        if audit[i, 2] and not audit[i, 3]:
            answer = observed[i, 3]
            above, tied = metric.place(fresh, answer)
            require((fresh == answer).any() and tied.any(), "missing witness")
            counts[i, 1] = above.sum(), tied.sum() - 1
    present = (audit[:, 2] - audit[:, 3]) > 0
    require(
        not (present & ~active).any() and np.array_equal(np.isfinite(observed[:, 2]), ~missing),
        "unavailable route hit",
    )
    return dict(
        owners=owners,
        family=data["family"],
        missing=missing,
        reference=reference,
        counts=counts,
        sizes=sizes,
        present=present,
        x=x,
    ), signatures(owners)


def describe(rows, libs):
    counts = rows["counts"]
    missing = rows["missing"]
    family = rows["family"]
    c = coverage(counts, rows["sizes"])
    forecast, history = learn(c, rows["x"], rows["sizes"], missing, family, libs)
    oracle, best = path(c)
    upper = credit(c, oracle)
    require(np.allclose(upper[:, 0], best, atol=1e-12, rtol=0), "path reconstruction")
    baseline = grade.credit(rows["reference"])
    db = baseline[:, 0]
    fresh = grade.credit(counts[:, 1])
    require((best + 1e-12 >= np.maximum(db[:, 0], fresh[:, 0])).all(), "oracle lost to one source")
    report = dict(
        history=history,
        priors=PRIORS,
        indexed_witnesses=int((~missing & rows["present"]).sum()),
        ties=int((counts[:, :, 1] > 0).sum()),
        short=(rows["sizes"] < K).sum(0).tolist(),
        outcomes={},
        examples={},
    )
    effects = {}
    for j, (name, p) in enumerate(PRIORS.items()):
        fixed = baseline[:, j + 3]
        variants = dict(db=db, raw=baseline[:, 2], fixed=fixed, source_oracle=upper)
        for scheme, routes in forecast.items():
            for h, treatment in enumerate(("global", "conditional")):
                label = f"{scheme}_{treatment}"
                variants[label] = credit(c, routes[:, j, h])
                for control in ("db", "fixed"):
                    effects[f"{name}_{label}_vs_{control}"] = (
                        j,
                        variants[label][:, 0] - variants[control][:, 0],
                    )
        report["outcomes"][name] = {}

        def cell(value, mask):
            return dict(
                credit=value[mask].mean(0).tolist(),
                first_change=float((value[mask, 1] - db[mask, 1]).sum()),
                paid_change=float((value[mask, 2] - db[mask, 2]).sum()),
            )

        for arm, z in variants.items():
            report["outcomes"][name][arm] = dict(
                indexed=cell(z, ~missing),
                missing=cell(z, missing),
                delta=float((1 - p) * (z[~missing, 0] - db[~missing, 0]).mean() + p * z[missing, 0].mean()),
            )
        for scheme, routes in forecast.items():
            rows[f"{scheme}_{name}"] = routes[:, j]
        rows[f"{name}_policy"] = np.stack(list(variants.values()), axis=1)
    rows["oracle"] = oracle
    d = np.column_stack([x[1] for x in effects.values()])
    mix = np.array(list(PRIORS.values()))[[x[0] for x in effects.values()]]
    mean = (1 - mix) * d[~missing].mean(0) + mix * d[missing].mean(0)
    draws = grade.resample(d, missing, family)
    dif = draws[:, 0] * (1 - mix) + draws[:, 1] * mix - mean
    sd = dif.std(0, ddof=1)
    radius = sd * np.quantile((np.abs(dif) / np.maximum(sd, 1e-13)).max(1), 0.95)
    report["effects"] = {
        name: [float(x), float(x - r), float(x + r)] for name, x, r in zip(effects, mean, radius, strict=True)
    }
    mask = missing & rows["present"]
    report["funnel"] = dict(
        reach=int(mask.sum()),
        fresh_only=fresh[missing].sum(0).tolist(),
        indexed_rr_gain=float((best[~missing] - db[~missing, 0]).mean()),
        fresh_head_only=int(np.sum(mask & (fresh[:, 1] == 1) & (baseline[:, 2, 1] == 0))),
    )
    for key, eligible in dict(
        db_displaced=(db[:, 1] == 1) & (baseline[:, 2, 1] == 0),
        fresh_lost=mask & (fresh[:, 1] == 1) & (baseline[:, 3, 1] == 0),
    ).items():
        order = np.flatnonzero(eligible)
        if len(order):
            i = order[np.argsort(rows["x"][order, 0])[len(order) // 2]]
            report["examples"][key] = dict(
                owner=int(rows["owners"][i]),
                n=len(order),
                features=rows["x"][i].tolist(),
                sizes=rows["sizes"][i].tolist(),
                counts=counts[i].tolist(),
                rr25=baseline[i, :, 0].tolist(),
            )
    return report


if __name__ == "__main__":
    require(not ROOT.exists(), "already issued")
    with usage.Scope() as scope:
        rows, libs = load()
        doc = describe(rows, libs)
    doc.update(
        scope=scope.report(),
        process=usage.process(),
        source=PARENT,
        code=grammar.digest(__file__),
        allow_promotion=False,
    )
    with TemporaryDirectory(dir=ROOT.parent, prefix=".prefix-coverage-") as tmp:
        path = Path(tmp)
        np.savez(path / "prefix.npz", **rows)
        doc["payload"] = grammar.digest(path / "prefix.npz")
        grammar.stamp(path / "grade.json", doc)
        path.rename(ROOT)
    print(doc["funnel"], doc["scope"], doc["process"])
