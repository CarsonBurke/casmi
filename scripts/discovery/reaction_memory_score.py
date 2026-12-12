"""Family-out joint activation likelihood, tested on identical accessible partitions."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from casmi.eval.transfer import checked
from scripts.discovery import reaction_memory as events
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = events.ROOT
PIN = "87eae21054e3b5f046ee03c578aed7cc0f27c63adc4f4cb50f0374489aa2ddd6"
LEVELS = ("opportunity", "endpoint", "shell1", "shell2")


def load():
    doc = json.loads(checked(ROOT / "events.json", PIN).read_bytes())
    require(
        doc["program"] == digest(events.__file__) and doc["menu"] == events.inventory.inputs.MENU,
        "different chemistry",
    )
    x = events.archive.load(ROOT / "events.npz", doc["payload"])
    require(
        len(x.rows) == 61952
        and sha(x.owners) == doc["owners"]
        and sum(len(np.unique(x.family[x.fold == i])) for i in range(1, 5)) == len(np.unique(x.family)),
        "family overlap",
    )
    return x


def chemistry(x):
    build = events.inventory.native
    src = build.graphs.ROOT / "fit"
    d = build.read_receipt(src / "receipt.json", events.inventory.PIN)

    def column(key):
        return build.read(src, d, key, "<i4", (d["counts"][key],))

    menu, y = events.inventory.inputs.fit()
    require(
        menu.identity() == d["menu"]
        and np.array_equal(x.rows, np.flatnonzero(y.train))
        and np.array_equal(x.owners, menu.owners[x.rows])
        and np.array_equal(x.fold, y.folds[x.rows]),
        "not train",
    )
    ids = column("index").reshape(menu.sid.shape)[x.rows, y.target[x.rows]]
    del menu, y
    offset = column("atom_off")
    length = offset[ids + 1] - offset[ids]
    loc = length.cumsum() - length
    pos = np.repeat(offset[ids] - loc, length) + np.arange(length.sum())
    atoms = column("atom")[pos] & 15

    def counts(element):
        return np.add.reduceat(atoms == chem.ELEMENTS.index(element), loc)

    return counts("N"), counts("O")


def hierarchy(x):
    """Map both sides of each shared competition to the same context IDs."""
    ok = x.rival >= 0
    which = np.r_[x.site, x.rival[ok]]
    bins = np.r_[x.mode, x.mode[ok]].astype(np.int64)
    yield bins
    for h in x.hashes.T:
        labels = np.unique(h, return_inverse=True)[1]
        key = 32 * labels[which] + bins
        yield np.unique(key, return_inverse=True)[1]


def predict(ids, owner, fold, outcome, parent=None):
    """Each donor owner contributes total mass one per context. No opposing fold reads itself."""
    n = len(owner)
    cell = ids[:n]
    count = int(ids.max()) + 1
    key = cell.astype(np.int64) * (int(owner.max()) + 1) + owner
    _, group, names = np.unique(key, return_inverse=True, return_counts=True)
    weights = 1.0 / names[group]
    estimate = np.empty((len(ids), 4))
    support = np.empty(len(ids))
    for held in range(1, 5):
        train = fold[:n] != held
        take = fold == held
        xy = 4 * cell[train] + outcome[train]
        freq = np.bincount(xy, weights[train], minlength=4 * count).reshape(count, 4)
        raw = freq[ids[take]]
        total = raw.sum(1)
        prior = 0.25 if parent is None else parent[take]
        estimate[take] = (raw + 12 * prior) / (total[:, None] + 12)
        support[take] = total
    require((estimate > 0).all() and np.allclose(estimate.sum(1), 1), "invalid table")
    return estimate, support


def paired(x):
    """One pairing per site inside a fold, without looking at activation labels."""
    side = x.split[x.site].astype(np.float64)
    keys = np.column_stack((x.fold[x.owner], x.formula[x.owner], x.mode, np.rint(side * 1.0e3))).astype(
        np.int64
    )
    order = np.lexsort((x.owner, *keys.T[::-1]))
    start = np.r_[True, (np.diff(keys[order], axis=0) != 0).any(1)]
    row = np.arange(len(order))
    even = (row - np.maximum.accumulate(row * start)) % 2 == 0
    a = np.flatnonzero(even[:-1] & ~start[1:])
    u, v = order[a], order[a + 1]
    accept = (np.abs(side[u] - side[v]) <= events.MASS_WINDOW).all(1) & (x.owner[u] != x.owner[v])
    return u[accept], v[accept]


def summary(values, family):
    if not len(values):
        return dict(n=0)
    invert = np.unique(family, return_inverse=True)[1]
    mean = float(values.mean())
    z = np.bincount(invert, weights=values - mean)
    return dict(n=len(values), families=len(z), mean=mean, se=float(np.linalg.norm(z) / len(values)))


def accuracy(margin, family):
    score = 0.5 + 0.5 * np.sign(np.where(np.abs(margin) > 1.0e-10, margin, 0.0))
    return dict(**summary(score, family), ties=int((score == 0.5).sum()))


def reciprocal(x, truth, outcome, indices):
    u, v = indices
    diff = x.hashes[x.site[u], 2] != x.hashes[x.site[v], 2]
    require((x.fold[x.owner[u]] == x.fold[x.owner[v]]).all(), "cross-fold pair")
    marks = outcome[u] != outcome[v]
    single = (outcome[u] + outcome[v] == 3) & (outcome[u] * outcome[v] == 2)
    d = truth[u] - truth[v]
    rows = np.arange(len(u))
    gap = d[rows, outcome[u]] - d[rows, outcome[v]]
    return {
        name: accuracy(gap[m], x.formula[x.owner[u[m]]])
        for name, m in dict(all=diff, changed=diff & marks, single=diff & single).items()
    }


def compare(y, p, q, base):
    diff = np.log(p) - np.log(q)
    row = np.arange(len(y))
    margin = diff[row, y]
    single = (y == 1) | (y == 2)
    direction = np.where(single, margin - (np.log(p[:, 1] + p[:, 2]) - np.log(q[:, 1] + q[:, 2])), 0.0)
    return dict(
        raw=margin,
        centered=margin - (base * diff).sum(1),
        swapped=diff[row, np.array([0, 2, 1, 3])[y]],
        none=margin * (y == 0),
        active=margin * (y != 0),
        direction=direction,
        collapsed=margin - direction,
    )


def run(x, ids, outcome, indices, chemistry):
    ok = x.rival >= 0
    fold = x.fold[x.owner]
    fold = np.r_[fold, fold[ok]]
    n = len(x.owner)
    key = x.owner[ok]
    changed = x.hashes[x.site[ok], 2] != x.hashes[x.rival[ok], 2]
    no_n, oxygen = chemistry
    oxygenated = (no_n == 0) & (oxygen >= 4)
    exposure = x.mode[ok]
    grps = dict(
        all=np.ones(len(x.rows), bool),
        oxygenated=oxygenated,
        nitrogen=no_n >= 1,
        behind=x.gap < 0,
        ahead=x.gap >= 0,
    )
    grps.update({f"fold{i}": x.fold == i for i in range(1, 5)})
    rows = np.arange(n)
    model = None
    result = {}
    for level, axis in zip(LEVELS, ids, strict=True):
        model, support = predict(axis, x.owner, fold, outcome, model)
        p, q = model[:n], model[n:]
        if level == LEVELS[0]:
            base = p
        loss = -np.log(p[rows, outcome])
        if level == LEVELS[1]:
            endpoint_loss = loss
        utility = compare(outcome[ok], p[ok], q, base[ok])
        can = np.bincount(key, weights=changed, minlength=len(x.rows)) > 0
        report = dict(
            loss=summary(loss, x.family[x.owner]),
            support=dict(
                positive=int((support[:n] > 0).sum()),
                eight=int((support[:n] >= 8).sum()),
                both=int(((support[:n][ok] >= 8) & (support[n:] >= 8) & changed).sum()),
            ),
            reciprocal=reciprocal(x, np.log(p), outcome, indices),
        )
        if level in LEVELS[2:]:
            report["loss_delta"] = summary(loss - endpoint_loss, x.family[x.owner])
        team = {name: np.bincount(key, weights=v, minlength=len(x.rows)) for name, v in utility.items()}
        report["all"] = accuracy(team["raw"], x.family)
        report["changed"] = {name: accuracy(v[can], x.family[can]) for name, v in team.items()}
        slices = {}
        for name, m in grps.items():
            z = m & can
            slices[name] = {k: accuracy(team[k][z], x.family[z]) for k in ("raw", "centered", "swapped")}
        for name, s in dict(
            positive=(exposure % 2) == 0,
            negative=(exposure % 2) == 1,
            supported=(support[:n][ok] >= 8) & (support[n:] >= 8),
        ).items():
            sub = s & changed
            z = np.bincount(key[sub], minlength=len(x.rows)) > 0
            slices[name] = {
                k: accuracy(
                    np.bincount(key[sub], weights=utility[k][sub], minlength=len(x.rows))[z], x.family[z]
                )
                for k in ("raw", "centered", "swapped")
            }
        report["slices"] = slices
        result[level] = report
        print(level, report["loss"], report["changed"]["raw"], report["reciprocal"]["changed"], flush=True)
    return result


def calculate():
    x = load()
    atoms = chemistry(x)
    inputs = list(hierarchy(x))
    pairs = paired(x)
    return dict(
        events=PIN,
        program=digest(__file__),
        pairs=len(pairs[0]),
        reports={name: run(x, inputs, getattr(x, name), pairs, atoms) for name in ("marked", "reliable")},
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        events.archive.publish(ROOT / "score.json", scope, **calculate())
