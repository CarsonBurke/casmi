"""Exact RR frontier for an H price penalty, conditional on the correct formula."""

from dataclasses import dataclass

import numpy as np

from casmi import usage
from scripts.discovery import rival_mask_store as store
from scripts.discovery import rival_mask_verify as proof
from scripts.discovery.refit_model_data import digest, require


@dataclass(frozen=True)
class Table:
    live: np.ndarray
    db: np.ndarray
    same: np.ndarray
    threshold: np.ndarray
    cross: np.ndarray

    def rank(self, penalty):
        wins = self.threshold > np.broadcast_to(penalty, self.live.shape)[:, None]
        loss = (self.cross & (wins == self.db[:, None])).sum(1)
        return np.where(self.live, self.same + loss, 0)

    def events(self):
        i, j = np.nonzero(self.cross)
        value = self.threshold[i, j]
        before = np.where(self.db[i], self.same[i] + self.cross.sum(1)[i] - j, self.same[i] + j)
        after = before + np.where(self.db[i], -1, 1)
        return i, value, 1 / after - 1 / before


def prepare(b, k):
    t = b.target(k)
    v = b.view(k)
    i = np.arange(len(t))
    at = np.minimum(t, 22)
    live = t < 23
    db = t < 15
    valid = v.valid & live[:, None] & (v.groups == v.groups[i, at, None])
    delta = v.native.astype(np.float64) - v.native[i, at, None]
    order = (delta > 0) | ((delta == 0) & (np.arange(23) < t[:, None]))
    same = 1 + (valid & order & (db[:, None] == v.listed)).sum(1)
    cross = valid & (db[:, None] != v.listed)
    prices = np.sort(np.where(cross, np.where(db[:, None], delta, -delta), np.inf), axis=1)
    return Table(live, db, same, prices, np.isfinite(prices))


def rr(rank):
    return (rank > 0) / np.maximum(rank, 1)


def optimal(value, delta):
    ix = np.argsort(value)
    scores = delta[ix].cumsum()
    edge = np.r_[value[ix[1:]] != value[ix[:-1]], True]
    best = np.where(edge, scores, -np.inf).argmax()
    return float(value[ix[best]]) if scores[best] > 0 else -1e6


def response(b, events, p):
    i, v, c = events
    delta = c[0] * (1 - p) + c[1] * p
    fit = {}
    penalty = np.zeros(len(b.owners), np.float64)
    for fold in range(1, 5):
        use = (b.folds[i] == fold) & ~b.held[i] & (delta != 0)
        penalty[b.folds == fold] = fit[fold] = optimal(v[use], delta[use])
    return fit, penalty


def summary(a, b, penalty):
    result = {}
    for table, mode in ((a, "intact"), (b, "withdrawn")):
        rank = table.rank(penalty)
        result[mode] = (rr(rank), rank)
    return result


def interval(x, family):
    _, j = np.unique(family, return_inverse=True)
    d = np.bincount(j, x - x.mean()) / len(x)
    generator = np.random.default_rng(41700)
    sample = np.concatenate(
        [(generator.integers(0, 2, (128, len(d)), dtype=np.int8) * 2 - 1) @ d for _ in range(64)]
    )
    return np.quantile(sample + x.mean(), [0.025, 0.975]).tolist()


def run(scope):
    b = store.load(proof.PIN)
    live = b.original < 15
    a = prepare(b, 0)
    w = prepare(b, np.where(live, b.original + 1, 0))
    i, v, c = a.events()
    j, z, f = w.events()
    events = (np.r_[i, j], np.r_[v, z], (np.r_[c, np.zeros_like(f)], np.r_[np.zeros_like(c), f]))
    raw = summary(a, w, 0.0)
    last = summary(a, w, 1e6)
    lost = live & (last["intact"][1] == 1) & (raw["intact"][1] != 1)
    print("intact DB firsts lost", lost.sum(), flush=True)
    results = {}

    def mix(x, p):
        return x["intact"][0] * (1 - p) + x["withdrawn"][0] * p

    for p in (0.0625, 0.2, 0.5):
        fit, penalty = response(b, events, p)
        paid = summary(a, w, penalty)

        def describe(rows, p=p, fit=fit, paid=paid):
            r = mix(raw, p)[rows]
            adjusted = mix(paid, p)[rows]
            ceiling = np.where(a.live, 1 / a.same, 0) * (1 - p) + np.where(w.live, 1 / w.same, 0) * p
            db = (live / a.same) * (1 - p)
            return dict(
                n=int(rows.sum()),
                raw=float(r.mean()),
                adjusted=float(adjusted.mean()),
                db=float(db[rows].mean()),
                last=float(mix(last, p)[rows].mean()),
                ceiling=float(ceiling[rows].mean()),
                interval=interval(adjusted - r, b.family[rows]),
            )

        cells = {}
        for name, mode, mask in (
            ("listed", "intact", live),
            ("removed", "withdrawn", live),
            ("naturally_missing", "intact", ~b.indexed),
            ("miss", "intact", ~live & b.indexed),
        ):
            for tag, ids in (("all", mask), ("held", mask & b.held)):
                stat = {}
                for arm, data in (("raw", raw), ("adjusted", paid), ("last", last)):
                    grade, rank = data[mode]
                    available = ids & (rank > 0)
                    stat[arm] = dict(
                        n=int(ids.sum()),
                        payable=int(available.sum()),
                        first=int((rank[ids] == 1).sum()),
                        rr=float(grade[ids].mean()),
                        conditional=float(grade[available].mean()),
                    )
                cells[name + "_" + tag] = stat
        result = dict(fit=fit, held=describe(b.held), cells=cells)
        results[str(p)] = result
        print(p, fit, result["held"], cells["removed_held"], flush=True)
    require(lost.sum() > 0, "unpriced conflict")
    store.blind.io.publish(
        store.ROOT / "frontier.json",
        scope,
        release=proof.PIN,
        program=digest(__file__),
        results=results,
        lost=int(lost.sum()),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
