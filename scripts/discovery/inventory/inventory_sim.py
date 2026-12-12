"""Synthetic procurement campaigns with cross-fitted precursor-only posterior odds."""

from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import inventory_model as model
from scripts.discovery.refit_model_data import digest, require

REGIMES = ("pure", "mixed", "omitted", "partial", "chemistry", "popularity", "noisy")
HARMONIC = np.r_[0.0, np.cumsum(1 / np.arange(1.0, 26.0))]


def tie_rr(prices, which, truth, starts):
    other = prices[truth][which]
    better = np.add.reduceat((prices > other).astype(np.int32), starts, axis=0)
    tied = np.add.reduceat((prices == other).astype(np.int32), starts, axis=0)
    require((tied > 0).all(), "missing nominated key")
    return (HARMONIC[np.minimum(25, better + tied)] - HARMONIC[np.minimum(25, better)]) / tied


def shuffled(d, bins, rng):
    order = bins.argsort(kind="stable")
    scramble = np.lexsort((rng.random(len(bins)), bins))
    out = np.empty_like(d)
    out[order] = d[scramble]
    return out


def summary(metrics):
    vals = np.array(metrics)
    return dict(mean=vals.mean(0).tolist(), se=(vals.std(axis=0, ddof=1) / np.sqrt(len(vals))).tolist())


class Campaigns:
    def __init__(self, rng):
        frame, member, self.names = model.inventory()
        self.rng = rng
        self.mass = frame["mono"].to_numpy()
        syn = frame["synonyms"].to_numpy()
        self.bin = syn >= 20
        self.d = model.frequencies(member, self.bin)
        shift = (1.0 + 3.0 * frame["np"].to_numpy()) * (1.0 + 2.0 * (self.mass > 350))
        alt = model.frequencies(member, self.bin, shift)
        pop = self.d * np.where(self.bin, 1.8, 0.2)[:, None]
        self.popular = sum(np.log1p(frame[k].to_numpy()) for k in ("synonyms", "deposits", "literature"))
        self.cdf = [np.cumsum(a, axis=0).T.copy() for a in (self.d, alt, pop)]
        self.background = model.background()
        self.bg_cdf = [(m, d.cumsum()) for m, d in self.background]
        self.instrument = model.Instrument.build(self.mass, self.d, self.background)
        self.fake = shuffled(self.d, 2 * (self.mass // 100) + self.bin, rng)
        self.null = model.Instrument.build(self.mass, self.fake, [])
        group = frame["formula"].rank(method="dense").to_numpy().astype(np.int64) * 2 + self.bin
        self.rows = group.argsort(kind="stable")
        self.off = np.r_[0, np.bincount(group).cumsum()]
        self.group = group

    def run(self, mode, n, primary, secondary):
        rng = self.rng
        mixed = mode in ("mixed", "partial", "noisy")
        omit = primary if mode in ("omitted", "partial") else -1
        choice = rng.random(n) < (0.6 if mixed else 1.0)
        channel = np.where(choice, primary, secondary)
        distribution = self.cdf[1 if mode == "chemistry" else 2 if mode == "popularity" else 0]
        target = np.empty(n, np.int32)
        for j in np.unique(channel):
            ix = channel == j
            target[ix] = np.searchsorted(distribution[j], rng.random(ix.sum()))
        mass = self.mass[target].copy()
        real = np.ones(n, bool)
        if mode == "noisy":
            real = rng.random(n) >= 0.1
            bg = rng.integers(2, size=n)
            for k, (m, cdf) in enumerate(self.bg_cdf):
                z = (~real) & (bg == k)
                mass[z] = m[np.searchsorted(cdf, rng.random(z.sum()))]
        fold = model.split(mass)
        measured = mass * (1 + rng.uniform(-8e-6, 8e-6, n))
        likelihood = self.instrument.likelihood(measured)
        fake = self.null.likelihood(measured)
        simulated = np.column_stack((fake[:, :-1], likelihood[:, -3:]))
        training = np.column_stack((self.null.training[:, :-1], self.instrument.training[:, -3:]))
        pi, static = model.estimate(likelihood, fold, self.instrument.training, omit)
        bogus, _ = model.estimate(simulated, fold, training, omit)
        posterior = pi[fold]
        q = (likelihood * posterior).sum(1)
        fixed = likelihood @ static
        # Score the nominal-mass holdout conditional on being in this fold.
        test = 1 - self.instrument.training[fold]
        ll = np.log(q / fixed * (test @ static) / (test * posterior).sum(1)).mean()
        primary_freq = posterior.mean(0)
        # Ground-truth distribution over inventories, not the identities of the individual samples.
        oracle = np.zeros(len(self.names))
        oracle[primary] = 1 - (0.4 if mixed else 0.0)
        if mixed:
            oracle[secondary] = 0.4
        ideal = oracle.copy()
        if omit >= 0:
            ideal[omit] = 0.0
        dims = self.group[target]
        sizes = self.off[dims + 1] - self.off[dims]
        available = real & (sizes > 1)
        sizes = sizes[available]
        starts = sizes.cumsum() - sizes
        which = np.repeat(np.arange(len(sizes)), sizes)
        rows = self.rows[self.off[dims[available]][which] + np.arange(sizes.sum()) - starts[which]]
        truth = np.flatnonzero(rows == target[available][which])
        require(len(truth) == len(starts) > 0, "invalid same-formula contest")
        d = self.d[rows]
        source = d.copy()
        if omit >= 0:
            source[:, omit] = 0
        inferred = (d * posterior[available, :-3][which]).sum(1)
        permuted = (self.fake[rows] * bogus[fold[available][which], :-3]).sum(1)
        prices = np.column_stack(
            [
                np.zeros(len(rows)),
                self.popular[rows],
                d @ static[:-3],
                inferred,
                permuted,
                d @ ideal,
                d @ oracle,
                source,
            ]
        )
        rr = tie_rr(prices, which, truth, starts).mean(0)
        return np.r_[
            float(np.argmax(primary_freq) == primary),
            primary_freq[primary],
            primary_freq[-3:].sum(),
            ll,
            available.mean(),
            np.mean(source[truth].sum(1) == 0),
            rr,
        ]


def main(scope):
    sim = Campaigns(np.random.default_rng(73097))
    diag = model.identify(sim.mass, sim.d)
    print("matrix", diag, usage.process(), flush=True)
    results = {}
    k = len(sim.names)
    start = perf_counter()
    for mode in REGIMES:
        for n in (132, 400):
            raw = []
            for rep in range(8):
                for j in range(k):
                    raw.append(sim.run(mode, n, j, (j + 1 + rep) % k))
                    if mode == "pure" and n == 132 and len(raw) == 1:
                        print("first", perf_counter() - start, usage.process(), flush=True)
            block = np.stack(raw).reshape(8, k, -1)
            avg = block.mean((0, 1))
            fixed = int(np.argmax(np.r_[avg[6:9], avg[13:]]))
            best = fixed + 6 if fixed < 3 else fixed + 10
            delta = block[:, :, 9] - block[:, :, best]
            info = dict(
                raw=block.tolist(),
                overall=avg.tolist(),
                strongest=best,
                advantage=float(delta.mean()),
                source_se=float(delta.mean(0).std(ddof=1) / np.sqrt(k)),
                campaign_se=float(delta.mean(1).std(ddof=1) / np.sqrt(8)),
            )
            results[f"{mode}_{n}"] = info
            print(
                mode,
                n,
                avg[:13].round(4),
                best,
                round(info["advantage"], 4),
                perf_counter() - start,
                flush=True,
            )
    model.build.prior.io.publish(
        model.ROOT / "simulation.json",
        scope,
        program=digest(__file__),
        model=digest(model.__file__),
        parent=model.PIN,
        names=sim.names,
        diag=diag,
        results=results,
        fields=[
            "dominant",
            "weight",
            "sink",
            "log_improvement",
            "contested",
            "missing",
            "ties",
            "popularity",
            "static",
            "crossfit",
            "shuffled",
            "allowed_oracle",
            "full_oracle",
            *sim.names,
        ],
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        main(scope)
