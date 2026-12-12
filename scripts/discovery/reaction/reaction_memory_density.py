"""Issue strict conditional log-amplitude contrasts at shared directed K1 partitions."""

import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from numba import njit
from scipy.special import ndtr, softmax
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import reaction_memory_issue as issue
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

NAME = "reaction_density"
CHALLENGE_CONTROLS = ("both", "reflect", "histogram", "centered", "cumulative", "summed")
ARMS = issue.contest.names(sys.modules[__name__])
events = issue.events
ROOT = issue.ROOT
ACTIVATION = "2458350a2a1010e29925792c39aa230dd1150fbc1825c8644487e8c12adcacb2"
END = np.log(100.0)
BINS = 8


@njit(cache=True)
def amplitudes(row, mode, mass, measurements):
    owner_offsets, adduct, off, mz, power, pmz = measurements
    result = np.zeros((len(row), 2), np.float32)
    for i in range(len(row)):
        negative = (mode[i] & 1) != 0
        z = -1 if negative else 1
        for s in range(owner_offsets[row[i]], owner_offsets[row[i] + 1]):
            if off[s + 1] - off[s] < 4 or adduct[s] != (19 if negative else 6):
                continue
            p = pmz[s]
            tol = max(0.003, p * 1.0e-5)
            if abs(p - mass[i, 0] - mass[i, 1] - z * events.PROTON) > tol:
                continue
            for j in range(off[s], off[s + 1]):
                if power[j] < 0.01:
                    continue
                for side in range(2):
                    d = mz[j] - mass[i, side] - z * events.PROTON
                    shift = round(d / events.H)
                    if (
                        -3 <= shift <= 3
                        and max(
                            abs(d - shift * events.H), abs(p - mz[j] - mass[i, 1 - side] + shift * events.H)
                        )
                        <= tol
                    ):
                        result[i, side] = max(result[i, side], power[j])
    return result


def measure(raw, row, mode, mass, outcome):
    peaks = (raw.owner_offsets, raw.adduct, raw.peak_off, raw.mz, raw.intensity, raw.pmz)
    y = amplitudes(row, mode, mass, peaks)
    require(np.isfinite(y).all() and (y <= 1.0001).all(), "unscaled peaks")
    observed = (y[:, 0] > 0).astype(np.uint8) + 2 * (y[:, 1] > 0)
    valid = observed == outcome
    val = np.log(np.clip(y.astype(float), 0.01, 1.0) * 100.0)
    value = np.where(outcome == 3, val[:, 0] - val[:, 1], val.sum(1))
    return value, valid


def target(x):
    rows = x.outcome != 0
    return SimpleNamespace(**{k: v[rows] for k, v in vars(x).items()})


def axis(z, level):
    group = z.mode + np.uint8(32) * z.outcome
    return group if not level else issue.key(group, z.hashes[:, level - 1])


def interval(outcome):
    return np.where(outcome == 3, -END, 0.0)


def category(y, value):
    low = interval(y)
    return np.clip(((value - low) * BINS / (END - low)).astype(np.int32), 0, BINS - 1)


def train():
    x = issue.prior.load()
    raw = events.physical.load("fit")
    require(np.array_equal(raw.owners[x.rows], x.owners), "wrong FIT measurements")
    keep = x.marked != 0
    owner = x.owner[keep]
    z = SimpleNamespace(
        mode=x.mode[keep], mass=x.split[x.site[keep]], hashes=x.hashes[x.site[keep]], outcome=x.marked[keep]
    )
    value, valid = measure(raw, x.rows[owner], z.mode, z.mass, z.outcome)
    del raw, x
    require(valid.mean() > 0.999, "direction errors")
    index = category(z.outcome, value)
    levels = []
    for r in range(4):
        key = axis(z, r)
        keys, inverse = np.unique(key[valid], return_inverse=True)
        if r:
            source = np.stack(
                (z.hashes[valid, r - 1], (z.mode[valid] + 32 * z.outcome[valid]).astype(np.uint64)), axis=1
            )
            require(len(np.unique(source, axis=0)) == len(keys), "context collision")
        _, grp, n = np.unique(
            inverse.astype(np.int64) * 61952 + owner[valid], return_inverse=True, return_counts=True
        )
        weight = 1.0 / n[grp]
        bins = np.bincount(inverse * BINS + index[valid], weight, minlength=len(keys) * BINS).reshape(
            -1, BINS
        )
        first = np.bincount(inverse, weight * value[valid])
        second = np.bincount(inverse, weight * value[valid] ** 2)
        levels.append((keys, np.column_stack((first, second, bins))))
    return levels, dict(events=len(owner), excluded=int((~valid).sum()), keys=[len(a) for a, _ in levels])


def moments(z, levels):
    lo = interval(z.outcome)
    par = np.empty((len(lo), 2 + BINS))
    par[:, 0] = 0.5 * (lo + END)
    par[:, 1] = (lo**2 + lo * END + END**2) / 3.0
    par[:, 2:] = 1.0 / BINS
    for r, (keys, data) in enumerate(levels):
        ids = axis(z, r)
        address = np.minimum(np.searchsorted(keys, ids), len(keys) - 1)
        values = data[address]
        values[keys[address] != ids] = 0.0
        n = values[:, 2:].sum(1)
        par = (values + 12 * par) / (n[:, None] + 12)
        yield par, n


def law(theta, lo):
    """Return quadratic coefficients of the normalized log density."""
    mean = theta[:, 0]
    sigma = np.sqrt(np.maximum(0.35**2, theta[:, 1] - mean**2))
    norm = ndtr((END - mean) / sigma) - ndtr((lo - mean) / sigma)
    a = -0.5 / sigma**2
    return np.column_stack((a, -2 * a * mean, a * mean**2 - np.log(np.sqrt(2 * np.pi) * sigma * norm)))


def at(model, x):
    return (model[:, 0] * x + model[:, 1]) * x + model[:, 2]


def expected_prior(base, diff, lo):
    denominator = np.zeros(len(lo))
    numerator = np.zeros(len(lo))
    for k in range(16):
        x = lo + (END - lo) * (k + 0.5) / 16
        weight = np.exp(at(base, x))
        numerator += at(diff, x) * weight
        denominator += weight
    return numerator / denominator


@njit(cache=True)
def contrast(offset, slot, mass, mode, outcome, columns, probability, uniform):
    result = np.zeros((13, *probability.shape))
    w = probability.shape[1]
    n = 0
    for i in range(len(probability)):
        for a in range(offset[i], offset[i + 1]):
            k = slot[a] % w
            result[3, i, k] += columns[a, 2]
            for b in range(a + 1, offset[i + 1]):
                j = slot[b] % w
                if (
                    j == k
                    or mode[a] != mode[b]
                    or outcome[a] != outcome[b]
                    or abs(mass[a, 0] - mass[b, 0]) > 0.0002
                    or abs(mass[a, 1] - mass[b, 1]) > 0.0002
                ):
                    continue
                n += 1
                for arm in range(11):
                    if arm == 3:
                        continue
                    p = uniform if arm == 4 or arm == 6 else probability
                    delta = columns[a, arm] - columns[b, arm]
                    result[arm, i, k] += p[i, j] * delta
                    result[arm, i, j] -= p[i, k] * delta
    return result, n


def price(raw, rows, pos, anchor, data, levels, activation):
    z = target(data)
    value, good = measure(raw, rows[z.slot // pos.shape[1]], z.mode, z.mass, z.outcome)
    require(not len(good) or good.mean() > 0.999, "peak assignment mismatch")
    z = SimpleNamespace(**{k: v[good] for k, v in vars(z).items()})
    value = value[good]
    lo = interval(z.outcome)
    (base, _), (end, _), _, (final, support) = moments(z, levels)
    base_law = law(base, lo)
    diff = law(final, lo) - base_law
    raw_price = at(diff, value)
    null = expected_prior(base_law, diff, lo)
    endpoint = at(law(end, lo) - base_law, value)
    reflect = at(diff, END + lo - value)
    j = category(z.outcome, value) + 2
    idx = np.arange(len(j))
    histogram = np.log(final[idx, j] / base[idx, j])
    both = raw_price * (z.outcome == 3)
    centered = raw_price - null
    columns = np.column_stack(
        (
            null,
            endpoint,
            raw_price,
            raw_price,
            raw_price,
            raw_price - both,
            centered,
            both,
            reflect,
            histogram,
            centered,
        )
    )
    require(
        ARMS
        == (
            "graph",
            "global",
            "joint",
            "independent",
            "uniform",
            "isolated",
            "blind",
            "both",
            "reflect",
            "histogram",
            "centered",
            "cumulative",
            "summed",
        ),
        "arm order",
    )
    live = pos >= 0
    prob = np.where(live, softmax(np.where(live, anchor, -1e30), axis=1), 0.0)
    uniform = live / np.maximum(1, live.sum(1, keepdims=True))
    offset = np.r_[0, np.bincount(z.slot // pos.shape[1], minlength=len(pos)).cumsum()]
    tape, n = contrast(offset, z.slot, z.mass, z.mode, z.outcome, columns, prob, uniform)
    tape[11] = tape[2] + activation[2]
    tape[12] = tape[3] + activation[3]
    require(
        np.allclose(tape[2], tape[5] + tape[7])
        and (np.abs((tape[2] * prob).sum(1)) < 1.0e-9).all()
        and not tape[:, ~live].any()
        and np.isfinite(tape).all(),
        "invalid prices",
    )

    def total(v):
        return np.bincount(z.slot, v, minlength=pos.size).reshape(pos.shape)

    fields = np.stack(
        [
            total(None),
            total(z.outcome == 3),
            total(support > 0),
            total(null),
            total(histogram),
            total(reflect),
            total(at(base_law, value)),
            total(raw_price),
        ]
    )
    require(np.allclose(fields[-1], tape[3]), "bad accumulation")
    return (
        tape,
        fields,
        dict(
            sites=len(value),
            pairs=n,
            excluded=int((~good).sum()),
            active=int((np.ptp(tape[2], axis=1) > 1.0e-8).sum()),
        ),
    )


def contract():
    return dict(
        events=issue.prior.PIN,
        products=ACTIVATION,
        model=digest(__file__),
        axis=issue.contract(),
        names=list(ARMS),
    )


def run(pool):
    proof = read_receipt(ROOT / "challenge.json", ACTIVATION)
    require(
        proof["binding"] == issue.contract()
        and not proof["allow_evaluation"]
        and not proof["allow_promotion"],
        "untrusted contest",
    )
    old = vars(events.archive.load(ROOT / "challenge.npz", proof["payload"]))
    tables, census = train()
    print(census, usage.process(), flush=True)
    outputs = {}
    panels = {}
    for role, rows, pos, anchor, raw, geometry in issue.axes(pool):
        identity = issue.contest.panel_identity(pos, anchor)
        require(identity == proof["panels"][role]["identity"], "axis change")
        data = issue.observations(rows, raw, geometry)
        tape, fields, stats = price(raw, rows, pos, anchor, data, tables, old[role])
        outputs[role] = tape
        outputs[role + "_detail"] = fields
        panels[role] = dict(identity=identity, **stats)
        print(role, stats, usage.process(), flush=True)
        del raw, geometry, data
    require(set(panels) == set(old), "missing panels")
    return outputs, panels, census


if __name__ == "__main__":
    binding = contract()
    with (
        usage.Scope() as scope,
        ThreadPoolExecutor(max_workers=min(3, grant())) as pool,
        threadpool_limits(limits=1),
    ):
        outputs, panels, census = run(pool)
        require(binding == contract(), "changed issuer")
        payload = events.archive.save(ROOT / "density.npz", **outputs)
    events.archive.publish(
        ROOT / "density.json",
        scope,
        binding=binding,
        payload=payload,
        panels=panels,
        training=census,
        allow_evaluation=False,
        allow_promotion=False,
    )
