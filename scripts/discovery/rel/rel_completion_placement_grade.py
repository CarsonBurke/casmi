"""Grade only complete held FIT prices. All legal sites, with ties integrated by symmetry."""

import numpy as np

from casmi import usage
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_placement_issue as issue
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

PROFILE = "22a0007253f34dfcce0b0e31f1f57d9f07d1425ce7720f6e577fac4c640418c4"
REST = "38f20ac81b792ffff6d9afa6a16c570f75ca059850d956c20f996336e23aa587"
ARMS = issue.law.ARMS
PAIR = ARMS.index("paired")
K = (1, 4, 8, 16, 32)
METRICS = ("first", "rr", "nll", "true_mass", "brier", "top", "calibration", "at4", "at8", "at16", "at32")
COMPARISONS = (
    *((name, "native") for name in ARMS[1:]),
    ("joint", "inverse"),
    ("one", "joint"),
    ("paired", "one"),
    ("paired", "joint"),
    ("competition", "paired"),
    ("away", "paired"),
    ("synthetic", "paired"),
)


def receipts():
    profile = issue.read("profile", PROFILE)
    rest = issue.read("remaining", REST)
    require(
        rest["previous"] == PROFILE
        and sorted(profile["issues"]) == ["0"]
        and sorted(rest["issues"]) == list("1234567"),
        "incomplete held predictions",
    )
    return [profile] + [rest] * 7


def roster(tape, index):
    d = tape[index]["issues"][str(index)]
    require(d["fit"] == index ^ 1 and d["predict"] == index, "crossed trial")
    out = issue.output(tape[index], index)
    x = issue.raw.load(issue.DATA, index, "x")
    score = out["scores"]
    require(
        score.shape == (x["counts"].sum(), len(ARMS))
        and np.array_equal(score[:, 0], x["features"][:, 0])
        and np.isfinite(score).all(),
        "changed positions",
    )
    del x["features"]
    y = issue.raw.load(issue.DATA, index, "y")
    require((y["target"] >= 0).all() and (y["target"] < x["counts"]).all(), "unverified coverage")
    return dict(**x, **y), score


def ranks(above, ties):
    """Mean RR@25 and recall@K under a uniform shuffle of exact ties."""
    h = np.r_[0.0, (1.0 / np.arange(1, 26)).cumsum()]
    rr = (h[np.minimum(25, above + ties)] - h[np.minimum(25, above)]) / ties
    hits = [np.clip(k - above, 0, ties) / ties for k in K]
    return rr, hits


def retention(values, row, ptr, target, level=0.9):
    """Smallest prefix attaining level, expanded to include ties at the boundary."""
    order = np.lexsort((-values, row))
    sorted_p = values[order]
    cdf = np.cumsum(sorted_p)
    before = cdf[ptr[1:] - 1] - 1
    cutoff = sorted_p[np.searchsorted(cdf, level + before)]
    keep = values >= cutoff[row]
    widths = np.add.reduceat(keep.astype(np.int32), ptr[:-1])
    mass = np.add.reduceat(keep * values, ptr[:-1])
    return np.stack((widths, mass, keep[target]), 1)


def measure(d, z):
    n = d["counts"]
    row = np.repeat(np.arange(len(n)), n)
    ptr = np.r_[0, n.cumsum()]
    head = ptr[:-1]
    answer = head + d["target"]
    target = z[answer]
    ahead, tied = z > target[row], z == target[row]
    sig = d["single"]
    same = sig == sig[answer][row]
    ntie = np.add.reduceat(same.astype(np.int32), head)

    def rank(filter_rows):
        def count(v):
            arr = v if filter_rows is None else v & filter_rows[:, None]
            return np.add.reduceat(arr, head, axis=0, dtype=np.int32)

        return ranks(count(ahead), count(tied))

    rr, (first, *hits) = rank(None)
    equal, recall = rank(same)
    mass = z.astype(float)
    peak = np.maximum.reduceat(mass, head, axis=0)
    mass -= peak[row]
    np.exp(mass, out=mass)
    partition = np.add.reduceat(mass, head, axis=0)
    mass /= partition[row]
    nll = peak - target + np.log(partition)
    p = mass[answer]
    brier = 1 - 2 * p + np.add.reduceat(mass * mass, head, axis=0)
    top = 1 / partition
    scores = np.stack((first, rr, nll, p, brier, top, top - first, *hits), 2)
    return dict(
        measurements=scores,
        n_equal=ntie,
        equal=np.stack((recall[0], equal), 2),
        p90=retention(mass[:, PAIR], row, ptr, answer),
    )


def collect():
    tape = receipts()
    per = []
    for i in range(len(tape)):
        d, z = roster(tape, i)
        summary = measure(d, z)
        del d["single"]
        per.append(dict(**d, **summary))
    return {k: np.concatenate([r[k] for r in per]) for k in per[0]}


def intervals(x, families, names):
    pairs = np.asarray([(ARMS.index(a), ARMS.index(b)) for a, b in COMPARISONS])
    delta = x[:, pairs[:, 0]] - x[:, pairs[:, 1]]
    dims = delta.shape[1:]
    _, ci = round_grade.intervals(families, delta.reshape(len(x), -1, 1), draws=4096)
    ci = ci.reshape((*dims, 2))
    return {f"{a}-{b}": dict(zip(names, ci[i].tolist(), strict=True)) for i, (a, b) in enumerate(COMPARISONS)}


def summary(d, select, equal=False, infer=False):
    x = d["equal" if equal else "measurements"][select]
    names = METRICS[: x.shape[2]]
    ix, first, groups, counts = np.unique(
        d["owner"][select], return_index=True, return_inverse=True, return_counts=True
    )
    fam = d["family"][select][first]
    w = 1 / counts[groups]
    avg = np.zeros((len(ix), *x.shape[1:]))
    np.add.at(avg, groups, x * w[:, None, None])
    best = np.zeros((len(ix), x.shape[1]))
    np.maximum.at(best, groups, x[:, :, 1])
    result = dict(
        owners=len(ix),
        families=len(np.unique(fam)),
        contexts=len(groups),
        length=float(w @ d["n_equal" if equal else "counts"][select] / len(ix)),
        means={
            arm: dict(zip(names, v.tolist(), strict=True)) for arm, v in zip(ARMS, avg.mean(0), strict=True)
        },
        oracle_rr=dict(zip(ARMS, best.mean(0).tolist(), strict=True)),
    )
    if infer:
        result["intervals"] = intervals(avg, fam, names)
    if not equal:
        result["paired_p90"] = (w @ d["p90"][select] / len(ix)).tolist()
        buckets = np.minimum(9, (x[:, PAIR, 5] * 10).astype(int))
        weight = np.bincount(buckets, weights=w, minlength=10)
        empirical = np.bincount(buckets, weights=w * x[:, PAIR, 0], minlength=10)
        tiny = np.maximum(weight, 1e-12)
        model = np.bincount(buckets, weights=w * x[:, PAIR, 5], minlength=10)
        result["reliability"] = np.stack((weight, model / tiny, empirical / tiny), 1).tolist()
        result["ece"] = float(np.abs(empirical - model).sum() / len(ix))
    return result


def grade(d):
    exchange = d["rule"] < 0
    cohorts = {
        "exchange": exchange,
        "public": ~exchange & ~d["extra"],
        "broad": ~exchange & d["broad"],
    }
    result = {}
    for typ, scope in cohorts.items():
        for status, authorized in (("omitted", d["indexed"]), ("natural", ~d["indexed"])):
            name = f"{typ}-{status}"
            eligible = scope & authorized
            nontrivial = eligible & (d["counts"] > 1)
            result[name] = out = {}
            for label, mask in (
                ("all", eligible),
                ("primary", nontrivial),
                ("unseen", nontrivial & d["unseen"]),
                ("equal", nontrivial & (d["n_equal"] > 1)),
            ):
                if not mask.any():
                    continue
                infer = label in ("primary", "equal") and len(np.unique(d["family"][mask])) >= 15
                out[label] = summary(d, mask, label == "equal", infer)
            means = out["primary"]["means"]
            print(
                name,
                out["primary"]["owners"],
                [round(means[a]["rr"], 5) for a in ARMS],
                [round(means["paired"][v], 5) for v in ("nll", "true_mass", "top", "first")],
                flush=True,
            )
    return result


if __name__ == "__main__":
    path = issue.ROOT / "grade.json"
    require(not path.exists(), "already graded")
    with usage.Scope() as scope:
        result = grade(collect())
    doc = dict(
        profile=PROFILE,
        remaining=REST,
        code=grammar.digest(__file__),
        intervals=grammar.digest(round_grade.__file__),
        cells=result,
        usage=usage.process(),
        scope=scope.report(),
    )
    grammar.stamp(path, doc)
    print(doc["usage"], doc["scope"])
