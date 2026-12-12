"""B4 production-only training statistics for quantitative side-ratio assignment."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import reaction_memory_breadth as breadth
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "aea9f75d86ad7407cd626e283c54337f3279625d51345c6fe3063ae23983f86b"
prior = breadth.prior
events = breadth.events
source = breadth.source


def measurements(x):
    raw = x.raw
    observed = breadth.ratio(
        x.owner,
        x.mode,
        x.split[x.site],
        (raw.owner_offsets, x.carrier, raw.peak_off, raw.mz, raw.intensity, raw.pmz),
    )
    del x.raw, x.carrier
    activation = (observed[:, 0] > 0).astype(int) + 2 * (observed[:, 1] > 0)
    x.same = activation == x.marked
    x.value = (np.log(np.maximum(0.01, observed[:, 0])) - np.log(np.maximum(0.01, observed[:, 1]))).astype(
        float
    )
    x.value[~x.same] = 0
    return int((~x.same).sum())


def cross_moments(cell, owner, fold, marked, ratio, same):
    """Four outcome frequencies and four response sums in all other component folds."""
    _, idx = np.unique(cell, return_inverse=True)
    _, group, n = np.unique(idx * (int(owner.max()) + 1) + owner, return_inverse=True, return_counts=True)
    w = same / n[group]
    codes = idx * 4 + marked
    length = 4 * (int(idx.max()) + 1)

    def gather(weight):
        total = np.bincount(codes, weight, minlength=length).reshape(-1, 4)
        expected = total[idx]
        for k in range(4):
            keep = fold == k
            omitted = np.bincount(codes[keep], weight[keep], minlength=length).reshape(-1, 4)
            expected[keep] -= omitted[idx[keep]]
        return expected

    return np.stack([gather(w), gather(w * ratio)])


def predict(x):
    fold = x.fold[x.owner]
    series = x.series[x.owner]
    idx = np.arange(len(x.owner))
    p = {key: (0.25, 0.0, 0.0) for key in ["all", "blocked"]}
    for r in range(4):
        code = x.mode if not r else source.issue.key(x.mode, x.hashes[x.site, r - 1])
        cell = np.unique(code, return_inverse=True)[1]
        counts = cross_moments(cell, x.owner, fold, x.marked, x.value, x.same)
        same = cross_moments(
            cell * (int(series.max()) + 1) + series, x.owner, fold, x.marked, x.value, x.same
        )
        for name, (n, z) in (("all", counts), ("blocked", counts - same)):
            require(n.min() > -1e-6, "missing homolog")
            freq, mean, conditional = p[name]
            norm = n.sum(1) + 12
            freq = (n + 12 * freq) / norm[:, None]
            mean = (z.sum(1) + 12 * mean) / norm
            conditional = (z[idx, x.marked] + 12 * conditional) / (n[idx, x.marked] + 12)
            p[name] = freq, mean, conditional
    return {
        k: dict(activation=np.log(f[:, 1] + f[:, 3]) - np.log(f[:, 2] + f[:, 3]), intensity=m, conditional=c)
        for k, (f, m, c) in p.items()
    }


def measure(x, indices, predictions, mask, equal):
    u, v = indices
    a, b = u[mask], v[mask]
    f = x.formula[x.owner[a]]
    sign = np.sign(x.value[a] - x.value[b])
    return {
        tag: {
            name: prior.accuracy((y[a] - y[b]) * sign, f)
            for name, y in d.items()
            if name != "conditional" or equal
        }
        for tag, d in predictions.items()
    }


def run(pool):
    proof = read_receipt(events.ROOT / "breadth.json", PIN)
    require(
        proof["deployment_only"]
        and not proof["allow_inference"]
        and not proof["allow_evaluation"]
        and not proof["allow_promotion"]
        and proof["code"] == [digest(breadth.__file__), digest(source.__file__)],
        "changed B4 source",
    )
    x = source.source(pool, enrichment=breadth.enrich)
    mismatch = measurements(x)
    u, v = prior.paired(x)
    changed = (x.hashes[x.site[u], 2] != x.hashes[x.site[v], 2]) & x.same[u] & x.same[v]
    stable = x.marked[u] == x.marked[v]
    large = np.abs(x.value[u] - x.value[v]) >= np.log(2)
    pred = predict(x)
    results = {}
    for role in ("o4", "nitrogen", "nfree"):
        use = x.groups[role][x.owner[u]] & changed & large
        before = proof["reports"]["reciprocal"]["reports"][role]["methods"]["mix"]["ratio"]
        require(use.sum() == before["n"], "different pairs")
        masks = dict(
            different=~stable,
            unchanged=stable,
            both=stable & (x.marked[u] == 3),
            single=stable & (x.marked[u] != 3),
        )
        results[role] = {k: measure(x, (u, v), pred, use & sub, k != "different") for k, sub in masks.items()}
        print(role, results[role]["both"]["all"], flush=True)
    return dict(excluded_mismatch=mismatch, results=results)


if __name__ == "__main__":
    code = digest(__file__)
    with (
        usage.Scope() as scope,
        ThreadPoolExecutor(max_workers=min(3, grant())) as pool,
        threadpool_limits(limits=1),
    ):
        result = run(pool)
    require(code == digest(__file__), "changed intensity program")
    events.archive.publish(
        events.ROOT / "intensity.json",
        scope,
        code=code,
        parent=PIN,
        allow_protected_comparison=False,
        reports=result,
        **source.inputs.POLICY,
    )
