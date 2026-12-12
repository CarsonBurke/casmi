"""B4 training only. Activation probability of the side actually observed."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import reaction_memory_intensity as intensity
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "81a84c7e83448a1d31b69e7a3dbacb7f942c5654916a93a90f0cba5d0055daec"
prior = intensity.prior
events = intensity.events
source = intensity.source


def strength(x):
    fold = x.fold[x.owner]
    idx = np.arange(len(x.owner))
    freq, conditional = 0.25, 0.0
    for r in range(4):
        code = x.mode if not r else source.issue.key(x.mode, x.hashes[x.site, r - 1])
        n, z = intensity.cross_moments(code, x.owner, fold, x.marked, x.value, x.same)
        freq = (n + 12 * freq) / (n.sum(1) + 12)[:, None]
        conditional = (z[idx, x.marked] + 12 * conditional) / (n[idx, x.marked] + 12)
    sign = np.where(x.marked == 1, 1.0, -1.0)
    return dict(
        conditional=conditional,
        side=sign * (freq[idx, x.marked] + freq[:, 3]),
        exact=sign * freq[idx, x.marked],
        total=sign * (1 - freq[:, 0]),
    )


def run(pool):
    doc = read_receipt(events.ROOT / "intensity.json", PIN)
    require(
        doc["code"] == digest(intensity.__file__)
        and doc["deployment_only"]
        and not doc["allow_inference"]
        and not doc["allow_evaluation"]
        and not doc["allow_promotion"],
        "changed authority",
    )
    x = source.source(pool, enrichment=intensity.breadth.enrich)
    require(intensity.measurements(x) == 0, "inconsistent activation")
    u, v = prior.paired(x)
    keep = (x.hashes[x.site[u], 2] != x.hashes[x.site[v], 2]) & x.groups["nitrogen"][x.owner[u]]
    keep &= (
        (x.marked[u] == x.marked[v])
        & np.isin(x.marked[u], [1, 2])
        & (np.abs(x.value[u] - x.value[v]) >= np.log(2))
    )
    u, v = u[keep], v[keep]
    f = x.formula[x.owner[u]]
    signs = np.sign(x.value[u] - x.value[v])
    scores = {}
    for key, y in strength(x).items():
        d = (y[u] - y[v]) * signs
        scores[key] = 0.5 + 0.5 * np.sign(np.where(np.abs(d) > 1e-10, d, 0.0))
    results = {k: prior.summary(value, f) for k, value in scores.items()}
    before = doc["reports"]["results"]["nitrogen"]["single"]["all"]["conditional"]
    require(all(before[k] == v for k, v in results["conditional"].items()), "unreproduced")
    results.update(
        {
            "effect_" + k: prior.summary(scores["conditional"] - v, f)
            for k, v in scores.items()
            if k != "conditional"
        }
    )
    print(results, flush=True)
    return results


if __name__ == "__main__":
    code = digest(__file__)
    with (
        usage.Scope() as scope,
        ThreadPoolExecutor(max_workers=min(3, grant())) as pool,
        threadpool_limits(limits=1),
    ):
        result = run(pool)
    require(code == digest(__file__), "changed control program")
    events.archive.publish(
        events.ROOT / "side.json",
        scope,
        code=code,
        parent=PIN,
        allow_protected_comparison=False,
        reports=result,
        **source.inputs.POLICY,
    )
