"""Verify matched interventions directly from individual alternatives, independently of the rank kernel."""

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import catalogue_replay
from scripts.discovery import challenge_grade as grade
from scripts.discovery import isomer_exchange as exchange
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import require

FIT = "1b260aa505b0630f218e01bdbcb45473cba10c54a0bbe124fab16e75beb0fe6a"
ISSUE = "cf9d87eb2f8a6cc5aa8b97713b2b6331f2748d22aed6e317b2b2e5a661910d2c"
REFERENCE = "138cfb968b4b0a8c81efad0b43373eab776f394aa2980e1fa96436f577a97f28"


def endpoint(row, target, peer):
    """Highest other competitor excluding the true structure and the matched peer."""
    require(0 <= target < len(row) and 0 <= peer < len(row) and target != peer, "bad identities")
    x, y = sorted((target, peer))
    third = max(float(v.max(initial=-np.inf)) for v in (row[:x], row[x + 1 : y], row[y + 1 :]))
    truth, rival = float(row[target]), float(row[peer])
    tol = metric.TIE_RTOL * max(1.0, abs(truth))
    return truth - rival, max(third, rival) - truth < -tol, third - truth > tol


def measure(c, prices, a, b):
    def read(i, j):
        g = c.bank.group[i]
        require(g == c.bank.group[j], "different formulas")
        start = c.bank.off[g]
        lo, hi = c.layout.scores[i : i + 2]
        return endpoint(prices[lo:hi], c.answers[i] - start, c.answers[j] - start)

    u, x, d = np.array([read(i, j) for i, j in zip(a, b, strict=True)]).T
    v, y, e = np.array([read(j, i) for i, j in zip(a, b, strict=True)]).T
    both = (u > 0) & (v > 0)
    full = (x * y) > 0
    blocked = both & ~full
    require((~full | both).all(), "impossible assignment")
    state = np.select([full, both, u > -v, u == -v], [4, 3, 2, 1], default=0)
    values = dict(
        assigned=float((u > -v).sum() + 0.5 * (u == -v).sum()),
        both=int(both.sum()),
        same=int(((u < 0) & (v > 0) | (v < 0) & (u > 0)).sum()),
        positive_same=int(((u > -v) & ((u < 0) | (v < 0))).sum()),
        directional=0.5 * float((u > 0).sum() + (v > 0).sum()),
        full_both=int(full.sum()),
        blocked=int(blocked.sum()),
    )
    return state, values, int((blocked & (d + e > 0)).sum())


def verify(c, arms, rows, report):
    obs, _ = exchange.measurements(c.bank.owners)
    roster, _ = exchange.roster(c, obs)
    selected = (roster.similarity >= 0.65) & roster.matched
    a, b = roster.a[selected], roster.b[selected]
    require(len(a) == 169, "unexpected matched roster")
    summary = report["exchange"]["cells"]["close_complete"]
    detail = report["exchange"]["stages"]["close_complete"]
    results = {}
    for k, (arm, prices) in enumerate(zip(arms, rows, strict=True)):
        state, counts, strict = measure(c, prices, a, b)
        old = {**summary["scores"][arm], **detail["scores"][arm]}
        require(
            all(abs(old[key] * len(a) - n) < 1e-9 for key, n in counts.items()), "changed matched outcomes"
        )
        if k == 0:
            control = state
        else:
            expected = detail["transitions"]["changes"][arm]["count"]
            got = np.bincount(control * 5 + state, minlength=25).reshape(5, 5)
            require(np.array_equal(got, expected), "changed matched attribution")
        results[arm] = {**counts, "third_strict": strict}
    return results


def main():
    from scripts.discovery import challenge_issue

    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = lab.prior.entry(challenge_issue.ROOT / "grade/grade.json", REFERENCE)
        rows, _ = grade.scores(ISSUE, FIT)
        c = catalogue_replay.prepare(lab.judge.CONTROL)
        result = verify(c, grade.ARMS, rows, report)
    print(result, usage.process(), scope.report())


if __name__ == "__main__":
    main()
