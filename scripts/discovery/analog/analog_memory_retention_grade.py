"""Post-grade decomposition on the already exposed 39334 prices. Aggregate output only."""

from __future__ import annotations

import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_retention as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

GRADE = "5d8c9a4cebf6b8c490d5e8575c21315dbdba357a6b0a474f1db3acf4c33bc363"
PINS = dict(
    history="bb649cea5b8c47a004c86249630c839dc1cece826696dfafc99759d727a1d171",
    prospective="b834f2521b450e360424dba41c940011443b6cbf4f64ac40ce8734191cefd02e",
)
NAMES = (*issue.kernel.NAMES, "correction", "prior")


def confidence(family, delta):
    if len(np.unique(family)) < 2:
        return {}
    _, shared = round_grade.intervals(family, delta[:, :, None])
    return dict(zip(NAMES, shared[:, 0].tolist(), strict=True))


def compare(bits, truth, alternative):
    own, other = bits[truth], bits[alternative]
    distinctive = np.bitwise_count(own & ~other).sum(2)
    opposite = np.bitwise_count(other & ~own).sum(2)
    return {
        k: dict(
            either=int(((a > 0) | (b > 0)).sum()),
            truth=int((a > 0).sum()),
            rival=int((b > 0).sum()),
            both=int(((a > 0) & (b > 0)).sum()),
            only_truth=int(((a > 0) & (b == 0)).sum()),
            only_rival=int(((b > 0) & (a == 0)).sum()),
            truth_marks=int(a.sum()),
            rival_marks=int(b.sum()),
        )
        for k, a, b in zip(issue.kernel.BITS, distinctive.T, opposite.T, strict=True)
    }


def evaluate(z, marks, cohorts):
    x = z["logits"]
    live = np.isfinite(x)
    correct = np.column_stack((np.arange(128) == marks["target"][:, None], marks["correct"])) & live
    require((correct.sum(1) <= 1).all(), "duplicate graded answer")
    n = len(x)
    u = np.arange(n)
    a = correct.argmax(1)
    reached = correct.any(1)
    same = live & (z["group"] == z["group"][u, a, None])
    rival = np.where(same & ~correct, x, -np.inf).argmax(1)
    matched = reached & (same.sum(1) > 1)
    lost = matched & (x[u, rival] > x[u, a] + 1e-7)
    delta = np.where(live, x, 0) - z["effect"]
    columns = np.concatenate((z["features"], z["effect"][:, :, None], delta[:, :, None]), axis=2).astype(
        np.float64
    )
    weights = np.zeros_like(x, dtype=np.float64)
    eligible = np.where(same[matched], x[matched], -np.inf)
    soft = np.exp(eligible - eligible.max(1, keepdims=True))
    weights[matched] = soft / soft.sum(1, keepdims=True)
    gradient = columns[u, a] - np.einsum("ij,ijk->ik", weights, columns)
    gap = columns[u, a] - columns[u, rival]
    require(
        np.allclose(gap[matched, -2:].sum(1), x[matched, a[matched]] - x[matched, rival[matched]], atol=1e-6),
        "incorrect price decomposition",
    )

    def compare_to_winner(subset):
        q = np.flatnonzero(subset)
        if len(q) == 0:
            return dict(n=0)
        rows = gap[subset]
        arm = columns[q, a[subset]], columns[q, rival[subset]]
        names = issue.kernel.NAMES
        ownership = compare(z["bits"], (q, a[subset]), (q, rival[subset]))
        high = gap[:, names.index("combined")] > 1e-6
        reward = gap[:, -2] > 1e-6
        prior = gap[:, -1] > 1e-6
        pattern = high.astype(np.int16) + 2 * reward + 4 * prior
        return dict(
            n=len(q),
            db_wins=int(np.count_nonzero(rival[q] < 128)),
            total_gap=float(np.mean(rows[:, -1] + rows[:, -2])),
            contacts=ownership,
            pattern=np.bincount(pattern[q], minlength=8).tolist(),
            features={
                name: dict(
                    truth=float(v.mean()),
                    winner=float(w.mean()),
                    mean=float(d.mean()),
                    median=float(np.median(d)),
                    for_truth=int((d > 1e-6).sum()),
                    equal=int((np.abs(d) <= 1e-6).sum()),
                    against=int((d < -1e-6).sum()),
                )
                for name, d, v, w in zip(NAMES, rows.T, arm[0].T, arm[1].T, strict=True)
            },
        )

    results = {}
    for name, scope in cohorts.items():
        active = scope & matched
        missed = scope & lost
        record = dict(
            population=int(scope.sum()),
            reached=int((scope & reached).sum()),
            generated_truth=int((scope & reached & (a >= 128)).sum()),
            matched=int(active.sum()),
            missed=int(missed.sum()),
            vs_best_wrong=compare_to_winner(active),
            lost=compare_to_winner(missed),
            lost_to_db=compare_to_winner(missed & (rival < 128)),
            lost_to_writer=compare_to_winner(missed & (rival >= 128)),
        )
        if active.any():
            record.update(
                families=len(np.unique(marks["family"][active])),
                gradient=dict(zip(NAMES, gradient[active].mean(0).tolist(), strict=True)),
                interval=confidence(marks["family"][active], gradient[active]),
            )
        results[name] = record
        print(
            name,
            record["reached"],
            record["matched"],
            record["missed"],
            record["lost"].get("db_wins"),
            record["lost"].get("pattern"),
            flush=True,
        )
    return results


def grade(scope):
    payload = {r: issue.load(r, p) for r, p in PINS.items()}
    root = issue.order.ROOT
    doc = json.loads(checked(root / "grade.json", GRADE).read_bytes())
    require(doc["pin"] == issue.PIN and not doc["allow_promotion"], "changed exposed cohort")
    out = {}
    with np.load(checked(root / "grade.npz", doc["sha"]), allow_pickle=False) as archive:
        for role in PINS:
            marks = {
                k.removeprefix(role + "_"): archive[k] for k in archive.files if k.startswith(role + "_")
            }
            names = (
                ("c3", "np", "enveda", "clear_indexed", "heavy550_notwin")
                if role == "history"
                else ("unindexed", "natural_enveda", "clear_indexed")
            )
            cohorts = {key: marks["cell_" + key] for key in names}
            summary = evaluate(payload[role], marks, cohorts)
            main = summary[names[0]]
            require(
                main["generated_truth"] == main["reached"] == (94 if role == "history" else 17),
                "different exposed retained population",
            )
            out[role] = summary
    result = dict(
        grade=GRADE,
        bindings=PINS,
        producer=data.digest(__file__),
        output=out,
        promotion=False,
        process=usage.process(),
        scope=scope.report(),
    )
    path = issue.ROOT / "audit.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(data.digest(path))


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        grade(scope)
    print(usage.process(), scope.report())
