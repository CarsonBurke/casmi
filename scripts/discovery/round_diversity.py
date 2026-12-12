"""Post-issue comparison of fixed score means, with no endpoint-dependent routing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import catalogue_replay as catalogue
from scripts.discovery import isomer_grade_control as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade as grade
from scripts.discovery import round_grade_issue as issuer
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_round_diversity_20261211")
FIT = "f2e57ab3a99f574c999d040202f4f24ec4ec59856cbc379d9ad6662c152a9109"
ISSUE = "509a509e3d9fc0d97db248a2d4faee249cb2399baaee77e1e33d345151aaf8e7"
GRADE = "9405efa699d54fcb74957fc16f79668eea98468e4f4fed76fe0bdbee19a5f95f"
CORE = ("catalogue", "pair", "smooth", "views")
PLAIN = (*CORE, "regular")
WITHOUT = (*PLAIN, "combined")
MIXES = dict(core=CORE, plain=PLAIN, without_local=WITHOUT, all=(*WITHOUT, "local"))
ARMS = (*grade.ARMS, *MIXES)
PAIRS = tuple((k, b) for k in MIXES for b in ("catalogue", "pair", "views")) + (
    ("all", "plain"),
    ("all", "without_local"),
    ("plain", "core"),
)
RTOL = metric.TIE_RTOL
CUTOFF = metric.MAX_RANK


def extend(rows):
    """Shared prefix sums for all mixes. Round each issued score once."""
    require(len(rows) == len(grade.ARMS), "missing treatments")
    result = list(rows)
    accumulated = np.zeros(rows.shape[1:], dtype=np.float64)
    for i, name in enumerate(MIXES["all"], 1):
        accumulated += rows[grade.ARMS.index(name)]
        if i >= len(CORE):
            result.append((accumulated / i).astype(np.float32))
    return result


@njit(cache=True)
def count(row, offsets, local):
    """Return exact target-relative tie counts even below the paid set."""
    result = np.zeros((len(local), 2), np.int32)
    for i, target in enumerate(local):
        if target < 0:
            result[i, 0] = CUTOFF
            continue
        start = offsets[i]
        v = np.float64(row[start + target])
        tol = RTOL * max(1.0, abs(v))
        above, tied = 0, -1
        for s in row[start : offsets[i + 1]]:
            d = np.float64(s) - v
            above += int(d > tol)
            tied += int(abs(d) <= tol)
        result[i, 0], result[i, 1] = above, tied
    return result


class SparseView:
    """Serve original slot coordinates from a compact, already-graded ledger."""

    def __init__(self, addresses, values):
        self.addresses = addresses
        self.values = values

    def __getitem__(self, ids):
        at = np.searchsorted(self.addresses, ids)
        require(
            (at < len(self.addresses)).all() and np.array_equal(self.addresses[at], ids),
            "unregistered sparse score",
        )
        return self.values[at]


def reduce(c, scores, slots, *, block=1 << 20):
    offsets = c.layout.scores
    n = len(c.answers)
    local = np.where(c.answers < 0, -1, c.answers - c.layout.starts)
    require(
        scores.shape == (len(grade.ARMS), offsets[-1])
        and scores.dtype == np.float32
        and offsets.shape == (n + 1,)
        and offsets[0] == 0
        and (np.diff(offsets) > 0).all()
        and np.all((c.answers == -1) | ((local >= 0) & (local < np.diff(offsets))))
        and block > 0
        and slots.ndim == 2
        and len(slots) == 4
        and np.all((slots >= 0) & (slots < offsets[-1])),
        "invalid score or candidate axis",
    )
    # Collect nearest-rival and reciprocal endpoints while their pages are
    # resident. Reading sparse coordinates afterwards incurs readahead across
    # all seven memory maps, needlessly faulting most pages a second time.
    owner = c.edges.owner
    require(((owner >= 0) & (owner < n)).all() and (local[owner] >= 0).all(), "invalid diagnostic owner")
    addresses = np.unique(np.concatenate((slots.ravel(), c.edges.slot, offsets[owner] + local[owner])))
    require(addresses[0] >= 0 and addresses[-1] < offsets[-1], "invalid diagnostic slot")
    ledger = np.empty((len(ARMS), len(addresses)), np.float32)
    out = np.empty((n, len(ARMS), 2), np.int32)
    i = 0
    while i < n:
        # Stop before the next owner that would exceed the slot budget.
        j = max(i + 1, int(np.searchsorted(offsets, offsets[i] + block, side="right")) - 1)
        rows = scores[:, offsets[i] : offsets[j]]
        require(np.isfinite(rows).all(), "nonfinite input score")
        region = offsets[i : j + 1] - offsets[i]
        start, end = np.searchsorted(addresses, (offsets[i], offsets[j]))
        requested = addresses[start:end] - offsets[i]
        for k, row in enumerate(extend(rows)):
            out[i:j, k] = count(row, region, local[i:j])
            ledger[k, start:end] = row[requested]
        prior.stream.release_pages(scores)
        i = j
    rivals = [SparseView(addresses, row) for row in ledger]
    measured = np.stack([row[slots] for row in rivals], axis=-1)
    nearest, restricted = prior.rivals(c.layout, c.answers, rivals, c.edges)
    return out, measured, nearest, restricted


def summarize(family, values, *, draws=grade.judge.DRAWS):
    detail = grade.judge.summarize(family, ARMS, PAIRS, values, intervals=False)
    idx = np.array([[ARMS.index(a), ARMS.index(b)] for a, b in PAIRS])
    x = np.stack(list(values.values()), axis=-1)
    point, sim = grade.intervals(family, x[:, idx[:, 0]] - x[:, idx[:, 1]], draws=draws)
    for i, (a, b) in enumerate(PAIRS):
        for j, k in enumerate(values):
            detail["paired"][f"{a} - {b}"][k].update(
                bootstrap95=point[i, j].tolist(), simultaneous95=sim[i, j].tolist()
            )
    return detail


def owner_scores(c, counts, nearest, restricted):
    credit = grade.frozen.credit(*counts.reshape(-1, 2).T).reshape(*counts.shape[:2], 3)
    values = {k: credit[:, :, i] for i, k in enumerate(grade.judge.METRICS)}
    cells = {"all": summarize(c.family, values)}
    for j, (key, t) in enumerate(zip(("close", "very_close"), prior.THRESHOLDS, strict=True)):
        use = c.edges.best >= t
        sub = {name: x[use] for name, x in values.items()}
        parts = prior.near.parts(nearest[use], counts[use], restricted[use, j])
        require(np.array_equal(parts.pop("all"), sub["rr25"]), "inconsistent nearest credit")
        cells[key] = summarize(c.family[use], {**sub, **parts})
    return cells, values


def reciprocal_scores(measured, family, subsets):
    aa, ab, bb, ba = measured.astype(np.float64)
    u, v = aa - ab, bb - ba
    values = dict(
        assigned=grade.exchange.credit(u, v),
        both=((u > 0) & (v > 0)).astype(float),
        same=(u * v < 0).astype(float),
        directional=(np.float64(u > 0) + np.float64(v > 0)) / 2,
    )
    cells = {}
    for name, use in subsets.items():
        components = grade.exchange.component_labels(family[use])
        cells[name] = summarize(components, {k: v[use] for k, v in values.items()})
    return cells


def complement(values):
    rr = values["rr25"]
    strict = values["first"] == 1
    raw = len(grade.ARMS)
    summary = {}
    for name, members in MIXES.items():
        ids = [ARMS.index(k) for k in members]
        any_hit = strict[:, ids].any(1)
        fused = strict[:, ARMS.index(name)]
        summary[name] = dict(
            selection_ceiling=float(rr[:, ids].max(1).mean()),
            any_first=int(any_hit.sum()),
            all_first=int(strict[:, ids].all(1).sum()),
            fused_first=int(fused.sum()),
            new_first=int((~any_hit & fused).sum()),
            lost_first=int((any_hit & ~fused).sum()),
            strict_failures=int((~any_hit).sum()),
        )
    multiple = strict[:, :raw].sum(1)
    cross = strict[:, [ARMS.index("local"), ARMS.index("combined")]].any(1)
    plain = strict[:, [ARMS.index(x) for x in PLAIN]].any(1)
    return dict(
        by_mix=summary,
        sole_correct=dict(zip(grade.ARMS, strict[multiple == 1, :raw].sum(0).tolist(), strict=True)),
        number_correct=np.bincount(multiple, minlength=raw + 1).tolist(),
        only_interactions=int((cross & ~plain).sum()),
        only_ordinary=int((plain & ~cross).sum()),
        rr_correlation=np.corrcoef(rr[:, :raw], rowvar=False).tolist(),
        strict_error_overlap=((~strict[:, :raw]).astype(np.int64).T @ (~strict[:, :raw])).tolist(),
    )


def audit_cells(got, expected):
    for k, cell in got.items():
        for arm in grade.ARMS:
            for metric_name, v in cell["scores"][arm].items():
                require(abs(v - expected[k]["scores"][arm][metric_name]) < 1e-12, "standalone grade drift")


def run():
    root = issuer.ROOT / "grade"
    original = prior.entry(root / "grade.json", GRADE)
    require(
        original["issued"] == ISSUE
        and original["fit"] == FIT
        and original["evaluator"] == data.digest(grade.__file__)
        and not original["allow_promotion"]
        and original["controls"] == grade.judge.CONTROL
        and tuple(original["arms"]) == tuple(issuer.arms()) == grade.ARMS
        and original["catalogue"] == catalogue.RECEIPT_SHA
        and original["answers"] == catalogue.ANSWER_SHA,
        "unexpected experiment or role",
    )
    for k in ("counts", "order"):
        p = root / (k + ".i32")
        require(
            p.is_file() and not p.is_symlink() and data.digest(p) == original[k], "changed standalone release"
        )
    archived = np.fromfile(root / "counts.i32", dtype="<i4").reshape(2, 18038, len(grade.ARMS), 2)
    scores, binding = issuer.tape(ISSUE, FIT)
    c = catalogue.prepare(grade.judge.CONTROL)
    require(
        binding["catalogue"] == c.bank.sha256
        and binding["owners"] == data.sha(c.bank.owners)
        and binding["offsets"] == data.sha(c.layout.scores)
        and (c.answers == -1).sum() == 446
        and len(np.unique(c.family)) == 10668
        and binding["shape"] == [len(grade.ARMS), 88171434],
        "different candidate roster",
    )
    slots, family, _, subsets, _ = grade.reciprocal_indices(c)
    counts, measured, nearest, restricted = reduce(c, scores, slots)
    require(np.array_equal(counts[:, : len(grade.ARMS)], archived[0]), "standalone counts differ")
    cells, values = owner_scores(c, counts, nearest, restricted)
    exchange = reciprocal_scores(measured, family, subsets)
    audit_cells(cells, original["cells"])
    audit_cells(exchange, original["exchange"]["cells"])
    return dict(
        fit=FIT,
        issue=ISSUE,
        grade=GRADE,
        controls=grade.judge.CONTROL,
        script=data.digest(__file__),
        counts=data.sha(counts),
        arms=ARMS,
        mixes=MIXES,
        contrasts=PAIRS,
        cells=cells,
        reciprocal=exchange,
        diversity=complement(values),
        allow_promotion=False,
        allow_evaluation=False,
    )


def main():
    require(not ROOT.exists() and not ROOT.is_symlink(), "already measured")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run()
    report.update(usage=usage.process(), scope=scope.report())
    content = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    ROOT.mkdir()
    p = ROOT / "report.json"
    with p.open("xb") as stream:
        stream.write(content)
    print(data.digest(p), len(content), report["usage"], report["scope"])
    print(report["cells"]["all"]["scores"])


if __name__ == "__main__":
    main()
