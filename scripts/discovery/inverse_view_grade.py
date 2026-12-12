"""Independent grade for signed inverse observation interventions on exposed rosters."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import prospective_regate_grade as anchor
from scripts.discovery import rel_issue
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_inverse_view_grade_20261212")
PIN = "8a2ef5774a71a9023595bc8997fc141206ab23897b78c38c0fe01fa2ce6ce3f1"
REGATE = {
    "history": "069c35102800a3dc763c7dea2b0d28c1b6ad6fb8cb0dc5533e9c7c1428610072",
    "prospective": "b4843614b785deb978b21f099c2bb7d87c4ce1b95da7a368a84c4e06f648ca09",
}
SIZES = dict(history=845, prospective=1438)
STEM = "balanced.like.D."
CONTROLS = ("unchanged", "half")
TRIALS = ("anchor", "exact", "context", "tail", "shapley", "orthogonal")
NAMES = (*CONTROLS, *TRIALS)
PAIRS = tuple((a, b) for b in CONTROLS for a in TRIALS) + (
    ("anchor", "context"),
    ("anchor", "tail"),
)
PRIMARY = "anchor - half"
ISSUE = anchor.issue
JUDGE = anchor.previous


def sealed(path, pin):
    return json.loads(rel_issue._read(path, pin, 8 << 20))


def check_prices(m, prices, stats, reference):
    """Independently verify every composition, including compositions without a target."""
    require(
        set(prices) == set(NAMES)
        and np.array_equal(m.valid, m.groups >= 0)
        and np.array_equal(m.valid, m.sid >= 0)
        and np.array_equal(m.valid, m.positions >= 0)
        and m.valid.ndim == 2
        and m.valid.dtype == bool
        and m.valid.any(),
        "unsupported menu or incomplete prices",
    )
    slots = ISSUE.support(m)
    for name in CONTROLS:
        require(
            reference[STEM + name] == dict(prices=sha(prices[name]), slots=slots),
            "40486 control mismatch",
        )
    r, c = np.nonzero(m.valid)
    groups = m.groups[r, c].astype(np.int64)
    # Compact owner and composition without assuming contiguous order or global density.
    require((groups < 2**31).all(), "unexpected composition address")
    codes = np.unique((r << 31) + groups, return_inverse=True)[1]
    ref = None
    proof = {}
    for name in NAMES:
        z = prices[name]
        require(
            z.shape == m.valid.shape
            and z.dtype == np.float64
            and np.isfinite(z).all()
            and not z[~m.valid].any(),
            "invalid price",
        )
        mass = np.full(int(codes.max()) + 1, -np.inf)
        np.logaddexp.at(mass, codes, z[r, c])
        if ref is None:
            ref = mass
        diff = float(np.abs(mass - ref).max())
        require(diff < 1e-10, "composition mass changed")
        proof[name] = dict(
            sha=sha(z),
            max_log_mass_delta=diff,
            max_delta_from_half=float(np.max(np.abs(z - prices["half"]))),
        )
    require(
        {"tail_power", "anchors", "peaks", "slope"} <= stats.keys()
        and all(x.shape == (len(m.valid),) and np.isfinite(x).all() for x in stats.values())
        and (stats["anchors"] >= 0).all()
        and (stats["anchors"] <= stats["peaks"]).all(),
        "invalid owner statistics",
    )
    zero = stats["tail_power"] == 0
    require(
        np.all((stats["anchors"] < stats["peaks"]) | zero)
        and np.array_equal(prices["anchor"][zero], prices["half"][zero]),
        "zero omitted power changed anchor",
    )
    half = prices["half"][r, c]
    total = np.full(len(m.valid), -np.inf)
    np.logaddexp.at(total, r, half)
    posterior = np.exp(half - total[r])
    for name in NAMES:
        # Formula masses are identical, so the owner log partitions cancel.
        kl = np.bincount(r, posterior * (half - prices[name][r, c]), minlength=len(total))
        active = kl[np.isfinite(total)]
        require(active.min() >= -1e-10, "negative forward KL")
        proof[name].update(kl_half_mean=float(active.mean()), kl_half_max=float(active.max()))
    return dict(
        slots=slots,
        prices=proof,
        stats={k: sha(v) for k, v in stats.items()},
        slope_range=[float(stats["slope"].min()), float(stats["slope"].max())],
    )


def attach(role):
    """Use the same immutable prior judge after verifying both new score axes."""
    require(role in REGATE, "unregistered role")
    control = sealed(ISSUE.ROOT / (role + "_grade.json"), REGATE[role])
    old = sealed(ISSUE.reader.ROOT.parent / role / "report.json", anchor.CONTROL[role])
    require(
        control["role"] == role
        and control["pin"] == anchor.PIN
        and control["control"] == anchor.CONTROL[role]
        and all(control[k] == v for k, v in ISSUE.BOUNDS.items())
        and old["issuer"] == ISSUE.READER
        and old["density"] == ISSUE.SHIFT
        and old["allow_evaluation"] is False,
        "invalid exposed control release",
    )
    bank, layout, prices, raw = JUDGE.rank.open_all(role, *JUDGE.judge.closure()[role])
    del prices
    require(sha(bank.ids) == old["owners"], "changed owner order")
    labels = JUDGE.judge.labels(bank, layout, raw)
    require(
        sha(labels.truth_key) == old["truth"] and sha(labels.family) == old["family"],
        "changed exposed labels",
    )
    return labels, control, {k: old[k] for k in ("owners", "truth", "family")}


def strata(power):
    blocks = {"tail_zero": power == 0}
    thresholds = {}
    for name, n in (("third", 3), ("quartile", 4)):
        edges = np.quantile(power, np.arange(1, n) / n)
        thresholds[name] = edges.tolist()
        code = np.searchsorted(edges, power, side="right")
        for i in range(n):
            blocks[f"{name}_{i + 1}"] = code == i
    return blocks, thresholds


def measured(m, slot, prices):
    """Evaluate RR on all owners and local NLL slopes only on retained answers."""
    rows = anchor.common.outcomes(prices, m, slot)
    live = slot < m.sid.shape[1]
    i = np.flatnonzero(live)
    j = slot[i]
    same = m.groups[i] == m.groups[i, j, None]
    loss, logp = {}, {}
    for name, row in rows.items():
        require(
            np.array_equal(row["match"], live) and not row["rr"][~live].any(),
            "changed retention",
        )
        z = prices[name][i]
        normalizer = np.logaddexp.reduce(np.where(same, z, -np.inf), axis=1)
        loss[name] = np.zeros(len(live))
        loss[name][live] = anchor.native.nll(m, slot, prices[name])
        logp[name] = np.where(same, z - normalizer[:, None], 0.0)
        require(
            np.allclose(-logp[name][np.arange(len(i)), j], loss[name][live], atol=1e-10, rtol=0),
            "conditional probability mismatch",
        )
    terms = {}
    for ref in {b for a, b in PAIRS}:
        p = np.where(same, np.exp(logp[ref]), 0.0)
        for trial, b in PAIRS:
            if b != ref:
                continue
            d = prices[trial][i] - prices[ref][i]
            slope = np.zeros(len(live))
            kl = np.zeros(len(live))
            slope[live] = (p * d).sum(1) - d[np.arange(len(i)), j]
            kl[live] = (p * (logp[ref] - logp[trial])).sum(1)
            require(
                kl.min() >= -1e-10 and np.allclose(slope + kl, loss[trial] - loss[ref], atol=1e-10, rtol=0),
                "conditional slope decomposition failed",
            )
            terms[trial, ref] = (slope, kl)
    return rows, live, loss, terms


def profile(mask, stats, rows, live, loss, terms):
    hit = mask & live
    scores = {}
    for name, row in rows.items():
        metrics = {k: float(row[k][mask].mean()) for k in ("rr", "within", "first", "paid")}
        scores[name] = dict(**metrics, nll=float(loss[name][hit].mean()) if hit.any() else None)
    return dict(
        n=int(mask.sum()),
        reached=int(hit.sum()),
        scores=scores,
        means={k: float(x[mask].mean()) for k, x in stats.items()},
        anchor_half=dict(
            zip(("slope", "kl"), (float(x[hit].mean()) for x in terms["anchor", "half"]), strict=True)
        )
        if hit.any()
        else None,
    )


def grade(role, released):
    m, prices, stats = released
    labels, control, axis = attach(role)
    slot = JUDGE.grade.target_slots(m, labels)
    rows, live, loss, terms = measured(m, slot, prices)
    rr = {k: v["rr"] for k, v in rows.items()}
    points, bars = anchor.common.intervals(role, labels.family, labels.cells, rr, PAIRS)
    cells, edges = strata(stats["tail_power"])
    require(not cells.keys() & labels.cells.keys(), "conflicting strata")
    cells.update(labels.cells)
    details = {k: profile(mask, stats, rows, live, loss, terms) for k, mask in cells.items() if mask.any()}
    for k in CONTROLS:
        old = control["arms"][STEM + k]
        require(
            abs(points[k] - control["rr"][STEM + k]) < 1e-12
            and old["kept"] == live.sum()
            and abs(loss[k][live].mean() - old["nll"]) < 1e-12
            and all(abs(details[s]["scores"][k]["rr"] - r) < 1e-12 for s, r in old["cells"].items()),
            "failed earlier roster or rank control",
        )
    delta = np.column_stack([loss[a] - loss[b] for a, b in PAIRS])
    mean, ci, bands = anchor.variable_intervals(
        labels.family, delta, np.broadcast_to(live[:, None], delta.shape)
    )
    for j, (a, b) in enumerate(PAIRS):
        slope, kl = terms[a, b]
        winner = rows[a]["rank"] == 1
        initial = rows[b]["rank"] == 1
        bars[f"{a} - {b}"].update(
            nll=dict(
                delta=float(mean[j]),
                ci95=ci[j].tolist(),
                simultaneous95=bands[j].tolist(),
                slope=float(slope[live].mean()),
                kl=float(kl[live].mean()),
            ),
            rescued=int((winner & ~initial).sum()),
            lost=int((~winner & initial).sum()),
        )
    high = cells["quartile_4"][:, None]
    high_delta = (rr["anchor"] - rr["half"])[:, None] * high
    mean, ci, _ = anchor.variable_intervals(labels.family, high_delta, high)
    return dict(
        axis=axis,
        rr=points,
        contrasts=bars,
        strata=details,
        edges=edges,
        families=len(np.unique(labels.family)),
        upper_quartile=dict(n=int(high.sum()), delta=float(mean[0]), ci95=ci[0].tolist()),
        native_grade=REGATE[role],
        reader_grade=anchor.CONTROL[role],
    )


def run():
    from scripts.discovery import inverse_view_issue as source

    require(PIN and not ROOT.exists() and not ROOT.is_symlink(), "missing pin or already published")
    cfg = sealed(ISSUE.ROOT / "issue.json", anchor.PIN)
    require(cfg["binding"] == ISSUE.binding(), "changed control release")
    released, doc = source.load(PIN)
    require(
        set(released) == set(SIZES) and all(doc["binding"][k] == v for k, v in ISSUE.BOUNDS.items()),
        "unauthorized issue",
    )
    proofs = {}
    for role, n in SIZES.items():
        require(released[role][0].valid.shape == (n, 128), "wrong menu shape")
        proofs[role] = check_prices(*released[role], cfg["reports"][role])
    print("Both controls and formula totals passed", usage.process(), flush=True)
    results = {}
    for role in SIZES:
        results[role] = grade(role, released[role])
        print(
            role,
            results[role]["rr"],
            results[role]["contrasts"][PRIMARY],
            results[role]["upper_quartile"],
            usage.process(),
            flush=True,
        )
    return dict(
        issue=PIN,
        control=anchor.PIN,
        proofs=proofs,
        results=results,
        draws=8192,
        primary=PRIMARY,
        code={
            p.__name__: digest(p.__file__)
            for p in (source, anchor, anchor.common, anchor.native, JUDGE.grade, JUDGE.judge)
        },
        grader=digest(__file__),
        **ISSUE.BOUNDS,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run()
    report.update(scope=scope.report(), process=usage.process())
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        out = Path(tmp) / "grade"
        out.mkdir()
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        out.rename(ROOT)
    print(digest(ROOT / "report.json"), report["scope"], report["process"])
