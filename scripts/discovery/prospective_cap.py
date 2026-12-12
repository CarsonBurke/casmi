"""Aggregate diagnostics on existing receipts. No decision vectors are published."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_early_issue as sweep
from scripts.discovery import observed_early_release as early
from scripts.discovery import observed_early_table as weights
from scripts.discovery import prospective_probes_grade as locked
from scripts.discovery.prospective_frame import require, sha

ORIGINAL = {
    "history": "0f17bcc64e7221e5d9e9f1b419f63454ea892fea7d1c096f3c90fe1824c8fe90",
    "prospective": "720276acedaf89f0f6e0f131b39f75f852fbe14502337ce33c82c606b408a8f0",
}
ROOT = locked.issue.ROOT
original = locked.original


def inputs(role):
    path = ROOT / (role + "_grade.json")
    require(role in ORIGINAL and sha(path) == ORIGINAL[role], "different exposed receiver")
    report = json.loads(path.read_bytes())
    require(
        report["grader"] == sha(locked.__file__) and report["issue"] == locked.PINS, "changed prior grading"
    )
    base, effects, classes, doc, m, _ = locked.controls(role)
    bank, layout, z, source = original.rank.open_all(role, *original.judge.closure()[role])
    require(locked.issue.sha_array(bank.ids) == doc["owners"] == report["owners"], "changed owner order")
    y = original.judge.labels(bank, layout, source)
    require(
        locked.issue.sha_array(y.truth_key) == report["labels"]
        and locked.issue.sha_array(y.family) == report["family"],
        "different grade labels",
    )
    del bank, layout, z, source
    t = original.grade.target_slots(m, y)
    actions = dict(zip(locked.issue.ARMS, effects, strict=True))
    keep = t < m.sid.shape[1]
    return SimpleNamespace(
        menu=m,
        role=role,
        base=base,
        effects=actions,
        classes=classes,
        labels=y,
        family=y.family,
        target=t,
        keep=keep,
        report=report,
    )


def decompose(x):
    """Identify explicit public offsets. Read only this roster's structure prices."""
    src = sweep.ROOT / "receipt.json"
    require(sha(src) == early.SWEEP, "changed early score provenance")
    doc = json.loads(src.read_bytes())
    require(doc["binding"] == sweep.binding(), "stale price tape")

    def take(name, idx):
        path = sweep.ROOT / (name + ".npy")
        slot = doc["files"][name]
        require(not path.is_symlink() and sha(path) == slot["sha256"], "wrong early vector")
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        active = idx >= 0
        require(
            values.shape == (slot["length"],)
            and values.dtype == np.float32
            and np.all(idx[active] < len(values)),
            "misaligned early prices",
        )
        out = np.zeros(idx.shape, np.float64)
        out[active] = values[idx[active]]
        return out

    m = x.menu
    require(x.role in ORIGINAL, "development only")
    pub = take("public", m.sid)
    graph = take(x.role, m.positions)
    native = m.native.astype(np.float64) * float(weights.load_weights()[0])
    route = m.scores - pub - graph - native
    physical = x.base - m.scores
    require(
        np.allclose(pub + graph + native + route + physical, x.base, atol=1e-10, rtol=0),
        "incomplete decomposition",
    )
    row, col = np.nonzero(m.sid >= 0)
    key = (row.astype(np.int64) << 32) + m.groups[row, col]
    _, first, inv = np.unique(key, return_inverse=True, return_index=True)
    require(
        np.allclose(route[row, col], route[row[first], col[first]][inv], atol=1e-7, rtol=0),
        "formula term varies within group",
    )
    return dict(public=pub, graph=graph, native=native, formula=route, physical=physical)


def feasible(price, delta, valid, target, *, radius=1.0, signed=False):
    """Exact existence of a strict win against every valid rival at one common scalar."""
    n = len(price)
    active = valid.copy()
    idx = np.arange(n)
    require(np.all(active[idx, target]) and radius > 0, "wrong comparator")
    active[idx, target] = False
    deficit = price - price[idx, target, None]
    advantage = delta[idx, target, None] - delta
    same = active & (advantage == 0)
    impossible = (same & (deficit >= 0)).any(axis=1)
    crossing = np.zeros_like(price, dtype=np.float64)
    np.divide(deficit, advantage, out=crossing, where=active & ~same)
    lower = np.max(crossing, axis=1, initial=-radius if signed else 0.0, where=active & (advantage > 0))
    upper = np.min(crossing, axis=1, initial=radius, where=active & (advantage < 0))
    return (~impossible) & (lower < upper)


def actions(x, origin):
    return {
        k: original.grade.outcome(x.menu, x.target, score)
        for k, score in {
            "base": origin,
            **{name: origin + v for name, v in x.effects.items() if name != "alone"},
        }.items()
    }


def grade_summary(x, rows):
    rr = {k: v["rr"] for k, v in rows.items()}
    compare = tuple((k, "base") for k in locked.ARM)
    cells = {k: v for k, v in x.labels.cells.items() if v.any()}
    if x.role == "history":
        return original.common.system_grade.intervals(x.family, cells, rr, compare, draws=8192)
    return cell_intervals(x.family, cells, rr, compare)


def cell_intervals(family, cells, rr, compare):
    """Same paired family draws as round_grade, shared across every prospective cell."""
    delta = np.column_stack([rr[a] - rr[b] for a, b in compare])
    _, unit = np.unique(family, return_inverse=True)
    size = int(unit.max()) + 1
    state = np.random.default_rng(38015)
    take = np.empty((8192, size), np.float64)
    for i in range(0, len(take), 64):
        pick = state.integers(size, size=(64, size)) + size * np.arange(64)[:, None]
        take[i : i + 64] = np.bincount(pick.ravel(), minlength=64 * size).reshape(64, size)
    terms = {a + " - " + b: {} for a, b in compare}
    scores = {}
    counts = {}
    for key, mask in cells.items():
        local = np.zeros((size, delta.shape[1] + 1))
        np.add.at(local, unit[mask], np.c_[delta[mask], np.ones(mask.sum())])
        enabled = local[:, -1] > 0
        exposure = int(enabled.sum())
        counts[key] = dict(n=int(mask.sum()), families=exposure)
        scores[key] = {a: float(v[mask].mean()) for a, v in rr.items()}
        effect = delta[mask].mean(axis=0)
        intervals = None
        if exposure >= 20:
            z = take[:, enabled] @ local[enabled]
            require(np.all(z[:, -1] > 0), "empty family draw")
            intervals = np.quantile(z[:, :-1] / z[:, [-1]], [0.025, 0.975], axis=0)
        for j, estimate in enumerate(terms.values()):
            estimate[key] = dict(delta=float(effect[j]))
            if intervals is not None:
                estimate[key]["ci95"] = intervals[:, j].tolist()
    return dict(scores=scores, counts=counts, contrasts=terms, draws=len(take))


def scalar(x, baseline):
    i = np.flatnonzero(x.keep)
    target = x.target[i]
    price = baseline[i]
    valid = x.menu.sid[i] >= 0
    other = valid.copy()
    other[np.arange(len(i)), target] = False
    delta = x.effects["paired"][i]
    lead = np.where(other, price, -np.inf).argmax(axis=1)
    g = price[np.arange(len(i)), lead] - price[np.arange(len(i)), target]
    step = delta[np.arange(len(i)), target] - delta[np.arange(len(i)), lead]
    wrong = other.any(axis=1) & (g > 0)
    formula = x.menu.groups[i]
    same = formula[np.arange(len(i)), lead] == formula[np.arange(len(i)), target]
    root = x.classes[i]
    ties = root[np.arange(len(i)), lead] == root[np.arange(len(i)), target]
    measures = dict(
        favorable=step > 0,
        adverse=step < 0,
        zero=step == 0,
        beats_leader=step > g,
        up_to_1=feasible(price, delta, valid, target),
        positive=feasible(price, delta, valid, target, radius=np.inf),
        signed=feasible(price, delta, valid, target, radius=np.inf, signed=True),
    )
    out = {}
    for key, mask in dict(all=wrong, same=wrong & same, tied=wrong & ties, different=wrong & ~same).items():
        out[key] = dict(errors=int(mask.sum()), **{k: int((v & mask).sum()) for k, v in measures.items()})
    return out


def mean(x, z):
    if x.role == "history":
        return float(0.85 * z[x.labels.cells["v13_C1C2"]].mean() + 0.15 * z[x.labels.cells["c3"]].mean())
    return float(z.mean())


def finite(x, rows):
    available = [v for k, v in rows.items() if k != "null"]
    best = np.maximum.reduce([v["rr"] for v in available])
    first = rows["base"]["rank"] == 1
    any_first = np.logical_or.reduce([v["rank"] == 1 for v in available])
    return dict(
        base=mean(x, rows["base"]["rr"]),
        retained=mean(x, x.keep),
        perfect_formula=mean(x, rows["base"]["within"]),
        best_formula_slot=mean(x, rows["base"]["oracle"]),
        choose=mean(x, best),
        gain=mean(x, best - rows["base"]["rr"]),
        available=int(x.keep.sum()),
        first=int(first.sum()),
        rescues=int((any_first & ~first).sum()),
        first_oracle=int(any_first.sum()),
        contexts=int((best > rows["base"]["rr"] + 1e-12).sum()),
    )


def assess(role):
    x = inputs(role)
    rows = actions(x, x.base)
    interval = grade_summary(x, rows)
    key = "exact" if role == "history" else "all"
    for k, z in interval["scores"][key].items():
        require(abs(x.report["prices"][k] - z) < 1e-12, "score changed")
    for name, z in interval["contrasts"].items():
        require(
            np.allclose(z[key]["ci95"], x.report["intervals"][name]["ci95"], atol=1e-12, rtol=0),
            "bootstrap changed",
        )
    terms = decompose(x)
    stripped = x.base - terms["public"]
    other = actions(x, stripped)
    base = rows["base"]["rank"] == 1
    swapped = other["base"]["rank"] == 1
    return dict(
        grade=ORIGINAL[role],
        code=sha(__file__),
        scope_role=role,
        cells=interval,
        finite=finite(x, rows),
        stripped=finite(x, other),
        scalar=scalar(x, x.base),
        stripped_scalar=scalar(x, stripped),
        gain=int((~base & swapped).sum()),
        cost=int((base & ~swapped).sum()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ORIGINAL)
    role = parser.parse_args().role
    dest = ROOT / (role + "_supplement.json")
    require(not dest.exists(), "duplicate supplementary read")
    with usage.Scope() as scope:
        report = assess(role)
    report.update(**locked.issue.density.BOUND, process=usage.process(), scope=scope.report())
    with dest.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        role,
        sha(dest),
        report["finite"],
        report["stripped"],
        report["scalar"],
        report["process"],
        report["scope"],
    )
