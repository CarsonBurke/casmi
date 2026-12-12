"""Judge only the presigned native interventions and earlier exposed releases."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_event_grade as previous
from scripts.discovery import prospective_native_calibration as control
from scripts.discovery import prospective_native_diagnostics as diagnose
from scripts.discovery import prospective_native_issue as issue
from scripts.discovery import round_grade
from scripts.discovery.prospective_frame import require, sha

PINS = {
    "history": "12320a191283e3c33a773c1741adc8d679d2538a576b4a63ca9dbf3b6a9c5c1b",
    "prospective": "b141c7aea361fd02ab96088ba33a4e0b4d765fef7e41e6875b942a4f9ca67c99",
}
SUPPLIED = "751db74d36ab18bd4685e141572498c7fe8c6b8b38faf9b424ea3072b107ae8f"
BASE = {
    "posterior": {
        "history": "f0b49c2b8a2cbd553d0e5e405b10b4f29f6133337f8dabb4ccbce733cd7604ba",
        "prospective": "a4799ab516533a3663a8754c9bde527036bb6897fe3caba2281df1b5976d1cb1",
    },
    "chemistry": {
        "history": "50bb0a6ae5d7a276c82ed1e3882c082060d90bd4283d0c45e573a026768211ef",
        "prospective": "4c5119639b32baebf949555953702115d7ea9f98130a0dcde9dc394627b7c5d7",
    },
}


def check(path, pin):
    require(not path.is_symlink() and sha(path) == pin, "unconfirmed earlier comparison")
    return json.loads(path.read_bytes())


def load(role):
    require(role in PINS, "invalid development roster")
    both = {r: check(issue.ROOT / (r + "_issue.json"), pin) for r, pin in PINS.items()}
    supplied = check(issue.ROOT / "supplied.json", SUPPLIED)
    require(supplied["script"] == sha(control.__file__), "changed comparator")
    bank, layout, tape, source = readers = issue.rank.open_all(role, *previous.judge.closure()[role])
    x = issue.supports(role, readers)
    doc = both[role]
    require(json.loads(json.dumps(issue.proof(role, x))) == doc["proof"], "changed comparison protocol")
    all_scores = {}
    for arm, base in x.prices.items():
        group = dict(unchanged=base, **dict(issue.variants(x.menu.groups, base, x.terms)))
        require({k: issue.digest(v) for k, v in group.items()} == doc["prices"][arm], "changed score")
        all_scores[arm] = group
    probes = issue.cap.locked
    _, _, signature, proof = probes.issue.read(probes.PINS, role)
    require(
        proof["owners"] == x.owners
        and proof["sid"] == issue.digest(x.menu.sid)
        and proof["groups"] == issue.digest(x.menu.groups),
        "wrong 96-level aliases",
    )
    # Only this point may use the two exposed outcomes.
    y = previous.judge.labels(bank, layout, source)
    standalone = diagnose.known_group(readers, y, supplied["reports"])
    del readers, source, layout, tape, bank
    expected = {}
    for arm, module in issue.BRANCHES.items():
        anchor = check(issue.event.trial(module.TRIAL).root / f"{role}_grade.json", BASE[arm][role])
        require(
            anchor["owners"] == x.owners
            and anchor["truth"] == issue.digest(y.truth_key)
            and anchor["family"] == issue.digest(y.family)
            and anchor["pin"] == module.PIN,
            "different earlier grade",
        )
        expected[arm] = anchor["prices"]["products." + arm]
    target = previous.grade.target_slots(x.menu, y)
    return x, y, target, signature, all_scores, standalone, expected


def nll(m, target, prices):
    row = np.flatnonzero(target < m.sid.shape[1])
    selected = target[row]
    same = (m.sid[row] >= 0) & (m.groups[row] == m.groups[row, selected, None])
    terms = np.where(same, prices[row] - prices[row, selected, None], -np.inf)
    return np.logaddexp.reduce(terms, axis=1)


def compare(role, x, y, target, all_scores, expected):
    rr, likelihood, details = {}, {}, {}
    pairs = []
    cells = {k: v for k, v in y.cells.items() if v.any()}
    for arm, scores in all_scores.items():
        initial = None
        for label, prices in scores.items():
            value = previous.grade.outcome(x.menu, target, prices)
            name = arm + "." + label
            rr[name] = value["rr"]
            first = value["rank"] == 1
            likelihood[name] = nll(x.menu, target, prices)
            if label == "unchanged":
                initial = first
            else:
                pairs.append((name, arm + ".unchanged"))
            details[name] = dict(
                first=int(first.sum()),
                rescued=int((first & ~initial).sum()),
                lost=int((~first & initial).sum()),
                nll=float(likelihood[name].mean()),
                cells={k: float(rr[name][m].mean()) for k, m in cells.items()},
            )
    require(len(pairs) == 32, "incomplete contrasts")
    points, bars = common.intervals(role, y.family, y.cells, rr, pairs)
    for arm, old in expected.items():
        require(abs(points[arm + ".unchanged"] - old) < 1e-12, "lost previous estimate")
    delta = np.column_stack([likelihood[k] - likelihood[base] for k, base in pairs])
    retained = target < x.menu.sid.shape[1]
    ci, limits = round_grade.intervals(y.family[retained], delta[..., None], draws=8192)
    for j, (name, _base) in enumerate(pairs):
        details[name]["nll_delta"] = dict(
            delta=float(delta[:, j].mean()), ci95=ci[j, 0].tolist(), simultaneous95=limits[j, 0].tolist()
        )
    return dict(rr=points, contrasts=bars, arms=details, counts={k: int(v.sum()) for k, v in cells.items()})


def assess(role):
    x, y, target, signature, prices, raw, expected = load(role)
    result = compare(role, x, y, target, prices, expected)
    mechanism = {arm: diagnose.assay(x, y, target, signature, anchor) for arm, anchor in x.prices.items()}
    for name, m in mechanism.items():
        require(
            abs(result["arms"][name + ".unchanged"]["nll"] - m["all"]["nll"]) < 1e-9, "wrong conditioning"
        )
    return dict(
        earlier=BASE,
        supplied=SUPPLIED,
        pins=PINS,
        role=role,
        standalone=raw,
        diagnostics=mechanism,
        **result,
        **control.BOUNDS,
        code=sha(__file__),
        diagnostics_code=sha(diagnose.__file__),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=PINS)
    role = parser.parse_args().role
    path = issue.ROOT / (role + "_grade.json")
    require(not path.exists(), "duplicate report")
    with usage.Scope() as scope:
        report = assess(role)
    report.update(process=usage.process(), scope=scope.report())
    with path.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        sha(path),
        report["standalone"]["beta"],
        report["contrasts"]["posterior.native.half - posterior.unchanged"],
        report["process"],
        report["scope"],
    )
