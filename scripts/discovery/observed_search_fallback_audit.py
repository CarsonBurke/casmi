"""Attribute unsupported structural losses without another inference pass."""

from __future__ import annotations

import json

import numpy as np

from casmi import metric, usage
from scripts.discovery import observed_search_fallback_grade as grade
from scripts.discovery import observed_search_fallback_score as score
from scripts.discovery.refit_model_data import digest, require


def audit(scope):
    path = score.inputs.ROOT / "grade.json"
    require(
        digest(path) == "c9853f32d1765dc9d88bd9ac7c862639f512af43274b93ec6cd7dc22ba2e4eae",
        "changed upstream grade",
    )
    base, bank, layout, selected, menus, _ = grade.close()
    _, file = score.inputs.path("scores", grade.issuance.PIN)
    with np.load(file, allow_pickle=False) as f:
        native = f["prices"]
    _, file = score.inputs.path("inputs", score.PIN)
    with np.load(file, allow_pickle=False) as f:
        adjustment = f["products"]
    _, _, names, smiles, known = grade.judge.prospective(base)
    truth = grade.judge.masked_policy.as_keys(names)[selected]
    _, visible, _ = grade.judge.inventory([smiles[i] for i in selected], truth, base.banned)
    _, positions, groups = grade.judge.addresses(bank, layout, visible)
    r = bank.search.routes
    coeff = float(score.basis.load_weights()[0])
    out = {}
    scores = {}
    for i, pos in enumerate(positions):
        if not len(pos):
            continue
        require(len(pos) == 1 and known[selected[i]] == groups[i][0], "alternate answer")
        route, _ = layout.positions(i)
        q = slice(*layout.offsets[i : i + 2])
        target = pos[0] - q.start
        sl = layout.routes[slice(*layout.route_off[i : i + 2])]
        same = r.group[route] == known[selected[i]]
        require(same[target], "unmatched inventory")
        for name, v in (
            ("mass", np.log(r.probability)),
            ("products", np.log(r.probability) + adjustment),
        ):
            prices = v[sl]
            scores.setdefault(name, []).append(1 + int((prices > v[route[target]]).sum()))
        for j, name in enumerate(menus):
            z = native[j, q].astype(np.float64)
            after = coeff * z + np.log(r.probability[route] / r.visible[route]) + adjustment[route]
            for reading, value, mask in (("within", z, same), ("raw", z, True), ("physical", after, True)):
                better, tied = metric.place(value, value[target])
                rank = 1 + int((better & mask).sum()) + 0.5 * (int((tied & mask).sum()) - 1)
                scores.setdefault(name + "_" + reading, []).append(rank)
    for key, values in scores.items():
        x = np.asarray(values)
        out[key] = dict(
            n=len(x),
            median=float(np.median(x)),
            first=int((x == 1).sum()),
            within25=int((x <= 25).sum()),
            within128=int((x <= 128).sum()),
        )
    report = dict(
        proof=grade.PIN, script=digest(__file__), results=out, usage=usage.process(), scope=scope.report()
    )
    dest = path.with_name("audit.json")
    with dest.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(digest(dest), report)


if __name__ == "__main__":
    with usage.Scope() as job:
        audit(job)
