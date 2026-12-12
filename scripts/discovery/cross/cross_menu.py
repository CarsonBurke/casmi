"""Paired exposed member-only read across two rival distributions."""

from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from casmi import metric, usage
from scripts.discovery import atom_menu_grade as grade
from scripts.discovery import cross_scalar_physical as replay

ROOT = Path("data/tmp/discovery_cross_menu_20261212")
GROUND = "fa6aef1f4b137aa8e0b35bfb4a8c8f94f1a32251452c903d51dbbb01c29db55f"
SCALAR = "3e28aafdab71933b0667a8159a42a3760af532ca38d25c363200a8fc15a91500"


def summarize(ref, groups, scores, mask):
    result = grade.outcomes(ref, groups, scores, mask)
    hit = ref.hit & mask
    live = hit.any(1)
    i = np.arange(len(hit))
    j = hit.argmax(1)
    value = scores[i, j, None]
    if ref.tie is None:
        above, equal = metric.place(scores, value)
    else:
        above = (scores > value) | ((scores == value) & (ref.tie < ref.tie[i, j, None]))
        equal = hit
    n = (mask & above).sum(1)
    t = np.maximum(0, (mask & equal).sum(1) - 1)
    assert np.allclose(result["rr"], metric.expected_rr(n, t) * live)
    return dict(rr=result["rr"], within=result["within"], live=live, size=mask.sum(1), above=n, ties=t)


def thin(x, rows, size):
    """Average over a uniform truth tie position and uniform rival subsampling."""
    count = x["ties"][rows] + 1
    a = np.repeat(np.arange(len(rows)), count)
    b = x["above"][rows][a] + np.arange(len(a)) - np.repeat(count.cumsum() - count, count)
    m = x["size"][rows][a] - 1
    k = size[a] - 1
    values = np.ones(len(a))
    ok = (m > 0) & (b > 0) & (k > 0)
    r = np.arange(metric.MAX_RANK)[:, None]
    values[ok] = (hypergeom.pmf(r, m[ok], b[ok], k[ok]) / (r + 1)).sum(0)
    return np.bincount(a, values) / count


def report(x, cell):
    reached = cell & x["live"]
    return [
        int(cell.sum()),
        int(reached.sum()),
        *[
            round(float(x[k][s].mean()), 6)
            for s, k in ((cell, "rr"), (reached, "rr"), (reached, "within"), (reached, "size"))
        ],
    ]


def paired(x, y, cell):
    rows = np.flatnonzero(cell & x["live"] & y["live"])
    size = np.minimum(x["size"][rows], y["size"][rows])
    return rows, np.column_stack(
        [v for z in (x, y) for v in (z["rr"][rows], z["within"][rows], thin(z, rows, size))]
    )


def main():
    panels = grade.issue.load("grounded", GROUND)
    out = {}
    for role, (menu, z, eligible) in panels.items():
        ref = grade.historical(menu) if role == "w1" else grade.product(menu)
        cell = ref.cells["enveda-180" if role == "prospective" else "v13_C1C2"]
        mask = menu.valid if role != "w1" else ref.member
        out[role] = dict(cell=cell, family=ref.family, owners=menu.owners)
        arms = dict(atom=(z["joint"], eligible & mask), base=(ref.scores, mask))
        if role == "w1":
            s = replay.load("w1", SCALAR)
            assert np.array_equal(s.member, mask) and np.array_equal(s.owners, menu.owners)
            arms.update(scalar=(s.scalar, s.eligible), control=(ref.scores, s.eligible))
        else:
            arms["scalar"] = arms["base"]
        for name, (price, ok) in arms.items():
            x = summarize(ref, menu.groups, price, ok)
            out[role][name] = x
            print(role, name, report(x, cell), flush=True)
    a, b = out["history"], out["w1"]
    for key in ("owners", "family", "cell"):
        assert np.array_equal(a[key], b[key]), key
    for name in ("atom", "scalar"):
        rows, p = paired(a[name], b[name], a["cell"])
        print(name, len(rows), p.mean(0), b["control" if name == "scalar" else "base"]["rr"][rows].mean())
    ROOT.mkdir(parents=True, exist_ok=True)
    for key, item in out.items():
        np.savez(
            ROOT / (key + ".npz"),
            **{k: v for k, v in item.items() if not isinstance(v, dict)},
            **{
                k + "_" + field: arr
                for k, v in item.items()
                if isinstance(v, dict)
                for field, arr in v.items()
            },
        )


if __name__ == "__main__":
    with usage.Scope() as scope:
        main()
    print(scope.report())
