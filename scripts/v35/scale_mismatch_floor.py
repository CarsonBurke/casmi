"""Remove explicit censored absence on the signed global projections only."""

import json
from pathlib import Path

import numpy as np

from casmi.usage import Scope, process
from scripts.v34 import slate_inputs as grid
from scripts.v34 import slate_physics as tape
from scripts.v34.slate_physics import digest, receipt, require
from scripts.v35 import provenance, slates
from scripts.v35.scale_mismatch import gaps
from scripts.v35.scale_mismatch_read import OUT, ROLES

REPORT = "9131bc0ff038daf4005c1a13a4991642354edc5193f0aa95f95db899bc7865c7"


def comparison(start, g):
    require(g.shape == (start[-1], 4) and np.isfinite(g).all(), "invalid global channels")
    raw = gaps(start, g[:, 0])
    observed = gaps(start, g[:, 1])
    use = raw["width"] >= 4
    floor = g[:, 3] <= -6
    second = np.maximum.reduceat(g[:, 0], start[:-1]).astype(float) - raw["gap"]
    leaders = g[:, 0] >= np.repeat(second, raw["width"])
    top_floor = np.logical_or.reduceat(floor & leaders, start[:-1])
    any_floor = np.logical_or.reduceat(floor, start[:-1])

    def medians(values, mask):
        return (
            {k: float(np.median(values[k][mask])) for k in ("gap", "span", "relative")} if mask.any() else {}
        )

    return dict(
        n=int(use.sum()),
        raw=medians(raw, use),
        observed=medians(observed, use),
        top_floor=int((top_floor & use).sum()),
        any_floor=int((any_floor & use).sum()),
        untouched=medians(raw, use & ~any_floor),
    )


def read(role):
    root = slates.domains.ROOT if role == "panel" else provenance.ROOT / role
    meta = receipt(root, ROLES[role])
    require(meta["forward"] == tape.FORWARD and tuple(meta["global_channels"]) == tape.GLOBAL, "wrong scorer")
    data = tape._arrays(root, meta, ("global",) if role == "panel" else ("global", "start"))
    if role == "panel":
        axes = receipt(grid.ROOT, slates.PROJECTION)
        path = grid.checked(grid.ROOT / "scan_ids.npy", axes["files"]["scan_ids.npy"])
        ids = np.load(path, allow_pickle=False)
        require(len(ids) == len(data["global"]) and (np.diff(ids) >= 0).all(), "bad scan order")
        data["start"] = np.r_[0, np.bincount(ids).cumsum()]
    return comparison(data["start"], data["global"])


if __name__ == "__main__":
    with Scope() as scope:
        prior = json.loads(grid.checked(OUT / "report.json", REPORT).read_bytes())
        require(prior["receipts"] == ROLES, "wrong role projection")
        out = {role: read(role) for role in ROLES}
        for role in ROLES:
            require(out[role]["raw"]["gap"] == prior[role]["multi"]["gap"][2], "wrong gap")
    out.update(source=REPORT, code=digest(Path(__file__)), scope=scope.report(), usage=process())
    payload = json.dumps(out, indent=2, allow_nan=False)
    with (OUT / "floor.json").open("x") as dst:
        dst.write(payload + "\n")
    print(payload)
