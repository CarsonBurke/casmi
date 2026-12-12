"""Grade sealed same-polarity orders and count separately the evidence ceiling."""

import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import reference_v13 as issue
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "9867ee8b304086a98096c9deee45c59995515c82471c71a6a266506041236d72"
control = issue.source.control


def load():
    path = issue.ROOT / "orders.json"
    require(digest(path) == PIN, "changed issuance")
    doc = json.loads(path.read_bytes())
    require(
        doc["issuer"] == digest(issue.__file__)
        and doc["profile"] == issue.PROFILE
        and doc["anchor"] == control.PIN
        and doc["commission"] == digest(issue.measured.__file__)
        and doc["law"] == control.issue.old.FIT
        and doc["contrasts"] == [list(k) for k in issue.PAIRS],
        "changed contract",
    )
    bands, profile = issue.load()
    parent = json.loads((control.issue.ROOT / "receipt.json").read_bytes())
    out = {}
    for role, view in issue.roles.items():
        path = issue.ROOT / (role + "_orders.npz")
        meta = doc["reports"][role]
        require(digest(path) == meta["sha"] and meta["owners"] == profile[role]["owners"], "changed menu")
        with np.load(path, allow_pickle=False) as f:
            x = dict(f)
        master, _ = control.restore(role, view, parent["reports"])
        m = SimpleNamespace(**{k: getattr(master, k)[:, :128] for k in ("sid", "positions", "groups")})
        require(
            sha(m.sid) == meta["sid"]
            and np.array_equal(x["base"], master.energy[:, :128])
            and all(np.array_equal(np.isfinite(x[k]), m.sid >= 0) for k in issue.ARMS),
            "different scalar or padding",
        )
        approval = bands[role]
        out[role] = m, x, meta["owners"], approval
    return out


def grade(role, m, x, owners, a):
    first = control.issue.first
    bank, layout, _, menus = first.rank.open_all(role, *first.census.PINS[role])
    path = control.anchor.ROOT / role / "report.json"
    require(digest(path) == control.REFERENCE[role], "unknown comparison")
    original = json.loads(path.read_bytes())
    require(owners == sha(bank.ids) == original["scope_owners"], "wrong axes")
    y = control.prior.judge.labels(bank, layout, menus)
    require(sha(y.family) == original["family"] and sha(y.truth_key) == original["truth"], "wrong outcomes")
    possible = np.isin(y.truth_key, a.key)
    compatible = np.zeros(len(possible), bool)
    for j, neg in enumerate((True, False)):
        compatible |= x["mode"][:, j] & np.isin(y.truth_key, a.key[a.negative == neg])
    if role == "history":
        require(not (possible & ~y.cells["v13_C1"]).any(), "authorized library intersects historical non-C1")
    target = control.metric.target_slots(m, y)
    arms = {k: np.where(m.sid >= 0, x[k], 0.0) for k in issue.ARMS}
    rows = common.outcomes(arms, m, target)
    rr = {k: v["rr"] for k, v in rows.items()}
    points, ci = common.intervals(role, y.family, y.cells, rr, issue.PAIRS)
    require(abs(points["base"] - original["prices"]["balanced.D.scalar"]) < 1.0e-12, "different control")
    active = target < m.sid.shape[1]
    slot = np.minimum(target, m.sid.shape[1] - 1)
    idx = np.arange(len(slot))
    flags = dict(any_key=possible, any_polarity=compatible, same_slot=compatible & active)
    for mode in issue.MODES:
        g = x[mode]
        yes = active & (g[idx, slot] >= 0)
        require(not (yes & ~compatible).any(), "unexplained library measurement")
        flags[mode] = yes
    require(not (flags["window"] & ~flags["broad"]).any(), "lost narrow hit")
    masks = {
        k: v
        for k, v in y.cells.items()
        if k
        in (
            "all",
            "v13_C1",
            "v13_C2",
            "c3",
            "np250",
            "tims",
            "train_and_v13_clear",
            "enveda-180",
            "enveda-np-examples",
            "gnps",
            "massbank",
        )
    }
    masks.update(valid=flags["broad"], no_valid=~flags["broad"], added=flags["broad"] & ~flags["window"])
    detail = {}
    paired = {"paired" if k == "base" else k: v for k, v in rows.items()}
    for key, mask in masks.items():
        if not mask.any():
            continue
        item = common.summarize(paired, mask)
        item["scores"]["base"] = item["scores"].pop("paired")
        item["support"] = {k: int((flag & mask).sum()) for k, flag in flags.items()}
        item["ceiling"] = {
            k: float(np.where(flag, 1.0, rr["base"])[mask].mean()) for k, flag in flags.items()
        }
        for mode in issue.MODES:
            g = x[mode]
            leader = g.argmax(1)
            for t in (0.7, 0.9):
                have = mask & (g[idx, leader] >= t)
                item[mode + str(t)] = [int(have.sum()), int((have & (leader == target)).sum())]
        detail[key] = item
    print(role, points, detail["all"]["support"], detail["all"]["ceiling"], flush=True)
    return dict(
        points=points, ci=ci, detail=detail, owners=owners, family=sha(y.family), truth=sha(y.truth_key)
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports = {r: grade(r, *v) for r, v in load().items()}
    doc = dict(
        issue=PIN,
        grader=digest(__file__),
        reports=reports,
        scope=scope.report(),
        process=usage.process(),
        allow_promotion=False,
    )
    path = issue.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(digest(path), doc["scope"], doc["process"])
