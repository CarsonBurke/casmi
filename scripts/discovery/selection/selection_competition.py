"""Authenticate controls and reductions for a two-menu competition audit."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import selection_cross as exposed
from scripts.discovery import selection_stability as signed
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_selection_competition_20261212")
POLICY = "8b103eaa3e2422483e8e86638104bf138e0d8817a7d9bbf4a4553a14011353d0"
STAGES = ("pre", "nominal", "integrated")
GATE = signed.gate


def metadata(path, pin):
    require(path.absolute() == path.resolve() and digest(path) == pin, "foreign source")
    return json.loads(path.read_bytes())


def restore(role, old, fresh, previous, current, density):
    shift = GATE.schema.density.project(density, old.groups)
    before = old.scores + shift
    activation = GATE.path_marginal.prices(old.groups, old.scores, previous)
    control = GATE.fixed((old, previous, activation, role), density)
    baseline = fresh.scores - GATE.schema.density.project(density, fresh.groups)
    treatment = dict(
        admitted=fresh.scores,
        new_density=fresh.scores + current[0],
        new_both=GATE.path_marginal.prices(fresh.groups, fresh.scores, current),
        support=baseline + current[0],
        support_activity=GATE.path_marginal.prices(fresh.groups, baseline, current),
    )

    def raw(gate, effects):
        normal = gate + effects[0]
        return (gate, normal, normal + effects[1])

    return control, treatment, raw(before, previous), raw(fresh.scores, current)


def project():
    lock = metadata(signed.ROOT / "stability.json", POLICY)["release"]
    original = metadata(GATE.ROOT / "receipt.json", signed.inputs.ISSUE)
    parity = metadata(signed.ROOT / "parity.json", signed.PARITY)["report"]
    require(
        lock["producer"] == digest(signed.__file__)
        and lock["sources"] == [signed.inputs.ISSUE, signed.strict.run.PIN, signed.strict.PIN, signed.PARITY]
        and original["binding"] == GATE.binding()
        and tuple(lock["roles"]) == exposed.ROLES,
        "policy changed",
    )
    source = GATE.physical.source
    header, prior = source.read(GATE.physical.ACTIVITY)
    owner, slot, request, projected = signed.strict.run.load(signed.strict.PIN)
    table = GATE.schema.load(GATE.TABLE)
    d = table.dense()
    result = {}
    summary = {}
    start = 0
    for role, proof in lock["roles"].items():
        old = exposed.product(role, dict(owners=proof["owners"], rows=dict(products=proof["old"])))
        info = original["reports"][role]
        path = GATE.ROOT / (role + ".npz")
        require(
            info["owners"] == proof["owners"] == header["report"][role]["owners"]
            and not path.is_symlink()
            and digest(path) == info["file"],
            "incorrect role",
        )
        with np.load(path, allow_pickle=False) as f:
            fresh = SimpleNamespace(**dict(f), valid=f["sid"] >= 0)
        require(sha(fresh.sid) == proof["fresh"], "wrong new menu")
        terms = dict(zip((*source.ARMS, *source.PEER, *source.FIELDS), prior[role], strict=True))
        previous = np.stack((terms["native"], terms["mix"]))
        active = (owner >= start) & (owner < start + len(old.sid))
        local = owner[active] - start
        expected = np.where(slot[active] >= 0, fresh.sid[local[:, None], slot[active]], -1)
        require(np.array_equal(expected, request[active]), "different new offers")
        take = GATE.offers.ext.alignment(old, fresh)
        current = signed.splice(
            previous, take, local, slot[active], projected[:, active], fresh.sid, parity["audits"][role]
        )
        control, treatment, base, added = restore(role, old, fresh, previous, current, d)
        require(
            sha(current) == proof["effects"]
            and proof["prices"] == {k: sha(x) for k, x in {**control, **treatment}.items()},
            "39843 reconstruction failed",
        )
        reverse = GATE.offers.ext.alignment(fresh, old)
        r, c = np.nonzero(take >= 0)
        require(
            np.array_equal(c, reverse[r, take[r, c]])
            and all(
                np.max(np.abs(x[r, take[r, c]] - y[r, c]), initial=0) < 1e-10
                for x, y in zip(base, added, strict=True)
            ),
            "nonmatching shared components",
        )
        result[role] = (old, fresh, control, treatment, reverse, take, base, added)
        summary[role] = dict(
            prices=[sha(x) for x in (*base, *added)], common=len(r), reverse=sha(reverse), take=sha(take)
        )
        start += len(old.sid)
    require(owner.min() >= 0 and owner.max() < start, "foreign question")
    release = dict(
        policy=POLICY,
        producer=digest(__file__),
        archive=digest(exposed.__file__),
        stages=list(STAGES),
        source=GATE.physical.ACTIVITY,
        table=GATE.TABLE,
        reports=summary,
        allow_promotion=False,
    )
    return result, table.counts, release


def load(pin):
    doc = metadata(ROOT / "receipt.json", pin)
    result, counts, release = project()
    require(doc["release"] == release, "different admission slots")
    return result, counts


def increment(groups, scores, common, truth, counts):
    """Add the exclusive isomers, then their rival compositions, to the common menu.

    All numbers are per retained owner. Rival burden is integrated over the
    line taking all weights from zero to their actual values together.
    """
    valid = groups >= 0
    same = valid & (groups == truth[:, None])
    require((common & same).any(1).all() and not common[~valid].any(), "missing common target")
    exclusive = valid & ~common
    own = exclusive & same
    rivals = exclusive & ~same

    def total(mask):
        return np.logaddexp.reduce(np.where(mask, scores, -np.inf), axis=1)

    z = total(common)
    t = total(common & same)
    z1 = total(common | own)
    t1 = total(same)
    z2 = total(valid)
    own_effect = z1 - z - (t1 - t)
    cost = z2 - z1
    require((own_effect <= 1e-10).all() and (cost >= -1e-10).all(), "invalid pressure")
    # Mark compositions with no common offer and count retained drawings.
    i, j = np.nonzero(valid)
    key = (i.astype(np.uint64) << 32) | groups[i, j].astype(np.uint64)
    _, ids = np.unique(key, return_inverse=True)
    ids = ids.ravel()
    fresh = np.bincount(ids, common[i, j])[ids] == 0
    one = np.bincount(ids)[ids] == 1
    selected = rivals[i, j]
    i, j = i[selected], j[selected]
    fraction = np.exp(scores[i, j] - total(rivals)[i])
    charge = cost[i] * fraction

    def sum_by_owner(values):
        return np.bincount(i, weights=values, minlength=len(groups)).astype(float)

    require(np.allclose(sum_by_owner(charge), cost, rtol=0, atol=1e-10), "incomplete harm")
    n, p, tally = counts[groups[i, j]].T
    return dict(
        loss=z2 - t1,
        shared=z - t,
        same=own_effect,
        rival=cost,
        previously_absent=sum_by_owner(charge * fresh[selected]),
        unique_retained=sum_by_owner(charge * one[selected]),
        unique_catalogue=sum_by_owner(charge * (n == 1)),
        publication=sum_by_owner(charge * (p > 0)),
        natural=sum_by_owner(charge * (tally > 0)),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        _, _, release = project()
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "receipt.json"
    with path.open("x") as f:
        json.dump(
            dict(release=release, scope=scope.report(), usage=usage.process()), f, indent=2, allow_nan=False
        )
    print(digest(path), usage.process(), scope.report())
