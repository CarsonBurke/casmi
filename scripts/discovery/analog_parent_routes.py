"""Verify the fresh measured routes and nomination policy against 39174, 39250 and 39619."""

from __future__ import annotations

import hashlib
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import analog_parent as law
from scripts.discovery import analog_parent_audit as audit
from scripts.discovery import analog_parent_proof as proof
from scripts.discovery import observed_search
from scripts.discovery.observed_bundle import require

PROOF = "da8ef13c27cf03908dbbc1ad9970df05564877a656dd0a41a5a85da1a8b00887"
PARENT = "f7d53e11e6b0f052060686c60d5fa183de8e889a9bcec9bc40bec61281190791"
NATIVE = "c9cf510b31e87ec2e91ad634110919838a1f82bc80c1471a5b928280d5c21745"


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def archived(role):
    entry = proof.record("issue", proof.ISSUE)["roles"][role]
    path = audit.SOURCE / (role + ".npz")
    require(audit.sha(path) == entry["lookup"], "changed routes")
    with np.load(path, allow_pickle=False) as f:
        grid = f["parent"]
        off = f["off"]
        counts = np.bincount(f["owner"], minlength=entry["n"])
        return law.Routes(
            f["sid"], off[grid].astype(np.int32), np.diff(off)[grid].astype(np.int32),
            f["shift"], f["evidence"], np.r_[0, counts.cumsum()],
        )


def panel(role):
    release = proof.record("issue", proof.ISSUE)["roles"][role]
    projection = observed_search.load(role, release["raw"])
    require(digest(projection.ids) == release["roster"] and digest(projection.banned) == release["mask"],
            "different raw acquisition roster")
    return projection


def verified_requests():
    old = audit.load("choices", "anchor", "owner", "rank", "sid", "shift", "evidence")
    take = np.flatnonzero(old["anchor"] < 0)
    take = take[np.lexsort((old["rank"][take], old["owner"][take]))]
    wide = audit.load("requests", "eq", "score", "ptr", "evidence", "sid", "shift")
    return dict(
        ptr=wide["ptr"], score=wide["score"], evidence=wide["evidence"],
        code=law.convergent.physical(wide["sid"], wide["shift"], law.WIDTH)[wide["eq"]],
        narrow_ptr=np.searchsorted(old["owner"][take], np.arange(len(wide["ptr"]))),
        narrow_code=law.convergent.physical(old["sid"][take], old["shift"][take], law.WIDTH),
        narrow_evidence=old["evidence"][take],
    )


def examine():
    start = perf_counter()
    require(audit.sha(audit.ROOT / "proof.json") == PROOF, "missing projection proof")
    asset = proof.reader(PARENT)
    grid = observed_search.catalogue(proof.BUNDLE)
    issue = proof.record("price", NATIVE)
    file = audit.SOURCE / "price.f32"
    require(audit.sha(file) == issue["sha"], "changed 39218 prices")
    scores = np.memmap(file, dtype="<f4", mode="r")
    base = 0
    nominations = []
    report = {}
    for role in audit.ROLES:
        t = perf_counter()
        projection = panel(role)
        plan = law.routes(asset.sid, grid, projection)
        expected = archived(role)
        for key in law.Routes.__dataclass_fields__:
            require(np.array_equal(getattr(plan, key), getattr(expected, key)), "changed measured " + key)
        end = base + plan.width.sum()
        routed = perf_counter()
        ix = asset.rows(plan.sid)
        selections = law.nominate(plan, scores[base:end], asset.skeleton[ix], asset.natural[ix])
        nominations.append(selections)
        report[role] = dict(n=len(projection), owners=digest(projection.ids), route_count=len(plan.first),
                            cost=int(end - base), requests=len(selections["code"]), prefix=len(selections["narrow_code"]),
                            routes_s=routed - t, select_s=perf_counter() - routed)
        print(role, report[role], flush=True)
        base = end
    require(base == len(scores), "unaccounted prices")
    rows = law.combine(nominations, asset.sid, asset.skeleton)
    expected = verified_requests()
    released = law.combine([expected], asset.sid, asset.skeleton)
    for key in released:
        require(np.array_equal(rows[key], released[key]), "changed support addresses " + key)
    return dict(
        reports=report, nomination={k: digest(x) for k, x in rows.items()}, parent=PARENT, prices=NATIVE,
        chemistry=audit.sha(law.__file__), projection=PROOF, decisions=audit.PINS["requests"][1],
        prefix=audit.PINS["choices"][1], total_s=perf_counter() - start,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = examine()
    doc.update(scope=scope.report(), process=usage.process(), code=audit.sha(__file__))
    print(doc, flush=True)
    audit.stamp(audit.ROOT / "routes.json", doc)
