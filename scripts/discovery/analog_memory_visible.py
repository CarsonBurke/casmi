"""Unlabelled opportunities under the exact production-visible parent mask."""

from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import local_parent
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_bits as projection
from scripts.discovery import observed_issue_release as release
from scripts.discovery import observed_search
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_analog_visible_20261212")
RAW = release.PINS["test"][0]
MASK = "prospective"  # reuse inventory addresses, never receiver-dependent inputs
issue = projection.issue


def binding():
    return dict(
        schema="casmi.discovery.analog-visible.v1",
        parent=projection.PIN,
        projection=RAW,
        public=issue.binding(),
        operator=io.digest(__file__),
        reader=io.digest(observed_search.__file__),
        law=io.digest(local_parent.__file__),
        diagnostics_only=True,
        oracle_inventory=False,
        promotion=False,
    )


def inventory():
    doc = read_receipt(issue.ROOT / "issue.json", projection.PIN)
    proof = doc["roles"][MASK]
    require(
        doc["binding"] == issue.binding()
        and doc["code"] == io.digest(issue.__file__)
        and proof["mask"] == io.sha(observed_search.exclusions("test")),
        "different legal donor inventory",
    )
    with np.load(checked(issue.ROOT / (MASK + ".npz"), proof["lookup"]), allow_pickle=False) as f:
        data = {name: f[name] for name in ("sid", "off", "groups")}
    require(
        data["off"][-1] == len(data["sid"]) == proof["physical"]
        and len(data["groups"]) == proof["composition"]
        and np.all(data["sid"][1:] > data["sid"][:-1]),
        "unverified public representative order",
    )
    return data


def addresses(rows):
    used = np.zeros(len(rows["groups"]), bool)
    used[rows["parent"]] = True
    return rows["sid"][np.repeat(used, np.diff(rows["off"]))]


def project():
    start = perf_counter()
    panel = observed_search.load("test", RAW)
    require(
        len(panel) == 400 and np.array_equal(panel.banned, observed_search.exclusions("test")),
        "not the signed competition projection",
    )
    grid = observed_search.catalogue()
    data = inventory()
    index = local_parent.Parents(**data, masses=grid.mass[data["groups"]])
    require(not np.isin(index.sid, panel.banned).any(), "masked parent")
    ready = perf_counter()
    parts = []
    total = np.zeros(len(panel), np.int64)
    formulas = np.zeros_like(total)
    for rows in local_parent.routes(grid, index, panel.observed, panel.batch, depth=issue.DEPTH):
        formulas += np.bincount(rows.owner, minlength=len(panel))
        owners = rows.owner[rows.branch]
        np.add.at(total, owners, rows.costs)
        parts.append(
            (
                owners.astype(np.int32),
                rows.parent.astype(np.int32),
                rows.shift.astype(np.int16),
                rows.evidence[rows.branch].astype(np.float32),
            )
        )
    fields = ("owner", "parent", "shift", "evidence")
    table = {k: np.concatenate(v) for k, v in zip(fields, zip(*parts, strict=True), strict=True)}
    require(
        np.all(table["owner"][1:] >= table["owner"][:-1])
        and np.isfinite(table["evidence"]).all()
        and int(np.diff(index.off)[table["parent"]].sum()) == int(total.sum()),
        "invalid measured exposure",
    )
    unique = addresses(dict(**data, **table))
    dest = ROOT / "requests.npz"
    with dest.open("xb") as f:
        np.savez(f, **table)
    return dict(
        binding=binding(),
        sha=io.digest(dest),
        owners=io.sha(panel.ids),
        donor_sha=io.sha(unique),
        active=int((panel.observed > 0).sum()),
        represented=int((total > 0).sum()),
        targets=int(formulas.sum()),
        requests=len(table["owner"]),
        cost=int(total.sum()),
        unique=len(unique),
        percentiles=np.percentile(total, [5, 50, 95, 99, 100]).tolist(),
        load_s=ready - start,
        project_s=perf_counter() - ready,
    )


def load(pin):
    doc = read_receipt(ROOT / "requests.json", pin)
    require(doc["binding"] == binding(), "changed production request")
    with np.load(checked(ROOT / "requests.npz", doc["sha"]), allow_pickle=False) as f:
        rows = dict(f)
    rows.update(inventory())
    unique = addresses(rows)
    require(
        io.sha(unique) == doc["donor_sha"]
        and len(rows["owner"]) == doc["requests"]
        and int(np.diff(rows["off"])[rows["parent"]].sum()) == doc["cost"],
        "wrong request count",
    )
    return doc, rows, unique


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        doc = project()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k != "binding"})
    io.stamp(ROOT / "requests.json", doc)
