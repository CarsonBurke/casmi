"""Unlabelled precursor inversion. This issuer cannot read post-grade witnesses."""

from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.e2s import isomers
from casmi.eval.transfer import checked
from casmi.inverse import local_parent as parent
from scripts.discovery import inverse_writer as io
from scripts.discovery import observed_bank_release as bank
from scripts.discovery import observed_search
from scripts.discovery import rel_completion_raw_lex as supply
from scripts.discovery import transfer_prior_lookup as prior
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/discovery_novel_parent_20261212")
DEPTH = 128


def public():
    sha = prior.provenance(False)["flags"]
    flags = np.load(checked(prior.ISO / "flags.npy", sha), allow_pickle=False, mmap_mode="r")
    valid = isomers.LITERATURE | isomers.COCONUT | isomers.LOTUS
    require(flags.shape == (90821723,) and flags.dtype == np.uint8, "invalid public evidence")
    return np.flatnonzero(((flags & valid) != 0) & ((flags & isomers.RADICAL) == 0)), flags


def binding():
    return dict(
        raw={k: supply.observed_issue_release.PINS[k][0] for k in supply.ROLES},
        physical=observed_search.PINS,
        flags=prior.provenance(False)["flags"],
        model_query="06576294dfcf98b7c8f04e54859621850eda7452d4458797ce1216d02a213ff5",
        authority=bank.SHA,
        operator=io.digest(parent.__file__),
        law=io.digest(parent.law.__file__),
        router=io.digest(parent.search.__file__),
        depth=DEPTH,
        oracle_inventory=False,
        allow_promotion=False,
    )


def project(role, grid, admitted, flags):
    projection = supply.raw(role)
    index = parent.inventory(grid, admitted, projection.banned)
    total = 0
    origin = np.zeros(len(projection), np.int64)
    cost = np.zeros(len(projection), np.int64)
    distinct = np.zeros(len(index.groups), bool)
    out = []
    for rows in parent.routes(grid, index, projection.observed, projection.batch, depth=DEPTH):
        origin += np.bincount(rows.owner, minlength=len(origin))
        total += len(rows.parent)
        distinct[rows.parent] = True
        owners = rows.owner[rows.branch]
        np.add.at(cost, owners, rows.costs)
        out.append(
            (
                owners.astype(np.int32),
                rows.parent.astype(np.int32),
                rows.shift.astype(np.int16),
                rows.evidence[rows.branch].astype(np.float32),
            )
        )
    names = ("owner", "parent", "shift", "evidence")
    data = {k: np.concatenate(x) for k, x in zip(names, zip(*out, strict=True), strict=True)}
    data.update(sid=index.sid, off=index.off, groups=index.groups)
    require(
        np.all(data["owner"][1:] >= data["owner"][:-1])
        and np.isfinite(data["evidence"]).all()
        and not np.isin(index.sid, projection.banned).any(),
        "unknown raw parent",
    )
    path = ROOT / (role + ".npz")
    with path.open("xb") as f:
        np.savez(f, **data)
    used = np.repeat(distinct, np.diff(index.off))
    return dict(
        n=len(projection),
        roster=io.sha(projection.ids),
        raw=projection.sha256,
        mask=io.sha(projection.banned),
        represented=int((cost > 0).sum()),
        active=int((projection.observed > 0).sum()),
        physical=len(index.sid),
        composition=len(index.groups),
        owners_formulas=int(origin.sum()),
        equations=total,
        unique=int(used.sum()),
        np=int(((flags[index.sid[used]] & (isomers.COCONUT | isomers.LOTUS)) > 0).sum()),
        cost=int(cost.sum()),
        percentiles=np.percentile(cost, [5, 50, 95, 99, 100]).tolist(),
        lookup=io.digest(path),
    )


def run():
    ROOT.mkdir(exist_ok=True)
    start = perf_counter()
    admitted, flags = public()
    grid = observed_search.catalogue()
    ready = perf_counter()
    info = {}
    for role in supply.ROLES:
        before = perf_counter()
        info[role] = project(role, grid, admitted, flags)
        info[role]["time_s"] = perf_counter() - before
        print(role, info[role], flush=True)
    return dict(code=io.digest(__file__), binding=binding(), roles=info, load_s=ready - start)


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["process"], doc["scope"])
    io.stamp(ROOT / "issue.json", doc)
