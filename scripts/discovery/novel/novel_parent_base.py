"""Commit direct writer policies before the expanded chemical neighbourhood assay."""

from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import local_contacts as contacts
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_graphs as graph
from scripts.discovery import novel_parent_score as model
from scripts.discovery import observed_search, observed_sites
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "2bb25356222ae6ed0d671f1be21293b27b71d7cfe32e7271d5a1965c51562229"
ROOT = graph.ROOT
BRANCHES = ("structure", "precursor", "opportunity")


def binding():
    return dict(
        scores=PIN,
        law=io.digest(contacts.__file__),
        graph=graph.binding(),
        operator=io.digest(__file__),
        arms=list(BRANCHES),
        oracle_inventory=False,
        allow_promotion=False,
    )


def masked(doc, links, proposals, raw, ptr):
    grid = observed_search.catalogue()
    dig = DigestStore()
    dig.check()
    rows, slots = contacts.contacts(dig.identity[: grid.off[-1]], proposals["digest"])
    groups = np.searchsorted(grid.off, rows, side="right") - 1
    live = rows < grid.off[groups] + grid.reps[groups]
    sid, key = rows[live], slots[live]
    match = np.zeros(len(sid), bool)
    for span, table in observed_sites.ordered(graph.native.GRAPH, sid, graph.native.GRAPH_PIN):
        match[span] = contacts.verify(
            raw,
            ptr,
            key[span],
            table["atom_off"],
            table["atom"],
            table["bond_off"],
            table["bond"],
            table["bond_feat"],
        )
    blocked, requested = [], []
    edge = 0
    for role in graph.selection.inputs.supply.ROLES:
        meta = doc["roles"][role]
        mask = observed_search.exclusions(role)
        require(io.sha(mask) == meta["mask"], "changed source exclusions")
        blocked.append(mask)
        stop = edge + meta["n"]
        requested.append(links["slots"][links["ptr"][edge] : links["ptr"][stop]])
        edge = stop
    require(edge == doc["n"], "unclosed query axis")
    duplicate = contacts.regions(sid[match], key[match], blocked, requested, doc["physical"])
    return duplicate, dict(shortlist=len(sid), exact=int(match.sum()), removed=int(duplicate.sum()))


def run():
    start = perf_counter()
    _, links, value = model.load(PIN)
    doc, rows, raw, ptr = graph.load(model.encoding.PIN)
    choices = graph.selection.load(graph.PIN)[1]
    ready = perf_counter()
    duplicate, counts = masked(doc, links, rows, raw, ptr)
    resolved = perf_counter()
    incidence = links["incidence"]
    request = rows["request"]
    require(
        np.array_equal(links["slots"][incidence], rows["graph"])
        and np.array_equal(
            np.searchsorted(links["ptr"][1:], incidence, side="right"), choices["owner"][request]
        ),
        "changed proposal assignment",
    )
    tier = np.where(
        choices["anchor"] >= 0, 2, (choices["rank"] >= graph.selection.BEAM).astype(np.int32)
    )
    details = contacts.support(
        value,
        incidence,
        tier[request],
        request,
        choices["evidence"],
        choices["rank"],
        choices["anchor"],
        rows["support"],
        choices["confidence"],
    )
    scores = contacts.scores(value, details, duplicate)
    path = ROOT / "base.npz"
    with path.open("xb") as f:
        np.savez(f, score=scores, duplicate=duplicate, **details)
    multi = details["contacts"].sum(1) > 1
    return dict(
        binding=binding(),
        sha=io.digest(path),
        counts=counts,
        active=int((~duplicate).sum()),
        multiple=int((multi & ~duplicate).sum()),
        contributors=((details["contacts"][~duplicate] > 0).sum(0)).tolist(),
        mean_price=float(value.mean()),
        spread=float(value.std()),
        load_s=ready - start,
        detect_s=resolved - ready,
        score_s=perf_counter() - resolved,
    )


def load(pin):
    doc = read_receipt(ROOT / "base.json", pin)
    require(doc["binding"] == binding(), "changed primary writer")
    with np.load(checked(ROOT / "base.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "base.json", result)
