"""Additional curated neighbours on the signed novel proposal order. Never imports a judge."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.e2s import isomers
from casmi.eval.transfer import checked
from casmi.inverse import local_density as local
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_base as base
from scripts.discovery import observed_search, observed_sites, unified_graphs
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_novel_density_20261212")
PIN = "106f78d020c567485e03a132bb4c0e7cf12e1df97f06ab46055184a1662de006"
DEPTH = 25
STEP = 32


def binding():
    return dict(
        base=PIN,
        law=io.digest(local.__file__),
        producer=io.digest(__file__),
        issued=base.binding(),
        names=list(local.NAMES),
        depth=DEPTH,
        step=STEP,
        oracle_inventory=False,
        allow_promotion=False,
    )


def prepare():
    _, arrays = base.load(PIN)
    _, placement, _ = base.model.load(base.PIN)
    doc, rows, raw, ptr = base.graph.load(base.model.encoding.PIN)
    choices = base.graph.selection.load(base.graph.PIN)[1]
    # Verify every private position before sharing a physical graph.
    private = local.probe(placement["ptr"], arrays["score"][1], DEPTH)
    query = np.searchsorted(placement["ptr"][1:], private, side="right")
    physical, inverse = np.unique(placement["slots"][private], return_inverse=True)
    request = np.full(doc["physical"], -1, np.int32)
    request[rows["graph"]] = rows["request"]
    require((request[physical] >= 0).all(), "proposed profile lacks a route")
    target, index = np.unique(choices["formula"][request[physical]], axis=0, return_inverse=True)
    grid = observed_search.catalogue()
    origins = []
    masks = []
    bound = []
    offset = 0
    for role in base.graph.selection.inputs.supply.ROLES:
        earlier = base.model.prices.bank.issue.ROOT
        projection = read_receipt(earlier / "issue.json", base.model.prices.bank.PIN)
        info = projection["roles"][role]
        mask = observed_search.exclusions(role)
        require(info == doc["roles"][role] and info["mask"] == io.sha(mask), "different parent axes")
        bound.append(offset)
        masks.append(mask)
        offset += info["n"]
        with np.load(checked(earlier / (role + ".npz"), info["lookup"]), allow_pickle=False) as f:
            origins.append(f["sid"])
    admitted = np.union1d(*origins)
    where = np.searchsorted(grid.off, admitted, side="right") - 1
    require(np.all(admitted < grid.off[where] + grid.reps[where]), "nonrepresentative contact")
    composition = grid.formula[np.unique(where)].astype(np.int16)
    rules = [np.flatnonzero(z) for z in local.rules(target, composition)]
    db = DigestStore()
    db.check()
    identities = db.identity
    h = identities[admitted]
    require(h.all(), "missing parent digest")
    order = np.argsort(h)
    h = h[order]
    admitted = admitted[order]
    require((h[1:] != h[:-1]).all(), "ambiguous physical drawing digest")
    # Remove a measured parent under an alternative spelling too. Use exact
    # graph ids where available and compute covered spectral drawing ids only.
    seed = choices["sid"]
    known = seed < len(identities)
    digest = np.zeros(len(seed), np.uint64)
    digest[known] = identities[seed[known]]
    if not known.all():
        extra = base.graph.graphs(np.unique(seed[~known]))
        lookup = {k: local.local_transduction.digest(local.local_transduction.code(*v)) for k, v in extra.items()}
        digest[~known] = [lookup[v] for v in seed[~known]]
    pos = np.minimum(np.searchsorted(h, digest), len(h) - 1)
    keep = h[pos] == digest
    initial = np.column_stack((choices["owner"][keep], admitted[pos[keep]]))
    return SimpleNamespace(
        private=private,
        query=query,
        physical=physical,
        inverse=inverse.ravel(),
        raw=raw,
        ptr=ptr,
        rules=rules,
        schedule=index.ravel(),
        digest=h,
        sid=admitted,
        excluded=(np.asarray(bound), masks),
        initial=initial,
    )


def discover(q, subset):
    def worker(j):
        i = q.physical[j]
        code = q.raw[q.ptr[i] : q.ptr[i + 1]]
        n, hit, rule, rows = local.search(code, q.rules[q.schedule[j]], q.digest)
        length, packed = base.graph.earlier.flatten(rows)
        return n, hit, rule, length, packed

    workers = grant()
    total = 0
    contact = []
    arguments = ((i,) for i in subset)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = unified_graphs.bounded(pool, arguments, worker, 4 * workers)
        for j, (n, hit, rule, length, packed) in zip(subset, results, strict=True):
            total += n
            if len(hit):
                contact.append(
                    (
                        np.full(len(hit), j, np.int32),
                        q.sid[hit],
                        rule.astype(np.int16),
                        length,
                        packed,
                    )
                )
    require(len(contact), "no physical contacts")
    table = dict(
        zip(
            ("physical", "sid", "rule", "length", "code"),
            (np.concatenate(x) for x in zip(*contact, strict=True)),
            strict=True,
        )
    )
    return total, table


def verify(table):
    sid, idx, slot = np.unique(table["sid"], return_index=True, return_inverse=True)
    raw = table["code"]
    ptr = np.r_[0, np.cumsum(table["length"], dtype=np.int64)]
    require(
        len(raw) == ptr[-1] and local.local_drawings._duplicates(raw, ptr, idx, slot.ravel()),
        "multiple certificates at one parent",
    )
    for span, block in observed_sites.ordered(base.graph.native.GRAPH, sid, base.graph.native.GRAPH_PIN):
        require(
            base.contacts.verify(
                raw, ptr, idx[span], block["atom_off"], block["atom"], block["bond_off"],
                block["bond"], block["bond_feat"],
            ).all(),
            "parent certificate mismatch",
        )
    return len(sid)


def counts(q, table):
    _, flags = base.graph.selection.inputs.public()
    natural = (flags & (isomers.COCONUT | isomers.LOTUS)) != 0
    order = np.argsort(table["physical"], kind="stable")
    return local.counts(
        table["physical"][order], table["sid"][order], table["rule"][order],
        q.query, q.inverse, q.excluded, q.initial, natural,
    )


def run(profile):
    before = perf_counter()
    q = prepare()
    roster = dict(positions=io.sha(q.private), physical=io.sha(q.physical), digests=io.sha(q.digest))
    prior = None
    probes = np.arange(len(q.physical))
    mask = probes % STEP == STEP // 2
    if profile:
        previous = read_receipt(ROOT / "profile.json", profile)
        require(previous["roster"] == roster and previous["binding"] == binding(), "different profile")
        with np.load(checked(ROOT / "profile.npz", previous["sha"]), allow_pickle=False) as f:
            prior = dict(f)
    selected = probes[~mask] if profile else probes[mask]
    ready = perf_counter()
    print("selected", len(selected), len(q.physical), len(q.private), "ready", ready - before, flush=True)
    n, table = discover(q, selected)
    worked = perf_counter()
    result = dict(
        roster=roster,
        binding=binding(),
        selected=len(selected),
        placements=len(q.private),
        graphs=len(q.physical),
        attempts=n,
        contacts=len(table["sid"]),
        load_s=ready - before,
        search_s=worked - ready,
    )
    if prior:
        for k, v in prior.items():
            table[k] = np.concatenate((table[k], v))
        result["profile"] = profile
        result["verified"] = verify(table)
        tally = counts(q, table)
        result["nonempty"] = (tally > 0).sum(0).tolist()
        result["maxima"] = tally.max(0).tolist()
        path = ROOT / "counts.npz"
        with path.open("xb") as f:
            np.savez(f, private=q.private, count=tally)
    else:
        path = ROOT / "profile.npz"
        with path.open("xb") as f:
            np.savez(f, **table)
    result["sha"] = io.digest(path)
    result["check_s"] = perf_counter() - worked
    return result


def load(pin):
    doc = read_receipt(ROOT / "counts.json", pin)
    require(doc["binding"] == binding(), "changed chemical neighbour rule")
    with np.load(checked(ROOT / "counts.npz", doc["sha"]), allow_pickle=False) as f:
        return f["private"], f["count"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-receipt")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        doc = run(args.profile_receipt)
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k not in ("binding", "roster")})
    io.stamp(ROOT / ("counts.json" if args.profile_receipt else "profile.json"), doc)
