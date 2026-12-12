"""Compare fresh chemistry and physical source votes to pre-existing signed old offers."""

from __future__ import annotations

import argparse
import hashlib
import json
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import analog_parent as law
from scripts.discovery import analog_parent as writer
from scripts.discovery import analog_parent_audit as audit
from scripts.discovery import analog_parent_proof as proof
from scripts.discovery import analog_parent_routes as routes
from scripts.discovery import observed_search, observed_writer_control
from scripts.discovery.observed_bundle import require

NOMINATION = "33f051b256543a40c4d8b4d77a21fa7f9f87cd189512f8cea1feeb258c8df185"
SUPPORT = "990a53d94070aa7094ee7ce77dafff265a639ffd46cd25e5b86792d3195f18c5"


def select(rows, keep):
    result = {}
    for prefix in ("", "narrow_"):
        ptr = rows[prefix + "ptr"]
        live = np.repeat(keep, np.diff(ptr))
        for k in ("code", "score", "evidence"):
            name = prefix + k
            if name in rows:
                result[name] = rows[name][live]
        result[prefix + "ptr"] = np.r_[0, np.diff(ptr)[keep].cumsum()]
    return result


def expected():
    source = audit.ROOT / "support.json"
    require(audit.sha(source) == SUPPORT, "changed support census")
    rank = audit.load("rank", "ptr", "order", "slots", "scores", "power", "pair", "precursor")
    paths = audit.load("candidates", "previous", "counts")
    raw, public = audit.fallback()
    idx = rank["order"]
    count = paths["counts"][idx, -1]
    previous = paths["previous"][idx]
    fallback = count == 0
    require(np.array_equal(rank["power"][fallback], np.minimum(1.0, raw[previous[fallback]])),
            "different original opportunity support")
    drop = (count < 2) & (previous >= 0) & (public[previous] == 0)
    require(routes.digest(drop) == json.loads(source.read_bytes())["drop"], "changed support intervention")
    quartets = audit.load("receipt", "position", "four", "six")
    rank["gain"] = np.zeros(len(idx))
    j = quartets["position"]
    rank["gain"][j] = np.log1p((quartets["four"] + quartets["six"]) / (rank["power"][j] + rank["pair"][j]))
    rank["power"][fallback] = np.minimum(1.0, public[previous[fallback]])
    rank["drop"] = drop
    return rank


@njit(cache=True, nogil=True)
def identical(raw, offset, ix, prior, ptr, reference):
    for i, a in enumerate(ix):
        b = reference[i]
        if offset[a + 1] - offset[a] != ptr[b + 1] - ptr[b]:
            return False
        for j in range(offset[a + 1] - offset[a]):
            if raw[offset[a] + j] != prior[ptr[b] + j]:
                return False
    return True


def compare(data, selected, *, active):
    prior = expected()
    verified = audit.load("verified", "digest", "offset")
    archive = audit.WIDE / "converged.i32"
    require(audit.sha(archive) == audit.metadata("verified")["exact"], "changed comparison certificates")
    raw = np.memmap(archive, dtype="<i4", mode="r")
    owner = np.repeat(np.arange(len(selected)), np.diff(prior["ptr"]))
    ref = (selected[owner] & ~prior["drop"])
    if active:
        ref &= np.isfinite(prior["scores"][6])
    old = np.flatnonzero(ref)
    it = owner[old]
    a = np.lexsort((verified["digest"][prior["slots"][old]], it))
    here = np.repeat(np.flatnonzero(selected), np.diff(data["ptr"]))
    b = np.lexsort((data["digest"][data["slots"]], here))
    require(np.array_equal(it[a], here[b]), f"different numbers of positions, {len(a)} expected, {len(b)} found")
    reference = np.empty(len(old), np.int32)
    reference[b] = old[a]
    physical = prior["slots"][reference]
    require(np.array_equal(verified["digest"][physical], data["digest"][data["slots"]]), "wrong drawing identity")
    require(identical(data["raw"], data["off"], data["slots"], raw, verified["offset"], physical),
            "changed full canonical certificate")
    volume = np.log(prior["power"][reference] + prior["pair"][reference])
    precursor = prior["precursor"][reference]
    delta = dict(
        log_mass=float(np.max(np.abs(volume - data["log_mass"]))),
        precursor=float(np.max(np.abs(precursor - data["precursor"]))),
        gain=float(np.max(np.abs(prior["gain"][reference] - data["gain"]))),
    )
    require(delta["log_mass"] < 1e-11 and delta["gain"] < 1e-11 and delta["precursor"] < 1e-5,
            f"changed public support {delta}")
    report = dict(
        positions=len(reference), addresses=routes.digest(reference), max_difference=delta,
        disjoint=int((data["gain"] > 0).sum()), positions_reordered=int(np.sum(reference != old)),
    )
    if active:
        native = (prior["scores"][2, reference] - precursor).astype(np.float32)
        result = writer.acquire(data, native)
        earlier, _ = law.prefix(data["ptr"], native, precursor, volume, prior["gain"][reference], 128)
        old_order = np.argsort(reference)
        check, values = law.prefix(
            data["ptr"], native[old_order], precursor[old_order], volume[old_order],
            prior["gain"][reference[old_order]], 128,
        )
        matches = (earlier == old_order[check]) | ((earlier < 0) & (check < 0))
        change = np.count_nonzero(~matches)
        max_error = float(np.max(np.abs(result["before"][result["valid"]] - values["before"][result["valid"]])))
        require(change == 0 and max_error < 1e-5, "different measured public prefix")
        report.update(acquired=int(result["valid"].sum()), changed_prefix=int(change), max_posterior=max_error)
    return report


def run(profile):
    t = perf_counter()
    issue = audit.ROOT / "routes.json"
    require(audit.sha(issue) == NOMINATION, "different measured raw parent proof")
    asset = proof.reader(routes.PARENT)
    grid = observed_search.catalogue(proof.BUNDLE)
    source = routes.verified_requests()
    full = law.combine([source], asset.sid, asset.skeleton)
    require(json.loads(issue.read_bytes())["nomination"] == {k: routes.digest(x) for k, x in full.items()},
            "different signed nominations")
    n = len(full["ptr"]) - 1
    subset = np.arange(n) % 32 == 0
    keep = subset if profile else ~subset
    del full
    rows = law.combine([select(source, keep)], asset.sid, asset.skeleton)
    del source
    ready = perf_counter()
    products, graph = writer.expand(rows, grid, writer._native_blocks(asset, rows), grant())
    print("graph", graph, flush=True)
    availability = [observed_writer_control.inventory(role) for role in audit.ROLES]
    counts = [int(keep[:845].sum()), int(keep[845:].sum())]
    data, ledger = writer.private(rows, products, availability, counts)
    del availability, rows, products
    print("positions", ledger, flush=True)
    measured = perf_counter()
    check = compare(data, keep, active=True)
    verified = perf_counter()
    print("checks", check, flush=True)
    bits = None
    if profile:
        from scripts.discovery import novel_parent_encode as original

        digest = hashlib.sha256()
        for batch in writer.features(data, grant()):
            digest.update(batch)
        bits = digest.hexdigest()
        sample = np.linspace(0, len(data["digest"]) - 1, 256, dtype=np.int32)
        stream, size = writer.local_drawings.trim(data["raw"], data["off"], sample)
        expected_bits = np.zeros((len(sample), 1152), np.uint8)
        original.project(stream, np.r_[0, size.cumsum()], np.arange(len(sample)), expected_bits)
        current = writer.graphs.encode(data["raw"], data["off"], sample)
        require(np.array_equal(current, expected_bits), "private bit projection drift")
    return dict(
        nomination=NOMINATION, support=SUPPORT, inventory=observed_writer_control.PIN, n=n,
        roles=counts, reported=routes.digest(keep), chemistry=graph, ledger=ledger, check=check, bits=bits,
        load_s=ready - t, generate_s=measured - ready, check_s=verified - measured, bits_s=perf_counter() - verified,
        operators={m.__name__: audit.sha(m.__file__) for m in (law, writer, writer.graphs)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    arg = parser.parse_args()
    with usage.Scope() as scope:
        doc = run(arg.profile)
    doc.update(scope=scope.report(), process=usage.process(), code=audit.sha(__file__))
    print(doc, flush=True)
    audit.stamp(audit.ROOT / ("sample.json" if arg.profile else "remaining.json"), doc)
