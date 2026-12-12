"""Validate cross-operator graph merges and catalogue contacts before any scoring."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.e2s import isomers
from casmi.eval.transfer import checked
from casmi.inverse import completion_branch_ids as ids
from casmi.inverse import observed_search as search
from casmi.structure import digests
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import observed_search, refit_catalogue_build
from scripts.discovery import rel_completion_branch_release as release
from scripts.discovery import rel_completion_placement_price as held
from scripts.discovery.refit_model_data import require

prior = held.prep
ROOT = release.issue.ROOT / "identity"
STEP = 1024


def binding(pin):
    doc = release.issue.receipt("remaining", pin)
    return dict(
        products=pin,
        producer=grammar.digest(__file__),
        raw=doc["binding"],
        earlier=held.PROFILE,
        catalogue=observed_search.PINS,
        aliases=search.ALIASES.tolist(),
        flags=prior.base.novel.provider.prior.provenance(False)["flags"],
        sources={m.__name__: grammar.digest(m.__file__) for m in (release, ids, search, digests, held)},
        measured_only=True,
        allow_promotion=False,
        allow_evaluation=False,
    )


def load(pin):
    doc = json.loads(checked(ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding(doc["binding"]["products"]), "foreign product identities")
    with np.load(checked(ROOT / "mapping.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


def old_addresses():
    plan = prior.read(held.PROFILE)
    keys = np.zeros(len(plan["recipe"]), np.uint64)
    cursor = 0
    for item in prior.collect(("digest",)):
        j = np.repeat(np.arange(len(item["jobs"])), np.diff(item["ptr"]))
        lengths = item["counts"][:, 3]
        widths = lengths[j]
        ptr = np.r_[0, widths.cumsum()]
        start = np.r_[0, lengths.cumsum()]
        q = np.repeat(start[j] - ptr[:-1], widths) + np.arange(ptr[-1])
        labels = plan["rows"][cursor : cursor + len(q)]
        keys[labels] = item["digest"][q]
        cursor += len(q)
    require(cursor == len(plan["rows"]) and keys.all(), "changed earlier projection")
    return keys, plan["recipe"]


def catalogue(table, keys):
    """Retain all matching prefix addresses. No owner-specific omission here."""
    store = digests.DigestStore()
    store.check()
    axis = observed_search.catalogue()
    flags = refit_catalogue_build._read("flags")
    require(
        grammar.digest(refit_catalogue_build.ISO / "flags.npy")
        == prior.base.novel.provider.prior.provenance(False)["flags"],
        "foreign component flags",
    )
    domain = store.identity[: axis.off[-1]]
    excluded = search.exclusions([])
    matches = []
    for start in range(0, len(domain), 2**21):
        hits = ids.locate(keys, table, domain[start : start + 2**21])
        row = np.flatnonzero(hits >= 0)
        sid = start + row
        group = np.searchsorted(axis.off, sid, side="right") - 1
        live = (sid < axis.off[group] + axis.reps[group]) & ~np.isin(sid, excluded)
        matches.append(np.column_stack((hits[row[live]], sid[live])).astype(np.int32))
    pairs = np.concatenate(matches)
    compact = np.r_[0, axis.reps.cumsum()]
    cell = np.searchsorted(axis.off, pairs[:, 1], side="right") - 1
    address = compact[cell] + pairs[:, 1] - axis.off[cell]
    valid = (flags[pairs[:, 1]] & isomers.RADICAL) == 0
    return pairs, address.astype(np.int32), valid


def blocked(pool, size, verify):
    out = np.empty(size, bool)
    for start in range(0, size, 32768):
        stop = min(size, start + 32768)
        spans = [slice(i, min(i + STEP, stop)) for i in range(start, stop, STEP)]
        for sl, result in zip(spans, pool.map(verify, spans), strict=True):
            out[sl] = result
        cache.release_random()
        if stop % 524288 == 0:
            print("verified", stop, "of", size, flush=True)
    return out


def issue(dst, pin):
    t = perf_counter()
    x = release.load(pin, moves=True)
    table, first, address = ids.index(x.digest, x.begin, x.width)
    keys = x.digest[first]
    repeated = ids.coverage(address, first)
    parent = ids.parents(x.parents, x.begin, x.width)
    sid, movement = parent[first], x.moves[first]
    cols = grammar.model.store_columns()
    graph = tuple(cols[k] for k in prior.base.COLS)
    loaded = perf_counter()
    print("physical", len(address), "distinct", len(keys), "duplicate", len(repeated), loaded - t, flush=True)

    def same(sl, repeated=repeated, parent=parent, moves=x.moves):
        r = repeated[sl]
        q = address[r]
        return ids.verify(sid[q], movement[q], parent[r], moves[r], graph, False)

    with ThreadPoolExecutor(max_workers=grant()) as pool:
        require(blocked(pool, len(repeated), same).all(), "cross-operator digest collision")
        del same, repeated, parent, x
        verified = perf_counter()
        old, recipes = old_addresses()
        prior_address = ids.locate(keys, table, old)
        old_index = np.flatnonzero(prior_address >= 0)
        new_index = prior_address[old_index]
        del old, prior_address

        def cached(sl, recipes=recipes):
            k = new_index[sl]
            moves = ids.operations.decode_numpy(movement[k])
            new = np.column_stack((sid[k], moves[:, 0], moves))
            all_moves = np.concatenate((new, recipes[old_index[sl]]))
            a = np.arange(len(k))
            return prior._verify(graph, all_moves, a, a + len(k), False)

        require(blocked(pool, len(old_index), cached).all(), "earlier projection mismatch")
        del cached, recipes
        consumers = perf_counter()
        pairs, compact, supported = catalogue(table, keys)
        del table
        located = perf_counter()
        print("earlier", len(old_index), "catalogue", len(pairs), located - t, flush=True)

        def listed(sl):
            q, candidate = pairs[sl].T
            live = cols["status"][candidate] == 0
            result = np.zeros(len(q), bool)
            j = q[live]
            result[live] = ids.verify(sid[j], movement[j], candidate[live], movement[j], graph, True)
            return result

        match = blocked(pool, len(pairs), listed)
    end = perf_counter()
    physical, external = pairs[match].T
    eligible = supported[match]
    genuine = np.full(len(keys), -1, np.int32)
    genuine[physical[eligible]] = external[eligible]
    # Catalogue descriptor reuse is orientation-safe except for triangle closures.
    reusable = np.full(len(keys), -1, np.int32)
    safe = ~prior.triangle(external, graph[0], graph[1])
    reusable[physical[safe]] = compact[match][safe]
    old = np.full(len(keys), -1, np.int32)
    old[new_index] = old_index
    path = dst / "mapping.npz"
    np.savez(
        path,
        digest=keys,
        parent=sid,
        action=movement,
        index=address,
        previous=old,
        compact=reusable,
        catalogue=genuine,
        physical=physical[eligible],
        external=external[eligible],
    )
    return dict(
        sha=grammar.digest(path),
        proposals=len(address),
        unique=len(keys),
        known=len(old_index),
        candidates=len(pairs),
        catalogue=int((genuine >= 0).sum()),
        verified=int(match.sum()),
        unverified=int((~match).sum()),
        possible=int(supported.sum()),
        reusable=int((reusable >= 0).sum()),
        active=int(((old < 0) & (reusable < 0)).sum()),
        index_s=loaded - t,
        verify_s=verified - loaded,
        history_s=consumers - verified,
        lookup_s=located - consumers,
        public_s=end - located,
    )


def run(pin):
    require(not ROOT.exists(), "existing graph map")
    with TemporaryDirectory(dir=ROOT.parent) as folder:
        dst = Path(folder) / "release"
        dst.mkdir()
        with usage.Scope() as scope:
            stats = issue(dst, pin)
        print(stats, usage.process(), scope.report())
        grammar.stamp(
            dst / "receipt.json",
            dict(binding=binding(pin), scope=scope.report(), usage=usage.process(), **stats),
        )
        dst.rename(ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    run(parser.parse_args().pin)
