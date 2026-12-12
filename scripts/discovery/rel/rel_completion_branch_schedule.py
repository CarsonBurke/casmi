"""One measured graph per active recipient. Keep every conditional product address."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_branch_schedule as law
from casmi.structure.certify import csr_of
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_branch_identity as identity
from scripts.discovery.refit_model_data import require

ROOT = identity.ROOT.parent / "schedule"
IDENTITY = "e4e6e0dfa3b59860e35a1d6e5e4fc0ae5b26b78a1ac7a549f151c90d88c62356"
PRODUCTS = "b2a26ad340dbc6a4e8fcc780056de2a53157030acabd7c251379aa5398e8ea02"
prior = identity.prior


def binding():
    return dict(
        ids=IDENTITY,
        base=identity.binding(PRODUCTS),
        producer=grammar.digest(__file__),
        mapping=grammar.digest(law.__file__),
        allow_evaluation=False,
        allow_promotion=False,
    )


def load(pin):
    doc = json.loads(checked(ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding(), "foreign branch schedule")
    with np.load(checked(ROOT / "axes.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


@njit(cache=True, nogil=True)
def ordered(graph, recipe, sid, moves):
    """If the prior chose a different donor, torsion closure order must be unambiguous."""
    ok = np.ones(len(sid), np.bool_)
    for j in range(len(sid)):
        old = recipe[j]
        if old[0] == sid[j] and old[1] >= 0:
            current = identity.ids.operations.native.decode(moves[j])
            if np.array_equal(current, old[2:]):
                continue
        z, e, _ = identity.ids.draw(sid[j], moves[j], graph)
        a, b, _ = csr_of(len(z), e, np.arange(len(e)))
        ok[j] = not law.triangles(a, b)
    return ok


def reuse(mapping, who, ptr, recipients):
    old = prior.read(identity.held.PROFILE)
    prev = mapping["previous"]
    matched = np.flatnonzero(prev >= 0)
    reference = old["recipe"][prev[matched]]
    table = grammar.model.store_columns()
    graph = tuple(table[k] for k in prior.base.COLS)
    agrees = ordered(graph, reference, mapping["parent"][matched], mapping["action"][matched])
    cache.release_random()
    safe = matched[agrees]
    back = np.full(len(old["recipe"]), -1, np.int32)
    back[prev[safe]] = safe
    user = np.full(70902, -1, np.int16)
    user[who] = np.arange(len(who), dtype=np.int16)
    owners = user[np.repeat(old["owners"], np.diff(old["ptr"]))]
    measured = law.reuse(back[old["rows"]], owners, ptr, recipients)
    return measured, matched[~agrees].astype(np.int32)


def schedule(dst):
    table = identity.release.load(PRODUCTS)
    h = identity.release.issue.sources(table.source_pin)
    who = h["who"]
    del h
    doc, mapping = identity.load(IDENTITY)
    require(
        doc["binding"]["products"] == PRODUCTS
        and len(who) == len(np.unique(who)) == 3329
        and np.array_equal(mapping["digest"][mapping["index"]], table.digest),
        "unaligned candidate support",
    )
    del mapping["digest"], mapping["physical"], mapping["external"], mapping["catalogue"]
    axis = np.full(70902, -1, np.int16)
    axis[who] = np.arange(len(who), dtype=np.int16)
    owner = axis[table.owner]
    require((owner >= 0).all(), "foreign owner")
    question, slot, ptr, recipients = law.assignment(
        owner, table.start, table.length, mapping.pop("index"), doc["unique"]
    )
    del table
    previous, triangles = reuse(mapping, who, ptr, recipients)
    old = mapping["previous"]
    old[triangles] = -1
    active = law.active(ptr, previous)
    compact = mapping["compact"]
    existing = (old[active] >= 0) | (compact[active] >= 0)
    cached = active[existing]
    known = cached[old[cached] < 0]
    path = dst / "axes.npz"
    np.savez(
        path,
        who=who,
        owner=owner,
        question=question,
        slot=slot,
        ptr=ptr,
        recipients=recipients,
        previous=previous,
        triangles=triangles,
        active=active,
        cached=cached,
    )
    return dict(
        positions=len(slot),
        unique_measurements=len(recipients),
        prior_measurements=int((previous >= 0).sum()),
        singleton=int((slot < 0).sum()),
        graphs=len(active),
        reused_descriptors=len(cached),
        earlier_descriptors=len(cached) - len(known),
        ambiguous=len(triangles),
        catalogue_tiles=len(np.unique(compact[known] // 8192)),
        sha=grammar.digest(path),
    )


if __name__ == "__main__":
    require(not ROOT.exists(), "prior schedule")
    with TemporaryDirectory(dir=ROOT.parent) as folder:
        dst = Path(folder) / "release"
        dst.mkdir()
        with usage.Scope() as scope:
            stats = schedule(dst)
        grammar.stamp(
            dst / "receipt.json",
            dict(binding=binding(), **stats, scope=scope.report(), usage=usage.process()),
        )
        dst.rename(ROOT)
    print(stats, usage.process(), scope.report())
