"""Certify repeated-parent opportunities on original competition inputs without grades."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_visible_screen as screen
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_rank as rank
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "6f17b2114f6e9b88eb19ca141420bd7cceeeca6957ccce3d23a0a7d64a75348a"
ROOT = screen.ROOT
scan, proof = screen.scan, screen.proof
contacts = proof.narrow.contacts
export = rank.encode.export


def binding():
    return dict(
        proposed=PIN,
        previous=rank.encode.PIN,
        projection=rank.PRICES,
        prior=proof.binding(),
        validation=io.digest(proof.__file__),
        operator=io.digest(__file__),
        visibility=io.digest(contacts.__file__),
        export=io.digest(export.__file__),
        exclusions=io.sha(proof.observed_search.exclusions("test")),
        promotion=False,
        labels=False,
    )


def fresh_equations(current, candidates, address, previous, digest):
    """Certify prior reuse at exact (equation, product, action), including singleton proposals."""
    _, old = proof.support.load(proof.PIN)
    _, prior = scan.source.load(scan.PIN)
    shared = current["reused"]
    keep = shared >= 0
    require(
        all(np.array_equal(current[k][keep], prior[k][shared[keep]]) for k in ("sid", "shift")),
        "physical equation changed",
    )
    # A matching parent in an earlier screen need not have the same measured children.
    inherited = np.zeros(len(prior["sid"]), bool)
    inherited[shared[keep]] = True
    old_eq = prior["eq"][old["request"]]
    k = np.flatnonzero(inherited[old_eq])
    ref = (
        old_eq[k].astype(np.int64) * len(digest)
        + previous["slots"][np.searchsorted(old["path"][1:], k, side="right")]
    )
    order = np.argsort(ref)
    sorted_ref = ref[order]
    physical = np.repeat(address, np.diff(candidates["path"]))
    eq = current["eq"][candidates["request"]]
    hashed = shared[eq].astype(np.int64) * len(digest) + physical
    if len(ref):
        at = np.minimum(np.searchsorted(sorted_ref, hashed), len(ref) - 1)
        covered = sorted_ref[at] == hashed
        require(
            np.array_equal(candidates["move"][covered], old["move"][k[order[at[covered]]]]),
            "inherited graph action changed",
        )
    else:
        covered = np.zeros(len(eq), bool)
    take = np.flatnonzero(~covered)
    take = take[np.lexsort((physical[take], eq[take]))]
    same = (np.diff(eq[take]) == 0) & (np.diff(physical[take]) == 0)
    require(
        np.array_equal(candidates["move"][take[:-1][same]], candidates["move"][take[1:][same]]),
        "same action code changed across owners",
    )
    take = take[np.r_[True, ~same]]
    return eq[take], candidates["move"][take], physical[take], int(covered.sum())


def catalogue(grid, digest, raw, ptr):
    dig = proof.narrow.DigestStore()
    dig.check()
    sid, key = contacts.contacts(dig.identity[: grid.off[-1]], digest)
    group = np.searchsorted(grid.off, sid, side="right") - 1
    keep = (sid < grid.off[group] + grid.reps[group]) & ~np.isin(
        sid, proof.observed_search.exclusions("test")
    )
    sid, key = sid[keep], key[keep]
    ok = np.zeros(len(sid), bool)
    for sl, table in scan.observed_sites.ordered(scan.native.GRAPH, sid, scan.native.GRAPH_PIN):
        ok[sl] = contacts.verify(
            raw,
            ptr,
            key[sl],
            table["atom_off"],
            table["atom"],
            table["bond_off"],
            table["bond"],
            table["bond_feat"],
        )
    listed = np.zeros(len(digest), bool)
    listed[key[ok]] = True
    return listed, dict(screened=len(sid), exact=int(ok.sum()), listed=int(listed.sum()))


def verify(tmp):
    start = perf_counter()
    info, x = screen.load(PIN)
    _, rq = screen.selected.load(screen.PIN)
    _, old, old_raw = proof.load(rank.encode.PIN)
    _, projected, _ = rank.pricing.load(rank.PRICES)
    position, digest = proof.kernel.slots(old["digest"], x["digest"])
    eq, move, physical, inherited = fresh_equations(rq, x, position, old, digest)
    sid, shift = rq["sid"][eq], rq["shift"][eq]
    require((np.diff(sid) >= 0).all(), "unsorted native projection")
    active, slots = np.unique(position, return_inverse=True)
    slots = slots.ravel().astype(np.int32)
    links = np.searchsorted(active, physical)
    prefix = int(np.searchsorted(active, len(old["digest"])))
    ready = perf_counter()
    stream, starts = proof.replay(tmp / "witness.i32", sid, shift, move, digest[physical])
    grid = proof.observed_search.catalogue()
    group = np.searchsorted(grid.off, sid, side="right") - 1
    formula = grid.formula[group].astype(np.int16) + scan.source.law.DELTA[shift]
    require(proof.drawings.formula_matches(stream, starts, formula, np.arange(len(eq))), "formula mismatch")
    old_stream, old_sizes = proof.drawings.trim(old_raw, old["offset"], active[:prefix])
    chosen = np.full(len(active), -1, np.int32)
    chosen[links] = np.arange(len(links))
    require((chosen[prefix:] >= 0).all(), "new product without replay")
    new_stream, new_sizes = proof.drawings.trim(stream, starts, chosen[prefix:])
    all_raw = np.r_[old_stream, new_stream]
    ptr = np.r_[0, np.cumsum(np.r_[old_sizes, new_sizes])]
    require(
        scan.previous._matches(stream, starts, all_raw, ptr, links),
        "two paths disagree on exact chemical identity",
    )
    replayed = perf_counter()
    listed, diagnostics = catalogue(grid, digest[active], all_raw, ptr)
    skeleton = np.r_[
        projected["skeleton"][active[:prefix]], export.skeletons(new_stream, ptr[prefix:] - ptr[prefix])
    ]
    require(skeleton.all() and len(skeleton) == len(active), "unverified structural skeleton")
    high = x["counts"][:, -1] >= 4
    frequent = np.unique(slots[high & ~listed[slots]])
    ambiguity = np.zeros(len(active), bool)
    if len(frequent):
        table = scan.source.catalogue._read("skel")
        need = np.unique(skeleton[frequent])
        db, key = contacts.contacts(table[: grid.off[-1]], need)
        group = np.searchsorted(grid.off, db, side="right") - 1
        keep = (db < grid.off[group] + grid.reps[group]) & ~np.isin(
            db, proof.observed_search.exclusions("test")
        )
        ambiguity[frequent] = np.isin(skeleton[frequent], need[key[keep]])
        diagnostics.update(
            candidates=len(frequent), possible_aliased=int(ambiguity.sum()), db=int(keep.sum())
        )
    diagnostics.update(
        positions=int(listed[slots].sum()), high=int(high.sum()), unlisted=int((high & ~listed[slots]).sum())
    )
    path, archive = tmp / "extra.i32", tmp / "verified.npz"
    with path.open("xb") as f:
        require(f.write(new_stream) == new_stream.nbytes, "truncated graph stream")
    with archive.open("xb") as f:
        np.savez(
            f,
            slots=slots,
            active=active,
            offset=ptr,
            digest=digest[active],
            skeleton=skeleton,
            listed=listed,
            ambiguous=ambiguity,
        )
    report = dict(
        binding=binding(),
        owners=info["owners"],
        paths=len(x["request"]),
        positions=len(slots),
        inherited=inherited,
        replay=len(eq),
        prefix=prefix,
        physical=len(active),
        stored=len(active) - prefix,
        audit=diagnostics,
        sha=io.digest(archive),
        stream=io.digest(path),
        load_s=ready - start,
        replay_s=replayed - ready,
        verify_s=perf_counter() - replayed,
    )
    for p in (archive, path):
        require(not (ROOT / p.name).exists(), "previously sealed")
        p.rename(ROOT / p.name)
    return report


def load(pin):
    doc = read_receipt(ROOT / "verified.json", pin)
    require(doc["binding"] == binding(), "changed visibility law")
    with np.load(checked(ROOT / "verified.npz", doc["sha"]), allow_pickle=False) as f:
        rows = dict(f)
    require(
        len(rows["slots"]) == doc["positions"]
        and len(rows["digest"]) == doc["physical"]
        and len(rows["offset"]) == doc["physical"] + 1,
        "untrusted physical length",
    )
    return doc, rows


def raw(doc, rows):
    _, old, old_raw = proof.load(rank.encode.PIN)
    selected = rows["active"][: doc["prefix"]]
    prefix, sizes = proof.drawings.trim(old_raw, old["offset"], selected)
    tail = np.memmap(checked(ROOT / "extra.i32", doc["stream"]), mode="r", dtype="<i4")
    require(
        len(prefix) + len(tail) == rows["offset"][-1]
        and np.array_equal(sizes, np.diff(rows["offset"])[: doc["prefix"]])
        and np.array_equal(old["digest"][selected], rows["digest"][: doc["prefix"]]),
        "different inherited positions",
    )
    return np.r_[prefix, tail]


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT) as tmp, usage.Scope() as scope:
        doc = verify(Path(tmp))
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k != "binding"})
    io.stamp(ROOT / "verified.json", doc)
