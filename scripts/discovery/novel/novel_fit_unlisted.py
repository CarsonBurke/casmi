"""Full-catalogue reverse legality on all genuinely unindexed FIT owners and formula-matched omissions."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import local_contacts
from casmi.inverse import novel_full_support as kernel
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_fit_contacts as source
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_novel_fit_unlisted_20261212")
PIN = "0536746635c071f9e58c4dc4f79c152a9c054ef2797a95c0b51cda23611aea74"
fit = source.fit


def binding():
    return dict(
        role="fit",
        training_labels_only=True,
        allow_evaluation=False,
        allow_promotion=False,
        parents=PIN,
        shift=fit.CONTACTS,
        policy=source.binding(),
        operator=io.digest(__file__),
        kernel=io.digest(kernel.__file__),
        selector=io.digest(local_contacts.__file__),
    )


def load(pin):
    doc = read_receipt(ROOT / "receipt.json", pin)
    require(doc["binding"] == binding(), "foreign FIT support")
    with np.load(checked(ROOT / "labels.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


def spans(n):
    return [slice(i, i + 64) for i in range(0, n, 64)]


def order(rows):
    return rows[np.lexsort(rows[:, 2::-1].T)]


def produce(pool, selected, rows, graph, native):
    t = perf_counter()

    def emit(s):
        return kernel.enumerate_keys(selected[s], rows, *native)

    jobs = spans(len(selected))
    head = emit(jobs[0])
    warm = perf_counter()
    sizes, data, failed = zip(head, *pool.map(emit, jobs[1:]), strict=True)
    keys, actions = np.concatenate(data).T
    done = perf_counter()
    distinct = np.unique(keys)
    table = source.DigestStore()
    table.check()
    sid, slot = local_contacts.contacts(table.identity[: graph.off[-1]], distinct, bits=22)
    group = np.searchsorted(graph.off, sid, side="right") - 1
    flags = source.catalogue._read("flags")
    require(
        io.digest(source.catalogue.ISO / "flags.npy") == source.provider.prior.provenance(False)["flags"],
        "changed public flags",
    )
    live = (
        (sid < graph.off[group] + graph.reps[group])
        & ((flags[sid] & source.isomers.RADICAL) == 0)
        & ~np.isin(sid, source.exclusions([]))
    )
    owner, physical, which = kernel.expand(
        np.concatenate(sizes), selected, keys, distinct, sid[live], slot[live]
    )
    looked = perf_counter()
    report = dict(
        actions=len(keys),
        refused=sum(failed),
        distinct=len(distinct),
        matched=len(sid),
        admitted=int(live.sum()),
        placements=len(which),
        compile_s=warm - t,
        bulk_s=done - warm,
        lookup_s=looked - done,
    )
    print("scan", report, flush=True)
    return report, owner, physical, actions[which], flags


def verify(pool, owner, sid, actions, rows, truth, cols, native):
    good = np.flatnonzero((sid != truth[owner]) & (cols["status"][sid] == 0))

    def read(s):
        i = good[s]
        return kernel.verify(owner[i], sid[i], actions[i], rows, *native)

    jobs = spans(len(good))
    parts = [read(jobs[0])]
    for i in range(1, len(jobs), 40):
        parts.extend(pool.map(read, jobs[i : i + 40]))
        cache.release_random()
    raw = np.concatenate(parts)
    unique = np.unique(raw[raw[:, 3] >= 0], axis=0)
    require(len(np.unique(unique[:, :3], axis=0)) == len(unique), "ambiguous native route")
    return unique, dict(
        hidden_or_unreadable=len(owner) - len(raw), collision=int((raw[:, 3] < 0).sum()), edges=len(unique)
    )


def support(contacts, skeleton, shift):
    owner, sid = contacts[:, :2].T

    def width(ids):
        k = np.lexsort((ids, owner))
        choose = np.r_[True, (owner[k][1:] != owner[k][:-1]) | (ids[k][1:] != ids[k][:-1])]
        return np.bincount(owner[k[choose]], minlength=fit.source.N)

    return np.column_stack([width(sid), width(skeleton), width(shift)])


def details(choices, full, old, h):
    data = {}
    for k, i in choices.items():
        data[k] = dict(
            n=len(i),
            physical=int(full[i, 0].sum()),
            count={str(n): (full[i] >= n).sum(0).tolist() for n in (1, 2, 3, 4, 5, 10, 20)},
            public={str(n): int((old[i, 1] >= n).sum()) for n in (1, 2, 3, 4, 5, 10, 20)},
            h=int(h[i].sum()),
            extra=int(((full[i, 0] > 0) & ~h[i]).sum()),
            extra_vs_public_and_h=int(((full[i, 0] > 0) & (old[i, 0] == 0) & ~h[i]).sum()),
            combined=int(((full[i, 0] > 0) | h[i]).sum()),
        )
    return data


def issue(root):
    begin = perf_counter()
    _, prior = source.load(PIN)
    bank, rows, truth, y, side = source.labels()
    require(
        np.array_equal(prior["owners"], bank.owners)
        and np.array_equal(prior["indexed"], y.indexed)
        and np.array_equal(prior["side"], side),
        "wrong supervised owners",
    )
    pairs = kernel.matched(bank.group, y.indexed)
    selected = np.union1d(np.flatnonzero(~y.indexed), pairs[:, 1])
    grid = source.inventory.catalogue()
    cols = io.model.store_columns()
    native = tuple(cols[k] for k in source.PARENT_COLUMNS[1:])
    ready = perf_counter()
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        scan, owners, sid, handles, flags = produce(pool, selected, rows, grid, native)
        before = perf_counter()
        matches, report = verify(pool, owners, sid, handles, rows, truth, cols, native)
    after = perf_counter()
    skeleton = source.catalogue._read("skel")[matches[:, 1]]
    require(skeleton.all(), "missing heavy skeleton")
    types = flags[matches[:, 1]]
    shift = kernel.products.parent.INDEX.ravel()[matches[:, 2]]
    public = (types & (source.isomers.LITERATURE | source.NATURAL)) != 0
    covered = prior["contacts"][np.isin(prior["contacts"][:, 0], selected)]
    require(np.array_equal(order(matches[public]), covered), "lossy public contrast")
    full = support(matches, skeleton, shift)
    old = support(covered, skeleton[public], shift[public])
    h = fit.source.load(fit.CONTACTS)
    previous = np.zeros(len(rows), bool)
    previous[h["pairs"][:, 0]] = True
    indexed = pairs[:, 1]
    natural = pairs[:, 0]
    choices = dict(unindexed=np.flatnonzero(~y.indexed), matched=natural, omitted=indexed)
    summary = details(choices, full, old, previous)
    design = np.column_stack(
        [old[:, 1] > 0, full[:, 1] > 0, full[:, 1] >= 2, full[:, 1] >= 4, full[:, 2] >= 2]
    ).astype(float)
    delta = design[natural] - design[indexed]
    _, ci = round_grade.intervals(bank.group[natural], delta[..., None], draws=8192)
    evidence = dict(
        delta=delta.mean(0).tolist(),
        simultaneous=ci[:, 0].tolist(),
        same_family=int((y.family[natural] == y.family[indexed]).sum()),
        formulas=len(np.unique(bank.group[natural])),
    )
    path = root / "labels.npz"
    with path.open("xb") as f:
        np.savez(
            f,
            source=selected,
            matched=pairs,
            contacts=matches,
            shift=shift.astype(np.int16),
            skeleton=skeleton,
            flags=types,
            full=full[selected],
            public=old[selected],
            h=previous[selected],
        )
    return dict(
        binding=binding(),
        sha=io.digest(path),
        setup_s=ready - begin,
        scan=scan,
        checks=report,
        verify_s=after - before,
        audit_s=perf_counter() - after,
        summary=summary,
        matched=evidence,
    )


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT.parent) as temporary:
        output = Path(temporary) / "out"
        output.mkdir()
        with usage.Scope() as scope:
            result = issue(output)
        result.update(process=usage.process(), scope=scope.report())
        print({k: v for k, v in result.items() if k != "binding"})
        io.stamp(output / "receipt.json", result)
        output.rename(ROOT)
