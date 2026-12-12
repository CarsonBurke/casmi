"""Whole-graph local recurrence and signed K1/K2 ion support on blind assemblies."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure import certify, pickled
from scripts.discovery import counterjoin_pairs as source
from scripts.discovery import observed_bridge
from scripts.discovery import rel_completion_placement_evidence as evidence
from scripts.discovery import valence_exchange_score as sealed
from scripts.discovery import valence_junction as fit
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_valence_law_20261212")
EXCHANGE = "a4cb7e47658ebb20a2b6502a4b5cdda5fe62b3c9601e26e00a262b5f9adfbb3d"
io = sealed.src.io
DEPTH = 4
TERMS = 6
WIDTH = 1 + DEPTH * TERMS + evidence.WIDTH


def binding():
    return dict(
        role=sealed.src.ROLE,
        exchange=EXCHANGE,
        control=sealed.src.transfer.PRICES,
        fit=fit.ISSUE,
        donor=source.PIN,
        ions=fit.rel_ions.FIT,
        archive=fit.audit.bank.ARCHIVE,
        code=digest(__file__),
        kernels={
            m.__name__: digest(m.__file__)
            for m in (sealed, evidence, evidence.match, certify, observed_bridge)
        },
        promotion=False,
    )


@njit(cache=True, inline="always")
def slot(keys, tag):
    mask = len(keys) - 1
    j = np.int64(tag & np.uint64(mask))
    while keys[j] and keys[j] != tag:
        j = (j + 1) & mask
    return j


@njit(cache=True)
def contexts(z, e, o, keys, counts, side, create, out):
    current = z.astype(np.uint64)
    nxt = np.empty_like(current)
    for level in range(DEPTH):
        for i in range(len(z)):
            nxt[i] = certify._mix(current[i])
        for j in range(len(e)):
            a, b = e[j]
            bond = np.uint64(o[j]) << np.uint64(56)
            nxt[a] += certify._mix(current[b] ^ bond)
            nxt[b] += certify._mix(current[a] ^ bond)
        smallest = second = np.inf
        seen = rare = 0
        total = tail = 0.0
        for i in range(len(z)):
            k = certify._mix(nxt[i] ^ np.uint64(level + 1))
            if k == 0:
                raise ValueError("invalid empty key")
            p = slot(keys, k)
            if create:
                keys[p] = k
                counts[p, side] += 1
            else:
                n = counts[p, side] if side < 2 else counts[p, 0] + counts[p, 1]
                if side == 2:
                    n *= 0.5
                x = np.log1p(n)
                if x < smallest:
                    smallest, second = x, smallest
                elif x < second:
                    second = x
                seen += n > 0
                rare += n < 5
                total += x
                tail += 1 / (n + 1.0)
        if not create:
            pos = 1 + level * TERMS
            out[pos] = smallest
            out[pos + 1] = second if len(z) > 1 else smallest
            out[pos + 2] = len(z) - seen
            out[pos + 3] = rare
            out[pos + 4] = total
            out[pos + 5] = tail
        nxt, current = current, nxt


@njit(cache=True, nogil=True)
def learn(rows, side, ao, atoms, bo, edges, flags):
    keys = np.zeros(1 << 23, np.uint64)
    counts = np.zeros((len(keys), 2), np.int32)
    unused = np.empty(0, np.float32)
    for q, j in enumerate(rows):
        atom = atoms[ao[j] : ao[j + 1]]
        z = np.empty(len(atom), np.int64)
        for i in range(len(z)):
            z[i] = (
                pickled.ATOMIC_NUMBERS[atom[i, 0]] + ((16 + int(atom[i, 3])) << 8) + (int(atom[i, 2]) << 13)
            )
        a, b = bo[j], bo[j + 1]
        contexts(z, edges[a:b], flags[a:b, 0], keys, counts, 1 - side[q], True, unused)
    return keys, counts


def vocabulary():
    table = fit.audit.va.load(fit.audit.bank.ARCHIVE)
    samples = source.load()
    require(np.array_equal(table["owners"], samples["owners"]), "changed donor axis")
    rows = samples["rows"]
    order = np.argsort(rows)
    c = fit.io.model.store_columns()
    require(not c["status"][rows].any(), "missing training graphs")
    vocab = learn(
        rows[order],
        table["route"][order],
        *(c[k] for k in ("atom_off", "atom", "bond_off", "bond", "bond_feat")),
    )
    cache.release_random()
    return vocab, table["route"], table["owners"]


@njit(cache=True, nogil=True)
def project(data, off, ids, peaks, carriers, keys, counts, side, out):
    available = np.any(peaks[:, 0] > 0)
    ref = evidence.index(peaks, carriers)
    for j, row in enumerate(ids):
        code = data[off[row] : off[row + 1]]
        n = code[0]
        z = code[1 : n + 1].astype(np.int64) & ((1 << 18) - 1)
        edges = code[n + 1 :]
        e = np.empty((len(edges), 2), np.int64)
        o = np.empty(len(edges), np.int64)
        for i, v in enumerate(edges):
            edge, o[i] = divmod(v, certify.BOND_LABELS)
            e[i, 0], e[i, 1] = divmod(edge, n)
        contexts(z, e, o, keys, counts, side, False, out[j])
        if available:
            adj = certify.csr_of(n, e, np.arange(len(e)))
            evidence.measure(evidence.tree(z, e, o, adj), ref, peaks, out[j, -evidence.WIDTH :])


def train(route, owners):
    tape = fit.issue.load(fit.ISSUE)
    who = tape["who"]
    ions = fit.rel_ions.load_fit()
    require(np.array_equal(ions.owners, owners), "wrong FIT observations")
    loc = tape["refs"].reshape(len(who), -1)
    live = loc >= 0
    ids = loc[live]
    require(np.array_equal(tape["maker"][ids, 0], np.repeat(route[who], live.sum(1))), "wrong donor group")
    return (
        tape["data"],
        tape["off"],
        np.r_[0, live.sum(1).cumsum()],
        ids,
        tape["price"].reshape(live.shape)[live],
        ions.values[who],
        route[who],
        who,
    )


def test():
    owner = sealed.src
    doc = read_receipt(owner.ROOT / "prices.json", EXCHANGE)
    require(doc["code"] == digest(sealed.__file__), "changed transfer")
    receipt, x = sealed.ledger(doc["proposals"])
    raw = np.memmap(checked(owner.ROOT / "proposals" / "data", receipt["data"]), mode="r", dtype=np.int32)
    native = io.load(owner.ROOT / "scores.npz", doc["scores"]).native
    db, _ = owner.transfer.incumbent.inputs.catalogue(owner.ROLE)
    require(receipt["owners"] == sha(db.owners), "different development queries")
    return (
        raw,
        x.off,
        x.ptr,
        np.arange(len(native), dtype=np.int32),
        native,
        db.values[x.rows],
        np.full(len(x.rows), 2, np.uint8),
        x.rows,
    )


def project_role(role, folder, route, owners, carriers, vocab):
    a = perf_counter()
    data, off, ptr, ids, z, peaks, side, rows = train(route, owners) if role == "fit" else test()
    out = np.zeros((len(ids), WIDTH), np.float32)
    out[:, 0] = z

    def task(i):
        sl = slice(ptr[i], ptr[i + 1])
        project(data, off, ids[sl], peaks[i], carriers, *vocab, int(side[i]), out[sl])

    first = np.arange(0, len(rows), 64)
    rest = np.setdiff1d(np.arange(len(rows)), first)
    with ThreadPoolExecutor(grant()) as pool:
        task(first[0])
        t = perf_counter()
        list(pool.map(task, first[1:]))
        profile = perf_counter() - t
        print(role, "profile", profile, "setup", t - a, flush=True)
        require(profile < 1.65, "excess projection estimate")
        list(pool.map(task, rest))
    require(np.isfinite(out).all(), "nonfinite feature")
    result = dict(
        rows=sha(rows),
        profile=profile,
        offers=len(out),
        payload=io.save(folder / (role + ".npz"), x=out, rows=rows, ptr=ptr),
        elapsed=perf_counter() - a,
    )
    print(role, result, flush=True)
    return result


def run(folder):
    start = perf_counter()
    vocab, route, owners = vocabulary()
    carriers = observed_bridge.carriers()
    require(np.array_equal(carriers, evidence.match.carriers()), "changed ion table")
    setup = perf_counter() - start
    counts = int(np.count_nonzero(vocab[0]))
    print("index", counts, setup, flush=True)
    require(counts < len(vocab[0]) // 2, "dense vocabulary")
    report = {}
    for role in ("fit", "prospective"):
        report[role] = project_role(role, folder, route, owners, carriers, vocab)
    return dict(binding=binding(), reports=report, vocabulary=counts, setup=setup)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "evidence"
        folder.mkdir()
        io.publish(folder / "receipt.json", scope, **run(folder))
        folder.rename(ROOT / "evidence")
