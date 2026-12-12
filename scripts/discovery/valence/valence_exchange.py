"""Recombine measured branch support across active hypotheses. No labels or condition masks."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.chem import ELECTRON, ELEMENT_MASSES
from casmi.compile_cache import grant
from casmi.inverse import local_contacts
from casmi.structure import certify, pickled
from scripts.discovery import inverse_writer_absent as splitter
from scripts.discovery import observed_sites, observed_writer_control, observed_writer_inventory
from scripts.discovery import valence_assembly_products as prod
from scripts.discovery import valence_transfer as transfer
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_valence_exchange_20261212")
ROLE = "prospective"
io = transfer.writer
search = prod.s
caps = search.caps
K = 256
MIN = 3
QUOTAS = (1536, 768, 384)
LIMITS = (512, 256, 64, 128)


def binding():
    return dict(
        role=ROLE,
        control=transfer.PRICES,
        render=transfer.RENDER[ROLE],
        bank=caps.BANK,
        archive=caps.market.ARCHIVE,
        sources={
            m.__name__: digest(m.__file__) for m in (prod, prod.g, search, splitter, transfer, local_contacts)
        },
        code=digest(__file__),
        graph=observed_writer_control.GRAPH,
        promotion=False,
    )


def inputs():
    db, x, p = transfer.incumbent.sealed(ROLE, transfer.PRICES)
    require(len(db.owners) == 1438, "changed development role")
    render = read_receipt(io.ROOT / ROLE / "render.json", transfer.RENDER[ROLE])
    m = io.load(io.ROOT / ROLE / "columns.npz", render["graph"])
    sid = np.unique(db.sid[db.sid >= 0])
    # All SIDs are already admitted in the signed slate.
    ctrl = observed_writer_control
    base = observed_writer_inventory.join(
        observed_sites.ordered(ctrl.mount.CATALOGUE / "graph", sid, ctrl.GRAPH)
    )
    addr = np.column_stack(
        (
            np.where(db.sid >= 0, np.searchsorted(sid, db.sid), -1),
            np.where(x.index > 0, x.index - 1 + len(sid), -1),
        )
    )
    c = observed_writer_inventory.join([(None, base), (None, vars(m))])
    require(not c["status"].any() and (addr[np.isfinite(p.external)] >= 0).all(), "missing native positions")
    raw = tuple(c[k] for k in ("atom_off", "atom", "bond_off", "bond", "bond_feat"))
    return raw, addr, p, db.values, sha(db.owners)


def compatible(v):
    return (v[:, :10] < (1 << caps.WIDTHS)).all(1) & (v[:, 10:] == 0).all(1) & (v >= 0).all(1)


def hubs():
    table = caps.va.load(caps.market.ARCHIVE)
    bank = caps.market.load(caps.BANK)
    archive = transfer.directory(table, bank)
    ix = np.flatnonzero(np.isin(bank["arity"], (2, 3)) & compatible(bank["inventory"]))
    keys = bank["keys"][ix]
    freq = bank["counts"][:, ix].sum(0)
    off = table["off"]
    length = off[keys + 1] - off[keys]
    ends = length.cumsum()
    rows = np.arange(ends[-1]) + np.repeat(off[keys] - ends + length, length)
    return archive, (
        table["data"][rows],
        np.r_[0, ends],
        caps.formula(bank["inventory"][ix, :16]),
        bank["arity"][ix],
        0.5 * np.log1p(freq),
    )


@njit(cache=True, nogil=True)
def branches(columns, index, weights, composition, hubs, archive):
    ao, atoms, bo, bond, feat = columns
    raw, ptr, _, _, _ = hubs
    # Owner-local exact equality. Negative sentinel marks an empty collision list.
    first = {np.uint64(0): np.int64(-1)}
    after = []
    parts = []
    tally = []
    last = []
    freq = []
    formula = []
    incumbents = []
    heavy = composition.sum() - composition[1]
    for j, row in enumerate(index):
        atom = atoms[ao[row] : ao[row + 1]]
        ends = bond[bo[row] : bo[row + 1]]
        flags = feat[bo[row] : bo[row + 1]]
        if len(atom) == heavy:
            code = local_contacts.graph_code(atom, ends, flags)
            if len(code):
                incumbents.append(code.astype(np.int32))
        for part, count in splitter.halves(atom, ends, flags, 1, heavy - 1, composition):
            tag = certify.digest(part)
            i = first.get(tag, -1)
            while i >= 0:
                if np.array_equal(part, parts[i]):
                    break
                i = after[i]
            if i < 0:
                charge = 0
                for v in part[1 : part[0] + 1]:
                    charge += ((v >> 8) & 31) - 16
                if charge:
                    continue
                i = len(parts)
                parts.append(part)
                after.append(first.get(tag, -1))
                first[tag] = i
                tally.append(0.0)
                last.append(-1)
                formula.append(count)
                known = transfer.lookup(part, archive[0], archive[1], archive[2], archive[3])
                freq.append(archive[4][known] if known >= 0 else 0)
            if last[i] != j:
                tally[i] += weights[j]
                last[i] = j
    total = len(raw)
    for part in parts:
        total += len(part)
    data = np.empty(total, np.int32)
    off = np.empty(len(ptr) + len(parts), np.int64)
    data[: len(raw)] = raw
    off[: len(ptr)] = ptr
    comp = np.empty((len(parts), 16), np.int32)
    for i, part in enumerate(parts):
        lo = off[len(ptr) - 1 + i]
        off[len(ptr) + i] = lo + len(part)
        data[lo : lo + len(part)] = part
        comp[i] = formula[i]
    width = 4 * heavy + 2
    old = np.zeros((len(incumbents), width), np.int32)
    for i, key in enumerate(incumbents):
        if len(key) >= width:
            raise ValueError("oversize starting key")
        old[i, : len(key)] = key
        old[i, -1] = len(key)
    return data, off, comp, np.array(tally), np.array(freq), old


@njit(cache=True, nogil=True)
def draw(data, off, old, direct, paired, triple, budget):
    width = old.shape[1]
    n = len(old)
    total = n + 2 * budget
    tags = np.empty(total, np.uint64)
    block = np.empty((total, width), np.int32)
    block[:n] = old
    for j in range(n):
        tags[j] = certify.digest(old[j, : old[j, -1]])
    counts = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.empty_like(counts)
    out = np.zeros((2 * budget, prod.g.WIDTH), np.uint8)
    skeleton = np.empty(2 * budget, np.uint64)
    origin = np.empty(2 * budget, np.int8)
    cursor = np.zeros(3, np.int32)
    used = n
    for arm in range(2):
        accepted = 0
        while accepted < budget:
            mode = 0
            if arm:
                if cursor[1] // 2 >= len(paired) and cursor[2] // 6 >= len(triple):
                    break
                mode = 2 if accepted % 3 == 2 else 1
                if cursor[mode] // (2 if mode == 1 else 6) >= (len(paired) if mode == 1 else len(triple)):
                    mode = 3 - mode
            offers = direct if mode == 0 else (paired if mode == 1 else triple)
            turns = (1, 2, 6)[mode]
            j, t = divmod(cursor[mode], turns)
            if j == len(offers):
                break
            cursor[mode] += 1
            src = offers[j]
            if src[1] < 0:
                cursor[mode] = len(offers) * turns
                continue
            recipe = src.copy()
            for k in range(3):
                recipe[1 + k] = src[prod.ROTATIONS[t, k]]
            z, e, o = prod.g.assemble(data, off, recipe)
            key = local_contacts.law.code(z, e, o).astype(np.int32)
            if not len(key):
                continue
            if len(key) >= width:
                raise ValueError("oversize new drawing")
            h = certify.digest(key)
            seen = False
            for k in range(used):
                if tags[k] == h and block[k, -1] == len(key) and np.array_equal(block[k, : len(key)], key):
                    seen = True
                    break
            if seen:
                continue
            sk = certify.skeleton_certificate(z & 255, e)
            skeleton[used - n] = certify.digest(sk) if len(sk) else np.uint64(0)
            origin[used - n] = mode
            tags[used] = h
            block[used, : len(key)] = key
            block[used, -1] = len(key)
            prod.g.descriptor.encode(z, e, o, out[used - n], counts, touched)
            used += 1
            accepted += 1
    raw = np.empty(block[n:used, -1].sum(), np.int32)
    start = 0
    for j in range(n, used):
        length = block[j, -1]
        raw[start : start + length] = block[j, :length]
        start += length
    return (
        raw,
        block[n:used, -1].copy(),
        skeleton[: used - n].copy(),
        origin[: used - n].copy(),
        out[: used - n].copy(),
    )


def votes(prices):
    """Rank each active source independently. A second witness in a source has diminishing weight."""
    live = np.isfinite(prices)
    z = prices.reshape(3, -1)
    ranks = np.argsort(np.argsort(-z, kind="stable"), kind="stable").ravel()
    return np.where(live, (1 + ranks) ** (-0.5), 0.0)


def propose(columns, address, chemistry, ions, z, bank, budget=K):
    archive, core = bank
    live = np.isfinite(z)
    empty = (
        np.empty(0, np.int32),
        np.empty(0, np.int32),
        np.empty(0, np.uint64),
        np.empty(0, np.int8),
        np.empty((0, prod.g.WIDTH), np.uint8),
    )
    if not live.any():
        return empty, 0
    target = chemistry[z.argmax()]
    if not compatible(target[None])[0] or target.sum() - target[1] < 6:
        return empty, 0
    value = caps.formula(target[None])[0]
    data, off, v, tally, frequency, old = branches(
        columns, address[live], votes(z)[live], target, core, archive
    )
    count = len(tally)
    if not count:
        return empty, 0
    size = v.sum(1) - v[:, 1]
    masses = v @ ELEMENT_MASSES
    evidence = transfer.junction.marks(
        ions[None],
        np.zeros(count, np.int32),
        np.column_stack((masses, target @ ELEMENT_MASSES - masses)),
        ELEMENT_MASSES[1],
        ELECTRON,
    )
    totals = np.bincount(size, weights=tally)
    # Reduce the advantage of many occurrences at the smallest sizes.
    vote = np.log(tally) - 0.65 * np.log(totals[size])
    support = vote + 0.18 * np.log1p(frequency) + 0.45 * (evidence[:, 0] + evidence[:, 4])
    _, ptr, mass, arity, prior = core
    head = np.flatnonzero(caps.subset(value, mass) & (mass < value))
    ids = np.r_[head, np.arange(count) + len(ptr) - 1].astype(np.int32)
    degrees = np.r_[arity[head], np.ones(count, np.int16)]
    score = np.r_[prior[head], support]
    packed = np.r_[mass[head], caps.formula(v)]
    rank = np.argsort(-score, kind="stable")
    slate = search.scan(
        value,
        search.index(packed),
        ids[rank],
        degrees[rank],
        packed[rank],
        data[off[ids[rank]]],
        score[rank],
        QUOTAS,
        LIMITS,
    )
    return draw(data, off, old, *slate, budget), count


def run(folder):
    start = perf_counter()
    columns, addresses, p, ions, owners = inputs()
    bank = hubs()
    began = perf_counter()
    first = np.arange(0, len(addresses), 64)
    remaining = np.setdiff1d(np.arange(len(addresses)), first)
    rows = np.r_[first, remaining]

    def issue(i):
        return propose(columns, addresses[i], p.formula[p.group[i]], ions[i], p.external[i], bank)

    records = []
    with (
        ThreadPoolExecutor(grant()) as pool,
        (folder / "data").open("xb") as raw,
        (folder / "bits").open("xb") as bits,
    ):
        for batch in (first, remaining):
            for out, count in pool.map(issue, batch):
                data, lengths, sk, mode, packed = out
                data.tofile(raw)
                packed.tofile(bits)
                records.append((lengths, sk, mode, count))
            if batch is first:
                elapsed = perf_counter() - began
                print(
                    "profile",
                    len(first),
                    sum(len(t[0]) for t in records),
                    elapsed,
                    "setup",
                    began - start,
                    flush=True,
                )
                require(elapsed < 42, "unexpected specialization or projection cost")
    lengths, sk, mode, count = zip(*records, strict=True)
    off = np.r_[0, np.concatenate(lengths).cumsum()]
    ptr = np.r_[0, np.cumsum([len(t) for t in lengths])]
    require(
        off[-1] * 4 == (folder / "data").stat().st_size
        and ptr[-1] * prod.g.WIDTH == (folder / "bits").stat().st_size,
        "incomplete projection",
    )
    mode = np.concatenate(mode)
    return dict(
        binding=binding(),
        owners=owners,
        profile=elapsed,
        setup=began - start,
        elapsed=perf_counter() - start,
        counts=np.bincount(mode).tolist(),
        bits=digest(folder / "bits"),
        data=digest(folder / "data"),
        ledger=io.save(
            folder / "ledger.npz",
            rows=rows,
            off=off,
            ptr=ptr,
            mode=mode,
            sk=np.concatenate(sk),
            count=np.array(count),
        ),
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "stage"
        folder.mkdir()
        result = run(folder)
        print(result, flush=True)
        io.publish(folder / "receipt.json", scope, **result)
        folder.rename(ROOT / "proposals")
