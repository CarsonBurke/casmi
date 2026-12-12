"""Read only nominated public train measurements, verify each, then screen complete identities."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

SCHEMA = "casmi.reference.mounted.1"
WIDTH = 8192


def require(ok, why):
    if not ok:
        raise ValueError(why)


def signatures(off, mz, power):
    """Pin both physical arrays. Widths and ordinals are signed separately."""
    x = memoryview(mz)
    y = memoryview(power)
    result = np.empty(len(off) - 1, "V16")
    for i, (a, b) in enumerate(zip(off[:-1], off[1:], strict=True)):
        h = hashlib.blake2b(x[a:b], digest_size=16)
        h.update(y[a:b])
        result[i] = h.digest()
    return result


def gather(off, rows):
    n = off[rows + 1] - off[rows]
    stop = n.cumsum(dtype=np.int64)
    index = np.repeat(off[rows] - stop + n, n)
    index += np.arange(len(index))
    return index


def hydrate(index, selected, sidecar, train, clean):
    """Return a sparse physical axis, preserving all identity and acquisition addresses."""
    chosen = np.zeros(len(index.pmz), bool)
    chosen[selected] = True
    length = np.diff(index.off)
    off = np.r_[np.int64(0), (length * chosen).cumsum(dtype=np.int64)]
    mz = np.empty(off[-1], np.float64)
    power = np.empty(off[-1], np.float32)
    origin = sidecar.ordinal
    local = np.flatnonzero(origin < 0)
    keep = chosen[local]
    dest = gather(off, local[keep])
    src = gather(sidecar.off, np.flatnonzero(keep))
    mz[dest] = sidecar.mz[src]
    power[dest] = sidecar.power[src]
    used = np.flatnonzero(chosen & (origin >= 0))
    order = used[np.argsort(origin[used])]
    ordinal = origin[order]
    if len(ordinal):
        pf = pq.ParquetFile(train, memory_map=True, pre_buffer=False)
        require(ordinal[-1] < pf.metadata.num_rows and (np.diff(ordinal) > 0).all(), "invalid train ordinals")
        fields = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]
        offset = 0
        last = 0
        for batch in pf.iter_batches(batch_size=WIDTH, columns=fields, use_threads=False):
            end = offset + len(batch)
            next_row = int(np.searchsorted(ordinal, end))
            if next_row > last:
                pos = order[last:next_row]
                measured = batch.take(ordinal[last:next_row] - offset)
                x, y, pmz = (measured[k] for k in fields)
                a = x.offsets.to_numpy().astype(np.int64)
                require(
                    np.array_equal(a, y.offsets.to_numpy())
                    and np.array_equal(pmz.to_numpy(), index.pmz[pos]),
                    "changed mounted precursor",
                )
                b, m, p = clean(a, x.values.to_numpy(), y.values.to_numpy(), pmz.to_numpy())
                require(np.array_equal(np.diff(b), length[pos]), "changed spectrum widths")
                target = gather(off, pos)
                mz[target] = m
                power[target] = p
                last = next_row
            if last == len(order):
                break
            offset = end
        require(last == len(order), "incomplete train projection")
    sizes = length[chosen]
    check = signatures(np.r_[np.int64(0), sizes.cumsum(dtype=np.int64)], mz, power)
    require(np.array_equal(check, sidecar.digest[chosen]), "changed mounted measurements")
    return SimpleNamespace(**{**vars(index), "off": off, "mz": mz, "power": power})


def prepare(root, pin, test, train=None):
    from measured import _runtime as runtime

    root = Path(root)
    path = root / "mounted.json"
    require(runtime.digest(path) == pin, "unknown mounted program")
    doc = json.loads(path.read_bytes())
    require(doc["schema"] == SCHEMA, "unknown mounted schema")
    for name, value in doc["files"].items():
        require(runtime.digest(root / name) == value, "reference integrity failure")

    def read(name):
        with np.load(root / name, allow_pickle=False) as f:
            return SimpleNamespace(**dict(f))

    index = read("records.npz")
    sidecar = read("sidecar.npz")
    index.by_key = np.argsort(index.identity, kind="stable")
    index.is_neg = index.mode < 0
    index.precursor_mz = index.pmz
    query = runtime.observations(test)
    nominations = runtime.nominations(index, query, np.ones(len(index.pmz), bool))
    selected = np.unique(nominations.all_rows)
    train = Path(test).with_name("train.parquet") if train is None else train
    sparse = hydrate(index, selected, sidecar, train, runtime.corpus.clean_peaks)
    return SimpleNamespace(
        index=sparse, law=read("law.npz"), query=query, nominations=nominations, selected=selected
    )


def attach(assets, bank):
    from measured import _runtime as runtime

    index, q = assets.index, assets.query
    table = runtime.measure(index, q)
    base = runtime.scores(table, assets.law.weight)
    safe = runtime.constrained(table, base, assets.law)
    slots = runtime.address(index, table, bank)
    return SimpleNamespace(
        measurements=table, raw=base, safe=safe, ids=table.ids, keys=index.key[table.key], edges=slots
    )


def build(root, pin, bank, grid, test, train=None):
    del grid
    return attach(prepare(root, pin, test, train), bank)
