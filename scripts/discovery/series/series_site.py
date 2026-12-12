"""Symmetric exact site features on frozen candidate drawings. No query labels or scores."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure.pickled import ATOMIC_NUMBERS
from scripts.discovery import atom_literal_issue as literal
from scripts.discovery import series_site_index as db
from scripts.discovery import valence_guided_v13 as archive

io, ROOT, corpus = db.io, db.ROOT, db.links.corpus
PIN = "06ca009b17fa8fbc0eb1fb61ed98393ff443a8ec19f826c555aea305f595efc6"


def read():
    ref = json.loads(checked(ROOT / "site.json", PIN).read_bytes())
    io.require(
        ref["program"] == io.digest(db.__file__) and ref["gap"] > ref["upper"] and not ref["missing"],
        "unsafe parent exclusions",
    )
    x = io.load(ROOT / "site.npz", ref["payload"])
    return x.core, x.parent, x.identity, x.common


@njit(cache=True)
def unpack(i, ao, bo, atom, bond):
    z = np.empty(ao[i + 1] - ao[i], np.int64)
    for k in range(len(z)):
        v = atom[ao[i] + k]
        z[k] = ATOMIC_NUMBERS[v & 15] | (((v >> 11) & 31) << 8) | (((v >> 7) & 15) << 13)
    b = bond[bo[i] : bo[i + 1]]
    ends = np.empty((len(b), 2), np.int64)
    order = np.empty(len(b), np.int64)
    for k, v in enumerate(b):
        ends[k, 0], ends[k, 1] = v & 255, (v >> 8) & 255
        order[k] = (((v >> 16) - 1) & 3) + 1
    return z, ends, order


@njit(cache=True)
def count(z, e, o, core, parent, identity, common):
    if np.any((z & 255) == 1):
        return 0, 0, 0, 0, 0, 1
    word = corpus.law.code(z, e, o)
    if not len(word):
        return 0, 0, 0, 0, 0, 1
    drawing = corpus.digest(word)
    seen = set()
    donors = set()
    regular = total = bridges = removed = 0
    for a, b, _, _, cut in corpus.pairs(z, e, o):
        key = corpus.digest(a)
        group = corpus.digest(b)
        if (key, group) in seen:
            continue
        seen.add((key, group))
        start = np.searchsorted(core, key)
        live = False
        while start < len(core) and core[start] == key:
            p = parent[start]
            if identity[p] != drawing:
                live = True
                donors.add(p)
            else:
                removed += 1
            start += 1
        if live:
            total += 1
            bridges += int(cut >= 0)
            regular += int(group in common)
    return regular, total, len(donors), bridges, removed, 0


@njit(cache=True, nogil=True)
def score(ids, graph, index):
    result = np.empty((len(ids), 6), np.int32)
    for j, i in enumerate(ids):
        z, e, o = unpack(i, *graph)
        result[j] = count(z, e, o, *index)
    return result


def inputs():
    w = archive.menu.w1()
    owners, rows, _, loc, _ = archive.menu.literal(("smiles",))
    g = archive.store.load("w1", archive.store.PINS["w1"], w, device="cpu")
    from scripts.discovery import rel_completion_raw_lex

    q = rel_completion_raw_lex.raw("history")
    io.require(np.array_equal(owners, q.ids) and np.array_equal(owners, w.owners), "wrong W1 order")
    paths = ["atom_off", "bond_off", "atom", "bond"]
    graphs = [tuple(getattr(g, k).numpy() for k in paths)]
    contacts = [
        pl.DataFrame(
            {"smiles": rows["smiles"], "index": g.index.numpy().reshape(w.sid.shape)[loc]}
        ).with_columns(bank=pl.lit(0))
    ]
    depth = {"w1": np.diff(q.sparse[0])}
    data = literal.data
    spec = json.loads(checked(data.ROOT / "inputs.json", literal.INPUT).read_bytes())
    io.require(spec["archive"] == data.PREPARED and not spec["allow_evaluation"], "unauthorized panels")
    files = spec["files"]
    x = io.load(data.ROOT / "graphs.npz", files["graphs"])
    graphs.append(tuple(getattr(x, k) for k in paths))
    for name in data.PANELS:
        axis = io.load(data.ROOT / f"{name}.npz", files[name])
        slots = data.inputs.slots(name)
        io.require(np.array_equal(axis.owners[axis.owner], slots["qid"]), "slot mismatch")
        contacts.append(
            pl.DataFrame({"smiles": slots["smiles"], "index": axis.index}).with_columns(bank=pl.lit(1))
        )
        depth[name] = axis.depth
    return graphs, contacts, depth


def run(scope):
    index = read()
    graphs, contacts, depth = inputs()
    frame = pl.concat(contacts)
    io.require(frame["index"].min() > 0 and not frame["smiles"].null_count(), "missing graph")
    names = frame.unique(subset="smiles", keep="first", maintain_order=True).with_row_index("row")
    back = (
        frame.select("smiles")
        .join(names.select("row", "smiles"), on="smiles", how="left", maintain_order="left", validate="m:1")[
            "row"
        ]
        .to_numpy()
    )
    raw = np.zeros((len(names), 6), np.int32)
    print("distinct", len(names), flush=True)
    with ThreadPoolExecutor(grant()) as pool:
        for i, graph in enumerate(graphs):
            rows = names.filter(pl.col("bank") == i).sort("index")
            ids = rows["index"].to_numpy()
            parts = np.array_split(ids, max(1, len(ids) // 768))
            tasks = [pool.submit(score, chunk, graph, index) for chunk in parts]
            raw[rows["row"].to_numpy()] = np.concatenate([t.result() for t in tasks])
            print("done bank", i, flush=True)
    stats = {}
    result = {}
    at = 0
    for name, c in zip(depth, contacts, strict=True):
        value = raw[back[at : at + len(c)]]
        at += len(c)
        result[name] = value[:, :4]
        result[name + "_depth"] = depth[name]
        stats[name] = dict(
            n=len(c),
            removed=int(value[:, 4].sum()),
            refused=int(value[:, 5].sum()),
            common=int((value[:, 0] > 0).sum()),
            all=int((value[:, 1] > 0).sum()),
            names=io.sha(c["smiles"].to_numpy().astype("S")),
        )
        print(name, stats[name], flush=True)
    payload = io.save(ROOT / "site_scores.npz", **result)
    io.publish(
        ROOT / "site_scores.json",
        scope,
        payload=payload,
        stats=stats,
        index=PIN,
        program=io.digest(__file__),
        literal=literal.INPUT,
        physical=archive.store.PINS["w1"],
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
