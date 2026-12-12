"""Native directed edges in the same orientation as the immutable rate tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import trajectory_site_inputs as op
from scripts.discovery import (
    observed_bridge_issue,
    observed_physical_resolve,
    observed_sites,
    observed_two_channel,
    observed_two_channel_release,
    path_archive,
    path_reader_fit,
    rel_issue,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_trajectory_site_20261212")
RAW = ("history", "prospective")
TRAIN = ("fit", "receiver")
LITERAL = ("historical",)
ALL = (*RAW, *TRAIN, *LITERAL)


def contract(role):
    require(role in ALL, "invalid chemistry role")
    return dict(
        schema="casmi.physical.trajectory-site.v1",
        role=role,
        physical=dict(bridge=observed_physical_resolve.PIN, paths=observed_two_channel_release.PIN)
        if role in RAW
        else path_reader_fit.binding(role),
        graph=observed_bridge_issue.GRAPH_PIN if role not in LITERAL else "literal",
        producer=data.digest(__file__),
        code={m.__name__: data.digest(m.__file__) for m in (op, observed_sites, path_archive)},
        allow_promotion=False,
    )


def _inputs(role):
    if role in RAW:
        one = observed_physical_resolve.load(role)["products"]
        two = observed_two_channel.load(role, "products", bridge=one)
    elif role in TRAIN:
        _, cols, sites, _ = path_archive.manifest(role)
        menu = rel_issue.load_fit() if role == "fit" else rel_issue.load_receiver()
        sid = np.unique(menu.sid)
        require(
            data.sha(sid) == sites["distinct_ids"] and data.sha(menu.sid) == sites["ordered_ids"],
            "wrong physical positions",
        )
        take = [col for col in cols if col.path.name in ("whole", "cut_off", "cuts", "ring_off", "ring")]
        with ThreadPoolExecutor(min(len(take), grant())) as workers:
            columns = {
                col.path.name: v[0]
                for col, v in zip(take, workers.map(path_archive.Column.read, take), strict=True)
            }
        one = two = SimpleNamespace(sid=sid, **columns)
    else:
        from scripts.discovery import ion_bridge_live, ion_two_cut

        one = ion_bridge_live.load()
        two = ion_two_cut.load(role, one)
    return (
        SimpleNamespace(**{n: getattr(one, n) for n in ("sid", "whole", "cuts", "cut_off")}),
        SimpleNamespace(**{n: getattr(two, n) for n in ("ring", "ring_off")}),
    )


def _literal(one):
    from scripts.discovery import ion_bridge_live, rel_sites

    live = ion_bridge_live.live
    physical = live.inverse_live_issue.load()["pooled"]
    names = live.drawing_names(live.source.offers()[2]["smiles"].to_numpy(), physical.drawing)
    original = live.graph.graph_cache()
    overlay = live.graph.DrawnCache(live.ROOT / "overlay" / original.root.name)
    slots = ion_bridge_live.graphs.addresses(overlay, names)
    regular = np.flatnonzero(slots < 0)
    extra = np.flatnonzero(slots >= 0)
    require(len(extra) == 430 and len(names) == len(one.sid) - 1, "different historical literal")
    addresses = ion_bridge_live.graphs.addresses(original, names.gather(regular))
    sites = ion_bridge_live.unique_sites()
    for physical, rows, cache in ((addresses, regular, original), (slots[extra], extra, overlay)):
        require(np.all(physical >= 0), "absent native drawing")
        order = np.argsort(physical)
        idx = physical[order]
        dest = rows[order] + 1
        source = cache.columns()
        require(np.array_equal(rel_sites.encode(source, idx), sites[dest]), "different physical sites")
        for start in range(0, len(idx), 4096):
            sl = slice(start, start + 4096)
            selected = idx[sl]
            col = {}
            for kind, fields in (("atom", ("atom",)), ("bond", ("bond", "bond_feat"))):
                field = kind + "_off"
                origin = source[field][selected]
                n = source[field][selected + 1] - origin
                off = op.prefix(n)
                loc = np.arange(off[-1]) + np.repeat(origin - off[:-1], n)
                col[field] = off.astype(np.int64)
                for key in fields:
                    col[key] = source[key][loc]
            for a in col.values():
                a.setflags(write=False)
            yield dest[sl], col


@njit(cache=True, nogil=True)
def _check_overlap(old, new, source, target, a, b):
    for k in range(len(a)):
        i, j = a[k], b[k]
        n = old[i + 1] - old[i]
        if n != new[j + 1] - new[j]:
            raise ValueError("different bond incidence")
        for k in range(n):
            for d in range(2, 5):
                if source[old[i] + k, d] != target[new[j] + k, d]:
                    raise ValueError("different bond orientation")


@njit(cache=True, nogil=True)
def _copy(source, index, words, span, dst, pairs, out, signals):
    for i, row in enumerate(source):
        first, count, pos = index[row]
        for j in range(2 * count):
            out[2 * dst[i] + j, 0] = words[2 * first + j, 0]
            out[2 * dst[i] + j, 1] = words[2 * first + j, 1]
        for j in range(pairs[i + 1] - pairs[i]):
            signals[pairs[i] + j] = span[pos + j]


def _reused(one, two, prev, cur, source):
    old, extra, arc = prev
    require(
        np.array_equal(old.whole[source], one.whole[cur]) and np.array_equal(old.sid[source], one.sid[cur]),
        "changed prior drawing",
    )
    _check_overlap(old.cut_off, one.cut_off, old.cuts, one.cuts, source, cur)
    _check_overlap(extra.ring_off, two.ring_off, extra.ring, two.ring, source, cur)
    offsets = op.prefix(arc.index[source, 1])
    n = one.cut_off[cur + 1] - one.cut_off[cur]
    pairs = op.prefix(n * (n - 1) // 2)
    words = np.empty((offsets[-1] * 2, 2), np.uint32)
    span = np.empty(pairs[-1], np.uint16)
    _copy(source, arc.index, arc.words, arc.span, offsets, pairs, words, span)
    return op.Layout(offsets, pairs, words, span, arc.degree)


def _new(role, one, two, rows):
    if role in LITERAL:
        yield from _literal(one)
        return
    for sl, columns in observed_sites.ordered(
        observed_bridge_issue.GRAPH, one.sid[rows], observed_bridge_issue.GRAPH_PIN
    ):
        yield rows[sl], columns


def _regions(role, one, two, previous, stats):
    require(one.sid[0] == -1 and np.all(np.diff(one.sid) > 0), "unsorted physical identity")
    done = np.zeros(len(one.sid), np.bool_)
    done[0] = True
    for name, prior in previous.items():
        old = prior[0]
        available = np.flatnonzero(~done)
        address = np.searchsorted(old.sid, one.sid[available])
        live = np.flatnonzero(address < len(old.sid))
        shared = live[old.sid[address[live]] == one.sid[available[live]]]
        dest, source = available[shared], address[shared]
        stats[name] = len(dest)
        done[dest] = True
        for start in range(0, len(dest), 8192):
            ix = slice(start, start + 8192)
            yield dest[ix], _reused(one, two, prior, dest[ix], source[ix])
    pending = deque()
    rows = np.flatnonzero(~done)
    with ThreadPoolExecutor(max(1, grant() - 1)) as workers:
        for positions, columns in _new(role, one, two, rows):
            pending.append((positions, workers.submit(op.block, one, two, columns, positions)))
            if len(pending) >= grant() * 2:
                ids, result = pending.popleft()
                yield ids, result.result()
        while pending:
            ids, result = pending.popleft()
            yield ids, result.result()


def _write(role, one, two, stage, previous):
    lookup = np.zeros((len(one.sid), 3), np.int32)
    seen = np.zeros(len(one.sid), bool)
    seen[0] = True
    used = {}
    degree = bonds = pairs = 0
    digest = {k: hashlib.sha256() for k in ("words", "span")}
    with (stage / "words").open("xb") as w, (stage / "span").open("xb") as f:
        for rows, block in _regions(role, one, two, previous, used):
            require(not seen[rows].any(), "duplicate assignment")
            seen[rows] = True
            lookup[rows, 0] = bonds + block.offset[:-1]
            lookup[rows, 1] = np.diff(block.offset)
            lookup[rows, 2] = pairs + block.pairs[:-1]
            degree = max(degree, block.degree)
            bonds += int(block.offset[-1])
            pairs += int(block.pairs[-1])
            require(bonds < 2**30 and pairs < 2**31, "context too large")
            for key, part, stream in (("words", block.words, w), ("span", block.span, f)):
                stream.write(part)
                digest[key].update(part)
    require(
        seen.all() and np.all(lookup[:, 1] >= np.diff(one.cut_off) + np.diff(two.ring_off)),
        "unbound physical sites",
    )
    lookup.tofile(stage / "index")
    return dict(
        n=len(one.sid),
        bonds=bonds,
        pairs=pairs,
        degree=degree,
        sid=data.sha(one.sid),
        reuse=used,
        k1=len(one.cuts),
        k2=len(two.ring),
        index=data.sha(lookup),
        **{k: v.hexdigest() for k, v in digest.items()},
    )


def _columns(root, doc):
    return [
        path_archive.Column("chemistry", root / name, doc[name], dtype, shape)
        for name, dtype, shape in (
            ("index", "<i4", (doc["n"], 3)),
            ("words", "<u4", (2 * doc["bonds"], 2)),
            ("span", "<u2", (doc["pairs"],)),
        )
    ]


def inspect(role, pin):
    return path_archive._receipt(ROOT / role, pin, contract(role))


def opened(role, pin):
    doc = inspect(role, pin)
    cols = _columns(ROOT / role, doc)
    with ThreadPoolExecutor(min(3, grant())) as workers:
        arrays = {
            col.path.name: row[0]
            for col, row in zip(cols, workers.map(path_archive.Column.read, cols), strict=True)
        }
    return SimpleNamespace(**arrays, degree=doc["degree"], sid=doc["sid"])


def publish(role, scope, previous):
    stamp = perf_counter()
    binding = contract(role)
    target = ROOT / role
    require(not target.exists() and not target.is_symlink(), "existing physical release")
    one, two = _inputs(role)
    prep = perf_counter()
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "site"
        stage.mkdir()
        result = _write(role, one, two, stage, previous)
        require(binding == contract(role), "physical producer changed")
        doc = dict(
            **result,
            binding=binding,
            source_s=prep - stamp,
            project_s=perf_counter() - prep,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        for p in stage.iterdir():
            p.chmod(0o444)
        stage.rename(target)
    pin = data.digest(target / "receipt.json")
    print(role, pin, result, doc["source_s"], doc["project_s"], doc["process"], doc["scope"], flush=True)
    return one, two, pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", choices=ALL, nargs="+")
    parser.add_argument("--history")
    parser.add_argument("--prospective")
    parser.add_argument("--fit")
    args = parser.parse_args()
    with usage.Scope() as scope:
        prev = {}
        for role in (*RAW, "fit"):
            if pin := getattr(args, role):
                a, b = _inputs(role)
                arc = opened(role, pin)
                require(data.sha(a.sid) == arc.sid, "prior sid mismatch")
                prev[role] = (a, b, arc)
        for i, role in enumerate(args.roles):
            a, b, pin = publish(role, scope, prev if role not in LITERAL else {})
            if i + 1 < len(args.roles) and args.roles[i + 1] not in LITERAL:
                prev[role] = (a, b, opened(role, pin))


if __name__ == "__main__":
    main()
