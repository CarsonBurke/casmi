"""Bring a new physical axis onto the verified native directed graph releases.

Source order is irrelevant to the output. Shared words and pair rows remain
in the original releases. Only new chemistry and address spans are stored.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import trajectory_site_inputs as op
from scripts.discovery import (
    cross_formula_fit,
    fit_routes_bridge,
    fit_routes_two,
    path_archive,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    trajectory_site_archive as archive,
)
from scripts.discovery import (
    trajectory_site_fit as fit,
)
from scripts.discovery.refit_model_data import require

ROOT = archive.ROOT / "routes"
PREVIOUS = ("fit", "receiver", "history", "prospective")


def binding():
    return dict(
        schema="casmi.site-transfer.v1",
        role="fit",
        paths=cross_formula_fit.PATHS,
        menu=cross_formula_fit.MENU,
        sources={k: fit.PINS[k] for k in PREVIOUS},
        producer=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (archive, op, path_archive, fit_routes_bridge, fit_routes_two)
        },
        allow_evaluation=False,
        allow_promotion=False,
    )


def routes():
    second, cols = fit_routes_two.manifest(cross_formula_fit.PATHS)
    source = second["binding"]
    first, spec = fit_routes_bridge._manifest(source["bridge"])
    require(source["menu"] == first["binding"]["menu"] == cross_formula_fit.MENU, "changed physical support")
    take = [col for col in cols if col.path.name in ("ring", "ring_off")]
    for name in ("sid", "whole", "cuts", "cut_off"):
        section, dtype, shape = spec[name]
        take.append(
            path_archive.Column(section, fit_routes_bridge.ISSUE / name, first["files"][name], dtype, shape)
        )
    arrays, _ = fit_routes_two._read(take, None, grant())
    table = SimpleNamespace(**arrays)
    require(
        len(table.sid) == second["size"]["n"] and table.sid[0] == -1 and np.all(np.diff(table.sid) > 0),
        "invalid drawing roster",
    )
    return table, table


def shared(one, two, old, prior, seen, source):
    """Validate both directions, including broken edge labels, before reuse."""
    a = np.searchsorted(old.sid, one.sid)
    b = np.flatnonzero((a < len(old.sid)) & ~seen)
    chosen = b[old.sid[a[b]] == one.sid[b]]
    old_rows = a[chosen]
    require(np.array_equal(old.whole[old_rows], one.whole[chosen]), "different original compositions")
    archive._check_overlap(old.cut_off, one.cut_off, old.cuts, one.cuts, old_rows, chosen)
    archive._check_overlap(prior.ring_off, two.ring_off, prior.ring, two.ring, old_rows, chosen)
    seen[chosen] = True
    raw = source[old_rows]
    # The source is ordered by construction pass, with previous reuse
    # ranges first. Visit every borrowed span in source order.
    lengths = one.cut_off[chosen + 1] - one.cut_off[chosen]
    spans = np.column_stack((raw, lengths * (lengths - 1) // 2))
    order = np.lexsort((spans[:, 1], spans[:, 0]))
    chosen, spans = chosen[order], spans[order]
    for i in (0, 2):
        require(
            np.all(spans[:-1, i] + spans[:-1, i + 1] <= spans[1:, i]), "unordered or overlapping stored spans"
        )
    return chosen, spans


def _rest(one, two, rows):
    pending = deque()
    with ThreadPoolExecutor(max(1, grant() - 1)) as pool:
        for ids, col in archive._new("fit", one, two, rows):
            pending.append((ids, pool.submit(op.block, one, two, col, ids)))
            if len(pending) >= grant() * 2:
                group, job = pending.popleft()
                yield group, job.result()
        while pending:
            group, job = pending.popleft()
            yield group, job.result()


def _column(stage, name, x):
    x.tofile(stage / name)
    return dict(dtype=x.dtype.str, shape=list(x.shape), sha=data.sha(x))


def build(stage, one, two, sources=PREVIOUS):
    seen = np.zeros(len(one.sid), bool)
    seen[0] = True
    index = np.zeros((len(seen), 3), np.int32)
    degree = bonds = pairs = 0
    reuse = {}
    files = {}
    for key in sources:
        doc = archive.inspect(key, fit.PINS[key])
        lookup = archive._columns(archive.ROOT / key, doc)[0].read()[0]
        previous, prior = archive._inputs(key)
        require(doc["sid"] == data.sha(previous.sid), "changed prior drawing axis")
        chosen, spans = shared(one, two, previous, prior, seen, lookup)
        del previous, prior, lookup
        offset = op.prefix(spans[:, 1])
        area = op.prefix(spans[:, 3])
        index[chosen, 0] = bonds + offset[:-1]
        index[chosen, 1] = spans[:, 1]
        index[chosen, 2] = pairs + area[:-1]
        degree = max(degree, doc["degree"])
        bonds += int(offset[-1])
        pairs += int(area[-1])
        reuse[key] = [len(chosen), int(offset[-1]), int(area[-1])]
        files["reuse_" + key] = _column(stage, "reuse_" + key, spans)
        print(key, reuse[key], flush=True)
        del chosen, spans, offset, area
    rows = np.flatnonzero(~seen)
    base_b, base_p = bonds, pairs
    digests = {k: hashlib.sha256() for k in ("words", "span")}
    with (stage / "words").open("xb") as w, (stage / "span").open("xb") as s:
        for ids, block in _rest(one, two, rows):
            require(not seen[ids].any(), "repeated physical rows")
            seen[ids] = True
            index[ids, 0] = bonds + block.offset[:-1]
            index[ids, 1] = np.diff(block.offset)
            index[ids, 2] = pairs + block.pairs[:-1]
            degree = max(degree, block.degree)
            bonds += int(block.offset[-1])
            pairs += int(block.pairs[-1])
            for name, source, stream in (("words", block.words, w), ("span", block.span, s)):
                stream.write(source)
                digests[name].update(source)
    require(
        seen.all()
        and pairs < 2**31
        and bonds < 2**30
        and np.all(index[:, 1] >= np.diff(one.cut_off) + np.diff(two.ring_off))
        and index[:, 1].sum() == bonds
        and (np.diff(one.cut_off) * (np.diff(one.cut_off) - 1) // 2).sum() == pairs,
        "incomplete native assembly",
    )
    files["index"] = _column(stage, "index", index)
    for name, dtype, shape in (
        ("words", "<u4", [2 * (bonds - base_b), 2]),
        ("span", "<u2", [pairs - base_p]),
    ):
        files[name] = dict(dtype=dtype, shape=shape, sha=digests[name].hexdigest())
    return dict(
        n=len(one.sid),
        sid=data.sha(one.sid),
        degree=degree,
        reuse=reuse,
        novel=len(rows),
        bonds=bonds,
        pairs=pairs,
        files=files,
        k1=len(one.cuts),
        k2=len(two.ring),
    )


def columns(root, doc):
    return {
        k: path_archive.Column("site", root / k, v["sha"], v["dtype"], tuple(v["shape"]))
        for k, v in doc["files"].items()
    }


def publish(scope, root=ROOT, header=binding, inputs=routes):
    start = perf_counter()
    require(not root.exists() and not root.is_symlink(), "existing transfer")
    proof = header()
    one, two = inputs()
    ready = perf_counter()
    with TemporaryDirectory(dir=root.parent) as temp:
        target = Path(temp) / "geometry"
        target.mkdir()
        result = build(target, one, two)
        require(proof == header(), "producer changed")
        doc = dict(
            **result,
            binding=proof,
            read_s=ready - start,
            total_s=perf_counter() - start,
            usage=usage.process(),
            scope=scope.report(),
        )
        (target / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        for p in target.iterdir():
            p.chmod(0o444)
        target.rename(root)
    print(data.digest(root / "receipt.json"), json.dumps(doc, allow_nan=False))


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
