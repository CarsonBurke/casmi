"""A single sequential traversal of graph and public records on the shared physical axis."""

import hashlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa

from scripts.discovery import observed_bundle, observed_sites, rel_sites
from scripts.discovery import observed_early as early

TILE = observed_sites.TILE
N = observed_sites.PHYSICAL


def _identity(root, pin, *, graph):
    name = "native" if graph else "public"
    raw = (root / "identity.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("wrong physical source")
    doc = json.loads(raw)
    part = doc if graph else doc[name]
    expected = observed_sites.FORMAT if graph else observed_bundle.FORMAT
    path = root / f"{name}.zst"
    if not (
        doc["schema"] == expected
        and doc["tile"] == TILE
        and doc["physical"] == N
        and len(part["blocks"]) == (N + TILE - 1) // TILE
        and path.stat().st_size == part["bytes"] == sum(b[0] for b in part["blocks"])
    ):
        raise ValueError("different physical support")
    return path, part["blocks"]


def _inflate(blob, proof):
    if len(blob) != proof[0] or hashlib.sha256(blob).hexdigest() != proof[2]:
        raise ValueError("changed physical block")
    return pa.decompress(blob, proof[1], codec="zstd")


def _tile(data, terms, consumer, verify):
    left, count, rows, graphs, identity, details = data
    started = perf_counter()
    frame = _inflate(*graphs)
    cols = observed_sites.unpack(frame, count, rows)
    public = observed_bundle.unpack("public", _inflate(*identity), count, rows)
    del frame
    ordinal = np.arange(len(rows), dtype=np.int64)
    sites = np.empty((len(rows), 48, 8), np.uint8)
    stats = rel_sites._gather(
        ordinal,
        ordinal,
        cols["status"],
        cols["atom_off"],
        cols["atom"],
        cols["bond_off"],
        cols["bond"],
        cols["bond_feat"],
        sites,
    )
    del cols
    encoded = perf_counter()
    codes, lengths = early.codes(sites)
    prices = early.public_prices(public, terms)
    coded = perf_counter()
    if verify is not None:
        verify(left, rows, sites, public, codes, lengths, prices)
    ready = perf_counter()
    exposures = consumer(left, rows, codes, lengths, prices, details)
    return np.array(
        [
            len(rows),
            exposures,
            stats[1],
            lengths.sum(),
            encoded - started,
            coded - encoded,
            perf_counter() - ready,
        ]
    )


def stream(root, pins, terms, prepare, consumer, *, workers, verify=None, selected=None):
    """prepare(left,stop) returns the sorted live block ordinals and consumer-specific spans.

    Every worker consumes disjoint output positions. Keep only compressed payloads
    in the queue. File order stays linear regardless of completion order.
    """
    if workers < 1:
        raise ValueError("empty worker grant")
    root = Path(root)
    gpath, graph = _identity(root / "graph", pins["graph"], graph=True)
    ipath, info = _identity(root / "identity", pins["identity"], graph=False)
    metrics = np.zeros(7)
    pending = deque()
    with (
        gpath.open("rb", buffering=16 << 20) as g,
        ipath.open("rb", buffering=4 << 20) as a,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for i, (gx, ix) in enumerate(zip(graph, info, strict=True)):
            left = i * TILE
            stop = min(left + TILE, N)
            if selected is not None and i not in selected:
                g.seek(gx[0], 1)
                a.seek(ix[0], 1)
                continue
            rows, details = prepare(left, stop)
            frames = (g.read(gx[0]), gx), (a.read(ix[0]), ix)
            if not len(rows):
                continue
            data = left, stop - left, rows, *frames, details
            pending.append(pool.submit(_tile, data, terms, consumer, verify))
            if len(pending) >= workers * 2:
                metrics += pending.popleft().result()
        while pending:
            metrics += pending.popleft().result()
    return dict(
        zip(
            ("physical", "exposures", "atoms", "codes", "encode", "fold", "apply"),
            metrics.tolist(),
            strict=True,
        )
    )
