"""Own the literal drawing index, metric keys and physical view for live V35.

Use one `with LiveStore(scratch_dir) as store` for the entire run. The
directory is a parent for a private temporary deployment store. Only the
supplied draws enter it. No shared training caches, prior slates or caller
row numbers enter this path. Reuse store.key_of in upstream search.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import polars as pl

from casmi.cache import KeyedStore
from casmi.chem import MetricKeys
from casmi.molstore import MolStore
from casmi.v32.input import CachedMetricKeys
from casmi.v33.serve_pipeline import ServeMolCache
from scripts.v35 import live_roster


def _committed(index: KeyedStore, start: int, expected: set[str]) -> dict[str, int]:
    """Verify only newly appended records against their literal commit order."""
    end = start + len(expected)
    part = index.index().slice(start, len(expected) + 1).collect()
    if (
        part.schema != KeyedStore.INDEX_SCHEMA
        or not np.array_equal(part["row"].to_numpy(), np.arange(start, end, dtype=np.int64))
        or set(part["smiles"]) != expected
    ):
        raise ValueError("Committed molecule rows do not match new drawings")
    return dict(part.iter_rows())


def _validate_view(view, cache, size):
    """Require V34's base view with one correctly aligned axis per stored column."""
    if type(view) is not MolStore or view.root != cache.root or view.computed != cache.computed:
        raise ValueError("Unexpected physical molecule view")

    def column(name, dtype, shape):
        values = getattr(view, name, None)
        if not isinstance(values, np.ndarray) or values.dtype != dtype or values.shape != shape:
            raise ValueError(f"Invalid physical column {name}")
        if values.size:
            mapped = view._mapped[name]
            if (
                values.flags.writeable
                or not values.flags.c_contiguous
                or values.ctypes.data != mapped.ctypes.data
                or not isinstance(mapped, np.memmap)
                or Path(mapped.filename) != cache.root / f"{name}.bin"
            ):
                raise ValueError(f"Misaligned physical column {name}")
        return values

    for offset, columns in cache.groups.items():
        n = size
        if offset is not None:
            offsets = column(offset, np.int64, (size + 1,))
            if offsets[0] != 0:
                raise ValueError(f"Invalid physical offsets {offset}")
            n = int(offsets[-1])
        for name, (dtype, shape) in columns.items():
            column(name, dtype, (n, *shape))


class LiveStore:
    """Fresh append-only store. A score call holds one view until the reader returns."""

    def __init__(self, scratch_dir: Path, *, workers: int = 1):
        if type(workers) is not int or workers < 1:
            raise ValueError("Expected a positive worker count")
        self._parent = Path(scratch_dir)
        self._workers = workers
        self._lock = Lock()
        self._resources = None

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Live store already in use")
        try:
            yield
        finally:
            self._lock.release()

    def __enter__(self) -> LiveStore:
        with self._exclusive(), ExitStack() as stack:
            if self._resources is not None:
                raise RuntimeError("Live store already open")
            root = Path(stack.enter_context(TemporaryDirectory(dir=self._parent, prefix="v35-")))
            self._mols = ServeMolCache(store_root=root, workers=self._workers, use_heavy_3cut=False)
            stack.callback(self._mols.close)
            self._key_of = CachedMetricKeys(MetricKeys(root / MetricKeys.NAME))
            self._generation = None
            self._verified = {}
            self._resources = stack.pop_all()
        return self

    def __exit__(self, *exc):
        with self._exclusive():
            resources, self._resources = self._resources, None
            if resources is not None:
                resources.close()
                self._mols = self._key_of = None
                self._verified.clear()

    @property
    def key_of(self) -> CachedMetricKeys:
        if self._resources is None:
            raise RuntimeError("Use LiveStore inside its context")
        return self._key_of

    def _rows_of(self, unique):
        index = self._mols.cache
        if index.generation() != self._generation:
            raise ValueError("Changed molecule store generation")
        new = set(unique).difference(self._verified)
        if new:
            self._mols.ensure_smiles(tuple(new))
            generation = index.generation()
            if generation is None or self._generation not in (None, generation):
                raise ValueError("Changed molecule store generation during append")
            self._verified.update(_committed(index, len(self._verified), new))
            self._generation = generation
        # ensure_smiles uses the fast lookup index. Compare its answers to
        # actual committed literals, including on a hit and across aliases.
        lookup = self._mols.smi_to_row
        if any(type(lookup.get(s)) is not int or lookup[s] != self._verified[s] for s in unique):
            raise ValueError("Drawing lookup disagrees with committed molecule rows")
        return self._verified

    def _view(self):
        view = self._mols.view()
        _validate_view(view, self._mols.cache, len(self._verified))
        if self._mols.cache.generation() != self._generation:
            raise ValueError("Changed molecule store generation before scoring")
        return view

    def score(
        self, observations: pl.DataFrame, *, inverse, writer, search, issuer, reader, challenger="full"
    ) -> live_roster.Roster:
        """Run the complete live roster handoff using the owned mapping and keys."""
        with self._exclusive():
            return live_roster.score(
                observations,
                self._view,
                inverse=inverse,
                writer=writer,
                search=search,
                issuer=issuer,
                reader=reader,
                rows_of=self._rows_of,
                key_of=self.key_of,
                challenger=challenger,
            )
