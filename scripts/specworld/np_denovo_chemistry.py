"""Resolve exact draws in the shared metric-key store without a second parse."""

from __future__ import annotations

from concurrent.futures import Executor

import numpy as np
import polars as pl

from casmi.aligned.specrefine.eval import _describe_draws
from casmi.chem import KEY, MetricKeys

_CHUNK = 32


class DrawResolver:
    """Resolve each new spelling once across the adaptive frontiers of a panel."""

    def __init__(self, vocab, pool: Executor | None):
        self.vocab, self.pool = vocab, pool
        self.store = MetricKeys()
        self.generation = self.store.generation()
        self.hits = self.misses = 0
        self.spellings = {}
        self.records = {}
        self.new_keys = {}

    def __call__(self, tokens):
        literals = []
        for row in tokens:
            raw = row.tobytes()
            if raw not in self.spellings:
                self.spellings[raw] = self.vocab.decode(row)
            literals.append(self.spellings[raw])
        pending = list(dict.fromkeys(s for s in literals if s not in self.records))
        if pending:
            cached = dict(self.store.held(pl.Series("smiles", pending, dtype=pl.String)).iter_rows())
            self.hits += len(cached)
            self.misses += len(pending) - len(cached)
            jobs = [(s, cached.get(s, self.new_keys.get(s))) for s in pending]
            chunks = [jobs[i:i + _CHUNK] for i in range(0, len(jobs), _CHUNK)]
            run = self.pool.map if self.pool is not None else map
            values = (value for batch in run(_describe_draws, chunks) for value in batch)
            for (literal, key), record in zip(jobs, values, strict=True):
                self.records[literal] = record
                if key is None and record[1]:
                    self.new_keys[literal] = record[0].encode("ascii")
        return [self.records[s] for s in literals]

    def reset_panel(self):
        self.spellings.clear()
        self.records.clear()

    def _verify_generation(self):
        generation = self.store.generation()
        if self.generation is not None and generation != self.generation:
            raise ValueError("shared metric-key store generation changed during issuance")
        self.generation = generation

    def publish_cache(self):
        self._verify_generation()
        if self.new_keys:
            self.store.add(list(self.new_keys), {"key": np.asarray(list(self.new_keys.values()), dtype=KEY)})
            self.new_keys.clear()
            self._verify_generation()

    def cache_report(self):
        self._verify_generation()
        return {"store_generation": self.generation, "hits": self.hits, "misses": self.misses}
