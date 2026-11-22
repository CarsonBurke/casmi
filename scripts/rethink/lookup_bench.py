"""Time and peak of casmi.cache._lookup (this worktree's) on metric keys (67k) and identities (1M wanted)."""
import resource
import sys
import time
from pathlib import Path

import polars as pl

from casmi.cache import _lookup
from casmi.eval.candidates import LEGACY_KEY_CACHE as KEY_CACHE
from casmi.generate.pipeline import IDENTITY_CACHE

C = Path("/home/marvin/Documents/repositories/casmi/data/cache") / KEY_CACHE.parent.name
root, n = (C / KEY_CACHE.name, 67000) if sys.argv[1] == "keys" else (C / IDENTITY_CACHE.name, 1_000_000)
parts = sorted(root.glob("*.parquet"))
schema = pl.read_parquet_schema(parts[0])
key = next(iter(schema))
want = pl.scan_parquet(parts[-3:] + parts[:2]).select(key).head(n).collect()[key]
want = pl.concat([want, pl.Series([f"absent{i}" for i in range(n // 10)])]).unique()
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t = time.time()
f = _lookup(root, dict(schema), key, want)
print(sys.argv[1], len(want), f.height, f"{time.time()-t:.1f}s", f"+{(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss-base)/1e6:.2f} GB")
