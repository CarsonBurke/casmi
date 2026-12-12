"""Project a large, authenticated assembly increment with one graph-cache fill.

Job 37302 started a fresh featurisation pool for every 32,768-drawing shard.
Keep those shard boundaries for packed responses, while the shared graph
store handles its own chunking, commits, locking and pool for the whole request.
Only the controller may call this, after subtracting the exact signed banks.
The issuer still gets the rows for its own approved request only.
"""

from collections.abc import Iterator

import numpy as np
import polars as pl

from casmi.compile_cache import grant
from scripts.discovery import assembly_rank_graph as chemistry
from scripts.discovery.far_proposer_grammar import require


def _graph(cols, row):
    atoms = slice(*cols["atom_off"][row : row + 2])
    bonds = slice(*cols["bond_off"][row : row + 2])
    return (
        cols["atom"][atoms].astype(np.int64),
        cols["bond"][bonds].astype(np.int64),
        cols["bond_feat"][bonds].astype(np.int64),
    )


def _project_shard(names, rows, cols, cache):
    # Map after this shard's lookup. Concurrent appends may be beyond the
    # previous shard's mappings, even though old row numbers remain valid.
    existing = dict(cache.found(names).select("smiles", "row").iter_rows())
    store = chemistry.MolStore(cache) if existing else None
    codes, paths = [], []
    for name, row in zip(names, rows, strict=True):
        old = store.record(existing[name]) if name in existing else None
        key, payload = chemistry.projected(_graph(cols, row), old)
        codes.append(key)
        paths.append(payload)
    return pl.DataFrame({"smiles": names, "code": codes, "paths": paths}), len(existing)


def project_blocks(names: pl.Series, block: int = 32768) -> Iterator[tuple[pl.DataFrame, int]]:
    """Yield the same frames and stored-fragment counts as successive project calls.

    The input and row index scale with the number of distinct missing spellings.
    Fragment payloads and the optional MolStore lookup stay local to each shard.
    A caller consuming a stream should release each frame after writing it.
    """
    require(block > 0, "invalid projection block size")
    require(
        names.dtype == pl.String
        and not names.null_count()
        and names.is_unique().all()
        and not (names == "").any(),
        "expected distinct nonempty spellings",
    )
    if not len(names):
        return
    if len(names) <= block:
        yield chemistry.project(names)
        return

    drawn = chemistry.graph_cache()
    rows = drawn.rows(names, workers=grant(), commit_rows=block)
    require(len(rows) == len(names) and np.all(rows >= 0), "incomplete graph index")
    cols = drawn.columns()
    cache = chemistry.mol_cache()
    for start in range(0, len(names), block):
        yield _project_shard(names.slice(start, block), rows[start : start + block], cols, cache)
