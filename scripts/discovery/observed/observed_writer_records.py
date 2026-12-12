"""Development source for the spelling renderer. Preserve every earlier drawing store."""

from pathlib import Path

import numpy as np
import polars as pl

from casmi.inverse import completion_raw_export as export
from casmi.structure.graph import DrawnCache, graph_cache
from scripts.discovery import ion_bridge_graph, rel_completion_raw_hazard_data, rel_live_inputs
from scripts.discovery.observed_bundle import require
from scripts.discovery.observed_writer_drawings import gather
from scripts.discovery.observed_writer_inventory import join

ROOT = Path("data/tmp/discovery_observed_writer_20261212")


def read(raw, off, selected, workers):
    """Read from signed common and generated stores before requesting novel graph rows."""
    texts = export.literals(raw, off, selected, workers)
    names = pl.Series("smiles", [t for t in texts if t], pl.String)
    if not len(names):
        return texts, join(())
    require(names.n_unique() == len(names), "canonical proposal dictionary is not distinct")
    common = graph_cache()
    layers = [
        DrawnCache(root / "overlay" / common.root.name)
        for root in (rel_live_inputs.ROOT, rel_completion_raw_hazard_data.ROOT, ROOT)
    ]
    remaining = np.arange(len(names))
    chunks = []
    for layer in [common, *layers]:
        if not len(remaining):
            break
        keys = names.gather(remaining)
        row = (
            layer.rows(keys, workers=workers)
            if layer is layers[-1]
            else ion_bridge_graph.addresses(layer, keys)
        )
        used = row >= 0
        if not used.any():
            continue
        cols = ion_bridge_graph.columns() if layer is common else layer.columns()
        target, remaining = remaining[used], remaining[~used]
        order = np.argsort(row[used], kind="stable")
        chunks.append((target[order], gather(cols, row[used][order].astype(np.int64))))
    require(not len(remaining), "incomplete spelling lookup")
    restore = np.empty(len(names), np.int64)
    restore[np.concatenate([pos for pos, _ in chunks])] = np.arange(len(names))
    return texts, gather(join(chunks), restore)
