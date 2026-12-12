"""Portable complete K1–K3 geometry for the distinct molecules in a live prefix."""

import ast
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import graph_records
from casmi.inverse.atom_segment import triangle
from casmi.structure import graph
from casmi.structure.featurise import _rows, _stored
from scripts.discovery import atom_bridge_build as first
from scripts.discovery import atom_three_graph as third
from scripts.discovery import atom_three_plan as plan
from scripts.discovery import atom_two_build as second
from scripts.discovery.atom_bridge_store import BridgeTable
from scripts.discovery.atom_context_build import encode
from scripts.discovery.atom_context_store import GraphTable
from scripts.discovery.atom_endpoint import Inputs
from scripts.discovery.atom_three_store import ThreeTable
from scripts.discovery.atom_two_store import TwoTable


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _supported(record):
    atoms, edges, _ = record
    n = len(atoms)
    if n == 0 or n > 128 or len(edges) < n - 1 or len(edges) > 2 * n:
        return False
    if (
        np.any(atoms[:, 2] > 15)
        or np.any(np.abs(atoms[:, 3].astype(np.int32)) >= 16)
        or np.sum(atoms[:, 2]) + np.count_nonzero(atoms[:, 0] == 1) > 255
    ):
        return False
    if not len(edges):
        return True
    if np.bincount(edges.ravel()).max() > 8:
        return False
    parent = list(range(n))
    components = n
    for u, v in edges.tolist():
        while parent[u] != u:
            u = parent[u]
        while parent[v] != v:
            v = parent[v]
        if u != v:
            parent[u] = v
            components -= 1
    return components == 1


def _drawings(names):
    """Exact spelling only. Decode the original handedness of every stored bond."""
    from rdkit import Chem

    drawn = graph.graph_cache()
    r = _rows(names, drawn.found(names))
    records = [None] * len(names)
    if np.any(r >= 0):
        cols = drawn.columns()
        for i in np.flatnonzero(r >= 0):
            records[i] = _stored(cols, r[i])
    missing = np.flatnonzero(r < 0)
    if len(missing):
        inv = graph_records.graph_cache()
        query = names.gather(missing)
        ids = _rows(query, inv.found(query))
        if np.any(ids >= 0):
            data, _, off = inv.arrays()
            for i in np.flatnonzero(ids >= 0):
                records[missing[i]] = graph._molgraph_record(data, off, ids[i])
        source = os.environ.get("CASMI_INVERSE_CATALOGUE")
        if source and np.any(ids < 0):
            from casmi.inverse import catalogue

            need = missing[ids < 0]
            idx = catalogue.rows_of(Path(source), names.gather(need).to_list())
            valid = idx >= 0
            if valid.any():
                values, lengths = catalogue.interleave("molgraph", idx[valid], {}, {})
                off = np.r_[0, np.cumsum(lengths["off"])]
                for j, i in enumerate(need[valid]):
                    records[i] = graph._molgraph_record(values["idx"], off, j)
    # Serving-only cold misses are deduplicated before entering this routine.
    for i, record in enumerate(records):
        if record is None:
            records[i] = graph.drawn_graph(Chem.MolFromSmiles(names[int(i)]))
    ok = np.asarray([_supported(record) for record in records], dtype=np.bool_)
    if not ok.any():
        zero = np.zeros(2, np.int32)
        return (zero, zero, np.zeros(0, np.int32), np.zeros(0, np.int32)), ok
    records = [records[i] for i in np.flatnonzero(ok)]
    cols, sizes = graph._columns(records)
    ao, bo = (np.r_[np.int32(0), np.cumsum(sizes[k], dtype=np.int32)] for k in ("atom_off", "bond_off"))
    atom, bond, _, split = encode(ao, cols["atom"], bo, cols["bond"], cols["bond_feat"])
    require(not split, "disconnected prefix drawing")
    return (np.r_[np.int32(0), ao], np.r_[np.int32(0), bo], atom, bond), ok


def _cached(names, parts):
    from casmi.molstore import mol_cache

    ms = mol_cache()
    if ms.generation() is None:
        return None
    raw = ms.columns()
    if "frag_lo" not in raw:
        return None
    rows = _rows(names, ms.found(names))
    ix = np.flatnonzero((rows >= 0) & (raw["status"][rows] == 0))
    if not len(ix):
        return None
    order = ix[np.argsort(rows[ix])]
    old = rows[order]
    low = raw["frag_off"][old] + parts[order + 1, 0]
    high = raw["frag_off"][old + 1]
    require(np.array_equal(high - low, parts[order + 1, 1:].sum(1)), "different cached topology")
    return raw, order + 1, low, high


def _cubic(names, native, a, b):
    n = len(names) + 1
    parts = np.zeros((n, 4), np.int32)
    indices = np.arange(n, dtype=np.int32)
    plan.census(1, n, indices, native[0], native[1], native[3], a["offsets"], b["span"], b["layout"], parts)
    count = parts[:, 1:].sum(1)
    require(count.sum() < 2**31, "oversized K3 menu")
    off = np.r_[np.int32(0), count.cumsum(dtype=np.int32)]
    path = np.empty(off[-1], np.int32)
    mass = np.empty(off[-1], np.float32)
    rows = _cached(names, parts) if len(names) else None
    new = indices > 0
    if rows is not None:
        raw, order, low, high = rows
        new[order] = False
        for start in range(0, len(order), 128):
            ix = slice(start, start + 128)
            sizes = high[ix] - low[ix]
            local = np.r_[0, sizes.cumsum()]
            take = np.repeat(low[ix] - local[:-1], sizes) + np.arange(local[-1])
            lo = raw["frag_lo"][take]
            hi = raw["frag_hi"][take] if (np.diff(native[0])[order[ix]] > 64).any() else np.empty_like(lo)
            third.issue(indices[order[ix]], native, parts, off, path, mass, lo, hi, local, False)
    batch = indices[new]
    if len(batch):
        empty = np.empty(0, np.uint64)
        third.issue(
            batch, native, parts, off, path, mass, empty, empty, np.zeros(len(batch) + 1, np.int64), True
        )
    return dict(offsets=off, mass=mass, path=path, active=np.ones(n, bool))


def build(smiles, positions, *, device="cuda"):
    pos = np.asarray(positions)
    require(
        pos.ndim == 2
        and pos.shape[1] == 15
        and pos.dtype.kind == "i"
        and np.all((pos >= -1) & (pos < len(smiles))),
        "invalid prefix addresses",
    )
    selected = np.unique(pos[pos >= 0])
    require(len(selected) > 0, "empty prefix")
    values = [smiles[int(i)] for i in selected]
    numbered = {v: i + 1 for i, v in enumerate(dict.fromkeys(values))}
    names = pl.Series("smiles", list(numbered), dtype=pl.String)
    index = np.zeros(len(smiles), np.int32)
    index[selected] = [numbered[v] for v in values]
    native, supported = _drawings(names)
    remap = np.where(supported, np.cumsum(supported, dtype=np.int32), 0)
    index[selected] = remap[index[selected] - 1]
    names = names.filter(pl.Series(supported))
    for v in native:
        v.setflags(write=False)
    lookup = np.full(len(names) + 1, -1, np.int32)
    with ThreadPoolExecutor(max_workers=1) as pool:
        a = first.generate(pool, native, first.empty(), lookup)
        bridge = a["offsets"], a["u"], a["v"]
        unused = tuple(
            np.empty(shape, dtype) for shape, dtype in ((0, "i4"), ((0, 24), "u1"), (0, "u1"), ((0, 2), "i4"))
        )
        for v in bridge + unused:
            v.setflags(write=False)
        b, _ = second.generate(pool, native, bridge, unused, lookup)
    c = _cubic(names, native, a, b)

    def put(d):
        return {k: torch.tensor(v, device=device) for k, v in d.items()}

    # A zero physical axis still needs one safe masked gather element.
    native = (*native[:2], *(v if len(v) else np.zeros(1, np.int32) for v in native[2:]))
    table = GraphTable(*(torch.tensor(v, device=device) for v in (index, *native)))
    k1 = BridgeTable(**put(a))
    k2 = TwoTable(**put(b)).check(k1)
    k3 = ThreeTable(**put(c)).check(table)
    result = Inputs(table, k1)
    result.physical = ((k1, k2, triangle(device)), (k3, table, k1.total))
    return result


def modules():
    """Stage only graph kernels and tensor adapters. No training file or state enters the bundle."""
    root = Path(__file__).parent.parent

    def extract(module, names):
        parsed = ast.parse((root / f"{module}.py").read_text())
        want = set(names.split())
        out = []
        for node in parsed.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                name = node.name
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
            else:
                continue
            if name in want:
                want.remove(name)
                out.append(ast.unparse(node))
        require(not want, f"missing stage definitions {want}")
        return "\n\n".join(out) + "\n"

    common = "import numpy as np\nfrom numba import njit\n"
    masks = "from casmi.fragments import ONE, DEBRUIJN, DEBRUIJN_INDEX\n"
    mass = "from casmi.chem import ELEMENT_MASSES as MASSES\n"
    check = extract("v13_portable_geometry", "require")
    out = {
        "geometry_tables.py": common
        + "import torch\nfrom dataclasses import dataclass\nfrom typing import NamedTuple\n"
        + check
        + extract("atom_context_store", "SHIFT MASK GraphBatch GraphTable")
        + extract("atom_context_build", "SIZES encode")
        + extract("atom_bridge_store", "BridgeTable")
        + extract("atom_two_store", "TwoTable")
        + extract("atom_three_store", "ThreeTable")
        + extract("atom_endpoint", "Inputs"),
        "geometry_first.py": common
        + mass
        + extract("atom_bridge_build", "empty topology _mass project generate"),
        "geometry_bridge.py": common + masks + extract("ion_bridge_graph", "_full _inside _add_word"),
        "geometry_sites.py": common + extract("rel_sites", "SITES _quotient"),
        "geometry_cycle.py": common
        + masks
        + "from casmi import fragments\nfrom . import geometry_bridge as k1, geometry_sites as rel_sites\n"
        + extract("ion_two_cut_graph", "_labels _same _flip _row _ring"),
        "geometry_second.py": common
        + check
        + "from . import geometry_first as build, geometry_cycle as cyclic\nfrom .geometry_tables import SHIFT, MASK\n"
        + extract("atom_two_build", "intervals uncached copy_runs project intern generate"),
        "geometry_plan.py": common
        + "from . import geometry_cycle as cycle\n"
        + extract("atom_three_plan", "groups triple census"),
        "geometry_third.py": common
        + masks
        + mass
        + "from . import geometry_plan as plan\nfrom .geometry_bridge import _inside\n"
        + extract("atom_three_graph", "_bit _label_zero _path _project _tree _in _write _missing issue"),
        "geometry.py": """from pathlib import Path
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import polars as pl
import torch
from casmi import graph_records
from casmi.structure import graph
from casmi.structure.featurise import _rows, _stored
from .atom_segment import triangle
from . import geometry_first as first, geometry_second as second, geometry_plan as plan, geometry_third as third
from .geometry_tables import require, encode, GraphTable, Inputs, BridgeTable, TwoTable, ThreeTable
"""
        + extract("v13_portable_geometry", "_supported _drawings _cached _cubic build"),
    }
    for name, code in out.items():
        compile(code, name, "exec")
    return {name: code.encode() for name, code in out.items()}
