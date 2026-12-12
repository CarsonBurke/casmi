"""Generate a v13-compatible module. Ship only pure geometry, graph access, and retrieval."""

import ast
from pathlib import Path

from casmi.chem import ELEMENT_MASSES
from casmi.structure.pickled import ATOMIC_NUMBERS

PIN = "631c7c7c4862cf7e28ee5a4f54d542dab7080a835ff556cebd8b77be197a0d96"


def pieces(path, names):
    tree = ast.parse(Path(path).read_text())
    wanted = set(names.split())
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            k = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            k = node.targets[0].id
        else:
            continue
        if k in wanted:
            out.append(ast.unparse(node))
            wanted.remove(k)
    if wanted:
        raise RuntimeError(wanted)
    return "\n\n".join(out)


def render():
    root = Path(__file__).resolve().parent.parent
    src = root.parents[1] / "src/casmi"

    def local(module, names):
        return pieces(root / (module + ".py"), names)

    def core(module, names):
        return pieces(src / (module + ".py"), names)

    pre = f"""from __future__ import annotations
import base64, hashlib, heapq, json, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import polars as pl
import pyarrow as pa
from numba import njit
PIN={PIN!r}
ATOMIC_NUMBERS={ATOMIC_NUMBERS!r}
ELEMENT_MASSES=np.array({ELEMENT_MASSES.tolist()!r})
ELEMENT_OF=np.full(256,-1,np.int8)
ELEMENT_OF[list(ATOMIC_NUMBERS)]=np.arange(len(ATOMIC_NUMBERS))
RING=1<<18
"""
    kernels = [
        core(
            "structure/certify",
            "LEAVES BOND_LABELS _SHIFT _LOW _mix atom_label _cells _refine _leaf _less _twins _candidates certificate digest csr_of",
        ),
        core("inverse/local_transduction", "_cycles code"),
        core("inverse/completion", "graph"),
        core("inverse/completion_raw_export", "key spell")
        .replace("certify.", "")
        .replace("def spell(value):", "def spell(value):\n    from rdkit import Chem"),
        local("frontier_repair", "_component"),
        local("series_corpus", "PORT H piece pairs"),
        local("series_products", "extract combine"),
        local("series_site", "unpack count score"),
        local("series_mobile_runtime", "restore select pick assemble drawings propose"),
        local("atom_context_build", "SIZES SHIFT encode"),
    ]
    geometry = local("v13_portable_geometry", "require _supported _drawings")
    geometry = geometry.replace("graph.", "public_graph.").replace(
        "def _drawings(names):",
        """def _drawings(names):
    from casmi import graph_records
    from casmi.structure import graph as public_graph
    from casmi.structure.featurise import _rows, _stored""",
    )
    out = "\n\n".join(kernels).replace("return select(values,", "return select(np.unique(values),")
    for prefix in ("corpus.", "completion.", "law."):
        out = out.replace(prefix, "")
    return "\n\n".join((pre, out, geometry, API))


API = """
def site_columns(index):
    return tuple(index[k] for k in ("core","parent","identity","common"))


def features(index,names,workers):
    # Names are unique exact spellings. Keep record lists bounded even on large archives.
    out=np.zeros((len(names),4),np.int32)
    projection=site_columns(index)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for at in range(0,len(names),16384):
            graph,ok=_drawings(names.slice(at,16384))
            ids=np.flatnonzero(ok)
            if not len(ids):
                continue
            chunks=np.array_split(np.arange(1,len(ids)+1),max(1,len(ids)//512))
            tasks=[pool.submit(score,g,graph,projection) for g in chunks]
            out[at+ids]=np.concatenate([task.result()[:,:4] for task in tasks])
    return out


def find_index(input_root):
    paths=[p.parent for p in Path(input_root).rglob("manifest.json")
           if (p.parent/"index.bin").is_file() and p.stat().st_size<65536
           and hashlib.sha256(p.read_bytes()).hexdigest()==PIN]
    if len(paths)!=1:
        raise ValueError("expected one authenticated series index")
    return paths[0]


def evidence(slots,scores,*,input_root,workers,queries_path=None,query_store_dir=None,raw_test=None,scale=.25):
    index=restore(find_index(input_root),PIN,"prior")
    names=slots["smiles"].unique(maintain_order=True)
    if names.null_count():
        raise ValueError("absent v13 spellings")
    back=slots.select("smiles").join(names.to_frame().with_row_index("row"),on="smiles",
        how="left",maintain_order="left",validate="m:1")["row"].to_numpy()
    x=features(index,names,workers)
    return scale*np.log1p(x[back,0].astype(np.float64)),None
"""
