"""Universal graph projection. Resolve only the distinct, signed response spellings."""

from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import fragments, receipt, usage
from casmi.chem import ELEMENT_MASSES
from casmi.compile_cache import grant
from casmi.molstore import MolStore, mol_cache
from casmi.structure.certify import certificate, csr_of
from casmi.structure.graph import graph_cache
from scripts.discovery.assembly_rank_cohort import ROOT, list_names
from scripts.discovery.far_proposer_grammar import require, sha

BANK = ROOT / "graphs.parquet"
PROOF = BANK.with_suffix(".json")


@njit(cache=True)
def pack(atoms, ends, kind, cuts, cut_ids, formula):
    """A word per path. Upper bits are neutral microdaltons and the low byte carries chemistry."""
    paths = np.empty(len(cuts), np.int64)
    k = 0
    for j in range(len(cuts)):
        d = cuts[j]
        if d < 1 or d > 2:
            continue
        easy = 0
        for p in range(d):
            b = cut_ids[j, p]
            u, v = ends[b]
            if kind[b] == 1 and (atoms[u, 0] > 1 or atoms[v, 0] > 1):
                easy += 1
        mass = 0.0
        for e in range(formula.shape[1]):
            mass += formula[j, e] * ELEMENT_MASSES[e]
        paths[k] = (
            (int(np.rint(mass * 1e6)) << 8)
            | (d - 1)
            | ((easy > 0) << 1)
            | ((easy == d) << 2)
            | ((formula[j, 2] > 0) << 3)
            | ((formula[j, 3] > 0) << 4)
        )
        k += 1
    return paths[:k]


def projected(graph, previous=None):
    """No unapproved fallbacks. Certificate refusal leaves distinct spellings separate."""
    atoms, ends, features = graph
    kind = features[:, 0]
    if not len(atoms):
        return b"", b""
    label = atoms[:, 0] | (atoms[:, 2] << 4) | ((atoms[:, 3] + 16) << 8) | (atoms[:, 4] << 14)
    code = certificate(label, *csr_of(len(atoms), ends, kind)).astype("<u4").tobytes()
    if previous is None:
        lo, hi, cuts, ids, overflow = fragments.enumerate_fragments(
            len(atoms), ends[:, 0].copy(), ends[:, 1].copy(), 2, 65536
        )
        require(not overflow, "truncated two-cut projection")
        formula = fragments.fragment_formulas(
            lo, hi, atoms[:, 0].copy(), atoms[:, 2].copy(), len(ELEMENT_MASSES), fragments.H_INDEX
        )
    else:
        require(previous.status in (0, 1), "unusable stored molecule")
        keep = previous.frag_cuts <= 2
        cuts = previous.frag_cuts[keep]
        ids = previous.frag_cut_bonds[keep, :2].copy()
        formula = previous.formulas[previous.frag_formula[keep]]
    paths = pack(atoms, ends, kind, cuts, ids, formula)
    return code, paths.tobytes()


def project(names):
    """Materialize one response per distinct drawing. No chronology or cache status reaches readers."""
    require(names.is_unique().all() and not names.null_count(), "duplicate graph requests")
    drawings = graph_cache()
    rows = drawings.rows(names, workers=grant())
    cols = drawings.columns()
    cache = mol_cache()
    existing = dict(cache.found(names).select("smiles", "row").iter_rows())
    store = MolStore(cache) if existing else None
    codes, paths = [], []
    for name, row in zip(names, rows, strict=True):
        ar = slice(*cols["atom_off"][row : row + 2])
        br = slice(*cols["bond_off"][row : row + 2])
        graph = (
            cols["atom"][ar].astype(np.int64),
            cols["bond"][br].astype(np.int64),
            cols["bond_feat"][br].astype(np.int64),
        )
        old = store.record(existing[name]) if name in existing else None
        key, pieces = projected(graph, old)
        codes.append(key)
        paths.append(pieces)
    return pl.DataFrame({"smiles": names, "code": codes, "paths": paths}), len(existing)


def build():
    from scripts.discovery.assembly_union_judge import DEST, ISSUED, lock

    scope = usage.Scope()
    require(not PROOF.exists(), "existing graph projection")
    originals, _, _ = lock(DEST)
    names = pl.concat([list_names(frame) for frame in originals.values()]).unique().sort()
    ROOT.mkdir(exist_ok=True)
    old = None
    if BANK.exists():
        # 37109 stopped after the write on a zero-length Polars comparison in telemetry.
        require(
            sha(BANK) == "6b36200159f73d48fdda64f3ccc78fa6134ff967d6128ba3a33467bff65cba40",
            "unsigned projection",
        )
        old = "68c18a40ec49065c91e4ae724bbe8c257b5a24ff306f778e38375110f26d4219"
        frame = pl.read_parquet(BANK)
        require(frame["smiles"].equals(names), "wrong bank universe")
        existing = 0
    else:
        with threadpool_limits(1):
            frame, existing = project(names)
        frame.write_parquet(BANK)
    report = {
        "bank": sha(BANK),
        "builder": sha(Path(__file__)),
        "recovered": old,
        "cohort": sha(Path(__file__).with_name("assembly_rank_cohort.py")),
        "union": ISSUED,
        "rows": len(frame),
        "stored_fragments": existing,
        "missing_graph": sum(not v for v in frame["code"]),
        "no_pieces": sum(not v for v in frame["paths"]),
        "unique": frame["code"].n_unique(),
        "bytes": BANK.stat().st_size,
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(PROOF, report)
    print(sha(PROOF), report)


if __name__ == "__main__":
    build()
