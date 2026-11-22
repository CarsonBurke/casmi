"""Carry the digest store over to skeleton definition certificate-v2 (bonds to a metal cut), without recomputing it.

certificate-v2 differs from certificate-v1 only on a graph with a bond to a metal (`casmi.structure.inchi.METAL`),
and the digests' code digest (`casmi.structure.digests._code_digest`) names a new store directory. This finds every
row of the old store with such a bond, reflink-copies the store to the new directory (old-code readers keep the old
one), re-digests those rows' skeletons in the copy, records the new tag and the evidence in its `meta.json`, and
records the new code in the e2s pack's `identity.equal_under` (identity digests do not read the skeleton and are
checked unchanged, so `Pack` reads them under either code).

Which rows, over every committed row of the old store:
  drawn graphs  the graph store holds only `casmi.chem.ELEMENTS`, whose metals are Na and K; every row with one of
                those atoms has its bonds read (no bond may touch it: the kernel's skeletons are all v2's)
  no graph      rows the graph store could not draw (an element outside `ELEMENTS`, `NO_GRAPH`) are parsed with
                RDKit; those with a bond to a metal are re-digested (`rdkit_digests`, as `structure_digests` does)
  duplicates    a tautomeric duplicate copies its representative's skeleton, so every row whose old skeleton is a
                re-digested row's old skeleton takes its new one (equal v1 certificates are equal graphs, so equal
                v2 ones); each such row must be re-digested or a duplicate
And, as a direct check of the new code, `--sample` uniform kernel-route rows are re-digested under it: skeleton and
identity must equal the stored ones.

    python scripts/cpufast/skeleton_v2.py --old digests_910c9be1810a --sample 1000000
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger

from casmi import usage
from casmi.cache import _fsync_dir, locked
from casmi.e2s.pack import PACK
from casmi.structure.digests import (
    ATOMIC_NUMBER,
    DUPLICATE,
    NO_GRAPH,
    DigestStore,
    _code_digest,
    graph_digests,
    rdkit_digests,
)
from casmi.structure.graph import graph_cache
from casmi.structure.inchi import METAL
from casmi.structure.skeleton import SKELETON


def drawn_metal_bonds(cols: dict, rows: int, step: int = 1 << 26) -> dict:
    """Rows (< `rows`) of the drawn graph store with a metal atom, and bonds touching one."""
    metal_index = np.flatnonzero(METAL[ATOMIC_NUMBER])  # element indices of metals
    atom_off, bond_off = np.asarray(cols["atom_off"][:rows + 1]), np.asarray(cols["bond_off"][:rows + 1])
    hits = []
    for lo in range(0, int(atom_off[-1]), step):
        element = np.asarray(cols["atom"][lo:min(int(atom_off[-1]), lo + step), 0])
        hits.append(lo + np.flatnonzero(np.isin(element, metal_index)))
    atoms = np.concatenate(hits)
    found = np.unique(np.searchsorted(atom_off, atoms, "right") - 1)
    bonds = 0
    for r in found.tolist():
        element = np.asarray(cols["atom"][atom_off[r]:atom_off[r + 1], 0])
        ends = np.asarray(cols["bond"][bond_off[r]:bond_off[r + 1]])
        bonds += int(np.isin(element[ends], metal_index).any(axis=1).sum())
    return {"atoms": int(atom_off[-1]), "metal_atoms": int(len(atoms)), "metal_rows": found.tolist(),
            "metal_bonds": bonds}


def undrawn_metal_bonds(smiles: list[str]) -> dict:
    """Of SMILES the graph store could not draw: which parse with a bond touching a metal."""
    RDLogger.DisableLog("rdApp.*")
    rows, unparsed = [], 0
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s, sanitize=False)
        if m is None:
            unparsed += 1
        elif any(METAL[b.GetBeginAtom().GetAtomicNum()] or METAL[b.GetEndAtom().GetAtomicNum()] for b in m.GetBonds()):
            rows.append(i)
    return {"rows": len(smiles), "unparsed": unparsed, "metal_bonded": rows}


def redigest(old: DigestStore, rows: np.ndarray, smiles: list[str]) -> dict:
    """v2 skeletons of `rows` (undrawn, with a bond to a metal; `smiles` theirs) and of every row sharing one's old
    skeleton (its tautomeric duplicates). Identities must not change."""
    route, stored = np.asarray(old.route), np.asarray(old.skeleton)
    assert ((route[rows] & NO_GRAPH) != 0).all() and not (route[rows] & DUPLICATE).any()
    to = {}
    for r, s in zip(rows.tolist(), smiles, strict=True):
        skeleton, identity = rdkit_digests(s)  # nothing known refused: the kernel did not read an undrawn graph
        assert identity == int(old.identity[r]), (r, s, identity)
        assert to.setdefault(int(stored[r]), skeleton) == skeleton, (r, s)
    olds = np.fromiter(to, np.uint64, len(to))
    hit = np.flatnonzero(np.isin(stored, olds))
    assert np.isin(rows, hit).all() and ((route[hit] & DUPLICATE != 0) | np.isin(hit, rows)).all(), hit
    return {"rows": hit, "old": stored[hit], "skeleton": np.array([to[int(v)] for v in stored[hit]], np.uint64)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="the old store's directory name, under the graph store")
    ap.add_argument("--sample", type=int, default=1_000_000)
    a = ap.parse_args()
    graphs = graph_cache()
    old, new = DigestStore(graphs.root / a.old), DigestStore()
    assert old.root != new.root, "the code digest has not changed"
    assert not new.root.exists(), f"{new.root} exists"
    with usage.Scope(whole=True) as scope, locked(old.root / "lock"):
        wall, n = time.time(), len(old)
        assert old.meta.get("skeleton") == "certificate-v1"
        cols = graphs.columns()
        drawn = drawn_metal_bonds(cols, n)
        route = np.asarray(old.route)
        undrawn_rows = np.flatnonzero(route & NO_GRAPH)
        smiles = (graphs.index().filter(pl.col("row").is_in(pl.Series(undrawn_rows).implode())).sort("row")
                  .collect()["smiles"].to_list())
        assert len(smiles) == len(undrawn_rows)
        undrawn = undrawn_metal_bonds(smiles)
        bonded = undrawn["metal_bonded"]
        undrawn["metal_bonded"] = undrawn_rows[bonded].tolist()
        assert drawn["metal_bonds"] == 0, drawn
        patch = redigest(old, undrawn_rows[bonded], [smiles[i] for i in bonded])

        kernel = np.flatnonzero(route == 0)
        sample = np.sort(np.random.default_rng(20261121).choice(kernel, min(a.sample, len(kernel)), replace=False))
        skeleton, identity, flags = graph_digests(cols, sample)
        assert not flags.any()
        same = {"rows": int(len(sample)),
                "skeleton_differ": int((skeleton != np.asarray(old.skeleton[sample])).sum()),
                "identity_differ": int((identity != np.asarray(old.identity[sample])).sum())}
        assert same["skeleton_differ"] == same["identity_differ"] == 0, same

        subprocess.run(["cp", "-r", "--reflink=always", str(old.root), str(new.root)], check=True)
        if patch["rows"]:
            skeleton = np.memmap(new.root / "skeleton.bin", np.uint64, "r+")
            skeleton[patch["rows"]] = patch["skeleton"]
            skeleton.flush()
            del skeleton
            assert (np.asarray(DigestStore(new.root).skeleton[patch["rows"]]) == patch["skeleton"]).all()
        meta = new.meta
        meta.update(skeleton=SKELETON, copied={
            "from": old.root.name, "to": new.root.name, "rows": n, "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "why": "certificate-v2 cuts bonds to a metal and the code digest changed with it; the rows with a bond "
                   "to a metal (and their tautomeric duplicates) have their skeletons re-digested, every other "
                   "row's digests are v2's already",
            "redigested_skeleton": {"rows": patch["rows"].tolist(), "old": patch["old"].tolist(),
                                    "new": patch["skeleton"].tolist()},
            "drawn": {k: v for k, v in drawn.items() if k != "metal_rows"} | {"metal_rows": drawn["metal_rows"][:20]},
            "undrawn": undrawn, "sampled": same, "wall_s": time.time() - wall})
        tmp = new.root / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=1) + "\n")
        tmp.replace(new.root / "meta.json")
        _fsync_dir(new.root)

    pack_meta = PACK / "meta.json"
    m = json.loads(pack_meta.read_text())
    identity = m["identity"]
    assert identity["code"] == old.root.name.removeprefix("digests_"), identity
    identity["equal_under"] = sorted({*identity.get("equal_under", ()), _code_digest()})
    tmp = pack_meta.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m, indent=1) + "\n")
    os.replace(tmp, pack_meta)
    print(json.dumps({"new": str(new.root), "copied": meta["copied"], "pack_identity": identity,
                      "scope": scope.report()}, indent=1, default=str))


if __name__ == "__main__":
    main()
