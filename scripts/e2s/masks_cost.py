"""What `casmi.e2s.isomers.build_masks` computes metric keys of (each a tautomer search): counts, no keys."""

import sys
import time

import numpy as np
import polars as pl

from casmi.e2s.isomers import CHUNK, CORPUS, ROOT, STORE, IsomerStore, _listed
from casmi.structure.digests import skeletons


def main() -> None:
    start = time.time()
    splits, decoys = ROOT / "data/splits", ROOT / "data/decoys"
    lists = [ROOT / "data/eval_v2g/shortlist_v3_frag_nosid_f.parquet", ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet",
             *(decoys / f"{name}.parquet" for name in ("hard", "foreign", "mined", "decoys"))]
    store = IsomerStore(STORE, unmasked=True)
    mols = np.union1d(np.load(splits / "train_excluded_mols.npy"),
                      pl.read_parquet(splits / "queries.parquet", columns=["mol_id"])["mol_id"].to_numpy())
    held = pl.read_parquet(CORPUS, columns=["smiles", "formula"])[mols]
    listed = _listed(lists, mols, held["formula"].unique().to_list())
    print(f"[{time.time() - start:.0f} s] listed {len(listed):,}", flush=True)
    skel = skeletons(listed, int(sys.argv[1]))
    wanted = np.unique(skel[skel != 0])
    print(f"[{time.time() - start:.0f} s] skeletons {len(wanted):,}; listed without one {int((skel == 0).sum()):,}", flush=True)
    rows = np.concatenate([lo + np.flatnonzero(np.isin(store.skel[lo:lo + CHUNK], wanted)) for lo in range(0, len(store), CHUNK)])
    at = np.minimum(np.searchsorted(store.key_rows, rows), len(store.key_rows) - 1)
    stored = store.key_rows[at] == rows
    hit = np.isin(skel, np.unique(np.asarray(store.skel)[rows]))
    print(f"[{time.time() - start:.0f} s] store rows of those skeletons {len(rows):,}, with a stored key {int(stored.sum()):,}; "
          f"listed with a store row of their skeleton {int(hit.sum()):,}", flush=True)


if __name__ == "__main__":
    main()
