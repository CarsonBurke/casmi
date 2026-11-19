"""Toy T-D, G1 site prior: the radius-1 environment of every world core's attachment atom, and the counts of which
substituent the world puts on which environment.

env(c) = element, aromatic, in ring, heavy degree without the mark, total H, and the sorted (element, aromatic, bond
order) of its heavy neighbours, read from the marked core (RDKit, once per distinct core). Writes G1/env.parquet
(cid, env: Int64 hash) and G1/env_sub.parquet (env, sid, n = distinct world cores of that environment carrying
the substituent, of the vocabulary), G1/env_n.parquet (env, n = distinct world cores of that environment).

    python env.py G1_DIR
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope, Workers, process


def environment(core: str) -> int:
    from rdkit import Chem
    mol = Chem.MolFromSmiles(core)
    if mol is None:
        return 0
    mark = next(a for a in mol.GetAtoms() if a.GetAtomicNum() == 0)
    (b,) = mark.GetBonds()
    at = b.GetOtherAtom(mark)
    nb = sorted((n.GetAtomicNum(), n.GetIsAromatic(), int(mol.GetBondBetweenAtoms(at.GetIdx(), n.GetIdx()).GetBondTypeAsDouble() * 2))
                for n in at.GetNeighbors() if n.GetIdx() != mark.GetIdx())
    key = (at.GetAtomicNum(), at.GetIsAromatic(), at.IsInRing(), len(nb), at.GetTotalNumHs(), at.GetFormalCharge(),
           int(b.GetBondTypeAsDouble() * 2), tuple(nb))
    return int.from_bytes(hashlib.blake2b(repr(key).encode(), digest_size=8).digest(), "little", signed=True) or 1


def _task(chunk: tuple[int, list[str]]) -> tuple[int, np.ndarray, dict]:
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    start, cores = chunk
    return start, np.array([environment(c) for c in cores], np.int64), process()


if __name__ == "__main__":
    g1 = Path(sys.argv[1])
    with Scope() as scope:
        cores = pl.read_parquet(g1 / "cores.parquet", columns=["cid", "core"]).sort("cid")
        assert (cores["cid"].to_numpy() == np.arange(cores.height)).all()
        strings = cores["core"]
        del cores
        env = np.zeros(len(strings), np.int64)
        step = 20_000
        workers = Workers()

        def chunks():
            for s in range(0, len(strings), step):
                yield s, strings.slice(s, step).to_list()

        with mp.get_context("forkserver").Pool(8) as pool:
            for start, e, usage in pool.imap_unordered(_task, chunks()):
                env[start:start + len(e)] = e
                workers.add(usage)
        del strings
        e = pl.DataFrame({"cid": np.arange(len(env), dtype=np.int32), "env": env})
        e.write_parquet(g1 / "env.parquet")
        cs = pl.read_parquet(g1 / "cs.parquet", columns=["cid", "sid"])
        voc = pl.read_parquet(g1 / "subs.parquet", columns=["sid", "vocab"]).filter("vocab").select("sid")
        es = (cs.join(voc, on="sid").join(e, on="cid").group_by("env", "sid").agg(n=pl.len()).sort("env", "sid"))
        es.write_parquet(g1 / "env_sub.parquet")
        en = e.group_by("env").agg(n=pl.len()).sort("env")
        en.write_parquet(g1 / "env_n.parquet")
    meta = {"cores": len(env), "unparsed": int((env == 0).sum()), "envs": en.height, "env_sub": es.height,
            "scope": scope.report(), "main": process(), "workers": workers.report()}
    (g1 / "env.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
