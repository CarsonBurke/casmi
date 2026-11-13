"""Phase-2 inv_objective: structural similarity of training negatives vs eval competitors (CPU, RDKit).

Morgan radius-2 2048-bit Tanimoto to the true structure of: (eval) the top-10 candidates outranking the truth by A3
retrieval and 10 random same-formula candidates per sampled query (`pool_sim_sample.parquet`); (training) a
spectrum's own random same-formula decoys, its mined decoys and its highest-probability retrieval negative
(`emb_<ckpt>.npz`).

    CUDA_VISIBLE_DEVICES= uv run python -m scripts.weight_space.p2_inv_objective_sim
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from scripts.weight_space.inverse_common import ROOT, log

OUT = ROOT / "data/tmp/weight_space_20261108/phase2/inv_objective"
RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(s):
    m = Chem.MolFromSmiles(s) if s else None
    return GEN.GetFingerprint(m) if m is not None else None


def tani(a, b):
    return np.nan if a is None or b is None else DataStructs.TanimotoSimilarity(a, b)


def summ(x):
    x = np.asarray([v for v in x if np.isfinite(v)])
    return {"n": int(len(x)), "median": float(np.median(x)) if len(x) else None,
            "mean": float(x.mean()) if len(x) else None, "q90": float(np.quantile(x, 0.9)) if len(x) else None,
            "share_ge_0.5": float((x >= 0.5).mean()) if len(x) else None}


def main():
    from casmi.inverse.train import DECOY, MINED, OWNER, candidate_smiles
    res = {"eval": {}, "train": {}}
    s = pl.read_parquet(OUT / "pool_sim_sample.parquet")
    truth = {q: fp(smi) for q, smi in s.filter(pl.col("role") == "truth").select("qid", "smiles").iter_rows()}
    s = s.filter(pl.col("role") != "truth")
    vals = [tani(truth.get(q), fp(smi)) for q, smi in s.select("qid", "smiles").iter_rows()]
    s = s.with_columns(pl.Series("tani", vals, dtype=pl.Float64))
    for (pool, role, sf), d in s.group_by("pool", "role", "sf"):
        res["eval"][f"{pool}|{role}|{'sf' if sf else 'xf'}"] = summ(d["tani"].to_numpy())
    for (pool, prov), d in s.filter(pl.col("role") == "above").group_by("pool", "prov"):
        res["eval"][f"{pool}|above|prov={prov}"] = summ(d["tani"].to_numpy())
    s.write_parquet(OUT / "pool_sim_scored.parquet")
    log("eval done")
    rng = np.random.default_rng(0)
    for ck in ("frag", "mined8x"):
        e = np.load(OUT / f"emb_{ck}.npz")
        C = int(e["C"])
        src, row, top = e["src"], e["row"], e["top_slot"]
        nb, M = src.shape
        B = M // C
        picks = [(b, i) for b in range(nb) for i in rng.choice(B, 15, replace=False)]
        qs, qr, kind, owner = [], [], [], []
        for k, (b, i) in enumerate(picks):
            sl = np.arange(i * C, (i + 1) * C)
            for j in sl:
                if src[b, j] < 0:
                    continue
                qs.append(src[b, j]); qr.append(row[b, j]); owner.append(k)
                kind.append("owner" if j == i * C else ("mined" if src[b, j] == MINED else "decoy"))
            t = top[b * B + i, 0]
            if src[b, t] >= 0:
                qs.append(src[b, t]); qr.append(row[b, t]); owner.append(k); kind.append("top_neg")
        smi = candidate_smiles(np.array(qs), np.array(qr, np.int64))
        fps = [fp(x) for x in smi]
        own_fp = {owner[k]: fps[k] for k in range(len(kind)) if kind[k] == "owner"}
        out = {}
        for kd in ("decoy", "mined", "top_neg"):
            v = [tani(own_fp.get(owner[k]), fps[k]) for k in range(len(kind)) if kind[k] == kd]
            if v:
                out[kd] = summ(v)
        res["train"][ck] = out
        log(ck, out)
    (OUT / "similarity.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
