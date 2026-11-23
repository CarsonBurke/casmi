"""The settling experiment's inverse pass (data/tmp/inverse2_20261121/settle/PREREG.md): f844f216 over np500's db
pool rows, read through the query's own spectra and through each of its 8 reference bags (`bags.py select`), each
pair under two domain conditions in one pass (`score_joint(domains=...)`): the model's serving one (f844's
serve_domain "", each spectrum's own: columns *_own) and "unknown" (*_unknown).

    score_inverse.py [--ckpt F844]      # GPU; one model load, 9 reads, settle/inverse/{right,bag0..7}.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import polars as pl
import torch

from casmi.inverse.score import load_inverse, score_joint
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

R = Path("/home/marvin/Documents/repositories/casmi")
NP = R / "data/tmp/verifier_20261122/np500"
OUT = R / "data/tmp/inverse2_20261121/settle"
F844 = R / "runs/inverse/guarded-w1-whole-source-v2/best.pt"
STORE = R / "data/bench/np-series/input-v1/input/spectra_store"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=F844)
    a = ap.parse_args()
    device = torch.device("cuda")
    model, cfg = load_inverse(a.ckpt, device, domain=None)  # as casmi.inverse.score's defaults
    assert model.cfg.mol_tower == "graph" and model.cross is not None
    cands = (pl.read_parquet(NP / "rows.parquet", columns=["qid", "ik14", "smiles", "formula", "pool", "is_true"])
             .filter((pl.col("pool") == "db") | pl.col("is_true")).select("qid", "ik14", "smiles", "formula")
             .sort("qid", maintain_order=True))
    store = SpectrumStore(STORE)
    (OUT / "inverse").mkdir(parents=True, exist_ok=True)
    log = []
    for name in ["right", *(f"bag{k}" for k in range(8))]:
        f = OUT / f"inverse/{name}.parquet"
        if f.exists():
            continue
        t0 = time.perf_counter()
        q = read_queries(OUT / f"queries_{name}.parquet")
        s = score_joint(model, cfg, cands, q, store, device, 16, threaded_prefetch=True, domains=("", "unknown"))
        s.write_parquet(f)
        log.append({"read": name, "rows": s.height, "seconds": time.perf_counter() - t0,
                    "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30})
        print(json.dumps(log[-1]), flush=True)
    (OUT / "inverse/log.jsonl").open("a").write("".join(json.dumps(x) + "\n" for x in log))


if __name__ == "__main__":
    main()
