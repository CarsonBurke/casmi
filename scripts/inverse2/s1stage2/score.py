"""S1-P through stage 2, the GPU half: S1-P, S1-A and f844f216 over S2o-nbL's stage-2 shortlist on bench v3 dev
(1,371,319 rows, 2,749 queries, inverse2's roster in the lab's row order), the six stage-2 inverse scores
({inv,xe,joint}_{mean,max}) per model. The domain-conditioned two are scored under each query spectrum's own domain and
under qtof in one pass (`score_joint(domains=...)`, as kaggle's token_rescore.py scored v3_frag); S1-P has no domain
to condition, so it is scored once, its columns labelled own. Every model as `load_inverse(ckpt, device, "unknown")`
conditions it (the served and the S1 read's conditioning).

Strictness: all three are trained on the training split less S1's (or f844f216's, a subset) exclusions; bench v3 dev's
queries are the split's queries (C2/C3 structures and C1 query spectra kept from training), as for the stored v3_frag
scores stage 2 is fit on.

Output: OUT/{name}.parquet (qid u32, ik14, <score>_<domain>) and OUT/{name}.json (checkpoint sha, wall), skipped on a
rerun when present.
With --roster, another roster (qid, ik14, smiles, formula): eval_v2g's 41.5M-row guided pool, which stage 1, ranker_g
and W1's stage-2 boosters are fit on (`data/eval_v2g/scores/inv_v3_frag.parquet`'s rows, in its order).
usage: score.py OUT [NAME ...] [--roster PATH]   (default: s1-p s1-a f844 on the shortlist)"""
import hashlib
import json
import sys
import time
from pathlib import Path

D = Path("/home/marvin/Documents/repositories/casmi/data")
RUNS = D.parent / "runs/inverse"
ROSTER = D / "tmp/inverse2_20261121/shortlist/roster.parquet"
MODELS = {"s1-p": RUNS / "inverse2-s1-p/best.pt", "s1-a": RUNS / "inverse2-s1-a/best.pt",
          "f844": RUNS / "guarded-w1-whole-source-v2/best.pt"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    import numpy as np
    import polars as pl
    import torch

    import casmi
    from casmi import usage
    from casmi.inverse.score import load_inverse, score_joint
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--roster", type=Path, default=ROSTER)
    args = ap.parse_args()
    out, names = args.out, args.names or list(MODELS)
    out.mkdir(parents=True, exist_ok=True)
    roster = pl.read_parquet(args.roster, columns=["qid", "ik14", "smiles", "formula"])
    assert roster["qid"].n_unique() == 2_749 and roster["qid"].is_sorted()
    assert args.roster != ROSTER or roster.height == 1_371_319
    queries = read_queries(D / "splits/queries.parquet").filter(
        pl.col("qid").is_in(roster["qid"].unique().implode())).select("qid", "spectra")
    store, device = SpectrumStore(), torch.device("cuda")
    for name in names:
        if (out / f"{name}.json").exists():
            print(json.dumps({"skipped": name}), flush=True)
            continue
        with usage.Scope(whole=False) as scope:
            t0 = time.time()
            model, cfg = load_inverse(MODELS[name], device, "unknown")
            domains = ("", "qtof") if model.spec.redirectable else None
            s = score_joint(model, cfg, roster, queries, store, device, 4, domains=domains)
            if domains is None:
                s = s.rename({c: f"{c}_own" for c in s.columns if c not in ("qid", "ik14")})
            assert s.select("qid", "ik14").equals(roster.select("qid", "ik14")), "rows out of the roster's order"
            vals = s.select(pl.exclude("qid", "ik14")).to_numpy()
            assert np.isfinite(vals).all(), f"{name}: non-finite scores"
            s.write_parquet(out / f"{name}.tmp.parquet")
            (out / f"{name}.tmp.parquet").replace(out / f"{name}.parquet")
            del model
            torch.cuda.empty_cache()
            info = {"name": name, "ckpt": str(MODELS[name]), "sha256": sha(MODELS[name]), "domains": domains,
                    "columns": s.columns[2:], "rows": s.height, "wall_s": round(time.time() - t0, 1),
                    "casmi": casmi.__file__, "max_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
        info["usage"] = scope.report()
        (out / f"{name}.json").write_text(json.dumps(info, indent=1, default=str))
        print(json.dumps({k: v for k, v in info.items() if k != "usage"}, default=str), flush=True)
