"""Inverse rescoring of eval guided-pool rows under the serving remap (timstof domain row -> another row).

Runs the frozen W1 tree's `casmi.inverse.score` unchanged (PYTHONPATH = W1 tree, as P1 did), with `load_inverse`
wrapped so the loaded model's `spec.domain.weight[timstof]` is replaced by the target row. Eval scoring conditions
every spectrum as unseen-library, so the edit reaches exactly the timstof query spectra (np and e180 pools).

    inv_swap.py candidates POOL OUT --pools np e180        (CPU: the pool rows of those pools' queries)
    inv_swap.py score --target zero|qtof|...|none -- <casmi.inverse.score args>   (GPU)
"""
import argparse
import sys

import polars as pl


def candidates(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("out")
    ap.add_argument("--queries", default="data/splits/queries.parquet")
    ap.add_argument("--pools", nargs="+", required=True)
    a = ap.parse_args(argv)
    from casmi.queries import read_queries
    q = read_queries(a.queries).filter(pl.col("pool").is_in(a.pools)).select(pl.col("qid").cast(pl.UInt32))
    cols = ["qid", "ik14", "smiles", "formula"]
    p = pl.scan_parquet(a.pool).select(cols).with_columns(pl.col("qid").cast(pl.UInt32))
    out = p.join(q.lazy(), on="qid", how="semi").sort("qid", "ik14").collect()
    out.write_parquet(a.out)
    print(f"{a.out}: {out.height} rows, {out['qid'].n_unique()} queries ({', '.join(a.pools)})")


def score(argv):
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="domain row to condition timstof spectra as, zero, or none")
    a = ap.parse_args(argv[:i])
    import torch
    from casmi.data.domains import DOMAINS
    import casmi.inverse.score as S

    load = S.load_inverse

    def load_remapped(*args, **kw):
        model, cfg = load(*args, **kw)
        if a.target != "none":
            w = model.spec.domain.weight
            with torch.no_grad():  # "zero": no domain vector (the condition token keeps its other parts)
                w[DOMAINS.index("timstof")] = 0 if a.target == "zero" else w[DOMAINS.index(a.target)].clone()
            print(f"remap: timstof domain row := {a.target} row", flush=True)
        return model, cfg

    S.load_inverse = load_remapped
    sys.argv = ["casmi.inverse.score", *argv[i + 1:]]
    S.main()


if __name__ == "__main__":
    {"candidates": candidates, "score": score}[sys.argv[1]](sys.argv[2:])
