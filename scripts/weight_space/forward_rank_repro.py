"""Reproduce forward v2's frozen same-formula W1 ranking (data/tmp/fcp/protocol.json) through the exact
evaluation path (`casmi.forward.ranking.RankingEvaluator`: compiled, CUDA-graph, BF16), then score the
end-of-run weights (last.pt raw and its EMA) through the same captured graph. GPU job via mlq.

Outputs data/tmp/weight_space_20261108/forward/rank_repro/{metrics.json, scores_<arm>.npy}.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.cuda_graph import use_expandable_segments
from casmi.forward.ranking import RankingEvaluator, query_ranks
from casmi.forward.score import load_model

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/weight_space_20261108/forward/rank_repro"
PROTOCOL = ROOT / "data/tmp/fcp/protocol.json"


def main() -> None:
    use_expandable_segments()
    OUT.mkdir(parents=True, exist_ok=True)
    model, cfg = load_model(ROOT / "runs/forward/v2/best.pt", torch.device("cuda"))  # strict load_state_dict
    ev = RankingEvaluator(PROTOCOL, cfg)
    protocol = json.loads(PROTOCOL.read_text())
    ref = protocol["reference_metrics"]
    results = {}
    last = torch.load(ROOT / "runs/forward/v2/last.pt", map_location="cuda", weights_only=False)
    names = [n for n, _ in model.named_parameters()]
    arms = {
        "best_ema_5180": None,
        "last_raw_6364": last["model"],
        "last_ema_6364": {n: a for n, a in zip(names, last["ema"]["avg"], strict=True)},
    }
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    for arm, state in arms.items():
        with torch.no_grad():
            if state is not None:
                for n, p in model.named_parameters():
                    p.copy_(state[n])
                for n, b in model.named_buffers():
                    if n in state:
                        b.copy_(state[n])
        m = ev.evaluate(model)
        np.save(OUT / f"scores_{arm}.npy", ev.last_scores)
        query_ranks(ev.queries, ev.candidates, ev.last_scores).write_parquet(OUT / f"query_ranks_{arm}.parquet")
        results[arm] = m
        print(arm, json.dumps({k: v for k, v in m.items() if "macro" in k or "seconds" in k}), flush=True)
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(best_state[n])
    # Agreement with the protocol's stored W1 reference scores (scored by the W1 scoring path).
    ref_scores = pl.read_parquet(ROOT / protocol["inputs"]["reference_scores"]["path"])
    cand = ev.candidates.with_columns(pl.Series("ws", results and np.load(OUT / "scores_best_ema_5180.npy")))
    key = [c for c in ("qid", "ik14") if c in ref_scores.columns]
    j = cand.join(ref_scores.select(*key, "fwd_ll"), on=key, how="left")
    a, b = j["ws"].to_numpy(), j["fwd_ll"].to_numpy()
    ok = np.isfinite(a) & np.isfinite(b)
    jj = j.filter(pl.Series(ok)).with_columns(ra=pl.col("ws").rank().over("qid"), rb=pl.col("fwd_ll").rank().over("qid"))
    sp = jj.group_by("qid").agg(pl.corr("ra", "rb").alias("rho"), (pl.col("ws") / pl.col("fwd_ll")).median().alias("ratio"))
    results["reference_within_query"] = {"median_spearman": float(sp["rho"].median()), "min_spearman": float(sp["rho"].min()),
                                         "median_scale_ratio": float(sp["ratio"].median())}
    results["reference_agreement"] = {
        "n_joined": int(ok.sum()), "pearson": float(np.corrcoef(a[ok], b[ok])[0, 1]),
        "max_abs_diff": float(np.abs(a[ok] - b[ok]).max()), "median_abs_diff": float(np.median(np.abs(a[ok] - b[ok]))),
        "protocol_reference_macro_mrr25": ref["ranking_macro_mrr25"]}
    (OUT / "metrics.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results["reference_agreement"], indent=1))


if __name__ == "__main__":
    main()
