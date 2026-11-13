"""Forward v2 domain-row swap on the frozen same-formula W1 dev lists (the forward analogue of the inverse
timstof finding). Every timstof spectrum's condition gets `extra = E[new] - E[timstof]` added to its summed
embeddings (ConditionEncoder.forward), i.e. an exact row replacement; other spectra and the library row
(np spectra: enveda-np-examples, as served) are untouched. Same compiled encode/head and BF16 as forward_probe.

Arms: qtof, orbitrap, itft (trained high-res rows), hires_mean (their mean), zero (no domain vector),
unknown (row 6, never trained: a random-code control). Pre-registered in forward/predictions.md (P18).

    uv run python -m scripts.weight_space.forward_domain_probe
"""

from __future__ import annotations

import json
import time

import numpy as np
import polars as pl
import torch

from casmi.cuda_graph import use_expandable_segments
from casmi.data.domains import DOMAINS
from casmi.forward.data import BatchShape
from casmi.forward.model import INDEX_FIELDS
from casmi.forward.ranking import CELLS, query_ranks, ranking_metrics
from casmi.forward.score import load_model
from scripts.weight_space.forward_analyze import boot
from scripts.weight_space.forward_probe import PREP, ROOT, encode, head

OUT = ROOT / "data/tmp/weight_space_20261108/forward/domain_probe"
D = {n: i for i, n in enumerate(DOMAINS)}


def main() -> None:
    use_expandable_segments()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    model, _ = load_model(ROOT / "runs/forward/v2/best.pt", dev)
    model.eval()
    prep = json.loads(PREP.read_text())
    shape = BatchShape(**prep["shape"])
    E = model.cond.domain.weight.detach()
    hires = E[[D["qtof"], D["orbitrap"], D["itft"]]].mean(0)
    rows = {"qtof": E[D["qtof"]], "orbitrap": E[D["orbitrap"]], "itft": E[D["itft"]], "hires_mean": hires,
            "zero": torch.zeros_like(hires), "unknown": E[D["unknown"]]}
    shift = {k: v - E[D["timstof"]] for k, v in rows.items()}
    arms = ["base", *shift]
    ll = {a: torch.zeros(prep["n_items"], dtype=torch.float64, device=dev) for a in arms}
    enc_c = torch.compile(lambda b: encode(model, b), dynamic=False)
    head_c = torch.compile(lambda *a: head(model, *a), dynamic=False)
    W, bo = model.item_out.weight.detach().float(), model.item_out.bias.detach().float()
    meas = (model.offset_ppm.detach(), model.log_sigma_ppm.detach(), model.log_sigma_abs.detach())
    n_tims = n_spec = 0
    t0 = time.time()
    for bi, rec in enumerate(prep["batches"]):
        buf = torch.from_numpy(np.load(ROOT / rec["buffer"]).copy()).to(dev, non_blocking=True)
        owner = torch.from_numpy(np.load(ROOT / rec["owner"])).to(dev)
        b = {k: v.long() if k in INDEX_FIELDS else v for k, v in shape.views(buf).items()}
        n_s = rec["n_spectra"]
        real = torch.zeros(b["spec_mol"].shape[0], dtype=torch.bool, device=dev)
        real[:n_s] = True
        tims = real & (b["domain_id"] == D["timstof"])
        n_tims += int(tims.sum())
        n_spec += n_s
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            enc = enc_c(b)
            zero_corr = torch.zeros(b["row_spec"].shape[0], device=dev)
            args = (b["adduct_id"], b["lib_id"], b["domain_id"], b["mode"], b["ce"], b["precursor_mz"])
            for arm in arms:
                extra = None if arm == "base" else tims[:, None].float() * shift[arm][None]
                cond = model.cond(*args, extra=extra)
                out = head_c(b, enc["blocks"], enc["cuts_term"], enc["glob"], cond, W, bo, zero_corr, *meas)
                ll[arm].index_add_(0, owner, out[0][:n_s].double())
        if bi % 200 == 0:
            print(f"batch {bi}/{len(prep['batches'])} {time.time() - t0:.0f}s", flush=True)

    idx = np.asarray(prep["candidate_indices"], dtype=int)
    queries = pl.read_parquet(ROOT / "data/tmp/fcp/dev_queries.parquet")
    cands = pl.read_parquet(ROOT / "data/tmp/fcp/dev_candidates.parquet")

    def scores(a):
        s = np.full(cands.height, np.nan)
        s[idx] = ll[a].cpu().numpy()
        return s

    base_rank = query_ranks(queries, cands, scores("base"))
    base_rr, cell = base_rank["rr25"].to_numpy(), base_rank["cell"].to_numpy()
    R = {"timstof_share_of_spectra": n_tims / n_spec, "n_spectra": n_spec, "seconds": time.time() - t0, "arms": {}}
    for a in arms:
        s = scores(a)
        m = ranking_metrics(queries, cands, s)
        rr = query_ranks(queries, cands, s)["rr25"].to_numpy()
        d = {c: rr[cell == c] - base_rr[cell == c] for c in CELLS}
        R["arms"][a] = {"macro_mrr25": m["ranking_macro_mrr25"], "cells": {c: m[f"ranking/{c}/mrr25"] for c in CELLS},
                        "vs_base": boot(d), "np": boot({c: d[c] for c in CELLS if c.startswith("np")}),
                        "pub": boot({c: d[c] for c in CELLS if c.startswith("pub")})}
    (OUT / "results.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({a: (r["macro_mrr25"], r["np"]["delta_macro"], r["np"]["ci90"]) for a, r in R["arms"].items()},
                     indent=1))


if __name__ == "__main__":
    main()
