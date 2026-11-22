"""dc2's bench reads: a c2 checkpoint's teacher-forced sums on the evaluation side and the eval swap side.

    PYTHONPATH=src python scripts/dc2/read.py CHECKPOINT OUT [--sides eval swap]     # GPU (mlq)

Eval side: `data/aligned/c2tables/v1/eval` (every key-representative row of each query's truth formula and W1's first
formula, read against the query's own spectra; the read that reproduces the released q, `scripts/c2rank/tables.py`).
Swap side: the eval queries whose truth formula another eval query shares (274 formulas, 622 queries); each query A's
truth-formula rows read against its partner B's spectra (B the next query of the formula by qid, cyclically): the
score a structure gets from spectra that are not its own, which ranks A's truth only through the offset.

Writes OUT/<side>.parquet: (qid, drawing_id, q_cond, q_prior) per pair in side order, q = -sum of per-token NLL; and
OUT/<side>.json (cost; for the eval side with the origin checkpoint, parity with the released q).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
SIDE = ROOT / "data/aligned/c2tables/v1/eval"
EVAL = ROOT / "data/eval_lists/v1"


def swap_pairs() -> tuple[pl.DataFrame, dict[int, int]]:
    """The swap side's pairs (A's truth-formula rows, side order) and each A's partner B."""
    q = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "formula", "q_spectra"])
    q = q.filter(pl.col("q_spectra").list.len() > 0)
    shared = q.filter(pl.len().over("formula") >= 2).sort("formula", "qid")
    partner = {}
    for _, block in shared.group_by("formula", maintain_order=True):
        ids = block["qid"].to_list()
        for i, a in enumerate(ids):
            partner[a] = ids[(i + 1) % len(ids)]
    pairs = (pl.read_parquet(SIDE / "pairs.parquet", columns=["qid", "drawing_id", "formula", "truth_formula", "is_true"])
             .filter(pl.col("truth_formula") & pl.col("qid").is_in(list(partner))))
    return pairs, partner


def read_side(model, state, device, pairs: pl.DataFrame, spectra_of: dict[int, list[int]]) -> np.ndarray:
    """(pairs, 2) summed NLL with spectra and with the formula alone; pairs grouped by qid, block qid's spectra
    `spectra_of[qid]` (full spectrum-store rows)."""
    import torch

    from casmi.aligned.pack import Acquired
    from casmi.aligned.score import Candidates, TokenReader, plan
    from casmi.denovo.tokens import Vocab
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore

    bag = pairs["qid"].to_numpy()
    assert (np.diff(bag) >= 0).all(), "pairs are grouped by query"
    bounds = np.flatnonzero(np.r_[True, bag[1:] != bag[:-1], True])
    blocks = bag[bounds[:-1]]
    sp = [np.asarray(spectra_of[int(b)], np.int64) for b in blocks]
    flat = np.concatenate(sp)
    edges = np.cumsum([0, *(len(x) for x in sp)])
    acq = Acquired.of(SpectrumStore(), flat, Vocab(tuple(state["vocab"])))
    own = [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    store = Candidates(SIDE / "cands")
    c = store.rows(pairs["drawing_id"].cast(pl.String))
    formula = formula_counts(pairs["formula"].to_list())
    reader = TokenReader(model, device)
    with torch.inference_mode():
        p = plan(acq, model.config, store, c, bounds, own, formula, random=False)
        assert (p.table_row == np.arange(len(c))).all(), "one canonical spelling per pair"
        tok, off = reader.read(p, store)
    sums = np.add.reduceat(tok.astype(np.float64), off[:-1], axis=0)
    return sums, reader.gpu_s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--sides", nargs="+", default=["eval", "swap"], choices=["eval", "swap"])
    args = ap.parse_args()
    import torch

    from casmi import usage
    from casmi.aligned.writer import Writer, config_of
    from casmi.cuda_graph import use_expandable_segments
    from casmi.denovo.tokens import Vocab
    from casmi.receipt import file_digest

    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = Writer(config_of(state["config"]), Vocab(tuple(state["vocab"]))).to(device).eval()
    model.load_state_dict(state["model"])
    args.out.mkdir(parents=True, exist_ok=True)
    spectra = dict(pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "q_spectra"]).iter_rows())
    for side in args.sides:
        start = time.monotonic()
        with usage.Scope() as scope:
            if side == "eval":
                pairs = pl.read_parquet(SIDE / "pairs.parquet", columns=["qid", "drawing_id", "formula", "q_cond", "q_prior"])
                of = spectra
            else:
                pairs, partner = swap_pairs()
                of = {a: spectra[b] for a, b in partner.items()}
            sums, gpu_s = read_side(model, state, device, pairs, of)
            table = pairs.select("qid", "drawing_id").with_columns(q_cond=pl.Series(-sums[:, 0]), q_prior=pl.Series(-sums[:, 1]))
            table.write_parquet(args.out / f"{side}.parquet")
            report = {"side": side, "checkpoint": file_digest(args.checkpoint), "pairs": len(table), "gpu_s": gpu_s,
                      "unread": int(np.isnan(sums[:, 0]).sum())}
            if side == "eval":
                d = np.abs(table["q_cond"].to_numpy() - pairs["q_cond"].to_numpy())
                d = d[np.isfinite(d)]
                report["vs_released_q"] = {"n": len(d), "p50": float(np.median(d)), "p99": float(np.quantile(d, .99)),
                                           "max": float(d.max())}
            if side == "swap":
                report["queries"] = len(partner)
        report |= {"seconds": time.monotonic() - start, "scope": scope.report(), "main": usage.process()}
        (args.out / f"{side}.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
