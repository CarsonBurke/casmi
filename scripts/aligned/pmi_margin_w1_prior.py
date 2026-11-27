"""Read frozen-reference PMI on the archived W1 disjoint IsoFormer window."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.aligned.score import BUCKETS, CANDS, Candidates, _cuda
from casmi.aligned.wdata import bucket_of
from casmi.cuda_graph import compile_static, use_blocking_sync
from scripts.aligned.pmi_margin_fusion import FRONTIER, KEY, align
from scripts.aligned.pmi_margin_pack import WRITER
from scripts.iso_unified.evaluate import expected_rr, paired

BAGS = FRONTIER / "frontier_w1_bags.parquet"
ROWS = FRONTIER / "frontier_w1_rows.parquet"
PARENT = WRITER / "runs/analog_v4_24k"


def window() -> tuple[pl.DataFrame, pl.DataFrame]:
    bags = pl.read_parquet(BAGS).filter(pl.col("guarded") & ~pl.col("any_candidate_identity_donor"))
    if len(bags) != 1713:
        raise ValueError("the archived disjoint W1 queries changed")
    rows = (pl.read_parquet(ROWS, columns=[*KEY, "bag_id", "key", "is_true"])
            .join(bags.select("bag_id"), on="bag_id", how="semi"))
    return bags, rows


class FormulaReader(torch.nn.Module):
    """One teacher read per distinct canonical formula and drawing."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, formula, row):
        memory, mask = self.model.encode_formula(formula)
        return -self.model.read(tokens.long(), row, formula, memory, mask)[:, 0]


@torch.no_grad()
def archive_null(output: Path) -> dict:
    _, window_rows = window()
    cand_path = CANDS["w1_all"]
    store = Candidates(cand_path)
    index = pl.DataFrame({"ik14": store.ik14}).with_row_index("row")
    represented = index.join(window_rows.select("ik14").unique(), on="ik14", how="semi")
    rows = represented["row"].to_numpy()
    use_blocking_sync()
    model, state, device = _cuda(PARENT)
    if state["step"] != 24000 or tuple(state["vocab"]) != store.vocab:
        raise ValueError("wrong W1 prior reference or token vocabulary")
    rows = rows[store.canonical[rows]]
    off = store.off[store.sp[rows]]
    lengths = store.off[store.sp[rows] + 1] - off
    bucket = bucket_of(lengths, BUCKETS)
    former = compile_static(FormulaReader(model), variants=len(BUCKETS))
    values = np.full(len(rows), np.nan, dtype=np.float32)
    read_rows = 0
    for j, shape in enumerate(BUCKETS):
        indices = np.flatnonzero(bucket == j)
        relative = np.arange(shape.length)
        owner = torch.arange(shape.rows, device=device)
        tokens = np.full((shape.rows, shape.length), model.config.pad, dtype=np.uint8)
        counts = np.zeros((shape.rows, store.formula.shape[1]), dtype=np.int16)
        tokens_gpu = torch.empty(tokens.shape, device=device, dtype=torch.uint8)
        counts_gpu = torch.empty(counts.shape, device=device, dtype=torch.int16)
        for start in range(0, len(indices), shape.rows):
            take = indices[start:start + shape.rows]
            n = len(take)
            valid = relative < lengths[take, None]
            sequence = store.tok[off[take, None] + np.where(valid, relative, 0)]
            tokens[:n] = np.where(valid, sequence, model.config.pad)
            counts[:n] = store.formula[rows[take]]
            if n < shape.rows:
                tokens[n:] = model.config.pad
                counts[n:] = 0
            tokens_gpu.copy_(torch.from_numpy(tokens))
            counts_gpu.copy_(torch.from_numpy(counts))
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                values[take] = former(tokens_gpu, counts_gpu, owner)[:n].cpu().numpy()
            read_rows += n
    report = {"window_roles": len(window_rows), "unique_canonical_rows": len(rows), "read_rows": read_rows}
    tape = pl.DataFrame({"ik14": store.ik14.gather(rows), "frozen_prior": values}).with_columns(
        pl.col("frozen_prior").fill_nan(None))
    tape.write_parquet(output)
    source_names = ("cands.parquet", "c_sp.npy", "sp_off.npy", "sp_tok.npy", "c_formula.npy", "vocab.json")
    inputs = {"window": [BAGS, ROWS], "parent": PARENT / "best.pt", "tape": output,
              "candidates": [cand_path / name for name in source_names]}
    return receipt.receipt(inputs, report)


def evaluate(prior: Path, parent: Path, treatment: Path) -> dict:
    bags, rows = window()
    seal = json.loads(prior.with_suffix(".json").read_text())
    if seal["inputs"]["window"] != [receipt.file_digest(i) for i in (BAGS, ROWS)] \
            or seal["inputs"]["tape"] != receipt.file_digest(prior):
        raise ValueError("the frozen prior addresses different W1 window rows")
    ref = pl.read_parquet(prior)
    rows = (align(align(rows, parent, "q", "parent_canonical", full=False),
                  treatment, "q", "treatment_canonical", full=False)
            .join(ref, on="ik14", how="left", validate="m:1"))
    for name in ("parent", "treatment"):
        rows = rows.with_columns((pl.col(f"{name}_canonical") - pl.col("frozen_prior")).alias(f"{name}_pmi"))
    names = ("parent_canonical", "treatment_canonical", "parent_pmi", "treatment_pmi")
    scores = expected_rr(bags, rows, names)
    result = {"queries": len(scores), "rows": len(rows), "mrr": {n: scores[n].mean() for n in names},
              "finite_prior_roles": int(rows["frozen_prior"].is_not_null().sum())}
    for name in ("canonical", "pmi"):
        result[f"{name}_paired"] = paired((scores[f"treatment_{name}"] - scores[f"parent_{name}"]).to_numpy(),
                                         scores["family"].to_numpy())
    return receipt.receipt({"null": [prior, prior.with_suffix(".json")], "canonical_scores": [parent, treatment]}, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--treatment", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.out is None:
            output = args.prior.with_suffix(".json")
            report = archive_null(args.prior)
        else:
            if args.parent is None or args.treatment is None:
                parser.error("the test needs both canonical score tapes")
            output = args.out
            report = evaluate(args.prior, args.parent, args.treatment)
    receipt.write(output, report | {"usage": scope.report()})
    print(json.dumps(report["config"]), flush=True)


if __name__ == "__main__":
    main()
