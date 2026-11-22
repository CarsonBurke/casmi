"""Run a real guarded writer update, S1 selection and next-batch disk resume on CPU."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import optim, receipt, usage
from casmi.aligned import score
from casmi.aligned.pack import WriterPack
from casmi.aligned.wdata import Batches, Bucket, Shape
from casmi.aligned.writer import EVIDENCE, Writer, WriterConfig, teacher_sums
from casmi.aligned.wtrain import Recipe, group_losses, starting_states, write_grads
from casmi.checkpoint import Checkpointer, save_atomic
from casmi.training import EMA, make_optimizers
from scripts.bench.refit_rank_data import veto
from scripts.bench.refit_writer import (
    NORMALIZED,
    NORMALIZED_SHA,
    SOURCE,
    SOURCE_SHA,
    bound,
    guarded_queries,
    guarded_scans,
    prior_base,
    protection,
)
from scripts.bench.refit_writer_prepare import (
    candidate_guard,
    exact_drawing_status,
    fit_view,
    guarded_selection,
)


class EagerReader:
    def __init__(self, model: Writer):
        self.model = score.Scorer(model)

    @torch.no_grad()
    def read(self, plan: score.Plan) -> dict:
        nll = np.full((len(plan.table_row), 2), np.nan)
        for b, buf, records in plan.batches:
            fields = score.ScoreShape(score.BUCKETS[b], self.model.model.config).views(buf.numpy())
            v = {key: torch.from_numpy(val) for key, val in fields.items()}
            result = self.model(v["tokens"], v["owner"], v["formula"], {k: v[k] for k in EVIDENCE})
            nll[records] = result[:len(records), :2].double().numpy()
        if not np.isfinite(nll).all():
            raise ValueError("the selected real writer rows did not receive finite likelihoods")
        return score.aggregate(plan.table_row, plan.first, nll, plan.rows)


def fixture_view(data: Path, out: Path, workers: int) -> Path:
    packs = {name: WriterPack(data / "aligned" / name) for name in ("wpack", "wpack2")}
    pack = packs["wpack2"]
    held = protection(data)
    guard = candidate_guard(data, held)
    _, owners, role = guarded_scans(pack, held.owners, held.scans, held.scan_owners)
    queries = guarded_queries(pack, owners, role)
    demonstrators = queries.filter(set="s1").group_by("pool", maintain_order=True).head(3)
    queries = pl.concat([demonstrators.select(queries.columns), queries.filter(set="eval")])
    queries, selected, _ = guarded_selection(data, guard, pack, queries, workers)
    demo = queries.filter(set="s1").group_by("pool", maintain_order=True).head(1)
    if set(demo["pool"]) != {"e180", "other"}:
        raise ValueError("CPU fixture could not find one legal native selection query per pool")
    queries = pl.concat([demo.select(queries.columns), queries.filter(set="eval")])
    selected = selected.filter(pl.col("qid").is_in(demo["qid"].cast(selected.schema["qid"]).implode()))
    pieces = selected.with_row_index("row").partition_by("qid", maintain_order=True)
    selected = pl.concat([pl.concat([p.filter("is_true"), p.filter(~pl.col("is_true")).head(3)]).sort("row")
                          for p in pieces]).drop("row")
    source = bound(data / SOURCE, SOURCE_SHA)
    prior, _ = prior_base(data, bound(data / NORMALIZED, NORMALIZED_SHA), source, packs, held.keys, held.formula_vectors)
    sample = pl.scan_parquet(source).filter(~pl.col("excluded")).select("smiles").head(64).collect()
    sample = sample.with_row_index("row").filter(~pl.Series(prior[:len(sample)]))
    allowed = exact_drawing_status(guard, sample["smiles"], workers).filter(~veto()).select("smiles")
    chosen = sample.join(allowed, on="smiles", how="semi")["row"].to_numpy()[:4]
    if len(chosen) < 4:
        raise ValueError("real CPU fixture did not find four legal prior spellings")
    limited = np.ones_like(prior)
    limited[chosen] = False
    view = out / "pack"
    cohort = next(signed["sha256"] for name, signed in held.descriptor.items() if name.endswith("/manifest.json"))
    fit_view(pack.path, data / "aligned/cands_s1", view, role, queries, selected, owners, limited, cohort)
    return view


def run(data: Path, out: Path, workers: int) -> dict:
    out.mkdir()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    view = fixture_view(data, out, workers)
    pack = WriterPack(view)
    config = WriterConfig(vocab=len(pack.vocab.tokens), pad=pack.vocab.pad, adducts=len(pack.adduct_deltas),
                          d=32, heads=4, enc_layers=1, dec_layers=1, d_alt=16, mass_bands=4, peaks=24)
    recipe = Recipe(steps=2, seed=0, workers=1, eval_every=1)
    bucket = Bucket(162, 2, 1)
    shape = Shape(bucket, config)
    ds = Batches(view, config, buckets=(bucket,), seed=recipe.seed)
    model = Writer(config, pack.vocab)
    params = list(model.parameters())
    opts = make_optimizers(model, model.hidden_matrices(), recipe)
    for group in opts[1].param_groups:
        group.update(fused=False, capturable=False, lr=float(group["lr"]))
    ema = EMA(params, 1 - 1 / recipe.ema_steps)
    for p in params:
        p.grad = torch.zeros_like(p)

    _, buf = ds.batch(0)
    v = {k: torch.from_numpy(a) for k, a in shape.views(buf.numpy()).items()}
    before = model.token.weight.detach().clone()
    nll = teacher_sums(model(v["tokens"][:, :-1], v["formula"], {k: v[k] for k in EVIDENCE}),
                       v["tokens"][:, 1:].long(), config.pad)
    groups = group_losses(nll, bucket)
    loss = (groups[:, 0] / groups[:, 1].clamp(min=1)).sum()
    write_grads(params, loss)
    grads = float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params])))
    if not torch.isfinite(loss) or not np.isfinite(grads) or grads <= 0:
        raise ValueError("the real writer batch produced a nonfinite loss or did not backpropagate")
    compiled = optim._normuon_step
    optim._normuon_step = compiled.__wrapped__
    try:
        for opt in opts:
            opt.step()
    finally:
        optim._normuon_step = compiled
    ema.update()
    if torch.equal(before, model.token.weight):
        raise ValueError("the writer proof did not change its fresh model")
    s1 = score.S1Read(EagerReader(model), pack, config)
    with ema.applied():
        selected = s1()
        objective = -float(selected["own"]["rr"]["sel"])
        if not np.isfinite(objective):
            raise ValueError("the real S1 selection did not produce a finite objective")
        save_atomic({"model": model.state_dict(), "config": asdict(config), "step": 1, "dev": selected,
                     "holdout": pack.holdout["sha256"], "vocab": pack.vocab.tokens}, out / "best.pt")
    last = out / "last.pt"
    marker = {"step": 1, "cursor": 1, "best": objective, "holdout": pack.holdout["sha256"],
              "model": model.state_dict(), "opts": [o.state_dict() for o in opts], "ema": ema.state_dict(),
              "recipe": asdict(recipe), "config": asdict(config), "vocab": pack.vocab.tokens}
    cp = Checkpointer(last, lambda: marker, minutes=3)
    cp.maybe_save(force=True)
    cp.close()
    _, _, resumed = starting_states(recipe, last, pack.holdout["sha256"], torch.device("cpu"))
    model.load_state_dict(resumed["model"], strict=True)
    for opt, saved in zip(opts, resumed["opts"], strict=True):
        opt.load_state_dict(saved)
    ema.load_state_dict(resumed["ema"])
    replay = Batches(view, config, buckets=(bucket,), seed=recipe.seed, start=resumed["cursor"])
    _, next_batch = next(iter(replay))
    if resumed["cursor"] != 1 or not torch.equal(next_batch, ds.batch(1)[1]) or torch.equal(buf, next_batch):
        raise ValueError("the durable writer state did not resume at the next native guarded update")
    return {"cpu_fixture_only": True, "architecture": asdict(config), "loss": float(loss.detach()),
            "gradient_norm": grads, "selection_queries": s1.qid.tolist(), "selection_objective": objective,
            "selection_rows": len(s1.cand), "resume_cursor": resumed["cursor"],
            "assets": {p.name: receipt.file_digest(p) for p in (last, out / "best.pt")}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = ap.parse_args()
    with usage.Scope(whole=True) as scope:
        result = run(args.data.resolve(), args.out.resolve(), args.workers)
    result["scope"] = scope.report()
    receipt.write(args.out / "manifest.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
