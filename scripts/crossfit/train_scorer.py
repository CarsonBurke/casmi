from __future__ import annotations

import argparse
import copy
import json
import math
import time
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from casmi.crossfit import ROOT, folds, lists, pack, roster, scorer

RUNS = ROOT / "runs/crossfit"
SEED = 20261212


def unpack(bits: torch.Tensor) -> torch.Tensor:
    shift = torch.arange(8, dtype=torch.uint8, device=bits.device)
    return ((bits.view(torch.uint8).reshape(len(bits), 256, 1) >> shift) & 1).reshape(len(bits), 2048).float()


def part_batch(source: lists.Lists, bags, scans, mass, withheld, fit: bool, part: np.ndarray) -> lists.Batch:
    return source.batch(bags[part], scans[part], mass[part], fit=fit, withheld=withheld[part])


def fit_bags(table: pl.DataFrame, held: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = folds.load().sort("mol_id")
    library = folds.fit_mask(f["fold"].to_numpy(), f["buffer"].to_numpy(), held)
    usable = roster.judged(table).filter(pl.Series(library[roster.judged(table)["mol_id"].to_numpy()]))
    inner = (usable["cluster"].to_numpy().astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) >> np.uint64(40)) % np.uint64(50) == 0
    bags = usable["bag"].to_numpy()
    watch = bags[inner & (usable["domain"].to_numpy() == "timstof")]
    return bags[~inner], np.sort(np.random.default_rng(SEED).permutation(watch)[:4000]), library


@torch.no_grad()
def score(model, spectra, source: lists.Lists, bags: np.ndarray, device, withheld: bool, max_bags: int, max_rows: int, top: int = 25) -> pl.DataFrame:
    model.eval()
    scans, mass = source.view(bags, None)
    plan = source.plan(bags, mass, max_bags, max_rows)
    out = []
    make = partial(part_batch, source, bags, scans, mass, np.full(len(bags), withheld), False)
    for b in lists.prefetch(make, plan):
        batch = scorer.to_device(b, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(spectra, batch)
        better, tied = scorer.places(logits, batch["target"])
        logp = logits.log_softmax(dim=1)
        k = min(top, logits.shape[1] - 1)
        best = logits[:, :-1].topk(k, dim=1)
        rows = torch.from_numpy(b.rows).to(device)[best.indices]
        rows = torch.where(best.values.isfinite(), rows, -1)
        out.append(pl.DataFrame({
            "bag": b.bag, "listed": b.target >= 0, "better": better.cpu().numpy(), "tied": tied.cpu().numpy(),
            "size": batch["seen"].sum(1).cpu().numpy(), "null_logp": logp[:, -1].cpu().numpy().astype(np.float32),
            "truth_logp": np.where(b.target >= 0, logp.gather(1, batch["target"].clamp_min(0)[:, None])[:, 0].cpu().numpy(), np.nan).astype(np.float32),
            "top_rows": rows.cpu().numpy(), "top_logp": logp[:, :-1].gather(1, best.indices).cpu().numpy().astype(np.float32),
        }))
    return pl.concat(out).sort("bag")


def mean_rr(frame: pl.DataFrame) -> float:
    from casmi.crossfit.judge import rr_of

    return float(rr_of(frame["better"].to_numpy(), frame["tied"].to_numpy(), frame["listed"].to_numpy()).mean())


def fit(args) -> None:
    device = torch.device("cuda")
    out = RUNS / args.run / (f"fold{args.fold}" if args.fold >= 0 else "all")
    out.mkdir(parents=True, exist_ok=True)
    table = roster.load()
    train, watch, library = fit_bags(table, (args.fold,) if args.fold >= 0 else ())
    if args.limit:
        train = np.sort(np.random.default_rng(SEED).permutation(train)[: args.limit])
    source = lists.Lists(table, library)
    spectra = scorer.Spectra(pack.load(), device)
    present = source.truth_row >= 0
    tims = source.domain == 0
    pool = ((source.query_mass - source.true_mass) / source.true_mass * 1e6)[train[tims[train]]]
    torch.manual_seed(SEED + args.fold)
    model = scorer.Scorer().to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    decay, plain = [], []
    for p in model.parameters():
        (decay if p.ndim > 1 else plain).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": plain, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.98), fused=True)
    per_epoch = math.ceil(len(train) / args.bags)
    total = args.epochs * per_epoch
    state = out / "state.pt"
    start, step, log = 0, 0, []
    if state.exists():
        saved = torch.load(state, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        start, step, log = saved["epoch"], saved["step"], saved["log"]
    (out / "config.json").write_text(json.dumps({**vars(args), "model": model.describe(), "train_bags": len(train), "watch_bags": len(watch)}, indent=2) + "\n")
    for epoch in range(start, args.epochs):
        rng = np.random.default_rng([SEED, args.fold + 1, epoch])
        model.train()
        scans, mass = source.view(train, rng, ppm_pool=pool)
        withheld = present[train] & (rng.random(len(train)) < args.withhold)
        plan = source.plan(train, mass, args.bags, args.rows)
        plan = [plan[i] for i in rng.permutation(len(plan))]
        make = partial(part_batch, source, train, scans, mass, withheld, True)
        t0, seen, total_loss, total_aux, total_null = time.time(), 0, 0.0, 0.0, 0
        for b in lists.prefetch(make, plan, workers=args.workers):
            batch = scorer.to_device(b, device)
            lr = args.lr * min(1.0, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            for group in opt.param_groups:
                group["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, bits = model(spectra, batch)
            loss = scorer.loss_of(logits, batch["target"])
            aux = F.binary_cross_entropy_with_logits(bits, unpack(batch["truth_bits"]))
            opt.zero_grad(set_to_none=True)
            (loss + args.aux * aux).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            with torch.no_grad():
                rate = min(args.ema, (1 + step) / (10 + step))
                for e, p in zip(ema.parameters(), model.parameters(), strict=True):
                    e.lerp_(p, 1 - rate)
            seen += len(b.bag)
            total_loss += float(loss) * len(b.bag)
            total_aux += float(aux) * len(b.bag)
            total_null += int((b.target < 0).sum())
        frame = score(ema, spectra, source, watch, device, False, args.bags, args.rows)
        row = {"epoch": epoch + 1, "step": step, "seconds": round(time.time() - t0, 1), "loss": total_loss / seen, "aux": total_aux / seen,
               "null_share": total_null / seen, "batches": len(plan), "watch_rr": mean_rr(frame),
               "watch_listed": float(frame["listed"].mean()), "scale": float(model.scale.exp()), "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        log.append(row)
        print(json.dumps(row), flush=True)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1, "step": step, "log": log}, out / "state.tmp")
        (out / "state.tmp").replace(state)
        (out / "log.json").write_text(json.dumps(log, indent=1) + "\n")
    torch.save({"ema": ema.state_dict(), "config": model.describe()}, out / "scorer.pt")


def judge(args) -> None:
    device = torch.device("cuda")
    out = RUNS / args.run / f"fold{args.fold}"
    table = roster.load()
    _, _, library = fit_bags(table, (args.fold,))
    source = lists.Lists(table, library)
    spectra = scorer.Spectra(pack.load(), device)
    model = scorer.Scorer().to(device)
    model.load_state_dict(torch.load(out / "scorer.pt", map_location=device)["ema"])
    bags = roster.judged(table).filter(pl.col("fold") == args.fold)["bag"].to_numpy()
    if args.limit:
        bags = np.sort(np.random.default_rng(SEED).permutation(bags)[: args.limit])
    plain = score(model, spectra, source, bags, device, False, args.bags, args.rows)
    kept = bags[source.truth_row[bags] >= 0]
    held = score(model, spectra, source, kept, device, True, args.bags, args.rows)
    assert not held["listed"].any()
    plain = plain.join(held.select("bag", withheld_null_logp="null_logp", withheld_size="size"), on="bag", how="left")
    plain.write_parquet(out / "oof.parquet")
    print(json.dumps({"fold": args.fold, "bags": plain.height, "listed": float(plain["listed"].mean()), "rr": mean_rr(plain)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "judge"])
    ap.add_argument("--run", default="scorer_v1")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bags", type=int, default=128)
    ap.add_argument("--rows", type=int, default=250_000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--aux", type=float, default=0.25)
    ap.add_argument("--withhold", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    Path(RUNS).mkdir(parents=True, exist_ok=True)
    (fit if args.mode == "fit" else judge)(args)
