from __future__ import annotations

import argparse
import copy
import json
import math
import os
import tempfile
import time
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from casmi.pipeline.crossfit import ROOT, folds, judge, lists, pack, roster, scorer

RUNS = ROOT / "runs/crossfit"
SEED = 20261212
ARMS = {"train_mix": None, "np78": 0.78, "np50": 0.5}


def part_batch(source: lists.Lists, bags, scans, mass, withheld, part: np.ndarray) -> lists.Batch:
    return source.batch(bags[part], scans[part], mass[part], withheld[part])


def usable_bags(table: pl.DataFrame) -> np.ndarray:
    shared = np.asarray(pack.load()["shared"])
    row_of = np.asarray(pack.load()["row_of"])
    clean = np.array([(~shared[row_of[np.asarray(s)]]).any() for s in table["scans"].to_list()])
    return clean & ~table["store_dropped"].to_numpy()


def split(table: pl.DataFrame, held: tuple[int, ...], watch_share: int = 20) -> tuple[np.ndarray, np.ndarray]:
    f = folds.load().sort("mol_id")
    fit = folds.fit_mask(f["fold"].to_numpy(), f["buffer"].to_numpy(), held)
    mol = table["mol_id"].to_numpy()
    usable = usable_bags(table) & fit[mol]
    if not held:
        return np.flatnonzero(usable), np.zeros(0, np.int64)
    inner = (table["cluster"].to_numpy().astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) >> np.uint64(40)) % np.uint64(watch_share) == 0
    train = np.flatnonzero(usable & ~inner)
    fitted = np.zeros(len(fit), bool)
    fitted[mol[train]] = True
    rel = folds.relations()
    near = np.zeros(len(fit), bool)
    near[rel["morgan_a"][fitted[rel["morgan_b"]]]] = True
    near[rel["morgan_b"][fitted[rel["morgan_a"]]]] = True
    rng = np.random.default_rng(SEED)
    watch = np.flatnonzero(usable & inner & ~near[mol])
    natural = roster.natural(table).to_numpy()[watch]
    watch = np.sort(np.r_[rng.permutation(watch[natural])[:2500], rng.permutation(watch[~natural])[:3500]])
    return train, watch


def open_lists(held: tuple[int, ...]) -> tuple[lists.Lists, np.ndarray, np.ndarray]:
    table = roster.load()
    train, watch = split(table, held)
    return lists.Lists(lists.instrument_ppm(table, train), table), train, watch


def run(model, spectra, b: lists.Batch, device) -> tuple[dict, dict]:
    batch = scorer.to_device(b, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return batch, model(spectra, batch)


@torch.no_grad()
def watch_rr(model, spectra, source: lists.Lists, bags: np.ndarray, device, args) -> float:
    model.eval()
    scans, mass = source.view(bags, None)
    total = []
    make = partial(part_batch, source, bags, scans, mass, np.zeros(len(bags), bool))
    for b in lists.prefetch(make, source.plan(bags, mass, args.bags, args.rows)):
        batch, out = run(model, spectra, b, device)
        listed = batch["target"] >= 0
        rows = F.pad(out["rows"], (0, 1), value=-torch.inf)
        own = rows.gather(1, batch["target"].clamp_min(0)[:, None])[:, 0]
        better, same = scorer.places(rows, own)
        total.append(judge.rr_of(better.cpu().numpy(), (same - 1).clamp_min(0).cpu().numpy(), listed.cpu().numpy()))
    return float(np.concatenate(total).mean())


def fit(args) -> None:
    device = torch.device("cuda")
    out = RUNS / args.run / (f"fold{args.fold}" if args.fold >= 0 else "all")
    out.mkdir(parents=True, exist_ok=True)
    source, train, watch = open_lists((args.fold,) if args.fold >= 0 else ())
    watch = watch[source.domain[watch] == 0]
    watch = np.sort(np.random.default_rng(SEED).permutation(watch)[:1500])
    if args.limit:
        train = np.sort(np.random.default_rng(SEED).permutation(train)[: args.limit])
    spectra = scorer.Spectra(pack.load(), device)
    present = source.truth_row >= 0
    torch.manual_seed(SEED + args.fold)
    model = scorer.Scorer().to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": plain, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.98), fused=True)
    first = source.view(train, np.random.default_rng([SEED, args.fold + 1, 0]))[1]
    total = args.epochs * len(source.plan(train, first, args.bags, args.rows))
    state = out / "state.pt"
    start, step, log = 0, 0, []
    if state.exists():
        saved = torch.load(state, map_location=device, weights_only=False)
        saved_gen = saved.get("fold_generation")
        if saved_gen is not None and saved_gen != folds.generation():
            raise ValueError(f"state.pt fold_generation={saved_gen!r} != active {folds.generation()!r}")
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        start, step, log = saved["epoch"], saved["step"], saved["log"]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
    (out / "config.json").write_text(json.dumps({**vars(args), "fold_generation": folds.generation(), "model": model.describe(), "train_bags": len(train), "watch_bags": len(watch)}, indent=2) + "\n")
    for epoch in range(start, args.epochs):
        rng = np.random.default_rng([SEED, args.fold + 1, epoch])
        model.train()
        scans, mass = source.view(train, rng)
        withheld = present[train] & (rng.random(len(train)) < args.withhold)
        plan = source.plan(train, mass, args.bags, args.rows)
        plan = [plan[i] for i in rng.permutation(len(plan))]
        clock = {"data": 0.0, "model": 0.0}
        t0, seen, sums, rows = time.time(), 0, np.zeros(3), 0
        mark = time.time()
        for b in lists.prefetch(partial(part_batch, source, train, scans, mass, withheld), plan, workers=args.workers):
            clock["data"] += time.time() - mark
            mark = time.time()
            batch, got = run(model, spectra, b, device)
            lr = args.lr * min(1.0, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            for group in opt.param_groups:
                group["lr"] = lr
            loss = scorer.loss_of(got["rows"], got["null"], batch["target"])
            aux = F.binary_cross_entropy_with_logits(got["bits"], scorer.unpack(batch["truth_bits"]).float())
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
            rows += len(b.rows)
            sums += np.array([loss.item(), aux.item(), float((b.target < 0).mean())]) * len(b.bag)
            clock["model"] += time.time() - mark
            mark = time.time()
        row = {"epoch": epoch + 1, "step": step, "seconds": round(time.time() - t0, 1), "data_s": round(clock["data"], 1), "model_s": round(clock["model"], 1),
               "loss": sums[0] / seen, "aux": sums[1] / seen, "null_share": sums[2] / seen, "batches": len(plan), "rows": rows,
               "watch_rr": watch_rr(ema, spectra, source, watch, device, args) if len(watch) else None,
               "scale": float(model.scale.exp()), "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        log.append(row)
        print(json.dumps(row), flush=True)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1, "step": step, "log": log,
                    "fold_generation": folds.generation(), "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, out / "state.tmp")
        (out / "state.tmp").replace(state)
        (out / "log.json").write_text(json.dumps(log, indent=1) + "\n")
    adduct_vocab = {a: i for i, a in enumerate(pack.load()["manifest"]["adducts"])}
    torch.save({"ema": ema.state_dict(), "config": model.describe(), "adduct_vocab": adduct_vocab, "fold_generation": folds.generation()}, out / "scorer.pt")


@torch.no_grad()
def collect(model, spectra, source: lists.Lists, bags: np.ndarray, device, args) -> dict[str, torch.Tensor]:
    scans, mass = source.view(bags, None)
    parts: dict[str, list] = {"logit": [], "prior": [], "owner": [], "truth": [], "bag": []}
    count = 0
    make = partial(part_batch, source, bags, scans, mass, np.zeros(len(bags), bool))
    for b in lists.prefetch(make, source.plan(bags, mass, args.bags, args.rows)):
        batch, out = run(model, spectra, b, device)
        keep = batch["target"] >= 0
        seen = batch["seen"][keep]
        owner, row = seen.nonzero(as_tuple=True)
        parts["logit"].append(out["rows"][keep][owner, row])
        parts["prior"].append(batch["prior"][row].half())
        parts["truth"].append(row == batch["target"][keep][owner])
        parts["owner"].append(owner + count)
        parts["bag"].append(torch.from_numpy(b.bag).to(device)[keep])
        count += int(keep.sum())
    return {k: torch.cat(v) for k, v in parts.items()}


def fit_prior(flat: dict[str, torch.Tensor], weight: torch.Tensor, ridge: float = 1e-3) -> torch.Tensor:
    n = len(weight)
    w = torch.zeros(flat["prior"].shape[1], device=weight.device, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")
    prior, logit, owner, truth = flat["prior"].float(), flat["logit"], flat["owner"], flat["truth"]

    def closure():
        opt.zero_grad()
        s = logit + prior @ w
        top = torch.full((n,), -torch.inf, device=s.device).scatter_reduce(0, owner, s, "amax")
        norm = top + torch.zeros(n, device=s.device).index_add(0, owner, (s - top[owner]).exp()).log()
        loss = (weight * (norm - s[truth])).sum() / weight.sum() + ridge * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


def priors(model, spectra, source: lists.Lists, watch: np.ndarray, device, args) -> dict[str, torch.Tensor]:
    flat = collect(model, spectra, source, watch, device, args)
    natural = torch.from_numpy(roster.natural(source.table).to_numpy()).to(device)[flat["bag"]]
    out = {}
    for name, share in ARMS.items():
        weight = torch.ones(len(natural), device=device)
        if share is not None:
            weight = torch.where(natural, share / natural.sum(), (1 - share) / (~natural).sum()) * len(natural)
        out[name] = fit_prior(flat, weight)
    return out


@torch.no_grad()
def score(model, weights: dict[str, torch.Tensor], spectra, source: lists.Lists, bags: np.ndarray, device, args, withheld: bool, top: int = 25) -> pl.DataFrame:
    scans, mass = source.view(bags, None)
    out = []
    make = partial(part_batch, source, bags, scans, mass, np.full(len(bags), withheld))
    for b in lists.prefetch(make, source.plan(bags, mass, args.bags, args.rows)):
        batch, got = run(model, spectra, b, device)
        listed = batch["target"] >= 0
        at = batch["target"].clamp_min(0)[:, None]
        logp = torch.cat([got["rows"], got["null"][:, None]], dim=1).log_softmax(dim=1)
        frame = {"bag": b.bag, "listed": listed.cpu().numpy(), "size": batch["seen"].sum(1).cpu().numpy(),
                 "null_logp": logp[:, -1].cpu().numpy().astype(np.float32)}
        ids = F.pad(torch.from_numpy(b.rows).to(device), (0, top), value=-1)
        for name, w in {"likelihood": None, **weights}.items():
            rows = got["rows"] if w is None else got["rows"] + (batch["prior"] @ w)[None, :]
            extra = got["truth"] if w is None else got["truth"] + batch["truth_prior"] @ w
            rows = F.pad(rows, (0, top), value=-torch.inf)
            own = torch.where(listed, rows.gather(1, at)[:, 0], extra)
            better, same = scorer.places(rows, own)
            frame[f"better_{name}"] = better.cpu().numpy()
            frame[f"tied_{name}"] = (same - listed.long()).clamp_min(0).cpu().numpy()
            if name == "np78":
                best = rows.topk(top, dim=1)
                frame["top_rows"] = torch.where(best.values.isfinite(), ids[best.indices], -1).cpu().numpy()
                frame["top_score"] = best.values.cpu().numpy().astype(np.float32)
        out.append(pl.DataFrame(frame))
    return pl.concat(out).sort("bag")


def export_deploy(out: Path, arm: str = "np78", dest: Path | None = None) -> Path:
    ckpt = torch.load(out / "scorer.pt", map_location="cpu", weights_only=False)
    prior_doc = json.loads((out / "prior.json").read_text())
    if arm not in prior_doc or not isinstance(prior_doc[arm], dict):
        raise ValueError(f"prior arm {arm!r} not in {out / 'prior.json'}")
    prior_map = prior_doc[arm]
    prior_names = list(prior_map.keys())
    adduct_vocab = ckpt.get("adduct_vocab") or {a: i for i, a in enumerate(pack.load()["manifest"]["adducts"])}
    payload = {
        "ema": ckpt["ema"],
        "config": ckpt["config"],
        "adduct_vocab": adduct_vocab,
        "fold_generation": ckpt.get("fold_generation"),
        "prior": {"weight": torch.tensor([float(prior_map[n]) for n in prior_names], dtype=torch.float32)},
        "prior_arm": arm,
        "prior_names": prior_names,
    }
    target = dest or (out / f"deploy_{arm}.pt")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, target)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return target


def judged(args) -> None:
    device = torch.device("cuda")
    out = RUNS / args.run / f"fold{args.fold}"
    source, _, watch = open_lists((args.fold,))
    spectra = scorer.Spectra(pack.load(), device)
    model = scorer.Scorer().to(device)
    ckpt = torch.load(out / "scorer.pt", map_location=device, weights_only=False)
    ckpt_gen = ckpt.get("fold_generation")
    if ckpt_gen is not None and ckpt_gen != folds.generation():
        raise ValueError(f"scorer.pt fold_generation={ckpt_gen!r} != active {folds.generation()!r}")
    model.load_state_dict(ckpt["ema"])
    model.eval()
    with torch.enable_grad():
        weights = priors(model, spectra, source, watch, device, args)
    names = source.cat.manifest["prior"]
    mix = pl.DataFrame({"domain": source.table["domain"].to_numpy()[watch], "np": roster.natural(source.table).to_numpy()[watch]}).group_by("domain", "np").len().sort("domain", "np").to_dicts()
    (out / "prior.json").write_text(json.dumps({"watch": mix, **{k: dict(zip(names, v.tolist(), strict=True)) for k, v in weights.items()}}, indent=1) + "\n")
    bags = np.flatnonzero(source.usable & (source.fold == args.fold))
    if args.limit:
        bags = np.sort(np.random.default_rng(SEED).permutation(bags)[: args.limit])
    plain = score(model, weights, spectra, source, bags, device, args, False)
    held = score(model, weights, spectra, source, bags[source.truth_row[bags] >= 0], device, args, True)
    assert not held["listed"].any()
    keep = ["bag", "size", "null_logp", *[c for c in held.columns if c.startswith(("better_", "tied_"))]]
    plain = plain.join(held.select(keep).rename({c: f"withheld_{c}" for c in keep[1:]}), on="bag", how="left")
    plain.write_parquet(out / "oof.parquet")
    rr = judge.rr_of(plain["better_likelihood"].to_numpy(), plain["tied_likelihood"].to_numpy(), plain["listed"].to_numpy())
    print(json.dumps({"fold": args.fold, "bags": plain.height, "listed": float(plain["listed"].mean()), "rr_likelihood": float(rr.mean())}))
    export_deploy(out, arm=args.arm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "judge", "export"])
    ap.add_argument("--run", default="scorer_v1")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arm", default="np78")
    ap.add_argument("--out", type=Path, default=None)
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
    RUNS.mkdir(parents=True, exist_ok=True)
    if args.mode == "fit":
        fit(args)
    elif args.mode == "judge":
        judged(args)
    else:
        subdir = "all" if args.fold < 0 else f"fold{args.fold}"
        dest = export_deploy(RUNS / args.run / subdir, arm=args.arm, dest=args.out)
        print(json.dumps({"exported": str(dest), "arm": args.arm}))
