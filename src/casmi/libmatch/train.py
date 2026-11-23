"""Train the reference reader (`casmi.libmatch.model.Reader`) on `train_v2` lists and score the evaluation lists.

Epoch: every C1 list of the training keys, as itself; as many C2 lists again, half the C1 lists' twins (the truth's
candidate masked, target null) and half natural C2 lists; so the null is the target half the time (the null bias is
a population parameter, set at read time). Loss weight per list ~ count^-1/2 of its query collection. 5% of anchor
keys are held out (their lists only) for the validation loss.

Batches are cut from lists bucketed by candidate count; each batch draws its scan count S (1-6) and references per
candidate k (1, 2, 4, 8) and holds at most `CELLS` unit x candidate x reference cells. Every array lives on the
device; the host only plans list ids. Checkpoints every `CKPT_S` seconds; a rerun resumes.

    python -m casmi.libmatch.train fit --out data/libmatch/reader/v1
    python -m casmi.libmatch.train score --out data/libmatch/reader/v1
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from casmi.cuda_graph import compiled as compile_fn
from casmi.libmatch import store
from casmi.libmatch.lists import OUT as LISTS
from casmi.libmatch.lists import Lists
from casmi.libmatch.model import Peaks, Reader, align, query_features

P = 64
CELLS = 16384
ROWS = 2048   # unit x candidate rows (incl. null) per batch: the axial blocks' size, 64 peaks each
EDGES = (1, 2, 4, 8, 12, 16, 24, 32, 48, 80, 128, 256, 512)
S_CHOICES = (1, 2, 3, 4, 5, 6)
K_CHOICES = (1, 2, 4, 8)
S_EVAL, K_EVAL = 12, 8
S_MAX = max(S_EVAL, *S_CHOICES)  # scan slots of the pooled logits, fixed so no shape depends on the batch's S
CKPT_S = 240
EVAL = ("bench_rivals_v2", "bench_drop_v2", "np-series_drop_v2", "np-series_rivals_v2", "np-series_rivals_served_v2",
        "enveda-series_rivals_served_v2")


class DeviceLists:
    def __init__(self, lists: Lists, device: torch.device):
        t = lambda a: torch.as_tensor(np.asarray(a, np.int64), device=device)  # noqa: E731
        self.q_off, self.q_rows, self.c_off = t(lists.q_off), t(lists.q_rows), t(lists.c_off)
        self.r_off, self.r_rows, self.label = t(lists.r_off), t(lists.r_rows), t(lists.label)
        self.n_c = np.diff(lists.c_off)
        self.n_q = np.diff(lists.q_off)
        self.device = device

    def batch(self, ids: np.ndarray, twin: np.ndarray, s: int, k: int, c_pad: int, gen: torch.Generator):
        """Unit, candidate and reference rows of lists `ids` (twins mask the truth's candidate).

        Every dynamic size is at least 2, so one dynamic compile serves every batch (a size-1 dimension is
        specialised by the compiler): k = 1 is two identical draws (the pooling is a weighted mean, so the same
        reference twice reads as once), one candidate pads to two (masked), one list is duplicated (the caller
        keeps the first `len(ids)` outputs)."""
        dev = self.device
        if len(ids) == 1:
            ids, twin = np.repeat(ids, 2), np.repeat(twin, 2)
        c_pad = max(c_pad, 2)
        ids_t = torch.as_tensor(ids, device=dev)
        n_q = torch.as_tensor(np.minimum(self.n_q[ids], s), device=dev)
        unit_list = torch.repeat_interleave(torch.arange(len(ids), device=dev), n_q)
        start = torch.cumsum(n_q, 0) - n_q
        unit_pos = torch.arange(len(unit_list), device=dev) - start[unit_list]
        nq_full = (self.q_off[ids_t + 1] - self.q_off[ids_t])
        u = torch.rand(len(ids), device=dev, generator=gen)
        frac = (u[unit_list] + unit_pos / n_q[unit_list]) % 1.0
        q_row = self.q_rows[self.q_off[ids_t][unit_list] + (frac * nq_full[unit_list]).long().clamp(max=nq_full[unit_list] - 1)]
        c0 = self.c_off[ids_t]
        nc = self.c_off[ids_t + 1] - c0
        ar = torch.arange(c_pad, device=dev)
        cand_mask = ar[None] < nc[:, None]
        cand = torch.where(cand_mask, c0[:, None] + ar[None], 0)
        label = self.label[ids_t]
        twin_t = torch.as_tensor(twin, device=dev)
        has = label >= 0
        drop = twin_t & has
        cand_mask = cand_mask & ~((ar[None] == label[:, None]) & drop[:, None])
        target = torch.where(has & ~drop, label + 1, 0)
        r0 = self.r_off[cand]
        nr = self.r_off[cand + 1] - r0
        v = torch.rand(cand.shape, device=dev, generator=gen)
        j = torch.arange(k, device=dev)
        pos = ((v[..., None] + j / k) % 1.0 * nr[..., None]).long().clamp(max=(nr[..., None] - 1).clamp(min=0))
        if k == 1:
            pos = pos.expand(*pos.shape[:-1], 2)
        r_row = torch.where(cand_mask[..., None], self.r_rows[(r0[..., None] + pos).clamp(max=len(self.r_rows) - 1)], -1)
        return q_row, r_row[unit_list], cand_mask[unit_list], unit_list, unit_pos, target


def plan_batches(ids: np.ndarray, twin: np.ndarray, n_c: np.ndarray, rng: np.random.Generator, train: bool):
    """(ids, twin, s, k, c_pad) per batch, from lists bucketed by candidate count."""
    out = []
    edges = np.array(EDGES)
    if len(ids) and n_c[ids].max() > edges[-1]:
        raise ValueError(f"a list has {n_c[ids].max()} candidates, above the largest bucket {edges[-1]}")
    b = np.searchsorted(edges, n_c[ids])
    for bi in np.unique(b):
        sel = np.flatnonzero(b == bi)
        if train:
            sel = rng.permutation(sel)
        c_pad = int(edges[min(bi, len(edges) - 1)])
        i = 0
        while i < len(sel):
            s = int(rng.choice(S_CHOICES)) if train else S_EVAL
            k = int(rng.choice(K_CHOICES)) if train else K_EVAL
            m = max(1, min(CELLS // (s * c_pad * k), ROWS // (s * (c_pad + 1))))
            take = sel[i:i + m]
            out.append((ids[take], twin[take], s, k, c_pad))
            i += m
    if train:
        out = [out[j] for j in rng.permutation(len(out))]
    return out


def forward(model, peaks, dl, batch, gen, align_fn=align):
    ids, twin, s, k, c_pad = batch
    q_row, r_row, cand_mask, unit_list, unit_pos, target = dl.batch(ids, twin, s, k, c_pad, gen)
    for t, dims in ((q_row, (0,)), (r_row, (0, 1, 2)), (cand_mask, (0, 1)), (unit_list, (0,)), (unit_pos, (0,))):
        for d in dims:
            torch._dynamo.mark_dynamic(t, d)
    cell, pair, cats = align_fn(peaks, q_row, r_row)
    qf = query_features(peaks, q_row)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=peaks.mz.is_cuda):
        logits = model(cell, pair, cats, qf, cand_mask, unit_list, unit_pos, len(target), S_MAX)
    return logits[: len(ids)], target[: len(ids)]


def compiled(model, enabled: bool):
    """The model and the alignment, compiled once with dynamic shapes (inductor's FX and autograd caches persist
    under TORCHINDUCTOR_CACHE_DIR, so a resumed slice reloads instead of recompiling)."""
    if not enabled:
        return model, align
    # One dynamic graph each over the EDGES / S_CHOICES / K_CHOICES ladder (sizes forced >= 2, so no 0/1
    # specialisation). The model runs in training and in evaluation (a grad-mode guard each), each with room for a
    # divisibility guard: 8; align 4. Past them an error, not a silent eager step.
    return compile_fn(model, variants=8, dynamic=True), compile_fn(align, variants=4, dynamic=True)


def epoch_lists(meta: pl.DataFrame, label: np.ndarray, n_c: np.ndarray, train_mask: np.ndarray, rng):
    c1 = np.flatnonzero(train_mask & (label >= 0))
    c2 = np.flatnonzero(train_mask & (label < 0) & (n_c > 0))
    half = len(c1) // 2
    # twins of lists with a rival only: a single-candidate twin leaves the null alone (zero loss, no signal)
    tw = rng.choice(c1[n_c[c1] >= 2], size=half, replace=False)
    nat = rng.choice(c2, size=min(half, len(c2)), replace=False)
    ids = np.concatenate([c1, tw, nat])
    twin = np.concatenate([np.zeros(len(c1), bool), np.ones(half, bool), np.zeros(len(nat), bool)])
    return ids, twin


def fit(out: Path, epochs: int, lr: float, seed: int, device: torch.device, limit_lists: int | None = None,
        time_budget: float | None = None, compile_cpu: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    lists = Lists.load(LISTS / "train_v2")
    meta = lists.meta
    keys = meta["key_id"].unique().sort()
    rng0 = np.random.default_rng(seed)
    val_keys = set(rng0.choice(keys.to_numpy(), size=len(keys) // 20, replace=False).tolist())
    is_val = meta["key_id"].is_in(list(val_keys)).to_numpy()
    lib_w = meta.with_columns(w=pl.len().over("lib").cast(pl.Float64) ** -0.5)["w"].to_numpy()
    lib_w = lib_w / lib_w[~is_val].mean()
    n_c = np.diff(lists.c_off)
    train_mask = ~is_val
    if limit_lists:
        train_mask &= np.arange(len(lists)) < limit_lists
        is_val &= np.arange(len(lists)) < limit_lists
    peaks = Peaks.from_store(store.arrays(), P, device)
    dl = DeviceLists(lists, device)
    w_t = torch.as_tensor(lib_w, device=device, dtype=torch.float32)
    torch.manual_seed(seed)
    model = Reader().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    plans = []
    for e in range(epochs):
        r = np.random.default_rng(seed * 1000 + e)
        ids, twin = epoch_lists(meta, lists.label, n_c, train_mask, r)
        plans.append(plan_batches(ids, twin, n_c, r, train=True))
    total = sum(len(p) for p in plans)
    warm = max(1, min(500, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: min(1.0, (st + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, st / total))))
    step, e0, b0 = 0, 0, 0
    ck = out / "checkpoint.pt"
    log = []
    if ck.exists():
        st = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]), opt.load_state_dict(st["opt"]), sched.load_state_dict(st["sched"])
        step, e0, b0, log = st["step"], st["epoch"], st["batch"], st["log"]
        print(f"resumed at epoch {e0} batch {b0} step {step}", flush=True)
    cuda = device.type == "cuda"
    cmodel, calign = compiled(model, cuda or compile_cpu)
    gen = torch.Generator(device=device)
    last_ck = time.time()

    def save(epoch, batch):
        tmp = out / "checkpoint.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "epoch": epoch, "batch": batch, "log": log}, tmp)
        tmp.replace(ck)

    for e in range(e0, epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for bi in range(b0 if e == e0 else 0, len(plans[e])):
            gen.manual_seed(seed * 7919 + step)
            batch = plans[e][bi]
            logits, target = forward(cmodel, peaks, dl, batch, gen, calign)
            w = w_t[torch.as_tensor(batch[0], device=device)]
            loss = (F.cross_entropy(logits, target, reduction="none") * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step in (1, 20, 100, 200, 400, 1000) and cuda:
                torch.cuda.synchronize()
                print(f"step {step} {time.time() - t_start:.0f}s since start, {time.time() - t0:.0f}s in epoch, "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, batches/epoch {len(plans[e])}", flush=True)
            tot += loss.item() if bi % 50 == 0 else 0.0
            n += bi % 50 == 0
            if time.time() - last_ck > CKPT_S:
                save(e, bi + 1)
                last_ck = time.time()
                mem = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
                print(f"epoch {e} batch {bi + 1}/{len(plans[e])} loss~{tot / max(n, 1):.4f} {time.time() - t0:.0f}s "
                      f"peak {mem:.2f} GiB", flush=True)
            if time_budget and time.time() - t_start > time_budget:
                save(e, bi + 1)
                print(f"time budget reached at epoch {e} batch {bi + 1}", flush=True)
                return
        val = evaluate(cmodel, peaks, dl, np.flatnonzero(is_val & (n_c > 0)), lists.label, n_c, device, calign)
        log.append({"epoch": e, "train_loss_sampled": tot / max(n, 1), "seconds": time.time() - t0, **val})
        print(json.dumps(log[-1]), flush=True)
        save(e + 1, 0)
        last_ck = time.time()
    torch.save(model.state_dict(), out / "model.pt")
    (out / "train_log.json").write_text(json.dumps(log, indent=1))


@torch.no_grad()
def predict(model, peaks, dl, ids: np.ndarray, n_c: np.ndarray, device, align_fn=align) -> dict[int, np.ndarray]:
    """Logits (null first) per list id."""
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(12345)
    out = {}
    for batch in plan_batches(ids, np.zeros(len(ids), bool), n_c, np.random.default_rng(0), train=False):
        logits, _ = forward(model, peaks, dl, batch, gen, align_fn)
        lg = logits.float().cpu().numpy()
        for j, l in enumerate(batch[0]):
            out[int(l)] = lg[j, : 1 + n_c[l]]
    return out


def evaluate(model, peaks, dl, ids, label, n_c, device, align_fn=align) -> dict:
    pred = predict(model, peaks, dl, ids, n_c, device, align_fn)
    model.train()
    loss, top1_c1, null_c2, n1, n2 = 0.0, 0, 0, 0, 0
    for l, lg in pred.items():
        t = label[l] + 1
        loss += float(np.logaddexp.reduce(lg) - lg[t])
        if label[l] >= 0:
            top1_c1 += int(np.argmax(lg) == t)
            n1 += 1
        else:
            null_c2 += int(np.argmax(lg) == 0)
            n2 += 1
    return {"val_loss": loss / max(len(pred), 1), "val_c1_top1": top1_c1 / max(n1, 1), "val_c2_null_top": null_c2 / max(n2, 1)}


def score(out: Path, device: torch.device, names=EVAL, limit: int | None = None, compile_cpu: bool = False) -> None:
    """Raw logits of every evaluation list: <name>.parquet (li, ci; ci = -1 the null row)."""
    peaks = Peaks.from_store(store.arrays(), P, device)
    model = Reader().to(device)
    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    cmodel, calign = compiled(model, device.type == "cuda" or compile_cpu)
    for name in names:
        lists = Lists.load(LISTS / name)
        n_c = np.diff(lists.c_off)
        dl = DeviceLists(lists, device)
        pred = predict(cmodel, peaks, dl, np.arange(min(len(lists), limit or len(lists))), n_c, device, calign)
        li = np.concatenate([np.full(len(v), k) for k, v in sorted(pred.items())])
        ci = np.concatenate([np.arange(len(v)) - 1 for _, v in sorted(pred.items())])
        lg = np.concatenate([v for _, v in sorted(pred.items())])
        pl.DataFrame({"li": li, "ci": ci, "logit": lg}).write_parquet(out / f"{name}.parquet")
        print(name, len(pred), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("fit", "score"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-lists", type=int)
    ap.add_argument("--time-budget", type=float, help="seconds; checkpoint and stop when exceeded")
    ap.add_argument("--compile-cpu", action="store_true", help="compile on CPU too (path test of the compiled run)")
    ap.add_argument("--limit-eval", type=int, help="score only the first N lists of each evaluation set (path test)")
    ap.add_argument("--names", nargs="+", default=list(EVAL), help="lists to score (under data/libmatch/lists)")
    a = ap.parse_args()
    device = torch.device(a.device)
    if a.what == "fit":
        fit(a.out, a.epochs, a.lr, a.seed, device, a.limit_lists, a.time_budget, a.compile_cpu)
        if (a.out / "model.pt").exists():
            score(a.out, device, limit=a.limit_eval, compile_cpu=a.compile_cpu)
    else:
        score(a.out, device, a.names, limit=a.limit_eval, compile_cpu=a.compile_cpu)


if __name__ == "__main__":
    main()
